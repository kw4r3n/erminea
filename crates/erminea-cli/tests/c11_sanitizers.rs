//! Integration tests verifying UBSan/TSan safety of emitted C11, Wasm host codegen,
//! MCP stdio framing, `fmt`, `probe`, CLI flags, and multi-kernel `emit-bundle`.

mod common;
use common::{clang_available, clang_supports_wasm32, compile_and_run_c, erminea_bin, exe_path, filter_cc_flags, json_path, repo_root, TempDir};
use erminea_ir::host_proto_c::emit_host_protocol_c11_header;
use erminea_spec::host_proto::{load_host_schedule_sexp, load_host_spec_sexp};
use erminea_spec::json::{parse_json, JsonValue};
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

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
            int32_t edge_out = 777;
            assert(!ubsan_edge_demo_try_edge_ops(&tbl, 2u, 0, 0, -16, 1, NAN, &edge_out) && edge_out == 777);
            assert(!ubsan_edge_demo_try_edge_ops(&tbl, 2u, 0, 0, -16, 1, INFINITY, &edge_out) && edge_out == 777);
            assert(ubsan_edge_demo_try_edge_ops(&tbl, 2u, 0, 0, -16, 1, -0.0f, &edge_out));
            assert(ubsan_edge_demo_try_edge_ops(&tbl, 2u, 0, 0, -16, 1, 1.0f, NULL));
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
    let bin_path = exe_path(tmp.path(), "ubsan_bin");
    fs::write(&c_path, driver).unwrap();

    let mut build_cmd = Command::new("clang");
    build_cmd
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&c_path);
    if cfg!(not(windows)) {
        build_cmd.arg("-lm");
    }
    let build = build_cmd.arg("-o").arg(&bin_path)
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
    if cfg!(windows) {
        eprintln!("[SKIP] TSan pthread stress test is Unix-only");
        return;
    }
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
    if !clang_supports_wasm32() {
        eprintln!("[SKIP] clang lacks wasm32 target support");
        return;
    }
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
    let probe_spec = json_path(&repo_root().join("examples/domain_probes/dsp_mod_graph.spec.ermn"));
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
    assert_eq!(tools.len(), 14);
    let r4 = parse_json(lines[3]).unwrap();
    assert_eq!(
        r4.get("result").and_then(|r| r.get("isError")).and_then(JsonValue::as_bool),
        Some(false)
    );

    // 2. Content-Length framed JSON-RPC
    let mut framed_in = String::new();
    for (i, r) in reqs.iter().enumerate() {
        if i == 0 {
            framed_in.push_str("Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n");
        }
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
fn emit_bundle_multi_kernel_narrow_scan_pipeline_and_c11_ubsan() {
    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }
    let tmp = TempDir::new("erminea_bundle_e2e");
    let spec_path = tmp.path().join("bundle_e2e.spec.sexp");
    fs::write(
        &spec_path,
        r#"
(spec bundle_e2e
  (table Unused (key id u32) (capacity 8) (col a u32))
  (table T (key id u32) (capacity 512)
    (col byte_c u8)
    (col half_u u16)
    (col half_i i16)
    (col rgba   u32 (range 0 4294967295))
    (col val    f32 (range -10.0 10.0))
    (col pref   u32 (range 0 4294967295))
    (col x      f32 (range -10.0 10.0))
    (col oi     i32)
    (col ou     u32)
    (col ob     i32)
    (col oa     f32))

  (kernel k_pack_and_multi_red (table T)
    (equivalence (max_abs_err 0.001))
    (reduce add val)
    (reduce max val)
    (update byte_c (+ byte_c 3))
    (update half_i (- half_i 10))
    (update rgba (pack_u8x4 (unpack_u8 rgba 0) (unpack_u8 rgba 1) 12 255)))

  (kernel k_single_red (table T)
    (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
    (reduce add x))

  (kernel k_single_red2 (table T)
    (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
    (reduce add (* x 2.0)))

  (kernel k_casts (table T)
    (equivalence (exact_bits))
    (update oi (to_i32 3000000000.0))
    (update ou (to_u32 -1.0))
    (update ob (to_i32 (> x 0.0)))
    (update oa (abs -0.0)))

  (kernel_template add_const_tpl (col delta)
    (table T)
    (equivalence (exact_bits))
    (update col (+ col delta)))

  (instantiate_kernel k_step1 add_const_tpl (byte_c 5))
  (instantiate_kernel k_step2 add_const_tpl (byte_c 10))

  (pipeline two_step_pipe (table T) (steps k_step1 k_step2))
  (pipeline two_red_pipe (table T) (steps k_single_red k_single_red2))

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
        "emit-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let stdout_s = String::from_utf8_lossy(&emit.stdout);
    assert!(stdout_s.contains("bundle_e2e_k1_gpu.spv"), "manifest missing secondary spv:\n{stdout_s}");
    assert!(!out_dir.join("bundle_e2e_bundle.py").exists(), "legacy _bundle.py must not be emitted");
    assert!(!out_dir.join("bundle_e2e_bundle.rs").exists(), "legacy _bundle.rs must not be emitted");
    assert!(!out_dir.join("libbundle_e2e_bundle.so").exists(), "legacy Python shim .so must not be emitted");

    let hdr = fs::read_to_string(out_dir.join("bundle_e2e_bundle.h")).unwrap();
    assert!(hdr.contains("BUNDLE_E2E_KERNEL_NUM_REDUCES[7] = { 2u, 1u, 1u, 0u, 0u, 0u, 0u }"));
    assert!(hdr.contains("s.cpu_dynamic_capacity     = true;"));

    let webgpu_mjs = fs::read_to_string(out_dir.join("bundle_e2e_webgpu.mjs")).unwrap();
    for needle in [
        "fn scan_wg_local",
        "fn scan_wg_spine",
        "fn scan_wg_scatter",
        "scanExtraBindings",
        "erminea_bundle_e2e_pipeline_two_step_pipe",
        "numReduces: 0",
        "this.isSoftwareAdapter",
        "swiftshader",
    ] {
        assert!(webgpu_mjs.contains(needle), "missing `{needle}` in _webgpu.mjs");
    }
    assert!(!webgpu_mjs.contains("BrowserAuto"), "removed BrowserAuto must not appear in _webgpu.mjs");

    let wasm_url = format!("file://{}/bundle_e2e_wasm.mjs", out_dir.to_string_lossy());
    let node_ok = Command::new("node")
        .args([
            "--input-type=module",
            "-e",
            &format!(
                "import {{ WasmBundle, erminea_bundle_e2e_pipeline_two_red_pipe }} from '{wasm_url}'; const w = await WasmBundle.create(); const a = w.allocViews(512); a.columns.x.fill(1.5); const out = erminea_bundle_e2e_pipeline_two_red_pipe(a); if (Math.abs(out[0] - 768.0) > 1e-2 || Math.abs(out[out.length / 2] - 1536.0) > 1e-2) throw new Error('unexpected pipeline out: ' + out[0] + ',' + out[out.length / 2]);"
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

    let c_harness = tmp.path().join("bundle_e2e_harness.c");
    fs::write(
        &c_harness,
        r#"
#include "bundle_e2e_bundle.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const size_t N = 512u;
    uint32_t byte_c[512], half_u[512], rgba[512], pref[512], ou[512];
    int32_t half_i[512], oi[512], ob[512];
    float val[512], x[512], oa[512];
    for (size_t i = 0; i < N; ++i) {
        byte_c[i] = (uint32_t)(i & 0xFFu);
        half_u[i] = (uint32_t)i;
        half_i[i] = (int32_t)i - 256;
        rgba[i] = 0x11223344u;
        val[i] = (float)((int32_t)(i % 10u) - 3);
        pref[i] = 0u;
        x[i] = (i % 2u == 0u) ? 1.5f : -2.5f;
        oi[i] = 0; ou[i] = 99u; ob[i] = -1; oa[i] = -0.0f;
    }
    bundle_e2e_columns cols = {
        .byte_c = byte_c, .half_u = half_u, .half_i = half_i, .rgba = rgba,
        .val = val, .pref = pref, .x = x, .oi = oi, .ou = ou, .ob = ob, .oa = oa,
    };

    ErmineaRuntime rt;
    ErmineaBundleSpec spec = bundle_e2e_bundle_spec(NULL);
    assert(erminea_rt_init(NULL, &spec, NULL) == -1);
    assert(erminea_rt_init(&rt, NULL, NULL) == -1);
    erminea_rt_destroy(NULL);
    assert(erminea_select_backend(NULL, 64u, false, ERMINEA_BACKEND_AUTO) == ERMINEA_BACKEND_CPU);
    assert(bundle_e2e_init_static(&rt) == 0);
    assert(ERMINEA_MAX_KERNELS == 32u);
    assert(rt.spec.num_kernels == 7u);
    assert(rt.spec.gpu_kernels[3].has_col_mutated_mask);
    assert((rt.spec.gpu_kernels[3].col_mutated_mask & 1u) == 0u);
    assert(BUNDLE_E2E_KERNEL_IS_STENCIL2D[0] == 0u);
    assert(!rt.gpu_is_software);
    uint32_t wx = 0u, wy = 0u;
    assert(erminea_calc_grid_2d(100000u, &wx, &wy));
    assert(wx == 32768u && wy == 4u && wx * wy >= 100000u);
    assert(bundle_e2e_gpu_run_pipeline(&rt, NULL, 0u, NULL, 0u, 0u, 0u, NULL, NULL, NULL) == 0);

    float red_out[512] = {0};
    assert(bundle_e2e_dispatch(&rt, &cols, N, false, ERMINEA_BACKEND_CPU, red_out, NULL) == 0);
    double expected_sum = 0.0;
    float expected_max = -1e30f;
    for (size_t i = 0; i < N; ++i) {
        expected_sum += (double)val[i];
        if (val[i] > expected_max) expected_max = val[i];
    }
    assert(fabs((double)red_out[0] - expected_sum) <= 0.5);
    assert(fabsf(red_out[1] - expected_max) <= 0.01f);
    assert(rgba[0] == 0xFF0C3344u);
    assert(byte_c[255] == 2u);

    uint32_t before = byte_c[0];
    assert(erminea_bundle_e2e_pipeline_two_step_pipe(&cols, N, NULL, NULL) == 0);
    assert(byte_c[0] == ((before + 15u) & 0xFFu));

    void *ptrs[10] = { byte_c, half_i, rgba, val, pref, x, oi, ou, ob, oa };
    float single_out[512];
    for (size_t i = 0; i < 512; ++i) single_out[i] = -999.0f;
    assert(bundle_e2e_cpu_dispatch_kernel(1u, ptrs, N, 1u, NULL, single_out) == 0);
    assert(fabsf(single_out[0] - (-256.0f)) < 1e-2f);
    assert(bundle_e2e_cpu_dispatch_kernel(3u, ptrs, N, 1u, NULL, NULL) == 0);
    for (size_t i = 0; i < N; ++i) {
        assert(oi[i] == 2147483647);
        assert(ou[i] == 0u);
        assert(ob[i] == ((i % 2u == 0u) ? 1 : 0));
        uint32_t bits = 0;
        memcpy(&bits, &oa[i], 4);
        assert(bits == 0x00000000u);
    }
    erminea_rt_destroy(&rt);
    return 0;
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("bundle_e2e_harness");
    let obj = out_dir.join("bundle_e2e_cpu.o");
    compile_and_run_c(
        &c_harness,
        &bin,
        &[&out_dir],
        &["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-lm", "-ldl"],
        &[&obj],
        &[("VK_ICD_FILENAMES", "/nonexistent")],
    );
}

#[test]
fn stencil2d_row_slice_matches_full_frame_strict_c11() {
    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }
    let tmp = TempDir::new("erminea_st2d_rowslice");
    let spec_path = tmp.path().join("st2d_slice.spec.sexp");
    let out_dir = tmp.path().join("out");
    fs::write(
        &spec_path,
        r#"
(spec st2d_slice
  (table Img (key id u32) (capacity 192)
    (grid w h)
    (param w i32 16 (range 1 256))
    (param h i32 12 (range 1 256))
    (param rad i32 2 (range 1 8))
    (param inv_g f32 0.125 (range 0.001 1.0))
    (col a f32 (range 0.0 255.0))
    (col b f32 (range 0.0 255.0)))
  (kernel blur_v (table Img)
    (equivalence (max_abs_err 5.0e-2) (forbid_nan_inf true))
    (stencil_2d
      (axis y) (radius 8 rad) (border reflect101)
      (acc (ws f32 0.0) (s0 f32 0.0))
      (step
        (let w (exp_neg (* (to_f32 (* dy dy)) inv_g)))
        (next (ws (+ ws w)) (s0 (+ s0 (* (nb a) w)))))
      (commit (update b (/ s0 (max ws 1.0e-6)))))))
"#,
    )
    .unwrap();
    let res = Command::new(erminea_bin())
        .args(["emit-bundle", spec_path.to_str().unwrap(), "--out-dir", out_dir.to_str().unwrap(), "--json"])
        .output()
        .expect("emit-bundle st2d_slice");
    assert!(
        res.status.success(),
        "emit-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
    let c_src = tmp.path().join("st2d_slice_harness.c");
    fs::write(
        &c_src,
        r#"
#include "st2d_slice_bundle.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    assert(ST2D_SLICE_KERNEL_IS_STENCIL2D[0] == 1u);
    const int W = 24, H = 18;
    const size_t N = (size_t)(W * H);
    float a[432], b_full[432], b_part[432], out_r[1] = {0};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            a[y * W + x] = (float)((x * 7 + y * 13) % 256);
            b_full[y * W + x] = -1.0f;
            b_part[y * W + x] = -1.0f;
        }
    }
    st2d_slice_params hp = { .w = W, .h = H, .rad = 3, .inv_g = 0.08f };
    uint32_t pw4[4], pw6[6];
    st2d_slice_pack_params(&hp, pw4);
    memcpy(pw6, pw4, sizeof(pw4));

    ErmineaMemRef1D m_full[4] = {
        erminea_memref_1d(a, N), erminea_memref_1d(b_full, N),
        erminea_memref_1d(out_r, 1u), erminea_memref_1d(pw4, 4u)
    };
    _mlir_ciface_st2d_slice_blur_v(&m_full[0], &m_full[1], &m_full[2], &m_full[3]);

    int32_t slices[4][2] = { {0, 5}, {5, 10}, {10, 14}, {14, H} };
    for (int s = 0; s < 4; ++s) {
        memcpy(&pw6[4], &slices[s][0], 4u);
        memcpy(&pw6[5], &slices[s][1], 4u);
        ErmineaMemRef1D m_part[4] = {
            erminea_memref_1d(a, N), erminea_memref_1d(b_part, N),
            erminea_memref_1d(out_r, 1u), erminea_memref_1d(pw6, 6u)
        };
        _mlir_ciface_st2d_slice_blur_v(&m_part[0], &m_part[1], &m_part[2], &m_part[3]);
    }
    for (size_t i = 0; i < N; ++i) {
        assert(fabsf(b_full[i] - b_part[i]) == 0.0f);
    }
    return 0;
}
"#,
    )
    .unwrap();
    let bin = tmp.path().join("st2d_slice_harness");
    let obj = out_dir.join("st2d_slice_cpu.o");
    compile_and_run_c(
        &c_src,
        &bin,
        &[&out_dir],
        &["-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-lm", "-ldl"],
        &[&obj],
        &[("VK_ICD_FILENAMES", "/nonexistent")],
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

    let bin = exe_path(tmp.path(), "stateless_harness");
    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wstrict-prototypes",
                "-Werror",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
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
#ifdef _WIN32
#include <stdlib.h>
#endif
#include "tbl_fk.h"

int main(int argc, char **argv) {
#ifdef _WIN32
    _set_abort_behavior(0, _CALL_REPORTFAULT);
#endif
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

    let bin = exe_path(tmp.path(), "stateful_null_req");
    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O0",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wstrict-prototypes",
                "-Werror",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&c_harness)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile stateful null-req C11 harness");
    assert!(
        cc.status.success(),
        "clang stateful null-req harness failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&cc.stdout),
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
fn cli_flags_help_init_keywords_and_mcp_validation() {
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
    for sub in ["fmt", "mcp", "doctor"] {
        let out = Command::new(erminea_bin()).args([sub, "--help"]).output().expect("run --help");
        assert!(out.status.success(), "{sub} --help should exit 0");
    }
    assert!(!Command::new(erminea_bin()).args(["doctor", "--bogus"]).output().unwrap().status.success());
    assert!(!Command::new(erminea_bin()).args(["fmt", "--check", "--stdout", "nonexistent.ermn"]).output().unwrap().status.success());
    let at_bad = Command::new(erminea_bin())
        .args(["autotune-host", "--trials", "0", "nonexistent.ermn"])
        .output()
        .expect("autotune-host bad trials");
    assert!(!at_bad.status.success() && String::from_utf8_lossy(&at_bad.stderr).contains("[1, 31]"));

    let tmp = TempDir::new("erminea_cli_flags");
    let bool_dir = tmp.path().join("bool");
    let init_out = Command::new(erminea_bin())
        .args(["init", "--json", "--force"])
        .arg(&bool_dir)
        .output()
        .expect("run erminea init");
    assert!(init_out.status.success());
    let init_json = parse_json(&String::from_utf8_lossy(&init_out.stdout)).expect("init json");
    assert_eq!(init_json.get("module").and_then(JsonValue::as_str), Some("m_bool"));

    let mk_spec = tmp.path().join("mk.spec.sexp");
    let mk_sched = tmp.path().join("mk.sched.sexp");
    fs::write(
        &mk_spec,
        "(spec mk_demo (table T (key id u32) (capacity 16) (col x f32 (range -10.0 10.0))) (kernel k1 (table T) (update x (+ x 1.0))) (kernel k2 (table T) (update x (* x 2.0))))\n",
    )
    .unwrap();
    fs::write(
        &mk_sched,
        "(schedule mk_cpu (binds_spec mk_demo) (layout T (hot (aosoa (lanes 8) (align 64)) (cols x))) (kernel_schedule k2 (target cpu \"+avx2,+fma\") (tile_steps 1) (contract_fma false)))\n",
    )
    .unwrap();
    let mlir_k2 = Command::new(erminea_bin())
        .args(["emit-mlir", "--kernel", "k2"])
        .arg(&mk_spec)
        .arg(&mk_sched)
        .output()
        .expect("emit-mlir k2");
    assert!(mlir_k2.status.success());
    let mlir_k2_s = String::from_utf8_lossy(&mlir_k2.stdout);
    assert!(mlir_k2_s.contains("k2") && !mlir_k2_s.contains("k1"));

    let exec_dir = tmp.path().join("mcp_exec_gate");
    fs::create_dir_all(&exec_dir).unwrap();
    let exec_spec = exec_dir.join("dummy.spec.ermn");
    let exec_manifest = exec_dir.join("erminea.ermn");
    fs::write(
        &exec_spec,
        "(host_spec dummy_exec\n  (context rt (forbid alloc))\n  (table T (cap 8) (field x u32))\n  (single_owner (target T)\n    (proc read_x\n      (ctx rt)\n      (params (idx u32))\n      (returns u32)\n      (read x)\n      (requires { idx < 8 })\n      (ensures { result == x[idx] })\n      (return { x[idx] }))))\n",
    )
    .unwrap();
    fs::write(
        &exec_manifest,
        "(erminea_project mcp_exec_gate\n  (host_c \"dummy.spec.ermn\"\n    (sched \"dummy.sched.ermn\")\n    (out \"generated/dummy.h\")\n    (autotune (trials 1) (bench_cmd \"echo hi\") (metric \"ns\"))))\n",
    )
    .unwrap();

    let mcp_req = format!(
        "[1, 2, 3]\n{{\"jsonrpc\":\"2.0\"}}\n\
{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_autotune_host\",\"arguments\":{{\"spec_path\":\"x\",\"trials\":99}}}}}}\n\
{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_prove_host\",\"arguments\":{{\"spec_path\":\"x\",\"sched_path\":123}}}}}}\n\
{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_autotune_host\",\"arguments\":{{\"spec_path\":\"x\",\"bench_cmd\":\"echo hi\",\"metric\":\"ns\"}}}}}}\n\
{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_sync\",\"arguments\":{{\"path\":\"{}\",\"autotune\":true}}}}}}\n",
        json_path(&exec_manifest)
    );
    let mut mcp_out = Vec::new();
    erminea_cli::handle_mcp_stream(mcp_req.as_bytes(), &mut mcp_out).expect("mcp stream");
    let mcp_s = String::from_utf8(mcp_out).unwrap();
    assert!(mcp_s.contains("-32600"));
    assert!(mcp_s.contains("\"isError\":true") && mcp_s.contains("must be in [1, 31]"));
    assert!(mcp_s.contains("`sched_path` must be a string"));
    assert_eq!(
        mcp_s.matches("--allow-exec").count(),
        2,
        "expected both autotune_host and sync to reject shell exec without --allow-exec:\n{mcp_s}"
    );

    let mut mcp_allow_out = Vec::new();
    erminea_cli::mcp::handle_mcp_stream_with_options(
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"erminea_autotune_host\",\"arguments\":{\"spec_path\":\"nonexistent.ermn\",\"bench_cmd\":\"echo hi\",\"metric\":\"ns\"}}}\n".as_bytes(),
        &mut mcp_allow_out,
        true,
    )
    .expect("mcp stream with allow_exec");
    let mcp_allow_s = String::from_utf8(mcp_allow_out).unwrap();
    assert!(
        !mcp_allow_s.contains("--allow-exec") && mcp_allow_s.contains("nonexistent.ermn"),
        "expected allow_exec=true to bypass exec gate:\n{mcp_allow_s}"
    );

    let mcp_flag = Command::new(erminea_bin())
        .args(["mcp", "--allow-exec"])
        .stdin(Stdio::null())
        .output()
        .expect("run erminea mcp --allow-exec");
    assert!(
        mcp_flag.status.success(),
        "erminea mcp --allow-exec failed: {}",
        String::from_utf8_lossy(&mcp_flag.stderr)
    );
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
        let bin_p = exe_path(tmp.path(), &format!("{label}_bin"));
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
        let bin_p = exe_path(tmp.path(), &format!("{label}_bin"));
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
fn c11_cond_short_circuit_and_for_hoist_pass_asan_ubsan() {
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
          (return { buf[i] }))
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
    let hspec = load_host_spec_sexp(host_src).expect("parse sc_host");
    let hsched = load_host_schedule_sexp("(host_schedule s)").expect("parse empty sched");
    let hhdr = emit_host_protocol_c11_header(&hspec, &hsched);
    assert!(hhdr.contains("_ermn_end_"), "expected hoisted end bound temp in C11 header");

    let act_src = r#"
    (spec sc_act
      (table T (key id u32) (capacity 4) (col val u32))
      (action check_val (table T)
        (params (idx u32))
        (requires (and (< idx capacity) (= (min (at val idx) 10) 5)))
        (ensures (= 1 1))))
    "#;
    let aspec = erminea_spec::parse_spec_sexp(act_src).expect("parse sc_act");
    let ahdr = erminea_ir::action_codegen::emit_c11_state_and_actions("sc_act", &aspec, &aspec.tables[0]);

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

typedef struct sc_act_columns { uint32_t *val; } sc_act_columns;
#include "sc_act.h"

int main(void) {
    assert(sc_host_proc_pick_branch(0u, 5u) == 0u);
    assert(sc_host_proc_pick_branch(20u, 3u) == 1u);
    assert(sc_host_proc_pick_branch(20u, 30u) == 2u);
    uint8_t *buf = (uint8_t *)malloc(2u);
    buf[0] = 5u; buf[1] = 9u;
    assert(!sc_host_req_guarded_read(buf, 2u, 2u) && sc_host_req_guarded_read(buf, 2u, 0u) && !sc_host_req_guarded_read(buf, 2u, 1u));
    assert(sc_host_proc_guarded_read(buf, 2u, 0u) == 5u);
    free(buf);
    uint32_t lim[1] = { 5u };
    assert(sc_host_proc_count_hoisted(lim, 1u) == 5u && lim[0] == 0u);
    uint32_t *vals = (uint32_t *)malloc(2u * sizeof(uint32_t));
    vals[0] = 5u; vals[1] = 12u;
    sc_act_state st = sc_act_state_init();
    sc_act_columns cols = { vals };
    assert(!sc_act_action_check_val(&st, &cols, 2u, 2u) && sc_act_action_check_val(&st, &cols, 2u, 0u) && !sc_act_action_check_val(&st, &cols, 2u, 1u));
    free(vals);
    return 0;
}
"#,
    )
    .unwrap();
    compile_and_run_c(
        &c_p,
        &bin_p,
        &[tmp.path()],
        &["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
        &[],
        &[],
    );
}


#[test]
fn range_break_continue_out_probe_check_and_mcp_extensions() {
    let tmp = TempDir::new("erminea_step1to4");

    // 1. Reject host_spec field range that excludes zero (violates memset-0 init soundness)
    let bad_zero_range = tmp.path().join("bad_zero.spec.ermn");
    fs::write(
        &bad_zero_range,
        r#"
        (host_spec bad_zero
          (table T (cap 8) (field w i32 (range 1 100)))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc p (ctx rt) (read w) (params (i u32)) (returns i32)
              (requires { i < table_cap })
              (return { w[i] }))))
        "#,
    )
    .unwrap();
    let bad_z_out = Command::new(erminea_bin())
        .args(["prove-host"])
        .arg(&bad_zero_range)
        .output()
        .unwrap();
    assert!(
        !bad_z_out.status.success(),
        "range excluding 0 must be rejected statically"
    );

    // 2. Reject out-of-range write on `(range 0 100)` column & broken invariant at `(break)`
    let bad_write_and_break = tmp.path().join("bad_wb.spec.ermn");
    fs::write(
        &bad_write_and_break,
        r#"
        (host_spec bad_wb
          (table T (cap 8) (field x i32 (range 0 100)))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc oob_range (ctx rt) (write x) (params (i u32)) (returns void)
              (requires { i < table_cap })
              (set_col x i 101))
            (proc unsound_break (ctx rt) (params (n u32)) (returns u32)
              (requires { n <= 16 })
              (ensures { result == n })
              (var acc u32 0)
              (for k 0 n
                (invariant { acc == k })
                (when { k == 2 }
                  (break))
                (set_var acc { acc + 1 }))
              (return acc))))
        "#,
    )
    .unwrap();
    let bad_wb_out = Command::new(erminea_bin())
        .args(["prove-host"])
        .arg(&bad_write_and_break)
        .arg("--json")
        .output()
        .unwrap();
    assert!(!bad_wb_out.status.success());
    let bad_wb_stdout = String::from_utf8_lossy(&bad_wb_out.stdout);
    assert!(
        bad_wb_stdout.contains("range_integrity_write:x"),
        "expected range_integrity_write:x failure, got: {bad_wb_stdout}"
    );
    assert!(
        bad_wb_stdout.contains("ensures_postcondition"),
        "expected unsound break postcondition failure, got: {bad_wb_stdout}"
    );
    let chk_bad = Command::new(erminea_bin())
        .args(["check"])
        .arg(&bad_write_and_break)
        .arg("--json")
        .output()
        .unwrap();
    assert!(!chk_bad.status.success());
    let chk_bad_s = String::from_utf8_lossy(&chk_bad.stdout);
    assert!(
        chk_bad_s.contains("failed_obligations")
            && chk_bad_s.contains("oob_range")
            && chk_bad_s.contains("unsound_break"),
        "expected failed_obligations in check JSON, got: {chk_bad_s}"
    );

    // 2b. Reject conflicting `(range ...)` with `(enum)` / `(fk)` / `(protocol)` writes,
    //     and `(break)`/`(continue)` outside `(for ...)`.
    let static_rejects = [
        (
            "range_enum_conflict.spec.ermn",
            r#"(host_spec r_enum
              (enum E A B)
              (table T (cap 8) (field k u8 (enum E) (range 0 5)))
              (context rt (forbid alloc))
              (single_owner (target T)
                (proc p (ctx rt) (read k) (params (i u32)) (returns u8)
                  (requires { i < table_cap }) (return { k[i] }))))"#,
        ),
        (
            "range_fk_conflict.spec.ermn",
            r#"(host_spec r_fk
              (foreign_table Ft (cap 4) (field v u32))
              (table T (cap 8) (field f u32 (fk Ft) (range 0 4)))
              (context rt (forbid alloc))
              (single_owner (target T)
                (proc p (ctx rt) (read f) (params (i u32)) (returns u32)
                  (requires { i < table_cap }) (return { f[i] }))))"#,
        ),
        (
            "range_f32_inexact_const.spec.ermn",
            r#"(host_spec r_f32_inexact
              (const BIG_I u32 16777217)
              (table T (cap 8) (field g f32 (range 0 BIG_I)))
              (context rt (forbid alloc))
              (single_owner (target T)
                (proc p (ctx rt) (read g) (params (i u32)) (returns f32)
                  (requires { i < table_cap }) (return { g[i] }))))"#,
        ),
        (
            "range_proto_write.spec.ermn",
            r#"(host_spec r_proto
              (table T (cap 4) (field state u32) (field gen u32) (field x i32 (range 0 10)))
              (context rt (forbid alloc))
              (protocol P (target T) (state_field state) (gen_field gen) (proof_slots 2)
                (states Empty Ready)
                (step write_x (ctx rt) (from Empty) (to Ready) (write x))))"#,
        ),
        (
            "break_outside_for.spec.ermn",
            r#"(host_spec brk_out
              (context rt (forbid alloc))
              (single_owner (target none)
                (proc p (ctx rt) (params (x u32)) (returns u32) (break) (return x))))"#,
        ),
        (
            "continue_outside_for.spec.ermn",
            r#"(host_spec cont_out
              (context rt (forbid alloc))
              (single_owner (target none)
                (proc p (ctx rt) (params (x u32)) (returns u32) (continue) (return x))))"#,
        ),
    ];
    for (fname, src) in static_rejects {
        let p = tmp.path().join(fname);
        fs::write(&p, src).unwrap();
        let out = Command::new(erminea_bin())
            .args(["prove-host"])
            .arg(&p)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected static rejection for `{fname}`, stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2c. SMT rejection for `(break)` violating loop invariant and leaving `(out ...)` uninitialized
    let bad_break_inv_out = tmp.path().join("bad_brk_io.spec.ermn");
    fs::write(
        &bad_break_inv_out,
        r#"
        (host_spec bad_brk_io
          (context rt (forbid alloc))
          (single_owner (target none)
            (proc brk_inv (ctx rt) (params (n u32)) (returns u32)
              (requires { n <= 16 })
              (var acc u32 0)
              (for k 0 n
                (invariant { acc == k })
                (set_var acc { acc + 1 })
                (when { k == 2 }
                  (break)))
              (return acc))
            (proc brk_uninit (ctx rt) (params (n u32) (o (out u32))) (returns void)
              (requires { n <= 8 })
              (for k 0 n
                (max_iters 8)
                (when { k == 1 }
                  (break))
                (set_out o k)))))
        "#,
    )
    .unwrap();
    let bad_bio = Command::new(erminea_bin())
        .args(["prove-host"])
        .arg(&bad_break_inv_out)
        .arg("--json")
        .output()
        .unwrap();
    assert!(!bad_bio.status.success());
    let bad_bio_s = String::from_utf8_lossy(&bad_bio.stdout);
    assert!(
        bad_bio_s.contains("for_invariant_break"),
        "expected for_invariant_break, got: {bad_bio_s}"
    );
    assert!(
        bad_bio_s.contains("out_uninitialized_on_return:o"),
        "expected out_uninitialized_on_return:o, got: {bad_bio_s}"
    );

    // 3. Valid `(range lo hi)` (int + f32), `(break)`/`(continue)` (unrolled, inductive, nested),
    //    multi-output `(out ...)` determinism probe, C11 UBSan run, `erminea check` dir walk, and MCP extensions
    let check_dir = tmp.path().join("check_dir");
    fs::create_dir_all(&check_dir).unwrap();
    let good_spec = check_dir.join("good_ext.spec.ermn");
    fs::write(
        &good_spec,
        r#"
;; Multi-feature verification spec
(host_spec good_ext
  (const MAX_COORD i32 1000000)
  (table Grid (cap 16)
    (field x i32 (range -1000 MAX_COORD))
    (field w i32 (range 0 MAX_W))
    (field gain f32 (range 0.0 0.4999)))
  (const MAX_W i32 1000000)
  (context rt (forbid alloc lock syscall))
  (single_owner (target Grid)
    (proc divmod_exact (ctx rt)
      (params (a u32) (b u32) (out_q (out u32)) (out_r (out u32)))
      (returns void)
      (requires { b > 0 })
      (ensures  { out_q == a / b && out_r == a % b })
      (set_out out_q { a / b })
      (set_out out_r { a % b }))

    (proc out_under (ctx rt)
      (params (a u32) (out_v (out u32)))
      (returns u8)
      (requires { a < 100 })
      (ensures  { result == 1 && out_v >= a })
      (set_out out_v { a + 1 })
      (return 1))

    (proc span_right_edge (ctx rt)
      (read x w)
      (params (idx u32))
      (returns i32)
      (requires { idx < table_cap })
      (ensures  { result >= -1000 && result <= 2000000 })
      ;; No clamp_i32 needed: x and w ranges prevent i32 signed overflow!
      (return { x[idx] + w[idx] }))

    (proc scan_until_delim_inductive (ctx rt)
      (params (src (slice u8 len)) (len u32) (delim u8) (skip_ch u8) (out_count (out u32)))
      (returns u32)
      (requires { len <= 4096 })
      (ensures  { result <= len && out_count <= result })
      (var cur u32 0)
      (var cnt u32 0)
      (for step 0 len
        (invariant { cur == step && cur <= len && cnt <= cur })
        (let b u8 { src[step] })
        (when { b == delim }
          (break))
        (when { b == skip_ch }
          (set_var cur { step + 1 })
          (continue))
        (set_var cnt { cnt + 1 })
        (set_var cur { step + 1 }))
      (set_out out_count cnt)
      (return cur))

    (proc scan_unrolled_break (ctx rt)
      (params (src (slice u8 len)) (len u32))
      (returns u32)
      (requires { len <= 8 })
      (ensures  { result <= len })
      (var pos u32 0)
      (for i 0 len
        (max_iters 8)
        (when { src[i] == ':' }
          (break))
        (set_var pos { i + 1 }))
      (return pos))

    (proc scan_unrolled_continue (ctx rt)
      (params (src (slice u8 len)) (len u32) (skip_ch u8))
      (returns u32)
      (requires { len <= 4 })
      (ensures  { result <= len })
      (var kept u32 0)
      (for i 0 len
        (max_iters 4)
        (when { src[i] == skip_ch }
          (continue))
        (set_var kept { kept + 1 }))
      (return kept))

    (proc nested_for_ctrl (ctx rt)
      (params (rows u32) (cols u32))
      (returns u32)
      (requires { rows <= 4 && cols <= 4 })
      (ensures  { result <= 16 })
      (var total u32 0)
      (for r 0 rows
        (max_iters 4)
        (when { r == 2 }
          (continue))
        (for c 0 cols
          (max_iters 4)
          (when { c == 2 }
            (break))
          (set_var total { total + 1 })))
      (return total))))
"#,
    )
    .unwrap();

    // Broken companion schedule must FAIL `erminea check`, not be silently skipped!
    let comp_sched = check_dir.join("good_ext.sched.ermn");
    fs::write(&comp_sched, "(host_schedule broken").unwrap();
    let bad_sched_chk = Command::new(erminea_bin())
        .args(["check"])
        .arg(&check_dir)
        .args(["--no-probe", "--json"])
        .output()
        .unwrap();
    assert!(
        !bad_sched_chk.status.success(),
        "broken companion schedule must fail check, got: {}",
        String::from_utf8_lossy(&bad_sched_chk.stdout)
    );

    // Fix companion schedule, format via MCP `erminea_fmt`, and run `erminea_check` on directory
    fs::write(&comp_sched, "(host_schedule good_ext_soa (layout Grid (mode soa)))\n").unwrap();
    let spec_s = json_path(&good_spec);
    let sched_s = json_path(&comp_sched);
    let dir_s = json_path(&check_dir);
    let mcp_reqs = [
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"erminea_fmt","arguments":{{"paths":["{spec_s}","{sched_s}"]}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"erminea_check","arguments":{{"paths":["{dir_s}"],"fmt_check":true}}}}}}"#
        ),
    ];
    let mut mcp_child = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = mcp_child.stdin.take().unwrap();
        for r in &mcp_reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let mcp_out = mcp_child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let mcp_lines: Vec<&str> = std::str::from_utf8(&mcp_out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(mcp_lines.len(), 2);
    let r_check = parse_json(mcp_lines[1]).unwrap();
    assert_eq!(
        r_check
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonValue::as_bool),
        Some(false),
        "MCP erminea_check failed: {}",
        mcp_lines[1]
    );

    // Verify `probe` marks `divmod_exact` deterministic and `out_under` under_constrained
    let pr_out = Command::new(erminea_bin())
        .args(["probe"])
        .arg(&good_spec)
        .arg("--json")
        .output()
        .unwrap();
    assert!(pr_out.status.success());
    let pr_json = parse_json(&String::from_utf8_lossy(&pr_out.stdout)).unwrap();
    let items = pr_json.get("items").and_then(JsonValue::as_array).unwrap();
    let find_post_status = |pname: &str| -> String {
        items
            .iter()
            .find(|it| {
                it.get("name").and_then(JsonValue::as_str) == Some(pname)
                    && it.get("kind").and_then(JsonValue::as_str) == Some("proc_postcondition")
            })
            .and_then(|it| it.get("status"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string()
    };
    assert_eq!(find_post_status("proc::divmod_exact"), "deterministic");
    assert_eq!(find_post_status("proc::out_under"), "under_constrained");

    // Verify synthetic autotune handles `f32 (range 0.0 0.4999)` across all 4096 residues (hits 0xFFF)
    let f32_spec = tmp.path().join("f32_rng.spec.ermn");
    fs::write(
        &f32_spec,
        r#"(host_spec f32_rng
          (table G (cap 4096)
            (field gain f32 (range 0.0 0.4999)))
          (context rt (forbid alloc))
          (single_owner (target G)
            (pass touch (ctx rt) (read gain))))"#,
    )
    .unwrap();
    let f32_tune = Command::new(erminea_bin())
        .args(["autotune-host"])
        .arg(&f32_spec)
        .args(["--trials", "1", "--no-loop-tune", "--json"])
        .output()
        .unwrap();
    assert!(
        f32_tune.status.success(),
        "f32 range autotune failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&f32_tune.stdout),
        String::from_utf8_lossy(&f32_tune.stderr)
    );

    // Verify external autotune flags: reject `--build-cmd` without `--bench-cmd`,
    // reject non-finite metric (restoring previous header), and accept valid external bench.
    let ext_hdr = tmp.path().join("ext_tuned.h");
    fs::write(&ext_hdr, "/* prev */\n").unwrap();
    let bad_flags = Command::new(erminea_bin())
        .args(["autotune-host"])
        .arg(&good_spec)
        .args(["--build-cmd", "true", "--trials", "1", "--json"])
        .output()
        .unwrap();
    assert!(!bad_flags.status.success());

    let nan_tune = Command::new(erminea_bin())
        .args(["autotune-host"])
        .arg(&good_spec)
        .args(["--header-out"])
        .arg(&ext_hdr)
        .args([
            "--build-cmd",
            "echo build_ok",
            "--bench-cmd",
            "echo lat_us=nan",
            "--metric",
            "lat_us",
            "--trials",
            "1",
            "--no-loop-tune",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(!nan_tune.status.success());
    assert_eq!(fs::read_to_string(&ext_hdr).unwrap(), "/* prev */\n");

    let ext_ok = Command::new(erminea_bin())
        .args(["autotune-host"])
        .arg(&good_spec)
        .args(["--header-out"])
        .arg(&ext_hdr)
        .args([
            "--build-cmd",
            "echo build_ok",
            "--bench-cmd",
            "echo lat_us=1.25",
            "--metric",
            "lat_us",
            "--trials",
            "1",
            "--no-loop-tune",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        ext_ok.status.success(),
        "external autotune failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&ext_ok.stdout),
        String::from_utf8_lossy(&ext_ok.stderr)
    );
    let ext_json = parse_json(&String::from_utf8_lossy(&ext_ok.stdout)).unwrap();
    assert_eq!(
        ext_json.get("winner_score").and_then(JsonValue::as_f64),
        Some(1.25)
    );
    assert!(ext_json.get("winner").and_then(JsonValue::as_str).is_some());

    let ext_hdr_s = json_path(&ext_hdr);
    let mcp_metric_req = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"erminea_autotune_host","arguments":{{"spec_path":"{spec_s}","header_out":"{ext_hdr_s}","build_cmd":"echo build_ok","bench_cmd":"echo lat_us=1.5","metric":["lat_us"],"trials":1,"no_loop_tune":true}}}}}}"#
    );
    let mut mcp_metric_out = Vec::new();
    erminea_cli::mcp::handle_mcp_stream_with_options(
        mcp_metric_req.as_bytes(),
        &mut mcp_metric_out,
        true,
    )
    .expect("mcp autotune metric array");
    let mcp_metric_json = parse_json(std::str::from_utf8(&mcp_metric_out).unwrap()).unwrap();
    assert_eq!(
        mcp_metric_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonValue::as_bool),
        Some(false),
        "MCP erminea_autotune_host metric array failed: {}",
        String::from_utf8_lossy(&mcp_metric_out)
    );

    // Emit C11 header and run under clang -fsanitize=address,undefined
    let hdr_path = tmp.path().join("good_ext.h");
    let emit_out = Command::new(erminea_bin())
        .args(["emit-host-c"])
        .arg(&good_spec)
        .arg(&hdr_path)
        .output()
        .unwrap();
    assert!(emit_out.status.success());
    let hdr_text = fs::read_to_string(&hdr_path).unwrap();
    assert!(
        hdr_text.contains("ERMINEA_SLICE_HELPERS_DEFINED") && !hdr_text.contains("ERMINEA_GLUE_H"),
        "expected ERMINEA_SLICE_HELPERS_DEFINED and no ERMINEA_GLUE_H in emitted header"
    );

    let c_driver = tmp.path().join("driver.c");
    let bin_driver = exe_path(tmp.path(), "driver_bin");
    fs::write(
        &c_driver,
        r#"
#include <assert.h>
#include "good_ext.h"
int main(void) {
    Grid g;
    good_ext_init(&g);
    Grid_set_x(&g, 0u, -250);
    Grid_set_w(&g, 0u, 750);
    Grid_set_gain(&g, 0u, 0.4999f);
    assert(good_ext_proc_span_right_edge(&g, 0u) == 500);
    assert(Grid_get_gain(&g, 0u) <= 0.4999f);

    uint32_t q = 0u, r = 0u;
    good_ext_proc_divmod_exact(&g, 29u, 6u, &q, &r);
    assert(q == 4u && r == 5u);

    const uint8_t *empty_p = erminea_u8_slice(NULL, 0u);
    assert(empty_p != NULL && empty_p[0] == 0u);

    const uint8_t msg[] = "ab_cd:ef";
    uint32_t cnt = 0u;
    uint32_t stop = good_ext_proc_scan_until_delim_inductive(&g, msg, 8u, (uint8_t)':', (uint8_t)'_', &cnt);
    assert(stop == 5u && cnt == 4u);
    assert(good_ext_proc_scan_unrolled_break(&g, msg, 8u) == 5u);
    assert(good_ext_proc_scan_unrolled_continue(&g, msg, 4u, (uint8_t)'_') == 3u);
    /* rows=4 skips r==2 -> 3 rows; cols=4 breaks at c==2 -> 2 cols => 6 */
    assert(good_ext_proc_nested_for_ctrl(&g, 4u, 4u) == 6u);
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&c_driver)
        .arg("-o")
        .arg(&bin_driver)
        .output()
        .unwrap();
    assert!(
        cc.status.success(),
        "clang ASan/UBSan failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_driver).output().unwrap();
    assert!(run.status.success());
}

#[test]
fn host_proc_try_wrappers_fail_closed_under_asan_ubsan() {
    let tmp = TempDir::new("erminea_try_wrappers");

    // 1. Stateless: 0-arg scalar + scalar with OutScalar and Slice.
    let pure_spec = tmp.path().join("pure_codec.spec.ermn");
    let pure_hdr = tmp.path().join("pure_codec.h");
    fs::write(
        &pure_spec,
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
    let emit_pure = Command::new(erminea_bin())
        .args([
            "emit-host-c",
            pure_spec.to_str().unwrap(),
            pure_hdr.to_str().unwrap(),
        ])
        .output()
        .expect("emit pure_codec.h");
    assert!(
        emit_pure.status.success(),
        "pure emit-host-c failed:\n{}",
        String::from_utf8_lossy(&emit_pure.stderr)
    );

    // 2. Stateful void with table + FK.
    let fk_spec = tmp.path().join("tbl_fk.spec.ermn");
    let fk_sched = tmp.path().join("tbl_fk.sched.ermn");
    let fk_hdr = tmp.path().join("tbl_fk.h");
    fs::write(
        &fk_spec,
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
        &fk_sched,
        "(host_schedule tbl_fk_soa (layout MainTbl (mode soa)))\n",
    )
    .unwrap();
    let emit_fk = Command::new(erminea_bin())
        .args([
            "emit-host-c",
            fk_spec.to_str().unwrap(),
            fk_sched.to_str().unwrap(),
            fk_hdr.to_str().unwrap(),
        ])
        .output()
        .expect("emit tbl_fk.h");
    assert!(
        emit_fk.status.success(),
        "tbl_fk emit-host-c failed:\n{}",
        String::from_utf8_lossy(&emit_fk.stderr)
    );

    let c_driver = tmp.path().join("try_driver.c");
    let bin_driver = exe_path(tmp.path(), "try_driver");
    fs::write(
        &c_driver,
        r#"
#include <assert.h>
#include <stdint.h>
#include "pure_codec.h"
#include "tbl_fk.h"

int main(void) {
    /* 1. 0-arg scalar return */
    uint8_t tag = 0u;
    assert(pure_codec_try_magic_tag(&tag) && tag == 0xA5u);
    assert(pure_codec_try_magic_tag(NULL));

    /* 2. Scalar return with OutScalar + Slice */
    const uint8_t pkt[3] = { 0xA5u, 0x12u, 0x34u };
    uint16_t val = 0xBEEFu;
    uint8_t ret = 99u;
    assert(!pure_codec_try_parse_tagged_u16_be(pkt, 3u, NULL, &ret));
    assert(ret == 99u);
    assert(!pure_codec_try_parse_tagged_u16_be(NULL, 3u, &val, &ret));
    assert(val == 0xBEEFu && ret == 99u);
    assert(!pure_codec_try_parse_tagged_u16_be(pkt, 5000u, &val, &ret));
    assert(val == 0xBEEFu && ret == 99u);
    assert(pure_codec_try_parse_tagged_u16_be(pkt, 3u, &val, &ret));
    assert(ret == 1u && val == 0x1234u);
    val = 0u;
    assert(pure_codec_try_parse_tagged_u16_be(pkt, 3u, &val, NULL));
    assert(val == 0x1234u);

    /* 3. Void stateful table + FK */
    MainTbl tbl;
    Lut lut;
    tbl_fk_init(&tbl);
    Lut_init(&lut);
    Lut_set_val(&lut, 2u, 42u);
    assert(!tbl_fk_try_copy_from_lut(NULL, &lut, 3u, 2u));
    assert(!tbl_fk_try_copy_from_lut(&tbl, NULL, 3u, 2u));
    assert(!tbl_fk_try_copy_from_lut(&tbl, &lut, 16u, 2u));
    assert(!tbl_fk_try_copy_from_lut(&tbl, &lut, 3u, 8u));
    assert(MainTbl_get_dst(&tbl, 3u) == 0u);
    assert(tbl_fk_try_copy_from_lut(&tbl, &lut, 3u, 2u));
    assert(MainTbl_get_dst(&tbl, 3u) == 42u);
    return 0;
}
"#,
    )
    .unwrap();

    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&c_driver)
        .arg("-o")
        .arg(&bin_driver)
        .output()
        .expect("compile try wrapper driver");
    assert!(
        cc.status.success(),
        "clang -Wpedantic ASan/UBSan failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_driver).output().expect("run try wrapper driver");
    assert!(
        run.status.success(),
        "try wrapper driver failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn ctrl_c11_holds_fallback_reenter_preempt_watch_key_and_trace_asan_ubsan() {
    if !clang_available() {
        eprintln!("[SKIP] clang not available");
        return;
    }
    let tmp = TempDir::new("erminea_ctrl_c11");
    let ctrl_path = tmp.path().join("rhi_cfg_watch.ctrl.ermn");
    let hdr_path = tmp.path().join("rhi_cfg_watch_ctrl.h");
    fs::write(
        &ctrl_path,
        r#"
(ctrl rhi_cfg_watch
  (env FakeWatchEnv)
  (policy (watching bool))
  (region main
    (initial Stopped)
    (preempt Suspended (when fw_is_suspended)
      (policy (watching false)))
    (state Stopped
      (policy (watching false)))
    (state Watching
      (initial SameDir)
      (policy (watching true))
      (hold fd i32
        (acquire fw_open_fd)
        (release fw_close_fd)
        (on_fail Stopped))
      (hold wd_nom i32
        (acquire fw_add_nom (fd))
        (release fw_rm_wd (fd))
        (on_fail Stopped))
      (state SameDir)
      (state SymlinkTarget
        (hold wd_real i32
          (acquire fw_add_real (fd wd_nom))
          (release fw_rm_wd (fd))
          (on_fail SameDir))))
    (transitions
      (trans start (from Stopped) (to Watching))
      (trans watch_symlink (from SameDir) (to SymlinkTarget))
      (trans retarget (from SymlinkTarget) (reenter))
      (trans drop_symlink (from SymlinkTarget) (to SameDir))
      (trans stop (from Watching) (to Stopped))))
  (region pointer
    (initial Idle)
    (state Idle)
    (state Drag
      (scope (enter fw_cap_on) (exit fw_cap_off))
      (initial Pending)
      (state Pending)
      (state Active)))
  (watch_key focus_tok u32 (read fw_read_focus) (on_change fw_on_focus_change)))
"#,
    )
    .unwrap();

    let emit = Command::new(erminea_bin())
        .args([
            "emit-ctrl-c",
            ctrl_path.to_str().unwrap(),
            hdr_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run emit-ctrl-c");
    assert!(
        emit.status.success(),
        "emit-ctrl-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let ej = parse_json(&String::from_utf8_lossy(&emit.stdout)).expect("parse emit-ctrl-c json");
    assert_eq!(ej.get("smt_verified").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(ej.get("verification").and_then(JsonValue::as_str), Some("structural_static"));

    let driver = tmp.path().join("driver.c");
    let bin = exe_path(tmp.path(), "driver");
    fs::write(
        &driver,
        r#"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#define RHI_CFG_WATCH_TRACE 1

struct RhiCfgWatchCtrl;
typedef struct {
    const struct RhiCfgWatchCtrl *ctrl;
    bool suspended;
    bool fail_fd;
    bool fail_nom;
    bool alias_real_to_nom;
    uint32_t focus;
    int32_t open_fds;
    int32_t open_wds;
    int32_t cap_on;
    int32_t cap_off;
    int32_t focus_changes;
    int32_t next_fd;
    int32_t next_wd;
} FakeWatchEnv;

static inline bool fw_is_suspended(const FakeWatchEnv *e) { return e->suspended; }
static inline uint32_t fw_read_focus(const FakeWatchEnv *e) { return e->focus; }
static inline void fw_on_focus_change(FakeWatchEnv *e) { e->focus_changes++; }
static inline void fw_cap_on(FakeWatchEnv *e) { e->cap_on++; }
static inline void fw_cap_off(FakeWatchEnv *e) { e->cap_off++; }
static inline bool fw_open_fd(FakeWatchEnv *e, int32_t *out) {
    if (e->fail_fd) return false;
    *out = ++e->next_fd; e->open_fds++; return true;
}
static inline void fw_close_fd(FakeWatchEnv *e, int32_t fd) {
    assert(fd > 0); e->open_fds--;
}
static inline bool fw_add_nom(FakeWatchEnv *e, int32_t fd, int32_t *out) {
    assert(fd > 0);
    if (e->fail_nom) return false;
    *out = ++e->next_wd; e->open_wds++; return true;
}
static inline bool fw_add_real(FakeWatchEnv *e, int32_t fd, int32_t wd_nom, int32_t *out) {
    assert(fd > 0 && wd_nom > 0);
    if (e->alias_real_to_nom) return false;
    *out = ++e->next_wd; e->open_wds++; return true;
}
static inline void fw_rm_wd(FakeWatchEnv *e, int32_t fd, int32_t wd) {
    assert(fd > 0 && wd > 0); e->open_wds--;
}

#include "rhi_cfg_watch_ctrl.h"

int main(void) {
    FakeWatchEnv env = {0};
    RhiCfgWatchCtrl c;
    rhi_cfg_watch_init(&c, &env);
    assert(rhi_cfg_watch_main(&c, &env) == RHI_CFG_WATCH_MAIN_STOPPED);
    assert(rhi_cfg_watch_held_fd(&c) == NULL && rhi_cfg_watch_held_wd_nom(&c) == NULL && rhi_cfg_watch_held_wd_real(&c) == NULL);
    assert(!rhi_cfg_watch_policy(&c, &env)->watching);

    /* Fail wd_nom -> unwinds fd cleanly back to Stopped */
    env.fail_nom = true;
    assert(rhi_cfg_watch_start(&c, &env) == RHI_CFG_WATCH_ERR_ACQUIRE_FAILED);
    assert(c.main == RHI_CFG_WATCH_MAIN_STOPPED && env.open_fds == 0 && env.open_wds == 0);
    assert(rhi_cfg_watch_held_fd(&c) == NULL);

    /* Start ok -> SameDir */
    env.fail_nom = false;
    assert(rhi_cfg_watch_start(&c, &env) == RHI_CFG_WATCH_OK);
    assert(rhi_cfg_watch_main_in_watching(&c, &env) && env.open_fds == 1 && env.open_wds == 1);
    assert(rhi_cfg_watch_held_fd(&c) != NULL && *rhi_cfg_watch_held_fd(&c) > 0);
    assert(rhi_cfg_watch_held_wd_nom(&c) != NULL && *rhi_cfg_watch_held_wd_nom(&c) > 0);
    assert(rhi_cfg_watch_held_wd_real(&c) == NULL);

    /* Enter SymlinkTarget -> reenter -> alias failure keeps parent fd & wd_nom alive! */
    assert(rhi_cfg_watch_watch_symlink(&c, &env) == RHI_CFG_WATCH_OK);
    assert(env.open_wds == 2);
    assert(rhi_cfg_watch_held_wd_real(&c) != NULL && *rhi_cfg_watch_held_wd_real(&c) > 0);
    assert(rhi_cfg_watch_retarget(&c, &env) == RHI_CFG_WATCH_OK);
    assert(env.open_fds == 1 && env.open_wds == 2);
    env.alias_real_to_nom = true;
    assert(rhi_cfg_watch_retarget(&c, &env) == RHI_CFG_WATCH_ERR_ACQUIRE_FAILED);
    assert(c.main == RHI_CFG_WATCH_MAIN_SAME_DIR && env.open_fds == 1 && env.open_wds == 1);
    assert(rhi_cfg_watch_held_wd_real(&c) == NULL);

    /* Preempt rising/falling + ERR_PREEMPTED lock + watch_key change */
    env.suspended = true;
    env.focus = 7u;
    assert(rhi_cfg_watch_reconcile(&c, &env) == RHI_CFG_WATCH_OK);
    assert(rhi_cfg_watch_main(&c, &env) == RHI_CFG_WATCH_MAIN_SUSPENDED);
    assert(!rhi_cfg_watch_policy(&c, &env)->watching);
    assert(env.open_fds == 0 && env.open_wds == 0 && env.focus_changes == 1);
    assert(rhi_cfg_watch_held_fd(&c) == NULL);
    assert(rhi_cfg_watch_start(&c, &env) == RHI_CFG_WATCH_ERR_PREEMPTED);
    assert(rhi_cfg_watch_held_fd(&c) == NULL && env.open_fds == 0 && env.open_wds == 0);
    env.suspended = false;
    assert(rhi_cfg_watch_reconcile(&c, &env) == RHI_CFG_WATCH_OK);
    assert(c.main == RHI_CFG_WATCH_MAIN_STOPPED);
    env.suspended = true;
    assert(rhi_cfg_watch_reconcile(&c, &env) == RHI_CFG_WATCH_OK);

    /* -Wswitch with zero default: */
    int seen = 0;
    switch (rhi_cfg_watch_main(&c, &env)) {
    case RHI_CFG_WATCH_MAIN_STOPPED: seen = 1; break;
    case RHI_CFG_WATCH_MAIN_SAME_DIR: seen = 2; break;
    case RHI_CFG_WATCH_MAIN_SYMLINK_TARGET: seen = 3; break;
    case RHI_CFG_WATCH_MAIN_SUSPENDED: seen = 4; break;
    }
    assert(seen == 4 && c._trace_seq > 0u);

    /* Implicit goto on composite region must NOT bounce parent scope */
    assert(rhi_cfg_watch_goto_pending(&c, &env) == RHI_CFG_WATCH_OK);
    assert(env.cap_on == 1 && env.cap_off == 0);
    assert(rhi_cfg_watch_goto_active(&c, &env) == RHI_CFG_WATCH_OK);
    assert(env.cap_on == 1 && env.cap_off == 0);
    assert(rhi_cfg_watch_goto_idle(&c, &env) == RHI_CFG_WATCH_OK);
    assert(env.cap_on == 1 && env.cap_off == 1);

    /* Idempotent shutdown */
    assert(rhi_cfg_watch_shutdown(&c, &env) == RHI_CFG_WATCH_OK);
    assert(rhi_cfg_watch_shutdown(&c, &env) == RHI_CFG_WATCH_OK);
    return 0;
}
"#,
    )
    .unwrap();

    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wswitch",
                "-Wpedantic",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&driver)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile ctrl C11 driver");
    assert!(
        cc.status.success(),
        "clang -Wpedantic -Wswitch ASan/UBSan failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin).output().expect("run ctrl C11 driver");
    assert!(
        run.status.success(),
        "ctrl C11 driver failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

fn wasm_has_import_section(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || &bytes[0..4] != b"\0asm" {
        return true;
    }
    let mut pos = 8usize;
    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let mut size = 0usize;
        let mut shift = 0u32;
        loop {
            if pos >= bytes.len() {
                return true;
            }
            let b = bytes[pos];
            pos += 1;
            size |= ((b & 0x7f) as usize) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        if sec_id == 2 && size > 0 {
            return true;
        }
        pos = pos.saturating_add(size);
    }
    false
}

#[test]
fn emit_host_c_and_wasm_i64_f64_under_ubsan() {
    let tmp = TempDir::new("erminea_i64_f64");
    let spec_path = tmp.path().join("wide_num.spec.ermn");
    let hdr_path = tmp.path().join("wide_num.h");
    let wasm_path = tmp.path().join("wide_num.wasm");
    let driver = tmp.path().join("driver.c");
    let bin = exe_path(tmp.path(), "driver");

    fs::write(
        &spec_path,
        r#"
        (host_spec wide_num
          (const I64_MIN_C i64 -9223372036854775808)
          (const LIM_NEG i64 -9223372036854775808)
          (const LIM_POS i64 9223372036854775807)
          (const EPS_F64 f64 1e-12)
          (const SEC_NEG f64 -86400.0)
          (const SEC_POS f64 86400.0)
          (table WideTbl
            (cap 4)
            (field off_i64 i64 (range LIM_NEG LIM_POS))
            (field ts_f64  f64 (range SEC_NEG SEC_POS)))
          (context rt (forbid alloc lock syscall))
          (single_owner (target WideTbl)
            (proc step_wide (ctx rt)
              (write off_i64 ts_f64)
              (params
                (idx u32)
                (in_i64 (slice i64 ilen)) (ilen u32)
                (in_f64 (slice f64 flen)) (flen u32)
                (div_by i64)
                (out_i64 (out i64))
                (out_f64 (out f64)))
              (returns void)
              (requires { idx < 4 && ilen >= 1 && flen >= 1 && in_f64[0] >= SEC_NEG && in_f64[0] <= SEC_POS })
              (let a i64 { in_i64[0] })
              (let neg_a i64 { neg(a) })
              (let abs_a i64 { abs(a) })
              (let q i64 { if div_by == 0 || (a == I64_MIN_C && div_by == -1) { abs_a } else { a / div_by } })
              (set_col off_i64 idx q)
              (let x f64 { in_f64[0] })
              (let precise f64 { clamp(x + EPS_F64, SEC_NEG, SEC_POS) })
              (set_col ts_f64 idx precise)
              (set_out out_i64 { neg_a })
              (set_out out_f64 { precise }))))
        "#,
    )
    .unwrap();

    let emit_c = Command::new(erminea_bin())
        .args(["emit-host-c"])
        .arg(&spec_path)
        .arg(&hdr_path)
        .output()
        .expect("run emit-host-c");
    assert!(
        emit_c.status.success(),
        "emit-host-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit_c.stdout),
        String::from_utf8_lossy(&emit_c.stderr)
    );

    fs::write(
        &driver,
        r#"
#include "wide_num.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

int main(void) {
    WideTbl tbl;
    wide_num_init(&tbl);

    const int64_t i_vals[1] = { INT64_MIN };
    const double f_vals[1] = { 1.0 };
    int64_t out_i = 0;
    double out_f = 0.0;

    /* Valid call with INT64_MIN and div_by=-1 must not trigger UBSan */
    assert(wide_num_try_step_wide(&tbl, 0u, i_vals, 1u, f_vals, 1u, -1LL, &out_i, &out_f));
    assert(out_i == INT64_MIN);
    assert(WideTbl_get_off_i64(&tbl, 0u) == INT64_MIN);
    assert(out_f > 1.0);
    assert(WideTbl_get_ts_f64(&tbl, 0u) == 1.0 + 1e-12);

    /* Non-finite slice? Check NaN/Inf rejection on scalar via separate check, and NULL out rejection */
    assert(!wide_num_try_step_wide(&tbl, 0u, i_vals, 1u, f_vals, 1u, 1LL, NULL, &out_f));
    assert(!wide_num_try_step_wide(&tbl, 4u, i_vals, 1u, f_vals, 1u, 1LL, &out_i, &out_f));
    assert(!wide_num_req_step_wide(&tbl, 0u, i_vals, 0u, f_vals, 1u, 1LL));

    /* Normal signed division */
    const int64_t i_pos[1] = { -15LL };
    assert(wide_num_try_step_wide(&tbl, 1u, i_pos, 1u, f_vals, 1u, 3LL, &out_i, &out_f));
    assert(out_i == 15LL);
    assert(WideTbl_get_off_i64(&tbl, 1u) == -5LL);
    return 0;
}
"#,
    )
    .unwrap();

    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&driver)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile i64/f64 C11 driver");
    assert!(
        cc.status.success(),
        "clang -Wpedantic ASan/UBSan failed for i64/f64:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin).output().expect("run i64/f64 C11 driver");
    assert!(
        run.status.success(),
        "i64/f64 C11 driver failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );

    /* Separate check for scalar f64 NaN/Inf rejection in <spec>_req_ and <spec>_try_ */
    let scalar_spec = tmp.path().join("wide_scalar.spec.ermn");
    let scalar_hdr = tmp.path().join("wide_scalar.h");
    let scalar_drv = tmp.path().join("scalar_drv.c");
    let scalar_bin = exe_path(tmp.path(), "scalar_drv");
    fs::write(
        &scalar_spec,
        r#"
        (host_spec wide_scalar
          (context rt (forbid alloc lock syscall))
          (single_owner
            (proc bump_f64 (ctx rt)
              (params (x f64))
              (returns f64)
              (return { x + 1.0 }))))
        "#,
    )
    .unwrap();
    let emit_sc = Command::new(erminea_bin())
        .args(["emit-host-c"])
        .arg(&scalar_spec)
        .arg(&scalar_hdr)
        .output()
        .expect("emit wide_scalar.h");
    assert!(emit_sc.status.success());
    fs::write(
        &scalar_drv,
        r#"
#include "wide_scalar.h"
#include <assert.h>
#include <math.h>

int main(void) {
    double out = 0.0;
    assert(!wide_scalar_req_bump_f64(NAN));
    assert(!wide_scalar_req_bump_f64(INFINITY));
    assert(!wide_scalar_req_bump_f64(-INFINITY));
    assert(!wide_scalar_try_bump_f64(NAN, &out));
    assert(!wide_scalar_try_bump_f64(INFINITY, &out));
    assert(wide_scalar_try_bump_f64(1e-12, &out));
    assert(out > 1.0);
    return 0;
}
"#,
    )
    .unwrap();
    let cc_sc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&scalar_drv)
        .arg("-o")
        .arg(&scalar_bin)
        .output()
        .expect("compile wide_scalar driver");
    assert!(
        cc_sc.status.success(),
        "clang failed for wide_scalar:\n{}",
        String::from_utf8_lossy(&cc_sc.stderr)
    );
    let run_sc = Command::new(&scalar_bin).output().expect("run wide_scalar driver");
    assert!(run_sc.status.success());

    /* Verify freestanding wasm32 compilation with 0 imports */
    if clang_supports_wasm32() {
        let emit_w = Command::new(erminea_bin())
            .args(["emit-host-wasm"])
            .arg(&spec_path)
            .arg(&wasm_path)
            .arg("--json")
            .output()
            .expect("run emit-host-wasm");
        assert!(
            emit_w.status.success(),
            "emit-host-wasm failed for i64/f64:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&emit_w.stdout),
            String::from_utf8_lossy(&emit_w.stderr)
        );
        let wasm_bytes = fs::read(&wasm_path).expect("read wide_num.wasm");
        assert!(
            !wasm_has_import_section(&wasm_bytes),
            "wide_num.wasm must have zero imports"
        );
    } else {
        eprintln!("[SKIP] clang lacks wasm32 target support");
    }
}

#[test]
fn init_embed_and_sync_manifest_end_to_end() {
    let tmp = TempDir::new("erminea_embed_sync");

    // 1. Pre-populated repository: existing Makefile & .gitignore must not be clobbered.
    let embed_dir = tmp.path().join("my_host_repo");
    fs::create_dir_all(&embed_dir).unwrap();
    fs::write(embed_dir.join("Makefile"), "all:\n\t@echo existing\n").unwrap();
    fs::write(embed_dir.join(".gitignore"), "build/\n").unwrap();

    let init_out = Command::new(erminea_bin())
        .args(["init", "--embed", "--template", "host", "--name", "demo_host", "--umbrella", "generated/demo_all.h", "--sync", "--json"])
        .arg(&embed_dir)
        .output()
        .expect("run erminea init --embed --sync");
    assert!(
        init_out.status.success(),
        "init --embed --sync failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&init_out.stdout),
        String::from_utf8_lossy(&init_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(embed_dir.join("Makefile")).unwrap(),
        "all:\n\t@echo existing\n"
    );
    assert!(!embed_dir.join("src/main.c").exists());
    let gi = fs::read_to_string(embed_dir.join(".gitignore")).unwrap();
    assert!(gi.contains("build/") && gi.contains(".erminea-cache/"));
    assert!(embed_dir.join("generated/demo_host.h").is_file());
    assert!(embed_dir.join("generated/demo_all.h").is_file());

    // Re-running init --embed --force keeps `.erminea-cache/` idempotent (appears once).
    let init_again = Command::new(erminea_bin())
        .args(["init", "--embed", "--template", "host", "--name", "demo_host", "--force"])
        .arg(&embed_dir)
        .output()
        .expect("re-run init --embed");
    assert!(init_again.status.success());
    let gi2 = fs::read_to_string(embed_dir.join(".gitignore")).unwrap();
    assert_eq!(gi2.matches(".erminea-cache/").count(), 1);

    // Generated header compiles cleanly under strict C11.
    let drv = embed_dir.join("drv.c");
    fs::write(&drv, "#include \"generated/demo_host.h\"\nint main(void) { DemoHostTable t; demo_host_init(&t); return 0; }\n").unwrap();
    let cc = Command::new("clang")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&embed_dir)
        .arg(&drv)
        .arg("-o")
        .arg(exe_path(&embed_dir, "drv"))
        .output()
        .expect("clang compile generated header");
    assert!(cc.status.success(), "clang failed:\n{}", String::from_utf8_lossy(&cc.stderr));

    // `sync --check` succeeds when fresh and fails on drift.
    let chk_ok = Command::new(erminea_bin())
        .args(["sync", "--check", "--json"])
        .arg(&embed_dir)
        .output()
        .expect("sync --check ok");
    assert!(chk_ok.status.success(), "sync --check failed:\n{}", String::from_utf8_lossy(&chk_ok.stdout));

    // `erminea check --fmt-check` accepts the manifest itself.
    let fmt_chk = Command::new(erminea_bin())
        .args(["check", "--fmt-check", "--forbid-assumed", "--json"])
        .arg(embed_dir.join("erminea.ermn"))
        .output()
        .expect("check manifest");
    assert!(
        fmt_chk.status.success(),
        "check manifest --fmt-check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&fmt_chk.stdout),
        String::from_utf8_lossy(&fmt_chk.stderr)
    );

    let orig_hdr = fs::read_to_string(embed_dir.join("generated/demo_host.h")).unwrap();
    fs::write(embed_dir.join("generated/demo_host.h"), format!("{orig_hdr}\n/* drift */\n")).unwrap();
    let chk_drift = Command::new(erminea_bin())
        .args(["sync", "--check"])
        .arg(&embed_dir)
        .output()
        .expect("sync --check drift");
    assert!(!chk_drift.status.success(), "expected sync --check to reject drifted header");

    // 2. Multi-target manifest: stateful host_c (missing sched auto-autotuned) + stateless host_c + ctrl_c + umbrella_c.
    let multi = tmp.path().join("multi_repo");
    fs::create_dir_all(multi.join("spec")).unwrap();
    fs::write(
        multi.join("spec/state.spec.ermn"),
        r#"(host_spec st_mod
  (table StTbl (cap 64) (field a u32) (field b u32))
  (context rt (forbid alloc lock syscall))
  (single_owner (target StTbl)
    (proc inc_a (ctx rt) (write a) (params (i u32)) (returns void)
      (requires { i < 64 && a[i] < 1000 })
      (set_col a i { a[i] + 1 }))))
"#,
    ).unwrap();
    fs::write(
        multi.join("spec/pure.spec.ermn"),
        r#"(host_spec pure_mod
  (context rt (forbid alloc lock syscall))
  (single_owner
    (proc add_sat (ctx rt) (params (x u32) (y u32)) (returns u32)
      (requires { x <= 100 && y <= 100 })
      (ensures { result == x + y })
      (return { x + y }))))
"#,
    ).unwrap();
    fs::write(
        multi.join("spec/ui.ctrl.ermn"),
        r#"(ctrl ui_ctrl
  (env ui_env)
  (region main (initial Idle)
    (state Idle)
    (state Active)
    (transitions
      (trans go (from Idle) (to Active))
      (trans back (from Active) (to Idle)))))
"#,
    ).unwrap();
    fs::write(
        multi.join("spec/act.spec.ermn"),
        r#"(spec act_mod
  (table ActTbl (key id u32) (capacity 8) (col val u32 (range 0 100)))
  (state count u32 (init 0) (range 0 8))
  (invariant count_ok (<= count 8))
  (action inc_count (table ActTbl)
    (params (slot u32 (range 0 7)))
    (requires (and (< count 8) (< slot capacity)))
    (set_col val slot 1)
    (set_state count (+ count 1))
    (verify proved)))
"#,
    ).unwrap();
    fs::write(
        multi.join("erminea.ermn"),
        r#"(erminea_project multi_demo
  (forbid_assumed true)
  (actions_c "spec/act.spec.ermn" (out "generated/act_mod.h"))
  (host_c "spec/state.spec.ermn"
    (sched "sched/state.sched.ermn")
    (out "generated/st_mod.h")
    (autotune (trials 1) (loop_tune false)))
  (host_c "spec/pure.spec.ermn" (out "generated/pure_mod.h"))
  (ctrl_c "spec/ui.ctrl.ermn" (out "generated/ui_ctrl.h"))
  (umbrella_c
    (out "generated/multi_all.h")
    (include "act_mod.h" "st_mod.h" "pure_mod.h" "ui_ctrl.h")))
"#,
    ).unwrap();

    let multi_sync = Command::new(erminea_bin())
        .args(["sync", "--json"])
        .arg(&multi)
        .output()
        .expect("multi sync");
    assert!(
        multi_sync.status.success(),
        "multi sync failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&multi_sync.stdout),
        String::from_utf8_lossy(&multi_sync.stderr)
    );
    assert!(multi.join("generated/act_mod.h").is_file());
    assert!(multi.join("sched/state.sched.ermn").is_file());
    assert!(multi.join("generated/st_mod.h").is_file());
    assert!(multi.join("generated/pure_mod.h").is_file());
    assert!(multi.join("generated/ui_ctrl.h").is_file());
    let umb = fs::read_to_string(multi.join("generated/multi_all.h")).unwrap();
    assert!(
        umb.contains("#ifndef MULTI_ALL_H")
            && umb.contains("#include \"act_mod.h\"")
            && umb.contains("#include \"ui_ctrl.h\"")
    );
    let act_drv = multi.join("act_drv.c");
    fs::write(
        &act_drv,
        "#include \"generated/act_mod.h\"\nint main(void) { uint32_t v[8] = {0}; act_mod_columns c = { .val = v }; act_mod_state s = act_mod_state_init(); return act_mod_action_inc_count(&s, &c, 8u, 0u) && s.count == 1u && v[0] == 1u ? 0 : 1; }\n",
    ).unwrap();
    let act_cc = Command::new("clang")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&multi)
        .arg(&act_drv)
        .arg("-o")
        .arg(exe_path(&multi, "act_drv"))
        .output()
        .expect("compile act_drv");
    assert!(act_cc.status.success(), "clang failed for act_mod.h:\n{}", String::from_utf8_lossy(&act_cc.stderr));
    assert!(Command::new(exe_path(&multi, "act_drv")).status().unwrap().success());

    let multi_chk = Command::new(erminea_bin())
        .args(["sync", "--check"])
        .arg(&multi)
        .output()
        .expect("multi sync --check");
    assert!(
        multi_chk.status.success(),
        "multi sync --check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&multi_chk.stdout),
        String::from_utf8_lossy(&multi_chk.stderr)
    );

    // 3. Bundle template + MCP `erminea_init` / `erminea_sync` flow.
    let bundle_dir = tmp.path().join("bundle_repo");
    fs::create_dir_all(&bundle_dir).unwrap();
    let mcp_req = format!(
        "{}\n{}\n",
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_init\",\"arguments\":{{\"target_dir\":\"{}\",\"embed\":true,\"template\":\"stateless\",\"name\":\"mcp_pure\",\"sync\":true}}}}}}",
            json_path(&bundle_dir)
        ),
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_sync\",\"arguments\":{{\"path\":\"{}\",\"check\":true}}}}}}",
            json_path(&bundle_dir)
        ),
    );
    let mut mcp_out = Vec::new();
    erminea_cli::handle_mcp_stream(mcp_req.as_bytes(), &mut mcp_out).expect("mcp init/sync");
    let mcp_s = String::from_utf8(mcp_out).unwrap();
    assert!(
        !mcp_s.contains("\"isError\":true"),
        "MCP init/sync returned error:\n{mcp_s}"
    );
    assert!(bundle_dir.join("generated/mcp_pure.h").is_file());

    // Bundle template sync + --check (requires MLIR toolchain)
    if erminea_ir::probe_mlir_toolchain().0.is_some() {
        let bdir = tmp.path().join("kern_repo");
        let binit = Command::new(erminea_bin())
            .args(["init", "--embed", "--template", "bundle", "--name", "demo_kern", "--sync", "--json"])
            .arg(&bdir)
            .output()
            .expect("bundle init --sync");
        assert!(
            binit.status.success(),
            "bundle init --sync failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&binit.stdout),
            String::from_utf8_lossy(&binit.stderr)
        );
        let bchk = Command::new(erminea_bin())
            .args(["sync", "--check"])
            .arg(&bdir)
            .output()
            .expect("bundle sync --check");
        assert!(
            bchk.status.success(),
            "bundle sync --check failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&bchk.stdout),
            String::from_utf8_lossy(&bchk.stderr)
        );
        assert!(bdir.join("generated/erminea_bundle/demo_kern_bundle.h").is_file());
        assert!(bdir.join("web/erminea/demo_kern_simd128.wasm").is_file());
        assert!(bdir.join("web/erminea/demo_kern_gpu.wgsl").is_file());
    } else {
        eprintln!("[SKIP] MLIR toolchain unavailable for bundle template sync test");
    }
}

#[test]
fn experimental_lens_c11_cpp17_sanitizers_and_cli_mcp() {
    let tmp = TempDir::new("erminea_lens_e2e");
    let lens_dir = tmp.path().join("spec");
    fs::create_dir_all(&lens_dir).unwrap();
    let lens_path = lens_dir.join("ermn_frame.lens.ermn");
    let hdr_path = tmp.path().join("generated/ermn_frame.h");
    let manifest_path = tmp.path().join("erminea.ermn");

    let lens_src = r#"(lens_module ermn_frame
  (enum OpKind u32
    (OP_PING 0x80000001)
    (OP_ACK 0x80000002))
  (bitflags FrameFlags u8
    (F_SYNC 0x01)
    (F_COMP 0x02))
  (lens FrameHeader
    (seq
      (_magic (bytes_hex "8945524d"))
      (version (u8_in 1 1))
      (flags (as_bitflags FrameFlags u8))
      (op (as_enum OpKind u32_le))
      (_rsv (quotient (bytes 2) (default_hex "0000")))))
  (lens TlvEntry
    (alt
      (branch Metric
        (seq
          (_tag (const_u8 0x01))
          (val u32_le)))
      (branch Gain
        (seq
          (_tag (const_u8 0x02))
          (gain f32_le_finite)))
      (branch Blob
        (seq
          (_tag (const_u8 0x03))
          (data (dep_slice u16_le (max_len 256)))))))
  (lens Packet
    (seq
      (hdr FrameHeader)
      (payload
        (alt
          (branch Heartbeat
            (seq
              (_tag (const_u8 0x00))
              (seq_no u32_le)))
          (branch DataChunk
            (seq
              (_tag (const_u8 0x01))
              (_aln (align_pad 4 (fill 0x00)))
              (data (dep_slice u16_le (max_len 256)))))
          (branch ParamBatch
            (seq
              (_tag (const_u8 0x02))
              (items (dep_array u8 (max_count 8) u32_le))))
          (branch TlvFrame
            (seq
              (_tag (const_u8 0x03))
              (body
                (length_prefixed u16_le
                  (dep_array u8 (max_count 8) TlvEntry))))))))))
"#;
    fs::write(&lens_path, lens_src).unwrap();

    // 1. Format check passes and idempotent
    let fmt_out = Command::new(erminea_bin())
        .args(["fmt", "--stdout"])
        .arg(&lens_path)
        .output()
        .expect("run erminea fmt");
    assert!(
        fmt_out.status.success(),
        "fmt failed: {}",
        String::from_utf8_lossy(&fmt_out.stderr)
    );
    fs::write(&lens_path, &fmt_out.stdout).unwrap();
    let fmt_chk = Command::new(erminea_bin())
        .args(["fmt", "--check"])
        .arg(&lens_path)
        .output()
        .expect("run erminea fmt --check");
    assert!(fmt_chk.status.success(), "fmt --check failed");

    // 2. emit-lens-c --json
    let emit = Command::new(erminea_bin())
        .args(["emit-lens-c"])
        .arg(&lens_path)
        .arg(&hdr_path)
        .arg("--json")
        .output()
        .expect("run emit-lens-c");
    assert!(
        emit.status.success(),
        "emit-lens-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let ej = parse_json(&String::from_utf8_lossy(&emit.stdout)).unwrap();
    assert_eq!(ej.get("ok").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(ej.get("experimental").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(ej.get("smt_verified").and_then(JsonValue::as_bool), Some(true));

    // 3. erminea check --json on lens-only directory
    let chk = Command::new(erminea_bin())
        .args(["check", "--fmt-check", "--json"])
        .arg(tmp.path())
        .output()
        .expect("run erminea check");
    assert!(
        chk.status.success(),
        "check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    let cj = parse_json(&String::from_utf8_lossy(&chk.stdout)).unwrap();
    assert_eq!(cj.get("checked_lenses").and_then(JsonValue::as_i64), Some(1));

    // 4. erminea sync + --check with (lens_c ...)
    fs::write(
        &manifest_path,
        "(erminea_project lens_demo\n  (lens_c \"spec/ermn_frame.lens.ermn\" (out \"generated/ermn_frame.h\")))\n",
    )
    .unwrap();
    let sync_chk = Command::new(erminea_bin())
        .args(["sync", "--check", "--json"])
        .arg(&manifest_path)
        .output()
        .expect("run sync --check");
    assert!(
        sync_chk.status.success(),
        "sync --check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&sync_chk.stdout),
        String::from_utf8_lossy(&sync_chk.stderr)
    );

    // 5. MCP erminea_emit_lens_c
    let mcp_hdr = tmp.path().join("generated/ermn_frame_mcp.h");
    let mcp_req = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"erminea_emit_lens_c\",\"arguments\":{{\"lens_path\":\"{}\",\"out_path\":\"{}\"}}}}}}\n",
        json_path(&lens_path),
        json_path(&mcp_hdr)
    );
    let mut mcp_child = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn mcp");
    mcp_child
        .stdin
        .take()
        .unwrap()
        .write_all(mcp_req.as_bytes())
        .unwrap();
    let mcp_out = mcp_child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let mcp_s = String::from_utf8_lossy(&mcp_out.stdout);
    assert!(mcp_s.contains("\"isError\":false"), "mcp err: {mcp_s}");
    assert!(mcp_hdr.is_file());

    // 6. C11 ASan/UBSan + -Wpedantic driver verifying PutGet, GetPut, canon idempotence, aliasing, NULL sizing, ERR_INVALID_VAL
    let c_driver = tmp.path().join("test_lens.c");
    let c_bin = exe_path(tmp.path(), "test_lens_c11");
    fs::write(
        &c_driver,
        r#"#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ermn_frame.h"

int main(void) {
    uint8_t payload[5] = { 'H', 'e', 'l', 'l', 'o' };
    ErmnFramePacket p;
    memset(&p, 0, sizeof(p));
    p.hdr.version = 1u;
    p.hdr.flags = ERMN_FRAME_FRAME_FLAGS_F_SYNC;
    p.hdr.op = ERMN_FRAME_OP_KIND_OP_PING;
    p.payload.tag = ERMN_FRAME_PACKET_PAYLOAD_TLV_FRAME;
    p.payload.as.tlv_frame.body.count = 3u;
    p.payload.as.tlv_frame.body.items[0].tag = ERMN_FRAME_TLV_ENTRY_METRIC;
    p.payload.as.tlv_frame.body.items[0].as.metric.val = 0x12345678u;
    p.payload.as.tlv_frame.body.items[1].tag = ERMN_FRAME_TLV_ENTRY_GAIN;
    p.payload.as.tlv_frame.body.items[1].as.gain.gain = 1.25f;
    p.payload.as.tlv_frame.body.items[2].tag = ERMN_FRAME_TLV_ENTRY_BLOB;
    p.payload.as.tlv_frame.body.items[2].as.blob.data.ptr = payload;
    p.payload.as.tlv_frame.body.items[2].as.blob.data.len = 5u;

    /* NULL sizing query */
    uint32_t written = 99u, needed = 0u;
    ErmnFrameLensStatus st = ermn_frame_packet_emit(&p, NULL, 0u, &written, &needed);
    assert(st == ERMN_FRAME_LENS_ERR_NEED_GROW);
    assert(written == 0u && needed > 16u && needed < 128u);

    /* Short buffer leaves canary untouched */
    uint8_t short_buf[16];
    memset(short_buf, 0xAA, sizeof(short_buf));
    uint32_t needed2 = 0u;
    st = ermn_frame_packet_emit(&p, short_buf, 4u, &written, &needed2);
    assert(st == ERMN_FRAME_LENS_ERR_NEED_GROW);
    assert(needed2 == needed && short_buf[0] == 0xAA && short_buf[3] == 0xAA);

    /* Full emit + PutGet */
    uint8_t wire[128];
    memset(wire, 0xCC, sizeof(wire));
    st = ermn_frame_packet_emit(&p, wire, sizeof(wire), &written, &needed2);
    assert(st == ERMN_FRAME_LENS_OK && written == needed);

    ErmnFramePacket parsed;
    /* Fill with garbage to prove parse zeroes padding and tail items */
    memset(&parsed, 0xEE, sizeof(parsed));
    st = ermn_frame_packet_parse_exact(wire, written, &parsed);
    assert(st == ERMN_FRAME_LENS_OK);
    assert(ermn_frame_packet_eq(&p, &parsed));
    assert(parsed.payload.as.tlv_frame.body.items[7].tag == 0);

    /* Trailing byte rejected by parse_exact, accepted by parse_prefix */
    wire[written] = 0xFF;
    assert(ermn_frame_packet_parse_exact(wire, written + 1u, &parsed) == ERMN_FRAME_LENS_ERR_TRAILING);
    uint32_t consumed = 0u;
    assert(ermn_frame_packet_parse_prefix(wire, written + 1u, &parsed, &consumed) == ERMN_FRAME_LENS_OK);
    assert(consumed == written);

    /* Quotient normalization + in-place aliasing safety + idempotence.
       FrameHeader layout: [0..4) magic, [4] version, [5] flags, [6..10) op (u32_le), [10..12) _rsv. */
    wire[10] = 0xDE;
    wire[11] = 0xAD;
    uint8_t canon_copy[128];
    uint32_t c_cons = 0u, c_writ = 0u, c_need = 0u;
    st = ermn_frame_packet_canon(wire, written, canon_copy, sizeof(canon_copy), &c_cons, &c_writ, &c_need);
    assert(st == ERMN_FRAME_LENS_OK && c_cons == written && c_writ == written);
    assert(canon_copy[10] == 0x00 && canon_copy[11] == 0x00);

    /* Same-buffer alias canon(wire, len, wire, cap, ...) */
    st = ermn_frame_packet_canon(wire, written, wire, sizeof(wire), &c_cons, &c_writ, &c_need);
    assert(st == ERMN_FRAME_LENS_OK && memcmp(wire, canon_copy, written) == 0);

    /* Corrupting sparse enum byte [9] must fail closed in canon */
    uint8_t saved_op_msb = wire[9];
    wire[9] = 0xDE;
    assert(ermn_frame_packet_canon(wire, written, canon_copy, sizeof(canon_copy), &c_cons, &c_writ, &c_need) == ERMN_FRAME_LENS_ERR_WIRE);
    wire[9] = saved_op_msb;

    /* Idempotence: canon_exact_in_place again yields identical bytes */
    assert(ermn_frame_packet_canon_exact_in_place(wire, written) == ERMN_FRAME_LENS_OK);
    assert(memcmp(wire, canon_copy, written) == 0);

    /* Invalid enum & NaN rejected without touching out_buf */
    uint8_t canary[128];
    memset(canary, 0x55, sizeof(canary));
    ErmnFramePacket bad = p;
    bad.hdr.op = 0xDEADBEEFu;
    assert(ermn_frame_packet_emit(&bad, canary, sizeof(canary), &written, &needed2) == ERMN_FRAME_LENS_ERR_INVALID_VAL);
    assert(canary[0] == 0x55 && written == 0u && needed2 == 0u);

    bad = p;
    bad.payload.as.tlv_frame.body.items[1].as.gain.gain = NAN;
    assert(ermn_frame_packet_emit(&bad, canary, sizeof(canary), &written, &needed2) == ERMN_FRAME_LENS_ERR_INVALID_VAL);
    assert(canary[0] == 0x55);

    /* DataChunk with align_pad 4 and zero-copy self-re-emit into same buffer */
    ErmnFramePacket dc;
    memset(&dc, 0, sizeof(dc));
    dc.hdr.version = 1u;
    dc.hdr.flags = ERMN_FRAME_FRAME_FLAGS_F_COMP;
    dc.hdr.op = ERMN_FRAME_OP_KIND_OP_ACK;
    dc.payload.tag = ERMN_FRAME_PACKET_PAYLOAD_DATA_CHUNK;
    dc.payload.as.data_chunk.data.ptr = payload;
    dc.payload.as.data_chunk.data.len = 5u;
    assert(ermn_frame_packet_emit(&dc, wire, sizeof(wire), &written, &needed2) == ERMN_FRAME_LENS_OK);
    ErmnFramePacket dc_parsed;
    assert(ermn_frame_packet_parse_exact(wire, written, &dc_parsed) == ERMN_FRAME_LENS_OK);
    dc_parsed.hdr.flags = 0u;
    assert(ermn_frame_packet_emit(&dc_parsed, wire, sizeof(wire), &written, &needed2) == ERMN_FRAME_LENS_OK);
    assert(ermn_frame_packet_parse_exact(wire, written, &dc_parsed) == ERMN_FRAME_LENS_OK);
    assert(dc_parsed.hdr.flags == 0u && ermn_frame_lens_slice_eq(dc_parsed.payload.as.data_chunk.data, dc.payload.as.data_chunk.data));

    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fsanitize=address,undefined",
            ],
        ))
        .arg("-I")
        .arg(tmp.path().join("generated"))
        .arg(&c_driver)
        .arg("-o")
        .arg(&c_bin)
        .output()
        .expect("compile C11 lens test");
    assert!(
        cc.status.success(),
        "C11 compile failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let crun = Command::new(&c_bin).output().expect("run C11 lens test");
    assert!(
        crun.status.success(),
        "C11 lens test failed:\n{}",
        String::from_utf8_lossy(&crun.stderr)
    );

    // 7. C++17 -fsanitize=address,undefined,enum check with out-of-range sparse enum value
    let cpp_driver = tmp.path().join("test_lens.cpp");
    let cpp_bin = exe_path(tmp.path(), "test_lens_cpp17");
    fs::write(
        &cpp_driver,
        r#"#include <cassert>
#include <cstring>
#include "ermn_frame.h"

int main() {
    ErmnFramePacket p{};
    p.hdr.version = 1u;
    p.hdr.flags = ERMN_FRAME_FRAME_FLAGS_F_SYNC;
    p.hdr.op = static_cast<ErmnFrameOpKind>(99u); /* Must NOT trigger -fsanitize=enum UB! */
    p.payload.tag = ERMN_FRAME_PACKET_PAYLOAD_HEARTBEAT;
    p.payload.as.heartbeat.seq_no = 42u;
    uint8_t buf[64]{};
    uint32_t w = 0u, n = 0u;
    assert(ermn_frame_packet_emit(&p, buf, sizeof(buf), &w, &n) == ERMN_FRAME_LENS_ERR_INVALID_VAL);
    p.hdr.op = ERMN_FRAME_OP_KIND_OP_PING;
    assert(ermn_frame_packet_emit(&p, buf, sizeof(buf), &w, &n) == ERMN_FRAME_LENS_OK);
    ErmnFramePacket out{};
    assert(ermn_frame_packet_parse_exact(buf, w, &out) == ERMN_FRAME_LENS_OK);
    assert(ermn_frame_packet_eq(&p, &out));
    return 0;
}
"#,
    )
    .unwrap();
    let cxx = Command::new("clang++")
        .args(filter_cc_flags(
            "clang++",
            &[
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined,enum",
            ],
        ))
        .arg("-I")
        .arg(tmp.path().join("generated"))
        .arg(&cpp_driver)
        .arg("-o")
        .arg(&cpp_bin)
        .output()
        .expect("compile C++17 lens test");
    assert!(
        cxx.status.success(),
        "C++17 compile failed:\n{}",
        String::from_utf8_lossy(&cxx.stderr)
    );
    let cxxrun = Command::new(&cpp_bin).output().expect("run C++17 lens test");
    assert!(
        cxxrun.status.success(),
        "C++17 lens test failed:\n{}",
        String::from_utf8_lossy(&cxxrun.stderr)
    );

    // 8. wire_offset + emit_marked + _eq invariance under ASan/UBSan + -Wpedantic
    let mark_lens = tmp.path().join("marked.lens.ermn");
    fs::write(
        &mark_lens,
        r#"(lens_module mark_demo
  (lens SignedBox
    (seq
      (_magic (const_bytes "MK01"))
      (crc_pos wire_offset)
      (crc u32_le)
      (body_pos wire_offset)
      (payload (dep_slice u16_le (max_len 64)))
      (end_pos wire_offset))))
"#,
    )
    .unwrap();
    let mark_hdr = tmp.path().join("generated/mark_demo.h");
    let em_mark = Command::new(erminea_bin())
        .args(["emit-lens-c"])
        .arg(&mark_lens)
        .arg(&mark_hdr)
        .output()
        .expect("emit marked lens header");
    assert!(
        em_mark.status.success(),
        "emit-lens-c marked failed:\n{}",
        String::from_utf8_lossy(&em_mark.stderr)
    );
    let mark_c = tmp.path().join("test_marked.c");
    let mark_bin = exe_path(tmp.path(), "test_marked_c11");
    fs::write(
        &mark_c,
        r#"#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "mark_demo.h"

int main(void) {
    const uint8_t data[3] = { 1u, 2u, 3u };
    MarkDemoSignedBox box;
    memset(&box, 0, sizeof(box));
    box.crc = 0x11223344u;
    box.crc_pos = 99u;
    box.body_pos = 88u;
    box.end_pos = 77u;
    box.payload.ptr = data;
    box.payload.len = 3u;

    uint32_t w = 0u, n = 0u;
    assert(mark_demo_signed_box_emit_marked(&box, NULL, 0u, &w, &n) == MARK_DEMO_LENS_ERR_NEED_GROW);
    assert(box.crc_pos == 99u && box.body_pos == 88u && box.end_pos == 77u && n == 13u);

    uint8_t wire[32];
    assert(mark_demo_signed_box_try_emit_marked(&box, wire, sizeof(wire), &w, &n));
    assert(w == 13u && box.crc_pos == 4u && box.body_pos == 8u && box.end_pos == 13u);

    MarkDemoSignedBox parsed;
    assert(mark_demo_signed_box_parse_exact(wire, w, &parsed) == MARK_DEMO_LENS_OK);
    assert(parsed.crc_pos == 4u && parsed.body_pos == 8u && parsed.end_pos == 13u);
    assert(mark_demo_signed_box_eq(&box, &parsed));

    parsed.crc_pos = 12345u;
    assert(mark_demo_signed_box_eq(&box, &parsed));
    return 0;
}
"#,
    )
    .unwrap();
    let mcc = Command::new("clang")
        .args(filter_cc_flags(
            "clang",
            &[
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fsanitize=address,undefined",
            ],
        ))
        .arg("-I")
        .arg(tmp.path().join("generated"))
        .arg(&mark_c)
        .arg("-o")
        .arg(&mark_bin)
        .output()
        .expect("compile C11 marked lens test");
    assert!(
        mcc.status.success(),
        "C11 marked compile failed:\n{}",
        String::from_utf8_lossy(&mcc.stderr)
    );
    let mrun = Command::new(&mark_bin).output().expect("run C11 marked test");
    assert!(
        mrun.status.success(),
        "C11 marked test failed:\n{}",
        String::from_utf8_lossy(&mrun.stderr)
    );
}

#[test]
fn compiler_fixes_pure_congruence_bool_keywords_and_cxx17_headers() {
    let tmp = TempDir::new("erminea_compiler_fixes_cxx17");

    // 1. host_spec with bool params/locals/out/returns + pure helper congruence in ensures.
    let host_spec_path = tmp.path().join("fixes.spec.ermn");
    let host_hdr_path = tmp.path().join("fixes_host.h");
    fs::write(
        &host_spec_path,
        r#"(host_spec fx_host
  (table FxTbl (cap 16) (field val u32))
  (context rt (forbid alloc lock syscall))
  (single_owner (target FxTbl)
    (proc hash_u32
      (ctx rt)
      (params (x u32))
      (returns u32)
      (return { ((x ^ 0x9e3779b9) * 0x01000193) >> 16 }))

    (proc is_even_flag
      (ctx rt)
      (params (x u32) (flag bool) (out_flip (out bool)))
      (returns bool)
      (ensures { result == (((x & 1) == 0) == flag) && out_flip == (!result) })
      (let even bool { (x & 1) == 0 })
      (var eq bool { even == flag })
      (set_out out_flip { !eq })
      (return eq))

    (proc hash_tag
      (ctx rt)
      (params (x u32))
      (returns u16)
      (ensures { result == to_u16(hash_u32(x) & 0xffff) })
      (let h u32 { hash_u32(x) })
      (return { to_u16(h & 0xffff) }))

    (proc check_and_hash
      (ctx rt)
      (params (x u32) (flag bool) (out_ok (out bool)))
      (returns u16)
      (ensures { result == hash_tag(x) })
      (var tmp bool false)
      (let ok bool { is_even_flag(x, flag, tmp) })
      (set_out out_ok { ok && !tmp })
      (return { hash_tag(x) }))))
"#,
    )
    .unwrap();

    let prove_out = Command::new(erminea_bin())
        .args(["prove-host", "--json"])
        .arg(&host_spec_path)
        .output()
        .expect("prove-host bool+congruence");
    assert!(
        prove_out.status.success(),
        "prove-host failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&prove_out.stdout),
        String::from_utf8_lossy(&prove_out.stderr)
    );

    let probe_out = Command::new(erminea_bin())
        .args(["probe", "--json"])
        .arg(&host_spec_path)
        .output()
        .expect("probe bool+congruence");
    assert!(
        probe_out.status.success(),
        "probe failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&probe_out.stdout),
        String::from_utf8_lossy(&probe_out.stderr)
    );
    let probe_json = String::from_utf8_lossy(&probe_out.stdout);
    assert!(
        probe_json.contains("hash_tag") && !probe_json.contains("underconstrained"),
        "expected deterministic probe results for hash_tag/is_even_flag:\n{probe_json}"
    );

    let emit_host = Command::new(erminea_bin())
        .args(["emit-host-c"])
        .arg(&host_spec_path)
        .arg(&host_hdr_path)
        .output()
        .expect("emit-host-c");
    assert!(
        emit_host.status.success(),
        "emit-host-c failed:\n{}",
        String::from_utf8_lossy(&emit_host.stderr)
    );

    // 2. Soundness test: mutating a column read by a pure helper MUST break congruence.
    let unsound_path = tmp.path().join("unsound_col_pure.spec.ermn");
    fs::write(
        &unsound_path,
        r#"(host_spec bad_cong
  (table T (cap 8) (field a u32))
  (context rt (forbid alloc lock syscall))
  (single_owner (target T)
    (proc read_a
      (ctx rt)
      (read a)
      (params (i u32))
      (returns u32)
      (requires { i < 8 })
      (return { a[i] }))

    (proc mutate_after_read
      (ctx rt)
      (write a)
      (params (i u32))
      (returns u32)
      (requires { i < 8 && a[i] < 100 })
      (ensures { result == read_a(i) })
      (let before u32 { read_a(i) })
      (set_col a i { before + 1 })
      (return before))))
"#,
    )
    .unwrap();
    let bad_out = Command::new(erminea_bin())
        .args(["prove-host", "--json"])
        .arg(&unsound_path)
        .output()
        .expect("prove-host unsound congruence");
    assert!(
        !bad_out.status.success(),
        "expected prove-host to reject stale pure column read after mutation:\n{}",
        String::from_utf8_lossy(&bad_out.stdout)
    );

    // 3. lens_module with C/C++ reserved keyword branch and field names.
    let lens_path = tmp.path().join("kw.lens.ermn");
    let lens_hdr_path = tmp.path().join("kw_lens.h");
    fs::write(
        &lens_path,
        r#"(lens_module kw_wire
  (lens KwCmd
    (alt
      (branch Delete
        (seq
          (_tag (const_u8 1))
          (class u16_le)
          (default u8)))
      (branch New
        (seq
          (_tag (const_u8 2))
          (xor u32_le))))))
"#,
    )
    .unwrap();
    let emit_lens = Command::new(erminea_bin())
        .args(["emit-lens-c"])
        .arg(&lens_path)
        .arg(&lens_hdr_path)
        .output()
        .expect("emit-lens-c");
    assert!(
        emit_lens.status.success(),
        "emit-lens-c failed:\n{}",
        String::from_utf8_lossy(&emit_lens.stderr)
    );

    // 4. ctrl module.
    let ctrl_path = tmp.path().join("fx.ctrl.ermn");
    let ctrl_hdr_path = tmp.path().join("fx_ctrl.h");
    fs::write(
        &ctrl_path,
        r#"(ctrl fx_fsm
  (env fx_env)
  (region mode (initial Idle)
    (state Idle)
    (state Running)
    (transitions
      (trans start (from Idle) (to Running))
      (trans stop (from Running) (to Idle)))))
"#,
    )
    .unwrap();
    let emit_ctrl = Command::new(erminea_bin())
        .args(["emit-ctrl-c"])
        .arg(&ctrl_path)
        .arg(&ctrl_hdr_path)
        .output()
        .expect("emit-ctrl-c");
    assert!(
        emit_ctrl.status.success(),
        "emit-ctrl-c failed:\n{}",
        String::from_utf8_lossy(&emit_ctrl.stderr)
    );

    // 5. spec discrete actions header.
    let act_path = tmp.path().join("fx_act.spec.ermn");
    let act_hdr_path = tmp.path().join("fx_act.h");
    fs::write(
        &act_path,
        r#"(spec fx_act
  (table ActTbl (key id u32) (capacity 8) (col val u32 (range 0 100)))
  (state cnt u32 (init 0) (range 0 8))
  (invariant cnt_ok (<= cnt 8))
  (action bump (table ActTbl)
    (params (slot u32 (range 0 7)))
    (requires (and (< cnt 8) (< slot capacity)))
    (set_col val slot 7)
    (set_state cnt (+ cnt 1))
    (verify proved)))
"#,
    )
    .unwrap();
    let emit_act = Command::new(erminea_bin())
        .args(["emit-actions-c"])
        .arg(&act_path)
        .arg(&act_hdr_path)
        .output()
        .expect("emit-actions-c");
    assert!(
        emit_act.status.success(),
        "emit-actions-c failed:\n{}",
        String::from_utf8_lossy(&emit_act.stderr)
    );

    // 6. Compile and run all 4 headers together as C++17 with ZERO -D workarounds.
    let cpp_path = tmp.path().join("all_cxx17.cpp");
    let cpp_bin = exe_path(tmp.path(), "all_cxx17");
    fs::write(
        &cpp_path,
        r#"#include <cassert>
#include <cstdint>
#include "fixes_host.h"
#ifdef restrict
#error "restrict macro leaked out of fixes_host.h"
#endif
#include "kw_lens.h"
struct fx_env { int dummy; };
#include "fx_ctrl.h"
#include "fx_act.h"
#ifdef restrict
#error "restrict macro leaked out of fx_act.h"
#endif

int main() {
    bool ok = false;
    uint16_t tag = fx_host_proc_check_and_hash(nullptr, 42u, true, &ok);
    assert(ok);
    assert(tag == fx_host_proc_hash_tag(nullptr, 42u));
    bool flip = false;
    assert(!fx_host_proc_is_even_flag(nullptr, 42u, false, &flip));
    assert(flip);

    KwWireCmd cmd{};
    cmd.tag = KW_WIRE_CMD_DELETE;
    cmd.as.delete_.class_ = 0x1234u;
    cmd.as.delete_.default_ = 0x7fu;
    uint8_t wire[16]{};
    uint32_t w = 0u, n = 0u;
    assert(kw_wire_kw_cmd_emit(&cmd, wire, sizeof(wire), &w, &n) == KW_WIRE_LENS_OK);
    KwWireCmd parsed{};
    assert(kw_wire_kw_cmd_parse_exact(wire, w, &parsed) == KW_WIRE_LENS_OK);
    assert(kw_wire_kw_cmd_eq(&cmd, &parsed));

    fx_env env{0};
    FxFsmCtrl ctrl{};
    fx_fsm_init(&ctrl, &env);
    assert(fx_fsm_mode(&ctrl, &env) == FX_FSM_MODE_IDLE);
    assert(fx_fsm_start(&ctrl, &env) == FX_FSM_OK);
    assert(fx_fsm_mode(&ctrl, &env) == FX_FSM_MODE_RUNNING);

    uint32_t vals[8]{};
    fx_act_columns cols{vals};
    fx_act_state st = fx_act_state_init();
    assert(fx_act_action_bump(&st, &cols, 8u, 2u));
    assert(st.cnt == 1u && vals[2] == 7u);
    return 0;
}
"#,
    )
    .unwrap();

    let cxx = Command::new("clang++")
        .args(filter_cc_flags(
            "clang++",
            &[
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined,enum",
            ],
        ))
        .arg("-I")
        .arg(tmp.path())
        .arg(&cpp_path)
        .arg("-o")
        .arg(&cpp_bin)
        .output()
        .expect("compile C++17 combined headers test");
    assert!(
        cxx.status.success(),
        "clang++ C++17 compile failed:\n{}",
        String::from_utf8_lossy(&cxx.stderr)
    );
    let run = Command::new(&cpp_bin)
        .output()
        .expect("run C++17 combined headers test");
    assert!(
        run.status.success(),
        "C++17 combined headers test failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn lens_member_collision_and_lazy_slice_range_framing() {
    let tmp = TempDir::new("erminea_lens_coll_slice_frame");

    // 1. Lens post-escape C member collision must fail check for both seq and alt.
    let seq_coll = tmp.path().join("seq_coll.lens.ermn");
    fs::write(
        &seq_coll,
        "(lens_module seq_coll (lens Box (seq (delete u8) (delete_ u8))))\n",
    )
    .unwrap();
    let seq_out = Command::new(erminea_bin())
        .args(["check"])
        .arg(&seq_coll)
        .output()
        .expect("check seq_coll");
    assert!(
        !seq_out.status.success(),
        "expected lens seq collision to fail:\n{}",
        String::from_utf8_lossy(&seq_out.stdout)
    );
    assert!(
        String::from_utf8_lossy(&seq_out.stdout).contains("collide on C11 member name `delete_`")
    );

    let alt_coll = tmp.path().join("alt_coll.lens.ermn");
    fs::write(
        &alt_coll,
        "(lens_module alt_coll (lens Cmd (alt (branch Delete u8) (branch Delete_ u16_le))))\n",
    )
    .unwrap();
    let alt_out = Command::new(erminea_bin())
        .args(["check"])
        .arg(&alt_coll)
        .output()
        .expect("check alt_coll");
    assert!(
        !alt_out.status.success(),
        "expected lens alt collision to fail:\n{}",
        String::from_utf8_lossy(&alt_out.stdout)
    );
    assert!(
        String::from_utf8_lossy(&alt_out.stdout).contains("collide on C11 identifier `delete_`")
    );

    // 2. Lazy QF_ABV range framing proves copy_slice & fill_slice for n > 16 and symbolic n.
    let frame_ok = tmp.path().join("slice_frame_ok.spec.ermn");
    fs::write(
        &frame_ok,
        r#"(host_spec sl_frame
  (context rt (forbid alloc lock syscall))
  (single_owner
    (proc copy64_preserves_and_reads
      (ctx rt)
      (params (dst (mut_slice u8 dlen)) (dlen u32) (src (slice u8 slen)) (slen u32))
      (returns void)
      (requires { dlen == 128 && slen == 64 })
      (ensures { read_u8(dst, 100) == 0x55 && read_u8(dst, 17) == read_u8(src, 17) })
      (write_u8 dst 100 0x55)
      (copy_slice dst 0 src 0 64))

    (proc copy_sym_preserves_outside
      (ctx rt)
      (params (dst (mut_slice u8 dlen)) (dlen u32) (src (slice u8 slen)) (slen u32) (n u32))
      (returns void)
      (requires { dlen == 128 && slen == 128 && n <= 64 })
      (ensures { read_u8(dst, 100) == 0x77 && (n > 20 ==> read_u8(dst, 20) == read_u8(src, 20)) })
      (write_u8 dst 100 0x77)
      (copy_slice dst 0 src 0 n))

    (proc fill64_preserves_and_zeroes
      (ctx rt)
      (params (dst (mut_slice u8 dlen)) (dlen u32))
      (returns void)
      (requires { dlen == 128 })
      (ensures { read_u8(dst, 100) == 0xaa && read_u8(dst, 32) == 0 })
      (write_u8 dst 100 0xaa)
      (fill_slice dst 0 64 0))))
"#,
    )
    .unwrap();
    let ok_out = Command::new(erminea_bin())
        .args(["prove-host", "--json"])
        .arg(&frame_ok)
        .output()
        .expect("prove-host slice_frame_ok");
    assert!(
        ok_out.status.success(),
        "expected lazy slice range framing to prove n=64 and symbolic n:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // 3. Negative soundness check: overwritten byte must NOT keep its old value.
    let frame_bad = tmp.path().join("slice_frame_bad.spec.ermn");
    fs::write(
        &frame_bad,
        r#"(host_spec sl_frame_bad
  (context rt (forbid alloc lock syscall))
  (single_owner
    (proc overwritten_fails
      (ctx rt)
      (params (dst (mut_slice u8 dlen)) (dlen u32))
      (returns void)
      (requires { dlen == 128 })
      (ensures { read_u8(dst, 20) == 0xaa })
      (write_u8 dst 20 0xaa)
      (fill_slice dst 0 64 0))))
"#,
    )
    .unwrap();
    let bad_out = Command::new(erminea_bin())
        .args(["prove-host", "--json"])
        .arg(&frame_bad)
        .output()
        .expect("prove-host slice_frame_bad");
    assert!(
        !bad_out.status.success(),
        "expected overwritten byte assertion to fail:\n{}",
        String::from_utf8_lossy(&bad_out.stdout)
    );
}

#[test]
fn lens_cstr_padded_u8_except_and_repeat_until_end_sanitizers() {
    let tmp = TempDir::new("lens_ext_comb");
    let lens_path = tmp.path().join("tlv_pkt.lens.ermn");
    let hdr_path = tmp.path().join("tlv_pkt.h");
    fs::write(
        &lens_path,
        r#"(lens_module tlv_pkt
  (lens TlvItem (alt
    (branch Put (seq (_t (const_u8 1)) (v u16_le)))
    (branch Del (seq (_t (const_u8 2)) (k u8)))
    (branch Unknown (seq (tag (u8_except (1 2))) (payload (dep_slice u8 (max_len 32)))))))
  (lens Packet (seq
    (name (cstr_padded 16))
    (items (length_prefixed u16_le (repeat_until_end (max_count 8) TlvItem))))))
"#,
    )
    .unwrap();

    let emit_out = Command::new(erminea_bin())
        .args(["emit-lens-c"])
        .arg(&lens_path)
        .arg(&hdr_path)
        .output()
        .expect("emit-lens-c tlv_pkt");
    assert!(
        emit_out.status.success(),
        "emit-lens-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit_out.stdout),
        String::from_utf8_lossy(&emit_out.stderr)
    );

    let test_c = tmp.path().join("test_tlv_pkt.c");
    fs::write(
        &test_c,
        r#"#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "tlv_pkt.h"

int main(void) {
    /* Dirty padded string "hi\0GARBAGE..." + 3 TLV items (Put, Del, Unknown tag=0x7f) */
    uint8_t wire[64];
    memset(wire, 0xAA, sizeof(wire));
    wire[0] = 'h'; wire[1] = 'i'; wire[2] = '\0';
    uint32_t pos = 16u;
    /* Placeholder length at 16..18 */
    pos += 2u;
    /* Item 0: Put(0x1234) */
    wire[pos++] = 1u; wire[pos++] = 0x34u; wire[pos++] = 0x12u;
    /* Item 1: Del(9) */
    wire[pos++] = 2u; wire[pos++] = 9u;
    /* Item 2: Unknown(tag=0x7f, payload="abc") */
    wire[pos++] = 0x7fu; wire[pos++] = 3u;
    wire[pos++] = 'a'; wire[pos++] = 'b'; wire[pos++] = 'c';
    uint16_t body_len = (uint16_t)(pos - 18u);
    wire[16] = (uint8_t)(body_len & 0xffu);
    wire[17] = (uint8_t)(body_len >> 8);

    TlvPktPacket pkt;
    assert(tlv_pkt_packet_parse_exact(wire, pos, &pkt) == TLV_PKT_LENS_OK);
    assert(pkt.name.len == 2u);
    assert(strcmp(pkt.name.bytes, "hi") == 0);
    assert(pkt.items.count == 3u);
    assert(pkt.items.items[0].tag == TLV_PKT_ITEM_PUT);
    assert(pkt.items.items[0].as.put.v == 0x1234u);
    assert(pkt.items.items[1].tag == TLV_PKT_ITEM_DEL);
    assert(pkt.items.items[1].as.del.k == 9u);
    assert(pkt.items.items[2].tag == TLV_PKT_ITEM_UNKNOWN);
    assert(pkt.items.items[2].as.unknown.tag == 0x7fu);
    assert(pkt.items.items[2].as.unknown.payload.len == 3u);
    assert(memcmp(pkt.items.items[2].as.unknown.payload.ptr, "abc", 3u) == 0);

    /* Canonicalize in place: bytes after first NUL in name become 0x00 */
    uint8_t canon_buf[64];
    memcpy(canon_buf, wire, pos);
    assert(tlv_pkt_packet_canon_exact_in_place(canon_buf, pos) == TLV_PKT_LENS_OK);
    for (uint32_t i = 2u; i < 16u; ++i) assert(canon_buf[i] == 0u);
    assert(memcmp(canon_buf + 16u, wire + 16u, pos - 16u) == 0);

    /* Re-emit matches canonicalized bytes bit-for-bit */
    uint8_t emitted[64];
    uint32_t written = 0u, needed = 0u;
    assert(tlv_pkt_packet_emit(&pkt, emitted, sizeof(emitted), &written, &needed) == TLV_PKT_LENS_OK);
    assert(written == pos && needed == pos);
    assert(memcmp(emitted, canon_buf, pos) == 0);

    /* Round-trip equality */
    TlvPktPacket pkt2;
    assert(tlv_pkt_packet_parse_exact(emitted, written, &pkt2) == TLV_PKT_LENS_OK);
    assert(tlv_pkt_packet_eq(&pkt, &pkt2));

    /* Full 16 non-NUL bytes is accepted and always NUL-terminated in memory */
    uint8_t full[18];
    memset(full, 'Z', 16u);
    full[16] = 0u; full[17] = 0u;
    TlvPktPacket pkt_full;
    assert(tlv_pkt_packet_parse_exact(full, sizeof(full), &pkt_full) == TLV_PKT_LENS_OK);
    assert(pkt_full.name.len == 16u);
    assert(pkt_full.name.bytes[16] == '\0');
    assert(pkt_full.items.count == 0u);

    /* Embedded NUL inside declared name.len must be rejected with ERR_INVALID_VAL */
    pkt.name.bytes[0] = 'a'; pkt.name.bytes[1] = '\0'; pkt.name.bytes[2] = 'b'; pkt.name.len = 3u;
    assert(tlv_pkt_packet_measure(&pkt, &needed) == TLV_PKT_LENS_ERR_INVALID_VAL);

    /* > max_count (9 items > 8) must fail with ERR_WIRE */
    uint8_t too_many[16 + 2 + 9 * 2];
    memset(too_many, 0, sizeof(too_many));
    too_many[16] = 18u; too_many[17] = 0u;
    for (uint32_t i = 0u; i < 9u; ++i) {
        too_many[18u + i * 2u] = 2u;
        too_many[18u + i * 2u + 1u] = (uint8_t)i;
    }
    assert(tlv_pkt_packet_parse_exact(too_many, sizeof(too_many), &pkt2) == TLV_PKT_LENS_ERR_WIRE);

    puts("TLV_PKT_OK");
    return 0;
}
"#,
    )
    .unwrap();

    for (cc, std_flag, lang_args) in [
        ("clang", "-std=c11", &[][..]),
        ("clang++", "-std=c++17", &["-x", "c++"][..]),
    ] {
        let bin = exe_path(tmp.path(), &format!("test_tlv_{cc}"));
        let mut cmd = Command::new(cc);
        cmd.args(filter_cc_flags(
            cc,
            &[
                std_flag,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
            ],
        ));
        cmd.args(["-I", tmp.path().to_str().unwrap()]);
        cmd.args(lang_args);
        cmd.args([test_c.to_str().unwrap(), "-o", bin.to_str().unwrap()]);
        let comp = cmd.output().expect("compile tlv test");
        assert!(
            comp.status.success(),
            "{cc} compile failed:\n{}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin).output().expect("run tlv test");
        assert!(
            run.status.success() && String::from_utf8_lossy(&run.stdout).contains("TLV_PKT_OK"),
            "{cc} run failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}
