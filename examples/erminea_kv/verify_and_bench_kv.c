#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "erminea_kv.h"
#include "generated/kv_recovery_model.h"

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            abort();                                                                    \
        }                                                                               \
    } while (0)

#ifdef KV_BENCH_ENABLE
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
#endif

static uint32_t rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

#define REF_KEYS 96u

typedef struct RefKv {
    bool live[REF_KEYS];
    uint8_t vals[REF_KEYS][128];
    uint32_t vlens[REF_KEYS];
} RefKv;

static uint32_t make_key(uint32_t id, uint8_t buf[16]) {
    int n = snprintf((char *)buf, 16, "k%03u", id);
    return (uint32_t)n;
}

static void make_val(uint32_t seed, uint32_t vlen, uint8_t *buf) {
    for (uint32_t i = 0u; i < vlen; ++i) {
        buf[i] = (uint8_t)((seed * 31u + i * 17u) & 0xFFu);
    }
}

static void verify_ref_matches(ErmineaKv *kv, const RefKv *ref) {
    CHECK(erminea_kv_begin_read(kv) == ERMINEA_KV_OK);
    for (uint32_t id = 0u; id < REF_KEYS; ++id) {
        uint8_t kbuf[16];
        uint32_t klen = make_key(id, kbuf);
        KvWireSlice got;
        ErmineaKvStatus st = erminea_kv_get(kv, kbuf, klen, &got);
        if (ref->live[id]) {
            CHECK(st == ERMINEA_KV_OK);
            CHECK(got.len == ref->vlens[id]);
            if (got.len > 0u) CHECK(memcmp(got.ptr, ref->vals[id], got.len) == 0);
        } else {
            CHECK(st == ERMINEA_KV_NOT_FOUND);
        }
    }
    CHECK(erminea_kv_end_read(kv) == ERMINEA_KV_OK);
}

static void verify_fuzz_and_recovery(void) {
    static ErmineaKv kv;
    static RefKv committed_ref;
    static RefKv tx_ref;
    memset(&committed_ref, 0, sizeof(committed_ref));
    CHECK(erminea_kv_format(&kv, 4u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv, NULL, NULL) == ERMINEA_KV_OK);

    uint32_t seed = 0xC0FFEE42u;
    uint32_t total_ops = 0u, commits = 0u, aborts = 0u, checkpoints = 0u;
    uint32_t compacts_seen = 0u;

    for (uint32_t tx = 0u; tx < 60u; ++tx) {
        tx_ref = committed_ref;
        CHECK(erminea_kv_begin_write(&kv) == ERMINEA_KV_OK);
        uint32_t ops_in_tx = 1u + (rng_next(&seed) % 90u);
        for (uint32_t op = 0u; op < ops_in_tx; ++op) {
            uint32_t id = rng_next(&seed) % REF_KEYS;
            uint8_t kbuf[16];
            uint32_t klen = make_key(id, kbuf);
            uint32_t action = rng_next(&seed) % 10u;
            if (action < 7u) {
                uint32_t vlen = rng_next(&seed) % 128u;
                uint8_t vbuf[128];
                make_val(seed ^ (tx << 8) ^ op, vlen, vbuf);
                uint32_t pid = erminea_kv_route_page(&kv, kbuf, klen);
                uint16_t before_dead = kv_wire_lens_read_u16_le(erminea_kv_page_cptr(&kv, pid) + 8u);
                ErmineaKvStatus st = erminea_kv_put(&kv, kbuf, klen, vbuf, vlen);
                uint16_t after_dead = kv_wire_lens_read_u16_le(erminea_kv_page_cptr(&kv, pid) + 8u);
                if (after_dead < before_dead) compacts_seen++;
                if (st == ERMINEA_KV_OK) {
                    tx_ref.live[id] = true;
                    tx_ref.vlens[id] = vlen;
                    if (vlen > 0u) memcpy(tx_ref.vals[id], vbuf, vlen);
                } else {
                    CHECK(st == ERMINEA_KV_FULL);
                }
            } else {
                ErmineaKvStatus st = erminea_kv_delete(&kv, kbuf, klen);
                if (tx_ref.live[id]) {
                    CHECK(st == ERMINEA_KV_OK);
                    tx_ref.live[id] = false;
                    tx_ref.vlens[id] = 0u;
                } else {
                    CHECK(st == ERMINEA_KV_NOT_FOUND);
                }
            }
            total_ops++;
        }

        if ((tx % 5u) == 4u) {
            CHECK(erminea_kv_abort_write(&kv) == ERMINEA_KV_OK);
            aborts++;
        } else {
            CHECK(erminea_kv_commit_write(&kv) == ERMINEA_KV_OK);
            committed_ref = tx_ref;
            commits++;
        }
        verify_ref_matches(&kv, &committed_ref);

        if (tx == 14u || tx == 29u || tx == 44u) {
            CHECK(erminea_kv_checkpoint(&kv) == ERMINEA_KV_OK);
            checkpoints++;
        }
    }
    CHECK(total_ops > 1000u && commits > 40u && aborts == 12u && checkpoints == 3u);
    CHECK(kv.env.open_locks == 1 && kv.env.open_pins == 0 && kv.env.open_stages == 0);

    /* Dirty quotient reserved bytes in Superblock must be normalized to 0x00 on remount */
    static uint8_t disk_snap[sizeof(kv.disk)];
    memcpy(disk_snap, kv.disk, sizeof(kv.disk));
    static uint8_t wal_snap[sizeof(kv.wal)];
    uint32_t saved_wal_len = kv.wal_len;
    memcpy(wal_snap, kv.wal, saved_wal_len);
    CHECK(erminea_kv_close(&kv) == ERMINEA_KV_OK);
    CHECK(kv.env.open_locks == 0 && kv.env.open_pins == 0 && kv.env.open_stages == 0);

    /* Format clean base pages at last checkpoint state, test WAL crash replay */
    static ErmineaKv clean;
    CHECK(erminea_kv_format(&clean, 4u) == ERMINEA_KV_OK);
    memcpy(clean.disk, disk_snap, sizeof(clean.disk));
    clean.disk[12] = 0xDEu;
    clean.disk[13] = 0xADu;
    clean.disk[14] = 0xBEu;
    clean.disk[15] = 0xEFu;
    /* Recompute CRC over body only (body is unchanged; _rsv is quotient) */
    memcpy(clean.wal, wal_snap, saved_wal_len);
    clean.wal_len = saved_wal_len;

    /* Inject dirty quotient byte in first WAL record (_flags_rsv is at offset 5) */
    if (saved_wal_len >= 8u) {
        clean.wal[5] = 0xABu;
    }

    /* Append uncommitted Put record without Commit (simulates mid-tx crash) */
    uint8_t crash_key[6] = { 'c', 'r', 'a', 's', 'h', '1' };
    uint8_t crash_val[4] = { 9u, 8u, 7u, 6u };
    KvWireWalRecord uncomm;
    memset(&uncomm, 0, sizeof(uncomm));
    uncomm.lsn = kv.next_lsn;
    uncomm.tx_id = 9999u;
    uncomm.op.tag = KV_WIRE_WAL_OP_PUT;
    uncomm.op.as.put.page_id = 0u;
    uncomm.op.as.put.key.ptr = crash_key;
    uncomm.op.as.put.key.len = 6u;
    uncomm.op.as.put.val.ptr = crash_val;
    uncomm.op.as.put.val.len = 4u;
    uint32_t uncomm_len = 0u;
    CHECK(erminea_kv_append_wal(&clean, &uncomm, &uncomm_len) == ERMINEA_KV_OK);

    /* Chop 7 bytes off tail to simulate torn power-loss write */
    CHECK(clean.wal_len > 7u);
    clean.wal_len -= 7u;
    uint32_t replayed = 0u, truncated = 0u;
    CHECK(erminea_kv_mount(&clean, &replayed, &truncated) == ERMINEA_KV_OK);
    CHECK(clean.disk[12] == 0u && clean.disk[13] == 0u && clean.disk[14] == 0u && clean.disk[15] == 0u);
    if (saved_wal_len >= 8u) {
        CHECK(clean.wal[5] == 0u);
    }
    CHECK(truncated == uncomm_len - 7u);
    verify_ref_matches(&clean, &committed_ref);

    /* Crash key must NOT exist */
    CHECK(erminea_kv_begin_read(&clean) == ERMINEA_KV_OK);
    KvWireSlice dummy;
    CHECK(erminea_kv_get(&clean, crash_key, 6u, &dummy) == ERMINEA_KV_NOT_FOUND);
    CHECK(erminea_kv_end_read(&clean) == ERMINEA_KV_OK);
    CHECK(erminea_kv_close(&clean) == ERMINEA_KV_OK);

    printf("[KV FUZZ+CRASH] OK | ops=%u commits=%u aborts=%u checkpoints=%u compacts=%u replayed=%u trunc=%uB\n",
           total_ops, commits, aborts, checkpoints, compacts_seen, replayed, truncated);
}

static void verify_ctrl_holds_and_preempt(void) {
    static ErmineaKv kv;
    CHECK(erminea_kv_format(&kv, 2u) == ERMINEA_KV_OK);

    /* fail_lock keeps Closed with 0 leaked holds */
    kv.env.fail_lock = true;
    CHECK(kv_tx_mount(&kv.ctrl, &kv.env) == KV_TX_ERR_ACQUIRE_FAILED);
    CHECK(kv.ctrl.lifecycle == KV_TX_LIFECYCLE_CLOSED && kv.env.open_locks == 0);
    kv.env.fail_lock = false;

    CHECK(erminea_kv_mount(&kv, NULL, NULL) == ERMINEA_KV_OK);
    CHECK(kv.ctrl.lifecycle == KV_TX_LIFECYCLE_IDLE && kv.env.open_locks == 1);

    /* fail_stage stays in Idle while keeping db_lock held */
    kv.env.fail_stage = true;
    CHECK(erminea_kv_begin_write(&kv) == ERMINEA_KV_BAD_STATE);
    CHECK(kv.ctrl.lifecycle == KV_TX_LIFECYCLE_IDLE && kv.env.open_locks == 1 && kv.env.open_stages == 0);
    kv.env.fail_stage = false;

    /* Corrupt page magic byte -> read trips IoFault preemption and releases db_lock */
    erminea_kv_page_ptr(&kv, 0u)[0] ^= 0xFFu;
    CHECK(erminea_kv_begin_read(&kv) == ERMINEA_KV_OK);
    const uint8_t k[2] = { 'a', 'b' };
    KvWireSlice v;
    /* Find a key routing to page 0 */
    uint8_t k0[8];
    uint32_t k0_len = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        k0_len = make_key(i, k0);
        if (erminea_kv_route_page(&kv, k0, k0_len) == 0u) break;
    }
    (void)k;
    CHECK(erminea_kv_get(&kv, k0, k0_len, &v) == ERMINEA_KV_CORRUPT);
    CHECK(kv_tx_lifecycle(&kv.ctrl, &kv.env) == KV_TX_LIFECYCLE_IO_FAULT);
    CHECK(!kv_tx_policy(&kv.ctrl, &kv.env)->readable && !kv_tx_policy(&kv.ctrl, &kv.env)->writable);
    CHECK(kv.env.open_locks == 0 && kv.env.open_pins == 0 && kv.env.open_stages == 0);
    CHECK(erminea_kv_begin_write(&kv) == ERMINEA_KV_PREEMPTED);

    printf("[KV CTRL+FAULT] OK | fail_lock/fail_stage unwind exact | IoFault preempts & locks ERR_PREEMPTED\n");
}

static void verify_glue_regressions(void) {
    /* 1. Compaction must zero-fill [dir_end, free_end) with zero leaked scratch bytes */
    static ErmineaKv kv_cmp;
    CHECK(erminea_kv_format(&kv_cmp, 1u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv_cmp, NULL, NULL) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv_cmp) == ERMINEA_KV_OK);
    uint8_t big[1000];
    memset(big, 0x11, sizeof(big));
    CHECK(erminea_kv_put(&kv_cmp, (const uint8_t *)"k1", 2u, big, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_cmp, (const uint8_t *)"k2", 2u, big, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_cmp, (const uint8_t *)"k3", 2u, big, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_delete(&kv_cmp, (const uint8_t *)"k2", 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_delete(&kv_cmp, (const uint8_t *)"k3", 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_cmp, (const uint8_t *)"k4", 2u, big, 1000u) == ERMINEA_KV_OK);
    memset(kv_cmp.compact_scratch, 0xA5, sizeof(kv_cmp.compact_scratch));
    CHECK(erminea_kv_put(&kv_cmp, (const uint8_t *)"k5", 2u, big, 500u) == ERMINEA_KV_OK);
    const uint8_t *pg = erminea_kv_page_cptr(&kv_cmp, 0u);
    uint16_t slots = kv_wire_lens_read_u16_le(pg + 4u);
    uint16_t free_end = kv_wire_lens_read_u16_le(pg + 6u);
    uint32_t dir_end = 16u + (uint32_t)slots * 8u;
    for (uint32_t off = dir_end; off < free_end; ++off) {
        CHECK(pg[off] == 0u);
    }

    /* 2. Empty committed transaction must survive close+mount without LSN rollback */
    static ErmineaKv kv_empty;
    CHECK(erminea_kv_format(&kv_empty, 1u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv_empty, NULL, NULL) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv_empty) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_empty) == ERMINEA_KV_OK);
    uint32_t wal_before = kv_empty.wal_len;
    uint64_t lsn_before = kv_empty.next_lsn;
    CHECK(erminea_kv_close(&kv_empty) == ERMINEA_KV_OK);
    uint32_t rep_e = 0u, tr_e = 0u;
    CHECK(erminea_kv_mount(&kv_empty, &rep_e, &tr_e) == ERMINEA_KV_OK);
    CHECK(kv_empty.wal_len == wal_before && tr_e == 0u && kv_empty.next_lsn == lsn_before);

    /* 3. Uncheckpointed 3-tx close+mount must not revert committed victim value */
    static ErmineaKv kv_idemp;
    CHECK(erminea_kv_format(&kv_idemp, 1u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv_idemp, NULL, NULL) == ERMINEA_KV_OK);
    uint8_t r1000[1000];
    memset(r1000, 'R', sizeof(r1000));
    CHECK(erminea_kv_begin_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"victim", 6u, (const uint8_t *)"WRONG_10B!", 10u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"early1", 6u, r1000, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"victim", 6u, r1000, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_delete(&kv_idemp, (const uint8_t *)"early1", 6u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"f1", 2u, r1000, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"f2", 2u, r1000, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_idemp, (const uint8_t *)"f3", 2u, r1000, 1000u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_close(&kv_idemp) == ERMINEA_KV_OK);
    uint32_t rep_i = 0u, tr_i = 0u;
    CHECK(erminea_kv_mount(&kv_idemp, &rep_i, &tr_i) == ERMINEA_KV_OK);
    CHECK(tr_i == 0u);
    CHECK(erminea_kv_begin_read(&kv_idemp) == ERMINEA_KV_OK);
    KvWireSlice got_v;
    CHECK(erminea_kv_get(&kv_idemp, (const uint8_t *)"victim", 6u, &got_v) == ERMINEA_KV_OK);
    CHECK(got_v.len == 1000u && memcmp(got_v.ptr, r1000, 1000u) == 0);
    CHECK(erminea_kv_end_read(&kv_idemp) == ERMINEA_KV_OK);
    CHECK(erminea_kv_close(&kv_idemp) == ERMINEA_KV_OK);

    /* 4. Out-of-range page_id in committed WAL must trigger CORRUPT + IoFault */
    static ErmineaKv kv_badpid;
    CHECK(erminea_kv_format(&kv_badpid, 2u) == ERMINEA_KV_OK);
    KvWireWalRecord bad_put;
    memset(&bad_put, 0, sizeof(bad_put));
    bad_put.lsn = 1ull;
    bad_put.tx_id = 1u;
    bad_put.op.tag = KV_WIRE_WAL_OP_PUT;
    bad_put.op.as.put.page_id = 5u;
    bad_put.op.as.put.key.ptr = (const uint8_t *)"k";
    bad_put.op.as.put.key.len = 1u;
    bad_put.op.as.put.val.ptr = (const uint8_t *)"v";
    bad_put.op.as.put.val.len = 1u;
    CHECK(erminea_kv_append_wal(&kv_badpid, &bad_put, NULL) == ERMINEA_KV_OK);
    KvWireWalRecord bad_cmt;
    memset(&bad_cmt, 0, sizeof(bad_cmt));
    bad_cmt.lsn = 2ull;
    bad_cmt.tx_id = 1u;
    bad_cmt.op.tag = KV_WIRE_WAL_OP_COMMIT;
    bad_cmt.op.as.commit.committed_ops = 1u;
    CHECK(erminea_kv_append_wal(&kv_badpid, &bad_cmt, NULL) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv_badpid, NULL, NULL) == ERMINEA_KV_CORRUPT);
    CHECK(kv_tx_lifecycle(&kv_badpid.ctrl, &kv_badpid.env) == KV_TX_LIFECYCLE_IO_FAULT);

    /* 5. Interleaved tx_id and stray COMMIT must fail closed (truncate at last valid commit) */
    static ErmineaKv kv_interleave;
    CHECK(erminea_kv_format(&kv_interleave, 2u) == ERMINEA_KV_OK);
    KvWireWalRecord p1 = bad_put;
    p1.lsn = 1ull;
    p1.tx_id = 1u;
    p1.op.as.put.page_id = 0u;
    CHECK(erminea_kv_append_wal(&kv_interleave, &p1, NULL) == ERMINEA_KV_OK);
    KvWireWalRecord c99 = bad_cmt;
    c99.lsn = 2ull;
    c99.tx_id = 99u;
    c99.op.as.commit.committed_ops = 1u;
    CHECK(erminea_kv_append_wal(&kv_interleave, &c99, NULL) == ERMINEA_KV_OK);
    uint32_t tr_bad = 0u, rep_bad = 0u;
    CHECK(erminea_kv_mount(&kv_interleave, &rep_bad, &tr_bad) == ERMINEA_KV_OK);
    CHECK(rep_bad == 0u && kv_interleave.wal_len == 0u && tr_bad > 0u && kv_interleave.next_tx_id == 1u);

    /* 6. NO-STEAL power-loss mid uncommitted tx: zero volatile RAM (stage/ctrl/env), keep disk+wal */
    static ErmineaKv kv_crash;
    CHECK(erminea_kv_format(&kv_crash, 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv_crash, NULL, NULL) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_crash, (const uint8_t *)"kA", 2u, (const uint8_t *)"v1", 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_crash) == ERMINEA_KV_OK);
    /* Snapshot committed disk before a second committed tx to simulate torn flush below. */
    static uint8_t snap_disk_p0[KV_PAGE_PAGE_BYTES];
    memcpy(snap_disk_p0, erminea_kv_disk_page_ptr(&kv_crash, 0u), KV_PAGE_PAGE_BYTES);
    CHECK(erminea_kv_begin_write(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_crash, (const uint8_t *)"kA", 2u, (const uint8_t *)"DIRTY", 5u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_crash, (const uint8_t *)"kB", 2u, (const uint8_t *)"UNCOMMITTED", 11u) == ERMINEA_KV_OK);
    /* Simulate power loss before COMMIT */
    memset(kv_crash.stage, 0xCC, sizeof(kv_crash.stage));
    memset(&kv_crash.ctrl, 0, sizeof(kv_crash.ctrl));
    memset(&kv_crash.env, 0, sizeof(kv_crash.env));
    kv_tx_init(&kv_crash.ctrl, &kv_crash.env);
    uint32_t rep_c1 = 0u, tr_c1 = 0u;
    CHECK(erminea_kv_mount(&kv_crash, &rep_c1, &tr_c1) == ERMINEA_KV_OK);
    CHECK(tr_c1 > 0u);
    CHECK(erminea_kv_begin_read(&kv_crash) == ERMINEA_KV_OK);
    KvWireSlice sv_c;
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kA", 2u, &sv_c) == ERMINEA_KV_OK);
    CHECK(sv_c.len == 2u && memcmp(sv_c.ptr, "v1", 2u) == 0);
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kB", 2u, &sv_c) == ERMINEA_KV_NOT_FOUND);
    CHECK(erminea_kv_end_read(&kv_crash) == ERMINEA_KV_OK);

    /* 7. Torn post-commit flush: revert disk page 0 to pre-commit snapshot while WAL holds COMMIT */
    CHECK(erminea_kv_begin_write(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_crash, (const uint8_t *)"kA", 2u, (const uint8_t *)"v2", 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_put(&kv_crash, (const uint8_t *)"kC", 2u, (const uint8_t *)"v3", 2u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_commit_write(&kv_crash) == ERMINEA_KV_OK);
    memcpy(erminea_kv_disk_page_ptr(&kv_crash, 0u), snap_disk_p0, KV_PAGE_PAGE_BYTES);
    memset(kv_crash.stage, 0xDD, sizeof(kv_crash.stage));
    memset(&kv_crash.ctrl, 0, sizeof(kv_crash.ctrl));
    memset(&kv_crash.env, 0, sizeof(kv_crash.env));
    kv_tx_init(&kv_crash.ctrl, &kv_crash.env);
    CHECK(erminea_kv_mount(&kv_crash, &rep_c1, &tr_c1) == ERMINEA_KV_OK);
    CHECK(tr_c1 == 0u);
    CHECK(erminea_kv_begin_read(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kA", 2u, &sv_c) == ERMINEA_KV_OK);
    CHECK(sv_c.len == 2u && memcmp(sv_c.ptr, "v2", 2u) == 0);
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kC", 2u, &sv_c) == ERMINEA_KV_OK);
    CHECK(sv_c.len == 2u && memcmp(sv_c.ptr, "v3", 2u) == 0);
    CHECK(erminea_kv_end_read(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_checkpoint(&kv_crash) == ERMINEA_KV_OK);
    /* Re-mount after checkpoint confirms replayed torn page was flushed before WAL truncation */
    CHECK(erminea_kv_close(&kv_crash) == ERMINEA_KV_OK);
    memset(kv_crash.stage, 0xEE, sizeof(kv_crash.stage));
    CHECK(erminea_kv_mount(&kv_crash, &rep_c1, &tr_c1) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_read(&kv_crash) == ERMINEA_KV_OK);
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kA", 2u, &sv_c) == ERMINEA_KV_OK);
    CHECK(sv_c.len == 2u && memcmp(sv_c.ptr, "v2", 2u) == 0);
    CHECK(erminea_kv_get(&kv_crash, (const uint8_t *)"kC", 2u, &sv_c) == ERMINEA_KV_OK);
    CHECK(sv_c.len == 2u && memcmp(sv_c.ptr, "v3", 2u) == 0);
    CHECK(erminea_kv_end_read(&kv_crash) == ERMINEA_KV_OK);

    printf("[KV REGRESS]    OK | zero-fill compact | empty-tx | 3-tx idempotent replay | bad-pid CORRUPT | stray-commit truncated | NO-STEAL+torn-flush\n");
}

static void bench_kv(void) {
#ifdef KV_BENCH_ENABLE
    static ErmineaKv kv;
    CHECK(erminea_kv_format(&kv, 4u) == ERMINEA_KV_OK);
    CHECK(erminea_kv_mount(&kv, NULL, NULL) == ERMINEA_KV_OK);
    CHECK(erminea_kv_begin_write(&kv) == ERMINEA_KV_OK);
    uint8_t val[32];
    make_val(7u, 32u, val);
    uint8_t keys[40][16];
    uint32_t klens[40];
    for (uint32_t i = 0u; i < 40u; ++i) {
        klens[i] = make_key(i, keys[i]);
        CHECK(erminea_kv_put(&kv, keys[i], klens[i], val, 32u) == ERMINEA_KV_OK);
    }
    CHECK(erminea_kv_commit_write(&kv) == ERMINEA_KV_OK);

    const int TRIALS = 7;
    const uint32_t N_GET = 200000u;
    const uint32_t N_PUT = 20000u;
    const uint32_t N_COMP = 50000u;
    const uint32_t N_REPLAY = 5000u;
    uint64_t t_get[7], t_put[7], t_comp[7], t_replay[7];
    uint64_t errs = 0ull, sink = 0ull;
    uint8_t scratch[KV_PAGE_PAGE_BYTES];

    /* Snapshot committed WAL image for replay benchmark */
    static ErmineaKv rkv;
    uint32_t snap_wal_len = kv.wal_len;
    static uint8_t snap_disk[sizeof(kv.disk)];
    static uint8_t snap_wal[sizeof(kv.wal)];
    memcpy(snap_disk, kv.disk, sizeof(snap_disk));
    memcpy(snap_wal, kv.wal, snap_wal_len);

    for (int t = 0; t < TRIALS; ++t) {
        CHECK(erminea_kv_begin_read(&kv) == ERMINEA_KV_OK);
        uint64_t s0 = now_ns();
        for (uint32_t i = 0u; i < N_GET; ++i) {
            uint32_t ki = i % 40u;
            KvWireSlice got;
            errs += (erminea_kv_get(&kv, keys[ki], klens[ki], &got) != ERMINEA_KV_OK);
            sink += got.len + (got.len ? got.ptr[0] : 0u);
        }
        t_get[t] = now_ns() - s0;
        CHECK(erminea_kv_end_read(&kv) == ERMINEA_KV_OK);

        CHECK(erminea_kv_begin_write(&kv) == ERMINEA_KV_OK);
        uint32_t saved_wal = kv.wal_len;
        uint64_t s1 = now_ns();
        for (uint32_t i = 0u; i < N_PUT; ++i) {
            uint32_t ki = i % 40u;
            val[0] = (uint8_t)(i & 0xFFu);
            if (kv.wal_len > ERMINEA_KV_WAL_CAP - 256u) kv.wal_len = saved_wal;
            errs += (erminea_kv_put(&kv, keys[ki], klens[ki], val, 32u) != ERMINEA_KV_OK);
            sink += kv.active_tx_ops;
            kv.active_tx_ops = 0u;
        }
        t_put[t] = now_ns() - s1;
        CHECK(erminea_kv_abort_write(&kv) == ERMINEA_KV_OK);

        const uint8_t *pg0 = erminea_kv_page_cptr(&kv, 0u);
        uint64_t s2 = now_ns();
        for (uint32_t i = 0u; i < N_COMP; ++i) {
            errs += (kv_page_proc_page_compact(pg0, KV_PAGE_PAGE_BYTES, scratch, KV_PAGE_PAGE_BYTES, i) != KV_PAGE_ST_OK);
            sink += scratch[12];
        }
        t_comp[t] = now_ns() - s2;

        uint64_t s3 = now_ns();
        for (uint32_t i = 0u; i < N_REPLAY; ++i) {
            memset(&rkv.ctrl, 0, sizeof(rkv.ctrl));
            memset(&rkv.env, 0, sizeof(rkv.env));
            kv_tx_init(&rkv.ctrl, &rkv.env);
            memcpy(rkv.disk, snap_disk, ERMINEA_KV_SB_BYTES + 4u * KV_PAGE_PAGE_BYTES);
            memcpy(rkv.wal, snap_wal, snap_wal_len);
            rkv.wal_len = snap_wal_len;
            uint32_t rep = 0u, tr = 0u;
            errs += (erminea_kv_mount(&rkv, &rep, &tr) != ERMINEA_KV_OK);
            sink += rep + tr + rkv.next_lsn;
        }
        t_replay[t] = now_ns() - s3;
    }
    qsort(t_get, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_put, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_comp, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_replay, TRIALS, sizeof(uint64_t), cmp_u64);
    printf("[KV BENCH 7T]  get=%.1f ns/op (%.1f..%.1f) | put+wal=%.1f ns/op (%.1f..%.1f) | compact=%.1f ns/pg (%.1f..%.1f) | replay=%.1f us/mnt (%.1f..%.1f) | errs=%llu | sink=%llu\n",
           (double)t_get[3] / N_GET, (double)t_get[0] / N_GET, (double)t_get[6] / N_GET,
           (double)t_put[3] / N_PUT, (double)t_put[0] / N_PUT, (double)t_put[6] / N_PUT,
           (double)t_comp[3] / N_COMP, (double)t_comp[0] / N_COMP, (double)t_comp[6] / N_COMP,
           (double)t_replay[3] / (N_REPLAY * 1000.0), (double)t_replay[0] / (N_REPLAY * 1000.0), (double)t_replay[6] / (N_REPLAY * 1000.0),
           (unsigned long long)errs, (unsigned long long)sink);
    CHECK(erminea_kv_close(&kv) == ERMINEA_KV_OK);
#endif
}

static bool kv_bisim_match_val(const uint8_t *pg, uint32_t voff, uint32_t vlen, uint8_t pst, int32_t exp_val) {
    if (exp_val == 0) return pst == KV_PAGE_ST_NOT_FOUND;
    if (pst != KV_PAGE_ST_OK || vlen != 2u) return false;
    const uint8_t *exp_bytes = (exp_val == 1) ? (const uint8_t *)"v1" : (const uint8_t *)"v2";
    return pg[voff] == exp_bytes[0] && pg[voff + 1u] == exp_bytes[1];
}

typedef struct KvBisimCtx {
    bool inject_skip_flush_bug;
} KvBisimCtx;

static bool kv_bisim_init(void *u, void *p, char *err, size_t err_cap) {
    (void)u;
    ErmineaKv *kv = (ErmineaKv *)p;
    if (erminea_kv_format(kv, 1u) != ERMINEA_KV_OK) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "format failed");
        return false;
    }
    return true;
}

static void kv_bisim_clone(void *u, void *dst_p, const void *src_p) {
    (void)u;
    ErmineaKv *dst = (ErmineaKv *)dst_p;
    const ErmineaKv *src = (const ErmineaKv *)src_p;
    memcpy(dst, src, offsetof(ErmineaKv, pending_off));
    memcpy(dst->disk, src->disk, ERMINEA_KV_SB_BYTES + KV_PAGE_PAGE_BYTES);
    memcpy(dst->stage, src->stage, KV_PAGE_PAGE_BYTES);
    if (src->wal_len > 0u) {
        memcpy(dst->wal, src->wal, src->wal_len);
    }
}

static bool kv_bisim_apply(
    void *u,
    void *p,
    const KvRecoveryAction *act,
    const KvRecoveryModelState *pre,
    const KvRecoveryModelState *post,
    char *err,
    size_t err_cap
) {
    (void)pre;
    (void)post;
    KvBisimCtx *ctx = (KvBisimCtx *)u;
    ErmineaKv *kv = (ErmineaKv *)p;
    static const uint8_t k0[2] = { 'k', '0' };
    static const uint8_t v1[2] = { 'v', '1' };
    static const uint8_t v2[2] = { 'v', '2' };
    ErmineaKvStatus st = ERMINEA_KV_OK;
    switch (act->kind) {
        case KV_RECOVERY_STEP_BEGIN_WRITE:
            st = erminea_kv_begin_write(kv);
            break;
        case KV_RECOVERY_STEP_PUT: {
            const uint8_t *vp = (act->args[0] == 1) ? v1 : v2;
            st = erminea_kv_put(kv, k0, 2u, vp, 2u);
            break;
        }
        case KV_RECOVERY_STEP_DELETE:
            st = erminea_kv_delete(kv, k0, 2u);
            break;
        case KV_RECOVERY_STEP_COMMIT:
            st = erminea_kv_commit_wal_only(kv);
            break;
        case KV_RECOVERY_STEP_FLUSH_DISK:
            if (!ctx->inject_skip_flush_bug) {
                erminea_kv_flush_stage_to_disk(kv);
            }
            break;
        case KV_RECOVERY_STEP_ABORT:
            st = erminea_kv_abort_write(kv);
            break;
        case KV_RECOVERY_STEP_CHECKPOINT:
            st = erminea_kv_checkpoint(kv);
            break;
        case KV_RECOVERY_STEP_POWER_LOSS:
            /* Wipe all volatile RAM state while preserving durable disk + wal + wal_len. */
            memset(&kv->ctrl, 0, sizeof(kv->ctrl));
            memset(&kv->env, 0, sizeof(kv->env));
            kv->page_count = 0u;
            kv->checkpoint_lsn = 0ull;
            kv->next_lsn = 0ull;
            kv->next_tx_id = 0u;
            kv->active_tx_id = 0u;
            kv->active_tx_ops = 0u;
            kv->tx_saved_wal_len = 0u;
            kv->tx_saved_next_lsn = 0ull;
            memset(kv->stage, 0, KV_PAGE_PAGE_BYTES);
            break;
        case KV_RECOVERY_STEP_MOUNT:
            st = erminea_kv_mount(kv, NULL, NULL);
            break;
    }
    if (st != ERMINEA_KV_OK) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "apply action returned error");
        return false;
    }
    return true;
}

static bool kv_bisim_check(
    void *u,
    void *p,
    const KvRecoveryModelState *exp,
    char *err,
    size_t err_cap
) {
    (void)u;
    ErmineaKv *kv = (ErmineaKv *)p;
    static const uint8_t k0[2] = { 'k', '0' };

    /* 1. Durable superblock + durable disk page 0 must match in every state (including Crashed). */
    KvWireSuperblock sb;
    if (kv_wire_superblock_parse_exact(kv->disk, ERMINEA_KV_SB_BYTES, &sb) != KV_WIRE_LENS_OK) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "superblock parse failed");
        return false;
    }
    if (sb.checkpoint_lsn != (uint64_t)exp->checkpoint_lsn) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "durable checkpoint_lsn mismatch");
        return false;
    }
    const uint8_t *dpg = kv->disk + ERMINEA_KV_SB_BYTES;
    uint32_t d_lsn = kv_wire_lens_read_u32_le(dpg + 12u);
    if (d_lsn != (uint32_t)exp->disk_lsn) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "durable disk_lsn mismatch");
        return false;
    }
    uint32_t d_idx = 0u, d_off = 0u, d_len = 0u;
    uint8_t d_pst = KV_PAGE_ST_CORRUPT;
    if (!kv_page_try_page_find_slot(dpg, KV_PAGE_PAGE_BYTES, k0, 2u, &d_idx, &d_off, &d_len, &d_pst) ||
        !kv_bisim_match_val(dpg, d_off, d_len, d_pst, exp->disk_val)) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "durable disk_val mismatch");
        return false;
    }

    if (exp->phase == KV_RECOVERY_PHASE_CRASHED) {
        if (kv->page_count != 0u) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "volatile page_count survived power_loss");
            return false;
        }
        return true;
    }

    const kv_tx_policy_t *pol = kv_tx_policy(&kv->ctrl, &kv->env);
    if (exp->phase == KV_RECOVERY_PHASE_CLOSED) {
        if (pol->readable || pol->writable) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "Closed phase must not be readable/writable");
            return false;
        }
        return true;
    }

    if (exp->phase == KV_RECOVERY_PHASE_WRITING) {
        if (!pol->readable || !pol->writable) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "Writing phase policy mismatch");
            return false;
        }
    } else {
        if (!pol->readable || pol->writable) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "Idle/Committing phase policy mismatch");
            return false;
        }
    }

    if (kv->next_lsn != (uint64_t)exp->next_lsn || kv->next_tx_id != (uint32_t)exp->next_tx) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "next_lsn or next_tx mismatch");
        return false;
    }
    const uint8_t *spg = erminea_kv_page_cptr(kv, 0u);
    if (kv_wire_lens_read_u32_le(spg + 12u) != (uint32_t)exp->stage_lsn) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "stage_lsn mismatch");
        return false;
    }

    bool opened_read = false;
    if (exp->phase != KV_RECOVERY_PHASE_WRITING) {
        if (erminea_kv_begin_read(kv) != ERMINEA_KV_OK) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "begin_read failed");
            return false;
        }
        opened_read = true;
    }
    KvWireSlice got;
    ErmineaKvStatus gst = erminea_kv_get(kv, k0, 2u, &got);
    bool val_ok = false;
    if (exp->stage_val == 0) {
        val_ok = (gst == ERMINEA_KV_NOT_FOUND);
    } else if (gst == ERMINEA_KV_OK && got.len == 2u && got.ptr != NULL) {
        const uint8_t *ev = (exp->stage_val == 1) ? (const uint8_t *)"v1" : (const uint8_t *)"v2";
        val_ok = (got.ptr[0] == ev[0] && got.ptr[1] == ev[1]);
    }
    if (opened_read) {
        if (erminea_kv_end_read(kv) != ERMINEA_KV_OK) {
            (void)kv_recovery_model_append_str(err, err_cap, 0u, "end_read failed");
            return false;
        }
    }
    if (!val_ok) {
        (void)kv_recovery_model_append_str(err, err_cap, 0u, "stage_val via erminea_kv_get mismatch");
        return false;
    }
    return true;
}

static void verify_model_bisimulation(void) {
    static KvRecoveryModelArena arena;
    static KvRecoveryConformanceReport rep;
    static ErmineaKv scratch;
    static ErmineaKv stack_kvs[24];
    void *stack_ptrs[24];
    for (uint32_t i = 0u; i < 24u; ++i) stack_ptrs[i] = &stack_kvs[i];

    KvBisimCtx ok_ctx = { false };
    KvRecoveryConformanceAdapter adapter = {
        &ok_ctx, &scratch, stack_ptrs, 24u,
        kv_bisim_init, kv_bisim_clone, kv_bisim_apply, kv_bisim_check
    };
    if (!kv_recovery_model_run_conformance(&arena, &adapter, &rep)) {
        fprintf(stderr, "BISIM FAILED at state=%u action=%s detail=%s trace=%s\n",
                rep.failed_state_idx,
                rep.failed_action ? rep.failed_action : "(none)",
                rep.detail,
                rep.shortest_trace);
        abort();
    }
    CHECK(rep.ok && rep.reachable_states > 10000u && rep.transitions_checked > 50000ull);
    uint32_t ok_states = rep.reachable_states;
    uint64_t ok_trans = rep.transitions_checked;

    /* Negative test: skipping disk flush must be caught with shortest BFS trace. */
    KvBisimCtx bad_ctx = { true };
    adapter.user_ctx = &bad_ctx;
    CHECK(!kv_recovery_model_run_conformance(&arena, &adapter, &rep));
    CHECK(rep.shortest_trace[0] != '\0');
    printf("[KV BISIM]      OK | states=%u transitions=%llu | negative drift caught (%s)\n",
           ok_states, (unsigned long long)ok_trans, rep.shortest_trace);
}

int main(void) {
    verify_fuzz_and_recovery();
    verify_ctrl_holds_and_preempt();
    verify_glue_regressions();
    verify_model_bisimulation();
    bench_kv();
    return 0;
}
