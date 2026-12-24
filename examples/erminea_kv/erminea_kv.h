#ifndef ERMINEA_KV_H
#define ERMINEA_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "generated/kv_page.h"
#include "generated/kv_wire.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KvTxEnv {
    bool io_fault;
    bool fail_lock;
    bool fail_pin;
    bool fail_stage;
    int32_t open_locks;
    int32_t open_pins;
    int32_t open_stages;
    int32_t next_tok;
} KvTxEnv;

static inline bool kv_env_has_io_fault(const KvTxEnv *env) {
    return env->io_fault;
}
static inline bool kv_env_acquire_db_lock(KvTxEnv *env, int32_t *out) {
    if (env->fail_lock) return false;
    *out = ++env->next_tok;
    env->open_locks++;
    return true;
}
static inline void kv_env_release_db_lock(KvTxEnv *env, int32_t tok) {
    (void)tok;
    env->open_locks--;
}
static inline bool kv_env_pin_snapshot(KvTxEnv *env, int32_t db_lock, int32_t *out) {
    if (db_lock <= 0 || env->fail_pin) return false;
    *out = ++env->next_tok;
    env->open_pins++;
    return true;
}
static inline void kv_env_unpin_snapshot(KvTxEnv *env, int32_t db_lock, int32_t tok) {
    (void)db_lock;
    (void)tok;
    env->open_pins--;
}
static inline bool kv_env_acquire_stage(KvTxEnv *env, int32_t db_lock, int32_t *out) {
    if (db_lock <= 0 || env->fail_stage) return false;
    *out = ++env->next_tok;
    env->open_stages++;
    return true;
}
static inline void kv_env_release_stage(KvTxEnv *env, int32_t db_lock, int32_t tok) {
    (void)db_lock;
    (void)tok;
    env->open_stages--;
}

#ifdef __cplusplus
}
#endif

#include "generated/kv_tx_ctrl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ERMINEA_KV_SB_BYTES 32u
#define ERMINEA_KV_MAX_PAGES 8u
#define ERMINEA_KV_WAL_CAP (256u * 1024u)
#define ERMINEA_KV_MAX_TX_OPS 256u

typedef enum ErmineaKvStatus {
    ERMINEA_KV_OK = 0,
    ERMINEA_KV_NOT_FOUND = 1,
    ERMINEA_KV_FULL = 2,
    ERMINEA_KV_WAL_FULL = 3,
    ERMINEA_KV_BAD_STATE = 4,
    ERMINEA_KV_BAD_ARG = 5,
    ERMINEA_KV_CORRUPT = 6,
    ERMINEA_KV_PREEMPTED = 7
} ErmineaKvStatus;

typedef struct ErmineaKv {
    KvTxCtrl ctrl;
    KvTxEnv env;
    uint32_t page_count;
    uint64_t checkpoint_lsn;
    uint64_t next_lsn;
    uint32_t next_tx_id;
    uint32_t active_tx_id;
    uint32_t active_tx_ops;
    uint32_t wal_len;
    uint32_t tx_saved_wal_len;
    uint64_t tx_saved_next_lsn;
    uint32_t pending_off[ERMINEA_KV_MAX_TX_OPS];
    uint32_t pending_len[ERMINEA_KV_MAX_TX_OPS];
    uint8_t compact_scratch[KV_PAGE_PAGE_BYTES];
    uint8_t disk[ERMINEA_KV_SB_BYTES + ERMINEA_KV_MAX_PAGES * KV_PAGE_PAGE_BYTES];
    uint8_t stage[ERMINEA_KV_MAX_PAGES * KV_PAGE_PAGE_BYTES];
    uint8_t wal[ERMINEA_KV_WAL_CAP];
} ErmineaKv;

static inline uint8_t *erminea_kv_disk_page_ptr(ErmineaKv *kv, uint32_t page_id) {
    return kv->disk + ERMINEA_KV_SB_BYTES + page_id * KV_PAGE_PAGE_BYTES;
}

static inline uint8_t *erminea_kv_page_ptr(ErmineaKv *kv, uint32_t page_id) {
    return kv->stage + page_id * KV_PAGE_PAGE_BYTES;
}

static inline const uint8_t *erminea_kv_page_cptr(const ErmineaKv *kv, uint32_t page_id) {
    return kv->stage + page_id * KV_PAGE_PAGE_BYTES;
}

static inline uint32_t erminea_kv_route_page(const ErmineaKv *kv, const uint8_t *key, uint32_t key_len) {
    uint32_t h = kv_page_proc_fnv1a32_span(key, key_len, 0u, key_len);
    return h % kv->page_count;
}

static inline ErmineaKvStatus erminea_kv_write_superblock(ErmineaKv *kv, uint64_t cp_lsn) {
    KvWireSuperblock sb;
    memset(&sb, 0, sizeof(sb));
    sb.version = 1u;
    sb.crc32 = 0u;
    sb.checkpoint_lsn = cp_lsn;
    sb.page_count = kv->page_count;
    uint32_t written = 0u, needed = 0u;
    if (kv_wire_superblock_emit_marked(&sb, kv->disk, ERMINEA_KV_SB_BYTES, &written, &needed) != KV_WIRE_LENS_OK) {
        return ERMINEA_KV_CORRUPT;
    }
    if (written != ERMINEA_KV_SB_BYTES || sb.end_pos != written) {
        return ERMINEA_KV_CORRUPT;
    }
    uint32_t crc = kv_page_proc_fnv1a32_span(kv->disk, written, sb.body_pos, sb.end_pos - sb.body_pos);
    kv_wire_lens_write_u32_le(kv->disk + sb.crc_pos, crc);
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_append_wal(ErmineaKv *kv, KvWireWalRecord *rec, uint32_t *out_written) {
    uint32_t rem = ERMINEA_KV_WAL_CAP - kv->wal_len;
    rec->crc32 = 0u;
    uint32_t written = 0u, needed = 0u;
    KvWireLensStatus st = kv_wire_wal_record_emit_marked(rec, kv->wal + kv->wal_len, rem, &written, &needed);
    if (st == KV_WIRE_LENS_ERR_NEED_GROW) return ERMINEA_KV_WAL_FULL;
    if (st != KV_WIRE_LENS_OK) return ERMINEA_KV_BAD_ARG;
    uint8_t *frame = kv->wal + kv->wal_len;
    uint32_t crc = kv_page_proc_fnv1a32_span(frame, written, rec->body_pos, rec->end_pos - rec->body_pos);
    kv_wire_lens_write_u32_le(frame + rec->crc_pos, crc);
    kv->wal_len += written;
    if (out_written != NULL) *out_written = written;
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_format(ErmineaKv *kv, uint32_t page_count) {
    if (kv == NULL || page_count == 0u || page_count > ERMINEA_KV_MAX_PAGES) {
        return ERMINEA_KV_BAD_ARG;
    }
    memset(kv, 0, sizeof(*kv));
    kv->page_count = page_count;
    kv->checkpoint_lsn = 0ull;
    kv->next_lsn = 1ull;
    kv->next_tx_id = 1u;
    kv_tx_init(&kv->ctrl, &kv->env);
    for (uint32_t p = 0u; p < page_count; ++p) {
        kv_page_proc_page_init(erminea_kv_disk_page_ptr(kv, p), KV_PAGE_PAGE_BYTES, 0u);
    }
    memcpy(kv->stage, kv->disk + ERMINEA_KV_SB_BYTES, (size_t)page_count * KV_PAGE_PAGE_BYTES);
    return erminea_kv_write_superblock(kv, 0ull);
}

static inline ErmineaKvStatus erminea_kv_map_ctrl_err(kv_tx_status_t st) {
    if (st == KV_TX_ERR_PREEMPTED) return ERMINEA_KV_PREEMPTED;
    return ERMINEA_KV_BAD_STATE;
}

static inline ErmineaKvStatus erminea_kv_apply_put_to_page(
    ErmineaKv *kv,
    uint32_t page_id,
    const uint8_t *key,
    uint32_t key_len,
    const uint8_t *val,
    uint32_t val_len,
    uint32_t lsn32
) {
    uint8_t *pg = erminea_kv_page_ptr(kv, page_id);
    uint8_t st = kv_page_proc_page_put(pg, KV_PAGE_PAGE_BYTES, key, key_len, val, val_len, lsn32);
    if (st == KV_PAGE_ST_NEED_COMPACT) {
        uint8_t cst = kv_page_proc_page_compact(pg, KV_PAGE_PAGE_BYTES, kv->compact_scratch, KV_PAGE_PAGE_BYTES, lsn32);
        if (cst != KV_PAGE_ST_OK) return ERMINEA_KV_CORRUPT;
        memcpy(pg, kv->compact_scratch, KV_PAGE_PAGE_BYTES);
        st = kv_page_proc_page_put(pg, KV_PAGE_PAGE_BYTES, key, key_len, val, val_len, lsn32);
    }
    if (st == KV_PAGE_ST_OK) return ERMINEA_KV_OK;
    if (st == KV_PAGE_ST_FULL || st == KV_PAGE_ST_NEED_COMPACT) return ERMINEA_KV_FULL;
    return ERMINEA_KV_CORRUPT;
}

static inline ErmineaKvStatus erminea_kv_mount(ErmineaKv *kv, uint32_t *out_replayed_ops, uint32_t *out_truncated_bytes) {
    if (out_replayed_ops != NULL) *out_replayed_ops = 0u;
    if (out_truncated_bytes != NULL) *out_truncated_bytes = 0u;
    if (kv == NULL) return ERMINEA_KV_BAD_ARG;
    kv_tx_status_t cst = kv_tx_mount(&kv->ctrl, &kv->env);
    if (cst != KV_TX_OK) return erminea_kv_map_ctrl_err(cst);

    KvWireSuperblock sb;
    if (kv_wire_superblock_parse_exact(kv->disk, ERMINEA_KV_SB_BYTES, &sb) != KV_WIRE_LENS_OK ||
        sb.page_count == 0u || sb.page_count > ERMINEA_KV_MAX_PAGES ||
        sb.end_pos != ERMINEA_KV_SB_BYTES || sb.body_pos > sb.end_pos) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return ERMINEA_KV_CORRUPT;
    }
    uint32_t calc_sb_crc = kv_page_proc_fnv1a32_span(kv->disk, ERMINEA_KV_SB_BYTES, sb.body_pos, sb.end_pos - sb.body_pos);
    if (calc_sb_crc != sb.crc32) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return ERMINEA_KV_CORRUPT;
    }
    if (kv_wire_superblock_canon_exact_in_place(kv->disk, ERMINEA_KV_SB_BYTES) != KV_WIRE_LENS_OK) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return ERMINEA_KV_CORRUPT;
    }
    kv->page_count = sb.page_count;
    kv->checkpoint_lsn = sb.checkpoint_lsn;
    kv->next_lsn = sb.checkpoint_lsn + 1ull;
    kv->next_tx_id = 1u;
    memcpy(kv->stage, kv->disk + ERMINEA_KV_SB_BYTES, (size_t)kv->page_count * KV_PAGE_PAGE_BYTES);

    for (uint32_t p = 0u; p < kv->page_count; ++p) {
        if (!kv_page_proc_page_validate(erminea_kv_page_cptr(kv, p), KV_PAGE_PAGE_BYTES)) {
            kv->env.io_fault = true;
            kv_tx_reconcile(&kv->ctrl, &kv->env);
            return ERMINEA_KV_CORRUPT;
        }
    }

    uint32_t pending_cnt = 0u;
    uint32_t pending_tx = 0u;
    bool has_pending_tx = false;
    uint32_t pos = 0u;
    uint32_t committed_end = 0u;
    uint32_t replayed = 0u;

    while (pos < kv->wal_len) {
        uint8_t *frame = kv->wal + pos;
        uint32_t rem = kv->wal_len - pos;
        KvWireWalRecord rec;
        uint32_t consumed = 0u;
        KvWireLensStatus wst = kv_wire_wal_record_parse_prefix(frame, rem, &rec, &consumed);
        if (wst != KV_WIRE_LENS_OK) break;
        if (rec.end_pos != consumed || rec.body_pos > rec.end_pos) break;
        uint32_t calc_crc = kv_page_proc_fnv1a32_span(frame, consumed, rec.body_pos, rec.end_pos - rec.body_pos);
        if (calc_crc != rec.crc32) break;
        if (kv_wire_wal_record_canon_in_place(frame, consumed, NULL) != KV_WIRE_LENS_OK) break;

        if (rec.lsn <= kv->checkpoint_lsn) {
            if (rec.op.tag == KV_WIRE_WAL_OP_COMMIT && rec.tx_id >= kv->next_tx_id) {
                kv->next_tx_id = rec.tx_id + 1u;
            }
            pos += consumed;
            committed_end = pos;
            continue;
        }

        if (rec.op.tag == KV_WIRE_WAL_OP_CHECKPOINT) {
            if (has_pending_tx) break;
            if (rec.op.as.checkpoint.safe_lsn > kv->checkpoint_lsn) {
                kv->checkpoint_lsn = rec.op.as.checkpoint.safe_lsn;
            }
            if (rec.lsn >= kv->next_lsn) kv->next_lsn = rec.lsn + 1ull;
            pos += consumed;
            committed_end = pos;
            continue;
        }

        if (rec.op.tag == KV_WIRE_WAL_OP_PUT || rec.op.tag == KV_WIRE_WAL_OP_DELETE) {
            if (rec.tx_id == 0u) break;
            if (!has_pending_tx) {
                has_pending_tx = true;
                pending_tx = rec.tx_id;
            } else if (rec.tx_id != pending_tx) {
                break;
            }
            if (pending_cnt >= ERMINEA_KV_MAX_TX_OPS) break;
            kv->pending_off[pending_cnt] = pos;
            kv->pending_len[pending_cnt] = consumed;
            pending_cnt++;
            pos += consumed;
            continue;
        }

        if (rec.op.tag == KV_WIRE_WAL_OP_COMMIT) {
            uint32_t expected_ops = rec.op.as.commit.committed_ops;
            bool valid_commit = rec.tx_id != 0u &&
                ((expected_ops == 0u)
                    ? (!has_pending_tx)
                    : (has_pending_tx && rec.tx_id == pending_tx && expected_ops == pending_cnt));
            if (!valid_commit) break;

            for (uint32_t i = 0u; i < pending_cnt; ++i) {
                KvWireWalRecord pr;
                if (kv_wire_wal_record_parse_exact(
                        kv->wal + kv->pending_off[i], kv->pending_len[i], &pr) != KV_WIRE_LENS_OK) {
                    kv->env.io_fault = true;
                    kv_tx_reconcile(&kv->ctrl, &kv->env);
                    return ERMINEA_KV_CORRUPT;
                }
                uint32_t lsn32 = (uint32_t)(pr.lsn & 0xffffffffull);
                if (pr.op.tag == KV_WIRE_WAL_OP_PUT) {
                    uint32_t pid = pr.op.as.put.page_id;
                    if (pid >= kv->page_count ||
                        pid != erminea_kv_route_page(kv, pr.op.as.put.key.ptr, pr.op.as.put.key.len)) {
                        kv->env.io_fault = true;
                        kv_tx_reconcile(&kv->ctrl, &kv->env);
                        return ERMINEA_KV_CORRUPT;
                    }
                    uint32_t page_lsn = kv_wire_lens_read_u32_le(erminea_kv_page_cptr(kv, pid) + 12u);
                    if (pr.lsn > (uint64_t)page_lsn) {
                        ErmineaKvStatus ast = erminea_kv_apply_put_to_page(
                            kv,
                            pid,
                            pr.op.as.put.key.ptr,
                            pr.op.as.put.key.len,
                            pr.op.as.put.val.ptr,
                            pr.op.as.put.val.len,
                            lsn32
                        );
                        if (ast != ERMINEA_KV_OK) {
                            kv->env.io_fault = true;
                            kv_tx_reconcile(&kv->ctrl, &kv->env);
                            return ERMINEA_KV_CORRUPT;
                        }
                    }
                } else if (pr.op.tag == KV_WIRE_WAL_OP_DELETE) {
                    uint32_t pid = pr.op.as.delete_.page_id;
                    if (pid >= kv->page_count ||
                        pid != erminea_kv_route_page(kv, pr.op.as.delete_.key.ptr, pr.op.as.delete_.key.len)) {
                        kv->env.io_fault = true;
                        kv_tx_reconcile(&kv->ctrl, &kv->env);
                        return ERMINEA_KV_CORRUPT;
                    }
                    uint32_t page_lsn = kv_wire_lens_read_u32_le(erminea_kv_page_cptr(kv, pid) + 12u);
                    if (pr.lsn > (uint64_t)page_lsn) {
                        uint8_t dst = kv_page_proc_page_delete(
                            erminea_kv_page_ptr(kv, pid),
                            KV_PAGE_PAGE_BYTES,
                            pr.op.as.delete_.key.ptr,
                            pr.op.as.delete_.key.len,
                            lsn32
                        );
                        if (dst != KV_PAGE_ST_OK && dst != KV_PAGE_ST_NOT_FOUND) {
                            kv->env.io_fault = true;
                            kv_tx_reconcile(&kv->ctrl, &kv->env);
                            return ERMINEA_KV_CORRUPT;
                        }
                    }
                }
                replayed++;
            }
            if (rec.tx_id >= kv->next_tx_id) kv->next_tx_id = rec.tx_id + 1u;
            if (rec.lsn >= kv->next_lsn) kv->next_lsn = rec.lsn + 1ull;
            pending_cnt = 0u;
            pending_tx = 0u;
            has_pending_tx = false;
            pos += consumed;
            committed_end = pos;
            continue;
        }
        break;
    }

    if (out_truncated_bytes != NULL) *out_truncated_bytes = kv->wal_len - committed_end;
    kv->wal_len = committed_end;
    if (out_replayed_ops != NULL) *out_replayed_ops = replayed;
    /* Persist recovered stage so subsequent begin_write+abort cannot revert committed state. */
    if (replayed > 0u) {
        memcpy(kv->disk + ERMINEA_KV_SB_BYTES, kv->stage, (size_t)kv->page_count * KV_PAGE_PAGE_BYTES);
    }

    cst = kv_tx_finish_recovery(&kv->ctrl, &kv->env);
    if (cst != KV_TX_OK) return erminea_kv_map_ctrl_err(cst);
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_begin_read(ErmineaKv *kv) {
    kv_tx_status_t st = kv_tx_begin_read(&kv->ctrl, &kv->env);
    return st == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(st);
}

static inline ErmineaKvStatus erminea_kv_end_read(ErmineaKv *kv) {
    kv_tx_status_t st = kv_tx_end_read(&kv->ctrl, &kv->env);
    return st == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(st);
}

static inline ErmineaKvStatus erminea_kv_get(
    ErmineaKv *kv,
    const uint8_t *key,
    uint32_t key_len,
    KvWireSlice *out_val
) {
    if (out_val != NULL) { out_val->ptr = NULL; out_val->len = 0u; }
    if (kv == NULL || key == NULL || key_len == 0u || key_len > KV_PAGE_MAX_KEY_LEN || out_val == NULL) {
        return ERMINEA_KV_BAD_ARG;
    }
    if (!kv_tx_policy(&kv->ctrl, &kv->env)->readable) return ERMINEA_KV_BAD_STATE;
    uint32_t pid = erminea_kv_route_page(kv, key, key_len);
    const uint8_t *pg = erminea_kv_page_cptr(kv, pid);
    uint32_t idx = 0u, voff = 0u, vlen = 0u;
    uint8_t pst = KV_PAGE_ST_CORRUPT;
    if (!kv_page_try_page_find_slot(pg, KV_PAGE_PAGE_BYTES, key, key_len, &idx, &voff, &vlen, &pst)) {
        return ERMINEA_KV_BAD_ARG;
    }
    if (pst == KV_PAGE_ST_CORRUPT) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return ERMINEA_KV_CORRUPT;
    }
    if (pst == KV_PAGE_ST_NOT_FOUND) return ERMINEA_KV_NOT_FOUND;
    out_val->ptr = (vlen == 0u) ? NULL : (pg + voff);
    out_val->len = vlen;
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_begin_write(ErmineaKv *kv) {
    kv_tx_status_t st = kv_tx_begin_write(&kv->ctrl, &kv->env);
    if (st != KV_TX_OK) return erminea_kv_map_ctrl_err(st);
    kv->active_tx_id = kv->next_tx_id++;
    kv->active_tx_ops = 0u;
    kv->tx_saved_wal_len = kv->wal_len;
    kv->tx_saved_next_lsn = kv->next_lsn;
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_put(
    ErmineaKv *kv,
    const uint8_t *key,
    uint32_t key_len,
    const uint8_t *val,
    uint32_t val_len
) {
    if (kv == NULL || key == NULL || key_len == 0u || key_len > KV_PAGE_MAX_KEY_LEN ||
        val_len > KV_PAGE_MAX_VAL_LEN || (val_len > 0u && val == NULL)) {
        return ERMINEA_KV_BAD_ARG;
    }
    if (!kv_tx_policy(&kv->ctrl, &kv->env)->writable) return ERMINEA_KV_BAD_STATE;
    if (kv->active_tx_ops >= ERMINEA_KV_MAX_TX_OPS) return ERMINEA_KV_WAL_FULL;

    uint32_t pid = erminea_kv_route_page(kv, key, key_len);
    uint64_t lsn = kv->next_lsn;
    uint32_t saved_wal = kv->wal_len;

    KvWireWalRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.lsn = lsn;
    rec.tx_id = kv->active_tx_id;
    rec.op.tag = KV_WIRE_WAL_OP_PUT;
    rec.op.as.put.page_id = (uint16_t)pid;
    rec.op.as.put.key.ptr = key;
    rec.op.as.put.key.len = key_len;
    rec.op.as.put.val.ptr = val;
    rec.op.as.put.val.len = val_len;
    ErmineaKvStatus wst = erminea_kv_append_wal(kv, &rec, NULL);
    if (wst != ERMINEA_KV_OK) return wst;

    ErmineaKvStatus pst = erminea_kv_apply_put_to_page(
        kv, pid, key, key_len, val, val_len, (uint32_t)(lsn & 0xffffffffull)
    );
    if (pst != ERMINEA_KV_OK) {
        kv->wal_len = saved_wal;
        if (pst == ERMINEA_KV_CORRUPT) {
            kv->env.io_fault = true;
            kv_tx_reconcile(&kv->ctrl, &kv->env);
        }
        return pst;
    }
    kv->next_lsn++;
    kv->active_tx_ops++;
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_delete(
    ErmineaKv *kv,
    const uint8_t *key,
    uint32_t key_len
) {
    if (kv == NULL || key == NULL || key_len == 0u || key_len > KV_PAGE_MAX_KEY_LEN) {
        return ERMINEA_KV_BAD_ARG;
    }
    if (!kv_tx_policy(&kv->ctrl, &kv->env)->writable) return ERMINEA_KV_BAD_STATE;
    if (kv->active_tx_ops >= ERMINEA_KV_MAX_TX_OPS) return ERMINEA_KV_WAL_FULL;

    uint32_t pid = erminea_kv_route_page(kv, key, key_len);
    uint64_t lsn = kv->next_lsn;
    uint32_t saved_wal = kv->wal_len;

    KvWireWalRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.lsn = lsn;
    rec.tx_id = kv->active_tx_id;
    rec.op.tag = KV_WIRE_WAL_OP_DELETE;
    rec.op.as.delete_.page_id = (uint16_t)pid;
    rec.op.as.delete_.key.ptr = key;
    rec.op.as.delete_.key.len = key_len;
    ErmineaKvStatus wst = erminea_kv_append_wal(kv, &rec, NULL);
    if (wst != ERMINEA_KV_OK) return wst;

    uint8_t dst = kv_page_proc_page_delete(
        erminea_kv_page_ptr(kv, pid), KV_PAGE_PAGE_BYTES, key, key_len, (uint32_t)(lsn & 0xffffffffull)
    );
    if (dst == KV_PAGE_ST_CORRUPT) {
        kv->wal_len = saved_wal;
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return ERMINEA_KV_CORRUPT;
    }
    if (dst == KV_PAGE_ST_NOT_FOUND) {
        kv->wal_len = saved_wal;
        return ERMINEA_KV_NOT_FOUND;
    }
    kv->next_lsn++;
    kv->active_tx_ops++;
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_commit_wal_only(ErmineaKv *kv) {
    if (!kv_tx_policy(&kv->ctrl, &kv->env)->writable) return ERMINEA_KV_BAD_STATE;
    KvWireWalRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.lsn = kv->next_lsn;
    rec.tx_id = kv->active_tx_id;
    rec.op.tag = KV_WIRE_WAL_OP_COMMIT;
    rec.op.as.commit.committed_ops = kv->active_tx_ops;
    ErmineaKvStatus wst = erminea_kv_append_wal(kv, &rec, NULL);
    if (wst != ERMINEA_KV_OK) return wst;
    kv->next_lsn++;
    kv->active_tx_ops = 0u;
    kv_tx_status_t cst = kv_tx_commit_write(&kv->ctrl, &kv->env);
    return cst == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(cst);
}

static inline void erminea_kv_flush_stage_to_disk(ErmineaKv *kv) {
    memcpy(kv->disk + ERMINEA_KV_SB_BYTES, kv->stage, (size_t)kv->page_count * KV_PAGE_PAGE_BYTES);
}

static inline ErmineaKvStatus erminea_kv_commit_write(ErmineaKv *kv) {
    ErmineaKvStatus wst = erminea_kv_commit_wal_only(kv);
    if (wst != ERMINEA_KV_OK) return wst;
    /* NO-STEAL redo-only: COMMIT is durable in WAL before flushing volatile stage -> disk. */
    erminea_kv_flush_stage_to_disk(kv);
    return ERMINEA_KV_OK;
}

static inline ErmineaKvStatus erminea_kv_abort_write(ErmineaKv *kv) {
    if (!kv_tx_policy(&kv->ctrl, &kv->env)->writable) return ERMINEA_KV_BAD_STATE;
    memcpy(kv->stage, kv->disk + ERMINEA_KV_SB_BYTES, (size_t)kv->page_count * KV_PAGE_PAGE_BYTES);
    kv->wal_len = kv->tx_saved_wal_len;
    kv->next_lsn = kv->tx_saved_next_lsn;
    kv->active_tx_ops = 0u;
    kv_tx_status_t cst = kv_tx_abort_write(&kv->ctrl, &kv->env);
    return cst == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(cst);
}

static inline ErmineaKvStatus erminea_kv_checkpoint(ErmineaKv *kv) {
    kv_tx_status_t cst = kv_tx_begin_checkpoint(&kv->ctrl, &kv->env);
    if (cst != KV_TX_OK) return erminea_kv_map_ctrl_err(cst);
    /* Flush recovered/committed volatile stage before advancing checkpoint_lsn and truncating WAL. */
    memcpy(kv->disk + ERMINEA_KV_SB_BYTES, kv->stage, (size_t)kv->page_count * KV_PAGE_PAGE_BYTES);
    uint64_t safe = kv->next_lsn - 1ull;
    ErmineaKvStatus sst = erminea_kv_write_superblock(kv, safe);
    if (sst != ERMINEA_KV_OK) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return sst;
    }
    kv->checkpoint_lsn = safe;
    kv->wal_len = 0u;
    KvWireWalRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.lsn = kv->next_lsn++;
    rec.tx_id = 0u;
    rec.op.tag = KV_WIRE_WAL_OP_CHECKPOINT;
    rec.op.as.checkpoint.safe_lsn = safe;
    ErmineaKvStatus wst = erminea_kv_append_wal(kv, &rec, NULL);
    if (wst != ERMINEA_KV_OK) {
        kv->env.io_fault = true;
        kv_tx_reconcile(&kv->ctrl, &kv->env);
        return wst;
    }
    cst = kv_tx_finish_recovery(&kv->ctrl, &kv->env);
    return cst == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(cst);
}

static inline ErmineaKvStatus erminea_kv_close(ErmineaKv *kv) {
    kv_tx_status_t cst = kv_tx_close(&kv->ctrl, &kv->env);
    return cst == KV_TX_OK ? ERMINEA_KV_OK : erminea_kv_map_ctrl_err(cst);
}

#ifdef __cplusplus
}
#endif

#endif
