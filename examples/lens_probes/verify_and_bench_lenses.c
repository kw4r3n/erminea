#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lens_probes_all.h"

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            abort();                                                                \
        }                                                                           \
    } while (0)

#ifdef LENS_BENCH_ENABLE
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#endif

/* =========================================================================
 * A1: Microtonal CLAP plugin state chunk (mock clap_ostream/clap_istream + Sans-I/O realloc)
 * ========================================================================= */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    size_t rpos;
} MockStream;

static int64_t mock_ostream_write(MockStream *s, const uint8_t *buf, uint64_t size) {
    uint64_t chunk = size > 7u ? 7u : size;
    if (s->len + (size_t)chunk > s->cap) {
        size_t ncap = s->cap ? s->cap * 2u : 32u;
        while (ncap < s->len + (size_t)chunk) ncap *= 2u;
        uint8_t *nd = (uint8_t *)realloc(s->data, ncap);
        if (!nd) return -1;
        s->data = nd;
        s->cap = ncap;
    }
    memcpy(s->data + s->len, buf, (size_t)chunk);
    s->len += (size_t)chunk;
    return (int64_t)chunk;
}

static int64_t mock_istream_read(MockStream *s, uint8_t *buf, uint64_t size) {
    if (s->rpos >= s->len) return 0;
    size_t rem = s->len - s->rpos;
    size_t chunk = (size_t)size < rem ? (size_t)size : rem;
    if (chunk > 7u) chunk = 7u;
    memcpy(buf, s->data + s->rpos, chunk);
    s->rpos += chunk;
    return (int64_t)chunk;
}

static bool write_all_stream(MockStream *s, const uint8_t *buf, uint32_t len) {
    uint32_t off = 0u;
    while (off < len) {
        int64_t n = mock_ostream_write(s, buf + off, (uint64_t)(len - off));
        if (n <= 0) return false;
        off += (uint32_t)n;
    }
    return true;
}

static uint32_t read_all_stream(MockStream *s, uint8_t *buf, uint32_t cap) {
    uint32_t off = 0u;
    while (off < cap) {
        int64_t n = mock_istream_read(s, buf + off, (uint64_t)(cap - off));
        if (n <= 0) break;
        off += (uint32_t)n;
    }
    return off;
}

static bool clap_emit_alloc(const ClapState *st, uint8_t **out_buf, uint32_t *out_len) {
    uint32_t written = 0u, needed = 0u;
    ClapStateLensStatus rc = clap_state_clap_state_emit(st, NULL, 0u, &written, &needed);
    if (rc != CLAP_STATE_LENS_ERR_NEED_GROW && rc != CLAP_STATE_LENS_OK) return false;
    uint8_t *buf = (uint8_t *)malloc(needed);
    if (!buf) return false;
    rc = clap_state_clap_state_emit(st, buf, needed, &written, &needed);
    if (rc != CLAP_STATE_LENS_OK || written != needed) {
        free(buf);
        return false;
    }
    *out_buf = buf;
    *out_len = written;
    return true;
}

static void verify_a1_clap_state(void) {
    const uint8_t preset[] = "Lattice13";
    ClapState v2;
    memset(&v2, 0, sizeof(v2));
    v2.body.tag = CLAP_STATE_BODY_V2;
    v2.body.as.v2.core.polyphony = 16u;
    v2.body.as.v2.core.flags = CLAP_STATE_SYNTH_FLAGS_FLG_LEGATO | CLAP_STATE_SYNTH_FLAGS_FLG_JI_LOCK;
    v2.body.as.v2.core.prime_limit = CLAP_STATE_PRIME_LIMIT_LIMIT_13;
    v2.body.as.v2.core.master_gain_db = -3.5f;
    v2.body.as.v2.core.cutoff_hz = 1850.0f;
    v2.body.as.v2.core.ratios[0].num = 1u;
    v2.body.as.v2.core.ratios[0].den = 1u;
    v2.body.as.v2.core.ratios[1].num = 9u;
    v2.body.as.v2.core.ratios[1].den = 8u;
    v2.body.as.v2.core.ratios[2].num = 5u;
    v2.body.as.v2.core.ratios[2].den = 4u;
    v2.body.as.v2.core.ratios[3].num = 13u;
    v2.body.as.v2.core.ratios[3].den = 8u;
    v2.body.as.v2.routes.count = 2u;
    v2.body.as.v2.routes.items[0].src = CLAP_STATE_MOD_SRC_SRC_LFO1;
    v2.body.as.v2.routes.items[0].dst = CLAP_STATE_MOD_DST_DST_CUTOFF;
    v2.body.as.v2.routes.items[0].amount = 0.25f;
    v2.body.as.v2.routes.items[1].src = CLAP_STATE_MOD_SRC_SRC_VEL;
    v2.body.as.v2.routes.items[1].dst = CLAP_STATE_MOD_DST_DST_GAIN;
    v2.body.as.v2.routes.items[1].amount = 0.75f;
    v2.body.as.v2.ext.preset_name.ptr = preset;
    v2.body.as.v2.ext.preset_name.len = 9u;
    v2.body.as.v2.ext.reverb_mix = 0.18f;

    uint8_t *blob = NULL;
    uint32_t blob_len = 0u;
    CHECK(clap_emit_alloc(&v2, &blob, &blob_len));

    MockStream ms = { 0 };
    CHECK(write_all_stream(&ms, blob, blob_len));
    free(blob);

    uint8_t rx[512];
    uint32_t rx_len = read_all_stream(&ms, rx, sizeof(rx));
    CHECK(rx_len == (uint32_t)ms.len);

    ClapState parsed;
    CHECK(clap_state_clap_state_parse_exact(rx, rx_len, &parsed) == CLAP_STATE_LENS_OK);
    CHECK(clap_state_clap_state_eq(&v2, &parsed));

    /* Dirty V1Core._rsv (offset: 8 magic + 2 ver + 1 poly + 1 flags + 2 limit = 14..16) and ModRoute._pad */
    rx[14] = 0xDEu;
    rx[15] = 0xADu;
    /* Route 0 starts after 8+2+30+1 = 41; _pad is at offset 42 */
    rx[42] = 0xBEu;
    /* ExtMeta starts after 41 + 2*8 + 2 = 59; preset_name is 1+9=10 -> align_pad at 69..71 (69%4==1 -> 3 bytes) */
    rx[69] = 0xEFu;
    CHECK(clap_state_clap_state_canon_exact_in_place(rx, rx_len) == CLAP_STATE_LENS_OK);
    CHECK(rx[14] == 0x00u && rx[15] == 0x00u && rx[42] == 0x00u && rx[69] == 0x00u);

    /* V1 round-trip */
    ClapState v1;
    memset(&v1, 0, sizeof(v1));
    v1.body.tag = CLAP_STATE_BODY_V1;
    v1.body.as.v1.core = v2.body.as.v2.core;
    uint8_t *v1_blob = NULL;
    uint32_t v1_len = 0u;
    CHECK(clap_emit_alloc(&v1, &v1_blob, &v1_len));
    CHECK(clap_state_clap_state_parse_exact(v1_blob, v1_len, &parsed) == CLAP_STATE_LENS_OK);
    CHECK(clap_state_clap_state_eq(&v1, &parsed));
    free(v1_blob);

    /* Fail-closed value validation: den==0, NaN cutoff, invalid sparse enum */
    ClapState bad = v2;
    bad.body.as.v2.core.ratios[0].den = 0u;
    uint32_t w = 0u, n = 0u;
    CHECK(clap_state_clap_state_emit(&bad, rx, sizeof(rx), &w, &n) == CLAP_STATE_LENS_ERR_INVALID_VAL);

    bad = v2;
    bad.body.as.v2.core.cutoff_hz = NAN;
    CHECK(clap_state_clap_state_emit(&bad, rx, sizeof(rx), &w, &n) == CLAP_STATE_LENS_ERR_INVALID_VAL);

    bad = v2;
    bad.body.as.v2.core.prime_limit = 9u;
    CHECK(clap_state_clap_state_emit(&bad, rx, sizeof(rx), &w, &n) == CLAP_STATE_LENS_ERR_INVALID_VAL);

    free(ms.data);
    printf("[A1 CLAP STATE]      OK | V1=%uB V2=%uB | chunked 7B stream + canon + den=0/NaN/enum rejected\n", v1_len, rx_len);
}

/* =========================================================================
 * A2: Embedded KV WAL record envelope + .spec.ermn FNV-1a checksum
 * ========================================================================= */
static uint32_t wal_emit_signed(WalFrameRecord *rec, uint8_t *out, uint32_t cap) {
    rec->crc32 = 0u;
    uint32_t written = 0u, needed = 0u;
    CHECK(wal_frame_wal_record_emit_marked(rec, out, cap, &written, &needed) == WAL_FRAME_LENS_OK);
    CHECK(rec->end_pos == written && rec->body_pos > rec->crc_pos && rec->body_pos <= written);
    CHECK((written & 7u) == 0u);
    uint32_t crc = wal_crc_proc_fnv1a32_span(out, written, rec->body_pos, rec->end_pos - rec->body_pos);
    wal_frame_lens_write_u32_le(out + rec->crc_pos, crc);
    return written;
}

static bool wal_verify_crc(const uint8_t *rec_buf, uint32_t rec_len, const WalFrameRecord *parsed) {
    if (parsed->end_pos > rec_len || parsed->body_pos > parsed->end_pos) return false;
    uint32_t calc = wal_crc_proc_fnv1a32_span(rec_buf, rec_len, parsed->body_pos, parsed->end_pos - parsed->body_pos);
    return calc == parsed->crc32;
}

static void verify_a2_wal_frame(void) {
    uint8_t log[1024];
    uint32_t off = 0u;
    const uint8_t delta_bytes[5] = { 0x11u, 0x22u, 0x33u, 0x44u, 0x55u };

    WalFrameRecord r0, r1, r2;
    memset(&r0, 0, sizeof(r0));
    r0.lsn = 100ull;
    r0.tx_id = 7u;
    r0.payload.tag = WAL_FRAME_PAYLOAD_PAGE_DELTA;
    r0.payload.as.page_delta.page_id = 42u;
    r0.payload.as.page_delta.page_off = 128u;
    r0.payload.as.page_delta.delta.ptr = delta_bytes;
    r0.payload.as.page_delta.delta.len = 5u;
    off += wal_emit_signed(&r0, log + off, sizeof(log) - off);

    memset(&r1, 0, sizeof(r1));
    r1.lsn = 101ull;
    r1.tx_id = 7u;
    r1.payload.tag = WAL_FRAME_PAYLOAD_COMMIT;
    r1.payload.as.commit.commit_ts_ns = 1234567890123ull;
    off += wal_emit_signed(&r1, log + off, sizeof(log) - off);

    memset(&r2, 0, sizeof(r2));
    r2.lsn = 102ull;
    r2.tx_id = 0u;
    r2.payload.tag = WAL_FRAME_PAYLOAD_CHECKPOINT;
    r2.payload.as.checkpoint.safe_lsn = 101ull;
    r2.payload.as.checkpoint.active_pages = 19u;
    off += wal_emit_signed(&r2, log + off, sizeof(log) - off);

    /* Full 3-record replay */
    WalFrameRecord got[3];
    uint32_t pos = 0u, count = 0u;
    while (pos < off) {
        uint32_t cons = 0u;
        WalFrameLensStatus st = wal_frame_wal_record_parse_prefix(log + pos, off - pos, &got[count], &cons);
        CHECK(st == WAL_FRAME_LENS_OK);
        CHECK((cons & 7u) == 0u);
        CHECK(wal_verify_crc(log + pos, cons, &got[count]));
        pos += cons;
        count++;
    }
    CHECK(count == 3u && pos == off);
    CHECK(got[0].lsn == 100ull && got[1].lsn == 101ull && got[2].lsn == 102ull);

    /* Torn final record (truncated by 5 bytes): recovers first 2 and stops with ERR_EOF */
    uint32_t torn_len = off - 5u;
    pos = 0u;
    count = 0u;
    WalFrameLensStatus tail_st = WAL_FRAME_LENS_OK;
    while (pos < torn_len) {
        uint32_t cons = 0u;
        WalFrameRecord tmp;
        tail_st = wal_frame_wal_record_parse_prefix(log + pos, torn_len - pos, &tmp, &cons);
        if (tail_st != WAL_FRAME_LENS_OK) break;
        CHECK(wal_verify_crc(log + pos, cons, &tmp));
        pos += cons;
        count++;
    }
    CHECK(count == 2u && tail_st == WAL_FRAME_LENS_ERR_EOF);

    /* 1-bit payload flip passes structural parse but fails proved .spec.ermn CRC check */
    uint8_t flipped[1024];
    memcpy(flipped, log, off);
    flipped[24u + 11u] ^= 0x01u;
    uint32_t cons = 0u;
    WalFrameRecord chk;
    CHECK(wal_frame_wal_record_parse_prefix(flipped, off, &chk, &cons) == WAL_FRAME_LENS_OK);
    CHECK(!wal_verify_crc(flipped, cons, &chk));

    /* Corrupt payload tag triggers ERR_WIRE */
    memcpy(flipped, log, off);
    flipped[r0.body_pos + 4u] = 0x7Fu;
    CHECK(wal_frame_wal_record_parse_prefix(flipped, off, &chk, &cons) == WAL_FRAME_LENS_ERR_WIRE);

    printf("[A2 WAL + SPEC CRC]  OK | 3 aligned records=%uB | torn=ERR_EOF(2 recovered) | bitflip=CRC fail | tag=ERR_WIRE\n", off);
}

/* =========================================================================
 * A4: microdaw 58-byte IEEE float WAV/RIFF bidirectional parity
 * ========================================================================= */
static void microdaw_ref_wav_header(uint8_t h[58], uint32_t frames) {
    memcpy(h + 0, "RIFF", 4);
    wav_riff_lens_write_u32_le(h + 4, 50u + frames * 8u);
    memcpy(h + 8, "WAVEfmt ", 8);
    wav_riff_lens_write_u32_le(h + 16, 18u);
    wav_riff_lens_write_u16_le(h + 20, 3u);
    wav_riff_lens_write_u16_le(h + 22, 2u);
    wav_riff_lens_write_u32_le(h + 24, 48000u);
    wav_riff_lens_write_u32_le(h + 28, 384000u);
    wav_riff_lens_write_u16_le(h + 32, 8u);
    wav_riff_lens_write_u16_le(h + 34, 32u);
    wav_riff_lens_write_u16_le(h + 36, 0u);
    memcpy(h + 38, "fact", 4);
    wav_riff_lens_write_u32_le(h + 42, 4u);
    wav_riff_lens_write_u32_le(h + 46, frames);
    memcpy(h + 50, "data", 4);
    wav_riff_lens_write_u32_le(h + 54, frames * 8u);
}

static void verify_a4_wav_riff(void) {
    const uint32_t frames = 128u;
    const uint32_t pcm_len = frames * 8u;
    uint8_t pcm[1024];
    for (uint32_t i = 0u; i < pcm_len; ++i) pcm[i] = (uint8_t)(i & 0xFFu);

    uint8_t ref_hdr[58];
    microdaw_ref_wav_header(ref_hdr, frames);

    WavRiffFile wf;
    memset(&wf, 0, sizeof(wf));
    wf.body.fmt.channels = 2u;
    wf.body.fmt.sample_rate = 48000u;
    wf.body.fmt.byte_rate = 384000u;
    wf.body.fmt.block_align = 8u;
    wf.body.fact_frames = frames;
    wf.body.pcm_bytes.ptr = pcm;
    wf.body.pcm_bytes.len = pcm_len;

    uint8_t out[1200];
    uint32_t w = 0u, n = 0u;
    CHECK(wav_riff_wav_file_emit(&wf, out, sizeof(out), &w, &n) == WAV_RIFF_LENS_OK);
    CHECK(w == 58u + pcm_len);
    CHECK(memcmp(out, ref_hdr, 58u) == 0);

    WavRiffFile parsed;
    CHECK(wav_riff_wav_file_parse_exact(out, w, &parsed) == WAV_RIFF_LENS_OK);
    CHECK(wav_riff_wav_file_eq(&wf, &parsed));
    /* Cross-chunk invariant enforced in host layer */
    CHECK(parsed.body.fact_frames * (uint32_t)parsed.body.fmt.block_align == parsed.body.pcm_bytes.len);

    /* Odd PCM byte length exercises align_pad 2 inside RIFF length_prefixed container */
    const uint8_t odd_pcm[5] = { 1u, 2u, 3u, 4u, 5u };
    wf.body.pcm_bytes.ptr = odd_pcm;
    wf.body.pcm_bytes.len = 5u;
    CHECK(wav_riff_wav_file_emit(&wf, out, sizeof(out), &w, &n) == WAV_RIFF_LENS_OK);
    CHECK(w == 58u + 6u);
    CHECK(wav_riff_lens_read_u32_le(out + 4u) == 56u);
    CHECK(out[w - 1u] == 0u);
    CHECK(wav_riff_wav_file_parse_exact(out, w, &parsed) == WAV_RIFF_LENS_OK);
    CHECK(parsed.body.pcm_bytes.len == 5u);

    printf("[A4 WAV/RIFF PARITY] OK | 58B header byte-exact vs microdaw/engine.zig | odd 5B padded -> RIFF=%u\n", 56u);
}

/* =========================================================================
 * A3: VR IPC Telemetry — Tuned Hand-Written Safe C11 vs erminea-lens Benchmark
 * ========================================================================= */
static inline bool hand_is_finite_f32(float v) {
    uint32_t b = 0u;
    memcpy(&b, &v, 4u);
    return (b & 0x7f800000u) != 0x7f800000u;
}

static inline uint32_t hand_r32(const uint8_t *b) {
    return ((uint32_t)b[0]) | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}
static inline void hand_w32(uint8_t *b, uint32_t v) {
    b[0] = (uint8_t)(v & 0xffu); b[1] = (uint8_t)((v >> 8) & 0xffu);
    b[2] = (uint8_t)((v >> 16) & 0xffu); b[3] = (uint8_t)((v >> 24) & 0xffu);
}
static inline uint16_t hand_r16(const uint8_t *b) {
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}
static inline void hand_w16(uint8_t *b, uint16_t v) {
    b[0] = (uint8_t)(v & 0xffu); b[1] = (uint8_t)(v >> 8);
}
static inline uint64_t hand_r64(const uint8_t *b) {
    return (uint64_t)hand_r32(b) | ((uint64_t)hand_r32(b + 4) << 32);
}
static inline void hand_w64(uint8_t *b, uint64_t v) {
    hand_w32(b, (uint32_t)(v & 0xffffffffull));
    hand_w32(b + 4, (uint32_t)(v >> 32));
}
static inline float hand_rf32(const uint8_t *b) {
    uint32_t u = hand_r32(b); float f = 0.0f; memcpy(&f, &u, 4u); return f;
}
static inline void hand_wf32(uint8_t *b, float f) {
    uint32_t u = 0u; memcpy(&u, &f, 4u); hand_w32(b, u);
}

static inline VrIpcLensStatus hand_vr_emit_impl(const VrIpcPacket *val, uint8_t *out, uint32_t cap, uint32_t *written, uint32_t *needed) {
    if (written) *written = 0u;
    if (needed) *needed = 0u;
    if (!val) return VR_IPC_LENS_ERR_NULL;
    uint32_t need = 0u;
    if (val->msg.tag == VR_IPC_PACKET_MSG_POSE_BATCH) {
        uint32_t cnt = val->msg.as.pose_batch.trackers.count;
        if (cnt > 16u) return VR_IPC_LENS_ERR_INVALID_VAL;
        need = 17u + cnt * 32u;
        if (needed) *needed = need;
        if (cap < need || !out) return VR_IPC_LENS_ERR_NEED_GROW;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const VrIpcTrackerPose *tp = &val->msg.as.pose_batch.trackers.items[i];
            if (tp->tracker_id > 31u || (tp->flags & ~0x07u) != 0u || tp->confidence > 10000u)
                return VR_IPC_LENS_ERR_INVALID_VAL;
            for (int k = 0; k < 4; ++k) if (!hand_is_finite_f32(tp->quat[k])) return VR_IPC_LENS_ERR_INVALID_VAL;
            for (int k = 0; k < 3; ++k) if (!hand_is_finite_f32(tp->pos[k])) return VR_IPC_LENS_ERR_INVALID_VAL;
        }
        hand_w16(out, 0x5652u);
        hand_w32(out + 2, val->epoch);
        out[6] = 0x10u;
        out[7] = 0x00u;
        hand_w64(out + 8, val->msg.as.pose_batch.timestamp_us);
        out[16] = (uint8_t)cnt;
        uint32_t cur = 17u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const VrIpcTrackerPose *tp = &val->msg.as.pose_batch.trackers.items[i];
            out[cur++] = tp->tracker_id;
            out[cur++] = tp->flags;
            hand_w16(out + cur, tp->confidence); cur += 2u;
            for (int k = 0; k < 4; ++k) { hand_wf32(out + cur, tp->quat[k]); cur += 4u; }
            for (int k = 0; k < 3; ++k) { hand_wf32(out + cur, tp->pos[k]); cur += 4u; }
        }
        if (written) *written = cur;
        return VR_IPC_LENS_OK;
    }
    return VR_IPC_LENS_ERR_INVALID_VAL;
}

static inline VrIpcLensStatus hand_vr_parse_exact_impl(const uint8_t *buf, uint32_t len, VrIpcPacket *out) {
    if (!out || (len > 0u && !buf)) return VR_IPC_LENS_ERR_NULL;
    memset(out, 0, sizeof(*out));
    if (len < 7u) return VR_IPC_LENS_ERR_EOF;
    if (hand_r16(buf) != 0x5652u) return VR_IPC_LENS_ERR_WIRE;
    out->epoch = hand_r32(buf + 2);
    uint8_t tag = buf[6];
    if (tag == 0x10u) {
        if (len < 17u) return VR_IPC_LENS_ERR_EOF;
        uint32_t cnt = buf[16];
        if (cnt > 16u) return VR_IPC_LENS_ERR_WIRE;
        uint32_t need = 17u + cnt * 32u;
        if (len < need) return VR_IPC_LENS_ERR_EOF;
        if (len != need) return VR_IPC_LENS_ERR_TRAILING;
        out->msg.tag = VR_IPC_PACKET_MSG_POSE_BATCH;
        out->msg.as.pose_batch.timestamp_us = hand_r64(buf + 8);
        out->msg.as.pose_batch.trackers.count = cnt;
        uint32_t cur = 17u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            VrIpcTrackerPose *tp = &out->msg.as.pose_batch.trackers.items[i];
            uint8_t tid = buf[cur++];
            uint8_t fl = buf[cur++];
            uint16_t conf = hand_r16(buf + cur); cur += 2u;
            if (tid > 31u || (fl & ~0x07u) != 0u || conf > 10000u) return VR_IPC_LENS_ERR_WIRE;
            tp->tracker_id = tid;
            tp->flags = fl;
            tp->confidence = conf;
            for (int k = 0; k < 4; ++k) {
                float f = hand_rf32(buf + cur); cur += 4u;
                if (!hand_is_finite_f32(f)) return VR_IPC_LENS_ERR_WIRE;
                tp->quat[k] = f;
            }
            for (int k = 0; k < 3; ++k) {
                float f = hand_rf32(buf + cur); cur += 4u;
                if (!hand_is_finite_f32(f)) return VR_IPC_LENS_ERR_WIRE;
                tp->pos[k] = f;
            }
        }
        return VR_IPC_LENS_OK;
    }
    return VR_IPC_LENS_ERR_WIRE;
}

__attribute__((noinline))
static VrIpcLensStatus bench_lens_emit(const VrIpcPacket *v, uint8_t *o, uint32_t c, uint32_t *w, uint32_t *n) {
    return vr_ipc_vr_packet_emit(v, o, c, w, n);
}
__attribute__((noinline))
static VrIpcLensStatus bench_hand_emit(const VrIpcPacket *v, uint8_t *o, uint32_t c, uint32_t *w, uint32_t *n) {
    return hand_vr_emit_impl(v, o, c, w, n);
}
__attribute__((noinline))
static VrIpcLensStatus bench_lens_parse(const uint8_t *b, uint32_t l, VrIpcPacket *o) {
    return vr_ipc_vr_packet_parse_exact(b, l, o);
}
__attribute__((noinline))
static VrIpcLensStatus bench_hand_parse(const uint8_t *b, uint32_t l, VrIpcPacket *o) {
    return hand_vr_parse_exact_impl(b, l, o);
}

#ifdef LENS_BENCH_ENABLE
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
#endif

static void bench_a3_vr_ipc(void) {
    VrIpcPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.epoch = 42u;
    pkt.msg.tag = VR_IPC_PACKET_MSG_POSE_BATCH;
    pkt.msg.as.pose_batch.timestamp_us = 9876543210ull;
    pkt.msg.as.pose_batch.trackers.count = 8u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        VrIpcTrackerPose *tp = &pkt.msg.as.pose_batch.trackers.items[i];
        tp->tracker_id = (uint8_t)i;
        tp->flags = VR_IPC_TRACKER_FLAGS_TRK_VALID | VR_IPC_TRACKER_FLAGS_TRK_CALIBRATED;
        tp->confidence = 9500u;
        tp->quat[0] = 0.0f; tp->quat[1] = 0.0f; tp->quat[2] = 0.0f; tp->quat[3] = 1.0f;
        tp->pos[0] = (float)i * 0.1f; tp->pos[1] = 1.2f; tp->pos[2] = -0.3f;
    }

    uint8_t wire_l[512], wire_h[512];
    uint32_t wl = 0u, nl = 0u, wh = 0u, nh = 0u;
    CHECK(bench_lens_emit(&pkt, wire_l, sizeof(wire_l), &wl, &nl) == VR_IPC_LENS_OK);
    CHECK(bench_hand_emit(&pkt, wire_h, sizeof(wire_h), &wh, &nh) == VR_IPC_LENS_OK);
    CHECK(wl == 273u && wh == 273u && memcmp(wire_l, wire_h, 273u) == 0);

    VrIpcPacket pl, ph;
    CHECK(bench_lens_parse(wire_l, wl, &pl) == VR_IPC_LENS_OK);
    CHECK(bench_hand_parse(wire_h, wh, &ph) == VR_IPC_LENS_OK);
    CHECK(vr_ipc_vr_packet_eq(&pkt, &pl) && vr_ipc_vr_packet_eq(&pkt, &ph));

#ifdef LENS_BENCH_ENABLE
    const uint32_t N_ITERS = 1000000u;
    const int TRIALS = 7;
    uint64_t t_emit_l[7], t_emit_h[7], t_parse_l[7], t_parse_h[7];
    uint64_t errs = 0ull, sink = 0ull;

    /* Warmup */
    for (uint32_t i = 0u; i < 20000u; ++i) {
        pkt.epoch = i;
        errs += (bench_lens_emit(&pkt, wire_l, sizeof(wire_l), &wl, &nl) != VR_IPC_LENS_OK);
        errs += (bench_hand_emit(&pkt, wire_h, sizeof(wire_h), &wh, &nh) != VR_IPC_LENS_OK);
        errs += (bench_lens_parse(wire_l, wl, &pl) != VR_IPC_LENS_OK);
        errs += (bench_hand_parse(wire_h, wh, &ph) != VR_IPC_LENS_OK);
        sink += pl.epoch + ph.epoch;
    }

    for (int t = 0; t < TRIALS; ++t) {
        if ((t & 1) == 0) {
            uint64_t s0 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                pkt.epoch = i;
                errs += (bench_lens_emit(&pkt, wire_l, sizeof(wire_l), &wl, &nl) != VR_IPC_LENS_OK);
                sink += wire_l[2] + wl;
            }
            t_emit_l[t] = now_ns() - s0;

            uint64_t s1 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                pkt.epoch = i;
                errs += (bench_hand_emit(&pkt, wire_h, sizeof(wire_h), &wh, &nh) != VR_IPC_LENS_OK);
                sink += wire_h[2] + wh;
            }
            t_emit_h[t] = now_ns() - s1;

            uint64_t p0 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                wire_l[2] = (uint8_t)(i & 0xffu);
                errs += (bench_lens_parse(wire_l, 273u, &pl) != VR_IPC_LENS_OK);
                sink += pl.epoch + (uint64_t)pl.msg.as.pose_batch.trackers.items[7].confidence;
            }
            t_parse_l[t] = now_ns() - p0;

            uint64_t p1 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                wire_h[2] = (uint8_t)(i & 0xffu);
                errs += (bench_hand_parse(wire_h, 273u, &ph) != VR_IPC_LENS_OK);
                sink += ph.epoch + (uint64_t)ph.msg.as.pose_batch.trackers.items[7].confidence;
            }
            t_parse_h[t] = now_ns() - p1;
        } else {
            uint64_t s1 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                pkt.epoch = i;
                errs += (bench_hand_emit(&pkt, wire_h, sizeof(wire_h), &wh, &nh) != VR_IPC_LENS_OK);
                sink += wire_h[2] + wh;
            }
            t_emit_h[t] = now_ns() - s1;

            uint64_t s0 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                pkt.epoch = i;
                errs += (bench_lens_emit(&pkt, wire_l, sizeof(wire_l), &wl, &nl) != VR_IPC_LENS_OK);
                sink += wire_l[2] + wl;
            }
            t_emit_l[t] = now_ns() - s0;

            uint64_t p1 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                wire_h[2] = (uint8_t)(i & 0xffu);
                errs += (bench_hand_parse(wire_h, 273u, &ph) != VR_IPC_LENS_OK);
                sink += ph.epoch + (uint64_t)ph.msg.as.pose_batch.trackers.items[7].confidence;
            }
            t_parse_h[t] = now_ns() - p1;

            uint64_t p0 = now_ns();
            for (uint32_t i = 0u; i < N_ITERS; ++i) {
                wire_l[2] = (uint8_t)(i & 0xffu);
                errs += (bench_lens_parse(wire_l, 273u, &pl) != VR_IPC_LENS_OK);
                sink += pl.epoch + (uint64_t)pl.msg.as.pose_batch.trackers.items[7].confidence;
            }
            t_parse_l[t] = now_ns() - p0;
        }
    }
    CHECK(errs == 0ull);
    qsort(t_emit_l, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_emit_h, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_parse_l, TRIALS, sizeof(uint64_t), cmp_u64);
    qsort(t_parse_h, TRIALS, sizeof(uint64_t), cmp_u64);

    double el_med = (double)t_emit_l[3] / N_ITERS, eh_med = (double)t_emit_h[3] / N_ITERS;
    double pl_med = (double)t_parse_l[3] / N_ITERS, ph_med = (double)t_parse_h[3] / N_ITERS;
    printf(
        "[A3 VR IPC EMIT 273B] lens=%.2f ns/pkt (%.2f GB/s, range %.2f..%.2f) vs hand=%.2f ns/pkt (%.2f GB/s, range %.2f..%.2f) | ratio=%.2fx | errs=%llu | sink=%llu\n",
        el_med, 273.0 / el_med, (double)t_emit_l[0] / N_ITERS, (double)t_emit_l[6] / N_ITERS,
        eh_med, 273.0 / eh_med, (double)t_emit_h[0] / N_ITERS, (double)t_emit_h[6] / N_ITERS,
        el_med / eh_med, (unsigned long long)errs, (unsigned long long)sink
    );
    printf(
        "[A3 VR IPC PARSE 273B] lens=%.2f ns/pkt (%.2f GB/s, range %.2f..%.2f) vs hand=%.2f ns/pkt (%.2f GB/s, range %.2f..%.2f) | ratio=%.2fx | errs=%llu | sink=%llu\n",
        pl_med, 273.0 / pl_med, (double)t_parse_l[0] / N_ITERS, (double)t_parse_l[6] / N_ITERS,
        ph_med, 273.0 / ph_med, (double)t_parse_h[0] / N_ITERS, (double)t_parse_h[6] / N_ITERS,
        pl_med / ph_med, (unsigned long long)errs, (unsigned long long)sink
    );
#else
    printf("[A3 VR IPC PARITY]   OK | 273B PoseBatch byte-exact vs hand C11 (run with -DLENS_BENCH_ENABLE for perf)\n");
#endif
}

int main(void) {
    verify_a1_clap_state();
    verify_a2_wal_frame();
    verify_a4_wav_riff();
    bench_a3_vr_ipc();
    return 0;
}
