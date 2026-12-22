#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "gen_byte_slice_parser.h"
#include "gen_dsp_mod_graph.h"
#include "gen_wire_codec_writer.h"

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Cross-boundary defensive C11 field reader (simulating safe slice `.get(off..off+W)` per field) */
__attribute__((noinline))
static uint32_t c_defensive_read_u32(const uint8_t *pkt, uint32_t pkt_len, uint32_t off, int *ok) {
    if (off > pkt_len || pkt_len - off < 4u) {
        *ok = 0;
        return 0u;
    }
    uint32_t v;
    memcpy(&v, pkt + off, 4u);
    return v;
}

__attribute__((noinline))
static uint16_t c_defensive_read_u16(const uint8_t *pkt, uint32_t pkt_len, uint32_t off, int *ok) {
    if (off > pkt_len || pkt_len - off < 2u) {
        *ok = 0;
        return 0u;
    }
    uint16_t v;
    memcpy(&v, pkt + off, 2u);
    return v;
}

__attribute__((noinline))
static uint32_t c_defensive_dissect_framed_record(
    ParsedPacketStats *stats,
    const uint8_t *pkt,
    uint32_t pkt_len,
    uint32_t off,
    uint32_t chan,
    uint32_t prev_cnt
) {
    int ok = 1;
    uint32_t f0 = c_defensive_read_u32(pkt, pkt_len, off, &ok);
    uint32_t f1 = c_defensive_read_u32(pkt, pkt_len, off + 4u, &ok);
    uint32_t f2 = c_defensive_read_u32(pkt, pkt_len, off + 8u, &ok);
    uint32_t f3 = c_defensive_read_u32(pkt, pkt_len, off + 12u, &ok);
    uint16_t f4 = c_defensive_read_u16(pkt, pkt_len, off + 16u, &ok);
    uint32_t f5 = c_defensive_read_u32(pkt, pkt_len, off + 20u, &ok);
    if (!ok || chan >= PARSEDPACKETSTATS_CAP) return 0u;
    uint32_t digest = ((f0 ^ f1) + (f2 ^ f3)) ^ (f5 + (uint32_t)f4);
    ParsedPacketStats_set_pkt_count(stats, chan, prev_cnt + 1u);
    ParsedPacketStats_set_attr_accum(stats, chan, digest);
    return digest;
}

__attribute__((noinline))
static uint32_t erminea_zero_branch_dissect_framed_record(
    ParsedPacketStats *stats,
    const uint8_t *pkt,
    uint32_t pkt_len,
    uint32_t off,
    uint32_t chan,
    uint32_t prev_cnt
) {
    return byte_slice_parser_proc_dissect_framed_record_zero_branch(stats, pkt, pkt_len, off, chan, prev_cnt);
}

/* Safe bounds-checked ByteCursor writer (simulating safe cursor `.put_u8` / `.put_u32_le` / `.put_slice` checks) */
typedef struct {
    uint8_t *buf;
    uint32_t cap;
    uint32_t pos;
    int      ok;
} SafeWriteCursor;

__attribute__((noinline))
static void cursor_put_u8(SafeWriteCursor *c, uint8_t v) {
    if (!c->ok || c->cap - c->pos < 1u) { c->ok = 0; return; }
    c->buf[c->pos++] = v;
}

__attribute__((noinline))
static void cursor_put_u16_le(SafeWriteCursor *c, uint16_t v) {
    if (!c->ok || c->cap - c->pos < 2u) { c->ok = 0; return; }
    memcpy(c->buf + c->pos, &v, 2u);
    c->pos += 2u;
}

__attribute__((noinline))
static void cursor_put_u32_le(SafeWriteCursor *c, uint32_t v) {
    if (!c->ok || c->cap - c->pos < 4u) { c->ok = 0; return; }
    memcpy(c->buf + c->pos, &v, 4u);
    c->pos += 4u;
}

__attribute__((noinline))
static void cursor_put_zeros(SafeWriteCursor *c, uint32_t n) {
    if (!c->ok || c->cap - c->pos < n) { c->ok = 0; return; }
    if (n > 0u) memset(c->buf + c->pos, 0, n);
    c->pos += n;
}

__attribute__((noinline))
static void cursor_put_slice(SafeWriteCursor *c, const uint8_t *src, uint32_t src_len, uint32_t n) {
    if (!c->ok || n > src_len || c->cap - c->pos < n) { c->ok = 0; return; }
    if (n > 0u) memcpy(c->buf + c->pos, src, n);
    c->pos += n;
}

__attribute__((noinline))
static uint32_t c_checked_cursor_encode_packet(
    TxChannelStats *tx,
    uint8_t *out,
    uint32_t out_cap,
    uint32_t chan,
    uint32_t seq,
    uint32_t metric0,
    uint32_t metric1,
    const uint8_t *blob,
    uint32_t blob_len
) {
    if (chan >= TXCHANNELSTATS_CAP) return 0u;
    SafeWriteCursor cur = { out, out_cap, 0u, 1 };
    cursor_put_u16_le(&cur, 0x4D52u);
    cursor_put_u8(&cur, (uint8_t)chan);
    cursor_put_u8(&cur, 1u);
    cursor_put_u32_le(&cur, seq);
    cursor_put_u32_le(&cur, 24u + blob_len);

    cursor_put_u8(&cur, 5u);
    cursor_put_u8(&cur, 1u);
    cursor_put_u16_le(&cur, 8u);
    cursor_put_u32_le(&cur, metric0);
    cursor_put_zeros(&cur, 4u);

    cursor_put_u8(&cur, 9u);
    cursor_put_u8(&cur, 1u);
    cursor_put_u16_le(&cur, 4u);
    cursor_put_u32_le(&cur, metric1);

    cursor_put_u8(&cur, 2u);
    cursor_put_u8(&cur, 0u);
    cursor_put_u16_le(&cur, (uint16_t)blob_len);
    cursor_put_slice(&cur, blob, blob_len, blob_len);

    if (!cur.ok) return 0u;
    TxChannelStats_set_pkts_sent(tx, chan, TxChannelStats_get_pkts_sent(tx, chan) + 1u);
    TxChannelStats_set_bytes_sent(tx, chan, TxChannelStats_get_bytes_sent(tx, chan) + (uint64_t)cur.pos);
    TxChannelStats_set_last_crc(tx, chan, metric0 ^ metric1 ^ seq);
    return cur.pos;
}

__attribute__((noinline))
static uint32_t erminea_zero_branch_encode_packet(
    TxChannelStats *tx,
    uint8_t *out,
    uint32_t out_cap,
    uint32_t chan,
    uint32_t seq,
    uint32_t metric0,
    uint32_t metric1,
    const uint8_t *blob,
    uint32_t blob_len
) {
    return wire_codec_writer_proc_encode_wire_packet_zero_branch(
        tx, out, out_cap, chan, seq, metric0, metric1, blob, blob_len);
}

/* Hand-written defensive bounds-checked C11 TLV parser in single TU */
__attribute__((noinline))
static uint32_t c_hand_checked_parse_packet(
    ParsedPacketStats *stats,
    const uint8_t *pkt,
    uint32_t pkt_len,
    uint32_t prev_cnt,
    uint32_t max_attrs,
    uint32_t *out_tlv_acc
) {
    if (!pkt || pkt_len < 12u) return 0u;
    uint16_t magic = 0;
    memcpy(&magic, pkt + 0u, 2u);
    uint32_t opcode = pkt[2u];
    uint32_t seq = 0;
    memcpy(&seq, pkt + 4u, 4u);
    uint32_t body_len = 0;
    memcpy(&body_len, pkt + 8u, 4u);

    if (magic != 0x4D52u || opcode >= PARSEDPACKETSTATS_CAP) return 0u;
    if (body_len > pkt_len - 12u) return 0u;
    ParsedPacketStats_set_pkt_count(stats, opcode, prev_cnt + 1u);
    ParsedPacketStats_set_last_seq(stats, opcode, seq);

    uint32_t pos = 12u;
    uint32_t acc = 0u;
    for (uint32_t a = 0u; a < max_attrs; ++a) {
        if (pos > pkt_len || pkt_len - pos < 4u) break;
        uint8_t tag = pkt[pos];
        uint8_t aflags = pkt[pos + 1u];
        uint16_t plen16 = 0;
        memcpy(&plen16, pkt + pos + 2u, 2u);
        uint32_t pay_len = (uint32_t)plen16;
        if (pay_len > (pkt_len - pos) - 4u) break;
        if (((aflags & 1u) == 1u) && pay_len >= 4u) {
            uint32_t v32 = 0;
            memcpy(&v32, pkt + pos + 4u, 4u);
            acc = (acc ^ v32) + (uint32_t)tag;
        }
        pos = (pos + 4u) + pay_len;
    }
    *out_tlv_acc = acc;
    return 12u + body_len;
}

__attribute__((noinline))
static uint32_t erminea_proved_parse_packet(
    ParsedPacketStats *stats,
    const uint8_t *pkt,
    uint32_t pkt_len,
    uint32_t prev_cnt,
    uint32_t max_attrs,
    uint32_t *out_tlv_acc
) {
    if (!byte_slice_parser_req_parse_fixed_header_zero_branch(stats, pkt, pkt_len, prev_cnt)) {
        *out_tlv_acc = 0u;
        return 0u;
    }
    uint32_t total = byte_slice_parser_proc_parse_fixed_header_zero_branch(stats, pkt, pkt_len, prev_cnt);
    if (total == 0u) {
        *out_tlv_acc = 0u;
        return 0u;
    }
    *out_tlv_acc = byte_slice_parser_proc_parse_tlv_stream_proved(stats, pkt, total, 12u, max_attrs);
    return total;
}

int main(void) {
    /* 0. End-to-End Wire Serializer -> Wire Bytes -> Wire Parser Round-Trip Verification! */
    uint8_t wire_pkt[64];
    uint8_t ref_pkt[64];
    memset(wire_pkt, 0, sizeof(wire_pkt));
    memset(ref_pkt, 0, sizeof(ref_pkt));
    const uint8_t blob8[8] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44 };

    TxChannelStats tx_ermn, tx_cur;
    wire_codec_writer_init(&tx_ermn);
    wire_codec_writer_init(&tx_cur);

    uint32_t enc_len = erminea_zero_branch_encode_packet(
        &tx_ermn, wire_pkt, 64u, 19u, 0x12345678u, 0xCAFEBABEu, 0x01020304u, blob8, 8u);
    uint32_t ref_len = c_checked_cursor_encode_packet(
        &tx_cur, ref_pkt, 64u, 19u, 0x12345678u, 0xCAFEBABEu, 0x01020304u, blob8, 8u);
    if (enc_len != 44u || ref_len != 44u) return 10;
    if (memcmp(wire_pkt, ref_pkt, 44u) != 0) return 11;

    ParsedPacketStats st_ermn, st_hand;
    byte_slice_parser_init(&st_ermn);
    byte_slice_parser_init(&st_hand);
    uint32_t acc_a = 0;
    /* Feed serialized packet straight into proved parser + verify truncated lengths are rejected */
    if (erminea_proved_parse_packet(&st_ermn, wire_pkt, 44u, 0u, 4u, &acc_a) != 44u) return 12;
    if (ParsedPacketStats_get_last_seq(&st_ermn, 19u) != 0x12345678u) return 13;
    if (erminea_proved_parse_packet(&st_ermn, wire_pkt, 11u, 0u, 4u, &acc_a) != 0u) return 1;
    if (erminea_proved_parse_packet(&st_ermn, wire_pkt, 30u, 0u, 4u, &acc_a) != 0u) return 1;
    if (erminea_proved_parse_packet(&st_ermn, NULL, 44u, 0u, 4u, &acc_a) != 0u) return 1;
    uint32_t checked_n = 99u;
    if (erminea_u32_slice_len(NULL, 44u, &checked_n) || checked_n != 0u) return 1;
    checked_n = 99u;
    if (erminea_u32_mut_cap(NULL, 44u, &checked_n) || checked_n != 0u) return 1;
    if (wire_codec_writer_req_encode_wire_packet_zero_branch(&tx_ermn, wire_pkt, 10u, 19u, 0u, 0u, 0u, blob8, 8u)) return 1;
    if (byte_slice_parser_req_dissect_framed_record_zero_branch(&st_ermn, wire_pkt, 64u, 48u, 0u, 0u)) return 1;

    /* 3C: Zero-Branch Proved Wire Serializer (44B) vs Per-Write Bounds-Checked ByteCursor */
    const uint32_t N_SER = 5000000u;
    uint64_t ser_ermn_acc = 0ull, ser_cur_acc = 0ull;
    const uint64_t ts0 = now_ns();
    for (uint32_t i = 0u; i < N_SER; ++i) {
        uint32_t n = erminea_zero_branch_encode_packet(
            &tx_ermn, wire_pkt, 64u, i & 63u, i, 0xCAFEBABEu ^ i, 0x01020304u + i, blob8, 8u);
        ser_ermn_acc += n + wire_pkt[16] + wire_pkt[36];
    }
    const uint64_t dt_ser_ermn = now_ns() - ts0;

    const uint64_t ts1 = now_ns();
    for (uint32_t i = 0u; i < N_SER; ++i) {
        uint32_t n = c_checked_cursor_encode_packet(
            &tx_cur, ref_pkt, 64u, i & 63u, i, 0xCAFEBABEu ^ i, 0x01020304u + i, blob8, 8u);
        ser_cur_acc += n + ref_pkt[16] + ref_pkt[36];
    }
    const uint64_t dt_ser_cur = now_ns() - ts1;
    if (ser_ermn_acc != ser_cur_acc) return 14;
    if (memcmp(wire_pkt, ref_pkt, 44u) != 0) return 15;

    printf(
        "[DOMAIN 3C: Zero-Branch 44B Wire Serializer] Erminea proved: %.2f ns/pkt (%.2f GB/s) vs Checked ByteCursor: %.2f ns/pkt (%.2f GB/s) [%.2fx]\n",
        (double)dt_ser_ermn / (double)N_SER,
        ((double)N_SER * 44.0) / (double)dt_ser_ermn,
        (double)dt_ser_cur / (double)N_SER,
        ((double)N_SER * 44.0) / (double)dt_ser_cur,
        (double)dt_ser_cur / (double)dt_ser_ermn
    );

    /* 3A-1: Pre-framed 24B zero-branch dissector vs per-field bounds-checked C11 */
    const uint32_t N_RECS = 5000000u;
    uint64_t rec_ermn = 0ull, rec_def = 0ull;
    const uint64_t tr0 = now_ns();
    for (uint32_t i = 0u; i < N_RECS; ++i) {
        uint32_t off = (i & 15u);
        rec_ermn += erminea_zero_branch_dissect_framed_record(&st_ermn, wire_pkt, 64u, off, i & 63u, i);
    }
    const uint64_t dt_rec_ermn = now_ns() - tr0;

    const uint64_t tr1 = now_ns();
    for (uint32_t i = 0u; i < N_RECS; ++i) {
        uint32_t off = (i & 15u);
        rec_def += c_defensive_dissect_framed_record(&st_hand, wire_pkt, 64u, off, i & 63u, i);
    }
    const uint64_t dt_rec_def = now_ns() - tr1;
    if (rec_ermn != rec_def) return 4;

    printf(
        "[DOMAIN 3A-1: Zero-Branch 24B Dissector]     Erminea proved: %.2f ns/rec (%.2f GB/s) vs Per-Field Checked:  %.2f ns/rec (%.2f GB/s) [%.2fx]\n",
        (double)dt_rec_ermn / (double)N_RECS,
        ((double)N_RECS * 24.0) / (double)dt_rec_ermn,
        (double)dt_rec_def / (double)N_RECS,
        ((double)N_RECS * 24.0) / (double)dt_rec_def,
        (double)dt_rec_def / (double)dt_rec_ermn
    );

    /* 3A-2: Variable-length TLV stream parser */
    const uint32_t N_PKTS = 5000000u;
    volatile uint32_t dyn_max_attrs = 4u;
    uint64_t chk_ermn = 0ull;
    const uint64_t t0 = now_ns();
    for (uint32_t i = 0u; i < N_PKTS; ++i) {
        wire_pkt[2] = (uint8_t)(i & 63u);
        uint32_t tlv_acc = 0u;
        uint32_t n = erminea_proved_parse_packet(&st_ermn, wire_pkt, 44u, i, dyn_max_attrs, &tlv_acc);
        chk_ermn += (uint64_t)n + (uint64_t)tlv_acc;
    }
    const uint64_t dt_ermn = now_ns() - t0;

    uint64_t chk_hand = 0ull;
    const uint64_t t1 = now_ns();
    for (uint32_t i = 0u; i < N_PKTS; ++i) {
        wire_pkt[2] = (uint8_t)(i & 63u);
        uint32_t tlv_acc = 0u;
        uint32_t n = c_hand_checked_parse_packet(&st_hand, wire_pkt, 44u, i, dyn_max_attrs, &tlv_acc);
        chk_hand += (uint64_t)n + (uint64_t)tlv_acc;
    }
    const uint64_t dt_hand = now_ns() - t1;
    if (chk_ermn != chk_hand) return 2;

    printf(
        "[DOMAIN 3A-2: Dynamic TLV Stream (44B)]      Erminea proved: %.2f ns/pkt (%.2f GB/s) vs Single-TU C11:      %.2f ns/pkt (%.2f GB/s) [parity=%.2fx]\n",
        (double)dt_ermn / (double)N_PKTS,
        ((double)N_PKTS * 44.0) / (double)dt_ermn,
        (double)dt_hand / (double)N_PKTS,
        ((double)N_PKTS * 44.0) / (double)dt_hand,
        (double)dt_hand / (double)dt_ermn
    );

    /* 3B: Multi-Table RT Audio/DSP Modulation Matrix (256 routes -> 64 LFOs x 128 Voices) */
    ModRoutes routes;
    LfoBank lfos;
    VoiceParams voices;
    dsp_mod_graph_init(&routes);
    LfoBank_init(&lfos);
    VoiceParams_init(&voices);

    for (uint32_t l = 0u; l < LFOBANK_CAP; ++l) {
        LfoBank_set_value(&lfos, l, sinf((float)l * 0.1f));
        LfoBank_set_phase_inc(&lfos, l, 0.002f);
    }
    for (uint32_t r = 0u; r < MODROUTES_CAP; ++r) {
        if ((r & 3u) != 3u) {
            if (!dsp_mod_graph_req_connect_route_proved(
                    &routes,
                    r,
                    (r * 7u) % LFOBANK_CAP,
                    (r * 13u) % VOICEPARAMS_CAP,
                    (uint8_t)(r % 3u),
                    0.25f + (float)(r & 15u) * 0.05f)) return 3;
            uint32_t ok = dsp_mod_graph_proc_connect_route_proved(
                &routes,
                r,
                (r * 7u) % LFOBANK_CAP,
                (r * 13u) % VOICEPARAMS_CAP,
                (uint8_t)(r % 3u),
                0.25f + (float)(r & 15u) * 0.05f
            );
            if (ok != 1u) return 3;
        }
        ModRoutes_set_slew_coeff(&routes, r, 0.85f);
        ModRoutes_set_bypass_mask(&routes, r, (uint16_t)((r & 7u) == 0u ? 1u : 0u));
    }

    const uint32_t N_BLOCKS = 200000u;
    uint64_t dsp_acc = 0ull;
    const uint64_t td0 = now_ns();
    for (uint32_t b = 0u; b < N_BLOCKS; ++b) {
        uint32_t act = dsp_mod_graph_proc_eval_active_routes_rt(&routes, &lfos, &voices, 0.95f);
        if ((b & 15u) == 0u) {
            act += dsp_mod_graph_proc_update_cold_telemetry(&routes, 0.98f);
        }
        dsp_acc += act;
    }
    const uint64_t dt_dsp = now_ns() - td0;
    const double ns_per_block = (double)dt_dsp / (double)N_BLOCKS;
    const double rt_budget_pct = (ns_per_block / 1333333.33) * 100.0;
    double voice_sum = 0.0;
    for (uint32_t v = 0u; v < VOICEPARAMS_CAP; ++v) {
        voice_sum += (double)VoiceParams_get_cutoff_mod(&voices, v)
                   + (double)VoiceParams_get_pitch_mod(&voices, v)
                   + (double)VoiceParams_get_pan_mod(&voices, v);
    }
    printf(
        "[DOMAIN 3B: DSP ModGraph (256 routes)]       schedule=%s (mode=%s) | %.2f ns/block (%.5f%% of 48kHz/64f RT budget) | voice_sum=%.6f\n",
        DSP_MOD_GRAPH_SCHEDULE_NAME,
        DSP_MOD_GRAPH_LAYOUT_MODE,
        ns_per_block,
        rt_budget_pct,
        voice_sum
    );
    printf("erminea_bench_sink=%llu\n", (unsigned long long)(chk_ermn ^ rec_ermn ^ ser_ermn_acc ^ dsp_acc));
    printf("dsp_block_ns=%.3f\n", ns_per_block);
    return 0;
}
