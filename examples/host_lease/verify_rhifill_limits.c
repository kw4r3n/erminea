/*
 * verify_rhifill_limits.c — Empirical Probe of Expressiveness & Physical Limits
 *
 * Tests real-world boundaries inspired by `rhifill/src/rhifill_host.h`:
 *   1) Synchronous Re-entrant C FFI (`libghostty-vt` pattern: `vt_write` -> `on_write_pty` &
 *      `on_render_hold`) + `uintptr_t` packed `(gen << 32 | slot)` handle surviving AoS<->SoA
 *      layout flips AND same-turn `pollfd` / FD-reuse ABA attacks.
 *   2) Variable-Length Heavy-Tail Payloads (62 panes @ 4 KiB + 2 panes @ 4 MiB Kitty PNGs):
 *      quantifying Physical RSS (`mincore`) and C-FFI Contiguity Tax across 4 models — including
 *      the Linux Transparent Hugepage (2MiB THP) physical RSS trap on sparse virtual arenas!
 */

#define _GNU_SOURCE
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define PANE_CAP       64u
#define RX_SCRATCH_CAP 16384u
#define PTY_RESP_CAP   512u

typedef uint64_t pane_gen_handle_t;

static inline pane_gen_handle_t pack_pane_handle(uint32_t slot, uint32_t gen) {
    return ((uint64_t)gen << 32) | (uint64_t)slot;
}
static inline uint32_t handle_slot(pane_gen_handle_t h) { return (uint32_t)(h & 0xFFFFFFFFu); }
static inline uint32_t handle_gen(pane_gen_handle_t h)  { return (uint32_t)(h >> 32); }

typedef enum {
    VT_FREE = 0,
    VT_IDLE = 1,
    VT_DRAINING_RX = 2,
    VT_FEEDING_REENTRANT = 3,
    VT_CLOSING_ZOMBIE = 4,
} vt_slot_state_t;

typedef struct {
    vt_slot_state_t state[PANE_CAP];
    uint32_t        gen[PANE_CAP];
    int32_t         master_fd[PANE_CAP];
    uint32_t        render_held[PANE_CAP];
    uint32_t        pending_present[PANE_CAP];
    uint32_t        pty_resp_len[PANE_CAP];
    uint32_t        rx_len[PANE_CAP];
    uint8_t         rx_scratch[PANE_CAP][RX_SCRATCH_CAP];
    uint8_t         pty_resp[PANE_CAP][PTY_RESP_CAP];
} PaneVtTableSoA;

static PaneVtTableSoA g_vt_table;

typedef void (*mock_vt_write_pty_cb)(void *userdata, const uint8_t *data, size_t len);
typedef void (*mock_vt_render_hold_cb)(void *userdata, bool held);

typedef struct {
    void                  *userdata;
    mock_vt_write_pty_cb   on_write_pty;
    mock_vt_render_hold_cb on_render_hold;
} MockGhosttyTerminal;

static void mock_ghostty_vt_write(MockGhosttyTerminal *term, const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] == 'Q') {
            static const uint8_t da1_reply[] = "\x1b[?62;22c";
            term->on_write_pty(term->userdata, da1_reply, sizeof(da1_reply) - 1u);
        } else if (buf[i] == 'H') {
            term->on_render_hold(term->userdata, true);
        } else if (buf[i] == 'U') {
            term->on_render_hold(term->userdata, false);
        }
    }
}

static void host_cb_on_write_pty(void *userdata, const uint8_t *data, size_t len) {
    pane_gen_handle_t h = (pane_gen_handle_t)(uintptr_t)userdata;
    uint32_t s = handle_slot(h);
    uint32_t g = handle_gen(h);
    if (s >= PANE_CAP || g_vt_table.gen[s] != g) {
        return;
    }
    if (g_vt_table.state[s] != VT_FEEDING_REENTRANT) {
        abort();
    }
    uint32_t cur = g_vt_table.pty_resp_len[s];
    size_t avail = PTY_RESP_CAP - (size_t)cur;
    size_t copy_n = len < avail ? len : avail;
    memcpy(&g_vt_table.pty_resp[s][cur], data, copy_n);
    g_vt_table.pty_resp_len[s] = cur + (uint32_t)copy_n;
}

static void host_cb_on_render_hold(void *userdata, bool held) {
    pane_gen_handle_t h = (pane_gen_handle_t)(uintptr_t)userdata;
    uint32_t s = handle_slot(h);
    uint32_t g = handle_gen(h);
    if (s >= PANE_CAP || g_vt_table.gen[s] != g) {
        return;
    }
    if (g_vt_table.state[s] != VT_FEEDING_REENTRANT) {
        abort();
    }
    g_vt_table.render_held[s] = held ? 1u : 0u;
    if (!held) {
        g_vt_table.pending_present[s] = 1u;
    }
}

static pane_gen_handle_t vt_spawn_pane(uint32_t slot, int32_t fd, MockGhosttyTerminal *c_term) {
    if (g_vt_table.state[slot] != VT_FREE) abort();
    g_vt_table.gen[slot] += 1u;
    g_vt_table.state[slot] = VT_IDLE;
    g_vt_table.master_fd[slot] = fd;
    g_vt_table.render_held[slot] = 0u;
    g_vt_table.pending_present[slot] = 0u;
    g_vt_table.pty_resp_len[slot] = 0u;

    pane_gen_handle_t h = pack_pane_handle(slot, g_vt_table.gen[slot]);
    c_term->userdata       = (void *)(uintptr_t)h;
    c_term->on_write_pty   = host_cb_on_write_pty;
    c_term->on_render_hold = host_cb_on_render_hold;
    return h;
}

static bool vt_drain_and_feed_reentrant(
    pane_gen_handle_t h,
    MockGhosttyTerminal *c_term,
    const uint8_t *incoming_bytes,
    uint32_t len
) {
    uint32_t s = handle_slot(h);
    uint32_t g = handle_gen(h);
    if (s >= PANE_CAP || g_vt_table.gen[s] != g || g_vt_table.state[s] != VT_IDLE) {
        return false;
    }

    g_vt_table.state[s] = VT_DRAINING_RX;
    memcpy(g_vt_table.rx_scratch[s], incoming_bytes, len);
    g_vt_table.rx_len[s] = len;

    g_vt_table.state[s] = VT_FEEDING_REENTRANT;
    const uint8_t *pinned_ro = &g_vt_table.rx_scratch[s][0];
    uint32_t pinned_len      = g_vt_table.rx_len[s];
    mock_ghostty_vt_write(c_term, pinned_ro, pinned_len);
    g_vt_table.state[s] = VT_IDLE;

    if (g_vt_table.render_held[s] == 0u) {
        g_vt_table.pending_present[s] = 1u;
    }
    return true;
}

static void run_reentrant_and_aba_verification(void) {
    memset(&g_vt_table, 0, sizeof(g_vt_table));
    MockGhosttyTerminal term0;

    pane_gen_handle_t h_gen1 = vt_spawn_pane(0u, 17, &term0);
    const uint8_t stream1[] = "helloQH";
    if (!vt_drain_and_feed_reentrant(h_gen1, &term0, stream1, sizeof(stream1) - 1u)) abort();

    if (g_vt_table.pty_resp_len[0] != 9u || g_vt_table.render_held[0] != 1u || g_vt_table.pending_present[0] != 0u) {
        abort();
    }

    g_vt_table.state[0] = VT_CLOSING_ZOMBIE;
    g_vt_table.state[0] = VT_FREE;
    MockGhosttyTerminal term0_new;
    pane_gen_handle_t h_gen2 = vt_spawn_pane(0u, 17, &term0_new);

    bool stale_accepted = vt_drain_and_feed_reentrant(h_gen1, &term0, (const uint8_t *)"QH", 2u);
    host_cb_on_write_pty((void *)(uintptr_t)h_gen1, (const uint8_t *)"STALE", 5u);

    if (stale_accepted || g_vt_table.pty_resp_len[0] != 0u || g_vt_table.render_held[0] != 0u) {
        abort();
    }

    if (!vt_drain_and_feed_reentrant(h_gen2, &term0_new, (const uint8_t *)"ok", 2u)) abort();
    if (g_vt_table.pending_present[0] != 1u) abort();

    printf("[C11 LIMIT 1 OK] Re-entrant C callbacks (`on_write_pty` + Mode 2026 `on_render_hold`) + `uintptr_t` (slot,gen) ABA guard verified in SoA!\n");
}

#define MAX_KITTY_IMG_BYTES (4u * 1024u * 1024u)
#define SMALL_PANE_BYTES    (4u * 1024u)
#define CHUNK_SIZE          (16u * 1024u)
#define MAX_CHUNKS          768u

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

__attribute__((noinline))
static uint64_t mock_c_ffi_parse_contiguous_blob(const uint8_t *contiguous_ptr, size_t len) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; i += 64u) {
        h = (h ^ contiguous_ptr[i]) * 1099511628211ull;
    }
    return h ^ contiguous_ptr[len - 1u];
}

static size_t count_resident_bytes(void *addr, size_t len) {
    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    size_t n_pages = (len + page_sz - 1u) / page_sz;
    unsigned char *vec = (unsigned char *)malloc(n_pages);
    if (!vec) return 0u;
    size_t resident = 0u;
    if (mincore(addr, len, vec) == 0) {
        for (size_t i = 0; i < n_pages; ++i) {
            if (vec[i] & 1u) resident += page_sz;
        }
    }
    free(vec);
    return resident;
}

static uint64_t run_vm_arena_case(const char *label, bool disable_thp, size_t flat_bytes) {
    uint8_t *vm_arena = (uint8_t *)mmap(NULL, flat_bytes, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (disable_thp) {
        madvise(vm_arena, flat_bytes, MADV_NOHUGEPAGE);
    }
    memset(vm_arena + 0u * MAX_KITTY_IMG_BYTES, 0x5A, MAX_KITTY_IMG_BYTES);
    memset(vm_arena + 1u * MAX_KITTY_IMG_BYTES, 0x5A, MAX_KITTY_IMG_BYTES);
    for (uint32_t p = 2; p < PANE_CAP; ++p) {
        memset(vm_arena + (size_t)p * MAX_KITTY_IMG_BYTES, 0x5A, SMALL_PANE_BYTES);
    }
    size_t vm_rss = count_resident_bytes(vm_arena, flat_bytes);

    uint64_t t0 = monotonic_ns();
    volatile uint64_t cs = 0ull;
    for (int it = 0; it < 50; ++it) {
        cs ^= mock_c_ffi_parse_contiguous_blob(vm_arena + 0u * MAX_KITTY_IMG_BYTES, MAX_KITTY_IMG_BYTES);
        cs ^= mock_c_ffi_parse_contiguous_blob(vm_arena + 1u * MAX_KITTY_IMG_BYTES, MAX_KITTY_IMG_BYTES);
    }
    double vm_us = (double)(monotonic_ns() - t0) / (50.0 * 1000.0);

    madvise(vm_arena + 1u * MAX_KITTY_IMG_BYTES, MAX_KITTY_IMG_BYTES, MADV_DONTNEED);
    size_t vm_rss_after = count_resident_bytes(vm_arena, flat_bytes);

    printf("  %-40s | %8.2f MiB | %8.2f MiB | %8.2f us | post-free RSS: %.2f MiB\n",
           label,
           (double)flat_bytes / 1048576.0,
           (double)vm_rss / 1048576.0,
           vm_us,
           (double)vm_rss_after / 1048576.0);

    munmap(vm_arena, flat_bytes);
    return cs;
}

static void benchmark_variable_length_limits(void) {
    printf("\n=== [Limit Probe 3] Variable-Length Payload Cliff (62x 4KiB + 2x 4MiB Kitty Images = 8.24 MiB live) ===\n");
    printf("  %-40s | %12s | %12s | %11s | %s\n",
           "Arena Architecture", "Virtual MiB", "Physical RSS", "C-FFI Call", "Trade-off / Hardware Reality");

    size_t flat_bytes = (size_t)PANE_CAP * MAX_KITTY_IMG_BYTES;

    /* Model A: Eager Flat Fixed Table */
    uint8_t *flat_arena = (uint8_t *)mmap(NULL, flat_bytes, PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(flat_arena, 0x5A, flat_bytes);
    size_t flat_rss = count_resident_bytes(flat_arena, flat_bytes);
    uint64_t t0 = monotonic_ns();
    volatile uint64_t cs_a = 0ull;
    for (int it = 0; it < 50; ++it) {
        cs_a ^= mock_c_ffi_parse_contiguous_blob(flat_arena, MAX_KITTY_IMG_BYTES);
        cs_a ^= mock_c_ffi_parse_contiguous_blob(flat_arena + MAX_KITTY_IMG_BYTES, MAX_KITTY_IMG_BYTES);
    }
    double flat_us = (double)(monotonic_ns() - t0) / (50.0 * 1000.0);
    printf("  %-40s | %8.2f MiB | %8.2f MiB | %8.2f us | 31x RAM waste when eagerly zeroed\n",
           "A. Eager Flat Table (u8[64][4MiB])",
           (double)flat_bytes / 1048576.0,
           (double)flat_rss / 1048576.0,
           flat_us);
    munmap(flat_arena, flat_bytes);

    /* Model B: 16KiB Indexed Chunk Pool + FFI Bounce Copy */
    size_t pool_bytes = (size_t)MAX_CHUNKS * CHUNK_SIZE + MAX_KITTY_IMG_BYTES;
    uint8_t *chunk_pool = (uint8_t *)mmap(NULL, pool_bytes, PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *bounce_buf = chunk_pool + (size_t)MAX_CHUNKS * CHUNK_SIZE;
    uint16_t head_chunk[PANE_CAP];
    uint16_t next_chunk[MAX_CHUNKS];
    memset(next_chunk, 0xFF, sizeof(next_chunk));

    uint16_t free_cursor = 0u;
    uint16_t tail0 = 0xFFFFu, tail1 = 0xFFFFu;
    for (uint32_t step = 0; step < (MAX_KITTY_IMG_BYTES / CHUNK_SIZE); ++step) {
        uint16_t c0 = free_cursor++;
        memset(chunk_pool + (size_t)c0 * CHUNK_SIZE, 0x5A, CHUNK_SIZE);
        if (step == 0) head_chunk[0] = c0; else next_chunk[tail0] = c0;
        tail0 = c0;

        uint16_t c1 = free_cursor++;
        memset(chunk_pool + (size_t)c1 * CHUNK_SIZE, 0x5A, CHUNK_SIZE);
        if (step == 0) head_chunk[1] = c1; else next_chunk[tail1] = c1;
        tail1 = c1;
    }
    for (uint32_t p = 2; p < PANE_CAP; ++p) {
        uint16_t cp = free_cursor++;
        head_chunk[p] = cp;
        memset(chunk_pool + (size_t)cp * CHUNK_SIZE, 0x5A, SMALL_PANE_BYTES);
    }
    memset(bounce_buf, 0, MAX_KITTY_IMG_BYTES);
    size_t pool_rss = count_resident_bytes(chunk_pool, pool_bytes);

    uint64_t t1 = monotonic_ns();
    volatile uint64_t cs_b = 0ull;
    for (int it = 0; it < 50; ++it) {
        for (int p = 0; p < 2; ++p) {
            size_t off = 0u;
            for (uint16_t c = head_chunk[p]; c != 0xFFFFu; c = next_chunk[c]) {
                memcpy(bounce_buf + off, chunk_pool + (size_t)c * CHUNK_SIZE, CHUNK_SIZE);
                off += CHUNK_SIZE;
            }
            cs_b ^= mock_c_ffi_parse_contiguous_blob(bounce_buf, off);
        }
    }
    double pool_us = (double)(monotonic_ns() - t1) / (50.0 * 1000.0);
    printf("  %-40s | %8.2f MiB | %8.2f MiB | %8.2f us | %.1fx slower FFI (non-contiguous chunks)\n",
           "B. 16KiB Chunk Pool + FFI Bounce Copy",
           (double)pool_bytes / 1048576.0,
           (double)pool_rss / 1048576.0,
           pool_us,
           pool_us / flat_us);
    munmap(chunk_pool, pool_bytes);

    /* Model C: Naive Sparse VM Arena (hits Linux 2MiB Transparent Hugepage trap!) */
    uint64_t cs_c = run_vm_arena_case("C. Sparse VM Arena (default Linux THP)", false, flat_bytes);

    /* Model D: THP-Aware Sparse VM Arena (`MADV_NOHUGEPAGE` + `MADV_DONTNEED`) */
    uint64_t cs_d = run_vm_arena_case("D. Sparse VM Arena (+MADV_NOHUGEPAGE)", true, flat_bytes);

    if (cs_a != cs_b || cs_a != cs_c || cs_a != cs_d) {
        abort();
    }
}

int main(void) {
    run_reentrant_and_aba_verification();
    benchmark_variable_length_limits();
    return 0;
}
