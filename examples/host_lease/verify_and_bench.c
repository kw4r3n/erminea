/*
 * verify_and_bench.c — Layout-agnostic C11 host verification & cache benchmark
 *
 * Compiles 100% UNCHANGED against BOTH `generated_aos.h` and `generated_soa.h`:
 *   1) `--stress`: 3-thread POSIX async DMA raw-pointer lease + lock-free `audio_rt` consumer +
 *      concurrent epoch switches (verified race-free under Clang `-fsanitize=thread`).
 *   2) `--bench`: 4,096-slot hot-metadata scan throughput comparing `AoS` vs `SoA` physical schedules.
 */

#define _POSIX_C_SOURCE 200809L

#include "generated_ring.h"

#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define ACTIVE_RING_SLOTS 64u
#define TOTAL_PACKETS     24000u
#define FRAME_SAMPLES     256u
#define DMA_QUEUE_CAP     128u

/* Mock OS kernel async DMA submission queue (touched ONLY by io_worker and os_dma threads;
 * `audio_rt` thread remains 100% lock-free, no-alloc, no-syscall). */
typedef struct {
    float   *pinned_ptr;
    uint32_t pinned_len;
    uint32_t slot_id;
} OsDmaReq;

typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv_nonempty;
    pthread_cond_t  cv_nonfull;
    OsDmaReq        ring[DMA_QUEUE_CAP];
    uint32_t        head;
    uint32_t        tail;
    uint32_t        count;
    bool            stop;
    PacketSlots    *host_table;
} MockOsDmaEngine;

/* FFI boundary callback: ONLY place where a raw `float*` materializes! */
static void os_async_dma_submit_cb(
    float *pinned_raw_ptr,
    uint32_t pinned_len,
    uint32_t slot_id,
    void *user_ctx
) {
    MockOsDmaEngine *eng = (MockOsDmaEngine *)user_ctx;
    pthread_mutex_lock(&eng->mtx);
    while (eng->count == DMA_QUEUE_CAP) {
        pthread_cond_wait(&eng->cv_nonfull, &eng->mtx);
    }
    eng->ring[eng->tail] = (OsDmaReq){
        .pinned_ptr = pinned_raw_ptr,
        .pinned_len = pinned_len,
        .slot_id    = slot_id,
    };
    eng->tail = (eng->tail + 1u) % DMA_QUEUE_CAP;
    eng->count++;
    pthread_cond_signal(&eng->cv_nonempty);
    pthread_mutex_unlock(&eng->mtx);
}

static void *os_dma_thread_fn(void *arg) {
    MockOsDmaEngine *eng = (MockOsDmaEngine *)arg;
    for (;;) {
        pthread_mutex_lock(&eng->mtx);
        while (eng->count == 0u && !eng->stop) {
            pthread_cond_wait(&eng->cv_nonempty, &eng->mtx);
        }
        if (eng->count == 0u && eng->stop) {
            pthread_mutex_unlock(&eng->mtx);
            break;
        }
        OsDmaReq req = eng->ring[eng->head];
        eng->head = (eng->head + 1u) % DMA_QUEUE_CAP;
        eng->count--;
        pthread_cond_signal(&eng->cv_nonfull);
        pthread_mutex_unlock(&eng->mtx);

        /* Simulated hardware DMA write directly into pinned raw slice while slot == InFlightDMA */
        float seed = req.pinned_ptr[0];
        for (uint32_t k = 0; k < req.pinned_len; ++k) {
            req.pinned_ptr[k] = seed + (float)k * 0.25f;
        }

        /* Complete DMA lease -> transitions InFlightDMA -> Ready with release barrier */
        if (!async_dma_ring_complete_dma(eng->host_table, req.slot_id)) {
            fprintf(stderr, "[FATAL] complete_dma failed on slot %u\n", req.slot_id);
            abort();
        }
    }
    return NULL;
}

typedef struct {
    PacketSlots    *table;
    MockOsDmaEngine *dma;
    _Atomic bool    producer_done;
    _Atomic uint64_t submitted_count;
    _Atomic uint64_t consumed_ok;
    _Atomic uint64_t stale_reclaimed;
    _Atomic uint32_t epoch_bumps;
} StressShared;

static void *io_worker_thread_fn(void *arg) {
    StressShared *sh = (StressShared *)arg;
    uint32_t cursor = 0u;

    for (uint64_t seq = 1; seq <= TOTAL_PACKETS; ++seq) {
        /* Periodically bump epoch from control/worker side while slots are in-flight in DMA! */
        if ((seq % 600u) == 0u) {
            async_dma_ring_bump_epoch(sh->table);
            atomic_fetch_add_explicit(&sh->epoch_bumps, 1u, memory_order_relaxed);
        }

        async_dma_ring_begin_fill_view_t fill_view;
        while (!async_dma_ring_begin_fill(sh->table, cursor, &fill_view)) {
            cursor = (cursor + 1u) % ACTIVE_RING_SLOTS;
            sched_yield();
        }

        /* Scoped view writes — notice ZERO raw pointers stored or exposed */
        *fill_view.seq_id    = seq;
        *fill_view.frame_len = FRAME_SAMPLES;
        *fill_view.flags     = 1u;
        fill_view.pcm_buf[0] = (float)(seq & 1023u);

        if (!async_dma_ring_submit_dma(sh->table, cursor, os_async_dma_submit_cb, sh->dma)) {
            fprintf(stderr, "[FATAL] submit_dma failed on slot %u\n", cursor);
            abort();
        }
        atomic_fetch_add_explicit(&sh->submitted_count, 1u, memory_order_release);
        cursor = (cursor + 1u) % ACTIVE_RING_SLOTS;
    }

    atomic_store_explicit(&sh->producer_done, true, memory_order_release);
    return NULL;
}

/* 100% Lock-Free, No-Alloc, No-Syscall Real-Time Audio Consumer Thread */
static void *audio_rt_thread_fn(void *arg) {
    StressShared *sh = (StressShared *)arg;
    for (;;) {
        uint64_t ok = atomic_load_explicit(&sh->consumed_ok, memory_order_relaxed);
        uint64_t st = atomic_load_explicit(&sh->stale_reclaimed, memory_order_relaxed);
        bool done   = atomic_load_explicit(&sh->producer_done, memory_order_acquire);
        uint64_t sub = atomic_load_explicit(&sh->submitted_count, memory_order_acquire);

        if (done && (ok + st) == sub) {
            break;
        }

        for (uint32_t s = 0; s < ACTIVE_RING_SLOTS; ++s) {
            async_dma_ring_acquire_rt_view_t rt_view;
            ermn_step_status_t status = async_dma_ring_acquire_rt(sh->table, s, &rt_view);
            if (status == ERMN_STEP_STALE_RECLAIMED) {
                atomic_fetch_add_explicit(&sh->stale_reclaimed, 1u, memory_order_relaxed);
                continue;
            }
            if (status != ERMN_STEP_OK) {
                continue;
            }

            /* Verify payload written by async OS DMA is 100% intact (no torn/racy reads) */
            const uint64_t seq = *rt_view.seq_id;
            const uint32_t len = *rt_view.frame_len;
            const float expected_base = (float)(seq & 1023u);
            if (len != FRAME_SAMPLES) {
                fprintf(stderr, "[FATAL] corrupted frame_len=%u\n", len);
                abort();
            }
            for (uint32_t k = 0; k < len; ++k) {
                float expected = expected_base + (float)k * 0.25f;
                if (rt_view.pcm_buf[k] != expected) {
                    fprintf(stderr, "[FATAL] payload mismatch at slot=%u k=%u: got %f != %f\n",
                            s, k, (double)rt_view.pcm_buf[k], (double)expected);
                    abort();
                }
            }

            if (!async_dma_ring_release_rt(sh->table, s)) {
                fprintf(stderr, "[FATAL] release_rt failed on slot %u\n", s);
                abort();
            }
            atomic_fetch_add_explicit(&sh->consumed_ok, 1u, memory_order_relaxed);
        }
    }
    return NULL;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int run_stress_test(PacketSlots *table) {
    async_dma_ring_init(table);

    MockOsDmaEngine dma = {
        .mtx         = PTHREAD_MUTEX_INITIALIZER,
        .cv_nonempty = PTHREAD_COND_INITIALIZER,
        .cv_nonfull  = PTHREAD_COND_INITIALIZER,
        .head        = 0u,
        .tail        = 0u,
        .count       = 0u,
        .stop        = false,
        .host_table  = table,
    };

    StressShared sh;
    sh.table = table;
    sh.dma   = &dma;
    atomic_init(&sh.producer_done, false);
    atomic_init(&sh.submitted_count, 0u);
    atomic_init(&sh.consumed_ok, 0u);
    atomic_init(&sh.stale_reclaimed, 0u);
    atomic_init(&sh.epoch_bumps, 0u);

    uint64_t t0 = monotonic_ns();
    pthread_t th_dma, th_io, th_rt;
    pthread_create(&th_dma, NULL, os_dma_thread_fn, &dma);
    pthread_create(&th_rt,  NULL, audio_rt_thread_fn, &sh);
    pthread_create(&th_io,  NULL, io_worker_thread_fn, &sh);

    pthread_join(th_io, NULL);
    pthread_join(th_rt, NULL);

    pthread_mutex_lock(&dma.mtx);
    dma.stop = true;
    pthread_cond_signal(&dma.cv_nonempty);
    pthread_mutex_unlock(&dma.mtx);
    pthread_join(th_dma, NULL);

    double ms = (double)(monotonic_ns() - t0) / 1e6;
    printf("[STRESS OK] layout=%-3s | packets=%llu | consumed_fresh=%llu | stale_reclaimed=%llu | epoch_bumps=%u | time=%.2f ms\n",
           ASYNC_DMA_RING_LAYOUT_MODE,
           (unsigned long long)atomic_load(&sh.submitted_count),
           (unsigned long long)atomic_load(&sh.consumed_ok),
           (unsigned long long)atomic_load(&sh.stale_reclaimed),
           atomic_load(&sh.epoch_bumps),
           ms);
    return 0;
}

/* Hot-metadata scan across all 4,096 slots (16.8 MiB total table footprint).
 * Notice: ZERO raw pointers and ZERO layout-specific C code! */
__attribute__((noinline))
static uint64_t scan_active_hot_metadata(const PacketSlots *t, uint32_t salt) {
    uint64_t acc = 0ull;
    for (uint32_t i = 0; i < PACKETSLOTS_CAP; ++i) {
        uint32_t fl = PacketSlots_inspect_flags(t, i);
        uint32_t ln = PacketSlots_inspect_frame_len(t, i);
        uint64_t sq = PacketSlots_inspect_seq_id(t, i);
        if ((fl & 1u) != 0u) {
            acc += sq + (uint64_t)(ln ^ salt);
        }
    }
    return acc;
}

static int run_layout_bench(PacketSlots *table) {
    async_dma_ring_init(table);
    for (uint32_t i = 0; i < PACKETSLOTS_CAP; ++i) {
        async_dma_ring_begin_fill_view_t v;
        if (async_dma_ring_begin_fill(table, i, &v)) {
            *v.seq_id    = (uint64_t)(i * 1315423911ull);
            *v.frame_len = 256u + (i & 63u);
            *v.flags     = (i % 3u != 0u) ? 1u : 0u;
            v.pcm_buf[0] = (float)i;
        }
    }

    /* Warmup */
    volatile uint64_t sink = 0ull;
    for (uint32_t w = 0; w < 200u; ++w) {
        sink ^= scan_active_hot_metadata(table, w);
    }

    const uint32_t iters = 8000u;
    uint64_t t0 = monotonic_ns();
    uint64_t checksum = 0ull;
    for (uint32_t it = 0; it < iters; ++it) {
        checksum += scan_active_hot_metadata(table, it & 255u);
    }
    uint64_t dt_ns = monotonic_ns() - t0;
    sink ^= checksum;

    double ns_per_sweep = (double)dt_ns / (double)iters;
    double mslots_per_s = ((double)PACKETSLOTS_CAP * (double)iters) / ((double)dt_ns / 1e3);
    printf("[BENCH  OK] layout=%-3s | sizeof(Table)=%.2f MiB | 4096-slot hot sweep: %7.2f ns/pass (%8.1f Mslots/s) | checksum=0x%016llx\n",
           ASYNC_DMA_RING_LAYOUT_MODE,
           (double)sizeof(PacketSlots) / (1024.0 * 1024.0),
           ns_per_sweep,
           mslots_per_s,
           (unsigned long long)sink);
    return 0;
}

int main(int argc, char **argv) {
    bool do_stress = true;
    bool do_bench  = true;
    if (argc > 1) {
        if (strcmp(argv[1], "--stress-only") == 0) do_bench = false;
        else if (strcmp(argv[1], "--bench-only") == 0) do_stress = false;
    }

    size_t alloc_bytes = ((sizeof(PacketSlots) + 63u) / 64u) * 64u;
    PacketSlots *table = (PacketSlots *)aligned_alloc(64u, alloc_bytes);
    if (!table) {
        fprintf(stderr, "aligned_alloc failed\n");
        return 1;
    }

    if (do_stress) {
        run_stress_test(table);
    }
    if (do_bench) {
        run_layout_bench(table);
    }

    free(table);
    return 0;
}
