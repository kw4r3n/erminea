/*
 * Erminea C11 Verification & Silicon Benchmark Demo for Rhifill 2D Split-Tree Core (`rhifill_core.spec.sexp`)
 *
 * Exercises Bitwuzla-proved (QF_ABVFP + QF_BVFP + BFS Protocol) O(1) C11 actions and
 * AVX2 / Vulkan GPU kernels generated from `rhifill_core.spec.sexp`, verifying:
 *   - 2D Horizontal & Vertical Pane-Split Tree Parent-Child Width, Height, Origin & Area Conservation
 *   - Subtree Minimum-Size Preservation (`64x48` floor + bottom-up `min_w_px`/`min_h_px` bounds)
 *     across nested 2D splits, extreme out-of-bounds divider drags (`0..16384`), and window resizes
 *   - All 4 historical Rhifill P0 lifecycle bug classes (33d2469, f952019, d29c6b7, 95dc308)
 */

#include "rhifill_core_bundle.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    RHI_FLAG_USED       = 0x01u,
    RHI_FLAG_HAS_AGENT  = 0x02u,
    RHI_FLAG_DIRTY      = 0x04u,
    RHI_FLAG_PINNED     = 0x08u,
    RHI_FLAG_MOUSE_DOWN = 0x10u
};

enum {
    RHI_NODE_FREE    = 0u,
    RHI_NODE_LEAF    = 1u,
    RHI_NODE_SPLIT_H = 2u,
    RHI_NODE_SPLIT_V = 3u
};

enum {
    RHI_SYNC_LAYOUT = 0x01u,
    RHI_SYNC_MIN    = 0x02u
};

enum {
    RHI_AGENT_NONE    = 0u,
    RHI_AGENT_RUNNING = 1u,
    RHI_AGENT_WAITING = 2u,
    RHI_AGENT_DONE    = 3u
};

enum {
    RHI_ALERT_NONE    = 0u,
    RHI_ALERT_WAITING = 1u,
    RHI_ALERT_DONE    = 2u
};

enum {
    RHI_DIR_LEFT  = 0u,
    RHI_DIR_RIGHT = 1u,
    RHI_DIR_UP    = 2u,
    RHI_DIR_DOWN  = 3u
};

typedef struct ArenaBuffers {
    size_t    cap;
    uint32_t *slot_flags;
    uint32_t *agent_state;
    uint32_t *pane_width_px;
    uint32_t *pane_height_px;
    float    *pulse_alpha;
    uint32_t *tab_id;
    uint32_t *busy_ms;
    uint32_t *idle_ms;
    uint32_t *pane_x_px;
    uint32_t *pane_y_px;
    uint32_t *min_w_px;
    uint32_t *min_h_px;
    uint32_t *node_kind;
    uint32_t *tree_sync;
    uint32_t *parent_node;
    uint32_t *child_first;
    uint32_t *child_second;
    uint32_t *split_ratio_q8;
    rhifill_core_columns cols;
} ArenaBuffers;

static ArenaBuffers arena_alloc_zeroed(size_t cap) {
    ArenaBuffers a;
    memset(&a, 0, sizeof(a));
    a.cap            = cap;
    a.slot_flags     = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.agent_state    = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.pane_width_px  = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.pane_height_px = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.pulse_alpha    = (float    *)calloc(cap, sizeof(float));
    a.tab_id         = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.busy_ms        = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.idle_ms        = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.pane_x_px      = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.pane_y_px      = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.min_w_px       = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.min_h_px       = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.node_kind      = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.tree_sync      = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.parent_node    = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.child_first    = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.child_second   = (uint32_t *)calloc(cap, sizeof(uint32_t));
    a.split_ratio_q8 = (uint32_t *)calloc(cap, sizeof(uint32_t));

    a.cols.slot_flags     = a.slot_flags;
    a.cols.agent_state    = a.agent_state;
    a.cols.pane_width_px  = a.pane_width_px;
    a.cols.pane_height_px = a.pane_height_px;
    a.cols.pulse_alpha    = a.pulse_alpha;
    a.cols.tab_id         = a.tab_id;
    a.cols.busy_ms        = a.busy_ms;
    a.cols.idle_ms        = a.idle_ms;
    a.cols.pane_x_px      = a.pane_x_px;
    a.cols.pane_y_px      = a.pane_y_px;
    a.cols.min_w_px       = a.min_w_px;
    a.cols.min_h_px       = a.min_h_px;
    a.cols.node_kind      = a.node_kind;
    a.cols.tree_sync      = a.tree_sync;
    a.cols.parent_node    = a.parent_node;
    a.cols.child_first    = a.child_first;
    a.cols.child_second   = a.child_second;
    a.cols.split_ratio_q8 = a.split_ratio_q8;
    return a;
}

static void arena_free(ArenaBuffers *a) {
    free(a->slot_flags);
    free(a->agent_state);
    free(a->pane_width_px);
    free(a->pane_height_px);
    free(a->pulse_alpha);
    free(a->tab_id);
    free(a->busy_ms);
    free(a->idle_ms);
    free(a->pane_x_px);
    free(a->pane_y_px);
    free(a->min_w_px);
    free(a->min_h_px);
    free(a->node_kind);
    free(a->tree_sync);
    free(a->parent_node);
    free(a->child_first);
    free(a->child_second);
    free(a->split_ratio_q8);
    memset(a, 0, sizeof(*a));
}

static uint32_t u32_max(uint32_t x, uint32_t y) {
    return x > y ? x : y;
}

/* Verifies all 6 Bitwuzla-proved global inductive invariants at runtime across `[0 .. node_watermark)` */
static void assert_runtime_invariants(const rhifill_core_state *s, const ArenaBuffers *a) {
    /* Invariant 1: Focus biconditional, watermark bounds & active_tab sync */
    assert(s->node_watermark <= 64u);
    if (s->live_slots == 0u) {
        assert(s->has_focus == 0u && s->node_watermark == 0u);
    } else {
        assert(s->has_focus == 1u && s->node_watermark >= 1u && s->node_watermark <= a->cap);
        assert(s->focused_slot < s->node_watermark);
        assert((a->slot_flags[s->focused_slot] & RHI_FLAG_USED) == 1u);
        assert(a->node_kind[s->focused_slot] == RHI_NODE_LEAF);
        assert(a->tab_id[s->focused_slot] == s->active_tab);
    }

    /* Invariant 2: Confirmation modal guards a live busy AI agent leaf */
    if (s->confirm_mode == 1u) {
        assert(s->live_slots >= 1u && s->confirm_slot < s->node_watermark);
        assert((a->slot_flags[s->confirm_slot] & RHI_FLAG_USED) == 1u);
        assert(a->node_kind[s->confirm_slot] == RHI_NODE_LEAF);
        assert(a->agent_state[s->confirm_slot] == RHI_AGENT_RUNNING ||
               a->agent_state[s->confirm_slot] == RHI_AGENT_WAITING);
    }

    /* Invariant 3: Saved session protected on last-pane exit */
    if (s->session_epoch > 0u) {
        assert(s->session_saved_slots >= 1u);
        if (s->live_slots == 0u) assert(s->session_freeze == 1u);
    }

    /* Invariant 4: Mouse grab bound to focused live leaf */
    if (s->mouse_grab_active == 1u) {
        assert(s->has_focus == 1u);
        assert((a->slot_flags[s->focused_slot] & RHI_FLAG_MOUSE_DOWN) == RHI_FLAG_MOUSE_DOWN);
    }

    /* Invariants 5 & 6: 2D Minimum-Size (`64x48`) & Parent-Child Width/Height/Origin Conservation */
    for (uint32_t k = 0u; k < s->node_watermark; ++k) {
        const uint32_t nk = a->node_kind[k];
        assert(((a->slot_flags[k] & RHI_FLAG_USED) == 1u) == (nk == RHI_NODE_LEAF));
        if (nk == RHI_NODE_FREE) {
            assert(a->slot_flags[k] == 0u);
            continue;
        }
        assert(a->min_w_px[k] >= 64u && a->min_h_px[k] >= 48u);
        assert(a->pane_width_px[k]  >= a->min_w_px[k]);
        assert(a->pane_height_px[k] >= a->min_h_px[k]);
        assert(a->pane_x_px[k] + a->pane_width_px[k]  <= 16384u);
        assert(a->pane_y_px[k] + a->pane_height_px[k] <= 16384u);

        if (nk == RHI_NODE_LEAF) {
            assert(a->min_w_px[k] == 64u && a->min_h_px[k] == 48u);
        } else {
            const uint32_t c1 = a->child_first[k];
            const uint32_t c2 = a->child_second[k];
            assert(c1 < s->node_watermark && c2 < s->node_watermark);
            assert(c1 != c2 && c1 != k && c2 != k);
            assert(a->node_kind[c1] != RHI_NODE_FREE && a->node_kind[c2] != RHI_NODE_FREE);
            assert(a->parent_node[c1] == k && a->parent_node[c2] == k);

            if (nk == RHI_NODE_SPLIT_H) {
                assert(a->min_w_px[k] >= 132u);
                if (a->tree_sync[k] & RHI_SYNC_MIN) {
                    assert(a->min_w_px[k] == a->min_w_px[c1] + a->min_w_px[c2] + 4u);
                    assert(a->min_h_px[k] == u32_max(a->min_h_px[c1], a->min_h_px[c2]));
                }
                if (a->tree_sync[k] & RHI_SYNC_LAYOUT) {
                    assert(a->pane_width_px[c1] + a->pane_width_px[c2] + 4u == a->pane_width_px[k]);
                    assert(a->pane_height_px[c1] == a->pane_height_px[k]);
                    assert(a->pane_height_px[c2] == a->pane_height_px[k]);
                    assert(a->pane_x_px[c1] == a->pane_x_px[k]);
                    assert(a->pane_x_px[c2] == a->pane_x_px[k] + a->pane_width_px[c1] + 4u);
                    assert(a->pane_y_px[c1] == a->pane_y_px[k]);
                    assert(a->pane_y_px[c2] == a->pane_y_px[k]);
                }
            } else if (nk == RHI_NODE_SPLIT_V) {
                assert(a->min_h_px[k] >= 100u);
                if (a->tree_sync[k] & RHI_SYNC_MIN) {
                    assert(a->min_w_px[k] == u32_max(a->min_w_px[c1], a->min_w_px[c2]));
                    assert(a->min_h_px[k] == a->min_h_px[c1] + a->min_h_px[c2] + 4u);
                }
                if (a->tree_sync[k] & RHI_SYNC_LAYOUT) {
                    assert(a->pane_height_px[c1] + a->pane_height_px[c2] + 4u == a->pane_height_px[k]);
                    assert(a->pane_width_px[c1] == a->pane_width_px[k]);
                    assert(a->pane_width_px[c2] == a->pane_width_px[k]);
                    assert(a->pane_y_px[c1] == a->pane_y_px[k]);
                    assert(a->pane_y_px[c2] == a->pane_y_px[k] + a->pane_height_px[c1] + 4u);
                    assert(a->pane_x_px[c1] == a->pane_x_px[k]);
                    assert(a->pane_x_px[c2] == a->pane_x_px[k]);
                }
            }
        }
    }
}

/* Verifies exact 2D area conservation: sum(leaf_w * leaf_h) + sum(divider_4px_area) == root_w * root_h */
static void assert_tab0_2d_area_conservation(const rhifill_core_state *s, const ArenaBuffers *a, uint64_t expected_area) {
    uint64_t leaf_area = 0ull;
    uint64_t div_area  = 0ull;
    for (uint32_t k = 0u; k < s->node_watermark; ++k) {
        if (a->node_kind[k] == RHI_NODE_FREE || a->tab_id[k] != 0u) continue;
        if (a->node_kind[k] == RHI_NODE_LEAF) {
            leaf_area += (uint64_t)a->pane_width_px[k] * (uint64_t)a->pane_height_px[k];
        } else if (a->node_kind[k] == RHI_NODE_SPLIT_H) {
            assert((a->tree_sync[k] & RHI_SYNC_LAYOUT) != 0u);
            div_area += 4ull * (uint64_t)a->pane_height_px[k];
        } else if (a->node_kind[k] == RHI_NODE_SPLIT_V) {
            assert((a->tree_sync[k] & RHI_SYNC_LAYOUT) != 0u);
            div_area += (uint64_t)a->pane_width_px[k] * 4ull;
        }
    }
    assert(leaf_area + div_area == expected_area);
}

static void cascade_sync_all_2d(rhifill_core_state *st, ArenaBuffers *a) {
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t k = 0u; k < st->node_watermark; ++k) {
            if ((a->node_kind[k] == RHI_NODE_SPLIT_H || a->node_kind[k] == RHI_NODE_SPLIT_V) &&
                (a->tree_sync[k] & RHI_SYNC_LAYOUT) == 0u) {
                assert(rhifill_core_action_sync_split_children_2d(st, &a->cols, a->cap, k));
                progress = true;
            }
        }
    }
}

static void pull_up_all_mins_2d(rhifill_core_state *st, ArenaBuffers *a) {
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t k = 0u; k < st->node_watermark; ++k) {
            if ((a->node_kind[k] == RHI_NODE_SPLIT_H || a->node_kind[k] == RHI_NODE_SPLIT_V) &&
                (a->tree_sync[k] & RHI_SYNC_MIN) == 0u) {
                uint32_t c1 = a->child_first[k], c2 = a->child_second[k];
                if ((a->tree_sync[c1] & RHI_SYNC_MIN) && (a->tree_sync[c2] & RHI_SYNC_MIN)) {
                    uint32_t p = (a->parent_node[k] == 0xFFFFFFFFu) ? k : a->parent_node[k];
                    assert(rhifill_core_action_pull_up_min_size_2d(st, &a->cols, a->cap, k, p));
                    progress = true;
                }
            }
        }
    }
}

static int32_t i32_clamp_demo(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
 * Selects the best perpendicular-anchor-aligned 2D adjacent live leaf on `st->active_tab`
 * and commits the transition exclusively through Bitwuzla-proved `rhifill_core_action_focus_direction_2d`.
 */
static bool demo_focus_direction_2d(rhifill_core_state *st, ArenaBuffers *a, uint32_t dir) {
    if (st->has_focus == 0u || st->confirm_mode != 0u || dir > 3u) return false;
    const uint32_t cur = st->focused_slot;
    const uint32_t tab = st->active_tab;
    const int32_t cx0 = (int32_t)a->pane_x_px[cur];
    const int32_t cy0 = (int32_t)a->pane_y_px[cur];
    const int32_t cx1 = cx0 + (int32_t)a->pane_width_px[cur];
    const int32_t cy1 = cy0 + (int32_t)a->pane_height_px[cur];
    const bool horiz  = (dir == RHI_DIR_LEFT || dir == RHI_DIR_RIGHT);
    const int32_t anchor = horiz
        ? i32_clamp_demo((int32_t)st->focus_anchor_y, cy0, cy1 - 1)
        : i32_clamp_demo((int32_t)st->focus_anchor_x, cx0, cx1 - 1);

    int32_t best_cand  = -1;
    int32_t best_score = 0x7fffffff;
    for (uint32_t cand = 0u; cand < st->node_watermark; ++cand) {
        if (cand == cur || a->node_kind[cand] != RHI_NODE_LEAF || a->tab_id[cand] != tab) continue;
        if ((a->slot_flags[cand] & RHI_FLAG_USED) == 0u) continue;
        const int32_t tx0 = (int32_t)a->pane_x_px[cand];
        const int32_t ty0 = (int32_t)a->pane_y_px[cand];
        const int32_t tx1 = tx0 + (int32_t)a->pane_width_px[cand];
        const int32_t ty1 = ty0 + (int32_t)a->pane_height_px[cand];
        bool adj = false;
        if (dir == RHI_DIR_LEFT)       adj = (tx1 + 4 == cx0) && (cy0 < ty1) && (ty0 < cy1);
        else if (dir == RHI_DIR_RIGHT) adj = (cx1 + 4 == tx0) && (cy0 < ty1) && (ty0 < cy1);
        else if (dir == RHI_DIR_UP)    adj = (ty1 + 4 == cy0) && (cx0 < tx1) && (tx0 < cx1);
        else                           adj = (cy1 + 4 == ty0) && (cx0 < tx1) && (tx0 < cx1);
        if (!adj) continue;

        const int32_t t_lo  = horiz ? ty0 : tx0;
        const int32_t t_hi  = horiz ? ty1 : tx1;
        const int32_t t_mid = t_lo + (t_hi - t_lo) / 2;
        const int32_t d_iv  = (anchor < t_lo) ? (t_lo - anchor) : (anchor >= t_hi ? (anchor - (t_hi - 1)) : 0);
        const int32_t d_mid = (t_mid >= anchor) ? (t_mid - anchor) : (anchor - t_mid);
        const int32_t score = d_iv * 32768 + d_mid;
        if (score < best_score) {
            best_score = score;
            best_cand  = (int32_t)cand;
        }
    }
    if (best_cand < 0) return false;
    return rhifill_core_action_focus_direction_2d(st, &a->cols, a->cap, dir, (uint32_t)best_cand);
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void run_2d_split_tree_and_p0_suite(ErmineaRuntime *rt) {
    const size_t cap = 64u;
    ArenaBuffers a = arena_alloc_zeroed(cap);
    rhifill_core_state st = rhifill_core_state_init();
    assert_runtime_invariants(&st, &a);

    /* 1. Reject out-of-range parameters at C11 ABI boundary */
    assert(!rhifill_core_action_spawn_first_slot(&st, &a.cols, cap, 0u, 16u, 1280u, 800u)); /* tab > 15 */
    assert(!rhifill_core_action_spawn_first_slot(&st, &a.cols, cap, 0u, 0u, 32u, 800u));    /* width < 64 */
    assert(!rhifill_core_action_spawn_first_slot(&st, &a.cols, cap, 0u, 0u, 1280u, 32u));   /* height < 48 */
    assert(!rhifill_core_action_persist_session(&st, &a.cols, cap));

    /* Bootstrap Tab 0 on Leaf 0 with 1280x800 viewport (1,024,000 px^2) */
    assert(rhifill_core_action_spawn_first_slot(&st, &a.cols, cap, 0u, 0u, 1280u, 800u));
    assert_runtime_invariants(&st, &a);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 2. Build 4-pane nested 2D tree: Left (Leaf 0) | (Top-Right (Leaf 1) / (Bottom-Center (Leaf 3) | Bottom-Right (Leaf 5))) */
    /* 2a. Horizontal root split: Leaf 0 -> SplitH(2)[Leaf 0, Leaf 1] */
    assert(!rhifill_core_action_split_pane_horizontal(&st, &a.cols, cap, 0u, 1u, 2u, 0u, 10u)); /* ratio < 38 rejected */
    assert(rhifill_core_action_split_pane_horizontal(&st, &a.cols, cap, 0u, 1u, 2u, 0u, 128u));
    assert_runtime_invariants(&st, &a);
    assert(a.pane_width_px[0] == 638u && a.pane_width_px[1] == 638u);
    assert(a.pane_height_px[0] == 800u && a.pane_height_px[1] == 800u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 2b. Vertical nested split on right half: Leaf 1 (parent=2) -> SplitV(4)[Leaf 1, Leaf 3] */
    assert(rhifill_core_action_split_pane_vertical(&st, &a.cols, cap, 1u, 3u, 4u, 2u, 128u));
    pull_up_all_mins_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert(a.pane_height_px[1] == 398u && a.pane_height_px[3] == 398u);
    assert(a.min_w_px[2] == 132u && a.min_h_px[2] == 100u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 2c. Horizontal nested split on bottom-right: Leaf 3 (parent=4) -> SplitH(6)[Leaf 3, Leaf 5] */
    assert(rhifill_core_action_split_pane_horizontal(&st, &a.cols, cap, 3u, 5u, 6u, 4u, 128u));
    pull_up_all_mins_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    /* Verify bottom-up subtree minimums propagated across 2D axes:
     * SplitH(6) needs min_w=132, min_h=48 -> SplitV(4) needs min_w=max(64,132)=132, min_h=48+48+4=100
     * -> Root SplitH(2) needs min_w = 64 + 132 + 4 = 200px, min_h = max(48, 100) = 100px! */
    assert(a.min_w_px[6] == 132u && a.min_h_px[6] == 48u);
    assert(a.min_w_px[4] == 132u && a.min_h_px[4] == 100u);
    assert(a.min_w_px[2] == 200u && a.min_h_px[2] == 100u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 3. Extreme Out-of-Bounds 2D Divider Drag Minimum-Size & Pixel-Conservation Stress Test */
    /* 3a. Drag root horizontal divider SplitH(2) all the way off the LEFT edge (cursor_x = 0):
     * Left Leaf 0 clamps at 64px; Right subtree SplitV(4) expands to 1212px! */
    assert(rhifill_core_action_drag_divider_horizontal(&st, &a.cols, cap, 2u, 0u));
    cascade_sync_all_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert(a.pane_width_px[0] == 64u && a.pane_width_px[4] == 1212u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 3b. Drag root horizontal divider SplitH(2) all the way off the RIGHT edge (cursor_x = 16384):
     * Right subtree SplitV(4) clamps at its SUBTREE minimum 132px (NOT 64px!), so nested grandchildren
     * Leaf 3 and Leaf 5 inside SplitH(6) stay at 64px + 4px + 64px = 132px (never crushed below 64px!) */
    assert(rhifill_core_action_drag_divider_horizontal(&st, &a.cols, cap, 2u, 16384u));
    cascade_sync_all_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert(a.pane_width_px[0] == 1144u && a.pane_width_px[4] == 132u);
    assert(a.pane_width_px[3] == 64u   && a.pane_width_px[5] == 64u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 3c. Drag vertical divider SplitV(4) off TOP (0) and BOTTOM (16384) edges -> clamps cleanly at 48px! */
    assert(rhifill_core_action_drag_divider_vertical(&st, &a.cols, cap, 4u, 0u));
    cascade_sync_all_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert(a.pane_height_px[1] == 48u && a.pane_height_px[6] == 748u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    assert(rhifill_core_action_drag_divider_vertical(&st, &a.cols, cap, 4u, 16384u));
    cascade_sync_all_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert(a.pane_height_px[1] == 748u && a.pane_height_px[6] == 48u);
    assert(a.pane_height_px[3] == 48u  && a.pane_height_px[5] == 48u);
    assert_tab0_2d_area_conservation(&st, &a, 1280ull * 800ull);

    /* 3d. Drag back to balanced working layout & resize root window to 1920x1080 (2,073,600 px^2) */
    assert(rhifill_core_action_drag_divider_horizontal(&st, &a.cols, cap, 2u, 520u));
    assert(rhifill_core_action_drag_divider_vertical(&st, &a.cols, cap, 4u, 360u));
    cascade_sync_all_2d(&st, &a);
    assert(rhifill_core_action_resize_root_2d(&st, &a.cols, cap, 2u, 1920u, 1080u));
    cascade_sync_all_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert_tab0_2d_area_conservation(&st, &a, 1920ull * 1080ull);

    /*
     * 3e. 2D Coordinate-Adjacency Directional Focus Navigation (`focus_direction_2d`):
     *     Layout on Tab 0 (1920x1080):
     *       - Left tall pane:    Leaf 0 (`x=0..520,   y=0..1080`)
     *       - Top-Right pane:    Leaf 1 (`x=524..1920, y=0..360`)   <-- shorter than Leaf 0!
     *       - Bottom-Center:     Leaf 3 (`x=524..1220, y=364..1080`)
     *       - Bottom-Right:      Leaf 5 (`x=1224..1920, y=364..1080`)
     */
    /* Reject invalid dir (>3), self-transition, internal split nodes (2, 4, 6), and diagonal jumps */
    assert(rhifill_core_action_focus_slot(&st, &a.cols, cap, 0u));
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, 4u, 1u));            /* dir > 3 rejected */
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, RHI_DIR_RIGHT, 0u)); /* self rejected */
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, RHI_DIR_RIGHT, 4u)); /* internal SPLIT_V rejected */
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, RHI_DIR_RIGHT, 5u)); /* non-touching Leaf 5 rejected */

    /* Outer-edge boundary no-ops: NO phantom sideways Up jump from tall Leaf 0 (`y=0..1080`) to shorter Leaf 1 (`y=0..360`)! */
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_LEFT));
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_UP));
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_DOWN));
    assert(st.focused_slot == 0u);

    /* Perpendicular focus-anchor memory across 2D splits:
     * Start at Bottom-Center (Leaf 3) -> Left into tall Leaf 0 (preserves `focus_anchor_y` in bottom half)
     * -> Right returns directly to Bottom-Center (Leaf 3), NOT Top-Right (Leaf 1)! */
    assert(rhifill_core_action_focus_slot(&st, &a.cols, cap, 3u));
    const uint32_t saved_ay = st.focus_anchor_y;
    assert(saved_ay >= 364u && saved_ay < 1080u);
    assert(rhifill_core_action_mouse_press_focused(&st, &a.cols, cap));
    assert(st.mouse_grab_active == 1u);

    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_LEFT));
    assert_runtime_invariants(&st, &a);
    assert(st.focused_slot == 0u && st.focus_anchor_y == saved_ay);
    assert(st.mouse_grab_active == 0u && (a.slot_flags[3] & RHI_FLAG_MOUSE_DOWN) == 0u);

    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_RIGHT));
    assert_runtime_invariants(&st, &a);
    assert(st.focused_slot == 3u && st.focus_anchor_y == saved_ay);

    /* Move Right -> Bottom-Right (Leaf 5) -> Up into wide Top-Right (Leaf 1, preserves `focus_anchor_x` in right column)
     * -> verify outer Top/Right boundaries -> Down returns directly to Bottom-Right (Leaf 5)! */
    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_RIGHT));
    assert(st.focused_slot == 5u);
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_RIGHT));
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_DOWN));
    const uint32_t saved_ax = st.focus_anchor_x;
    assert(saved_ax >= 1224u && saved_ax < 1920u);

    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_UP));
    assert_runtime_invariants(&st, &a);
    assert(st.focused_slot == 1u && st.focus_anchor_x == saved_ax);
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_UP));
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_RIGHT));

    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_DOWN));
    assert_runtime_invariants(&st, &a);
    assert(st.focused_slot == 5u && st.focus_anchor_x == saved_ax);

    /* 4. Open Tab 2 on Slot 7, test Mouse Grab Hygiene (95dc308) & Agent FSM (d29c6b7) & Session Freeze (f952019) */
    assert(rhifill_core_action_spawn_tab_slot(&st, &a.cols, cap, 7u, 2u, 1920u, 1080u));
    assert_runtime_invariants(&st, &a);
    assert(st.live_slots == 5u && st.focused_slot == 7u && st.active_tab == 2u);

    /* Cross-tab isolation: Tab 2 (Slot 7) cannot directionally jump into Tab 0 leaves! */
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, RHI_DIR_LEFT, 0u));
    assert(!rhifill_core_action_focus_direction_2d(&st, &a.cols, cap, RHI_DIR_RIGHT, 1u));
    assert(!demo_focus_direction_2d(&st, &a, RHI_DIR_LEFT));

    assert(rhifill_core_action_mouse_press_focused(&st, &a.cols, cap));
    assert(st.mouse_grab_active == 1u && (a.slot_flags[7] & RHI_FLAG_MOUSE_DOWN) != 0u);
    assert(rhifill_core_action_focus_slot(&st, &a.cols, cap, 1u));
    assert(st.mouse_grab_active == 0u && (a.slot_flags[7] & RHI_FLAG_MOUSE_DOWN) == 0u);
    assert_runtime_invariants(&st, &a);

    /* Sustained AI agent work -> waiting -> modal -> exit auto-dismiss */
    assert(rhifill_core_action_agent_step(&st, &a.cols, cap, 1u, 1u, 1200u, 100u));
    assert(a.agent_state[1] == RHI_AGENT_NONE && st.last_alert == RHI_ALERT_NONE);
    assert(rhifill_core_action_agent_step(&st, &a.cols, cap, 1u, 1u, 4500u, 80u));
    assert(a.agent_state[1] == RHI_AGENT_RUNNING);
    assert(!rhifill_core_action_close_split_leaf_2d(&st, &a.cols, cap, 1u, 4u, 6u, 2u, 0u)); /* busy agent blocked! */
    assert(rhifill_core_action_agent_step(&st, &a.cols, cap, 1u, 1u, 4500u, 1800u));
    assert(a.agent_state[1] == RHI_AGENT_WAITING && st.last_alert == RHI_ALERT_WAITING);
    assert(rhifill_core_action_request_close_busy_slot(&st, &a.cols, cap, 1u));
    assert(st.confirm_mode == 1u && st.confirm_slot == 1u);

    float reduced_spans[128];
    ErmineaDispatchStats kstats;
    assert(rhifill_core_dispatch(rt, &a.cols, cap, false, ERMINEA_BACKEND_CPU, reduced_spans, &kstats) == 0);
    assert((a.slot_flags[1] & RHI_FLAG_DIRTY) != 0u);

    assert(rhifill_core_action_agent_step(&st, &a.cols, cap, 1u, 0u, 4500u, 2000u));
    assert(a.agent_state[1] == RHI_AGENT_DONE && st.confirm_mode == 0u);
    /* Focus Leaf 3 first, then navigate Up via `focus_direction_2d` into Leaf 1 -> auto-clears AGENT_DONE! */
    assert(rhifill_core_action_focus_slot(&st, &a.cols, cap, 3u));
    assert(a.agent_state[1] == RHI_AGENT_DONE);
    assert(demo_focus_direction_2d(&st, &a, RHI_DIR_UP));
    assert(st.focused_slot == 1u && a.agent_state[1] == RHI_AGENT_NONE);

    /* Persist 5-pane session, collapse 2D split tree + standalone tab down to Leaf 0, and reap */
    assert(rhifill_core_action_persist_session(&st, &a.cols, cap));
    assert(st.session_saved_slots == 5u);

    assert(rhifill_core_action_close_nonlast_idle_slot(&st, &a.cols, cap, 7u, 1u));
    /* Close Leaf 1 inside SplitV(4) -> promotes nested SplitH(6) in-place into SplitH(2)! */
    assert(rhifill_core_action_close_split_leaf_2d(&st, &a.cols, cap, 1u, 4u, 6u, 2u, 3u));
    cascade_sync_all_2d(&st, &a);
    pull_up_all_mins_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert_tab0_2d_area_conservation(&st, &a, 1920ull * 1080ull);

    /* Busy AI agent on Leaf 5 inside SplitH(6): block unconfirmed close -> cancel -> confirm_close_split_leaf_2d! */
    assert(rhifill_core_action_agent_step(&st, &a.cols, cap, 5u, 1u, 4200u, 40u));
    assert(a.agent_state[5] == RHI_AGENT_RUNNING);
    assert(!rhifill_core_action_close_split_leaf_2d(&st, &a.cols, cap, 5u, 6u, 3u, 2u, 3u));
    assert(rhifill_core_action_request_close_busy_slot(&st, &a.cols, cap, 5u));
    assert(st.confirm_mode == 1u && st.confirm_slot == 5u);
    assert(rhifill_core_action_cancel_close_confirm(&st, &a.cols, cap));
    assert(st.confirm_mode == 0u && a.node_kind[5] == RHI_NODE_LEAF);
    assert(rhifill_core_action_request_close_busy_slot(&st, &a.cols, cap, 5u));
    assert(rhifill_core_action_confirm_close_split_leaf_2d(&st, &a.cols, cap, 6u, 3u, 2u, 3u));
    assert(st.confirm_mode == 0u && a.node_kind[5] == RHI_NODE_FREE);
    pull_up_all_mins_2d(&st, &a);
    assert_runtime_invariants(&st, &a);
    assert_tab0_2d_area_conservation(&st, &a, 1920ull * 1080ull);

    /* Close Leaf 3 inside root SplitH(2) -> promotes Leaf 0 back to 1920x1080 standalone root! */
    assert(rhifill_core_action_close_split_leaf_2d(&st, &a.cols, cap, 3u, 2u, 0u, 2u, 0u));
    assert_runtime_invariants(&st, &a);
    assert(a.parent_node[0] == 0xFFFFFFFFu && a.pane_width_px[0] == 1920u && a.pane_height_px[0] == 1080u);
    assert_tab0_2d_area_conservation(&st, &a, 1920ull * 1080ull);

    /* Reap final Leaf 0 -> freezes saved 5-pane session (`f952019`) */
    assert(rhifill_core_action_reap_last_slot(&st, &a.cols, cap, 0u));
    assert_runtime_invariants(&st, &a);
    assert(st.live_slots == 0u && st.session_freeze == 1u && st.session_saved_slots == 5u);
    assert(!rhifill_core_action_persist_session(&st, &a.cols, cap));

    /* Benchmark 1,000,000 proved 2D divider-drag actions in C11 */
    assert(rhifill_core_action_spawn_first_slot(&st, &a.cols, cap, 0u, 0u, 1920u, 1080u));
    assert(rhifill_core_action_split_pane_horizontal(&st, &a.cols, cap, 0u, 1u, 2u, 0u, 128u));
    const uint64_t t0 = monotonic_ns();
    for (uint32_t iter = 0; iter < 500000u; ++iter) {
        uint32_t cx = (iter * 29u) & 2047u;
        bool ok1 = rhifill_core_action_drag_divider_horizontal(&st, &a.cols, cap, 2u, cx);
        bool ok2 = rhifill_core_action_toggle_pin_focused(&st, &a.cols, cap);
        assert(ok1 && ok2);
    }
    const uint64_t dt_ns = monotonic_ns() - t0;

    printf("[Rhifill 2D Tree & P0 Suite] 2D H/V conservation, min-size clamp, 4-way 2D focus nav & 4 P0 classes VERIFIED\n");
    printf("[Rhifill O(1) ABI] 1,000,000 proved C11 actions (incl. 500k 2D divider drags) in %.2f ms (%.2f ns/action)\n",
           (double)dt_ns / 1.0e6,
           (double)dt_ns / 1.0e6);

    arena_free(&a);
}

static void fill_stress_arena(ArenaBuffers *a) {
    for (size_t i = 0; i < a->cap; ++i) {
        const bool used = (i % 5u) != 0u;
        const uint32_t ag = used ? (uint32_t)(i & 3u) : 0u;
        a->slot_flags[i]     = used ? (RHI_FLAG_USED | RHI_FLAG_DIRTY | ((ag == 1u || ag == 2u) ? RHI_FLAG_HAS_AGENT : 0u)) : 0u;
        a->agent_state[i]    = ag;
        a->pane_width_px[i]  = used ? (uint32_t)(320u + (i * 37u) % 960u) : 0u;
        a->pane_height_px[i] = used ? (uint32_t)(200u + (i * 23u) % 600u) : 0u;
        a->pulse_alpha[i]    = used ? (float)(20u + (i * 19u) % 160u) : 0.0f;
        a->tab_id[i]         = (uint32_t)(i & 15u);
        a->busy_ms[i]        = used ? 4000u : 0u;
        a->idle_ms[i]        = (ag == 2u) ? 2000u : 100u;
        a->node_kind[i]      = used ? RHI_NODE_LEAF : RHI_NODE_FREE;
    }
}

int main(void) {
    ErmineaRuntime rt;
    int rc = rhifill_core_init_static(&rt);
    assert(rc == 0);

    printf("[C11 Host] rhifill_core initialized | GPU ready=%d device=\"%s\" (hot_cols=%u/18, VRAM break-even=%zu)\n",
           rt.gpu_ready ? 1 : 0,
           rt.gpu_ready ? rt.gpu_device_name : "none",
           rt.spec.num_hot_columns,
           rt.spec.vram_break_even_capacity);

    run_2d_split_tree_and_p0_suite(&rt);

    const size_t caps[3] = { 64u, 4096u, 16384u };
    for (int ci = 0; ci < 3; ++ci) {
        const size_t n = caps[ci];
        ArenaBuffers a_auto = arena_alloc_zeroed(n);
        ArenaBuffers a_cpu  = arena_alloc_zeroed(n);
        float out_auto[128];
        float out_cpu[128];
        ErmineaDispatchStats st_auto, st_cpu;

        fill_stress_arena(&a_auto);
        rc = rhifill_core_dispatch(&rt, &a_auto.cols, n, true, ERMINEA_BACKEND_AUTO, out_auto, &st_auto);
        assert(rc == 0);

        fill_stress_arena(&a_auto);
        rc = rhifill_core_dispatch(&rt, &a_auto.cols, n, true, ERMINEA_BACKEND_AUTO, out_auto, &st_auto);
        assert(rc == 0);

        fill_stress_arena(&a_cpu);
        rc = rhifill_core_dispatch(&rt, &a_cpu.cols, n, false, ERMINEA_BACKEND_CPU, out_cpu, &st_cpu);
        assert(rc == 0);

        double max_alpha_diff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            assert(a_auto.slot_flags[i] == a_cpu.slot_flags[i]);
            double ad = fabs((double)a_auto.pulse_alpha[i] - (double)a_cpu.pulse_alpha[i]);
            if (ad > max_alpha_diff) max_alpha_diff = ad;
        }
        assert(max_alpha_diff < 1.0e-3);

        printf("  [Kernel N=%5zu] backend=%-3s | span_sum=%.1f | %.2f ns/step | flags=bit-exact | alpha_diff=%.2e\n",
               n,
               st_auto.executed_backend == ERMINEA_BACKEND_GPU ? "GPU" : "CPU",
               out_auto[0],
               st_auto.effective_ns_per_step,
               max_alpha_diff);

        arena_free(&a_auto);
        arena_free(&a_cpu);
    }

    erminea_rt_destroy(&rt);
    return 0;
}
