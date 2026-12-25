;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Hot/Cold 2D Split-Tree Layout: 4 hot GPU/SIMD cols (16B/slot) + 14 cold 2D tree/lifecycle cols

(schedule rhifill_core_cpu_l8_t16_chebyshev_deg7_fma
  (binds_spec rhifill_core)

  (layout PaneSlots
    (hot (aosoa (lanes 8) (align 64)) (cols slot_flags agent_state pane_width_px pulse_alpha))
    (cold
      (soa (align 64))
      (cols pane_height_px
        tab_id
        busy_ms
        idle_ms
        pane_x_px
        pane_y_px
        min_w_px
        min_h_px
        node_kind
        tree_sync
        parent_node
        child_first
        child_second
        split_ratio_q8
        pty_tag)))

  (kernel_schedule step_pane_motion_and_width
    (target cpu "+avx2,+fma")
    (tile_steps 16)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
