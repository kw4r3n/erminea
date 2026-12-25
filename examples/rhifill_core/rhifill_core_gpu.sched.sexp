;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Hot/Cold 2D Split-Tree Layout: 4 hot DEVICE_LOCAL VRAM cols (16B/slot) + 14 cold host cols (0B PCIe overhead)

(schedule rhifill_core_gpu_wg32_t128_vram_sram_tree_chebyshev_deg7_fma
  (binds_spec rhifill_core)

  (layout PaneSlots
    (hot
      (gpu_tiled (workgroup 32) (tile_items 32))
      (cols slot_flags agent_state pane_width_px pulse_alpha))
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
    (target gpu "spirv1.6-vulkan1.3")
    (tile_steps 128)
    (stage_workgroup_shared true)
    (gpu_tree_reduce true)
    (device_local_vram true)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
