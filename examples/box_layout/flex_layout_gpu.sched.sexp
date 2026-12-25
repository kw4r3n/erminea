;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: gpu_vulkan (NVIDIA GeForce RTX 3080 Ti, DEVICE_LOCAL_VRAM) | 28879.22 ns/step (4.03x vs untiled) | 8.37 GFLOPS | max_err=0.000e0

(schedule ui_flex_box_layout_gpu_wg256_t128_vram_sram_tree_chebyshev_deg7_fma
  (binds_spec ui_flex_box_layout)

  (layout Boxes
    (hot
      (gpu_tiled (workgroup 256) (tile_items 256))
      (cols style_flags
        min_w
        max_w
        flex_grow
        parent_slack
        computed_w
        computed_h
        computed_x
        visible_ids))
    (cold (soa (align 64)) (cols dom_tag)))

  (kernel_schedule relax_flex_boxes
    (target gpu "spirv1.6-vulkan1.3")
    (tile_steps 128)
    (stage_workgroup_shared true)
    (gpu_tree_reduce true)
    (device_local_vram true)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
