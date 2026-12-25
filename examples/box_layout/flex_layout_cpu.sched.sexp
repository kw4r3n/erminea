;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: cpu_llvm | 4095.50 ns/step (1.00x vs untiled) | 59.01 GFLOPS | max_err=0.000e0

(schedule ui_flex_box_layout_cpu_l16_t16_chebyshev_deg7_fma
  (binds_spec ui_flex_box_layout)

  (layout Boxes
    (hot
      (aosoa (lanes 16) (align 64))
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
    (target cpu "+avx512f,+fma")
    (tile_steps 16)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
