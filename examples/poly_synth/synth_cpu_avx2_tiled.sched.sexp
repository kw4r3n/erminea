;; CPU AVX2 + FMA Register-Tiled Schedule IR (8-lane AoSoA x 64 steps in YMM registers)
;; Cuts L1D load/store traffic by 64x via scf.for iter_args register tiling.

(schedule poly_synth_cpu_avx2_tiled
  (binds_spec poly_synth)

  (layout Voices
    (hot  (aosoa (lanes 8) (align 64)) (cols phase phase_inc env decay))
    (cold (soa   (align 64))           (cols note stage started_at)))

  (kernel_schedule render_step
    (target cpu "+avx2,+fma")
    (tile_steps 64)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
