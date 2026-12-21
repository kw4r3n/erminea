;; CPU 16-Lane Wide Vector Schedule IR (16-lane AoSoA x 64 steps)
;; Lowers to ZMM on AVX-512 targets or dual unrolled YMM FMA pipelines on Zen 3 AVX2.

(schedule poly_synth_cpu_avx512
  (binds_spec poly_synth)

  (layout Voices
    (hot  (aosoa (lanes 16) (align 64)) (cols phase phase_inc env decay))
    (cold (soa   (align 64))            (cols note stage started_at)))

  (kernel_schedule render_step
    (target cpu "+avx512f,+fma")
    (tile_steps 64)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
