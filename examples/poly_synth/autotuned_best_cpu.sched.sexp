;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: cpu_llvm | 216.96 ns/step (1.59x vs untiled) | 172.27 GFLOPS | max_err=4.620e-4

(schedule poly_synth_cpu_l8_t64_chebyshev_deg5_fma
  (binds_spec poly_synth)

  (layout Voices
    (hot  (aosoa (lanes 8) (align 64)) (cols phase phase_inc env decay))
    (cold (soa (align 64)) (cols note stage started_at)))

  (kernel_schedule render_step
    (target cpu "+avx2,+fma")
    (tile_steps 64)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg5_fma)))
