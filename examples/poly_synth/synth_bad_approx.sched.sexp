;; Intentionally Under-Accurate Schedule IR (Degree-3 sin_2pi approximation ~ 8.85e-3 err)
;; Demonstrates Bitwuzla QF_BVFP catching an IEEE-754 Float32 Spec violation (max_abs_err 2.0e-4)
;; with a concrete SAT counterexample BEFORE executing unsafe code on silicon.

(schedule poly_synth_bad_approx
  (binds_spec poly_synth)

  (layout Voices
    (hot  (aosoa (lanes 8) (align 64)) (cols phase phase_inc env decay))
    (cold (soa   (align 64))           (cols note stage started_at)))

  (kernel_schedule render_step
    (target cpu "+avx2,+fma")
    (tile_steps 16)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg3_fma)))
