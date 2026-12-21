;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: cpu_llvm | 94.95 ns/step (28.57x vs untiled) | 603.92 GFLOPS | max_err=0.000e0

(schedule event_telemetry_count_cpu_l16_t128_chebyshev_deg7_fma
  (binds_spec event_telemetry_count)

  (layout Streams
    (hot  (aosoa (lanes 16) (align 64)) (cols flags status streak latency_ms))
    (cold (soa (align 64)) (cols route_symbol)))

  (kernel_schedule count_prod_incidents
    (target cpu "+avx512f,+fma")
    (tile_steps 128)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
