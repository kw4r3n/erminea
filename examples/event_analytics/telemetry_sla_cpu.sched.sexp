;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: cpu_llvm | 903.99 ns/step (2.60x vs untiled) | 95.15 GFLOPS | max_err=3.662e-4

(schedule event_telemetry_sla_cpu_l16_t64_chebyshev_deg7_fma
  (binds_spec event_telemetry_sla)

  (layout Streams
    (hot  (aosoa (lanes 16) (align 64)) (cols flags status streak latency_ms latency_ewma))
    (cold (soa (align 64)) (cols route_symbol)))

  (kernel_schedule step_sla_window
    (target cpu "+avx512f,+fma")
    (tile_steps 64)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
