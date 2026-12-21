;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: gpu_vulkan (NVIDIA GeForce RTX 3080 Ti, DEVICE_LOCAL_VRAM) | 22.76 ns/step (81.51x vs untiled) | 2519.51 GFLOPS | max_err=0.000e0

(schedule event_telemetry_count_gpu_wg32_t128_vram_sram_tree_chebyshev_deg7_fma
  (binds_spec event_telemetry_count)

  (layout Streams
    (hot  (gpu_tiled (workgroup 32) (tile_items 32)) (cols flags status streak latency_ms))
    (cold (soa (align 64)) (cols route_symbol)))

  (kernel_schedule count_prod_incidents
    (target gpu "spirv1.6-vulkan1.3")
    (tile_steps 128)
    (stage_workgroup_shared true)
    (gpu_tree_reduce true)
    (device_local_vram true)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
