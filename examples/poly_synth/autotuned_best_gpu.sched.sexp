;; Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)
;; Target: gpu_vulkan (NVIDIA GeForce RTX 3080 Ti, DEVICE_LOCAL_VRAM) | 35.57 ns/step (49.68x vs untiled) | 1050.69 GFLOPS | max_err=2.993e-3

(schedule poly_synth_gpu_wg32_t128_vram_sram_tree_chebyshev_deg5_fma
  (binds_spec poly_synth)

  (layout Voices
    (hot  (gpu_tiled (workgroup 32) (tile_items 32)) (cols phase phase_inc env decay))
    (cold (soa (align 64)) (cols note stage started_at)))

  (kernel_schedule render_step
    (target gpu "spirv1.6-vulkan1.3")
    (tile_steps 128)
    (stage_workgroup_shared true)
    (gpu_tree_reduce true)
    (device_local_vram true)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg5_fma)))
