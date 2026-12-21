;; GPU Vulkan 1.3 SPIR-V Workgroup-SRAM-Tiled + Tree-Reduction + DEVICE_LOCAL VRAM Schedule IR
;; Stages hot columns into #spirv.storage_class<Workgroup> shared SRAM, reduces 64 voices per
;; workgroup via unrolled shared-SRAM parallel tree reduction, and runs inside pure GDDR6X VRAM.

(schedule poly_synth_gpu_vulkan
  (binds_spec poly_synth)

  (layout Voices
    (hot  (gpu_tiled (workgroup 64) (tile_items 64)) (cols phase phase_inc env decay))
    (cold (soa       (align 64))                     (cols note stage started_at)))

  (kernel_schedule render_step
    (target gpu "spirv1.6-vulkan1.3")
    (tile_steps 64)
    (stage_workgroup_shared true)
    (gpu_tree_reduce true)
    (device_local_vram true)
    (contract_fma true)
    (approx sin_2pi chebyshev_deg7_fma)))
