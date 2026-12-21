;; 07_kernel_and_protocol.sexp: Data-Parallel SIMD/GPU Motion Kernel & Async Double-Buffered Session Save Protocol

;; Data-parallel SIMD / GPU kernel: decays reveal washes, sustains waiting-agent tab pulse,
;; updates DIRTY_CELLS (`0x04`) for idle frame coalescing (`6f59ee8`), and reduces live leaf 2D span sum
(kernel step_pane_motion_and_width
  (table PaneSlots)
  (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
  (reduce add
    (where (= (& slot_flags 0x01) 1)
      (to_f32 pane_width_px)))
  (update pulse_alpha
    (if (= (& slot_flags 0x01) 1)
      (if (= agent_state 2)
        (clamp (+ (* pulse_alpha 0.92) 14.4) 0.0 180.0)
        (clamp (* pulse_alpha 0.92) 0.0 255.0))
      0.0))
  (update slot_flags
    (if (> pulse_alpha 1.0)
      (| slot_flags 0x04)
      (& slot_flags 0x1B))))

;; Temporal async protocol: double-buffered PTY state & atomic `session.json` writer
(protocol AsyncPtySessionSave
  (slots 2)
  (max_epoch 2)
  (epoch_guard true)
  (never (and (= mixed_slot_epoch stale)
              (!= mixed_slot_epoch active_epoch))))

