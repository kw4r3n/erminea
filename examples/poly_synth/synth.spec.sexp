;; Pure Human-Auditable Specification & Async GPU Protocol (Erminea Spec v0.2)
;; Zero physical memory layout, SIMD width, or GPU workgroup details appear here.

(spec poly_synth
  (table Voices
    (key id VoiceId)
    (capacity 256)
    (col phase      f32 (range 0.0 1.0))
    (col phase_inc  f32 (range 0.0005 0.04))
    (col env        f32 (range 0.0 1.0))
    (col decay      f32 (range 0.995 0.9999))
    (col note       u8)
    (col stage      Stage)
    (col started_at u64))

  (action note_on ((note u8) (freq_norm f32) (now u64))
    (ensures
      (and (= (col Voices target note) note)
           (= (col Voices target phase) 0.0)
           (= (col Voices target phase_inc) freq_norm)
           (= (col Voices target env) 1.0))))

  (kernel render_step
    (table Voices)
    (equivalence (max_abs_err 2.0e-4) (forbid_nan_inf true))
    (reduce add (* (sin_2pi phase) env))
    (update phase (fract_unit (+ phase phase_inc)))
    (update env (* env decay)))

  (protocol AsyncGpuConvolver
    (slots 2)
    (max_epoch 2)
    (epoch_guard true)
    (never (and (= mixed_slot_epoch stale)
                (!= mixed_slot_epoch active_epoch)))))
