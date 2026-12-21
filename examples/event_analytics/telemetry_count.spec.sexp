;; Erminea Priority-3 Executable Specification: Bit-Exact Event Breach Counter (`reduce count`)
;; Demonstrates `(equivalence (exact_bits))` verified by Bitwuzla `QF_BVFP` across compound
;; `u32` bitwise + `i32` status + `f32` tail-latency predicates and exact 32-bit streak updates.

(spec event_telemetry_count
  (table Streams
    (key stream_id OpaqueSymbol)
    (capacity 4096)
    (col flags        u32 (range 0 15))
    (col status       i32 (range 200 599))
    (col streak       u32 (range 0 100000))
    (col latency_ms   f32 (range 0.5 1200.0))
    (col route_symbol OpaqueSymbol))

  (kernel count_prod_incidents
    (table Streams)
    (equivalence (exact_bits))
    (reduce count
      (where
        (and (= (& flags 0x05) 5)
             (or (>= status 500) (> latency_ms 850.0)))
        1.0))
    (update streak
      (if (and (= (& flags 0x05) 5) (>= status 500))
        (+ streak 1)
        0))))
