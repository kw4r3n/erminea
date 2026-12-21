;; Erminea Priority-3 Executable Specification: 2D UI Flex/Box Constraint Layout Engine
;; Demonstrates:
;;   1) Data-parallel `kernel` (`u32` visibility/hitbox bitmasks, `clamp` width relaxation,
;;      conditional `(where ...)` hit-target `min` monoid reduction, aspect-coupled updates)
;;   2) Discrete GUI event `state`, inductive `invariant`, and 2-state `action`s (`select_box`,
;;      `clear_selection`, `toggle_pin`, `delete_box`, `restore_box`) proved across ALL capacities
;;      `N > 0` via Bitwuzla `QF_ABVFP`
;;   3) Async CPU/GPU double-buffered epoch protocol (`AsyncLayoutFrame`)

(spec ui_flex_box_layout
  (table Boxes
    (key node_id OpaqueSymbol)
    (capacity 4096)
    ;; Bit 0 (1) = VISIBLE, Bit 1 (2) = PINNED, Bit 2 (4) = INTERACTIVE_HITBOX
    (col style_flags  u32 (range 0 15))
    (col min_w        f32 (range 24.0 120.0))
    (col max_w        f32 (range 160.0 640.0))
    (col flex_grow    f32 (range 0.0 3.0))
    (col parent_slack f32 (range -3.5 5.5))
    (col computed_w   f32 (range 0.0 640.0))
    (col computed_h   f32 (range 0.0 400.0))
    (col computed_x   f32 (range 0.0 2621440.0))
    (col visible_ids  u32 (range 0 4096))
    (col dom_tag      OpaqueSymbol))

  ;; Discrete UI selection state coupled to `Boxes`
  (state has_selection u32 (init 0) (range 0 1))
  (state selected_id   u32 (init 0))

  ;; Global inductive invariant: any active selection MUST point to an in-bounds VISIBLE box
  (invariant active_selection_always_visible
    (table Boxes)
    (=> (= has_selection 1)
        (and (< selected_id capacity)
             (= (& (at style_flags selected_id) 0x01) 1))))

  (action select_box
    (table Boxes)
    (params (target u32))
    (requires (and (< target capacity)
                   (= (& (at style_flags target) 0x01) 1)))
    (set_state has_selection 1)
    (set_state selected_id target)
    (ensures (and (= has_selection 1)
                  (= selected_id target)
                  (= (at style_flags k) (old (at style_flags k))))))

  (action clear_selection
    (table Boxes)
    (set_state has_selection 0)
    (ensures (and (= has_selection 0)
                  (= (at style_flags k) (old (at style_flags k))))))

  (action toggle_pin
    (table Boxes)
    (params (target u32))
    (requires (and (< target capacity)
                   (= (& (at style_flags target) 0x01) 1)))
    (set_col style_flags target (^ (at style_flags target) 0x02))
    (ensures (and (= (& (at style_flags target) 0x05) (& (old (at style_flags target)) 0x05))
                  (!= (& (at style_flags target) 0x02) (& (old (at style_flags target)) 0x02))
                  (=> (!= k target) (= (at style_flags k) (old (at style_flags k)))))))

  (action delete_box
    (table Boxes)
    (params (target u32))
    (requires (and (< target capacity)
                   (= (& (at style_flags target) 0x01) 1)
                   (= (& (at style_flags target) 0x02) 0)))
    (set_col style_flags target (& (at style_flags target) 0x0E))
    (set_col computed_w  target 0.0)
    (set_col computed_h  target 0.0)
    (set_state has_selection (if (and (= has_selection 1) (= selected_id target)) 0 has_selection))
    (ensures (and (= (& (at style_flags target) 0x01) 0)
                  (=> (and (= (old has_selection) 1) (= (old selected_id) target))
                      (= has_selection 0))
                  (=> (and (= (old has_selection) 1) (!= (old selected_id) target))
                      (and (= has_selection 1) (= selected_id (old selected_id))))
                  (=> (!= k target)
                      (and (= (at style_flags k) (old (at style_flags k)))
                           (= (at computed_w k)  (old (at computed_w k))))))))

  (action restore_box
    (table Boxes)
    (params (target u32))
    (requires (and (< target capacity)
                   (= (& (at style_flags target) 0x01) 0)))
    (set_col style_flags target (| (& (at style_flags target) 0x0A) 0x05))
    (set_col computed_w  target (at min_w target))
    (set_col computed_h  target (* (at min_w target) 0.625))
    (ensures (and (= (& (at style_flags target) 0x01) 1)
                  (=> (!= k target)
                      (and (= (at style_flags k) (old (at style_flags k)))
                           (= (at computed_w k)  (old (at computed_w k))))))))

  (kernel relax_flex_boxes
    (table Boxes)
    (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
    (reduce min
      (where (= (& style_flags 0x05) 5)
        (clamp (+ computed_w (* flex_grow parent_slack)) min_w max_w)))
    (update computed_w
      (if (= (& style_flags 0x01) 1)
        (clamp (+ computed_w (* flex_grow parent_slack)) min_w max_w)
        0.0))
    (update computed_h
      (if (= (& style_flags 0x01) 1)
        (* (clamp (+ computed_w (* flex_grow parent_slack)) min_w max_w) 0.625)
        0.0))
    (scan exclusive add computed_x
      (where (= (& style_flags 0x01) 1) computed_w))
    (compact visible_ids
      (= (& style_flags 0x01) 1)))

  (protocol AsyncLayoutFrame
    (slots 2)
    (max_epoch 2)
    (epoch_guard true)
    (never (and (= mixed_slot_epoch stale)
                (!= mixed_slot_epoch active_epoch)))))
