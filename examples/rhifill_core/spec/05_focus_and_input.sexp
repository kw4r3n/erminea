;; 05_focus_and_input.sexp: Direct & 4-Way 2D Adjacency Focus Navigation, Mouse Grab Hygiene & Pane Pinning

;; 11. Switches focus to `target` (syncing active_tab, releasing mouse grab on old focus, and acknowledging AGENT_DONE)
(action focus_slot
  (table PaneSlots)
  (params (target u32))
  (requires
    (and
      (= has_focus 1)
      (< target node_watermark)
      (= (at node_kind target) 1)
      (= (& (at slot_flags target) 0x01) 1)))
  (set_col slot_flags focused_slot (& (at slot_flags focused_slot) 0x0F))
  (set_col agent_state target (if (= (at agent_state target) 3) 0 (at agent_state target)))
  (set_col pulse_alpha target 28.0)
  (set_state focused_slot target)
  (set_state focus_anchor_x
    (min 16384 (+ (at pane_x_px target) (>> (at pane_width_px target) 1))))
  (set_state focus_anchor_y
    (min 16384 (+ (at pane_y_px target) (>> (at pane_height_px target) 1))))
  (set_state active_tab (at tab_id target))
  (set_state mouse_grab_active 0)
  (ensures
    (and
      (= focused_slot target)
      (= active_tab (at tab_id target))
      (= mouse_grab_active 0)
      (= (& (at slot_flags (old focused_slot)) 0x10) 0)
      (=> (= (old (at agent_state target)) 3) (= (at agent_state target) 0)))))

;; 11b. 2D Coordinate-Adjacency Directional Focus Navigation (`0=Left, 1=Right, 2=Up, 3=Down`):
;;      Proves across all capacities N > 0 that directional navigation:
;;        - Always transitions to a distinct (`target != old focused_slot`) live leaf (`node_kind == 1`,
;;          `LEAF_USED == 1`) on `active_tab` satisfying `64x48` minimum dimensions
;;        - Requires exact `4px` divider adjacency along the primary axis + strict interval overlap along
;;          the orthogonal axis (eliminating phantom sideways/vertical jumps at outer window edges)
;;        - Releases any active mouse grab on old focus (`95dc308`), auto-clears `AGENT_DONE`,
;;          and updates the moved axis's focus anchor while preserving the perpendicular axis's anchor
(action focus_direction_2d
  (table PaneSlots)
  (params (dir u32 (range 0 3)) (target u32))
  (requires
    (and
      (= has_focus 1)
      (= confirm_mode 0)
      (< target node_watermark)
      (= (at node_kind target) 1)
      (= (& (at slot_flags target) 0x01) 1)
      (= (at tab_id target) active_tab)
      (>= (at pane_width_px focused_slot) 64)
      (>= (at pane_height_px focused_slot) 48)
      (<= (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot)) 16384)
      (<= (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot)) 16384)
      (>= (at pane_width_px target) 64)
      (>= (at pane_height_px target) 48)
      (<= (+ (at pane_x_px target) (at pane_width_px target)) 16384)
      (<= (+ (at pane_y_px target) (at pane_height_px target)) 16384)
      (if
        (= dir 0)
        (and
          (=
            (+ (+ (at pane_x_px target) (at pane_width_px target)) 4)
            (at pane_x_px focused_slot))
          (< (at pane_y_px focused_slot) (+ (at pane_y_px target) (at pane_height_px target)))
          (<
            (at pane_y_px target)
            (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot))))
        (if
          (= dir 1)
          (and
            (=
              (+ (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot)) 4)
              (at pane_x_px target))
            (< (at pane_y_px focused_slot) (+ (at pane_y_px target) (at pane_height_px target)))
            (<
              (at pane_y_px target)
              (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot))))
          (if
            (= dir 2)
            (and
              (=
                (+ (+ (at pane_y_px target) (at pane_height_px target)) 4)
                (at pane_y_px focused_slot))
              (<
                (at pane_x_px focused_slot)
                (+ (at pane_x_px target) (at pane_width_px target)))
              (<
                (at pane_x_px target)
                (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot))))
            (and
              (=
                (+ (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot)) 4)
                (at pane_y_px target))
              (<
                (at pane_x_px focused_slot)
                (+ (at pane_x_px target) (at pane_width_px target)))
              (<
                (at pane_x_px target)
                (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot)))))))))
  (set_col slot_flags focused_slot (| (& (at slot_flags focused_slot) 0x0F) 0x04))
  (set_col slot_flags target (| (& (at slot_flags target) 0x0F) 0x04))
  (set_col agent_state target (if (= (at agent_state target) 3) 0 (at agent_state target)))
  (set_col pulse_alpha target 28.0)
  (set_state focused_slot target)
  (set_state active_tab (at tab_id target))
  (set_state mouse_grab_active 0)
  (set_state focus_anchor_x
    (if
      (or (= dir 0) (= dir 1))
      (+ (at pane_x_px target) (>> (at pane_width_px target) 1))
      focus_anchor_x))
  (set_state focus_anchor_y
    (if
      (or (= dir 2) (= dir 3))
      (+ (at pane_y_px target) (>> (at pane_height_px target) 1))
      focus_anchor_y))
  (ensures
    (and
      (= has_focus 1)
      (= focused_slot target)
      (< focused_slot node_watermark)
      (< focused_slot capacity)
      (= (at node_kind focused_slot) 1)
      (= (& (at slot_flags focused_slot) 0x01) 1)
      (= (at tab_id focused_slot) active_tab)
      (= active_tab (old active_tab))
      (>= (at pane_width_px focused_slot) 64)
      (>= (at pane_height_px focused_slot) 48)
      (!= focused_slot (old focused_slot))
      (= mouse_grab_active 0)
      (= (& (at slot_flags (old focused_slot)) 0x10) 0)
      (= (& (at slot_flags focused_slot) 0x10) 0)
      (=> (= (old (at agent_state target)) 3) (= (at agent_state focused_slot) 0))
      (=>
        (= dir 0)
        (and
          (>= (old (at pane_x_px focused_slot)) 68)
          (< (at pane_x_px focused_slot) (old (at pane_x_px focused_slot)))
          (= focus_anchor_y (old focus_anchor_y))
          (>= focus_anchor_x (at pane_x_px focused_slot))
          (< focus_anchor_x (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot)))))
      (=>
        (= dir 1)
        (and
          (> (at pane_x_px focused_slot) (old (at pane_x_px focused_slot)))
          (= focus_anchor_y (old focus_anchor_y))
          (>= focus_anchor_x (at pane_x_px focused_slot))
          (< focus_anchor_x (+ (at pane_x_px focused_slot) (at pane_width_px focused_slot)))))
      (=>
        (= dir 2)
        (and
          (>= (old (at pane_y_px focused_slot)) 52)
          (< (at pane_y_px focused_slot) (old (at pane_y_px focused_slot)))
          (= focus_anchor_x (old focus_anchor_x))
          (>= focus_anchor_y (at pane_y_px focused_slot))
          (< focus_anchor_y (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot)))))
      (=>
        (= dir 3)
        (and
          (> (at pane_y_px focused_slot) (old (at pane_y_px focused_slot)))
          (= focus_anchor_x (old focus_anchor_x))
          (>= focus_anchor_y (at pane_y_px focused_slot))
          (< focus_anchor_y (+ (at pane_y_px focused_slot) (at pane_height_px focused_slot)))))
      (= live_slots (old live_slots))
      (= node_watermark (old node_watermark))
      (= (at node_kind k) (old (at node_kind k)))
      (= (at pane_x_px k) (old (at pane_x_px k)))
      (= (at pane_y_px k) (old (at pane_y_px k)))
      (= (at pane_width_px k) (old (at pane_width_px k)))
      (= (at pane_height_px k) (old (at pane_height_px k))))))

;; 12. Mouse press & release tracking on the currently focused pane (`95dc308`)
(action mouse_press_focused
  (table PaneSlots)
  (requires (= has_focus 1))
  (set_col slot_flags focused_slot (| (at slot_flags focused_slot) 0x10))
  (set_state mouse_grab_active 1)
  (ensures (and (= mouse_grab_active 1) (= (& (at slot_flags focused_slot) 0x10) 0x10))))

(action mouse_release_focused
  (table PaneSlots)
  (requires (= has_focus 1))
  (set_col slot_flags focused_slot (& (at slot_flags focused_slot) 0x0F))
  (set_state mouse_grab_active 0)
  (ensures (and (= mouse_grab_active 0) (= (& (at slot_flags focused_slot) 0x10) 0))))

;; 13. Toggles pin protection (`0x08`) on the currently focused pane
(action toggle_pin_focused
  (table PaneSlots)
  (requires (= has_focus 1))
  (set_col slot_flags focused_slot (^ (at slot_flags focused_slot) 0x08))
  (ensures
    (and
      (!= (& (at slot_flags focused_slot) 0x08) (& (old (at slot_flags focused_slot)) 0x08))
      (= (& (at slot_flags focused_slot) 0x17) (& (old (at slot_flags focused_slot)) 0x17)))))
