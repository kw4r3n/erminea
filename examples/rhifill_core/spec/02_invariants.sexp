;; 02_invariants.sexp: Inductive Workspace, Busy-Agent Modal, Session Freeze & 2D Tree Conservation Invariants

;; Invariant 1: Focus exists iff >= 1 leaf is live, and always points to an initialized live leaf synced with active_tab
(invariant inv_focus_always_live_and_tab_synced
  (table PaneSlots)
  (and
    (<= node_watermark 64)
    (=> (= live_slots 0) (= node_watermark 0))
    (=>
      (>= live_slots 1)
      (and (= has_focus 1) (>= node_watermark 1) (<= node_watermark capacity)))
    (=>
      (= has_focus 1)
      (and
        (>= live_slots 1)
        (< focused_slot node_watermark)
        (< focused_slot capacity)
        (= (& (at slot_flags focused_slot) 0x01) 1)
        (= (at node_kind focused_slot) 1)
        (= (at tab_id focused_slot) active_tab)))))

;; Invariant 2: Close-confirmation modal only points to an active live leaf running/waiting on an AI agent
(invariant inv_confirm_modal_guards_live_busy_agent
  (table PaneSlots)
  (=>
    (= confirm_mode 1)
    (and
      (>= live_slots 1)
      (< confirm_slot node_watermark)
      (< confirm_slot capacity)
      (= (& (at slot_flags confirm_slot) 0x01) 1)
      (= (at node_kind confirm_slot) 1)
      (or (= (at agent_state confirm_slot) 1) (= (at agent_state confirm_slot) 2)))))

;; Invariant 3: Once a session is saved, draining to 0 panes freezes persistence and never clobbers saved count with 0
(invariant inv_session_protected_on_last_pane_exit
  (table PaneSlots)
  (and
    (=> (> session_epoch 0) (>= session_saved_slots 1))
    (=> (and (= live_slots 0) (> session_epoch 0)) (= session_freeze 1))))

;; Invariant 4: Active mouse button grab is strictly bound to the currently focused live leaf
(invariant inv_mouse_grab_bound_to_focused_live_slot
  (table PaneSlots)
  (=>
    (= mouse_grab_active 1)
    (and (= has_focus 1) (= (& (at slot_flags focused_slot) 0x10) 0x10))))

;; Invariant 5: 2D Minimum-Size & Bounding-Box Hygiene across every active leaf and split node (`64x48` floor)
(invariant inv_2d_min_size_and_node_kind_hygiene
  (table PaneSlots)
  (=>
    (< k node_watermark)
    (and
      (= (= (& (at slot_flags k) 0x01) 1) (= (at node_kind k) 1))
      (=> (= (at node_kind k) 0) (= (at slot_flags k) 0))
      (=>
        (!= (at node_kind k) 0)
        (and
          (>= (at min_w_px k) 64)
          (>= (at min_h_px k) 48)
          (>= (at pane_width_px k) (at min_w_px k))
          (>= (at pane_height_px k) (at min_h_px k))
          (<= (+ (at pane_x_px k) (at pane_width_px k)) 16384)
          (<= (+ (at pane_y_px k) (at pane_height_px k)) 16384)))
      (=> (= (at node_kind k) 1) (and (= (at min_w_px k) 64) (= (at min_h_px k) 48)))
      (=> (= (at node_kind k) 2) (>= (at min_w_px k) 132))
      (=> (= (at node_kind k) 3) (>= (at min_h_px k) 100)))))

;; Invariant 6: 2D Horizontal & Vertical Split-Tree Topology, Subtree Min-Size & Parent-Child Pixel Conservation
(invariant inv_2d_split_tree_parent_child_conservation
  (table PaneSlots)
  (=>
    (and (< k node_watermark) (or (= (at node_kind k) 2) (= (at node_kind k) 3)))
    (and
      ;; Bi-directional disjoint tree edge witnesses (enables quantifier-free EUF framing!)
      (< (at child_first k) node_watermark)
      (< (at child_second k) node_watermark)
      (!= (at child_first k) (at child_second k))
      (!= (at child_first k) k)
      (!= (at child_second k) k)
      (!= (at node_kind (at child_first k)) 0)
      (!= (at node_kind (at child_second k)) 0)
      (= (at parent_node (at child_first k)) k)
      (= (at parent_node (at child_second k)) k)

      ;; Bottom-up subtree minimum-size invariant when MIN_SYNCED (0x02) holds
      (=>
        (and (= (& (at tree_sync k) 0x02) 0x02) (= (at node_kind k) 2))
        (and
          (=
            (at min_w_px k)
            (+ (+ (at min_w_px (at child_first k)) (at min_w_px (at child_second k))) 4))
          (=
            (at min_h_px k)
            (max (at min_h_px (at child_first k)) (at min_h_px (at child_second k))))))
      (=>
        (and (= (& (at tree_sync k) 0x02) 0x02) (= (at node_kind k) 3))
        (and
          (=
            (at min_w_px k)
            (max (at min_w_px (at child_first k)) (at min_w_px (at child_second k))))
          (=
            (at min_h_px k)
            (+ (+ (at min_h_px (at child_first k)) (at min_h_px (at child_second k))) 4))))

      ;; Exact 2D Parent-Child Width, Height & Origin Conservation (4px divider) when LAYOUT_SYNCED (0x01) holds
      (=>
        (and (= (& (at tree_sync k) 0x01) 0x01) (= (at node_kind k) 2))
        (and
          (=
            (+
              (+ (at pane_width_px (at child_first k)) (at pane_width_px (at child_second k)))
              4)
            (at pane_width_px k))
          (= (at pane_height_px (at child_first k)) (at pane_height_px k))
          (= (at pane_height_px (at child_second k)) (at pane_height_px k))
          (= (at pane_x_px (at child_first k)) (at pane_x_px k))
          (=
            (at pane_x_px (at child_second k))
            (+ (+ (at pane_x_px k) (at pane_width_px (at child_first k))) 4))
          (= (at pane_y_px (at child_first k)) (at pane_y_px k))
          (= (at pane_y_px (at child_second k)) (at pane_y_px k))))
      (=>
        (and (= (& (at tree_sync k) 0x01) 0x01) (= (at node_kind k) 3))
        (and
          (=
            (+
              (+ (at pane_height_px (at child_first k)) (at pane_height_px (at child_second k)))
              4)
            (at pane_height_px k))
          (= (at pane_width_px (at child_first k)) (at pane_width_px k))
          (= (at pane_width_px (at child_second k)) (at pane_width_px k))
          (= (at pane_y_px (at child_first k)) (at pane_y_px k))
          (=
            (at pane_y_px (at child_second k))
            (+ (+ (at pane_y_px k) (at pane_height_px (at child_first k))) 4))
          (= (at pane_x_px (at child_first k)) (at pane_x_px k))
          (= (at pane_x_px (at child_second k)) (at pane_x_px k)))))))
