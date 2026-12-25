;; 06_agent_and_session.sexp: AI Agent Sustained-Work/Idle FSM, Busy-Close Modal, Force-Close & Session Freeze Guard

;; 14. AI coding-agent sustained-work (3000ms) & idle-wait (1500ms) state machine (`agent.ts`, `d29c6b7`)
(action agent_step
  (table PaneSlots)
  (params
    (slot u32)
    (is_agent_fg u32 (range 0 1))
    (new_busy_ms u32 (range 0 3600000))
    (new_idle_ms u32 (range 0 3600000)))
  (requires (and (< slot node_watermark) (= (at node_kind slot) 1)))
  (set_col slot_flags
    slot
    (if (= is_agent_fg 1) (| (at slot_flags slot) 0x02) (& (at slot_flags slot) 0x1D)))
  (set_col busy_ms slot new_busy_ms)
  (set_col idle_ms slot new_idle_ms)
  (set_col agent_state
    slot
    (if
      (= is_agent_fg 0)
      (if
        (and
          (!= (& (at slot_flags slot) 0x02) 0)
          (or (= (at agent_state slot) 1) (= (at agent_state slot) 2)))
        3
        (if (= (& (at slot_flags slot) 0x02) 0) 0 (at agent_state slot)))
      (if
        (< new_idle_ms 1500)
        (if (>= new_busy_ms 3000) 1 (at agent_state slot))
        (if
          (= (at agent_state slot) 1)
          (if (>= new_busy_ms 3000) 2 0)
          (if (= (at agent_state slot) 2) 2 0)))))
  (set_col pulse_alpha
    slot
    (if
      (and
        (= is_agent_fg 1)
        (= (at agent_state slot) 1)
        (>= new_idle_ms 1500)
        (>= new_busy_ms 3000))
      180.0
      (at pulse_alpha slot)))
  (set_state last_alert
    (if
      (= is_agent_fg 0)
      (if
        (and
          (!= (& (at slot_flags slot) 0x02) 0)
          (or (= (at agent_state slot) 1) (= (at agent_state slot) 2)))
        2
        0)
      (if (and (>= new_idle_ms 1500) (= (at agent_state slot) 1) (>= new_busy_ms 3000)) 1 0)))
  (set_state confirm_mode
    (if
      (and
        (= confirm_mode 1)
        (= confirm_slot slot)
        (or
          (= is_agent_fg 0)
          (and (>= new_idle_ms 1500) (< new_busy_ms 3000) (= (at agent_state slot) 1))))
      0
      confirm_mode))
  (ensures
    (and
      (=>
        (and (= (old (at agent_state slot)) 0) (< new_busy_ms 3000))
        (and (= (at agent_state slot) 0) (= last_alert 0)))
      (=>
        (and
          (= is_agent_fg 1)
          (= (old (at agent_state slot)) 1)
          (>= new_idle_ms 1500)
          (>= new_busy_ms 3000))
        (and (= (at agent_state slot) 2) (= last_alert 1)))
      (=>
        (and
          (= is_agent_fg 0)
          (!= (& (old (at slot_flags slot)) 0x02) 0)
          (or (= (old (at agent_state slot)) 1) (= (old (at agent_state slot)) 2)))
        (and (= (at agent_state slot) 3) (= last_alert 2))))))

;; 15. Close confirmation modal lifecycle for busy AI agent panes
(action request_close_busy_slot
  (table PaneSlots)
  (params (target u32))
  (requires
    (and
      (= has_focus 1)
      (< target node_watermark)
      (= (at node_kind target) 1)
      (= (& (at slot_flags target) 0x01) 1)
      (or (= (at agent_state target) 1) (= (at agent_state target) 2))))
  (set_state confirm_mode 1)
  (set_state confirm_slot target)
  (ensures (and (= confirm_mode 1) (= confirm_slot target))))

(action cancel_close_confirm
  (table PaneSlots)
  (set_state confirm_mode 0)
  (ensures (= confirm_mode 0)))

;; 16. Closes an unpinned idle/done standalone root tab leaf (`parent_node == 0xFFFFFFFF`) when >= 2 leaves exist
(action close_nonlast_idle_slot
  (table PaneSlots)
  (params (target u32) (next_focus u32))
  (requires
    (and
      (= has_focus 1)
      (>= live_slots 2)
      (< target node_watermark)
      (< next_focus node_watermark)
      (!= target next_focus)
      (= (at node_kind target) 1)
      (= (at parent_node target) 0xFFFFFFFF)
      (= (& (at slot_flags target) 0x08) 0)
      (!= (at agent_state target) 1)
      (!= (at agent_state target) 2)
      (= (at node_kind next_focus) 1)
      (= (& (at slot_flags next_focus) 0x01) 1)))
  (set_col slot_flags target 0)
  (set_col node_kind target 0)
  (set_col tree_sync target 0)
  (set_col agent_state target 0)
  (set_col pane_width_px target 0)
  (set_col pane_height_px target 0)
  (set_col pulse_alpha target 0.0)
  (set_state live_slots (- live_slots 1))
  (set_state focused_slot (if (= focused_slot target) next_focus focused_slot))
  (set_state focus_anchor_x
    (if
      (= focused_slot target)
      (min 16384 (+ (at pane_x_px next_focus) (>> (at pane_width_px next_focus) 1)))
      focus_anchor_x))
  (set_state focus_anchor_y
    (if
      (= focused_slot target)
      (min 16384 (+ (at pane_y_px next_focus) (>> (at pane_height_px next_focus) 1)))
      focus_anchor_y))
  (set_state active_tab (if (= focused_slot target) (at tab_id next_focus) active_tab))
  (set_state mouse_grab_active (if (= focused_slot target) 0 mouse_grab_active))
  (ensures
    (and
      (= (at node_kind target) 0)
      (= (& (at slot_flags target) 0x01) 0)
      (= live_slots (- (old live_slots) 1))
      (>= live_slots 1))))

;; 17. User-confirmed force-close of a busy standalone root tab leaf (`parent_node == 0xFFFFFFFF`)
(action confirm_close_nonlast_busy_slot
  (table PaneSlots)
  (params (next_focus u32))
  (requires
    (and
      (= has_focus 1)
      (= confirm_mode 1)
      (>= live_slots 2)
      (< next_focus node_watermark)
      (!= next_focus confirm_slot)
      (= (at parent_node confirm_slot) 0xFFFFFFFF)
      (= (at node_kind next_focus) 1)
      (= (& (at slot_flags next_focus) 0x01) 1)))
  (set_col slot_flags confirm_slot 0)
  (set_col node_kind confirm_slot 0)
  (set_col tree_sync confirm_slot 0)
  (set_col agent_state confirm_slot 0)
  (set_col pane_width_px confirm_slot 0)
  (set_col pane_height_px confirm_slot 0)
  (set_col pulse_alpha confirm_slot 0.0)
  (set_state live_slots (- live_slots 1))
  (set_state focused_slot (if (= focused_slot confirm_slot) next_focus focused_slot))
  (set_state focus_anchor_x
    (if
      (= focused_slot confirm_slot)
      (min 16384 (+ (at pane_x_px next_focus) (>> (at pane_width_px next_focus) 1)))
      focus_anchor_x))
  (set_state focus_anchor_y
    (if
      (= focused_slot confirm_slot)
      (min 16384 (+ (at pane_y_px next_focus) (>> (at pane_height_px next_focus) 1)))
      focus_anchor_y))
  (set_state active_tab (if (= focused_slot confirm_slot) (at tab_id next_focus) active_tab))
  (set_state mouse_grab_active (if (= focused_slot confirm_slot) 0 mouse_grab_active))
  (set_state confirm_mode 0)
  (ensures
    (and
      (= confirm_mode 0)
      (= (at node_kind (old confirm_slot)) 0)
      (= live_slots (- (old live_slots) 1)))))

;; 17b. User-confirmed force-close of a busy 2D split leaf (`parent_node != 0xFFFFFFFF`),
;;      promoting `sibling_node` to `split_node`'s exact 2D bounding box and clearing `confirm_mode`!
;;      When `split_node` is root (`parent_node == 0xFFFFFFFF`), pass `gp_node = split_node`.
(action confirm_close_split_leaf_2d
  (table PaneSlots)
  (params (split_node u32) (sibling_node u32) (gp_node u32) (next_focus u32))
  (requires
    (and
      (= has_focus 1)
      (= confirm_mode 1)
      (>= live_slots 2)
      (< split_node node_watermark)
      (< sibling_node node_watermark)
      (< gp_node node_watermark)
      (< next_focus node_watermark)
      (!= confirm_slot split_node)
      (!= confirm_slot sibling_node)
      (!= split_node sibling_node)
      (!= confirm_slot next_focus)
      (!= split_node next_focus)
      (= (at node_kind confirm_slot) 1)
      (= (& (at slot_flags confirm_slot) 0x08) 0)
      (or (= (at node_kind split_node) 2) (= (at node_kind split_node) 3))
      (!= (at node_kind sibling_node) 0)
      (= (at parent_node confirm_slot) split_node)
      (= (at parent_node sibling_node) split_node)
      (or
        (and
          (= (at child_first split_node) confirm_slot)
          (= (at child_second split_node) sibling_node))
        (and
          (= (at child_first split_node) sibling_node)
          (= (at child_second split_node) confirm_slot)))
      (>= (at min_w_px sibling_node) 64)
      (>= (at min_h_px sibling_node) 48)
      (= (= (& (at slot_flags sibling_node) 0x01) 1) (= (at node_kind sibling_node) 1))
      (=>
        (= (at node_kind sibling_node) 1)
        (and (= (at min_w_px sibling_node) 64) (= (at min_h_px sibling_node) 48)))
      (=> (= (at node_kind sibling_node) 2) (>= (at min_w_px sibling_node) 132))
      (=> (= (at node_kind sibling_node) 3) (>= (at min_h_px sibling_node) 100))
      (>= (at pane_width_px split_node) (at min_w_px sibling_node))
      (>= (at pane_height_px split_node) (at min_h_px sibling_node))
      (<= (+ (at pane_x_px split_node) (at pane_width_px split_node)) 16384)
      (<= (+ (at pane_y_px split_node) (at pane_height_px split_node)) 16384)
      (= (at node_kind next_focus) 1)
      (= (& (at slot_flags next_focus) 0x01) 1)
      (if
        (= (at parent_node split_node) 0xFFFFFFFF)
        (= gp_node split_node)
        (and
          (= (at parent_node split_node) gp_node)
          (!= gp_node split_node)
          (!= gp_node confirm_slot)
          (!= gp_node sibling_node)
          (or (= (at node_kind gp_node) 2) (= (at node_kind gp_node) 3))
          (or (= (at child_first gp_node) split_node) (= (at child_second gp_node) split_node))))))
  ;; Update grandparent `gp_node` (if `split_node` was nested) BEFORE freeing `split_node`
  (set_col child_first
    gp_node
    (if
      (and (!= (at parent_node split_node) 0xFFFFFFFF) (= (at child_first gp_node) split_node))
      sibling_node
      (at child_first gp_node)))
  (set_col child_second
    gp_node
    (if
      (and (!= (at parent_node split_node) 0xFFFFFFFF) (!= (at child_first gp_node) split_node))
      sibling_node
      (at child_second gp_node)))
  (set_col tree_sync
    gp_node
    (if
      (!= (at parent_node split_node) 0xFFFFFFFF)
      (& (at tree_sync gp_node) 0x01)
      (at tree_sync gp_node)))
  ;; Promote `sibling_node` to `split_node`'s exact 2D bounding box & parent
  (set_col parent_node sibling_node (at parent_node split_node))
  (set_col pane_x_px sibling_node (at pane_x_px split_node))
  (set_col pane_y_px sibling_node (at pane_y_px split_node))
  (set_col pane_width_px sibling_node (at pane_width_px split_node))
  (set_col pane_height_px sibling_node (at pane_height_px split_node))
  (set_col tree_sync
    sibling_node
    (if (= (at node_kind sibling_node) 1) 3 (& (at tree_sync sibling_node) 0x02)))
  ;; Free `confirm_slot` and `split_node`
  (set_col slot_flags confirm_slot 0)
  (set_col node_kind confirm_slot 0)
  (set_col tree_sync confirm_slot 0)
  (set_col agent_state confirm_slot 0)
  (set_col pane_width_px confirm_slot 0)
  (set_col pane_height_px confirm_slot 0)
  (set_col pulse_alpha confirm_slot 0.0)
  (set_col slot_flags split_node 0)
  (set_col node_kind split_node 0)
  (set_col tree_sync split_node 0)
  (set_col pane_width_px split_node 0)
  (set_col pane_height_px split_node 0)
  (set_col pulse_alpha split_node 0.0)
  (set_state live_slots (- live_slots 1))
  (set_state focused_slot (if (= focused_slot confirm_slot) next_focus focused_slot))
  (set_state focus_anchor_x
    (if
      (= focused_slot confirm_slot)
      (min 16384 (+ (at pane_x_px next_focus) (>> (at pane_width_px next_focus) 1)))
      focus_anchor_x))
  (set_state focus_anchor_y
    (if
      (= focused_slot confirm_slot)
      (min 16384 (+ (at pane_y_px next_focus) (>> (at pane_height_px next_focus) 1)))
      focus_anchor_y))
  (set_state active_tab (if (= focused_slot confirm_slot) (at tab_id next_focus) active_tab))
  (set_state mouse_grab_active (if (= focused_slot confirm_slot) 0 mouse_grab_active))
  (set_state confirm_mode 0)
  (ensures
    (and
      (= confirm_mode 0)
      (= (at node_kind (old confirm_slot)) 0)
      (= (at node_kind split_node) 0)
      (= (at pane_width_px sibling_node) (old (at pane_width_px split_node)))
      (= (at pane_height_px sibling_node) (old (at pane_height_px split_node)))
      (= live_slots (- (old live_slots) 1)))))

;; 18. Persists workspace snapshot (`session.json`) only when >= 1 leaf is live and freeze guard is clear
(action persist_session
  (table PaneSlots)
  (requires (and (>= live_slots 1) (= session_freeze 0) (< session_epoch 1000000)))
  (set_state session_saved_slots live_slots)
  (set_state session_epoch (+ session_epoch 1))
  (ensures
    (and
      (>= session_saved_slots 1)
      (= session_saved_slots live_slots)
      (= session_epoch (+ (old session_epoch) 1)))))

;; 19. Reaps the final remaining live root leaf (`live_slots == 1 -> 0`) while freezing saved `session.json` (`f952019`)
(action reap_last_slot
  (table PaneSlots)
  (params (target u32))
  (requires
    (and
      (= has_focus 1)
      (= live_slots 1)
      (< target node_watermark)
      (= target focused_slot)
      (= (at node_kind target) 1)
      (= (at parent_node target) 0xFFFFFFFF)))
  (set_col slot_flags target 0)
  (set_col node_kind target 0)
  (set_col tree_sync target 0)
  (set_col agent_state target 0)
  (set_col pane_width_px target 0)
  (set_col pane_height_px target 0)
  (set_col pulse_alpha target 0.0)
  (set_state live_slots 0)
  (set_state node_watermark 0)
  (set_state has_focus 0)
  (set_state focus_anchor_x 0)
  (set_state focus_anchor_y 0)
  (set_state confirm_mode 0)
  (set_state mouse_grab_active 0)
  (set_state session_freeze (if (> session_epoch 0) 1 session_freeze))
  (ensures
    (and
      (= live_slots 0)
      (= node_watermark 0)
      (= has_focus 0)
      (= confirm_mode 0)
      (= mouse_grab_active 0)
      (= session_saved_slots (old session_saved_slots))
      (=> (> (old session_epoch) 0) (and (= session_freeze 1) (>= session_saved_slots 1))))))
