;; 03_tree_topology.sexp: 2D Split-Tree Bootstrap, Horizontal/Vertical Splitting, Sibling-Promote Close & Tab Spawn

;; 1. Bootstraps root Leaf 0 in an empty workspace with 2D `(width_px, height_px)` viewport
(action spawn_first_slot
  (table PaneSlots)
  (params
    (slot u32 (range 0 0))
    (tab u32 (range 0 15))
    (width_px u32 (range 64 16384))
    (height_px u32 (range 48 16384)))
  (requires (and (= live_slots 0) (= node_watermark 0) (= slot 0) (< 0 capacity)))
  (set_col slot_flags 0 0x05)
  (set_col tab_id 0 tab)
  (set_col agent_state 0 0)
  (set_col busy_ms 0 0)
  (set_col idle_ms 0 0)
  (set_col pane_x_px 0 0)
  (set_col pane_y_px 0 0)
  (set_col pane_width_px 0 width_px)
  (set_col pane_height_px 0 height_px)
  (set_col min_w_px 0 64)
  (set_col min_h_px 0 48)
  (set_col node_kind 0 1)
  (set_col tree_sync 0 3)
  (set_col parent_node 0 0xFFFFFFFF)
  (set_col child_first 0 0)
  (set_col child_second 0 0)
  (set_col split_ratio_q8 0 128)
  (set_col pulse_alpha 0 128.0)
  (set_state live_slots 1)
  (set_state node_watermark 1)
  (set_state has_focus 1)
  (set_state focused_slot 0)
  (set_state focus_anchor_x (>> width_px 1))
  (set_state focus_anchor_y (>> height_px 1))
  (set_state active_tab tab)
  (set_state session_freeze 0)
  (set_state last_alert 0)
  (ensures
    (and
      (= live_slots 1)
      (= node_watermark 1)
      (= has_focus 1)
      (= focused_slot 0)
      (= (at pane_width_px 0) width_px)
      (= (at pane_height_px 0) height_px)
      (= session_saved_slots (old session_saved_slots)))))

;; 2. Splits `target_leaf` Horizontally (`Left | 4px | Right`) at root or arbitrary nested tree depth!
;;    When `target_leaf` is a root (`parent_node == 0xFFFFFFFF`), pass `parent_of_target = target_leaf`.
(action split_pane_horizontal
  (table PaneSlots)
  (params
    (target_leaf u32)
    (fresh_leaf u32)
    (split_node u32)
    (parent_of_target u32)
    (ratio_q8 u32 (range 38 218)))
  (requires
    (and
      (= has_focus 1)
      (< live_slots 64)
      (< target_leaf node_watermark)
      (< parent_of_target node_watermark)
      (= (at node_kind target_leaf) 1)
      (= (& (at slot_flags target_leaf) 0x01) 1)
      (= (at min_w_px target_leaf) 64)
      (= (at min_h_px target_leaf) 48)
      (!= target_leaf fresh_leaf)
      (!= target_leaf split_node)
      (>= (at pane_width_px target_leaf) 132)
      (>= (at pane_height_px target_leaf) 48)
      (<= (+ (at pane_x_px target_leaf) (at pane_width_px target_leaf)) 16384)
      (<= (+ (at pane_y_px target_leaf) (at pane_height_px target_leaf)) 16384)
      ;; Valid root or nested parent witness
      (if
        (= (at parent_node target_leaf) 0xFFFFFFFF)
        (= parent_of_target target_leaf)
        (and
          (= (at parent_node target_leaf) parent_of_target)
          (!= parent_of_target target_leaf)
          (or (= (at node_kind parent_of_target) 2) (= (at node_kind parent_of_target) 3))
          (or
            (= (at child_first parent_of_target) target_leaf)
            (= (at child_second parent_of_target) target_leaf))))
      ;; Sequential gap-free or recycled allocation for `fresh_leaf` and `split_node`
      (< fresh_leaf capacity)
      (< fresh_leaf 64)
      (<= fresh_leaf node_watermark)
      (=> (< fresh_leaf node_watermark) (= (at node_kind fresh_leaf) 0))
      (< split_node capacity)
      (< split_node 64)
      (!= fresh_leaf split_node)
      (<= split_node (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark))
      (=> (< split_node node_watermark) (= (at node_kind split_node) 0))))
  (set_col slot_flags focused_slot (& (at slot_flags focused_slot) 0x0F))
  ;; Re-point `parent_of_target` (if nested) from `target_leaf` -> `split_node` and mark its min_size dirty
  (set_col child_first
    parent_of_target
    (if
      (and
        (!= (at parent_node target_leaf) 0xFFFFFFFF)
        (= (at child_first parent_of_target) target_leaf))
      split_node
      (at child_first parent_of_target)))
  (set_col child_second
    parent_of_target
    (if
      (and
        (!= (at parent_node target_leaf) 0xFFFFFFFF)
        (!= (at child_first parent_of_target) target_leaf))
      split_node
      (at child_second parent_of_target)))
  (set_col tree_sync
    parent_of_target
    (if
      (!= (at parent_node target_leaf) 0xFFFFFFFF)
      (& (at tree_sync parent_of_target) 0x01)
      (at tree_sync parent_of_target)))
  ;; Initialize new internal `split_node` (`NODE_SPLIT_H = 2`) with exact parent bounding box
  (set_col slot_flags split_node 0)
  (set_col tab_id split_node (at tab_id target_leaf))
  (set_col agent_state split_node 0)
  (set_col busy_ms split_node 0)
  (set_col idle_ms split_node 0)
  (set_col pane_x_px split_node (at pane_x_px target_leaf))
  (set_col pane_y_px split_node (at pane_y_px target_leaf))
  (set_col pane_width_px split_node (at pane_width_px target_leaf))
  (set_col pane_height_px split_node (at pane_height_px target_leaf))
  (set_col min_w_px split_node 132)
  (set_col min_h_px split_node 48)
  (set_col node_kind split_node 2)
  (set_col tree_sync split_node 3)
  (set_col parent_node split_node (at parent_node target_leaf))
  (set_col child_first split_node target_leaf)
  (set_col child_second split_node fresh_leaf)
  (set_col split_ratio_q8 split_node ratio_q8)
  (set_col pulse_alpha split_node 0.0)
  ;; Shrink `target_leaf` in-place as left child (`>= 64px` clamped!)
  (set_col parent_node target_leaf split_node)
  (set_col tree_sync target_leaf 3)
  (set_col pane_width_px
    target_leaf
    (clamp
      (>> (+ (* (- (at pane_width_px target_leaf) 4) ratio_q8) 128) 8)
      64
      (- (- (at pane_width_px target_leaf) 4) 64)))
  ;; Initialize `fresh_leaf` as right child (`x = x0 + w1 + 4`, `w2 = avail - w1 >= 64px`)
  (set_col slot_flags fresh_leaf 0x05)
  (set_col tab_id fresh_leaf (at tab_id target_leaf))
  (set_col agent_state fresh_leaf 0)
  (set_col busy_ms fresh_leaf 0)
  (set_col idle_ms fresh_leaf 0)
  (set_col pane_x_px
    fresh_leaf
    (+
      (+
        (at pane_x_px target_leaf)
        (clamp
          (>> (+ (* (- (at pane_width_px target_leaf) 4) ratio_q8) 128) 8)
          64
          (- (- (at pane_width_px target_leaf) 4) 64)))
      4))
  (set_col pane_y_px fresh_leaf (at pane_y_px target_leaf))
  (set_col pane_width_px
    fresh_leaf
    (-
      (- (at pane_width_px target_leaf) 4)
      (clamp
        (>> (+ (* (- (at pane_width_px target_leaf) 4) ratio_q8) 128) 8)
        64
        (- (- (at pane_width_px target_leaf) 4) 64))))
  (set_col pane_height_px fresh_leaf (at pane_height_px target_leaf))
  (set_col min_w_px fresh_leaf 64)
  (set_col min_h_px fresh_leaf 48)
  (set_col node_kind fresh_leaf 1)
  (set_col tree_sync fresh_leaf 3)
  (set_col parent_node fresh_leaf split_node)
  (set_col child_first fresh_leaf 0)
  (set_col child_second fresh_leaf 0)
  (set_col split_ratio_q8 fresh_leaf 128)
  (set_col pulse_alpha fresh_leaf 128.0)
  (set_state live_slots (+ live_slots 1))
  (set_state node_watermark
    (if
      (= split_node (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark))
      (+ (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark) 1)
      (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark)))
  (set_state focused_slot fresh_leaf)
  (set_state focus_anchor_x
    (+
      (+
        (+
          (at pane_x_px target_leaf)
          (clamp
            (>> (+ (* (- (at pane_width_px target_leaf) 4) ratio_q8) 128) 8)
            64
            (- (- (at pane_width_px target_leaf) 4) 64)))
        4)
      (>>
        (-
          (- (at pane_width_px target_leaf) 4)
          (clamp
            (>> (+ (* (- (at pane_width_px target_leaf) 4) ratio_q8) 128) 8)
            64
            (- (- (at pane_width_px target_leaf) 4) 64)))
        1)))
  (set_state focus_anchor_y
    (+ (at pane_y_px target_leaf) (>> (at pane_height_px target_leaf) 1)))
  (set_state active_tab (at tab_id target_leaf))
  (set_state mouse_grab_active 0)
  (ensures
    (and
      (= live_slots (+ (old live_slots) 1))
      (= (at node_kind split_node) 2)
      (>= (at pane_width_px target_leaf) 64)
      (>= (at pane_width_px fresh_leaf) 64)
      (=
        (+ (+ (at pane_width_px target_leaf) (at pane_width_px fresh_leaf)) 4)
        (at pane_width_px split_node))
      (= (at pane_height_px target_leaf) (at pane_height_px split_node))
      (= (at pane_height_px fresh_leaf) (at pane_height_px split_node)))))

;; 3. Splits `target_leaf` Vertically (`Top / 4px / Bottom`) at root or arbitrary nested tree depth!
(action split_pane_vertical
  (table PaneSlots)
  (params
    (target_leaf u32)
    (fresh_leaf u32)
    (split_node u32)
    (parent_of_target u32)
    (ratio_q8 u32 (range 38 218)))
  (requires
    (and
      (= has_focus 1)
      (< live_slots 64)
      (< target_leaf node_watermark)
      (< parent_of_target node_watermark)
      (= (at node_kind target_leaf) 1)
      (= (& (at slot_flags target_leaf) 0x01) 1)
      (= (at min_w_px target_leaf) 64)
      (= (at min_h_px target_leaf) 48)
      (!= target_leaf fresh_leaf)
      (!= target_leaf split_node)
      (>= (at pane_width_px target_leaf) 64)
      (>= (at pane_height_px target_leaf) 100)
      (<= (+ (at pane_x_px target_leaf) (at pane_width_px target_leaf)) 16384)
      (<= (+ (at pane_y_px target_leaf) (at pane_height_px target_leaf)) 16384)
      (if
        (= (at parent_node target_leaf) 0xFFFFFFFF)
        (= parent_of_target target_leaf)
        (and
          (= (at parent_node target_leaf) parent_of_target)
          (!= parent_of_target target_leaf)
          (or (= (at node_kind parent_of_target) 2) (= (at node_kind parent_of_target) 3))
          (or
            (= (at child_first parent_of_target) target_leaf)
            (= (at child_second parent_of_target) target_leaf))))
      (< fresh_leaf capacity)
      (< fresh_leaf 64)
      (<= fresh_leaf node_watermark)
      (=> (< fresh_leaf node_watermark) (= (at node_kind fresh_leaf) 0))
      (< split_node capacity)
      (< split_node 64)
      (!= fresh_leaf split_node)
      (<= split_node (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark))
      (=> (< split_node node_watermark) (= (at node_kind split_node) 0))))
  (set_col slot_flags focused_slot (& (at slot_flags focused_slot) 0x0F))
  (set_col child_first
    parent_of_target
    (if
      (and
        (!= (at parent_node target_leaf) 0xFFFFFFFF)
        (= (at child_first parent_of_target) target_leaf))
      split_node
      (at child_first parent_of_target)))
  (set_col child_second
    parent_of_target
    (if
      (and
        (!= (at parent_node target_leaf) 0xFFFFFFFF)
        (!= (at child_first parent_of_target) target_leaf))
      split_node
      (at child_second parent_of_target)))
  (set_col tree_sync
    parent_of_target
    (if
      (!= (at parent_node target_leaf) 0xFFFFFFFF)
      (& (at tree_sync parent_of_target) 0x01)
      (at tree_sync parent_of_target)))
  ;; Initialize new internal `split_node` (`NODE_SPLIT_V = 3`)
  (set_col slot_flags split_node 0)
  (set_col tab_id split_node (at tab_id target_leaf))
  (set_col agent_state split_node 0)
  (set_col busy_ms split_node 0)
  (set_col idle_ms split_node 0)
  (set_col pane_x_px split_node (at pane_x_px target_leaf))
  (set_col pane_y_px split_node (at pane_y_px target_leaf))
  (set_col pane_width_px split_node (at pane_width_px target_leaf))
  (set_col pane_height_px split_node (at pane_height_px target_leaf))
  (set_col min_w_px split_node 64)
  (set_col min_h_px split_node 100)
  (set_col node_kind split_node 3)
  (set_col tree_sync split_node 3)
  (set_col parent_node split_node (at parent_node target_leaf))
  (set_col child_first split_node target_leaf)
  (set_col child_second split_node fresh_leaf)
  (set_col split_ratio_q8 split_node ratio_q8)
  (set_col pulse_alpha split_node 0.0)
  ;; Shrink `target_leaf` in-place as top child (`>= 48px` clamped!)
  (set_col parent_node target_leaf split_node)
  (set_col tree_sync target_leaf 3)
  (set_col pane_height_px
    target_leaf
    (clamp
      (>> (+ (* (- (at pane_height_px target_leaf) 4) ratio_q8) 128) 8)
      48
      (- (- (at pane_height_px target_leaf) 4) 48)))
  ;; Initialize `fresh_leaf` as bottom child (`y = y0 + h1 + 4`, `h2 = avail - h1 >= 48px`)
  (set_col slot_flags fresh_leaf 0x05)
  (set_col tab_id fresh_leaf (at tab_id target_leaf))
  (set_col agent_state fresh_leaf 0)
  (set_col busy_ms fresh_leaf 0)
  (set_col idle_ms fresh_leaf 0)
  (set_col pane_x_px fresh_leaf (at pane_x_px target_leaf))
  (set_col pane_y_px
    fresh_leaf
    (+
      (+
        (at pane_y_px target_leaf)
        (clamp
          (>> (+ (* (- (at pane_height_px target_leaf) 4) ratio_q8) 128) 8)
          48
          (- (- (at pane_height_px target_leaf) 4) 48)))
      4))
  (set_col pane_width_px fresh_leaf (at pane_width_px target_leaf))
  (set_col pane_height_px
    fresh_leaf
    (-
      (- (at pane_height_px target_leaf) 4)
      (clamp
        (>> (+ (* (- (at pane_height_px target_leaf) 4) ratio_q8) 128) 8)
        48
        (- (- (at pane_height_px target_leaf) 4) 48))))
  (set_col min_w_px fresh_leaf 64)
  (set_col min_h_px fresh_leaf 48)
  (set_col node_kind fresh_leaf 1)
  (set_col tree_sync fresh_leaf 3)
  (set_col parent_node fresh_leaf split_node)
  (set_col child_first fresh_leaf 0)
  (set_col child_second fresh_leaf 0)
  (set_col split_ratio_q8 fresh_leaf 128)
  (set_col pulse_alpha fresh_leaf 128.0)
  (set_state live_slots (+ live_slots 1))
  (set_state node_watermark
    (if
      (= split_node (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark))
      (+ (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark) 1)
      (if (= fresh_leaf node_watermark) (+ node_watermark 1) node_watermark)))
  (set_state focused_slot fresh_leaf)
  (set_state focus_anchor_x
    (+ (at pane_x_px target_leaf) (>> (at pane_width_px target_leaf) 1)))
  (set_state focus_anchor_y
    (+
      (+
        (+
          (at pane_y_px target_leaf)
          (clamp
            (>> (+ (* (- (at pane_height_px target_leaf) 4) ratio_q8) 128) 8)
            48
            (- (- (at pane_height_px target_leaf) 4) 48)))
        4)
      (>>
        (-
          (- (at pane_height_px target_leaf) 4)
          (clamp
            (>> (+ (* (- (at pane_height_px target_leaf) 4) ratio_q8) 128) 8)
            48
            (- (- (at pane_height_px target_leaf) 4) 48)))
        1)))
  (set_state active_tab (at tab_id target_leaf))
  (set_state mouse_grab_active 0)
  (ensures
    (and
      (= live_slots (+ (old live_slots) 1))
      (= (at node_kind split_node) 3)
      (>= (at pane_height_px target_leaf) 48)
      (>= (at pane_height_px fresh_leaf) 48)
      (=
        (+ (+ (at pane_height_px target_leaf) (at pane_height_px fresh_leaf)) 4)
        (at pane_height_px split_node))
      (= (at pane_width_px target_leaf) (at pane_width_px split_node))
      (= (at pane_width_px fresh_leaf) (at pane_width_px split_node)))))

;; 9. Closes an unpinned non-busy split leaf `target_leaf` and promotes `sibling_node` in-place
;;    When `split_node` is root (`parent_node == 0xFFFFFFFF`), pass `gp_node = split_node`.
(action close_split_leaf_2d
  (table PaneSlots)
  (params (target_leaf u32) (split_node u32) (sibling_node u32) (gp_node u32) (next_focus u32))
  (requires
    (and
      (= has_focus 1)
      (>= live_slots 2)
      (< target_leaf node_watermark)
      (< split_node node_watermark)
      (< sibling_node node_watermark)
      (< gp_node node_watermark)
      (< next_focus node_watermark)
      (!= target_leaf split_node)
      (!= target_leaf sibling_node)
      (!= split_node sibling_node)
      (!= target_leaf next_focus)
      (!= split_node next_focus)
      (= (at node_kind target_leaf) 1)
      (= (& (at slot_flags target_leaf) 0x08) 0)
      (!= (at agent_state target_leaf) 1)
      (!= (at agent_state target_leaf) 2)
      (or (= (at node_kind split_node) 2) (= (at node_kind split_node) 3))
      (!= (at node_kind sibling_node) 0)
      (= (at parent_node target_leaf) split_node)
      (= (at parent_node sibling_node) split_node)
      (or
        (and
          (= (at child_first split_node) target_leaf)
          (= (at child_second split_node) sibling_node))
        (and
          (= (at child_first split_node) sibling_node)
          (= (at child_second split_node) target_leaf)))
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
          (!= gp_node target_leaf)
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
  ;; Free `target_leaf` and `split_node`
  (set_col slot_flags target_leaf 0)
  (set_col node_kind target_leaf 0)
  (set_col tree_sync target_leaf 0)
  (set_col agent_state target_leaf 0)
  (set_col pane_width_px target_leaf 0)
  (set_col pane_height_px target_leaf 0)
  (set_col pulse_alpha target_leaf 0.0)
  (set_col slot_flags split_node 0)
  (set_col node_kind split_node 0)
  (set_col tree_sync split_node 0)
  (set_col pane_width_px split_node 0)
  (set_col pane_height_px split_node 0)
  (set_col pulse_alpha split_node 0.0)
  (set_state live_slots (- live_slots 1))
  (set_state focused_slot (if (= focused_slot target_leaf) next_focus focused_slot))
  (set_state focus_anchor_x
    (if
      (= focused_slot target_leaf)
      (min 16384 (+ (at pane_x_px next_focus) (>> (at pane_width_px next_focus) 1)))
      focus_anchor_x))
  (set_state focus_anchor_y
    (if
      (= focused_slot target_leaf)
      (min 16384 (+ (at pane_y_px next_focus) (>> (at pane_height_px next_focus) 1)))
      focus_anchor_y))
  (set_state active_tab (if (= focused_slot target_leaf) (at tab_id next_focus) active_tab))
  (set_state mouse_grab_active (if (= focused_slot target_leaf) 0 mouse_grab_active))
  (ensures
    (and
      (= (at node_kind target_leaf) 0)
      (= (at node_kind split_node) 0)
      (= (at pane_width_px sibling_node) (old (at pane_width_px split_node)))
      (= (at pane_height_px sibling_node) (old (at pane_height_px split_node)))
      (= live_slots (- (old live_slots) 1)))))

;; 10. Opens a new standalone root tab backed by `fresh_slot` without shifting existing slot indices
(action spawn_tab_slot
  (table PaneSlots)
  (params
    (fresh_slot u32)
    (new_tab u32 (range 0 15))
    (width_px u32 (range 64 16384))
    (height_px u32 (range 48 16384)))
  (requires
    (and
      (= has_focus 1)
      (< live_slots 64)
      (< fresh_slot capacity)
      (< fresh_slot 64)
      (<= fresh_slot node_watermark)
      (=> (< fresh_slot node_watermark) (= (at node_kind fresh_slot) 0))))
  (set_col slot_flags focused_slot (& (at slot_flags focused_slot) 0x0F))
  (set_col slot_flags fresh_slot 0x05)
  (set_col tab_id fresh_slot new_tab)
  (set_col agent_state fresh_slot 0)
  (set_col busy_ms fresh_slot 0)
  (set_col idle_ms fresh_slot 0)
  (set_col pane_x_px fresh_slot 0)
  (set_col pane_y_px fresh_slot 0)
  (set_col pane_width_px fresh_slot width_px)
  (set_col pane_height_px fresh_slot height_px)
  (set_col min_w_px fresh_slot 64)
  (set_col min_h_px fresh_slot 48)
  (set_col node_kind fresh_slot 1)
  (set_col tree_sync fresh_slot 3)
  (set_col parent_node fresh_slot 0xFFFFFFFF)
  (set_col child_first fresh_slot 0)
  (set_col child_second fresh_slot 0)
  (set_col split_ratio_q8 fresh_slot 128)
  (set_col pulse_alpha fresh_slot 128.0)
  (set_state live_slots (+ live_slots 1))
  (set_state node_watermark
    (if (= fresh_slot node_watermark) (+ node_watermark 1) node_watermark))
  (set_state focused_slot fresh_slot)
  (set_state focus_anchor_x (>> width_px 1))
  (set_state focus_anchor_y (>> height_px 1))
  (set_state active_tab new_tab)
  (set_state mouse_grab_active 0)
  (ensures
    (and
      (= live_slots (+ (old live_slots) 1))
      (= focused_slot fresh_slot)
      (= active_tab new_tab)
      (= mouse_grab_active 0))))
