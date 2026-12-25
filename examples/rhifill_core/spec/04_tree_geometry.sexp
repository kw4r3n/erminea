;; 04_tree_geometry.sexp: Subtree Min-Size Pull-Up, Clamped 2D Divider Drag, Root Resize & Top-Down Split Cascade

;; 4. Bottom-Up Subtree Minimum-Size Propagation (`min_w_px` / `min_h_px` pull-up)
;;    When `div_node` is root (`parent_node == 0xFFFFFFFF`), pass `parent_of_div = div_node`.
(action pull_up_min_size_2d
  (table PaneSlots)
  (params (div_node u32) (parent_of_div u32))
  (requires
    (and
      (< div_node node_watermark)
      (< parent_of_div node_watermark)
      (or (= (at node_kind div_node) 2) (= (at node_kind div_node) 3))
      (= (& (at tree_sync div_node) 0x01) 0x01)
      (< (at child_first div_node) node_watermark)
      (< (at child_second div_node) node_watermark)
      (!= (at child_first div_node) (at child_second div_node))
      (!= (at child_first div_node) div_node)
      (!= (at child_second div_node) div_node)
      (!= (at node_kind (at child_first div_node)) 0)
      (!= (at node_kind (at child_second div_node)) 0)
      (= (at parent_node (at child_first div_node)) div_node)
      (= (at parent_node (at child_second div_node)) div_node)
      (>= (at min_w_px (at child_first div_node)) 64)
      (>= (at min_h_px (at child_first div_node)) 48)
      (>= (at min_w_px (at child_second div_node)) 64)
      (>= (at min_h_px (at child_second div_node)) 48)
      (>= (at pane_width_px (at child_first div_node)) (at min_w_px (at child_first div_node)))
      (>= (at pane_height_px (at child_first div_node)) (at min_h_px (at child_first div_node)))
      (>=
        (at pane_width_px (at child_second div_node))
        (at min_w_px (at child_second div_node)))
      (>=
        (at pane_height_px (at child_second div_node))
        (at min_h_px (at child_second div_node)))
      (if
        (= (at node_kind div_node) 2)
        (and
          (=
            (+
              (+
                (at pane_width_px (at child_first div_node))
                (at pane_width_px (at child_second div_node)))
              4)
            (at pane_width_px div_node))
          (= (at pane_height_px (at child_first div_node)) (at pane_height_px div_node))
          (= (at pane_height_px (at child_second div_node)) (at pane_height_px div_node)))
        (and
          (=
            (+
              (+
                (at pane_height_px (at child_first div_node))
                (at pane_height_px (at child_second div_node)))
              4)
            (at pane_height_px div_node))
          (= (at pane_width_px (at child_first div_node)) (at pane_width_px div_node))
          (= (at pane_width_px (at child_second div_node)) (at pane_width_px div_node))))
      (if
        (= (at parent_node div_node) 0xFFFFFFFF)
        (= parent_of_div div_node)
        (and (= (at parent_node div_node) parent_of_div) (!= parent_of_div div_node)))))
  (set_col tree_sync
    parent_of_div
    (if
      (!= (at parent_node div_node) 0xFFFFFFFF)
      (& (at tree_sync parent_of_div) 0x01)
      (at tree_sync parent_of_div)))
  (set_col min_w_px
    div_node
    (if
      (= (at node_kind div_node) 2)
      (+ (+ (at min_w_px (at child_first div_node)) (at min_w_px (at child_second div_node))) 4)
      (max (at min_w_px (at child_first div_node)) (at min_w_px (at child_second div_node)))))
  (set_col min_h_px
    div_node
    (if
      (= (at node_kind div_node) 2)
      (max (at min_h_px (at child_first div_node)) (at min_h_px (at child_second div_node)))
      (+ (+ (at min_h_px (at child_first div_node)) (at min_h_px (at child_second div_node))) 4)))
  (set_col tree_sync div_node 3)
  (ensures
    (and
      (= (& (at tree_sync div_node) 0x02) 0x02)
      (>= (at pane_width_px div_node) (at min_w_px div_node))
      (>= (at pane_height_px div_node) (at min_h_px div_node)))))

;; 5. Interactive Horizontal Divider Drag (`Left | 4px | Right`):
;;    Accepts ANY raw mouse X (`0..16384`) and proves subtree minimum-size preservation + width conservation!
(action drag_divider_horizontal
  (table PaneSlots)
  (params (div_node u32) (cursor_x u32 (range 0 16384)))
  (requires
    (and
      (< div_node node_watermark)
      (= (at node_kind div_node) 2)
      (<= (+ (at pane_x_px div_node) (at pane_width_px div_node)) 16384)
      (<= (+ (at pane_y_px div_node) (at pane_height_px div_node)) 16384)
      (< (at child_first div_node) node_watermark)
      (< (at child_second div_node) node_watermark)
      (!= (at child_first div_node) (at child_second div_node))
      (!= (at child_first div_node) div_node)
      (!= (at child_second div_node) div_node)
      (!= (at node_kind (at child_first div_node)) 0)
      (!= (at node_kind (at child_second div_node)) 0)
      (= (at parent_node (at child_first div_node)) div_node)
      (= (at parent_node (at child_second div_node)) div_node)
      (>= (at min_w_px (at child_first div_node)) 64)
      (>= (at min_w_px (at child_second div_node)) 64)
      (>= (at min_h_px (at child_first div_node)) 48)
      (>= (at min_h_px (at child_second div_node)) 48)
      (>= (at pane_height_px div_node) (at min_h_px (at child_first div_node)))
      (>= (at pane_height_px div_node) (at min_h_px (at child_second div_node)))
      (>=
        (at pane_width_px div_node)
        (+
          (+ (at min_w_px (at child_first div_node)) (at min_w_px (at child_second div_node)))
          4))))
  (set_col pane_x_px (at child_first div_node) (at pane_x_px div_node))
  (set_col pane_y_px (at child_first div_node) (at pane_y_px div_node))
  (set_col pane_height_px (at child_first div_node) (at pane_height_px div_node))
  (set_col pane_width_px
    (at child_first div_node)
    (clamp
      (-
        (clamp cursor_x
          (at pane_x_px div_node)
          (+ (at pane_x_px div_node) (- (at pane_width_px div_node) 4)))
        (at pane_x_px div_node))
      (at min_w_px (at child_first div_node))
      (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node)))))
  (set_col pane_x_px
    (at child_second div_node)
    (+
      (+
        (at pane_x_px div_node)
        (clamp
          (-
            (clamp cursor_x
              (at pane_x_px div_node)
              (+ (at pane_x_px div_node) (- (at pane_width_px div_node) 4)))
            (at pane_x_px div_node))
          (at min_w_px (at child_first div_node))
          (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node)))))
      4))
  (set_col pane_y_px (at child_second div_node) (at pane_y_px div_node))
  (set_col pane_height_px (at child_second div_node) (at pane_height_px div_node))
  (set_col pane_width_px
    (at child_second div_node)
    (-
      (- (at pane_width_px div_node) 4)
      (clamp
        (-
          (clamp cursor_x
            (at pane_x_px div_node)
            (+ (at pane_x_px div_node) (- (at pane_width_px div_node) 4)))
          (at pane_x_px div_node))
        (at min_w_px (at child_first div_node))
        (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node))))))
  (set_col split_ratio_q8
    div_node
    (clamp
      (/
        (*
          (clamp
            (-
              (clamp cursor_x
                (at pane_x_px div_node)
                (+ (at pane_x_px div_node) (- (at pane_width_px div_node) 4)))
              (at pane_x_px div_node))
            (at min_w_px (at child_first div_node))
            (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node))))
          256)
        (- (at pane_width_px div_node) 4))
      38
      218))
  ;; Keep `div_node` layout-synced, and mark child subtrees needing top-down cascade if internal
  (set_col tree_sync div_node (| (at tree_sync div_node) 0x01))
  (set_col tree_sync
    (at child_first div_node)
    (if
      (= (at node_kind (at child_first div_node)) 1)
      3
      (& (at tree_sync (at child_first div_node)) 0x02)))
  (set_col tree_sync
    (at child_second div_node)
    (if
      (= (at node_kind (at child_second div_node)) 1)
      3
      (& (at tree_sync (at child_second div_node)) 0x02)))
  (ensures
    (and
      (>= (at pane_width_px (at child_first div_node)) (at min_w_px (at child_first div_node)))
      (>=
        (at pane_width_px (at child_second div_node))
        (at min_w_px (at child_second div_node)))
      (>= (at pane_width_px (at child_first div_node)) 64)
      (>= (at pane_width_px (at child_second div_node)) 64)
      (=
        (+
          (+
            (at pane_width_px (at child_first div_node))
            (at pane_width_px (at child_second div_node)))
          4)
        (at pane_width_px div_node)))))

;; 6. Interactive Vertical Divider Drag (`Top / 4px / Bottom`):
;;    Accepts ANY raw mouse Y (`0..16384`) and proves subtree minimum-size preservation + height conservation!
(action drag_divider_vertical
  (table PaneSlots)
  (params (div_node u32) (cursor_y u32 (range 0 16384)))
  (requires
    (and
      (< div_node node_watermark)
      (= (at node_kind div_node) 3)
      (<= (+ (at pane_x_px div_node) (at pane_width_px div_node)) 16384)
      (<= (+ (at pane_y_px div_node) (at pane_height_px div_node)) 16384)
      (< (at child_first div_node) node_watermark)
      (< (at child_second div_node) node_watermark)
      (!= (at child_first div_node) (at child_second div_node))
      (!= (at child_first div_node) div_node)
      (!= (at child_second div_node) div_node)
      (!= (at node_kind (at child_first div_node)) 0)
      (!= (at node_kind (at child_second div_node)) 0)
      (= (at parent_node (at child_first div_node)) div_node)
      (= (at parent_node (at child_second div_node)) div_node)
      (>= (at min_h_px (at child_first div_node)) 48)
      (>= (at min_h_px (at child_second div_node)) 48)
      (>= (at min_w_px (at child_first div_node)) 64)
      (>= (at min_w_px (at child_second div_node)) 64)
      (>= (at pane_width_px div_node) (at min_w_px (at child_first div_node)))
      (>= (at pane_width_px div_node) (at min_w_px (at child_second div_node)))
      (>=
        (at pane_height_px div_node)
        (+
          (+ (at min_h_px (at child_first div_node)) (at min_h_px (at child_second div_node)))
          4))))
  (set_col pane_x_px (at child_first div_node) (at pane_x_px div_node))
  (set_col pane_y_px (at child_first div_node) (at pane_y_px div_node))
  (set_col pane_width_px (at child_first div_node) (at pane_width_px div_node))
  (set_col pane_height_px
    (at child_first div_node)
    (clamp
      (-
        (clamp cursor_y
          (at pane_y_px div_node)
          (+ (at pane_y_px div_node) (- (at pane_height_px div_node) 4)))
        (at pane_y_px div_node))
      (at min_h_px (at child_first div_node))
      (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node)))))
  (set_col pane_x_px (at child_second div_node) (at pane_x_px div_node))
  (set_col pane_y_px
    (at child_second div_node)
    (+
      (+
        (at pane_y_px div_node)
        (clamp
          (-
            (clamp cursor_y
              (at pane_y_px div_node)
              (+ (at pane_y_px div_node) (- (at pane_height_px div_node) 4)))
            (at pane_y_px div_node))
          (at min_h_px (at child_first div_node))
          (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node)))))
      4))
  (set_col pane_width_px (at child_second div_node) (at pane_width_px div_node))
  (set_col pane_height_px
    (at child_second div_node)
    (-
      (- (at pane_height_px div_node) 4)
      (clamp
        (-
          (clamp cursor_y
            (at pane_y_px div_node)
            (+ (at pane_y_px div_node) (- (at pane_height_px div_node) 4)))
          (at pane_y_px div_node))
        (at min_h_px (at child_first div_node))
        (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node))))))
  (set_col split_ratio_q8
    div_node
    (clamp
      (/
        (*
          (clamp
            (-
              (clamp cursor_y
                (at pane_y_px div_node)
                (+ (at pane_y_px div_node) (- (at pane_height_px div_node) 4)))
              (at pane_y_px div_node))
            (at min_h_px (at child_first div_node))
            (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node))))
          256)
        (- (at pane_height_px div_node) 4))
      38
      218))
  (set_col tree_sync div_node (| (at tree_sync div_node) 0x01))
  (set_col tree_sync
    (at child_first div_node)
    (if
      (= (at node_kind (at child_first div_node)) 1)
      3
      (& (at tree_sync (at child_first div_node)) 0x02)))
  (set_col tree_sync
    (at child_second div_node)
    (if
      (= (at node_kind (at child_second div_node)) 1)
      3
      (& (at tree_sync (at child_second div_node)) 0x02)))
  (ensures
    (and
      (>= (at pane_height_px (at child_first div_node)) (at min_h_px (at child_first div_node)))
      (>=
        (at pane_height_px (at child_second div_node))
        (at min_h_px (at child_second div_node)))
      (>= (at pane_height_px (at child_first div_node)) 48)
      (>= (at pane_height_px (at child_second div_node)) 48)
      (=
        (+
          (+
            (at pane_height_px (at child_first div_node))
            (at pane_height_px (at child_second div_node)))
          4)
        (at pane_height_px div_node)))))

;; 7. Resizes a tab root (`parent_node == 0xFFFFFFFF`), clamping to its subtree `(min_w_px, min_h_px)`
(action resize_root_2d
  (table PaneSlots)
  (params (root_node u32) (new_w u32 (range 64 16384)) (new_h u32 (range 48 16384)))
  (requires
    (and
      (< root_node node_watermark)
      (!= (at node_kind root_node) 0)
      (= (at parent_node root_node) 0xFFFFFFFF)))
  (set_col pane_x_px root_node 0)
  (set_col pane_y_px root_node 0)
  (set_col pane_width_px root_node (max new_w (at min_w_px root_node)))
  (set_col pane_height_px root_node (max new_h (at min_h_px root_node)))
  (set_col tree_sync
    root_node
    (if (= (at node_kind root_node) 1) 3 (& (at tree_sync root_node) 0x02)))
  (ensures
    (and
      (>= (at pane_width_px root_node) (at min_w_px root_node))
      (>= (at pane_height_px root_node) (at min_h_px root_node)))))

;; 8. Top-Down 2D Split Cascade (`sync_split_children_2d`):
;;    Propagates a resized/dragged internal node's `(x, y, w, h)` to its two children using `split_ratio_q8`
(action sync_split_children_2d
  (table PaneSlots)
  (params (div_node u32))
  (requires
    (and
      (< div_node node_watermark)
      (or (= (at node_kind div_node) 2) (= (at node_kind div_node) 3))
      (<= (+ (at pane_x_px div_node) (at pane_width_px div_node)) 16384)
      (<= (+ (at pane_y_px div_node) (at pane_height_px div_node)) 16384)
      (< (at child_first div_node) node_watermark)
      (< (at child_second div_node) node_watermark)
      (!= (at child_first div_node) (at child_second div_node))
      (!= (at child_first div_node) div_node)
      (!= (at child_second div_node) div_node)
      (!= (at node_kind (at child_first div_node)) 0)
      (!= (at node_kind (at child_second div_node)) 0)
      (= (at parent_node (at child_first div_node)) div_node)
      (= (at parent_node (at child_second div_node)) div_node)
      (>= (at min_w_px (at child_first div_node)) 64)
      (>= (at min_w_px (at child_second div_node)) 64)
      (>= (at min_h_px (at child_first div_node)) 48)
      (>= (at min_h_px (at child_second div_node)) 48)
      (if
        (= (at node_kind div_node) 2)
        (and
          (>=
            (at pane_width_px div_node)
            (+
              (+
                (at min_w_px (at child_first div_node))
                (at min_w_px (at child_second div_node)))
              4))
          (>= (at pane_height_px div_node) (at min_h_px (at child_first div_node)))
          (>= (at pane_height_px div_node) (at min_h_px (at child_second div_node))))
        (and
          (>=
            (at pane_height_px div_node)
            (+
              (+
                (at min_h_px (at child_first div_node))
                (at min_h_px (at child_second div_node)))
              4))
          (>= (at pane_width_px div_node) (at min_w_px (at child_first div_node)))
          (>= (at pane_width_px div_node) (at min_w_px (at child_second div_node)))))))
  (set_col pane_x_px (at child_first div_node) (at pane_x_px div_node))
  (set_col pane_y_px (at child_first div_node) (at pane_y_px div_node))
  (set_col pane_width_px
    (at child_first div_node)
    (if
      (= (at node_kind div_node) 2)
      (clamp
        (>> (+ (* (- (at pane_width_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
        (at min_w_px (at child_first div_node))
        (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node))))
      (at pane_width_px div_node)))
  (set_col pane_height_px
    (at child_first div_node)
    (if
      (= (at node_kind div_node) 3)
      (clamp
        (>> (+ (* (- (at pane_height_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
        (at min_h_px (at child_first div_node))
        (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node))))
      (at pane_height_px div_node)))
  (set_col pane_x_px
    (at child_second div_node)
    (if
      (= (at node_kind div_node) 2)
      (+
        (+
          (at pane_x_px div_node)
          (clamp
            (>> (+ (* (- (at pane_width_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
            (at min_w_px (at child_first div_node))
            (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node)))))
        4)
      (at pane_x_px div_node)))
  (set_col pane_y_px
    (at child_second div_node)
    (if
      (= (at node_kind div_node) 3)
      (+
        (+
          (at pane_y_px div_node)
          (clamp
            (>> (+ (* (- (at pane_height_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
            (at min_h_px (at child_first div_node))
            (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node)))))
        4)
      (at pane_y_px div_node)))
  (set_col pane_width_px
    (at child_second div_node)
    (if
      (= (at node_kind div_node) 2)
      (-
        (- (at pane_width_px div_node) 4)
        (clamp
          (>> (+ (* (- (at pane_width_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
          (at min_w_px (at child_first div_node))
          (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node)))))
      (at pane_width_px div_node)))
  (set_col pane_height_px
    (at child_second div_node)
    (if
      (= (at node_kind div_node) 3)
      (-
        (- (at pane_height_px div_node) 4)
        (clamp
          (>> (+ (* (- (at pane_height_px div_node) 4) (at split_ratio_q8 div_node)) 128) 8)
          (at min_h_px (at child_first div_node))
          (- (- (at pane_height_px div_node) 4) (at min_h_px (at child_second div_node)))))
      (at pane_height_px div_node)))
  (set_col tree_sync div_node (| (at tree_sync div_node) 0x01))
  (set_col tree_sync
    (at child_first div_node)
    (if
      (= (at node_kind (at child_first div_node)) 1)
      3
      (& (at tree_sync (at child_first div_node)) 0x02)))
  (set_col tree_sync
    (at child_second div_node)
    (if
      (= (at node_kind (at child_second div_node)) 1)
      3
      (& (at tree_sync (at child_second div_node)) 0x02)))
  (ensures (= (& (at tree_sync div_node) 0x01) 0x01)))
