;; 01_schema.sexp: `PaneSlots` Hot/Cold Arena Columns & Global Workspace State Registers

(table PaneSlots
  (key slot_id OpaqueSymbol)
  (capacity 64)
  ;; Hot GPU/SIMD columns: 4 x 32-bit = 16B/slot (`pane_height_px` placed in cold schedule)
  ;; Bit 0 (0x01) = LEAF_USED (iff node_kind == 1)
  ;; Bit 1 (0x02) = HAS_AGENT_PROC
  ;; Bit 2 (0x04) = DIRTY_CELLS
  ;; Bit 3 (0x08) = PINNED_PANE
  ;; Bit 4 (0x10) = MOUSE_BTN_DOWN
  (col slot_flags     u32 (range 0 31))
  ;; 0 = AGENT_NONE, 1 = AGENT_RUNNING, 2 = AGENT_WAITING, 3 = AGENT_DONE
  (col agent_state    u32 (range 0 3))
  (col pane_width_px  u32 (range 0 16384))
  (col pane_height_px u32 (range 0 16384))
  (col pulse_alpha    f32 (range 0.0 255.0))

  ;; Cold 32-bit host columns (kept off GPU PCIe/VRAM; proved in QF_ABVFP & emitted in C11 ABI)
  (col tab_id         u32 (range 0 15))
  (col busy_ms        u32 (range 0 3600000))
  (col idle_ms        u32 (range 0 3600000))
  (col pane_x_px      u32 (range 0 16384))
  (col pane_y_px      u32 (range 0 16384))
  (col min_w_px       u32 (range 0 16384))
  (col min_h_px       u32 (range 0 16384))
  ;; 0 = NODE_FREE, 1 = NODE_LEAF, 2 = NODE_SPLIT_H, 3 = NODE_SPLIT_V
  (col node_kind      u32 (range 0 3))
  ;; Bit 0 (0x01) = LAYOUT_SYNCED, Bit 1 (0x02) = MIN_SYNCED
  (col tree_sync      u32 (range 0 3))
  ;; 0xFFFFFFFF = root / no parent; otherwise index `< node_watermark` of parent split node
  (col parent_node    u32)
  (col child_first    u32)
  (col child_second   u32)
  ;; Q8 fixed-point split ratio `[38..218]` (`[14.8%..85.2%]`, `128` = `50.0%`)
  (col split_ratio_q8 u32 (range 38 218))
  (col pty_tag        OpaqueSymbol))

;; Global workspace, arena watermark & lifecycle registers
(state live_slots          u32 (init 0) (range 0 64))
(state node_watermark      u32 (init 0) (range 0 64))
(state has_focus           u32 (init 0) (range 0 1))
(state focused_slot        u32 (init 0))
(state focus_anchor_x      u32 (init 0) (range 0 16384))
(state focus_anchor_y      u32 (init 0) (range 0 16384))
(state active_tab          u32 (init 0) (range 0 15))
(state confirm_mode        u32 (init 0) (range 0 1))
(state confirm_slot        u32 (init 0))
(state mouse_grab_active   u32 (init 0) (range 0 1))
(state session_freeze      u32 (init 0) (range 0 1))
(state session_epoch       u32 (init 0) (range 0 1000000))
(state session_saved_slots u32 (init 0) (range 0 64))
;; 0 = ALERT_NONE, 1 = ALERT_WAITING, 2 = ALERT_DONE
(state last_alert          u32 (init 0) (range 0 2))

