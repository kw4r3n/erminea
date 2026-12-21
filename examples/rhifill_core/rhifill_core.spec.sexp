;; Erminea Executable Specification: Rhifill 2D Split-Tree Workspace, Agent Monitor & Session Guard
;; Formally proves (via Bitwuzla QF_ABVFP across all capacities N > 0):
;;   1) Stable-ID `PaneSlots` arena for both Leaf Panes (`node_kind=1`) & 2D Internal Splits
;;      (`node_kind=2` Horizontal `Left | 4px | Right`, `node_kind=3` Vertical `Top / 4px / Bottom`)
;;   2) Exact 2D Parent-Child Pixel Width, Height & Origin Conservation (`w1 + w2 + 4 == parent_w`,
;;      `h1 + h2 + 4 == parent_h`) across arbitrary-depth nested horizontal & vertical splits
;;   3) Subtree Minimum-Size Invariant (`MIN_W = 64px`, `MIN_H = 48px`, `w >= min_w_px`, `h >= min_h_px`)
;;      preserved across all 2D splits, arbitrary out-of-bounds divider drags (`0..16384`), and resizes
;;   4) 2D Coordinate-Adjacency Directional Focus Navigation (`focus_direction_2d` Left/Right/Up/Down)
;;      proving transition strictly to a distinct live leaf on `active_tab` (`4px` shared divider +
;;      strict orthogonal interval overlap + perpendicular `focus_anchor_{x,y}` memory)
;;   5) Busy AI coding-agent (`claude`/`codex`/`gemini`/`aider`) close confirmation modal guard,
;;      sustained 3,000ms work / 1,500ms idle notification FSM (`d29c6b7`), last-pane `session.json`
;;      freeze guard (`f952019`), and mouse button grab hygiene (`95dc308`)


(spec rhifill_core
  (include "spec/01_schema.sexp")
  (include "spec/02_invariants.sexp")
  (include "spec/03_tree_topology.sexp")
  (include "spec/04_tree_geometry.sexp")
  (include "spec/05_focus_and_input.sexp")
  (include "spec/06_agent_and_session.sexp")
  (include "spec/07_kernel_and_protocol.sexp"))
