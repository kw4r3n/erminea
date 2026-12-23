//! `erminea-ctrl`: Minimal pure-`std` lifecycle, resource-lifetime (`hold`/`scope`),
//! and exhaustive policy-table generator emitting freestanding C11 single headers.
//!
//! Intentionally decoupled from `erminea-ir` and `erminea-judge`: `.ctrl.ermn` specs are
//! structurally checked (tree/LCA, `on_fail` DAG, `<= 64B` params, policy completeness,
//! and optional BFS deadlock/reachability via `erminea_spec::check_protocol`), NOT Bitwuzla SMT proved.

pub mod ast;
pub mod check;
pub mod codegen_c11;

pub use ast::{load_ctrl_spec_from_path, parse_ctrl_spec, CtrlSpec};
pub use check::{check_ctrl_spec, CheckedCtrl, CtrlSummary, MAX_PARAMS_BYTES};
pub use codegen_c11::emit_ctrl_c11_header;

use std::path::Path;

pub fn compile_ctrl_source_to_c11(src: &str) -> Result<(CheckedCtrl, String), String> {
    let spec = parse_ctrl_spec(src)?;
    let checked = check_ctrl_spec(spec)?;
    let hdr = emit_ctrl_c11_header(&checked);
    Ok((checked, hdr))
}

pub fn compile_ctrl_path_to_c11(path: &Path) -> Result<(CheckedCtrl, String), String> {
    let spec = load_ctrl_spec_from_path(path)?;
    let checked = check_ctrl_spec(spec)?;
    let hdr = emit_ctrl_c11_header(&checked);
    Ok((checked, hdr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_curly_blocks() {
        let src = "(ctrl x (env E) (region r (initial A) (state A (policy (k { 1 })))))";
        let err = parse_ctrl_spec(src).unwrap_err();
        assert!(err.contains("pure S-expressions"), "got: {err}");
    }

    #[test]
    fn rejects_on_fail_cycle() {
        let src = r#"
(ctrl cyc (env E)
  (region r (initial Idle)
    (state Idle)
    (state A (hold h1 i32 (acquire acq) (release rel) (on_fail B)))
    (state B (hold h2 i32 (acquire acq) (release rel) (on_fail A)))))
"#;
        let err = compile_ctrl_source_to_c11(src).unwrap_err();
        assert!(err.contains("cycle"), "got: {err}");
    }

    #[test]
    fn rejects_missing_policy_field() {
        let src = r#"
(ctrl pol (env E)
  (policy (accepts_text bool))
  (region r (initial A)
    (state A (policy (accepts_text true)))
    (state B)))
"#;
        let err = compile_ctrl_source_to_c11(src).unwrap_err();
        assert!(err.contains("missing one or more required policy"), "got: {err}");
    }

    #[test]
    fn rejects_oversized_params() {
        let src = r#"
(ctrl big (env E)
  (region r (initial A)
    (state A)
    (state B (params
      (a u64) (b u64) (c u64) (d u64)
      (e u64) (f u64) (g u64) (h u64) (i u8)))))
"#;
        let err = compile_ctrl_source_to_c11(src).unwrap_err();
        assert!(err.contains("exceeds 64-byte"), "got: {err}");
    }

    #[test]
    fn rejects_bfs_deadlock_and_unreachable() {
        let dead = r#"
(ctrl dl (env E)
  (region r (initial A)
    (state A)
    (state B)
    (transitions
      (trans go_b (from A) (to B)))))
"#;
        let err = compile_ctrl_source_to_c11(dead).unwrap_err();
        assert!(err.contains("deadlock"), "got: {err}");

        let unreach = r#"
(ctrl ur (env E)
  (region r (initial A)
    (state A)
    (state B)
    (transitions
      (trans stay (from A) (to A)))))
"#;
        let err = compile_ctrl_source_to_c11(unreach).unwrap_err();
        assert!(err.contains("unreachable"), "got: {err}");
    }
}
