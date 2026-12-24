//! `erminea-lens`: Experimental pure-`std` bounded quotient lens compiler generating
//! freestanding C11 single headers with `QF_ABV` SMT proof obligations.
//!
//! Intentionally depends only on `erminea-spec` (zero dependency on `erminea-ir` or
//! `erminea-judge`). Callers supply a Bitwuzla/Z3 runner closure via
//! [`compile_lens_source_to_c11_with_solver`] or [`compile_lens_path_to_c11_with_solver`].

pub mod ast;
pub mod check;
pub mod codegen_c11;
pub mod smt;

pub use ast::{
    load_lens_module_from_path, parse_lens_module, AltBranch, Endian, LengthCodec,
    LensBitflagsDef, LensDef, LensEnumDef, LensExpr, LensModule, ScalarKind, SeqField, UIntRepr,
};
pub use check::{
    accepts_wire_exact, accepts_wire_prefix, check_lens_module, CheckedLensModule, LensMetrics,
    LensSummary, MAX_FRAME_BYTES, MAX_VALUE_STRUCT_BYTES,
};
pub use codegen_c11::emit_lens_c11_header;
pub use smt::{
    build_lens_smt_obligations, prove_lens_obligations, LensProofSummary, LensSmtObligation,
    LensSmtReply,
};

use std::path::Path;

pub fn compile_lens_source_to_c11_with_solver<F>(
    src: &str,
    run_smt: F,
) -> Result<(CheckedLensModule, String, LensProofSummary), String>
where
    F: FnMut(&str) -> LensSmtReply,
{
    let module = parse_lens_module(src)?;
    let checked = check_lens_module(module)?;
    let proof = prove_lens_obligations(&checked, run_smt)?;
    let hdr = emit_lens_c11_header(&checked);
    Ok((checked, hdr, proof))
}

pub fn compile_lens_path_to_c11_with_solver<F>(
    path: &Path,
    run_smt: F,
) -> Result<(CheckedLensModule, String, LensProofSummary), String>
where
    F: FnMut(&str) -> LensSmtReply,
{
    let module = load_lens_module_from_path(path)?;
    let checked = check_lens_module(module)?;
    let proof = prove_lens_obligations(&checked, run_smt)?;
    let hdr = emit_lens_c11_header(&checked);
    Ok((checked, hdr, proof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    fn run_bitwuzla(smt2: &str) -> LensSmtReply {
        let mut child = match Command::new("bitwuzla")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return LensSmtReply::Error(format!("spawn bitwuzla: {e}")),
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(smt2.as_bytes());
        }
        let out = match child.wait_with_output() {
            Ok(o) => o,
            Err(e) => return LensSmtReply::Error(format!("wait bitwuzla: {e}")),
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let first = stdout.lines().next().unwrap_or("").trim();
        match first {
            "unsat" => LensSmtReply::Unsat,
            "sat" => {
                let model = stdout.lines().skip(1).collect::<Vec<_>>().join(" ");
                LensSmtReply::Sat { model }
            }
            _ => LensSmtReply::Error(format!(
                "unexpected solver output (exit {:?}): {stdout}{}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            )),
        }
    }

    #[test]
    fn rejects_ascii_ws_and_recursive_cycle_and_size_overflow() {
        let ws = r#"(lens_module m (lens L (seq (_w (ascii_ws (min 0) (max 2) (default " "))) (x u8))))"#;
        assert!(parse_lens_module(ws).unwrap_err().contains("ascii_ws"));

        let cyc = r#"(lens_module m (lens A (seq (b B))) (lens B (seq (a A))))"#;
        let err = check_lens_module(parse_lens_module(cyc).unwrap()).unwrap_err();
        assert!(err.contains("cycle"), "got: {err}");

        let huge_wire = r#"(lens_module m (lens H (dep_array u16_le (max_count 65535) (dep_slice u16_le (max_len 65535)))))"#;
        let err2 = check_lens_module(parse_lens_module(huge_wire).unwrap()).unwrap_err();
        assert!(err2.contains("MAX_FRAME_BYTES"), "got: {err2}");

        let huge_struct = r#"(lens_module m (lens H (dep_array u16_le (max_count 10000) u64_le)))"#;
        let err3 = check_lens_module(parse_lens_module(huge_struct).unwrap()).unwrap_err();
        assert!(err3.contains("MAX_VALUE_STRUCT_BYTES"), "got: {err3}");
    }

    #[test]
    fn rejects_invalid_quotient_default_and_non_constant_quotient() {
        let bad_def = r#"(lens_module m (lens Q (seq (_q (quotient (u8_in 1 3) (default_hex "04"))) (x u8))))"#;
        let err = check_lens_module(parse_lens_module(bad_def).unwrap()).unwrap_err();
        assert!(err.contains("default bytes are not accepted"), "got: {err}");

        let bad_len = r#"(lens_module m (lens Q (seq (_q (quotient (bytes 1) (default "AB"))) (x u8))))"#;
        let err2 = check_lens_module(parse_lens_module(bad_len).unwrap()).unwrap_err();
        assert!(err2.contains("default length"), "got: {err2}");
    }

    #[test]
    fn qf_abv_catches_proper_prefix_and_long_prefix_collisions() {
        let prefix_ambig = r#"
(lens_module m
  (lens P (alt
    (branch Short (const_bytes "AB"))
    (branch Long  (const_bytes "ABCD")))))
"#;
        let err = compile_lens_source_to_c11_with_solver(prefix_ambig, run_bitwuzla).unwrap_err();
        assert!(err.contains("Short") && err.contains("Long"), "got: {err}");

        let long_ambig = r#"
(lens_module m
  (lens P (alt
    (branch A (seq (_p (const_bytes "/tracking/trackers/1/pos")) (x u32_be)))
    (branch B (seq (_p (const_bytes "/tracking/trackers/1/pos")) (y u16_be))))))
"#;
        let err2 = compile_lens_source_to_c11_with_solver(long_ambig, run_bitwuzla).unwrap_err();
        assert!(err2.contains("A") && err2.contains("B"), "got: {err2}");
    }

    #[test]
    fn qf_abv_proves_over_16b_prefix_and_dynamic_dep_slice_disjointness() {
        let valid = r#"
(lens_module m
  (lens OscLike (alt
    (branch T1 (seq (_p (const_bytes "/tracking/trackers/1/pos")) (x f32_be_finite)))
    (branch T2 (seq (_p (const_bytes "/tracking/trackers/2/pos")) (x f32_be_finite)))))
  (lens DynTag (alt
    (branch Alg1 (seq (k (dep_slice u8 (max_len 32))) (_a (const_u8 1)) (v u16_le)))
    (branch Alg2 (seq (k (dep_slice u8 (max_len 32))) (_a (const_u8 2)) (v u32_le))))))
"#;
        let (checked, hdr, proof) =
            compile_lens_source_to_c11_with_solver(valid, run_bitwuzla).expect("prove valid");
        assert_eq!(checked.summary.alts, 2);
        assert_eq!(proof.alt_pair_checks, 2);
        assert!(hdr.contains("m_osc_like_parse_exact"));
        assert!(hdr.contains("m_dyn_tag_canon_in_place"));
    }
}
