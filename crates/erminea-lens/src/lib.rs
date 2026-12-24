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

    #[test]
    fn combinators_cstr_padded_u8_except_and_repeat_until_end() {
        // 1. Disjoint alt with known tags + u8_except catch-all + repeat_until_end inside length_prefixed + cstr_padded
        let valid = r#"
(lens_module tlv_demo
  (lens TlvItem (alt
    (branch Put (seq (_t (const_u8 1)) (v u16_le)))
    (branch Del (seq (_t (const_u8 2)) (k u8)))
    (branch Unknown (seq (tag (u8_except (1 2))) (payload (dep_slice u8 (max_len 32)))))))
  (lens Packet (seq
    (name (cstr_padded 16))
    (items (length_prefixed u16_le (repeat_until_end (max_count 8) TlvItem))))))
"#;
        let (checked, hdr, proof) =
            compile_lens_source_to_c11_with_solver(valid, run_bitwuzla).expect("prove valid tlv");
        assert_eq!(checked.summary.alts, 1);
        assert!(proof.alt_pair_checks >= 3);
        assert!(hdr.contains("memchr("));
        assert!(hdr.contains("tlv_demo_packet_parse_exact"));
        assert!(hdr.contains("tlv_demo_packet_canon_in_place"));

        // 2. Forgetting tag 2 in u8_except must fail QF_ABV disjointness!
        let overlap = r#"
(lens_module bad_tlv
  (lens TlvItem (alt
    (branch Put (seq (_t (const_u8 1)) (v u16_le)))
    (branch Del (seq (_t (const_u8 2)) (k u8)))
    (branch Unknown (seq (tag (u8_except (1))) (payload (dep_slice u8 (max_len 32))))))))
"#;
        let err = compile_lens_source_to_c11_with_solver(overlap, run_bitwuzla).unwrap_err();
        assert!(err.contains("Del") && err.contains("Unknown"), "got: {err}");

        // 3. repeat_until_end rejects zero-byte element (termination)
        let zero_elem = r#"(lens_module m (lens Z (repeat_until_end (max_count 4) wire_offset)))"#;
        let err2 = check_lens_module(parse_lens_module(zero_elem).unwrap()).unwrap_err();
        assert!(err2.contains("at least 1 byte"), "got: {err2}");

        // 4. repeat_until_end rejects non-trailing seq placement unless wrapped in length_prefixed
        let mid_seq = r#"(lens_module m (lens S (seq (items (repeat_until_end (max_count 4) u8)) (tail u8))))"#;
        let err3 = check_lens_module(parse_lens_module(mid_seq).unwrap()).unwrap_err();
        assert!(err3.contains("must be last"), "got: {err3}");
        assert!(err3.contains("length_prefixed"), "got: {err3}");

        // 5. int_except rejects excluding entire scalar domain
        let full_excl = r#"(lens_module m (lens X (int_except u8 (0 1 2 3 4 5))))"#;
        assert!(check_lens_module(parse_lens_module(full_excl).unwrap()).is_ok());
        let all_u8 = (0..=255)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let excl_all = format!("(lens_module m (lens X (u8_except ({all_u8}))))");
        let err4 = check_lens_module(parse_lens_module(&excl_all).unwrap()).unwrap_err();
        assert!(err4.contains("excludes all values"), "got: {err4}");
    }
}
