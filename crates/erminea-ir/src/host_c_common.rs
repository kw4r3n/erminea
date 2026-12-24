//! Shared C11 helpers for `action_codegen`, `host_proc_c`, and `host_proto_c`.

use erminea_spec::host_proto::HostColumnGroup;
use erminea_spec::ColDomain;
use std::fmt::Write as _;

pub(crate) fn find_group_for_field<'a>(
    groups: &'a [HostColumnGroup],
    field: &str,
) -> &'a HostColumnGroup {
    groups
        .iter()
        .find(|g| g.fields.iter().any(|f| f == field))
        .expect("validated group partition must cover every field")
}

pub(crate) fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return s;
        }
        let mut depth = 0i32;
        let mut wraps_all = true;
        let mut in_str: Option<u8> = None;
        let mut escaped = false;
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == q {
                    in_str = None;
                }
                continue;
            }
            if b == b'"' || b == b'\'' {
                in_str = Some(b);
            } else if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 && i + 1 < bytes.len() {
                    wraps_all = false;
                    break;
                }
            }
        }
        if wraps_all && depth == 0 && in_str.is_none() {
            s = &s[1..s.len() - 1];
        } else {
            return s;
        }
    }
}

pub(crate) fn emit_c11_domains(
    out: &mut String,
    guard_kind: &str,
    prefix: &str,
    domains: &[ColDomain],
) {
    if domains.is_empty() {
        return;
    }
    let prefix_up = prefix.to_uppercase();
    let _ = writeln!(out, "#ifndef ERMINEA_{guard_kind}_{prefix_up}_DEFINED");
    let _ = writeln!(out, "#define ERMINEA_{guard_kind}_{prefix_up}_DEFINED");
    for dom in domains {
        match dom {
            ColDomain::Enum { name, variants } => {
                let _ = writeln!(out, "typedef enum {{");
                for (i, v) in variants.iter().enumerate() {
                    let _ = writeln!(out, "    {prefix_up}_{name}_{v} = {i}u,");
                }
                let _ = writeln!(out, "}} {prefix}_{name}_t;\n");
            }
            ColDomain::Bitflags {
                name,
                flags,
                all_mask,
            } => {
                let is_u64 = *all_mask > u32::MAX as u64;
                let (cty, suf) = if is_u64 {
                    ("uint64_t", "ull")
                } else {
                    ("uint32_t", "u")
                };
                let _ = writeln!(out, "typedef {cty} {prefix}_{name}_t;");
                let _ = writeln!(out, "#define {prefix_up}_{name}_NONE (({cty})0{suf})");
                for (f, bit) in flags {
                    let _ = writeln!(out, "#define {prefix_up}_{name}_{f} (({cty}){bit}{suf})");
                }
                let _ = writeln!(out, "#define {prefix_up}_{name}_ALL (({cty}){all_mask}{suf})\n");
            }
        }
    }
    let _ = writeln!(out, "#endif /* ERMINEA_{guard_kind}_{prefix_up}_DEFINED */\n");
}

pub(crate) fn emit_cxx_compat_open(out: &mut String, need_restrict: bool) {
    out.push_str("#ifdef __cplusplus\n");
    if need_restrict {
        out.push_str("#ifndef restrict\n");
        out.push_str("#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)\n");
        out.push_str("#define restrict __restrict\n");
        out.push_str("#else\n");
        out.push_str("#define restrict\n");
        out.push_str("#endif\n");
        out.push_str("#define ERMINEA_PRIV_UNDEF_RESTRICT 1\n");
        out.push_str("#endif\n");
    }
    out.push_str("extern \"C\" {\n#endif\n\n");
}

pub(crate) fn emit_cxx_compat_close(out: &mut String, need_restrict: bool) {
    out.push_str("#ifdef __cplusplus\n}\n");
    if need_restrict {
        out.push_str("#ifdef ERMINEA_PRIV_UNDEF_RESTRICT\n");
        out.push_str("#undef restrict\n");
        out.push_str("#undef ERMINEA_PRIV_UNDEF_RESTRICT\n");
        out.push_str("#endif\n");
    }
    out.push_str("#endif\n");
}
