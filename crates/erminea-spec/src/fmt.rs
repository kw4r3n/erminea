//! `fmt`: Lossless comment-, blank-line-, and `{ ... }`-preserving formatter for `.ermn`/`.sexp`
//! files with a built-in canonical-AST equivalence safety gate.

use crate::scalar_parse::scan_quoted_bytes as scan_quoted;
use crate::sexp::{parse_sexp_many, Sexp};

#[derive(Debug, Clone)]
enum CstNode {
    Atom(String),
    Infix(String),
    List(Vec<CstItem>),
}

#[derive(Debug, Clone)]
enum CstItem {
    Node(CstNode),
    Comment(String),
    BlankLine,
}

#[derive(Debug, Clone)]
enum RawItem {
    LParen,
    RParen,
    Atom(String),
    Infix(String),
    Comment(String),
    BlankLine,
}

fn normalize_infix_block(raw: &str) -> String {
    let inner = raw
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(raw);
    let bytes = inner.as_bytes();
    let has_comment = {
        let mut k = 0usize;
        let mut found = false;
        while k < bytes.len() {
            match bytes[k] {
                b'"' | b'\'' => {
                    let q = bytes[k];
                    let _ = scan_quoted(bytes, &mut k, q);
                }
                b';' => {
                    found = true;
                    break;
                }
                _ => k += 1,
            }
        }
        found
    };

    if has_comment {
        let mut lines: Vec<String> = Vec::new();
        let mut in_quote: Option<char> = None;
        let mut cur = String::new();
        let mut chars = inner.char_indices().peekable();
        let mut at_line_start = true;
        while let Some((pos, ch)) = chars.next() {
            if let Some(q) = in_quote {
                cur.push(ch);
                if ch == '\\' {
                    if let Some((_, esc)) = chars.next() {
                        cur.push(esc);
                    }
                    continue;
                }
                if ch == q {
                    in_quote = None;
                }
                continue;
            }
            if ch == ';' {
                at_line_start = false;
                let rest = &inner[pos..];
                let end_rel = rest.find('\n').unwrap_or(rest.len());
                cur.push_str(&rest[..end_rel]);
                while let Some(&(next_pos, _)) = chars.peek() {
                    if next_pos < pos + end_rel {
                        chars.next();
                    } else {
                        break;
                    }
                }
                continue;
            }
            if ch == '\n' {
                let end_trimmed = cur.trim_end().to_string();
                if !end_trimmed.is_empty() {
                    lines.push(end_trimmed);
                }
                cur.clear();
                at_line_start = true;
                continue;
            }
            if at_line_start && ch.is_ascii_whitespace() {
                continue;
            }
            at_line_start = false;
            if ch == '"' || ch == '\'' {
                in_quote = Some(ch);
            }
            cur.push(ch);
        }
        let end_trimmed = cur.trim_end().to_string();
        if !end_trimmed.is_empty() {
            lines.push(end_trimmed);
        }
        if lines.is_empty() {
            return "{}".to_string();
        }
        let mut out = String::from("{\n");
        for l in lines {
            out.push_str(&l);
            out.push('\n');
        }
        out.push('}');
        return out;
    }

    let mut out = String::with_capacity(inner.len() + 4);
    let mut i = 0usize;
    let mut pending_space = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            i += 1;
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        if b == b'"' || b == b'\'' {
            let start = i;
            let _ = scan_quoted(bytes, &mut i, b);
            out.push_str(&inner[start..i]);
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'"' && bytes[i] != b'\'' {
            i += 1;
        }
        out.push_str(&inner[start..i]);
    }
    if out.is_empty() {
        "{}".to_string()
    } else {
        format!("{{ {out} }}")
    }
}

fn lex_raw(src: &str) -> Result<Vec<RawItem>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut items = Vec::new();
    let mut newlines_since_tok = 0usize;

    let flush_blank = |items: &mut Vec<RawItem>, nls: &mut usize| {
        if *nls >= 2 && !items.is_empty() && !matches!(items.last(), Some(RawItem::BlankLine | RawItem::LParen)) {
            items.push(RawItem::BlankLine);
        }
        *nls = 0;
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            newlines_since_tok += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        flush_blank(&mut items, &mut newlines_since_tok);

        if b == b';' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let text = src[start..i].trim_end().to_string();
            items.push(RawItem::Comment(text));
            continue;
        }
        if b == b'(' {
            items.push(RawItem::LParen);
            i += 1;
            continue;
        }
        if b == b')' {
            items.push(RawItem::RParen);
            i += 1;
            continue;
        }
        if b == b'{' {
            let start = i;
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b';' => {
                        while i < bytes.len() && bytes[i] != b'\n' {
                            i += 1;
                        }
                    }
                    b'"' | b'\'' => {
                        let q = bytes[i];
                        scan_quoted(bytes, &mut i, q)?;
                    }
                    b'{' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            if depth != 0 {
                return Err("unclosed `{` infix block".to_string());
            }
            items.push(RawItem::Infix(normalize_infix_block(&src[start..i])));
            continue;
        }
        if b == b'"' || b == b'\'' {
            let start = i;
            scan_quoted(bytes, &mut i, b)?;
            items.push(RawItem::Atom(src[start..i].to_string()));
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b'{' | b'}' | b';' | b'"' | b'\'') {
                break;
            }
            i += 1;
        }
        items.push(RawItem::Atom(src[start..i].to_string()));
    }
    Ok(items)
}

fn parse_cst_list(raw: &[RawItem], pos: &mut usize) -> Result<Vec<CstItem>, String> {
    let mut out = Vec::new();
    while let Some(tok) = raw.get(*pos) {
        match tok {
            RawItem::RParen => {
                *pos += 1;
                return Ok(out);
            }
            RawItem::LParen => {
                *pos += 1;
                let children = parse_cst_list(raw, pos)?;
                out.push(CstItem::Node(CstNode::List(children)));
            }
            RawItem::Atom(s) => {
                *pos += 1;
                out.push(CstItem::Node(CstNode::Atom(s.clone())));
            }
            RawItem::Infix(s) => {
                *pos += 1;
                out.push(CstItem::Node(CstNode::Infix(s.clone())));
            }
            RawItem::Comment(s) => {
                *pos += 1;
                out.push(CstItem::Comment(s.clone()));
            }
            RawItem::BlankLine => {
                *pos += 1;
                out.push(CstItem::BlankLine);
            }
        }
    }
    Err("unclosed `(`".to_string())
}

fn parse_cst_top(raw: &[RawItem]) -> Result<Vec<CstItem>, String> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while let Some(tok) = raw.get(pos) {
        match tok {
            RawItem::LParen => {
                pos += 1;
                let children = parse_cst_list(raw, &mut pos)?;
                out.push(CstItem::Node(CstNode::List(children)));
            }
            RawItem::RParen => return Err("unexpected `)`".to_string()),
            RawItem::Atom(s) => {
                pos += 1;
                out.push(CstItem::Node(CstNode::Atom(s.clone())));
            }
            RawItem::Infix(s) => {
                pos += 1;
                out.push(CstItem::Node(CstNode::Infix(s.clone())));
            }
            RawItem::Comment(s) => {
                pos += 1;
                out.push(CstItem::Comment(s.clone()));
            }
            RawItem::BlankLine => {
                pos += 1;
                out.push(CstItem::BlankLine);
            }
        }
    }
    Ok(out)
}

fn is_block_head(head: &str) -> bool {
    matches!(
        head,
        "spec"
            | "host_spec"
            | "schedule"
            | "host_schedule"
            | "table"
            | "foreign_table"
            | "kernel"
            | "kernel_template"
            | "kernel_schedule"
            | "pipeline"
            | "protocol"
            | "single_owner"
            | "proc"
            | "pass"
            | "action"
            | "stencil_2d"
            | "layout"
            | "cond"
            | "match"
            | "for"
    )
}

fn format_flat(node: &CstNode, max_budget: usize) -> Option<String> {
    match node {
        CstNode::Atom(s) => Some(s.clone()),
        CstNode::Infix(s) => (!s.contains('\n')).then(|| s.clone()),
        CstNode::List(items) => {
            if let Some(CstItem::Node(CstNode::Atom(head))) = items.first() {
                if is_block_head(head) && items.len() > 2 {
                    return None;
                }
            }
            let mut buf = String::from("(");
            let mut first = true;
            for item in items {
                match item {
                    CstItem::Comment(_) | CstItem::BlankLine => return None,
                    CstItem::Node(child) => {
                        if !first {
                            buf.push(' ');
                        }
                        first = false;
                        let part = format_flat(child, max_budget)?;
                        if buf.len() + part.len() + 1 > max_budget {
                            return None;
                        }
                        buf.push_str(&part);
                    }
                }
            }
            buf.push(')');
            Some(buf)
        }
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn render_infix(out: &mut String, s: &str, indent: usize) {
    if !s.contains('\n') {
        out.push_str(s);
        return;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut line_starts = vec![0usize];
    while i < bytes.len() {
        let c = bytes[i];
        if let Some(q) = in_quote {
            if c == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if c == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if c == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'"' || c == b'\'' {
            in_quote = Some(c);
        } else if c == b'\n' {
            line_starts.push(i + 1);
        }
        i += 1;
    }
    for (idx, &start) in line_starts.iter().enumerate() {
        let end = line_starts.get(idx + 1).map(|n| n - 1).unwrap_or(bytes.len());
        if idx > 0 {
            out.push('\n');
            let line_indent = if idx + 1 == line_starts.len() { indent } else { indent + 2 };
            push_indent(out, line_indent);
        }
        out.push_str(&s[start..end]);
    }
}

fn render_node(out: &mut String, node: &CstNode, indent: usize) {
    const MAX_LINE_WIDTH: usize = 96;
    let budget = MAX_LINE_WIDTH.saturating_sub(indent);
    if let Some(flat) = format_flat(node, budget) {
        out.push_str(&flat);
        return;
    }
    match node {
        CstNode::Atom(s) => out.push_str(s),
        CstNode::Infix(s) => render_infix(out, s, indent),
        CstNode::List(items) => {
            // Trim leading/trailing blank lines inside list
            let mut start = 0usize;
            while matches!(items.get(start), Some(CstItem::BlankLine)) {
                start += 1;
            }
            let mut end = items.len();
            while end > start && matches!(items.get(end - 1), Some(CstItem::BlankLine)) {
                end -= 1;
            }
            let trimmed = &items[start..end];
            if trimmed.is_empty() {
                out.push_str("()");
                return;
            }

            out.push('(');
            let mut idx = 0usize;
            let mut header_on_first_line = false;
            if let CstItem::Node(CstNode::Atom(head)) = &trimmed[0] {
                out.push_str(head);
                idx = 1;
                header_on_first_line = true;
                if let Some(CstItem::Node(CstNode::Atom(name))) = trimmed.get(1) {
                    out.push(' ');
                    out.push_str(name);
                    idx = 2;
                }
            }

            let child_indent = indent + 2;
            let mut prev_was_comment = false;
            let mut prev_was_blank = false;
            while idx < trimmed.len() {
                match &trimmed[idx] {
                    CstItem::BlankLine => {
                        if !prev_was_blank && idx > 0 {
                            out.push('\n');
                        }
                        prev_was_blank = true;
                        prev_was_comment = false;
                    }
                    CstItem::Comment(c) => {
                        if header_on_first_line || idx > 0 {
                            out.push('\n');
                            push_indent(out, child_indent);
                        }
                        out.push_str(c);
                        prev_was_comment = true;
                        prev_was_blank = false;
                    }
                    CstItem::Node(child) => {
                        if header_on_first_line || idx > 0 {
                            out.push('\n');
                            push_indent(out, child_indent);
                        }
                        render_node(out, child, child_indent);
                        prev_was_comment = false;
                        prev_was_blank = false;
                    }
                }
                idx += 1;
            }

            if prev_was_comment {
                out.push('\n');
                push_indent(out, indent);
            }
            out.push(')');
        }
    }
}

/// Formats an `.ermn`/`.sexp` source string while preserving `;`/`;;` comments, blank-line
/// paragraph separators, and `{ ... }` infix blocks. Verifies canonical-AST identity before
/// returning `Ok`.
pub fn fmt_ermn_source(src: &str) -> Result<String, String> {
    let before = parse_sexp_many(src)?;
    let raw = lex_raw(src)?;
    let cst = parse_cst_top(&raw)?;

    let mut start = 0usize;
    while matches!(cst.get(start), Some(CstItem::BlankLine)) {
        start += 1;
    }
    let mut end = cst.len();
    while end > start && matches!(cst.get(end - 1), Some(CstItem::BlankLine)) {
        end -= 1;
    }
    let trimmed = &cst[start..end];

    let mut out = String::with_capacity(src.len() + 32);
    let mut prev_blank = false;
    for (idx, item) in trimmed.iter().enumerate() {
        match item {
            CstItem::BlankLine => {
                if !prev_blank && idx > 0 {
                    out.push('\n');
                }
                prev_blank = true;
            }
            CstItem::Comment(c) => {
                if idx > 0 {
                    out.push('\n');
                }
                out.push_str(c);
                prev_blank = false;
            }
            CstItem::Node(node) => {
                if idx > 0 {
                    out.push('\n');
                }
                render_node(&mut out, node, 0);
                prev_blank = false;
            }
        }
    }
    if !out.is_empty() {
        out.push('\n');
    }

    let after = parse_sexp_many(&out)
        .map_err(|e| format!("internal formatter error (re-parse failed): {e}"))?;
    let before_canon: Vec<String> = before.iter().map(Sexp::to_canonical_string).collect();
    let after_canon: Vec<String> = after.iter().map(Sexp::to_canonical_string).collect();
    if before_canon != after_canon {
        return Err("internal formatter error: canonical AST mismatch after formatting".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_comments_blank_lines_infix_blocks_and_is_idempotent() {
        let src = r#"
;; Header comment

(spec   demo
  ;; Table section
  (table   Items  (key id u32) (capacity 8)
    (col flags u32 (range 0 15))
    (col val f32 (range 0.0 10.0)))

  ;; Kernel section
  (kernel   step  (table Items)
    (update val {  let   x = val   + 1.0  in   x * 2.0  }))
)
"#;
        let once = fmt_ermn_source(src).expect("format once");
        assert!(once.contains(";; Header comment"));
        assert!(once.contains(";; Table section"));
        assert!(once.contains(";; Kernel section"));
        assert!(once.contains("{ let x = val + 1.0 in x * 2.0 }"));
        assert!(once.contains("\n\n  ;; Kernel section\n"));
        let twice = fmt_ermn_source(&once).expect("format twice");
        assert_eq!(once, twice, "formatter must be idempotent");
    }

    #[test]
    fn rejects_invalid_syntax_and_preserves_multiline_commented_infix() {
        assert!(fmt_ermn_source("(spec broken").is_err());
        let src = "(expr { a\n  ; keep comment\n  + b })\n";
        let once = fmt_ermn_source(src).expect("format multiline infix");
        assert!(once.contains("; keep comment"));
        let twice = fmt_ermn_source(&once).expect("reformat multiline infix");
        assert_eq!(once, twice);
    }

    #[test]
    fn preserves_utf8_and_apostrophe_comments_inside_infix_block_idempotently() {
        let src = "(expr { a\n  ; 日本語コメント\n  ; don't toggle quote\n  + b })\n";
        let once = fmt_ermn_source(src).expect("format utf8/apostrophe infix");
        assert!(once.contains("; 日本語コメント"), "UTF-8 comment mojibake: {once}");
        assert!(once.contains("; don't toggle quote"), "apostrophe comment corrupted: {once}");
        let twice = fmt_ermn_source(&once).expect("reformat utf8/apostrophe infix");
        assert_eq!(once, twice, "UTF-8 infix formatting must be idempotent");
    }
}
