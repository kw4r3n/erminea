//! Minimal zero-dependency S-expression lexer & parser with `line:col` spans and
//! 1:1 isomorphic curly-brace infix expression blocks `{ ... }` (`RFC-surface-syntax.md` §4).

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub fn fmt_loc(&self, file: Option<&str>) -> String {
        match file {
            Some(f) => format!("{f}:{}:{}", self.line, self.col),
            None => format!("{}:{}", self.line, self.col),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sexp {
    Atom(String, Span),
    List(Vec<Sexp>, Span),
}

impl Sexp {
    pub fn span(&self) -> Span {
        match self {
            Self::Atom(_, sp) | Self::List(_, sp) => *sp,
        }
    }

    pub fn err(&self, msg: impl std::fmt::Display) -> String {
        format!("{}: {msg}", self.span().fmt_loc(None))
    }

    pub fn as_atom(&self) -> Result<&str, String> {
        match self {
            Self::Atom(s, _) => Ok(s.as_str()),
            Self::List(_, sp) => Err(format!(
                "expected atom at {}:{}, found list",
                sp.line, sp.col
            )),
        }
    }

    pub fn as_list(&self) -> Result<&[Sexp], String> {
        match self {
            Self::List(items, _) => Ok(items.as_slice()),
            Self::Atom(a, sp) => Err(format!(
                "expected list at {}:{}, found atom `{a}`",
                sp.line, sp.col
            )),
        }
    }

    pub fn expect_tagged_list<'a>(&'a self, head: &str) -> Result<&'a [Sexp], String> {
        let items = self.as_list()?;
        let Some(first) = items.first() else {
            let sp = self.span();
            return Err(format!(
                "expected `({head} ...)` at {}:{}, found `()`",
                sp.line, sp.col
            ));
        };
        let actual = first.as_atom()?;
        if actual != head {
            let sp = first.span();
            return Err(format!(
                "expected `({head} ...)` at {}:{}, found `({actual} ...)`",
                sp.line, sp.col
            ));
        }
        Ok(&items[1..])
    }

    /// Formats the S-expression (including any lowered `{ ... }` infix blocks) into canonical S-exp form.
    pub fn to_canonical_string(&self) -> String {
        match self {
            Self::Atom(a, _) => {
                let needs_quote = a.is_empty()
                    || a.bytes().any(|b| {
                        b.is_ascii_whitespace()
                            || b < 0x20
                            || b == 0x7F
                            || matches!(b, b'(' | b')' | b'{' | b'}' | b';' | b'"' | b'\'' | b'\\')
                    });
                if !needs_quote {
                    a.clone()
                } else {
                    let mut q = String::with_capacity(a.len() + 4);
                    q.push('"');
                    for ch in a.chars() {
                        match ch {
                            '\\' => q.push_str("\\\\"),
                            '"' => q.push_str("\\\""),
                            '\n' => q.push_str("\\n"),
                            '\r' => q.push_str("\\r"),
                            '\t' => q.push_str("\\t"),
                            '\0' => q.push_str("\\0"),
                            c if (c as u32) < 0x20 || (c as u32) == 0x7F => {
                                q.push_str(&format!("\\x{:02x}", c as u32));
                            }
                            c => q.push(c),
                        }
                    }
                    q.push('"');
                    q
                }
            }
            Self::List(items, _) => {
                let inner: Vec<String> = items.iter().map(Self::to_canonical_string).collect();
                format!("({})", inner.join(" "))
            }
        }
    }
}

#[derive(Debug, Clone)]
enum Tok {
    LParen(Span),
    RParen(Span),
    Atom(String, Span),
    InfixExpr(Sexp),
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + (b - b'a')),
        b'A'..=b'F' => Some(10 + (b - b'A')),
        _ => None,
    }
}

fn decode_escape_byte(
    bytes: &[u8],
    i: &mut usize,
    col: &mut usize,
    sp: Span,
    strict: bool,
) -> Result<u8, String> {
    let Some(&esc) = bytes.get(*i) else {
        return Err(format!("unterminated escape sequence at {}:{}", sp.line, sp.col));
    };
    *i += 1;
    *col += 1;
    match esc {
        b'n' => Ok(b'\n'),
        b'r' => Ok(b'\r'),
        b't' => Ok(b'\t'),
        b'0' => Ok(0),
        b'e' => Ok(0x1B),
        b'a' => Ok(0x07),
        b'\\' => Ok(b'\\'),
        b'\'' => Ok(b'\''),
        b'"' => Ok(b'"'),
        b'x' => {
            let (Some(&h1), Some(&h2)) = (bytes.get(*i), bytes.get(*i + 1)) else {
                return Err(format!(
                    "expected two hex digits after `\\x` at {}:{}",
                    sp.line, sp.col
                ));
            };
            let (Some(v1), Some(v2)) = (hex_val(h1), hex_val(h2)) else {
                return Err(format!(
                    "invalid hex escape `\\x{}{}` at {}:{}",
                    h1 as char, h2 as char, sp.line, sp.col
                ));
            };
            *i += 2;
            *col += 2;
            Ok((v1 << 4) | v2)
        }
        other if !strict => Ok(other),
        other => Err(format!(
            "unknown escape sequence `\\{}` at {}:{}",
            other as char, sp.line, sp.col
        )),
    }
}

fn lex_char_lit(bytes: &[u8], i: &mut usize, col: &mut usize, open_sp: Span) -> Result<u8, String> {
    let Some(&c) = bytes.get(*i) else {
        return Err(format!(
            "unterminated character literal starting at {}:{}",
            open_sp.line, open_sp.col
        ));
    };
    if c == b'\'' || c == b'\n' || c == b'\r' {
        return Err(format!(
            "empty or invalid character literal at {}:{}",
            open_sp.line, open_sp.col
        ));
    }
    let val = if c == b'\\' {
        *i += 1;
        *col += 1;
        decode_escape_byte(bytes, i, col, open_sp, true)?
    } else {
        if c >= 0x80 {
            return Err(format!(
                "character literal at {}:{} must be a single ASCII byte (0x00..0x7F) or `\\xHH` escape",
                open_sp.line, open_sp.col
            ));
        }
        *i += 1;
        *col += 1;
        c
    };
    match bytes.get(*i) {
        Some(b'\'') => {
            *i += 1;
            *col += 1;
            Ok(val)
        }
        _ => Err(format!(
            "character literal starting at {}:{} must contain exactly one byte before closing `'`",
            open_sp.line, open_sp.col
        )),
    }
}

fn lex_str_bytes(
    bytes: &[u8],
    i: &mut usize,
    line: &mut usize,
    col: &mut usize,
    open_sp: Span,
    strict_escapes: bool,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while *i < bytes.len() {
        let c = bytes[*i];
        if c == b'\\' {
            *i += 1;
            *col += 1;
            let b = decode_escape_byte(bytes, i, col, open_sp, strict_escapes)?;
            out.push(b);
            continue;
        }
        if c == b'"' {
            *i += 1;
            *col += 1;
            return Ok(out);
        }
        if c == b'\n' {
            *line += 1;
            *col = 1;
        } else {
            *col += 1;
        }
        out.push(c);
        *i += 1;
    }
    Err(format!(
        "unterminated string literal starting at {}:{}",
        open_sp.line, open_sp.col
    ))
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        if b == b'(' {
            toks.push(Tok::LParen(Span { line, col }));
            i += 1;
            col += 1;
            continue;
        }
        if b == b')' {
            toks.push(Tok::RParen(Span { line, col }));
            i += 1;
            col += 1;
            continue;
        }
        if b == b'{' {
            let open_sp = Span { line, col };
            i += 1;
            col += 1;
            let start_idx = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                let c = bytes[i];
                if c == b';' {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                        col += 1;
                    }
                    continue;
                }
                if c == b'\'' {
                    let ch_sp = Span { line, col };
                    i += 1;
                    col += 1;
                    let _ = lex_char_lit(bytes, &mut i, &mut col, ch_sp)?;
                    continue;
                }
                if c == b'"' {
                    let str_sp = Span { line, col };
                    i += 1;
                    col += 1;
                    let mut closed = false;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' && i + 1 < bytes.len() {
                            i += 2;
                            col += 2;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            i += 1;
                            col += 1;
                            closed = true;
                            break;
                        }
                        if bytes[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        i += 1;
                    }
                    if !closed {
                        return Err(format!(
                            "unterminated string inside `{{ ... }}` starting at {}:{}",
                            str_sp.line, str_sp.col
                        ));
                    }
                    continue;
                }
                if c == b'{' {
                    depth += 1;
                    i += 1;
                    col += 1;
                    continue;
                }
                if c == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        let inner_src = std::str::from_utf8(&bytes[start_idx..i]).map_err(|e| {
                            format!(
                                "invalid UTF-8 inside `{{ ... }}` at {}:{}: {e}",
                                open_sp.line, open_sp.col
                            )
                        })?;
                        let expr_sexp = parse_infix_block(inner_src, open_sp)?;
                        toks.push(Tok::InfixExpr(expr_sexp));
                        i += 1;
                        col += 1;
                        break;
                    }
                    i += 1;
                    col += 1;
                    continue;
                }
                if c == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if depth != 0 {
                return Err(format!(
                    "unclosed `{{` infix block opened at {}:{}",
                    open_sp.line, open_sp.col
                ));
            }
            continue;
        }
        if b == b'}' {
            return Err(format!("unexpected `}}` at {line}:{col}"));
        }
        if b == b'\'' {
            let start_sp = Span { line, col };
            i += 1;
            col += 1;
            let byte_val = lex_char_lit(bytes, &mut i, &mut col, start_sp)?;
            toks.push(Tok::Atom(byte_val.to_string(), start_sp));
            continue;
        }
        if b == b'"' {
            let start_sp = Span { line, col };
            i += 1;
            col += 1;
            let raw = lex_str_bytes(bytes, &mut i, &mut line, &mut col, start_sp, false)?;
            let s_val = String::from_utf8(raw).map_err(|e| {
                format!(
                    "invalid UTF-8 in string literal at {}:{}: {e}",
                    start_sp.line, start_sp.col
                )
            })?;
            toks.push(Tok::Atom(s_val, start_sp));
            continue;
        }

        let start_sp = Span { line, col };
        let start_idx = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace()
                || c == b'('
                || c == b')'
                || c == b'{'
                || c == b'}'
                || c == b';'
                || c == b'"'
                || c == b'\''
            {
                break;
            }
            i += 1;
            col += 1;
        }
        let atom = std::str::from_utf8(&bytes[start_idx..i])
            .map_err(|e| format!("invalid UTF-8 at {}:{}: {e}", start_sp.line, start_sp.col))?
            .to_string();
        toks.push(Tok::Atom(atom, start_sp));
    }

    Ok(toks)
}

/* =========================================================================
 * 1:1 Isomorphic Pratt Infix Expression Parser (`{ ... }`, RFC §4.1-4.4)
 * ========================================================================= */

#[derive(Debug, Clone, PartialEq, Eq)]
enum InfixTokKind {
    Ident(String),
    Number(String),
    Str(Vec<u8>),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Dot,
    Eq,
    Op(String),
}

#[derive(Debug, Clone)]
struct InfixTok {
    kind: InfixTokKind,
    sp: Span,
}

fn lex_infix(src: &str, base_sp: Span) -> Result<Vec<InfixTok>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = base_sp.line;
    let mut col = base_sp.col + 1;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        let sp = Span { line, col };

        // 3-char operators
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"==>" {
            out.push(InfixTok {
                kind: InfixTokKind::Op("==>".to_string()),
                sp,
            });
            i += 3;
            col += 3;
            continue;
        }
        // 2-char operators
        if i + 2 <= bytes.len() {
            let two = &bytes[i..i + 2];
            if matches!(
                two,
                b"<<" | b">>" | b"<=" | b">=" | b"==" | b"!=" | b"&&" | b"||" | b"=>"
            ) {
                let s = std::str::from_utf8(two).unwrap().to_string();
                out.push(InfixTok {
                    kind: InfixTokKind::Op(s),
                    sp,
                });
                i += 2;
                col += 2;
                continue;
            }
        }
        // Single-char delimiters
        match b {
            b'(' => {
                out.push(InfixTok { kind: InfixTokKind::LParen, sp });
                i += 1;
                col += 1;
                continue;
            }
            b')' => {
                out.push(InfixTok { kind: InfixTokKind::RParen, sp });
                i += 1;
                col += 1;
                continue;
            }
            b'[' => {
                out.push(InfixTok { kind: InfixTokKind::LBracket, sp });
                i += 1;
                col += 1;
                continue;
            }
            b']' => {
                out.push(InfixTok { kind: InfixTokKind::RBracket, sp });
                i += 1;
                col += 1;
                continue;
            }
            b'{' => {
                out.push(InfixTok { kind: InfixTokKind::LBrace, sp });
                i += 1;
                col += 1;
                continue;
            }
            b'}' => {
                out.push(InfixTok { kind: InfixTokKind::RBrace, sp });
                i += 1;
                col += 1;
                continue;
            }
            b',' => {
                out.push(InfixTok { kind: InfixTokKind::Comma, sp });
                i += 1;
                col += 1;
                continue;
            }
            b'=' => {
                out.push(InfixTok { kind: InfixTokKind::Eq, sp });
                i += 1;
                col += 1;
                continue;
            }
            b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'~' | b'!' | b'<' | b'>' => {
                out.push(InfixTok {
                    kind: InfixTokKind::Op((b as char).to_string()),
                    sp,
                });
                i += 1;
                col += 1;
                continue;
            }
            _ => {}
        }

        // Byte character literal (`'A'`, `'\n'`, `'\x1B'`)
        if b == b'\'' {
            i += 1;
            col += 1;
            let byte_val = lex_char_lit(bytes, &mut i, &mut col, sp)?;
            out.push(InfixTok {
                kind: InfixTokKind::Number(byte_val.to_string()),
                sp,
            });
            continue;
        }

        // Byte/UTF-8 string literal (`"file://"`, `"split_right"`, `"\x1b["`)
        if b == b'"' {
            i += 1;
            col += 1;
            let raw = lex_str_bytes(bytes, &mut i, &mut line, &mut col, sp, true)?;
            out.push(InfixTok {
                kind: InfixTokKind::Str(raw),
                sp,
            });
            continue;
        }

        // Numeric literal (decimal, float `0.25`, or hex `0xFF`)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                col += 2;
                let hex_start = i;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                    col += 1;
                }
                if i == hex_start {
                    return Err(format!("invalid hex literal at {}:{}", sp.line, sp.col));
                }
                let hex_str = std::str::from_utf8(&bytes[hex_start..i]).unwrap();
                let val = u64::from_str_radix(hex_str, 16)
                    .map_err(|e| format!("hex literal overflow at {}:{}: {e}", sp.line, sp.col))?;
                out.push(InfixTok {
                    kind: InfixTokKind::Number(val.to_string()),
                    sp,
                });
                continue;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                col += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                col += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                let mut exp_i = i + 1;
                if exp_i < bytes.len() && matches!(bytes[exp_i], b'+' | b'-') {
                    exp_i += 1;
                }
                if exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
                    while exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
                        exp_i += 1;
                    }
                    col += exp_i - i;
                    i = exp_i;
                }
            }
            let num_s = std::str::from_utf8(&bytes[start..i]).unwrap().to_string();
            out.push(InfixTok {
                kind: InfixTokKind::Number(num_s),
                sp,
            });
            continue;
        }

        if b == b'.' {
            out.push(InfixTok { kind: InfixTokKind::Dot, sp });
            i += 1;
            col += 1;
            continue;
        }

        // Identifier
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let id_s = std::str::from_utf8(&bytes[start..i]).unwrap().to_string();
            out.push(InfixTok {
                kind: InfixTokKind::Ident(id_s),
                sp,
            });
            continue;
        }

        return Err(format!(
            "unexpected character `{}` inside `{{ ... }}` at {}:{}",
            b as char, sp.line, sp.col
        ));
    }

    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExprFamily {
    AtomOrParen,
    Arith,
    Bitwise(&'static str),
    Cmp,
    Logic,
}

fn binop_info(op: &str) -> Option<(u8, u8, &'static str, ExprFamily)> {
    match op {
        "*" => Some((70, 71, "*", ExprFamily::Arith)),
        "/" => Some((70, 71, "/", ExprFamily::Arith)),
        "%" => Some((70, 71, "%", ExprFamily::Arith)),
        "+" => Some((60, 61, "+", ExprFamily::Arith)),
        "-" => Some((60, 61, "-", ExprFamily::Arith)),
        "<<" => Some((50, 51, "<<", ExprFamily::Bitwise("<<"))),
        ">>" => Some((50, 51, ">>", ExprFamily::Bitwise(">>"))),
        "&" => Some((50, 51, "&", ExprFamily::Bitwise("&"))),
        "^" => Some((50, 51, "^", ExprFamily::Bitwise("^"))),
        "|" => Some((50, 51, "|", ExprFamily::Bitwise("|"))),
        "==" => Some((40, 41, "==", ExprFamily::Cmp)),
        "!=" => Some((40, 41, "!=", ExprFamily::Cmp)),
        "<" => Some((40, 41, "<", ExprFamily::Cmp)),
        "<=" => Some((40, 41, "<=", ExprFamily::Cmp)),
        ">" => Some((40, 41, ">", ExprFamily::Cmp)),
        ">=" => Some((40, 41, ">=", ExprFamily::Cmp)),
        "&&" => Some((30, 31, "and", ExprFamily::Logic)),
        "||" => Some((20, 21, "or", ExprFamily::Logic)),
        "==>" | "=>" => Some((11, 10, "=>", ExprFamily::Logic)),
        _ => None,
    }
}

fn check_family_compatibility(
    op_raw: &str,
    op_fam: ExprFamily,
    child_fam: ExprFamily,
    sp: Span,
) -> Result<(), String> {
    // RFC §4.1: Bitwise operators cannot mix unparenthesized with Arith, Cmp, Logic, or a DIFFERENT bitwise operator!
    match (op_fam, child_fam) {
        (ExprFamily::Bitwise(b1), ExprFamily::Bitwise(b2)) if b1 != b2 => {
            return Err(format!(
                "ambiguous unparenthesized bitwise operators `{b2}` and `{b1}` at {}:{}; add explicit parentheses",
                sp.line, sp.col
            ));
        }
        (ExprFamily::Bitwise(_), ExprFamily::Arith | ExprFamily::Cmp | ExprFamily::Logic)
        | (ExprFamily::Arith | ExprFamily::Cmp | ExprFamily::Logic, ExprFamily::Bitwise(_)) => {
            return Err(format!(
                "unparenthesized bitwise operator mixed with `{op_raw}` at {}:{}; add explicit parentheses (RFC §4.1)",
                sp.line, sp.col
            ));
        }
        // RFC §4.1: Non-chaining comparison operators (`a < b < c` or `a == b == c` forbidden)
        (ExprFamily::Cmp, ExprFamily::Cmp) => {
            return Err(format!(
                "chained comparison operator `{op_raw}` at {}:{}; write `a < b && b < c` instead (RFC §4.1)",
                sp.line, sp.col
            ));
        }
        _ => {}
    }
    Ok(())
}

fn parse_infix_block(src: &str, open_sp: Span) -> Result<Sexp, String> {
    let toks = lex_infix(src, open_sp)?;
    if toks.is_empty() {
        return Err(format!(
            "empty `{{ }}` infix block at {}:{}",
            open_sp.line, open_sp.col
        ));
    }
    let mut pos = 0usize;
    let (expr, _fam) = parse_pratt(&toks, &mut pos, 0)?;
    if let Some(rem) = toks.get(pos) {
        return Err(format!(
            "unexpected trailing token `{:?}` inside `{{ ... }}` at {}:{}",
            rem.kind, rem.sp.line, rem.sp.col
        ));
    }
    Ok(expr)
}

fn parse_pratt(
    toks: &[InfixTok],
    pos: &mut usize,
    min_bp: u8,
) -> Result<(Sexp, ExprFamily), String> {
    let (mut lhs, mut lhs_fam) = parse_prefix_and_postfix(toks, pos)?;

    while let Some(tok) = toks.get(*pos) {
        let InfixTokKind::Op(op_str) = &tok.kind else {
            break;
        };
        let Some((l_bp, r_bp, canon_op, op_fam)) = binop_info(op_str) else {
            return Err(format!(
                "unexpected operator `{op_str}` in binary position at {}:{}",
                tok.sp.line, tok.sp.col
            ));
        };
        if l_bp < min_bp {
            break;
        }
        let op_sp = tok.sp;
        let op_raw = op_str.clone();
        *pos += 1;

        check_family_compatibility(&op_raw, op_fam, lhs_fam, op_sp)?;
        let (rhs, rhs_fam) = parse_pratt(toks, pos, r_bp)?;
        check_family_compatibility(&op_raw, op_fam, rhs_fam, op_sp)?;

        lhs = Sexp::List(
            vec![Sexp::Atom(canon_op.to_string(), op_sp), lhs, rhs],
            op_sp,
        );
        lhs_fam = op_fam;
    }

    Ok((lhs, lhs_fam))
}

fn parse_prefix_and_postfix(
    toks: &[InfixTok],
    pos: &mut usize,
) -> Result<(Sexp, ExprFamily), String> {
    let Some(tok) = toks.get(*pos) else {
        let sp = toks
            .last()
            .map(|t| t.sp)
            .unwrap_or(Span { line: 1, col: 1 });
        return Err(format!(
            "unexpected end of `{{ ... }}` expression at {}",
            sp.fmt_loc(None)
        ));
    };
    let sp = tok.sp;

    let mut base = match &tok.kind {
        InfixTokKind::Number(n) => {
            *pos += 1;
            Sexp::Atom(n.clone(), sp)
        }
        InfixTokKind::Str(raw) => {
            *pos += 1;
            let printable_utf8 = std::str::from_utf8(raw)
                .ok()
                .filter(|_| !raw.iter().any(|&b| b < 0x20 || b == 0x7F));
            if let Some(utf8_s) = printable_utf8 {
                Sexp::List(
                    vec![
                        Sexp::Atom("str".to_string(), sp),
                        Sexp::Atom(utf8_s.to_string(), sp),
                    ],
                    sp,
                )
            } else {
                let mut hex_s = String::with_capacity(raw.len() * 2);
                for &b in raw {
                    hex_s.push_str(&format!("{b:02x}"));
                }
                Sexp::List(
                    vec![
                        Sexp::Atom("bytes_hex".to_string(), sp),
                        Sexp::Atom(hex_s, sp),
                    ],
                    sp,
                )
            }
        }
        InfixTokKind::LParen => {
            *pos += 1;
            let (inner, _) = parse_pratt(toks, pos, 0)?;
            match toks.get(*pos) {
                Some(InfixTok {
                    kind: InfixTokKind::RParen,
                    ..
                }) => {
                    *pos += 1;
                }
                _ => {
                    return Err(format!(
                        "unclosed `(` inside `{{ ... }}` opened at {}:{}",
                        sp.line, sp.col
                    ))
                }
            }
            // Explicit parentheses seal operator-family ambiguity!
            inner
        }
        InfixTokKind::Op(op) if op == "-" || op == "!" || op == "~" => {
            let u_op = op.clone();
            *pos += 1;
            // Negative numeric literal `-42` / `-0.25` stays a single literal atom!
            if u_op == "-" {
                if let Some(InfixTok {
                    kind: InfixTokKind::Number(num),
                    ..
                }) = toks.get(*pos)
                {
                    let lit = format!("-{num}");
                    *pos += 1;
                    return Ok((Sexp::Atom(lit, sp), ExprFamily::AtomOrParen));
                }
            }
            let (operand, op_fam) = parse_prefix_and_postfix(toks, pos)?;
            if u_op == "~" {
                let _ = op_fam;
                return Ok((
                    Sexp::List(vec![Sexp::Atom("~".to_string(), sp), operand], sp),
                    ExprFamily::AtomOrParen,
                ));
            }
            let head = if u_op == "-" { "neg" } else { "not" };
            return Ok((
                Sexp::List(vec![Sexp::Atom(head.to_string(), sp), operand], sp),
                ExprFamily::AtomOrParen,
            ));
        }
        InfixTokKind::Ident(id) if id == "let" => {
            // Pure lexical binding inside `{ ... }`: `let x = e1 in body` -> `(let ((x e1)) body)`
            *pos += 1;
            let Some(InfixTok {
                kind: InfixTokKind::Ident(var_name),
                sp: vsp,
            }) = toks.get(*pos).cloned()
            else {
                let err_sp = toks.get(*pos).map(|t| t.sp).unwrap_or(sp);
                return Err(format!(
                    "expected variable name after `let` at {}",
                    err_sp.fmt_loc(None)
                ));
            };
            *pos += 1;
            expect_infix_tok(toks, pos, &InfixTokKind::Eq, "`=` after `let <var>`", vsp)?;
            let (val_e, _) = parse_pratt(toks, pos, 0)?;
            match toks.get(*pos) {
                Some(InfixTok {
                    kind: InfixTokKind::Ident(kw),
                    ..
                }) if kw == "in" => {
                    *pos += 1;
                }
                Some(t) => {
                    return Err(format!(
                        "expected `in` after `let {var_name} = <expr>` at {}, found `{:?}`",
                        t.sp.fmt_loc(None),
                        t.kind
                    ));
                }
                None => {
                    return Err(format!(
                        "expected `in <body>` after `let {var_name} = <expr>` at {}",
                        sp.fmt_loc(None)
                    ));
                }
            }
            let (body_e, _) = parse_pratt(toks, pos, 0)?;
            return Ok((
                Sexp::List(
                    vec![
                        Sexp::Atom("let".to_string(), sp),
                        Sexp::List(
                            vec![Sexp::List(
                                vec![Sexp::Atom(var_name, vsp), val_e],
                                vsp,
                            )],
                            vsp,
                        ),
                        body_e,
                    ],
                    sp,
                ),
                ExprFamily::AtomOrParen,
            ));
        }
        InfixTokKind::Ident(id) if id == "if" => {
            // Mandatory-else pure conditional: `if <cond> { <then> } else { <else> }` -> `(if cond then else)`
            *pos += 1;
            let (cond_e, _) = parse_pratt(toks, pos, 0)?;
            expect_infix_tok(toks, pos, &InfixTokKind::LBrace, "`{` after `if <cond>`", sp)?;
            let (then_e, _) = parse_pratt(toks, pos, 0)?;
            expect_infix_tok(toks, pos, &InfixTokKind::RBrace, "`}` after `if` then-branch", sp)?;
            match toks.get(*pos) {
                Some(InfixTok {
                    kind: InfixTokKind::Ident(kw),
                    ..
                }) if kw == "else" => {
                    *pos += 1;
                }
                _ => {
                    return Err(format!(
                        "`if` expression at {}:{} requires an explicit `else {{ ... }}` branch (RFC §4.3)",
                        sp.line, sp.col
                    ))
                }
            }
            expect_infix_tok(toks, pos, &InfixTokKind::LBrace, "`{` after `else`", sp)?;
            let (else_e, _) = parse_pratt(toks, pos, 0)?;
            expect_infix_tok(toks, pos, &InfixTokKind::RBrace, "`}` after `else` branch", sp)?;
            return Ok((
                Sexp::List(
                    vec![Sexp::Atom("if".to_string(), sp), cond_e, then_e, else_e],
                    sp,
                ),
                ExprFamily::AtomOrParen,
            ));
        }
        InfixTokKind::Ident(id) => {
            let name = id.clone();
            *pos += 1;
            // Check `ForeignTable.field[idx]` -> `(fk_at ForeignTable field idx)`
            if matches!(
                toks.get(*pos),
                Some(InfixTok {
                    kind: InfixTokKind::Dot,
                    ..
                })
            ) {
                *pos += 1;
                let Some(InfixTok {
                    kind: InfixTokKind::Ident(field_nm),
                    sp: fsp,
                }) = toks.get(*pos).cloned()
                else {
                    return Err(format!(
                        "expected field name after `{name}.` at {}:{}",
                        sp.line, sp.col
                    ));
                };
                *pos += 1;
                expect_infix_tok(
                    toks,
                    pos,
                    &InfixTokKind::LBracket,
                    "`[` after `Table.field`",
                    fsp,
                )?;
                let (idx_e, _) = parse_pratt(toks, pos, 0)?;
                expect_infix_tok(
                    toks,
                    pos,
                    &InfixTokKind::RBracket,
                    "`]` after foreign-table index",
                    fsp,
                )?;
                Sexp::List(
                    vec![
                        Sexp::Atom("fk_at".to_string(), sp),
                        Sexp::Atom(name, sp),
                        Sexp::Atom(field_nm, fsp),
                        idx_e,
                    ],
                    sp,
                )
            } else if matches!(
                toks.get(*pos),
                Some(InfixTok {
                    kind: InfixTokKind::LParen,
                    ..
                })
            ) {
                // Function call `f(a, b, ...)` -> `(f a b ...)`
                *pos += 1;
                let mut call_items = vec![Sexp::Atom(name, sp)];
                if !matches!(
                    toks.get(*pos),
                    Some(InfixTok {
                        kind: InfixTokKind::RParen,
                        ..
                    })
                ) {
                    loop {
                        let (arg_e, _) = parse_pratt(toks, pos, 0)?;
                        call_items.push(arg_e);
                        if matches!(
                            toks.get(*pos),
                            Some(InfixTok {
                                kind: InfixTokKind::Comma,
                                ..
                            })
                        ) {
                            *pos += 1;
                            continue;
                        }
                        break;
                    }
                }
                expect_infix_tok(
                    toks,
                    pos,
                    &InfixTokKind::RParen,
                    "`)` closing function call",
                    sp,
                )?;
                Sexp::List(call_items, sp)
            } else {
                Sexp::Atom(name, sp)
            }
        }
        other => {
            return Err(format!(
                "unexpected token `{other:?}` in `{{ ... }}` at {}:{}",
                sp.line, sp.col
            ))
        }
    };

    // Postfix array indexing `col[idx]` -> `(at col idx)`
    while matches!(
        toks.get(*pos),
        Some(InfixTok {
            kind: InfixTokKind::LBracket,
            ..
        })
    ) {
        let bsp = toks[*pos].sp;
        *pos += 1;
        let (idx_e, _) = parse_pratt(toks, pos, 0)?;
        expect_infix_tok(toks, pos, &InfixTokKind::RBracket, "`]` closing index", bsp)?;
        base = Sexp::List(
            vec![Sexp::Atom("at".to_string(), bsp), base, idx_e],
            bsp,
        );
    }

    Ok((base, ExprFamily::AtomOrParen))
}

fn expect_infix_tok(
    toks: &[InfixTok],
    pos: &mut usize,
    expected: &InfixTokKind,
    desc: &str,
    ctx_sp: Span,
) -> Result<(), String> {
    match toks.get(*pos) {
        Some(t) if &t.kind == expected => {
            *pos += 1;
            Ok(())
        }
        Some(t) => Err(format!(
            "expected {desc} at {}:{}, found `{:?}`",
            t.sp.line, t.sp.col, t.kind
        )),
        None => Err(format!(
            "expected {desc} after {}:{} before end of `{{ ... }}`",
            ctx_sp.line, ctx_sp.col
        )),
    }
}

fn parse_one(toks: &[Tok], pos: &mut usize) -> Result<Sexp, String> {
    let Some(tok) = toks.get(*pos) else {
        return Err("unexpected end of input while parsing S-expression".to_string());
    };
    match tok {
        Tok::Atom(s, sp) => {
            *pos += 1;
            Ok(Sexp::Atom(s.clone(), *sp))
        }
        Tok::InfixExpr(sexp) => {
            *pos += 1;
            Ok(sexp.clone())
        }
        Tok::RParen(sp) => Err(format!("unexpected `)` at {}:{}", sp.line, sp.col)),
        Tok::LParen(open_sp) => {
            let sp = *open_sp;
            *pos += 1;
            let mut items = Vec::new();
            loop {
                match toks.get(*pos) {
                    None => {
                        return Err(format!(
                            "unclosed `(` opened at {}:{}",
                            sp.line, sp.col
                        ))
                    }
                    Some(Tok::RParen(_)) => {
                        *pos += 1;
                        return Ok(Sexp::List(items, sp));
                    }
                    Some(_) => {
                        items.push(parse_one(toks, pos)?);
                    }
                }
            }
        }
    }
}

/// Parses zero or more top-level S-expressions from an included `.sexp` / `.ermn` fragment.
pub fn parse_sexp_many(src: &str) -> Result<Vec<Sexp>, String> {
    let toks = tokenize(src)?;
    let mut pos = 0usize;
    let mut items = Vec::new();
    while pos < toks.len() {
        items.push(parse_one(&toks, &mut pos)?);
    }
    Ok(items)
}

/// Locates byte ranges `(start..end, rel_path, span)` of `(include "<path>")` forms in `src`
/// while ignoring comments and string literals.
pub(crate) fn scan_include_forms(src: &str) -> Result<Vec<(usize, usize, String, Span)>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    #[derive(Clone)]
    struct RawTok {
        start: usize,
        end: usize,
        sp: Span,
        kind: RawKind,
    }
    #[derive(Clone)]
    enum RawKind {
        LParen,
        RParen,
        Atom(String),
    }

    let mut toks = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        if b == b'(' {
            let sp = Span { line, col };
            toks.push(RawTok { start: i, end: i + 1, sp, kind: RawKind::LParen });
            i += 1;
            col += 1;
            continue;
        }
        if b == b')' {
            let sp = Span { line, col };
            toks.push(RawTok { start: i, end: i + 1, sp, kind: RawKind::RParen });
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\'' {
            let sp = Span { line, col };
            let start = i;
            i += 1;
            col += 1;
            let val = lex_char_lit(bytes, &mut i, &mut col, sp)?;
            toks.push(RawTok {
                start,
                end: i,
                sp,
                kind: RawKind::Atom(val.to_string()),
            });
            continue;
        }
        if b == b'"' {
            let sp = Span { line, col };
            let start = i;
            i += 1;
            col += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let ch = src[i..].chars().next().unwrap();
                let ch_len = ch.len_utf8();
                if ch == '\\' && i + 1 < bytes.len() {
                    i += 1;
                    col += 1;
                    let esc = src[i..].chars().next().unwrap();
                    buf.push(esc);
                    i += esc.len_utf8();
                    col += 1;
                    continue;
                }
                if ch == '"' {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                if ch == '\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                buf.push(ch);
                i += ch_len;
            }
            if !closed {
                return Err(format!(
                    "unterminated string literal starting at {}:{}",
                    sp.line, sp.col
                ));
            }
            toks.push(RawTok { start, end: i, sp, kind: RawKind::Atom(buf) });
            continue;
        }
        let sp = Span { line, col };
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace() || c == b'(' || c == b')' || c == b';' || c == b'"' || c == b'\'' {
                break;
            }
            i += 1;
            col += 1;
        }
        let atom = std::str::from_utf8(&bytes[start..i])
            .map_err(|e| format!("invalid UTF-8 at {}:{}: {e}", sp.line, sp.col))?
            .to_string();
        toks.push(RawTok { start, end: i, sp, kind: RawKind::Atom(atom) });
    }

    let mut out = Vec::new();
    let mut k = 0usize;
    while k + 3 < toks.len() {
        if let (RawKind::LParen, RawKind::Atom(head)) = (&toks[k].kind, &toks[k + 1].kind) {
            if head == "include" {
                if let (RawKind::Atom(path), RawKind::RParen) =
                    (&toks[k + 2].kind, &toks[k + 3].kind)
                {
                    out.push((toks[k].start, toks[k + 3].end, path.clone(), toks[k].sp));
                    k += 4;
                    continue;
                }
            }
        }
        k += 1;
    }
    Ok(out)
}

/// Shared integer literal parser supporting optional leading `-`, decimal, `0x`/`0X` hex,
/// and single-quoted ASCII character literals (`'A'`, `'\n'`, `'\x1b'`).
pub fn parse_int_literal_i128(s: &str) -> Option<i128> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let v = u128::from_str_radix(hex, 16).ok()?;
        i128::try_from(v).ok()
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let v = u128::from_str_radix(hex, 16).ok()?;
        if v == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(v).ok()?.checked_neg()
        }
    } else if s.len() >= 3 && s.starts_with('\'') && s.ends_with('\'') {
        let rest = &s.as_bytes()[1..];
        let mut i = 0usize;
        let mut col = 1usize;
        let b = lex_char_lit(rest, &mut i, &mut col, Span { line: 1, col: 1 }).ok()?;
        (i == rest.len()).then_some(b as i128)
    } else if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.parse::<i128>().ok()
    } else {
        None
    }
}

pub(crate) fn format_cycle_chain(active_stack: &[PathBuf], dup: &Path) -> String {
    let mut names: Vec<String> = active_stack
        .iter()
        .map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?")
                .to_string()
        })
        .collect();
    names.push(
        dup.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("?")
            .to_string(),
    );
    names.join(" -> ")
}

/// Recursively splices `(include "relative/path")` clauses from `decls`, tracking origin labels,
/// canonical source paths (for nested block includes), and rejecting cyclic include chains.
pub fn collect_spliced_decls_tracked(
    decls: &[Sexp],
    cur_label: &str,
    cur_canon: Option<&Path>,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
    out: &mut Vec<(String, Option<PathBuf>, Sexp)>,
) -> Result<(), String> {
    for decl in decls {
        let items = decl
            .as_list()
            .map_err(|e| format!("in `{cur_label}`: {e}"))?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head
            .as_atom()
            .map_err(|e| format!("in `{cur_label}`: {e}"))?;
        if tag == "include" {
            let sp = decl.span();
            if items.len() != 2 {
                return Err(format!(
                    "{}: `(include \"<path>\")` expects exactly 1 path argument",
                    sp.fmt_loc(Some(cur_label))
                ));
            }
            let rel_path = items[1]
                .as_atom()
                .map_err(|e| format!("{}: {e}", sp.fmt_loc(Some(cur_label))))?;
            if rel_path.trim().is_empty() {
                return Err(format!(
                    "{}: `(include ...)` path must not be empty",
                    sp.fmt_loc(Some(cur_label))
                ));
            }
            let Some(dir) = base_dir else {
                return Err(format!(
                    "{}: cannot resolve `(include \"{rel_path}\")` without a base file path; use the `*_from_path` loader",
                    sp.fmt_loc(None)
                ));
            };
            let target = dir.join(rel_path);
            let canon = fs::canonicalize(&target).map_err(|e| {
                format!(
                    "{}: failed to resolve `(include \"{rel_path}\")` (`{}`): {e}",
                    sp.fmt_loc(Some(cur_label)),
                    target.display()
                )
            })?;
            if active_stack.iter().any(|p| p == &canon) {
                return Err(format!(
                    "{}: cyclic `(include \"{rel_path}\")` detected ({})",
                    sp.fmt_loc(Some(cur_label)),
                    format_cycle_chain(active_stack, &canon)
                ));
            }
            let inc_src = fs::read_to_string(&canon).map_err(|e| {
                format!(
                    "{}: failed to read `{}`: {e}",
                    sp.fmt_loc(Some(cur_label)),
                    canon.display()
                )
            })?;
            let inc_items = parse_sexp_many(&inc_src)
                .map_err(|e| format!("in included `{rel_path}`: {e}"))?;
            active_stack.push(canon.clone());
            let res = collect_spliced_decls_tracked(
                &inc_items,
                rel_path,
                Some(canon.as_path()),
                canon.parent(),
                active_stack,
                out,
            );
            active_stack.pop();
            res?;
        } else {
            out.push((
                cur_label.to_string(),
                cur_canon.map(Path::to_path_buf),
                decl.clone(),
            ));
        }
    }
    Ok(())
}

/// Recursively splices `(include "relative/path")` clauses from `decls`, tracking origin labels
/// and rejecting cyclic include chains using canonical paths.
pub fn collect_spliced_decls(
    decls: &[Sexp],
    cur_label: &str,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
    out: &mut Vec<(String, Sexp)>,
) -> Result<(), String> {
    let mut tracked = Vec::new();
    collect_spliced_decls_tracked(decls, cur_label, None, base_dir, active_stack, &mut tracked)?;
    for (lbl, _, sx) in tracked {
        out.push((lbl, sx));
    }
    Ok(())
}

/// Parses a single top-level S-expression from `src`.
pub fn parse_sexp_single(src: &str) -> Result<Sexp, String> {
    let toks = tokenize(src)?;
    if toks.is_empty() {
        return Err("empty S-expression document".to_string());
    }
    let mut pos = 0usize;
    let root = parse_one(&toks, &mut pos)?;
    if let Some(extra) = toks.get(pos) {
        let sp = match extra {
            Tok::LParen(s) | Tok::RParen(s) | Tok::Atom(_, s) => *s,
            Tok::InfixExpr(e) => e.span(),
        };
        return Err(format!(
            "unexpected trailing token after top-level S-expression at {}:{}",
            sp.line, sp.col
        ));
    }
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_comments_strings_and_nested_lists() {
        let doc = r#"
        ;; top comment
        (schedule demo
          (target cpu "+avx2,+fma")
          (tile_steps 16))
        "#;
        let root = parse_sexp_single(doc).expect("valid sexp");
        let body = root.expect_tagged_list("schedule").expect("schedule tag");
        assert_eq!(body[0].as_atom().unwrap(), "demo");
    }

    #[test]
    fn lowers_curly_infix_blocks_and_enforces_rfc_precedence_safety() {
        let s = parse_sexp_single(
            "(invariant ok { (has_sel == 1) ==> (sel_idx < capacity && visible[sel_idx] == 1) })",
        )
        .unwrap();
        assert_eq!(
            s.to_canonical_string(),
            "(invariant ok (=> (== has_sel 1) (and (< sel_idx capacity) (== (at visible sel_idx) 1))))"
        );

        let cond = parse_sexp_single(
            "(expr { if (flags & 0x01) == 1 { min(a + b * 2, 100) } else { LfoBank.val[idx] } })",
        )
        .unwrap();
        assert_eq!(
            cond.to_canonical_string(),
            "(expr (if (== (& flags 1) 1) (min (+ a (* b 2)) 100) (fk_at LfoBank val idx)))"
        );

        // RFC §4.1: C bitwise-precedence trap `flags & 1 == 0` MUST be rejected!
        assert!(parse_sexp_single("(bad { flags & 1 == 0 })").is_err());
        // RFC §4.1: Unparenthesized mixed bitwise operators `a << 1 | 1` MUST be rejected!
        assert!(parse_sexp_single("(bad { a << 1 | 1 })").is_err());
        assert!(parse_sexp_single("(good { (a << 1) | 1 })").is_ok());
        // RFC §4.1: Chained comparisons `a < b < c` MUST be rejected!
        assert!(parse_sexp_single("(bad { a < b < c })").is_err());
        // RFC §4.3: Missing `else` branch MUST be rejected!
        assert!(parse_sexp_single("(bad { if c { 1 } })").is_err());

        // `{ let x = e1 in let y = e2 in body }` lowering
        let let_s = parse_sexp_single("(expr { let x = a + 1 in let y = x * 2 in x + y })").unwrap();
        assert_eq!(
            let_s.to_canonical_string(),
            "(expr (let ((x (+ a 1))) (let ((y (* x 2))) (+ x y))))"
        );
        // EOF inside `{ ... }` reports `line:col`
        let eof_err = parse_sexp_single("(bad { a + })").expect_err("eof must fail");
        assert!(eof_err.contains(':'), "expected line:col in error: {eof_err}");
        // Shared int literal helper
        assert_eq!(parse_int_literal_i128("-0x10"), Some(-16));
        assert_eq!(parse_int_literal_i128("0xFF"), Some(255));
        assert_eq!(parse_int_literal_i128("'A'"), Some(65));
        assert_eq!(parse_int_literal_i128("1e5"), None);
    }
}
