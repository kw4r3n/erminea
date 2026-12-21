//! `json`: Zero-dependency, zero-proc-macro RFC 8259 JSON serializer for Erminea CLI reports.
//! Eliminates `serde`, `serde_derive`, `syn`, `quote`, `proc-macro2`, and `serde_json` from the build graph.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Uint(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            Self::Uint(u) => Some(*u as f64),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }
}

pub trait ToJson {
    fn to_json(&self) -> JsonValue;
}

impl ToJson for JsonValue {
    fn to_json(&self) -> JsonValue {
        self.clone()
    }
}

impl ToJson for bool {
    fn to_json(&self) -> JsonValue {
        JsonValue::Bool(*self)
    }
}

impl ToJson for i32 {
    fn to_json(&self) -> JsonValue {
        JsonValue::Int(*self as i64)
    }
}

impl ToJson for i64 {
    fn to_json(&self) -> JsonValue {
        JsonValue::Int(*self)
    }
}

impl ToJson for isize {
    fn to_json(&self) -> JsonValue {
        JsonValue::Int(*self as i64)
    }
}

impl ToJson for u8 {
    fn to_json(&self) -> JsonValue {
        JsonValue::Uint(*self as u64)
    }
}

impl ToJson for u32 {
    fn to_json(&self) -> JsonValue {
        JsonValue::Uint(*self as u64)
    }
}

impl ToJson for u64 {
    fn to_json(&self) -> JsonValue {
        JsonValue::Uint(*self)
    }
}

impl ToJson for usize {
    fn to_json(&self) -> JsonValue {
        JsonValue::Uint(*self as u64)
    }
}

impl ToJson for f32 {
    fn to_json(&self) -> JsonValue {
        if self.is_finite() {
            JsonValue::Float(*self as f64)
        } else {
            JsonValue::Null
        }
    }
}

impl ToJson for f64 {
    fn to_json(&self) -> JsonValue {
        if self.is_finite() {
            JsonValue::Float(*self)
        } else {
            JsonValue::Null
        }
    }
}

impl ToJson for str {
    fn to_json(&self) -> JsonValue {
        JsonValue::Str(self.to_string())
    }
}

impl ToJson for String {
    fn to_json(&self) -> JsonValue {
        JsonValue::Str(self.clone())
    }
}

impl ToJson for Cow<'_, str> {
    fn to_json(&self) -> JsonValue {
        JsonValue::Str(self.as_ref().to_string())
    }
}

impl<T: ToJson + ?Sized> ToJson for &T {
    fn to_json(&self) -> JsonValue {
        (**self).to_json()
    }
}

impl<T: ToJson> ToJson for Option<T> {
    fn to_json(&self) -> JsonValue {
        match self {
            Some(v) => v.to_json(),
            None => JsonValue::Null,
        }
    }
}

impl<T: ToJson> ToJson for [T] {
    fn to_json(&self) -> JsonValue {
        JsonValue::Array(self.iter().map(ToJson::to_json).collect())
    }
}

impl<T: ToJson> ToJson for Vec<T> {
    fn to_json(&self) -> JsonValue {
        JsonValue::Array(self.iter().map(ToJson::to_json).collect())
    }
}

impl<T: ToJson> ToJson for BTreeMap<String, T> {
    fn to_json(&self) -> JsonValue {
        JsonValue::Object(
            self.iter()
                .map(|(k, v)| (k.clone(), v.to_json()))
                .collect(),
        )
    }
}

fn write_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            '\u{08}' => buf.push_str("\\b"),
            '\u{0c}' => buf.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

fn write_indent(buf: &mut String, depth: usize) {
    for _ in 0..depth {
        buf.push_str("  ");
    }
}

fn write_pretty(buf: &mut String, val: &JsonValue, depth: usize) {
    match val {
        JsonValue::Null => buf.push_str("null"),
        JsonValue::Bool(b) => buf.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(i) => {
            let _ = write!(buf, "{i}");
        }
        JsonValue::Uint(u) => {
            let _ = write!(buf, "{u}");
        }
        JsonValue::Float(f) => {
            if !f.is_finite() {
                buf.push_str("null");
            } else {
                let s = format!("{f}");
                buf.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    buf.push_str(".0");
                }
            }
        }
        JsonValue::Str(s) => write_escaped_str(buf, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                buf.push_str("[]");
                return;
            }
            buf.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                write_indent(buf, depth + 1);
                write_pretty(buf, item, depth + 1);
                if idx + 1 < items.len() {
                    buf.push(',');
                }
                buf.push('\n');
            }
            write_indent(buf, depth);
            buf.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                buf.push_str("{}");
                return;
            }
            buf.push_str("{\n");
            for (idx, (k, v)) in entries.iter().enumerate() {
                write_indent(buf, depth + 1);
                write_escaped_str(buf, k);
                buf.push_str(": ");
                write_pretty(buf, v, depth + 1);
                if idx + 1 < entries.len() {
                    buf.push(',');
                }
                buf.push('\n');
            }
            write_indent(buf, depth);
            buf.push('}');
        }
    }
}

pub fn to_json_pretty<T: ToJson + ?Sized>(val: &T) -> String {
    let jv = val.to_json();
    let mut out = String::with_capacity(256);
    write_pretty(&mut out, &jv, 0);
    out
}

fn write_compact(buf: &mut String, val: &JsonValue) {
    match val {
        JsonValue::Null => buf.push_str("null"),
        JsonValue::Bool(b) => buf.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(i) => {
            let _ = write!(buf, "{i}");
        }
        JsonValue::Uint(u) => {
            let _ = write!(buf, "{u}");
        }
        JsonValue::Float(f) => {
            if !f.is_finite() {
                buf.push_str("null");
            } else {
                let s = format!("{f}");
                buf.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    buf.push_str(".0");
                }
            }
        }
        JsonValue::Str(s) => write_escaped_str(buf, s),
        JsonValue::Array(items) => {
            buf.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    buf.push(',');
                }
                write_compact(buf, item);
            }
            buf.push(']');
        }
        JsonValue::Object(entries) => {
            buf.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    buf.push(',');
                }
                write_escaped_str(buf, k);
                buf.push(':');
                write_compact(buf, v);
            }
            buf.push('}');
        }
    }
}

pub fn to_json_compact<T: ToJson + ?Sized>(val: &T) -> String {
    let jv = val.to_json();
    let mut out = String::with_capacity(128);
    write_compact(&mut out, &jv);
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    line: usize,
    col: usize,
    depth: usize,
}

const MAX_JSON_DEPTH: usize = 256;

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
            line: 1,
            col: 1,
            depth: 0,
        }
    }

    fn err(&self, msg: impl std::fmt::Display) -> String {
        format!("JSON parse error at {}:{}: {msg}", self.line, self.col)
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b' ' | b'\t' | b'\r' => {
                    self.pos += 1;
                    self.col += 1;
                }
                b'\n' => {
                    self.pos += 1;
                    self.line += 1;
                    self.col = 1;
                }
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        for &want in lit {
            match self.bump() {
                Some(got) if got == want => {}
                _ => {
                    return Err(self.err(format!(
                        "expected `{}`",
                        std::str::from_utf8(lit).unwrap_or("?")
                    )))
                }
            }
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut val = 0u16;
        for _ in 0..4 {
            let Some(b) = self.bump() else {
                return Err(self.err("unterminated `\\uXXXX` escape"));
            };
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (10 + b - b'a') as u16,
                b'A'..=b'F' => (10 + b - b'A') as u16,
                _ => return Err(self.err("invalid hex digit in `\\uXXXX` escape")),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'"') {
            return Err(self.err("expected `\"`"));
        }
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' {
                    break;
                }
                if b < 0x20 {
                    return Err(self.err("unescaped control character in string"));
                }
                self.pos += 1;
                self.col += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| self.err(format!("invalid UTF-8: {e}")))?;
                out.push_str(chunk);
            }
            match self.bump() {
                None => return Err(self.err("unterminated string literal")),
                Some(b'"') => return Ok(out),
                Some(b'\\') => {
                    let Some(esc) = self.bump() else {
                        return Err(self.err("unterminated escape sequence"));
                    };
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(self.err("missing low surrogate after high surrogate"));
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.err("invalid low UTF-16 surrogate"));
                                }
                                let scalar = 0x1_0000
                                    + (((code as u32) - 0xD800) << 10)
                                    + ((low as u32) - 0xDC00);
                                let ch = char::from_u32(scalar)
                                    .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(self.err("unexpected lone low UTF-16 surrogate"));
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(self.err(format!(
                                "invalid escape sequence `\\{}`",
                                other as char
                            )))
                        }
                    }
                }
                Some(_) => unreachable!(),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        let is_neg = if self.peek() == Some(b'-') {
            self.bump();
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => {
                self.bump();
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.bump();
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.bump();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_float {
            if is_neg {
                if let Ok(iv) = raw.parse::<i64>() {
                    return Ok(JsonValue::Int(iv));
                }
            } else if let Ok(uv) = raw.parse::<u64>() {
                return Ok(JsonValue::Uint(uv));
            }
        }
        let fv = raw
            .parse::<f64>()
            .map_err(|e| self.err(format!("invalid float `{raw}`: {e}")))?;
        if !fv.is_finite() {
            return Err(self.err("non-finite JSON number"));
        }
        Ok(JsonValue::Float(fv))
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        match self.peek() {
            None => Err(self.err("unexpected end of JSON input")),
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => Ok(JsonValue::Str(self.parse_string()?)),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b'[') => {
                self.bump();
                self.depth += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.bump();
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.bump();
                        }
                        Some(b']') => {
                            self.bump();
                            self.depth -= 1;
                            return Ok(JsonValue::Array(items));
                        }
                        _ => return Err(self.err("expected `,` or `]` in array")),
                    }
                }
            }
            Some(b'{') => {
                self.bump();
                self.depth += 1;
                let mut entries = Vec::new();
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.bump();
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                loop {
                    self.skip_ws();
                    if self.peek() != Some(b'"') {
                        return Err(self.err("expected string key in object"));
                    }
                    let key = self.parse_string()?;
                    self.skip_ws();
                    if self.bump() != Some(b':') {
                        return Err(self.err("expected `:` after object key"));
                    }
                    let val = self.parse_value()?;
                    entries.push((key, val));
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.bump();
                        }
                        Some(b'}') => {
                            self.bump();
                            self.depth -= 1;
                            return Ok(JsonValue::Object(entries));
                        }
                        _ => return Err(self.err("expected `,` or `}` in object")),
                    }
                }
            }
            Some(other) => Err(self.err(format!("unexpected character `{}`", other as char))),
        }
    }
}

/// Parses an RFC 8259 JSON document into a `JsonValue`, rejecting trailing garbage.
pub fn parse_json(src: &str) -> Result<JsonValue, String> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(p.err("unexpected trailing token after JSON root value"));
    }
    Ok(val)
}

#[macro_export]
macro_rules! impl_struct_to_json {
    ($ty:ty { $($field:ident),+ $(,)? }) => {
        impl $crate::json::ToJson for $ty {
            fn to_json(&self) -> $crate::json::JsonValue {
                $crate::json::JsonValue::Object(::std::vec![
                    $(
                        (
                            ::std::stringify!($field).to_string(),
                            $crate::json::ToJson::to_json(&self.$field),
                        )
                    ),+
                ])
            }
        }
    };
}

#[macro_export]
macro_rules! json_val {
    (null) => { $crate::json::JsonValue::Null };
    ([]) => { $crate::json::JsonValue::Array(::std::vec::Vec::new()) };
    ({}) => { $crate::json::JsonValue::Object(::std::vec::Vec::new()) };

    ([ $($elem:expr),+ $(,)? ]) => {
        $crate::json::JsonValue::Array(::std::vec![ $( $crate::json::ToJson::to_json(&($elem)) ),+ ])
    };

    ({ $($tt:tt)+ }) => {{
        let mut fields = ::std::vec::Vec::new();
        $crate::json_val!(@obj fields () ($($tt)+) ($($tt)+));
        $crate::json::JsonValue::Object(fields)
    }};

    (@obj $fields:ident () () ()) => {};

    (@obj $fields:ident () ($key:literal : { $($inner:tt)* } , $($rest:tt)*) $_copy:tt) => {
        $fields.push(($key.to_string(), $crate::json_val!({ $($inner)* })));
        $crate::json_val!(@obj $fields () ($($rest)*) ($($rest)*));
    };
    (@obj $fields:ident () ($key:literal : { $($inner:tt)* }) $_copy:tt) => {
        $fields.push(($key.to_string(), $crate::json_val!({ $($inner)* })));
    };

    (@obj $fields:ident () ($key:literal : [ $($inner:tt)* ] , $($rest:tt)*) $_copy:tt) => {
        $fields.push(($key.to_string(), $crate::json_val!([ $($inner)* ])));
        $crate::json_val!(@obj $fields () ($($rest)*) ($($rest)*));
    };
    (@obj $fields:ident () ($key:literal : [ $($inner:tt)* ]) $_copy:tt) => {
        $fields.push(($key.to_string(), $crate::json_val!([ $($inner)* ])));
    };

    (@obj $fields:ident ($($val:tt)+) (, $($rest:tt)*) ($key:literal : $($all:tt)*)) => {
        $fields.push(($key.to_string(), $crate::json::ToJson::to_json(&($($val)+))));
        $crate::json_val!(@obj $fields () ($($rest)*) ($($rest)*));
    };
    (@obj $fields:ident ($($val:tt)+) () ($key:literal : $($all:tt)*)) => {
        $fields.push(($key.to_string(), $crate::json::ToJson::to_json(&($($val)+))));
    };
    (@obj $fields:ident () ($key:literal : $first:tt $($tail:tt)*) $copy:tt) => {
        $crate::json_val!(@obj $fields ($first) ($($tail)*) $copy);
    };
    (@obj $fields:ident ($($val:tt)+) ($next:tt $($tail:tt)*) $copy:tt) => {
        $crate::json_val!(@obj $fields ($($val)+ $next) ($($tail)*) $copy);
    };
}


#[cfg(test)]
mod tests {
    use super::*;

    struct SampleReport {
        name: String,
        count: usize,
        err: Option<f64>,
    }

    crate::impl_struct_to_json!(SampleReport { name, count, err });

    #[test]
    fn serializes_escaped_strings_special_floats_and_nested_macros() {
        let rep = SampleReport {
            name: "quote\"slash\\tab\tnewline\nctrl\u{0007}".to_string(),
            count: 42,
            err: Some(f64::NAN),
        };
        let v = crate::json_val!({
            "ok": true,
            "items": [1_i32, 2_i32, 3_i32],
            "report": rep,
            "inf": f64::INFINITY
        });
        let s = to_json_pretty(&v);
        assert!(s.contains("\"ok\": true"));
        assert!(s.contains("\"err\": null"));
        assert!(s.contains("\"inf\": null"));
        assert!(s.contains("\\u0007"));
        assert!(s.contains("\"count\": 42"));
    }

    #[test]
    fn parses_roundtrips_json_with_surrogates_and_rejects_invalid_input() {
        let rep = SampleReport {
            name: "a\"b\\c\n\u{0007}😀".to_string(),
            count: 99,
            err: Some(1.25),
        };
        let v = crate::json_val!({
            "ok": true,
            "neg": i64::MIN,
            "big": u64::MAX,
            "arr": [1_i32, 2_i32],
            "rep": rep,
            "nil": Option::<i32>::None
        });
        let pretty = to_json_pretty(&v);
        let compact = to_json_compact(&v);
        assert!(!compact.contains('\n'));
        let p1 = parse_json(&pretty).expect("parse pretty");
        let p2 = parse_json(&compact).expect("parse compact");
        assert_eq!(p1, p2);
        assert_eq!(p1.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(p1.get("neg").and_then(JsonValue::as_i64), Some(i64::MIN));
        assert_eq!(p1.get("big").and_then(JsonValue::as_u64), Some(u64::MAX));
        assert_eq!(p1.get("arr").and_then(JsonValue::as_array).map(|a| a.len()), Some(2));
        assert_eq!(
            p1.get("rep")
                .and_then(|r| r.get("name"))
                .and_then(JsonValue::as_str),
            Some("a\"b\\c\n\u{0007}😀")
        );
        assert_eq!(
            p1.get("rep")
                .and_then(|r| r.get("err"))
                .and_then(JsonValue::as_f64),
            Some(1.25)
        );
        let surr = parse_json(r#"{"emoji":"\uD83D\uDE00","esc":"\u0041\/"}"#).expect("surrogate pair");
        assert_eq!(surr.get("emoji").and_then(JsonValue::as_str), Some("😀"));
        assert_eq!(surr.get("esc").and_then(JsonValue::as_str), Some("A/"));
        assert!(parse_json(r#""\uD83D""#).is_err());
        assert!(parse_json(r#"[1, 2,]"#).is_err());
        assert!(parse_json(r#"{"a":1} trailing"#).is_err());
        assert!(parse_json(r#"01"#).is_err());
    }
}
