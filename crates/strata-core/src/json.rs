//! Lightweight zero-dependency JSON parser, serializer, UTF-8 helpers,
//! and Mistral v15 tool canonicalizer matching `nemo_json.hpp`.

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl Default for JVal {
    fn default() -> Self {
        Self::Null
    }
}

impl JVal {
    #[inline]
    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Self::Int(v) => Ok(*v),
            Self::Float(v) => Ok(*v as i64),
            _ => Err("JSON: expected integer/number".to_string()),
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Result<u64, String> {
        match self {
            Self::Int(v) if *v >= 0 => Ok(*v as u64),
            Self::Float(v) if *v >= 0.0 => Ok(*v as u64),
            _ => Err("JSON: expected unsigned integer/number".to_string()),
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Int(v) => Ok(*v as f64),
            Self::Float(v) => Ok(*v),
            _ => Err("JSON: expected number".to_string()),
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("JSON: expected bool".to_string()),
        }
    }

    #[inline]
    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err("JSON: expected string".to_string()),
        }
    }

    #[inline]
    pub fn as_arr(&self) -> Result<&[JVal], String> {
        match self {
            Self::Arr(a) => Ok(a.as_slice()),
            _ => Err("JSON: expected array".to_string()),
        }
    }

    #[inline]
    pub fn as_obj(&self) -> Result<&[(String, JVal)], String> {
        match self {
            Self::Obj(o) => Ok(o.as_slice()),
            _ => Err("JSON: expected object".to_string()),
        }
    }

    #[inline]
    pub fn get(&self, k: &str) -> Option<&JVal> {
        if let Self::Obj(o) = self {
            for (key, val) in o {
                if key == k {
                    return Some(val);
                }
            }
        }
        None
    }

    #[inline]
    pub fn at(&self, k: &str) -> Result<&JVal, String> {
        self.get(k)
            .ok_or_else(|| format!("JSON: missing key {k}"))
    }

    #[inline]
    pub fn has(&self, k: &str) -> bool {
        self.get(k).is_some()
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    pub fn get_idx(&self, idx: usize) -> Option<&JVal> {
        if let Self::Arr(a) = self {
            a.get(idx)
        } else {
            None
        }
    }

    #[inline]
    pub fn at_idx(&self, idx: usize) -> Result<&JVal, String> {
        match self {
            Self::Arr(a) => a
                .get(idx)
                .ok_or_else(|| "JSON: array index out of range".to_string()),
            _ => Err("JSON: array index out of range".to_string()),
        }
    }
}

pub(crate) fn hex4(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    if bytes.len() - *pos < 4 {
        return Err("JSON: short \\u escape".to_string());
    }
    let mut cp = 0u32;
    for _ in 0..4 {
        let c = bytes[*pos];
        *pos += 1;
        cp <<= 4;
        cp |= match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            _ => return Err("JSON: bad hex in \\u".to_string()),
        };
    }
    Ok(cp)
}

pub(crate) fn append_utf8_cp(out: &mut Vec<u8>, cp: u32) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.push((0xC0 | (cp >> 6)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else if cp < 0x10000 {
        out.push((0xE0 | (cp >> 12)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else {
        out.push((0xF0 | (cp >> 18)) as u8);
        out.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    }
}

struct JParser<'a> {
    b: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JParser<'a> {
    fn ws(&mut self) {
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.pos).copied()
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.ws();
        if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
            return Err("JSON: expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = Vec::new();
        while self.pos < self.b.len() && self.b[self.pos] != b'"' {
            let c = self.b[self.pos];
            if c == b'\\' {
                self.pos += 1;
                if self.pos >= self.b.len() {
                    return Err("JSON: truncated escape".to_string());
                }
                let esc = self.b[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let mut cp = hex4(self.b, &mut self.pos)?;
                        if (0xD800..=0xDBFF).contains(&cp)
                            && self.b.len() - self.pos >= 6
                            && self.b[self.pos] == b'\\'
                            && self.b[self.pos + 1] == b'u'
                        {
                            let saved = self.pos;
                            self.pos += 2;
                            let lo = hex4(self.b, &mut self.pos)?;
                            if (0xDC00..=0xDFFF).contains(&lo) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                self.pos = saved;
                            }
                        }
                        if let Some(ch) = char::from_u32(cp) {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        } else {
                            out.extend_from_slice("\u{FFFD}".as_bytes());
                        }
                    }
                    _ => return Err("JSON: unknown escape".to_string()),
                }
            } else {
                out.push(c);
                self.pos += 1;
            }
        }
        if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
            return Err("JSON: unterminated string".to_string());
        }
        self.pos += 1;
        String::from_utf8(out).map_err(|_| "JSON: invalid UTF-8 in string".to_string())
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        let c = self
            .peek()
            .ok_or_else(|| "JSON: unexpected end of input".to_string())?;
        match c {
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b'{' => {
                if self.depth >= 512 {
                    return Err("JSON: nesting limit exceeded".to_string());
                }
                self.depth += 1;
                self.pos += 1;
                let mut pairs = Vec::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Obj(pairs));
                }
                loop {
                    let k = self.parse_str()?;
                    if self.peek() != Some(b':') {
                        return Err("JSON: expected ':'".to_string());
                    }
                    self.pos += 1;
                    let v = self.parse_val()?;
                    pairs.push((k, v));
                    match self.peek() {
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JVal::Obj(pairs));
                        }
                        Some(b',') => self.pos += 1,
                        _ => return Err("JSON: expected ',' or '}'".to_string()),
                    }
                }
            }
            b'[' => {
                if self.depth >= 512 {
                    return Err("JSON: nesting limit exceeded".to_string());
                }
                self.depth += 1;
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Arr(items));
                }
                loop {
                    items.push(self.parse_val()?);
                    match self.peek() {
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JVal::Arr(items));
                        }
                        Some(b',') => self.pos += 1,
                        _ => return Err("JSON: expected ',' or ']'".to_string()),
                    }
                }
            }
            b't' if self.b[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JVal::Bool(true))
            }
            b'f' if self.b[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JVal::Bool(false))
            }
            b'n' if self.b[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JVal::Null)
            }
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                let mut is_float = false;
                if self.b[self.pos] == b'-' {
                    self.pos += 1;
                }
                let digits_start = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == digits_start {
                    return Err("JSON: invalid number".to_string());
                }
                if self.pos < self.b.len() && self.b[self.pos] == b'.' {
                    is_float = true;
                    self.pos += 1;
                    let frac_start = self.pos;
                    while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == frac_start {
                        return Err("JSON: invalid fractional number".to_string());
                    }
                }
                if self.pos < self.b.len()
                    && (self.b[self.pos] == b'e' || self.b[self.pos] == b'E')
                {
                    is_float = true;
                    self.pos += 1;
                    if self.pos < self.b.len()
                        && (self.b[self.pos] == b'+' || self.b[self.pos] == b'-')
                    {
                        self.pos += 1;
                    }
                    let exp_start = self.pos;
                    while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == exp_start {
                        return Err("JSON: invalid exponent".to_string());
                    }
                }
                let tok = std::str::from_utf8(&self.b[start..self.pos])
                    .map_err(|_| "JSON: invalid UTF-8 in number".to_string())?;
                if !is_float {
                    if let Ok(iv) = tok.parse::<i64>() {
                        return Ok(JVal::Int(iv));
                    }
                }
                let fv = tok
                    .parse::<f64>()
                    .map_err(|_| format!("JSON: bad number {tok}"))?;
                Ok(JVal::Float(fv))
            }
            _ => Err("JSON: unexpected character".to_string()),
        }
    }
}

pub fn json_parse(text: &str) -> Result<JVal, String> {
    let mut p = JParser {
        b: text.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_val()?;
    p.ws();
    if p.pos < p.b.len() {
        return Err("JSON: trailing characters after root value".to_string());
    }
    Ok(val)
}

#[inline]
pub fn utf8_valid_char_len(s: &[u8]) -> usize {
    if s.is_empty() {
        return 0;
    }
    let b0 = s[0];
    if b0 < 0x80 {
        return 1;
    }
    if (b0 & 0xE0) == 0xC0 && b0 >= 0xC2 {
        return if s.len() >= 2 && (s[1] & 0xC0) == 0x80 {
            2
        } else {
            0
        };
    }
    if (b0 & 0xF0) == 0xE0 {
        if s.len() < 3 {
            return 0;
        }
        let b1 = s[1];
        let b2 = s[2];
        return if (b1 & 0xC0) == 0x80
            && (b2 & 0xC0) == 0x80
            && !(b0 == 0xE0 && b1 < 0xA0)
            && !(b0 == 0xED && b1 >= 0xA0)
        {
            3
        } else {
            0
        };
    }
    if (b0 & 0xF8) == 0xF0 && b0 <= 0xF4 {
        if s.len() < 4 {
            return 0;
        }
        let b1 = s[1];
        let b2 = s[2];
        let b3 = s[3];
        return if (b1 & 0xC0) == 0x80
            && (b2 & 0xC0) == 0x80
            && (b3 & 0xC0) == 0x80
            && !(b0 == 0xF0 && b1 < 0x90)
            && !(b0 == 0xF4 && b1 >= 0x90)
        {
            4
        } else {
            0
        };
    }
    0
}

#[inline]
pub fn utf8_maybe_incomplete_tail(s: &[u8]) -> bool {
    let rem = s.len();
    if rem == 0 || rem >= 4 {
        return false;
    }
    let b0 = s[0];
    let need = if (b0 & 0xE0) == 0xC0 && b0 >= 0xC2 {
        2
    } else if (b0 & 0xF0) == 0xE0 {
        3
    } else if (b0 & 0xF8) == 0xF0 && b0 <= 0xF4 {
        4
    } else {
        0
    };
    if need == 0 || rem >= need {
        return false;
    }
    s[1..].iter().all(|&b| (b & 0xC0) == 0x80)
}

pub fn json_escape_bytes(s: &[u8]) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    out.push('"');
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        match c {
            b'"' => {
                out.push_str("\\\"");
                i += 1;
            }
            b'\\' => {
                out.push_str("\\\\");
                i += 1;
            }
            0x08 => {
                out.push_str("\\b");
                i += 1;
            }
            0x0C => {
                out.push_str("\\f");
                i += 1;
            }
            b'\n' => {
                out.push_str("\\n");
                i += 1;
            }
            b'\r' => {
                out.push_str("\\r");
                i += 1;
            }
            b'\t' => {
                out.push_str("\\t");
                i += 1;
            }
            0x00..=0x1F => {
                let _ = write!(out, "\\u{:04x}", c);
                i += 1;
            }
            0x20..=0x7F => {
                out.push(c as char);
                i += 1;
            }
            _ => {
                let n = utf8_valid_char_len(&s[i..]);
                if n > 0 {
                    if let Ok(seg) = std::str::from_utf8(&s[i..i + n]) {
                        out.push_str(seg);
                    } else {
                        out.push('\u{FFFD}');
                    }
                    i += n;
                } else {
                    out.push('\u{FFFD}');
                    i += 1;
                }
            }
        }
    }
    out.push('"');
    out
}

#[inline]
pub fn json_escape(s: &str) -> String {
    json_escape_bytes(s.as_bytes())
}

fn push_stringify(v: &JVal, space_punct: bool, out: &mut String) {
    match v {
        JVal::Null => out.push_str("null"),
        JVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JVal::Int(i) => {
            let _ = write!(out, "{i}");
        }
        JVal::Float(f) => {
            if !f.is_finite() {
                out.push_str("null");
            } else if *f == 0.0 {
                out.push('0');
            } else {
                let _ = write!(out, "{f}");
            }
        }
        JVal::Str(s) => out.push_str(&json_escape(s)),
        JVal::Arr(a) => {
            out.push('[');
            let sep = if space_punct { ", " } else { "," };
            for (idx, item) in a.iter().enumerate() {
                if idx > 0 {
                    out.push_str(sep);
                }
                push_stringify(item, space_punct, out);
            }
            out.push(']');
        }
        JVal::Obj(o) => {
            out.push('{');
            let sep = if space_punct { ", " } else { "," };
            let kv_sep = if space_punct { ": " } else { ":" };
            for (idx, (k, val)) in o.iter().enumerate() {
                if idx > 0 {
                    out.push_str(sep);
                }
                out.push_str(&json_escape(k));
                out.push_str(kv_sep);
                push_stringify(val, space_punct, out);
            }
            out.push('}');
        }
    }
}

pub fn json_stringify(v: &JVal, space_punct: bool) -> String {
    let mut out = String::new();
    push_stringify(v, space_punct, &mut out);
    out
}

/// Match Mistral InstructTokenizerV15 / v15 Jinja template tool canonicalization:
/// `[{"type": <type or "function">, "function": {"name": ..., "description": <or "">, "parameters": <or {}>}}]`
/// (dropping provider-only fields like `"strict"` inside `function`).
pub fn canonicalize_tools_v15(tools_arr: &JVal) -> String {
    let JVal::Arr(items) = tools_arr else {
        return String::new();
    };
    if items.is_empty() {
        return String::new();
    }
    let mut out_items = Vec::with_capacity(items.len());
    for item in items {
        let JVal::Obj(_) = item else { continue };
        let Some(fn_val @ JVal::Obj(_)) = item.get("function") else {
            continue;
        };
        let Some(JVal::Str(name)) = fn_val.get("name") else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let ttype = match item.get("type") {
            Some(JVal::Str(s)) if !s.is_empty() => s.clone(),
            _ => "function".to_string(),
        };
        let fdesc = match fn_val.get("description") {
            Some(JVal::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let fparams = match fn_val.get("parameters") {
            Some(pv) if !pv.is_null() => pv.clone(),
            _ => JVal::Obj(Vec::new()),
        };
        let fn_obj = JVal::Obj(vec![
            ("name".to_string(), JVal::Str(name.clone())),
            ("description".to_string(), JVal::Str(fdesc)),
            ("parameters".to_string(), fparams),
        ]);
        let tool_obj = JVal::Obj(vec![
            ("type".to_string(), JVal::Str(ttype)),
            ("function".to_string(), fn_obj),
        ]);
        out_items.push(tool_obj);
    }
    if out_items.is_empty() {
        return String::new();
    }
    json_stringify(&JVal::Arr(out_items), true)
}
