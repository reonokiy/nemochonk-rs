//! Mistral Tekken v15 BPE tokenizer & chat template formatter
//! matching `nemo_tekken.hpp` and `nemo_tekken.cpp`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::{append_utf8_cp, hex4, json_parse};
use crate::unicode;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String, // "system", "developer", "user", "assistant", "tool"
    pub content: String,
    pub reasoning_content: String,
    pub tool_call_id: String,
    pub tool_calls: Vec<ChatToolCall>,
}

const B64_T: [i8; 256] = {
    let mut t = [-1i8; 256];
    let mut i = 0u8;
    while i < 26 {
        t[(b'A' + i) as usize] = i as i8;
        t[(b'a' + i) as usize] = (i + 26) as i8;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        t[(b'0' + d) as usize] = (d + 52) as i8;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t
};

fn b64_decode(inp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((inp.len() * 3) / 4);
    let mut val = 0u32;
    let mut valb = -8i32;
    for &c in inp {
        let d = B64_T[c as usize];
        if d == -1 {
            continue;
        }
        val = (val << 6) + d as u32;
        valb += 6;
        if valb >= 0 {
            out.push(((val >> valb) & 0xFF) as u8);
            valb -= 8;
        }
    }
    out
}

#[derive(Clone, Copy)]
struct CpSpan {
    byte_start: usize,
    byte_len: usize,
    cp: u32,
    flags: u8,
}

fn pretokenize_tekken(text: &str) -> Vec<(usize, usize)> {
    let mut cps = Vec::with_capacity(text.len());
    for (byte_start, ch) in text.char_indices() {
        let cp = ch as u32;
        cps.push(CpSpan {
            byte_start,
            byte_len: ch.len_utf8(),
            cp,
            flags: unicode::cp_flags(cp),
        });
    }

    let mut spans = Vec::new();
    let n = cps.len();
    let mut i = 0usize;

    let span_bytes = |s_idx: usize, e_idx: usize| -> (usize, usize) {
        let start = cps[s_idx].byte_start;
        let last = cps[e_idx - 1];
        (start, last.byte_start + last.byte_len - start)
    };

    while i < n {
        // Alt 1 & 2: [^\r\n\p{L}\p{N}]? (U* L+ | U+ L*)
        let match_word = |start: usize| -> usize {
            let mut p = start;
            if p < n
                && cps[p].cp != '\r' as u32
                && cps[p].cp != '\n' as u32
                && !unicode::is_letter(cps[p].flags)
                && !unicode::is_number(cps[p].flags)
            {
                if p + 1 < n
                    && (unicode::is_upper_cls(cps[p + 1].flags)
                        || unicode::is_lower_cls(cps[p + 1].flags))
                {
                    p += 1;
                } else {
                    return start;
                }
            }
            let body_start = p;
            if body_start >= n {
                return start;
            }
            if !unicode::is_upper_cls(cps[body_start].flags)
                && !unicode::is_lower_cls(cps[body_start].flags)
            {
                return start;
            }
            let mut q = body_start;
            while q < n && unicode::is_upper_cls(cps[q].flags) {
                q += 1;
            }
            let mut best1 = start;
            let mut u_end = q;
            loop {
                let mut l_end = u_end;
                while l_end < n && unicode::is_lower_cls(cps[l_end].flags) {
                    l_end += 1;
                }
                if l_end > u_end {
                    best1 = l_end;
                    break;
                }
                if u_end == body_start {
                    break;
                }
                u_end -= 1;
            }
            if best1 > body_start {
                return best1;
            }
            if q > body_start {
                let mut l_end = q;
                while l_end < n && unicode::is_lower_cls(cps[l_end].flags) {
                    l_end += 1;
                }
                return l_end;
            }
            start
        };

        let end_i = match_word(i);
        if end_i > i {
            spans.push(span_bytes(i, end_i));
            i = end_i;
            continue;
        }

        // Alt 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
        if unicode::is_number(cps[i].flags) {
            let mut j = i;
            while j < n && unicode::is_number(cps[j].flags) {
                j += 1;
            }
            let rem = j - i;
            let take = if rem % 3 == 0 { 3 } else { rem % 3 };
            let end_i = i + take;
            spans.push(span_bytes(i, end_i));
            i = end_i;
            continue;
        }

        // Alt 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            let mut p = i;
            if p < n
                && cps[p].cp == ' ' as u32
                && p + 1 < n
                && !unicode::is_space(cps[p + 1].flags)
                && !unicode::is_letter(cps[p + 1].flags)
                && !unicode::is_number(cps[p + 1].flags)
            {
                p += 1;
            }
            let sym_start = p;
            while p < n
                && !unicode::is_space(cps[p].flags)
                && !unicode::is_letter(cps[p].flags)
                && !unicode::is_number(cps[p].flags)
            {
                p += 1;
            }
            if p > sym_start {
                while p < n
                    && (cps[p].cp == '\r' as u32
                        || cps[p].cp == '\n' as u32
                        || cps[p].cp == '/' as u32)
                {
                    p += 1;
                }
                spans.push(span_bytes(i, p));
                i = p;
                continue;
            }
        }

        // Alt 6: \s*[\r\n]+
        if unicode::is_space(cps[i].flags) {
            let mut p = i;
            while p < n && unicode::is_space(cps[p].flags) {
                p += 1;
            }
            let mut last_nl = i;
            let mut has_nl = false;
            for (k, c) in cps[i..p].iter().enumerate() {
                if c.cp == '\r' as u32 || c.cp == '\n' as u32 {
                    last_nl = i + k + 1;
                    has_nl = true;
                }
            }
            if has_nl {
                spans.push(span_bytes(i, last_nl));
                i = last_nl;
                continue;
            }
            // Alt 7: \s+(?!\S)
            if p < n && p - i > 1 {
                let end_i = p - 1;
                spans.push(span_bytes(i, end_i));
                i = end_i;
                continue;
            }
            // Alt 8: \s+
            spans.push(span_bytes(i, p));
            i = p;
            continue;
        }

        // Safety single-char fallback
        spans.push((cps[i].byte_start, cps[i].byte_len));
        i += 1;
    }
    spans
}

#[inline]
fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_tekken_string_bytes(b: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> bool {
    skip_ws(b, pos);
    if *pos >= b.len() || b[*pos] != b'"' {
        return false;
    }
    *pos += 1;
    out.clear();
    while *pos < b.len() && b[*pos] != b'"' {
        let c = b[*pos];
        if c == b'\\' {
            *pos += 1;
            if *pos >= b.len() {
                return false;
            }
            let esc = b[*pos];
            *pos += 1;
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
                    let Ok(mut cp) = hex4(b, pos) else {
                        return false;
                    };
                    if (0xD800..=0xDBFF).contains(&cp)
                        && b.len() - *pos >= 6
                        && b[*pos] == b'\\'
                        && b[*pos + 1] == b'u'
                    {
                        *pos += 2;
                        let Ok(lo) = hex4(b, pos) else {
                            return false;
                        };
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                    append_utf8_cp(out, cp);
                }
                _ => return false,
            }
        } else {
            out.push(c);
            *pos += 1;
        }
    }
    if *pos >= b.len() || b[*pos] != b'"' {
        return false;
    }
    *pos += 1;
    true
}

fn skip_json_value(b: &[u8], pos: &mut usize) {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return;
    }
    if b[*pos] == b'"' {
        let mut tmp = Vec::new();
        let _ = parse_tekken_string_bytes(b, pos, &mut tmp);
        return;
    }
    if b[*pos] == b'{' || b[*pos] == b'[' {
        let mut depth = 0i32;
        let mut in_str = false;
        while *pos < b.len() {
            let c = b[*pos];
            *pos += 1;
            if in_str {
                if c == b'\\' && *pos < b.len() {
                    *pos += 1;
                } else if c == b'"' {
                    in_str = false;
                }
            } else if c == b'"' {
                in_str = true;
            } else if c == b'{' || c == b'[' {
                depth += 1;
            } else if c == b'}' || c == b']' {
                depth -= 1;
                if depth == 0 {
                    return;
                }
            }
        }
        return;
    }
    while *pos < b.len()
        && !matches!(
            b[*pos],
            b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'
        )
    {
        *pos += 1;
    }
}

fn parse_i32_prefix(b: &[u8], pos: &mut usize) -> Option<i32> {
    skip_ws(b, pos);
    let start = *pos;
    if *pos < b.len() && (b[*pos] == b'-' || b[*pos] == b'+') {
        *pos += 1;
    }
    let digits_start = *pos;
    while *pos < b.len() && b[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos == digits_start {
        return None;
    }
    std::str::from_utf8(&b[start..*pos]).ok()?.parse::<i32>().ok()
}

#[derive(Debug, Clone)]
pub struct TekkenTokenizer {
    loaded: bool,
    num_vocab_tokens: i32,
    num_special_tokens: i32,
    bos_id: i32,
    eos_id: i32,
    inst_id: i32,
    end_inst_id: i32,
    avail_tools_id: i32,
    end_avail_tools_id: i32,
    tool_results_id: i32,
    end_tool_results_id: i32,
    tool_calls_id: i32,
    sys_id: i32,
    end_sys_id: i32,
    args_id: i32,
    call_id: i32,
    think_id: i32,
    end_think_id: i32,
    settings_id: i32,
    end_settings_id: i32,

    id_to_bytes: Vec<Vec<u8>>,
    is_control: Vec<u8>,
    bytes_to_rank: HashMap<Vec<u8>, i32>,
    special_to_id: HashMap<String, i32>,
    special_sorted: Vec<(String, i32)>,
}

impl Default for TekkenTokenizer {
    fn default() -> Self {
        Self {
            loaded: false,
            num_vocab_tokens: 262144,
            num_special_tokens: 1000,
            bos_id: 1,
            eos_id: 2,
            inst_id: 3,
            end_inst_id: 4,
            avail_tools_id: 5,
            end_avail_tools_id: 6,
            tool_results_id: 7,
            end_tool_results_id: 8,
            tool_calls_id: 9,
            sys_id: 17,
            end_sys_id: 18,
            args_id: 32,
            call_id: 33,
            think_id: 34,
            end_think_id: 35,
            settings_id: 36,
            end_settings_id: 37,
            id_to_bytes: Vec::new(),
            is_control: Vec::new(),
            bytes_to_rank: HashMap::new(),
            special_to_id: HashMap::new(),
            special_sorted: Vec::new(),
        }
    }
}

impl TekkenTokenizer {
    pub fn load<P: AsRef<Path>>(tekken_json_path: P) -> Result<Self, String> {
        let path = tekken_json_path.as_ref();
        let data = fs::read(path)
            .map_err(|e| format!("Failed to open tekken.json {}: {e}", path.display()))?;
        let b = data.as_slice();
        let mut pos = 0usize;
        skip_ws(b, &mut pos);
        if pos >= b.len() || b[pos] != b'{' {
            return Err("tekken.json: expected root object".to_string());
        }
        pos += 1;

        let mut tok = Self::default();
        let mut vocab_tmp: Vec<(i32, Vec<u8>)> = Vec::new();
        let mut spec_tmp: Vec<(i32, String, bool)> = Vec::new();
        let mut key_buf = Vec::new();
        let mut fk_buf = Vec::new();
        let mut fv_buf = Vec::new();

        while pos < b.len() {
            skip_ws(b, &mut pos);
            if pos < b.len() && b[pos] == b'}' {
                break;
            }
            if !parse_tekken_string_bytes(b, &mut pos, &mut key_buf) {
                return Err("tekken.json: bad key".to_string());
            }
            skip_ws(b, &mut pos);
            if pos >= b.len() || b[pos] != b':' {
                return Err("tekken.json: expected ':'".to_string());
            }
            pos += 1;
            skip_ws(b, &mut pos);

            match key_buf.as_slice() {
                b"config" => {
                    let s0 = pos;
                    skip_json_value(b, &mut pos);
                    let cfg_str = std::str::from_utf8(&b[s0..pos])
                        .map_err(|_| "tekken.json: invalid UTF-8 in config".to_string())?;
                    let cfg = json_parse(cfg_str)?;
                    if let Some(nv) = cfg.get("num_vocab_tokens") {
                        tok.num_vocab_tokens = nv.as_i64()? as i32;
                    }
                    if let Some(ns) = cfg.get("default_num_special_tokens") {
                        tok.num_special_tokens = ns.as_i64()? as i32;
                    }
                }
                b"special_tokens" => {
                    let s0 = pos;
                    skip_json_value(b, &mut pos);
                    let sp_str = std::str::from_utf8(&b[s0..pos])
                        .map_err(|_| "tekken.json: invalid UTF-8 in special_tokens".to_string())?;
                    let sp = json_parse(sp_str)?;
                    for item in sp.as_arr()? {
                        let r = item.at("rank")?.as_i64()? as i32;
                        let ts = item.at("token_str")?.as_str()?.to_string();
                        let ic = item.at("is_control")?.as_bool()?;
                        spec_tmp.push((r, ts, ic));
                    }
                }
                b"vocab" => {
                    if pos >= b.len() || b[pos] != b'[' {
                        return Err("tekken.json: expected vocab array".to_string());
                    }
                    pos += 1;
                    vocab_tmp.reserve(262000);
                    while pos < b.len() {
                        skip_ws(b, &mut pos);
                        if pos < b.len() && b[pos] == b']' {
                            pos += 1;
                            break;
                        }
                        if pos >= b.len() || b[pos] != b'{' {
                            return Err("tekken.json: expected vocab object".to_string());
                        }
                        pos += 1;
                        let mut rk = -1i32;
                        let mut tb = Vec::new();
                        while pos < b.len() {
                            skip_ws(b, &mut pos);
                            if pos < b.len() && b[pos] == b'}' {
                                pos += 1;
                                break;
                            }
                            if !parse_tekken_string_bytes(b, &mut pos, &mut fk_buf) {
                                return Err("tekken.json: bad vocab key".to_string());
                            }
                            skip_ws(b, &mut pos);
                            if pos < b.len() && b[pos] == b':' {
                                pos += 1;
                            }
                            skip_ws(b, &mut pos);
                            if fk_buf.as_slice() == b"rank" {
                                rk = parse_i32_prefix(b, &mut pos)
                                    .ok_or_else(|| "tekken.json: bad vocab rank".to_string())?;
                            } else if fk_buf.as_slice() == b"token_bytes" {
                                if !parse_tekken_string_bytes(b, &mut pos, &mut fv_buf) {
                                    return Err("tekken.json: bad token_bytes".to_string());
                                }
                                tb = b64_decode(&fv_buf);
                            } else {
                                skip_json_value(b, &mut pos);
                            }
                            skip_ws(b, &mut pos);
                            if pos < b.len() && b[pos] == b',' {
                                pos += 1;
                            }
                        }
                        if rk >= 0 {
                            vocab_tmp.push((rk, tb));
                        }
                        skip_ws(b, &mut pos);
                        if pos < b.len() && b[pos] == b',' {
                            pos += 1;
                        }
                    }
                }
                _ => skip_json_value(b, &mut pos),
            }
            skip_ws(b, &mut pos);
            if pos < b.len() && b[pos] == b',' {
                pos += 1;
            }
        }

        if tok.num_vocab_tokens <= 0
            || tok.num_special_tokens < 0
            || tok.num_special_tokens > tok.num_vocab_tokens
        {
            return Err("tekken.json: invalid vocab/special token counts".to_string());
        }

        let inner_vocab = tok.num_vocab_tokens - tok.num_special_tokens;
        let total_vocab = tok.num_vocab_tokens as usize;
        let n_spec = tok.num_special_tokens as usize;
        tok.id_to_bytes = vec![Vec::new(); total_vocab];
        tok.is_control = vec![0u8; total_vocab];
        tok.bytes_to_rank.reserve(inner_vocab as usize);

        for i in 0..n_spec {
            let nm = format!("<SPECIAL_{i}>");
            tok.id_to_bytes[i] = nm.as_bytes().to_vec();
            tok.is_control[i] = 1;
            tok.special_to_id.insert(nm, i as i32);
        }
        for (rank, st, ctrl) in &spec_tmp {
            if *rank >= 0 && *rank < tok.num_special_tokens {
                let idx = *rank as usize;
                tok.id_to_bytes[idx] = st.as_bytes().to_vec();
                tok.is_control[idx] = if *ctrl { 1 } else { 0 };
                tok.special_to_id.insert(st.clone(), *rank);
                tok.special_sorted.push((st.clone(), *rank));
            }
        }
        tok.special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        if let Some(&id) = tok.special_to_id.get("<s>") {
            tok.bos_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("</s>") {
            tok.eos_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[INST]") {
            tok.inst_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/INST]") {
            tok.end_inst_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[AVAILABLE_TOOLS]") {
            tok.avail_tools_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/AVAILABLE_TOOLS]") {
            tok.end_avail_tools_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[TOOL_RESULTS]") {
            tok.tool_results_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/TOOL_RESULTS]") {
            tok.end_tool_results_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[TOOL_CALLS]") {
            tok.tool_calls_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[SYSTEM_PROMPT]") {
            tok.sys_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/SYSTEM_PROMPT]") {
            tok.end_sys_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[ARGS]") {
            tok.args_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[CALL_ID]") {
            tok.call_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[THINK]") {
            tok.think_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/THINK]") {
            tok.end_think_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[MODEL_SETTINGS]") {
            tok.settings_id = id;
        }
        if let Some(&id) = tok.special_to_id.get("[/MODEL_SETTINGS]") {
            tok.end_settings_id = id;
        }

        for (rank, bytes) in vocab_tmp {
            if rank >= 0 && rank < inner_vocab {
                let tid = (rank + tok.num_special_tokens) as usize;
                tok.id_to_bytes[tid] = bytes.clone();
                tok.bytes_to_rank.insert(bytes, rank);
            }
        }

        tok.loaded = !tok.bytes_to_rank.is_empty();
        if !tok.loaded {
            return Err("tekken.json loaded empty vocab".to_string());
        }
        Ok(tok)
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        self.loaded
    }
    #[inline]
    pub fn bos_id(&self) -> i32 {
        self.bos_id
    }
    #[inline]
    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }
    #[inline]
    pub fn inst_id(&self) -> i32 {
        self.inst_id
    }
    #[inline]
    pub fn end_inst_id(&self) -> i32 {
        self.end_inst_id
    }
    #[inline]
    pub fn avail_tools_id(&self) -> i32 {
        self.avail_tools_id
    }
    #[inline]
    pub fn end_avail_tools_id(&self) -> i32 {
        self.end_avail_tools_id
    }
    #[inline]
    pub fn tool_results_id(&self) -> i32 {
        self.tool_results_id
    }
    #[inline]
    pub fn end_tool_results_id(&self) -> i32 {
        self.end_tool_results_id
    }
    #[inline]
    pub fn tool_calls_id(&self) -> i32 {
        self.tool_calls_id
    }
    #[inline]
    pub fn sys_id(&self) -> i32 {
        self.sys_id
    }
    #[inline]
    pub fn end_sys_id(&self) -> i32 {
        self.end_sys_id
    }
    #[inline]
    pub fn args_id(&self) -> i32 {
        self.args_id
    }
    #[inline]
    pub fn call_id(&self) -> i32 {
        self.call_id
    }
    #[inline]
    pub fn think_id(&self) -> i32 {
        self.think_id
    }
    #[inline]
    pub fn end_think_id(&self) -> i32 {
        self.end_think_id
    }
    #[inline]
    pub fn settings_id(&self) -> i32 {
        self.settings_id
    }
    #[inline]
    pub fn end_settings_id(&self) -> i32 {
        self.end_settings_id
    }
    #[inline]
    pub fn num_vocab(&self) -> i32 {
        self.num_vocab_tokens
    }
    #[inline]
    pub fn num_special_tokens(&self) -> i32 {
        self.num_special_tokens
    }

    fn bpe_encode_chunk(&self, data: &[u8], out: &mut Vec<i32>) {
        let len = data.len();
        if len == 0 {
            return;
        }
        if let Some(&rank) = self.bytes_to_rank.get(data) {
            out.push(rank + self.num_special_tokens);
            return;
        }
        if len == 1 {
            out.push(data[0] as i32 + self.num_special_tokens);
            return;
        }

        let mut parts: Vec<(usize, usize)> = (0..len).map(|i| (i, 1)).collect();
        let get_rank = |parts: &[(usize, usize)], idx: usize| -> i32 {
            if idx + 1 >= parts.len() {
                return i32::MAX;
            }
            let start = parts[idx].0;
            let merged_len = parts[idx].1 + parts[idx + 1].1;
            self.bytes_to_rank
                .get(&data[start..start + merged_len])
                .copied()
                .unwrap_or(i32::MAX)
        };

        let mut ranks: Vec<i32> = (0..len - 1).map(|i| get_rank(&parts, i)).collect();

        while parts.len() > 1 {
            let mut min_rank = i32::MAX;
            let mut min_idx = 0usize;
            for (idx, &rk) in ranks.iter().enumerate() {
                if rk < min_rank {
                    min_rank = rk;
                    min_idx = idx;
                }
            }
            if min_rank == i32::MAX {
                break;
            }

            parts[min_idx].1 += parts[min_idx + 1].1;
            parts.remove(min_idx + 1);
            ranks.remove(min_idx);
            if min_idx < ranks.len() {
                ranks[min_idx] = get_rank(&parts, min_idx);
            }
            if min_idx > 0 {
                ranks[min_idx - 1] = get_rank(&parts, min_idx - 1);
            }
        }

        for (start, plen) in parts {
            let slice = &data[start..start + plen];
            if let Some(&rank) = self.bytes_to_rank.get(slice) {
                out.push(rank + self.num_special_tokens);
            } else {
                for &byte in slice {
                    out.push(byte as i32 + self.num_special_tokens);
                }
            }
        }
    }

    pub fn encode_piece(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        let spans = pretokenize_tekken(text);
        let bytes = text.as_bytes();
        for (start, len) in spans {
            self.bpe_encode_chunk(&bytes[start..start + len], &mut out);
        }
        out
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }
        let b = text.as_bytes();
        let mut pos = 0usize;
        while pos < b.len() {
            let mut found: Option<(i32, usize)> = None;
            if b[pos] == b'<' || b[pos] == b'[' {
                for (sp, id) in &self.special_sorted {
                    if b[pos..].starts_with(sp.as_bytes()) {
                        found = Some((*id, sp.len()));
                        break;
                    }
                }
            }
            if let Some((id, flen)) = found {
                out.push(id);
                pos += flen;
            } else {
                let mut next_pos = pos + 1;
                while next_pos < b.len() {
                    if b[next_pos] == b'<' || b[next_pos] == b'[' {
                        let hit = self
                            .special_sorted
                            .iter()
                            .any(|(sp, _)| b[next_pos..].starts_with(sp.as_bytes()));
                        if hit {
                            break;
                        }
                    }
                    next_pos += 1;
                }
                let ids = self.encode_piece(&text[pos..next_pos]);
                out.extend_from_slice(&ids);
                pos = next_pos;
            }
        }
        if add_eos {
            out.push(self.eos_id);
        }
        out
    }

    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: &str,
        available_tools_json: &str,
    ) -> Vec<i32> {
        let eff = normalize_effort(reasoning_effort);

        // 1. Map developer -> system and coalesce consecutive user messages
        let mut norm_msgs: Vec<ChatMessage> = Vec::with_capacity(messages.len());
        for raw_m in messages {
            let mut m = raw_m.clone();
            if m.role == "developer" {
                m.role = "system".to_string();
            }
            if m.role == "user" && norm_msgs.last().is_some_and(|prev| prev.role == "user") {
                let prev = norm_msgs.last_mut().unwrap();
                if !prev.content.is_empty() && !m.content.is_empty() {
                    prev.content.push_str("\n\n");
                }
                prev.content.push_str(&m.content);
            } else {
                norm_msgs.push(m);
            }
        }

        // Reorder contiguous tool messages to match preceding assistant tool_calls
        let mut i = 0usize;
        while i < norm_msgs.len() {
            if norm_msgs[i].role != "tool" {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < norm_msgs.len() && norm_msgs[j].role == "tool" {
                j += 1;
            }
            if i > 0 && norm_msgs[i - 1].role == "assistant" && !norm_msgs[i - 1].tool_calls.is_empty()
            {
                let tcalls = norm_msgs[i - 1].tool_calls.clone();
                let call_rank = |tcid: &str| -> usize {
                    if tcid.is_empty() {
                        return tcalls.len();
                    }
                    tcalls
                        .iter()
                        .position(|tc| tc.id == tcid)
                        .unwrap_or(tcalls.len())
                };
                norm_msgs[i..j].sort_by_key(|m| call_rank(&m.tool_call_id));
            }
            i = j;
        }

        let append_piece = |dst: &mut Vec<i32>, txt: &str| {
            if !txt.is_empty() {
                dst.extend_from_slice(&self.encode_piece(txt));
            }
        };

        let emit_tools_and_settings = |dst: &mut Vec<i32>| {
            if !available_tools_json.is_empty() {
                dst.push(self.avail_tools_id);
                append_piece(dst, available_tools_json);
                dst.push(self.end_avail_tools_id);
            }
            if !eff.is_empty() {
                dst.push(self.settings_id);
                append_piece(dst, &format!("{{\"reasoning_effort\": \"{eff}\"}}"));
                dst.push(self.end_settings_id);
            }
        };

        let mut out = Vec::new();
        out.push(self.bos_id);
        let mut emitted_tools_and_settings = false;

        for m in &norm_msgs {
            if m.role == "system" {
                out.push(self.sys_id);
                append_piece(&mut out, &m.content);
                out.push(self.end_sys_id);
            } else if m.role == "user" {
                if !emitted_tools_and_settings {
                    emit_tools_and_settings(&mut out);
                    emitted_tools_and_settings = true;
                }
                out.push(self.inst_id);
                append_piece(&mut out, &m.content);
                out.push(self.end_inst_id);
            } else if m.role == "assistant" {
                if !m.reasoning_content.is_empty() {
                    out.push(self.think_id);
                    append_piece(&mut out, &m.reasoning_content);
                    out.push(self.end_think_id);
                }
                if !m.content.is_empty() {
                    if m.reasoning_content.is_empty() && m.content.starts_with("[THINK]") {
                        let open_len = 7;
                        if let Some(rel_close) = m.content[open_len..].find("[/THINK]") {
                            let close_pos = open_len + rel_close;
                            out.push(self.think_id);
                            append_piece(&mut out, &m.content[open_len..close_pos]);
                            out.push(self.end_think_id);
                            append_piece(&mut out, &m.content[close_pos + 8..]);
                        } else {
                            out.push(self.think_id);
                            append_piece(&mut out, &m.content[open_len..]);
                        }
                    } else {
                        append_piece(&mut out, &m.content);
                    }
                }
                for tc in &m.tool_calls {
                    out.push(self.tool_calls_id);
                    append_piece(&mut out, &tc.name);
                    out.push(self.args_id);
                    let args = if tc.arguments_json.is_empty() {
                        "{}"
                    } else {
                        tc.arguments_json.as_str()
                    };
                    append_piece(&mut out, args);
                }
                out.push(self.eos_id);
            } else if m.role == "tool" {
                out.push(self.tool_results_id);
                append_piece(&mut out, &m.content);
                out.push(self.end_tool_results_id);
            }
        }

        if !emitted_tools_and_settings {
            emit_tools_and_settings(&mut out);
        }
        out
    }

    #[inline]
    pub fn decode_token_bytes(&self, id: i32, skip_special: bool) -> &[u8] {
        if id < 0 || id as usize >= self.id_to_bytes.len() {
            return &[];
        }
        let idx = id as usize;
        if id < self.num_special_tokens && skip_special && self.is_control[idx] != 0 {
            return &[];
        }
        &self.id_to_bytes[idx]
    }

    #[inline]
    pub fn decode_token(&self, id: i32, skip_special: bool) -> String {
        String::from_utf8_lossy(self.decode_token_bytes(id, skip_special)).into_owned()
    }

    pub fn decode_bytes(&self, ids: &[i32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.decode_token_bytes(id, skip_special));
        }
        out
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let bytes = self.decode_bytes(ids, skip_special);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn normalize_effort(raw: &str) -> String {
    let s = raw.to_ascii_lowercase();
    match s.as_str() {
        "" | "none" => String::new(),
        "low" | "minimal" | "off" => "low".to_string(),
        "high" | "medium" => "high".to_string(),
        "max" | "xhigh" => "max".to_string(),
        _ => raw.to_string(),
    }
}
