//! Self-contained multi-threaded POSIX/TCP OpenAI-compatible HTTP server.
//!
//! Endpoints:
//! - `OPTIONS *` -> 204 CORS
//! - `GET /health` -> engine/VRAM status JSON (lock-free cached snapshot)
//! - `GET /v1/models` -> OpenAI model list
//! - `POST /v1/chat/completions` -> streaming SSE & non-streaming JSON with `usage` and `timings`

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use strata_core::{
    canonicalize_tools_v15, json_escape, json_parse, json_stringify, utf8_maybe_incomplete_tail,
    utf8_valid_char_len, ChatMessage, ChatToolCall, JVal,
};

use crate::engine::{EngineApi, EngineStats, GenStats, TokenizerApi};
use crate::sampling::SampleParams;

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

fn read_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let mut hdr_end = None;
    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return None,
        };
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            hdr_end = Some(pos);
            break;
        }
        if raw.len() > (1 << 20) {
            return None;
        }
    }
    let hdr_end = hdr_end?;
    let hdr = std::str::from_utf8(&raw[..hdr_end]).ok()?;
    let line_end = hdr.find("\r\n").unwrap_or(hdr.len());
    let req_line = &hdr[..line_end];
    let mut parts = req_line.split(' ');
    let method = parts.next()?.to_string();
    let raw_path = parts.next()?;
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

    let mut content_len: usize = 0;
    for line in hdr.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_len > (32 << 20) {
        return None;
    }

    let mut body_bytes = raw[hdr_end + 4..].to_vec();
    while body_bytes.len() < content_len {
        let want = (content_len - body_bytes.len()).min(buf.len());
        match stream.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => body_bytes.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    body_bytes.truncate(content_len);
    let body = String::from_utf8(body_bytes).ok()?;
    Some(HttpRequest { method, path, body })
}

fn send_all(stream: &mut TcpStream, data: &[u8]) -> bool {
    stream.write_all(data).is_ok()
}

fn send_http_json(stream: &mut TcpStream, status: u16, status_text: &str, json_body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} {status_text}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {json_body}",
        json_body.len()
    );
    let _ = send_all(stream, resp.as_bytes());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutState {
    Content,
    Think,
    ToolName,
    ToolCallId,
    ToolArgs,
}

fn ready_utf8_prefix(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rem = &bytes[i..];
        let clen = utf8_valid_char_len(rem);
        if clen > 0 {
            i += clen;
        } else if utf8_maybe_incomplete_tail(rem) {
            break;
        } else {
            i += 1;
        }
    }
    i
}

pub fn build_health_json(st: &EngineStats) -> String {
    format!(
        "{{\"status\":\"ok\",\"arch\":{},\"gpu\":{},\"gcn_arch\":{},\
         \"vram_used_mb\":{},\"ram_used_mb\":{},\"gpu_experts_per_layer\":{},\
         \"cpu_experts_per_layer\":{}}}",
        json_escape(&st.arch),
        json_escape(&st.gpu_name),
        json_escape(&st.gcn_arch),
        st.vram_used_bytes / (1024 * 1024),
        st.ram_used_bytes / (1024 * 1024),
        st.gpu_experts_per_layer,
        st.cpu_experts_per_layer
    )
}

pub fn models_list_json() -> &'static str {
    "{\"object\":\"list\",\"data\":[\
     {\"id\":\"mistral-5-nano-s2k\",\"object\":\"model\",\"owned_by\":\"mistralai\"},\
     {\"id\":\"mistral-5-nano-s3k\",\"object\":\"model\",\"owned_by\":\"mistralai\"},\
     {\"id\":\"nemochonk-nano\",\"object\":\"model\",\"owned_by\":\"mistralai\"}\
     ]}"
}

struct ServerCtx<E: EngineApi + 'static, T: TokenizerApi + 'static> {
    engine: Mutex<E>,
    tok: Arc<T>,
    stats_snapshot: EngineStats,
    max_ctx: i32,
    default_reasoning_effort: String,
    req_seq: AtomicU64,
}

struct StreamEmitter<'a, T: TokenizerApi> {
    cfd: Option<&'a mut TcpStream>,
    tok: &'a T,
    rid: u64,
    cmpl_id: &'a str,
    created: i64,
    model_name: &'a str,
    stream_sse: bool,
    state: OutState,
    pending_utf8: String,
    cur_call_id_override: String,
    cur_tool_header_sent: bool,
    just_exited_think: bool,
    acc_reasoning: String,
    acc_content: String,
    acc_tools: Vec<ChatToolCall>,
    client_disconnected: bool,
}

impl<'a, T: TokenizerApi> StreamEmitter<'a, T> {
    fn send_sse_chunk(&mut self, delta_json: &str, finish_reason: Option<&str>) -> bool {
        let Some(cfd) = self.cfd.as_deref_mut() else {
            return true;
        };
        let fin_str = match finish_reason {
            Some(fr) => json_escape(fr),
            None => "null".to_string(),
        };
        let ev = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\
             \"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":{fin_str}}}]}}\n\n",
            json_escape(self.cmpl_id),
            self.created,
            json_escape(self.model_name)
        );
        if !send_all(cfd, ev.as_bytes()) {
            self.client_disconnected = true;
            return false;
        }
        true
    }

    fn emit_tool_header(&mut self) -> bool {
        if self.cur_tool_header_sent || self.acc_tools.is_empty() {
            return true;
        }
        let idx = self.acc_tools.len() - 1;
        let tc = &mut self.acc_tools[idx];
        tc.name = tc.name.trim().to_string();
        let ovr = self.cur_call_id_override.trim().to_string();
        if !ovr.is_empty() {
            tc.id = ovr;
        }
        let tc_id = tc.id.clone();
        let tc_name = tc.name.clone();
        self.cur_call_id_override.clear();
        self.cur_tool_header_sent = true;
        if !self.stream_sse {
            return true;
        }
        let dj = format!(
            "{{\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\
             \"function\":{{\"name\":{},\"arguments\":\"\"}}}}]}}",
            json_escape(&tc_id),
            json_escape(&tc_name)
        );
        self.send_sse_chunk(&dj, None)
    }

    fn flush_utf8(&mut self, force_all: bool) -> bool {
        if self.just_exited_think && self.state == OutState::Content {
            let trimmed = self.pending_utf8.trim_start_matches(['\r', '\n']);
            if trimmed.len() < self.pending_utf8.len() {
                self.pending_utf8 = trimmed.to_string();
            }
            if !self.pending_utf8.is_empty() {
                self.just_exited_think = false;
            }
        }
        let ready = if force_all {
            self.pending_utf8.len()
        } else {
            ready_utf8_prefix(&self.pending_utf8)
        };
        if ready == 0 {
            return true;
        }
        let piece: String = self.pending_utf8.drain(..ready).collect();
        match self.state {
            OutState::Think => {
                self.acc_reasoning.push_str(&piece);
                if self.stream_sse {
                    let dj = format!("{{\"reasoning_content\":{}}}", json_escape(&piece));
                    return self.send_sse_chunk(&dj, None);
                }
            }
            OutState::Content => {
                self.acc_content.push_str(&piece);
                if self.stream_sse {
                    let dj = format!("{{\"content\":{}}}", json_escape(&piece));
                    return self.send_sse_chunk(&dj, None);
                }
            }
            OutState::ToolArgs => {
                if let Some(tc) = self.acc_tools.last_mut() {
                    tc.arguments_json.push_str(&piece);
                    if self.stream_sse {
                        let dj = format!(
                            "{{\"tool_calls\":[{{\"index\":{},\"function\":{{\"arguments\":{}}}}}]}}",
                            self.acc_tools.len() - 1,
                            json_escape(&piece)
                        );
                        return self.send_sse_chunk(&dj, None);
                    }
                }
            }
            _ => {}
        }
        true
    }

    fn finish_active_tool_args(&mut self) -> bool {
        if self.acc_tools.is_empty() {
            return true;
        }
        if !self.emit_tool_header() {
            return false;
        }
        let idx = self.acc_tools.len() - 1;
        if self.acc_tools[idx].arguments_json.is_empty() {
            self.acc_tools[idx].arguments_json = "{}".to_string();
            if self.stream_sse {
                let dj = format!(
                    "{{\"tool_calls\":[{{\"index\":{idx},\"function\":{{\"arguments\":\"{{}}\"}}}}]}}"
                );
                if !self.send_sse_chunk(&dj, None) {
                    return false;
                }
            }
        }
        true
    }

    fn on_token(&mut self, tid: i32) -> bool {
        if tid == self.tok.think_id() && self.state == OutState::Content {
            if !self.flush_utf8(true) {
                return false;
            }
            self.just_exited_think = false;
            self.state = OutState::Think;
            return true;
        }
        if tid == self.tok.end_think_id() && self.state == OutState::Think {
            if !self.flush_utf8(true) {
                return false;
            }
            self.state = OutState::Content;
            self.just_exited_think = true;
            return true;
        }
        if tid == self.tok.tool_calls_id() {
            if !self.flush_utf8(true) {
                return false;
            }
            if matches!(
                self.state,
                OutState::ToolName | OutState::ToolCallId | OutState::ToolArgs
            ) && !self.finish_active_tool_args()
            {
                return false;
            }
            let tc = ChatToolCall {
                id: format!("call_nemo_{}_{}", self.rid, self.acc_tools.len()),
                name: String::new(),
                arguments_json: String::new(),
            };
            self.acc_tools.push(tc);
            self.cur_call_id_override.clear();
            self.cur_tool_header_sent = false;
            self.just_exited_think = false;
            self.state = OutState::ToolName;
            return true;
        }
        if self.state == OutState::ToolName {
            if tid == self.tok.call_id() {
                self.state = OutState::ToolCallId;
                return true;
            }
            if tid == self.tok.args_id() {
                if !self.emit_tool_header() {
                    return false;
                }
                self.state = OutState::ToolArgs;
                return true;
            }
            if let Some(tc) = self.acc_tools.last_mut() {
                tc.name.push_str(&self.tok.decode_token(tid, true));
            }
            return true;
        }
        if self.state == OutState::ToolCallId {
            if tid == self.tok.args_id() {
                if !self.emit_tool_header() {
                    return false;
                }
                self.state = OutState::ToolArgs;
                return true;
            }
            self.cur_call_id_override
                .push_str(&self.tok.decode_token(tid, true));
            return true;
        }
        let s = self.tok.decode_token(tid, true);
        if s.is_empty() {
            return true;
        }
        self.pending_utf8.push_str(&s);
        self.flush_utf8(false)
    }
}

fn handle_chat_completions<E: EngineApi + 'static, T: TokenizerApi + 'static>(
    cfd: &mut TcpStream,
    ctx: &ServerCtx<E, T>,
    body: &str,
) {
    if !ctx.tok.is_loaded() {
        send_http_json(
            cfd,
            500,
            "Internal Server Error",
            "{\"error\":{\"message\":\"tekken.json not loaded; pass --tekken <path>\"}}",
        );
        return;
    }

    let req = match json_parse(body) {
        Ok(r) => r,
        Err(e) => {
            send_http_json(
                cfd,
                400,
                "Bad Request",
                &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e)),
            );
            return;
        }
    };

    let parse_res = (|| -> Result<_, String> {
        let mut tools_disabled = false;
        if let Some(JVal::Str(tc)) = req.get("tool_choice") {
            if tc == "none" {
                tools_disabled = true;
            }
        }
        let mut tools_json = String::new();
        if !tools_disabled {
            if let Some(tv @ JVal::Arr(arr)) = req.get("tools") {
                if !arr.is_empty() {
                    tools_json = canonicalize_tools_v15(tv);
                }
            }
        }

        let marr = req.at("messages")?.as_arr()?;
        let mut msgs = Vec::with_capacity(marr.len());
        for m in marr {
            let mut cm = ChatMessage::default();
            cm.role = m.at("role")?.as_str()?.to_string();
            if let Some(cv) = m.get("content") {
                match cv {
                    JVal::Str(s) => cm.content = s.clone(),
                    JVal::Arr(parts) => {
                        for part in parts {
                            if let Some(JVal::Str(pt)) = part.get("type") {
                                if pt == "thinking" {
                                    if let Some(JVal::Str(th)) = part.get("thinking") {
                                        if !cm.reasoning_content.is_empty() && !th.is_empty() {
                                            cm.reasoning_content.push_str("\n\n");
                                        }
                                        cm.reasoning_content.push_str(th);
                                    }
                                    continue;
                                }
                            }
                            if let Some(JVal::Str(tx)) = part.get("text") {
                                cm.content.push_str(tx);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if cm.reasoning_content.is_empty() {
                if let Some(JVal::Str(rc)) = m.get("reasoning_content") {
                    cm.reasoning_content = rc.clone();
                } else if let Some(JVal::Str(r)) = m.get("reasoning") {
                    cm.reasoning_content = r.clone();
                }
            }
            if let Some(JVal::Str(cid)) = m.get("tool_call_id") {
                cm.tool_call_id = cid.clone();
            } else if let Some(JVal::Str(cid2)) = m.get("call_id") {
                cm.tool_call_id = cid2.clone();
            }
            if let Some(JVal::Arr(tcs)) = m.get("tool_calls") {
                for call in tcs {
                    if !matches!(call, JVal::Obj(_)) {
                        continue;
                    }
                    let mut ctc = ChatToolCall::default();
                    if let Some(JVal::Str(idv)) = call.get("id") {
                        ctc.id = idv.clone();
                    }
                    if let Some(fn_val @ JVal::Obj(_)) = call.get("function") {
                        if let Some(JVal::Str(nm)) = fn_val.get("name") {
                            ctc.name = nm.clone();
                        }
                        ctc.arguments_json = match fn_val.get("arguments") {
                            Some(av) if !av.is_null() => match av {
                                JVal::Str(s) => {
                                    if s.is_empty() {
                                        "{}".to_string()
                                    } else {
                                        json_parse(s)
                                            .map(|v| json_stringify(&v, true))
                                            .unwrap_or_else(|_| s.clone())
                                    }
                                }
                                JVal::Arr(_) | JVal::Obj(_) => json_stringify(av, true),
                                _ => "{}".to_string(),
                            },
                            _ => "{}".to_string(),
                        };
                    }
                    if !ctc.name.is_empty() {
                        cm.tool_calls.push(ctc);
                    }
                }
            }
            msgs.push(cm);
        }

        let mut max_tokens = 4096i32;
        if let Some(mt) = req.get("max_tokens").filter(|v| !v.is_null()) {
            max_tokens = mt.as_i64()? as i32;
        } else if let Some(mt2) = req.get("max_completion_tokens").filter(|v| !v.is_null()) {
            max_tokens = mt2.as_i64()? as i32;
        }

        let mut sp = SampleParams::default();
        if let Some(v) = req.get("temperature").filter(|v| !v.is_null()) {
            sp.temperature = v.as_f64()? as f32;
        }
        if let Some(v) = req.get("top_p").filter(|v| !v.is_null()) {
            sp.top_p = v.as_f64()? as f32;
        }
        if let Some(v) = req.get("top_k").filter(|v| !v.is_null()) {
            sp.top_k = v.as_i64()? as i32;
        }
        let mut has_seed = false;
        if let Some(v) = req.get("seed").filter(|v| !v.is_null()) {
            sp.seed = v.as_i64()? as u64;
            has_seed = true;
        }

        let effort = match req.get("reasoning_effort") {
            Some(JVal::Str(s)) => s.clone(),
            _ => ctx.default_reasoning_effort.clone(),
        };

        let stream_sse = matches!(req.get("stream"), Some(JVal::Bool(true)));
        let mut include_usage = true;
        if let Some(so @ JVal::Obj(_)) = req.get("stream_options") {
            if let Some(JVal::Bool(iu)) = so.get("include_usage") {
                include_usage = *iu;
            }
        }

        let model_name = match req.get("model") {
            Some(JVal::Str(s)) if !s.is_empty() => s.clone(),
            _ => "mistral-5-nano-s2k".to_string(),
        };

        Ok((
            msgs,
            tools_json,
            max_tokens,
            sp,
            has_seed,
            effort,
            stream_sse,
            include_usage,
            model_name,
        ))
    })();

    let (
        msgs,
        tools_json,
        max_tokens,
        mut sp,
        has_seed,
        effort,
        stream_sse,
        include_usage,
        model_name,
    ) = match parse_res {
        Ok(v) => v,
        Err(msg) => {
            send_http_json(
                cfd,
                400,
                "Bad Request",
                &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&msg)),
            );
            return;
        }
    };

    let rid = ctx.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
    if sp.temperature > 0.0 && !has_seed {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        sp.seed = (ns ^ rid.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
    }

    let prompt_ids = ctx.tok.encode_chat(&msgs, &effort, &tools_json);
    if prompt_ids.len() as i32 > ctx.max_ctx {
        let msg = format!("Prompt exceeds max_ctx ({} > {})", prompt_ids.len(), ctx.max_ctx);
        send_http_json(
            cfd,
            400,
            "Bad Request",
            &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&msg)),
        );
        return;
    }

    let cmpl_id = format!("chatcmpl-nemo-{rid}");
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    if stream_sse {
        let sse_hdr = "HTTP/1.1 200 OK\r\n\
                       Content-Type: text/event-stream\r\n\
                       Cache-Control: no-cache\r\n\
                       Access-Control-Allow-Origin: *\r\n\
                       Connection: close\r\n\r\n";
        if !send_all(cfd, sse_hdr.as_bytes()) {
            return;
        }
    }

    let mut emitter = StreamEmitter {
        cfd: Some(cfd),
        tok: ctx.tok.as_ref(),
        rid,
        cmpl_id: &cmpl_id,
        created,
        model_name: &model_name,
        stream_sse,
        state: OutState::Content,
        pending_utf8: String::new(),
        cur_call_id_override: String::new(),
        cur_tool_header_sent: false,
        just_exited_think: false,
        acc_reasoning: String::new(),
        acc_content: String::new(),
        acc_tools: Vec::new(),
        client_disconnected: false,
    };

    if stream_sse {
        let _ = emitter.send_sse_chunk("{\"role\":\"assistant\"}", None);
    }

    let mut gen_ids = Vec::new();
    let mut gs = GenStats::default();
    let mut gerr = String::new();
    let ok = if !emitter.client_disconnected {
        let mut eng = ctx.engine.lock().unwrap();
        let eos = ctx.tok.eos_id();
        let mut cb = |tid: i32| emitter.on_token(tid);
        match eng.generate(&prompt_ids, max_tokens, &sp, eos, &mut cb) {
            Ok((ids, stats)) => {
                gen_ids = ids;
                gs = stats;
                true
            }
            Err(e) => {
                gerr = e;
                false
            }
        }
    } else {
        false
    };

    let mut finish = "stop";
    if ok && !emitter.client_disconnected {
        let _ = emitter.flush_utf8(true);
        if !emitter.client_disconnected
            && matches!(
                emitter.state,
                OutState::ToolName | OutState::ToolCallId | OutState::ToolArgs
            )
        {
            let _ = emitter.finish_active_tool_args();
        }
        finish = if !emitter.acc_tools.is_empty() {
            "tool_calls"
        } else if gen_ids.len() as i32 >= max_tokens {
            "length"
        } else {
            "stop"
        };

        if stream_sse && !emitter.client_disconnected {
            if emitter.send_sse_chunk("{}", Some(finish)) {
                if include_usage {
                    let uev = format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\
                         \"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\
                         \"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n\n",
                        json_escape(&cmpl_id),
                        json_escape(&model_name),
                        gs.prompt_tokens,
                        gs.generated_tokens,
                        gs.prompt_tokens + gs.generated_tokens,
                        gs.cached_tokens
                    );
                    if let Some(c) = emitter.cfd.as_deref_mut() {
                        let _ = send_all(c, uev.as_bytes());
                    }
                }
                if let Some(c) = emitter.cfd.as_deref_mut() {
                    let _ = send_all(c, b"data: [DONE]\n\n");
                }
            }
        } else if !stream_sse {
            let content_json = if emitter.acc_content.is_empty() && !emitter.acc_tools.is_empty() {
                "null".to_string()
            } else {
                json_escape(&emitter.acc_content)
            };
            let mut js = format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\
                 \"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}",
                json_escape(&cmpl_id),
                json_escape(&model_name)
            );
            if !emitter.acc_reasoning.is_empty() {
                js.push_str(&format!(
                    ",\"reasoning_content\":{}",
                    json_escape(&emitter.acc_reasoning)
                ));
            }
            if !emitter.acc_tools.is_empty() {
                js.push_str(",\"tool_calls\":[");
                for (i, tc) in emitter.acc_tools.iter().enumerate() {
                    if i > 0 {
                        js.push(',');
                    }
                    let args_s = if tc.arguments_json.is_empty() {
                        "{}"
                    } else {
                        &tc.arguments_json
                    };
                    js.push_str(&format!(
                        "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                        json_escape(&tc.id),
                        json_escape(&tc.name),
                        json_escape(args_s)
                    ));
                }
                js.push(']');
            }
            js.push_str(&format!(
                "}},\"finish_reason\":{}}}],\
                 \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\
                 \"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\
                 \"timings\":{{\"prefill_ms\":{:.3},\"decode_ms\":{:.3},\"prefill_tps\":{:.3},\"decode_tps\":{:.3}}}}}",
                json_escape(finish),
                gs.prompt_tokens,
                gs.generated_tokens,
                gs.prompt_tokens + gs.generated_tokens,
                gs.cached_tokens,
                gs.prefill_ms,
                gs.decode_ms,
                gs.prefill_tps(),
                gs.decode_tps()
            ));
            if let Some(c) = emitter.cfd.as_deref_mut() {
                send_http_json(c, 200, "OK", &js);
            }
        }
    } else if !ok && !stream_sse {
        if let Some(c) = emitter.cfd.as_deref_mut() {
            send_http_json(
                c,
                500,
                "Internal Server Error",
                &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&gerr)),
            );
        }
    }

    eprintln!(
        "[nemochonk-http] req={} prompt={} cached={} gen={} pp={:.1} t/s tg={:.1} t/s hit={:.1}% mtp={:.2} tok/step tools={} finish={}{}",
        rid,
        gs.prompt_tokens,
        gs.cached_tokens,
        gs.generated_tokens,
        gs.prefill_tps(),
        gs.decode_tps(),
        gs.gpu_expert_hit_rate() * 100.0,
        gs.mtp_tokens_per_step(),
        emitter.acc_tools.len(),
        finish,
        if emitter.client_disconnected { " (disconnected)" } else { "" }
    );
}

fn handle_http_connection<E: EngineApi + 'static, T: TokenizerApi + 'static>(
    mut cfd: TcpStream,
    ctx: &ServerCtx<E, T>,
) {
    let Some(req) = read_http_request(&mut cfd) else {
        return;
    };
    if req.method == "OPTIONS" {
        let resp = b"HTTP/1.1 204 No Content\r\n\
                      Access-Control-Allow-Origin: *\r\n\
                      Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                      Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                      Connection: close\r\n\r\n";
        let _ = send_all(&mut cfd, resp);
        return;
    }
    if req.method == "GET" && req.path == "/health" {
        let js = build_health_json(&ctx.stats_snapshot);
        send_http_json(&mut cfd, 200, "OK", &js);
        return;
    }
    if req.method == "GET" && req.path == "/v1/models" {
        send_http_json(&mut cfd, 200, "OK", models_list_json());
        return;
    }
    if req.method == "POST" && req.path == "/v1/chat/completions" {
        handle_chat_completions(&mut cfd, ctx, &req.body);
        return;
    }
    send_http_json(
        &mut cfd,
        404,
        "Not Found",
        "{\"error\":{\"message\":\"Not Found\"}}",
    );
}

pub fn run_http_server<E: EngineApi + 'static, T: TokenizerApi + 'static>(
    engine: E,
    tok: Arc<T>,
    host: &str,
    port: i32,
    default_reasoning_effort: &str,
) -> i32 {
    let bind_addr = format!("{host}:{port}");
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[nemochonk-http] bind {bind_addr} failed: {e}");
            return 1;
        }
    };
    let stats_snapshot = engine.stats().clone();
    let max_ctx = engine.max_ctx();
    let ctx = Arc::new(ServerCtx {
        engine: Mutex::new(engine),
        tok,
        stats_snapshot,
        max_ctx,
        default_reasoning_effort: default_reasoning_effort.to_string(),
        req_seq: AtomicU64::new(0),
    });

    eprintln!("[nemochonk-http] listening on http://{bind_addr}");

    for incoming in listener.incoming() {
        let cfd = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = cfd.set_nodelay(true);
        let ctx_c = Arc::clone(&ctx);
        std::thread::spawn(move || {
            handle_http_connection(cfd, &ctx_c);
        });
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_health_and_models_json() {
        let mut st = EngineStats::default();
        st.arch = "nemochonk".into();
        st.gpu_name = "AMD Radeon RX 9070 XT".into();
        st.gcn_arch = "gfx1201".into();
        st.vram_used_bytes = 512 * 1024 * 1024;
        let h = build_health_json(&st);
        let parsed = json_parse(&h).unwrap();
        assert_eq!(parsed.at("status").unwrap().as_str().unwrap(), "ok");
        assert_eq!(parsed.at("gcn_arch").unwrap().as_str().unwrap(), "gfx1201");

        let m = json_parse(models_list_json()).unwrap();
        assert_eq!(m.at("object").unwrap().as_str().unwrap(), "list");
        assert_eq!(m.at("data").unwrap().as_arr().unwrap().len(), 3);
    }

    struct MockTok;
    impl TokenizerApi for MockTok {
        fn is_loaded(&self) -> bool { true }
        fn num_vocab(&self) -> i32 { 100 }
        fn bos_id(&self) -> i32 { 1 }
        fn eos_id(&self) -> i32 { 2 }
        fn tool_calls_id(&self) -> i32 { 9 }
        fn args_id(&self) -> i32 { 32 }
        fn call_id(&self) -> i32 { 33 }
        fn think_id(&self) -> i32 { 34 }
        fn end_think_id(&self) -> i32 { 35 }
        fn encode(&self, _text: &str, _add_bos: bool, _add_eos: bool) -> Vec<i32> { vec![1] }
        fn encode_chat(&self, _m: &[ChatMessage], _e: &str, _t: &str) -> Vec<i32> { vec![1] }
        fn decode_token(&self, id: i32, _skip_special: bool) -> String {
            match id {
                40 => "plan".into(),
                41 => "\n".into(),
                42 => "hello".into(),
                43 => "get_weather".into(),
                44 => "call_abc".into(),
                45 => "{\"city\":\"NYC\"}".into(),
                _ => String::new(),
            }
        }
        fn decode(&self, ids: &[i32], skip_special: bool) -> String {
            ids.iter().map(|&i| self.decode_token(i, skip_special)).collect()
        }
    }

    #[test]
    fn test_stream_emitter_think_content_and_tool_call() {
        let tok = MockTok;
        let mut em = StreamEmitter {
            cfd: None,
            tok: &tok,
            rid: 1,
            cmpl_id: "c1",
            created: 0,
            model_name: "nemochonk-nano",
            stream_sse: false,
            state: OutState::Content,
            pending_utf8: String::new(),
            cur_call_id_override: String::new(),
            cur_tool_header_sent: false,
            just_exited_think: false,
            acc_reasoning: String::new(),
            acc_content: String::new(),
            acc_tools: Vec::new(),
            client_disconnected: false,
        };
        for tid in [34, 40, 35, 41, 42, 9, 43, 33, 44, 32, 45] {
            assert!(em.on_token(tid));
        }
        assert!(em.flush_utf8(true));
        assert!(em.finish_active_tool_args());
        assert_eq!(em.acc_reasoning, "plan");
        assert_eq!(em.acc_content, "hello");
        assert_eq!(em.acc_tools.len(), 1);
        assert_eq!(em.acc_tools[0].id, "call_abc");
        assert_eq!(em.acc_tools[0].name, "get_weather");
        assert_eq!(em.acc_tools[0].arguments_json, "{\"city\":\"NYC\"}");
    }

    struct MockHttpEng(EngineStats);
    impl EngineApi for MockHttpEng {
        fn stats(&self) -> &EngineStats { &self.0 }
        fn max_ctx(&self) -> i32 { 32768 }
        fn cur_pos(&self) -> i32 { 0 }
        fn reset_state(&mut self) -> Result<(), String> { Ok(()) }
        fn forward(&mut self, _ids: &[i32], _all: bool) -> Result<Vec<f32>, String> { Ok(vec![]) }
        fn generate(
            &mut self,
            prompt_ids: &[i32],
            _max_new: i32,
            _sp: &SampleParams,
            _eos: i32,
            on_token: &mut dyn FnMut(i32) -> bool,
        ) -> Result<(Vec<i32>, GenStats), String> {
            on_token(42);
            Ok((
                vec![42],
                GenStats {
                    prompt_tokens: prompt_ids.len() as i32,
                    cached_tokens: 0,
                    generated_tokens: 1,
                    prefill_ms: 2.0,
                    decode_ms: 1.0,
                    ..Default::default()
                },
            ))
        }
        fn save_routing_profile(&self, _p: &str) -> Result<(), String> { Ok(()) }
    }

    #[test]
    fn test_http_endpoints_over_tcp() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = EngineStats {
            arch: "nemochonk".into(),
            gpu_name: "RX 9070 XT".into(),
            gcn_arch: "gfx1201".into(),
            ..Default::default()
        };
        let ctx = Arc::new(ServerCtx {
            engine: Mutex::new(MockHttpEng(st.clone())),
            tok: Arc::new(MockTok),
            stats_snapshot: st,
            max_ctx: 32768,
            default_reasoning_effort: "high".into(),
            req_seq: AtomicU64::new(0),
        });
        let ctx_bg = Arc::clone(&ctx);
        let srv_handle = std::thread::spawn(move || {
            for _ in 0..3 {
                let (cfd, _) = listener.accept().unwrap();
                handle_http_connection(cfd, &ctx_bg);
            }
        });

        let send_req = |raw: &str| -> String {
            let mut cli = TcpStream::connect(addr).unwrap();
            cli.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            cli.read_to_string(&mut out).unwrap();
            out
        };

        let r_health = send_req("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_health.contains("200 OK") && r_health.contains("\"status\":\"ok\""));

        let body = "{\"model\":\"nemochonk-nano\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}";
        let req_chat = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let r_chat = send_req(&req_chat);
        assert!(r_chat.contains("200 OK"));
        assert!(r_chat.contains("\"content\":\"hello\""));
        assert!(r_chat.contains("\"timings\""));
        assert!(r_chat.contains("\"usage\""));

        let sse_body = "{\"model\":\"nemochonk-nano\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}";
        let req_sse = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{sse_body}",
            sse_body.len()
        );
        let r_sse = send_req(&req_sse);
        assert!(r_sse.contains("text/event-stream"));
        assert!(r_sse.contains("data: [DONE]"));

        srv_handle.join().unwrap();
    }
}
