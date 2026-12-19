//! Strata line protocol (`--serve`) over stdin/stdout matching `strata-nemochonk`.

use std::io::{self, BufRead, Write};

use strata_core::{json_escape, json_parse, ChatMessage, JVal};

use crate::cli::parse_int_list;
use crate::engine::{EngineApi, TokenizerApi};
use crate::sampling::SampleParams;

pub fn cmd_serve_lines<E: EngineApi, T: TokenizerApi>(
    engine: &mut E,
    tok: &T,
    dump_routing_path: &str,
) -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = io::BufWriter::new(stdout.lock());
    serve_lines_io(reader, writer, engine, tok, dump_routing_path)
}

pub fn serve_lines_io<R: BufRead, W: Write, E: EngineApi, T: TokenizerApi>(
    reader: R,
    mut out: W,
    engine: &mut E,
    tok: &T,
    dump_routing_path: &str,
) -> i32 {
    let st = engine.stats().clone();

    let _ = writeln!(
        out,
        "INFO engine=nemochonk-rs arch={} gpu={} vram_mb={} ram_mb={} gpu_exp={} cpu_exp={} placement={} mtp_depth={} layers={} vocab={}",
        st.arch,
        st.gcn_arch,
        st.vram_used_bytes >> 20,
        st.ram_used_bytes >> 20,
        st.gpu_experts_per_layer,
        st.cpu_experts_per_layer,
        st.expert_placement,
        if st.mtp_enabled { st.mtp_depth } else { 0 },
        st.blocks,
        st.vocab_size
    );
    let _ = writeln!(out, "READY {} stop", engine.max_ctx());
    let _ = out.flush();

    for line_res in reader.lines() {
        let Ok(raw_line) = line_res else { break };
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            continue;
        }
        if line == "QUIT" {
            break;
        }
        if line == "RESET" {
            match engine.reset_state() {
                Ok(()) => {
                    let _ = writeln!(out, "OK");
                }
                Err(e) => {
                    let _ = writeln!(out, "ERR {e}");
                }
            }
            let _ = out.flush();
            continue;
        }
        if let Some(rest) = line.strip_prefix("TOK ") {
            if !tok.is_loaded() {
                let _ = writeln!(out, "ERR tokenizer not loaded");
                let _ = out.flush();
                continue;
            }
            match json_parse(rest) {
                Ok(req) => {
                    let ptxt = match req.at("prompt").and_then(|v| v.as_str()) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = writeln!(out, "ERR {e}");
                            let _ = out.flush();
                            continue;
                        }
                    };
                    let is_chat = matches!(req.get("chat"), Some(JVal::Bool(true)));
                    let ids = if is_chat {
                        let eff = match req.get("reasoning_effort") {
                            Some(JVal::Str(s)) => s.as_str(),
                            _ => "high",
                        };
                        let mut msgs = Vec::new();
                        if let Some(JVal::Str(sys)) = req.get("system") {
                            if !sys.is_empty() {
                                msgs.push(ChatMessage {
                                    role: "system".into(),
                                    content: sys.clone(),
                                    ..Default::default()
                                });
                            }
                        }
                        msgs.push(ChatMessage {
                            role: "user".into(),
                            content: ptxt.to_string(),
                            ..Default::default()
                        });
                        tok.encode_chat(&msgs, eff, "")
                    } else {
                        tok.encode(ptxt, true, false)
                    };
                    let _ = write!(out, "IDS ");
                    for (i, id) in ids.iter().enumerate() {
                        if i > 0 {
                            let _ = write!(out, ",");
                        }
                        let _ = write!(out, "{id}");
                    }
                    let _ = writeln!(out);
                }
                Err(e) => {
                    let _ = writeln!(out, "ERR {e}");
                }
            }
            let _ = out.flush();
            continue;
        }
        if let Some(rest) = line.strip_prefix("DEC ") {
            if !tok.is_loaded() {
                let _ = writeln!(out, "ERR tokenizer not loaded");
                let _ = out.flush();
                continue;
            }
            match parse_int_list(rest) {
                Ok(ids) => {
                    let s = tok.decode(&ids, true);
                    let _ = writeln!(out, "TEXT {}", json_escape(&s));
                }
                Err(e) => {
                    let _ = writeln!(out, "ERR {e}");
                }
            }
            let _ = out.flush();
            continue;
        }
        if !line.starts_with("GEN ") {
            let _ = writeln!(out, "ERR unknown command");
            let _ = out.flush();
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            let _ = writeln!(out, "ERR expected GEN <max_new> [k=v ...] <ids>");
            let _ = out.flush();
            continue;
        }
        let max_new: i32 = parts[1].parse().unwrap_or(0);
        let mut sp = SampleParams::default();
        for kv in &parts[2..parts.len() - 1] {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "temperature" => sp.temperature = v.parse().unwrap_or(sp.temperature),
                    "top_p" => sp.top_p = v.parse().unwrap_or(sp.top_p),
                    "top_k" => sp.top_k = v.parse().unwrap_or(sp.top_k),
                    "seed" => sp.seed = v.parse().unwrap_or(sp.seed),
                    _ => {}
                }
            }
        }
        let ids = match parse_int_list(parts[parts.len() - 1]) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(out, "ERR {e}");
                let _ = out.flush();
                continue;
            }
        };
        let eos_id = if tok.is_loaded() { tok.eos_id() } else { 2 };
        let mut cb = |tid: i32| -> bool {
            let _ = writeln!(out, "T {tid}");
            let _ = out.flush();
            true
        };
        match engine.generate(&ids, max_new, &sp, eos_id, &mut cb) {
            Ok((gen, gs)) => {
                eprintln!(
                    "[nemochonk] serve_gen prompt={} prefill_ms={:.2} gen={} decode_ms={:.2} gpu_hits={} total_routed={} mtp_acc={} mtp_draft={} mtp_steps={}",
                    gs.prompt_tokens,
                    gs.prefill_ms,
                    gs.generated_tokens,
                    gs.decode_ms,
                    gs.gpu_expert_hits,
                    gs.total_routed_experts,
                    gs.mtp_accepted,
                    gs.mtp_drafted,
                    gs.mtp_steps
                );
                let _ = writeln!(
                    out,
                    "PP {} {} {:.2} {:.2}",
                    gs.prompt_tokens,
                    gs.prompt_tokens,
                    gs.prefill_ms,
                    gs.prefill_tps()
                );
                let fin = if gen.len() as i32 >= max_new {
                    "length"
                } else {
                    "stop"
                };
                let _ = writeln!(
                    out,
                    "DONE {} {} {:.2} {:.2} {}",
                    gs.generated_tokens, gs.prompt_tokens, gs.prefill_ms, gs.decode_ms, fin
                );
                let _ = out.flush();
            }
            Err(e) => {
                let _ = writeln!(out, "ERR {e}");
                let _ = out.flush();
            }
        }
    }

    if !dump_routing_path.is_empty() {
        if let Err(e) = engine.save_routing_profile(dump_routing_path) {
            eprintln!("[nemochonk] failed to save routing profile: {e}");
            return 1;
        }
        eprintln!("[nemochonk] saved routing profile -> {dump_routing_path}");
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineStats, GenStats};
    use std::io::Cursor;

    struct MockEng {
        st: EngineStats,
    }
    impl EngineApi for MockEng {
        fn stats(&self) -> &EngineStats { &self.st }
        fn max_ctx(&self) -> i32 { 32768 }
        fn cur_pos(&self) -> i32 { 0 }
        fn reset_state(&mut self) -> Result<(), String> { Ok(()) }
        fn forward(&mut self, _ids: &[i32], _all: bool) -> Result<Vec<f32>, String> { Ok(vec![0.0]) }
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
                    generated_tokens: 1,
                    prefill_ms: 1.0,
                    decode_ms: 0.5,
                    ..Default::default()
                },
            ))
        }
        fn save_routing_profile(&self, _p: &str) -> Result<(), String> { Ok(()) }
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
        fn encode(&self, _t: &str, _b: bool, _e: bool) -> Vec<i32> { vec![1, 10] }
        fn encode_chat(&self, _m: &[ChatMessage], _e: &str, _t: &str) -> Vec<i32> { vec![1, 3, 10, 4] }
        fn decode_token(&self, id: i32, _s: bool) -> String { format!("tok{id}") }
        fn decode(&self, ids: &[i32], _s: bool) -> String {
            ids.iter().map(|i| format!("tok{i}")).collect::<Vec<_>>().join(" ")
        }
    }

    #[test]
    fn test_serve_lines_protocol() {
        let input = "TOK {\"prompt\":\"hi\",\"chat\":true}\nDEC 42\nGEN 4 temperature=0.0 1,10\nQUIT\n";
        let mut out = Vec::new();
        let mut eng = MockEng {
            st: EngineStats {
                arch: "nemochonk".into(),
                gcn_arch: "gfx1201".into(),
                blocks: 40,
                vocab_size: 262144,
                expert_placement: "profile".into(),
                ..Default::default()
            },
        };
        let rc = serve_lines_io(Cursor::new(input), &mut out, &mut eng, &MockTok, "");
        assert_eq!(rc, 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("READY 32768 stop"));
        assert!(text.contains("IDS 1,3,10,4"));
        assert!(text.contains("TEXT \"tok42\""));
        assert!(text.contains("T 42\n"));
        assert!(text.contains("PP 2 2 1.00"));
        assert!(text.contains("DONE 1 2 1.00 0.50 stop"));
    }
}
