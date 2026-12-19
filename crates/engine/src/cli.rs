//! CLI argument parser and usage helper matching `strata-nemochonk` flags + new options.

use std::fs::File;
use std::io::{BufWriter, Write};

use strata_core::ChatMessage;

use crate::engine::{EngineApi, EngineOpts, TokenizerApi};
use crate::sampling::SampleParams;

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub model_path: String,
    pub tekken_path: String,
    pub prompt: String,
    pub system_prompt: String,
    pub reasoning_effort: String,
    pub tokens_arg: String,
    pub logits_dump_path: String,
    pub host: String,
    pub port: i32,
    pub max_tokens: i32,
    pub chat_mode: bool,
    pub info_only: bool,
    pub serve_lines: bool,
    pub all_logits: bool,
    pub opts: EngineOpts,
    pub sp: SampleParams,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            tekken_path: String::new(),
            prompt: String::new(),
            system_prompt: String::new(),
            reasoning_effort: "high".to_string(),
            tokens_arg: String::new(),
            logits_dump_path: String::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            max_tokens: 128,
            chat_mode: false,
            info_only: false,
            serve_lines: false,
            all_logits: false,
            opts: EngineOpts::default(),
            sp: SampleParams::default(),
        }
    }
}

pub enum ParseAction {
    Run(CliArgs),
    Help,
}

pub fn print_usage(argv0: &str) {
    println!(
        "Usage: {argv0} --model <file.strata> [options]\n\
         \x20 --tekken <tekken.json>       Path to tekken.json (auto-detected beside .strata)\n\
         \x20 --prompt <text>              Prompt string for CLI completion\n\
         \x20 --system <text>              Optional system prompt (enables chat template)\n\
         \x20 --chat                       Wrap --prompt in Mistral v15 chat template\n\
         \x20 --reasoning-effort <lvl>     low | high (default) | max | none\n\
         \x20 --tokens <id1,id2,...>       Raw comma-separated token IDs (skip tokenizer)\n\
         \x20 --max-tokens <N>             Max generated tokens (default 128)\n\
         \x20 --temp <F>                   Temperature (0 = greedy, default 0.0)\n\
         \x20 --top-p <F>                  Top-p (default 1.0)\n\
         \x20 --top-k <N>                  Top-k (default 64)\n\
         \x20 --seed <N>                   RNG seed (default 42)\n\
         \x20 --port <N>                   Start OpenAI-compatible HTTP server on port N\n\
         \x20 --host <addr>                HTTP bind address (default 127.0.0.1)\n\
         \x20 --serve                      Run Strata line protocol over stdin/stdout\n\
         \x20 --max-ctx <N>                Max context length (default 32768)\n\
         \x20 --chunk <N>                  Prefill chunk size (default 424)\n\
         \x20 --gpu-experts <N>            GPU-resident experts per MoE layer (-1 = auto)\n\
         \x20 --decode-gpu-experts <N>     GPU-resident experts per layer during decode Tc<=5 (-1 = same as --gpu-experts)\n\
         \x20 --vram-reserve-mb <N>        VRAM headroom MB (default 192)\n\
         \x20 --threads <N>                CPU worker threads (default auto)\n\
         \x20 --mmap                       Use mmap instead of THP pread arena for CPU experts\n\
         \x20 --hi-act                     Force 2-term Q8_1 activations on CPU S2..S6 experts\n\
         \x20 --s8k-1term                  Use 1-term Q8_1 activations on S8_K weights\n\
         \x20 --s8k-1term-prefill          Use 1-term Q8_1 activations on S8_K weights during prefill (M > 8)\n\
         \x20 --s8k-2term                  Force 2-term Q8_1 activations on S8_K weights (default)\n\
         \x20 --no-wmma                    Use GEMV instead of RDNA4 WMMA for prefill\n\
         \x20 --no-early-moe               Disable early shortcut_moe_pos1 prologue overlap\n\
         \x20 --no-doorbell                Disable PCIe mapped zero-copy doorbell pipeline\n\
         \x20 --expert-order <mode>        auto (default) | profile | profile-layer | linear\n\
         \x20 --routing-profile <path>     Path to calibrated .routing.json for hot-expert VRAM placement\n\
         \x20 --dump-routing <path>        Record and write MoE routing histogram to .routing.json\n\
         \x20 --mtp <file.strata>          Path to companion MTP .strata pack (auto-detected beside --model)\n\
         \x20 --mtp-gpu-experts <N>        GPU-resident MTP experts (-1 = auto, 0..512)\n\
         \x20 --no-mtp                     Disable MTP speculative decoding\n\
         \x20 --mtp-depth <0..15>          MTP speculative draft depth (default: auto 3..4; pass 1..15 to pin)\n\
         \x20 --mtp-tree                   Enable hybrid MTP+Suffix tree speculation (default)\n\
         \x20 --no-mtp-tree                Disable hybrid tree speculation (linear chain)\n\
         \x20 --tree-nodes <6|8|12|16>     Hybrid MTP+Suffix verify tree node budget (default: auto 6/12)\n\
         \x20 --full-mtp-vocab             Disable shortlist on MTP draft head\n\
         \x20 --shortlist-vocab <N>        Base shortlist vocab size on MTP draft head (default 65536)\n\
         \x20 --mtp-fp8-kv                 Use FP8 E4M3 KV cache for MTP (default)\n\
         \x20 --no-mtp-fp8-kv              Use F32 KV cache for MTP\n\
         \x20 --logits-dump <path.f32>     Write raw FP32 logits to binary file (for parity checks)\n\
         \x20 --all-logits                 Compute logits for every prompt token (with --logits-dump)\n\
         \x20 --info                       Print .strata manifest summary and exit"
    );
}

pub fn parse_int_list(s: &str) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for item in s.split(',') {
        let trimmed = item.trim();
        if !trimmed.is_empty() {
            let v = trimmed
                .parse::<i32>()
                .map_err(|_| format!("Invalid integer token ID: '{trimmed}'"))?;
            out.push(v);
        }
    }
    Ok(out)
}

pub fn parse_cli_args(args: &[String]) -> Result<ParseAction, String> {
    let mut cfg = CliArgs::default();
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        let need = |flag: &str, idx: &mut usize| -> Result<String, String> {
            if *idx + 1 >= args.len() {
                return Err(format!("Missing argument for {flag}"));
            }
            *idx += 1;
            Ok(args[*idx].clone())
        };
        match a {
            "-h" | "--help" => return Ok(ParseAction::Help),
            "--model" | "-m" => cfg.model_path = need("--model", &mut i)?,
            "--tekken" => cfg.tekken_path = need("--tekken", &mut i)?,
            "--prompt" | "-p" => cfg.prompt = need("--prompt", &mut i)?,
            "--system" => {
                cfg.system_prompt = need("--system", &mut i)?;
                cfg.chat_mode = true;
            }
            "--chat" => cfg.chat_mode = true,
            "--reasoning-effort" => cfg.reasoning_effort = need("--reasoning-effort", &mut i)?,
            "--tokens" => cfg.tokens_arg = need("--tokens", &mut i)?,
            "--max-tokens" | "-n" => {
                let s = need("--max-tokens", &mut i)?;
                cfg.max_tokens = s.parse().map_err(|_| format!("Invalid --max-tokens: {s}"))?;
            }
            "--temp" | "--temperature" => {
                let s = need("--temp", &mut i)?;
                cfg.sp.temperature = s.parse().map_err(|_| format!("Invalid --temp: {s}"))?;
            }
            "--top-p" => {
                let s = need("--top-p", &mut i)?;
                cfg.sp.top_p = s.parse().map_err(|_| format!("Invalid --top-p: {s}"))?;
            }
            "--top-k" => {
                let s = need("--top-k", &mut i)?;
                cfg.sp.top_k = s.parse().map_err(|_| format!("Invalid --top-k: {s}"))?;
            }
            "--seed" => {
                let s = need("--seed", &mut i)?;
                cfg.sp.seed = s.parse().map_err(|_| format!("Invalid --seed: {s}"))?;
            }
            "--port" => {
                let s = need("--port", &mut i)?;
                cfg.port = s.parse().map_err(|_| format!("Invalid --port: {s}"))?;
            }
            "--host" => cfg.host = need("--host", &mut i)?,
            "--serve" => cfg.serve_lines = true,
            "--max-ctx" => {
                let s = need("--max-ctx", &mut i)?;
                cfg.opts.max_ctx = s.parse().map_err(|_| format!("Invalid --max-ctx: {s}"))?;
            }
            "--chunk" => {
                let s = need("--chunk", &mut i)?;
                cfg.opts.chunk_size = s.parse().map_err(|_| format!("Invalid --chunk: {s}"))?;
            }
            "--gpu-experts" => {
                let s = need("--gpu-experts", &mut i)?;
                cfg.opts.gpu_experts_per_layer =
                    s.parse().map_err(|_| format!("Invalid --gpu-experts: {s}"))?;
            }
            "--vram-reserve-mb" => {
                let s = need("--vram-reserve-mb", &mut i)?;
                cfg.opts.vram_reserve_mb = s
                    .parse()
                    .map_err(|_| format!("Invalid --vram-reserve-mb: {s}"))?;
            }
            "--threads" => {
                let s = need("--threads", &mut i)?;
                cfg.opts.cpu_threads = s.parse().map_err(|_| format!("Invalid --threads: {s}"))?;
            }
            "--mmap" => cfg.opts.use_mmap = true,
            "--hi-act" => cfg.opts.hi_precision = true,
            "--s8k-1term" => cfg.opts.s8k_1term = true,
            "--s8k-1term-prefill" => cfg.opts.s8k_1term_prefill = true,
            "--s8k-2term" => cfg.opts.s8k_2term = true,
            "--decode-gpu-experts" => {
                let s = need("--decode-gpu-experts", &mut i)?;
                cfg.opts.decode_gpu_experts = s
                    .parse()
                    .map_err(|_| format!("Invalid --decode-gpu-experts: {s}"))?;
            }
            "--no-wmma" => cfg.opts.use_wmma = false,
            "--no-early-moe" => cfg.opts.early_shortcut_moe = false,
            "--no-doorbell" => cfg.opts.use_doorbell = false,
            "--expert-order" => cfg.opts.expert_order = need("--expert-order", &mut i)?,
            "--routing-profile" => cfg.opts.routing_profile_path = need("--routing-profile", &mut i)?,
            "--dump-routing" => cfg.opts.dump_routing_path = need("--dump-routing", &mut i)?,
            "--mtp" => cfg.opts.mtp_path = need("--mtp", &mut i)?,
            "--mtp-gpu-experts" => {
                let s = need("--mtp-gpu-experts", &mut i)?;
                cfg.opts.mtp_gpu_experts = s
                    .parse()
                    .map_err(|_| format!("Invalid --mtp-gpu-experts: {s}"))?;
            }
            "--no-mtp" => cfg.opts.enable_mtp = false,
            "--mtp-depth" => {
                let s = need("--mtp-depth", &mut i)?;
                let d: i32 = s.parse().map_err(|_| format!("Invalid --mtp-depth: {s}"))?;
                cfg.opts.mtp_depth = d;
                if d <= 0 {
                    cfg.opts.enable_mtp = false;
                }
            }
            "--mtp-tree" => {
                cfg.opts.enable_mtp_tree = true;
                cfg.opts.mtp_tree_explicit = true;
            }
            "--no-mtp-tree" => {
                cfg.opts.enable_mtp_tree = false;
                cfg.opts.mtp_tree_explicit = true;
            }
            "--tree-nodes" => {
                let s = need("--tree-nodes", &mut i)?;
                let n: i32 = s.parse().map_err(|_| format!("Invalid --tree-nodes: {s}"))?;
                if n != 6 && n != 8 && n != 12 && n != 16 {
                    return Err(format!("--tree-nodes must be 6, 8, 12, or 16 (got {n})"));
                }
                cfg.opts.tree_nodes = n;
                cfg.opts.tree_nodes_explicit = true;
            }
            "--full-mtp-vocab" => cfg.opts.full_mtp_vocab = true,
            "--shortlist-vocab" => {
                let s = need("--shortlist-vocab", &mut i)?;
                let v: i32 = s.parse().map_err(|_| format!("Invalid --shortlist-vocab: {s}"))?;
                if v < 256 {
                    return Err("--shortlist-vocab must be >= 256".to_string());
                }
                cfg.opts.shortlist_vocab = v;
            }
            "--mtp-fp8-kv" => cfg.opts.mtp_fp8_kv = Some(true),
            "--no-mtp-fp8-kv" => cfg.opts.mtp_fp8_kv = Some(false),
            "--logits-dump" => cfg.logits_dump_path = need("--logits-dump", &mut i)?,
            "--all-logits" => {
                cfg.all_logits = true;
                cfg.opts.alloc_all_logits = true;
            }
            "--info" => cfg.info_only = true,
            other => return Err(format!("Unknown argument: {other}")),
        }
        i += 1;
    }

    if cfg.model_path.is_empty() {
        return Err("Missing required --model <file.strata>".to_string());
    }
    Ok(ParseAction::Run(cfg))
}

pub fn run_cli_completion<E: EngineApi, T: TokenizerApi>(
    cfg: &CliArgs,
    engine: &mut E,
    tok: &T,
) -> i32 {
    let prompt_ids: Vec<i32> = if !cfg.tokens_arg.is_empty() {
        match parse_int_list(&cfg.tokens_arg) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[nemochonk] invalid --tokens: {e}");
                return 2;
            }
        }
    } else if !cfg.prompt.is_empty() {
        if !tok.is_loaded() {
            eprintln!("[nemochonk] --prompt requires tekken.json (pass --tekken)");
            return 1;
        }
        if cfg.chat_mode {
            let mut msgs = Vec::new();
            if !cfg.system_prompt.is_empty() {
                msgs.push(ChatMessage {
                    role: "system".into(),
                    content: cfg.system_prompt.clone(),
                    ..Default::default()
                });
            }
            msgs.push(ChatMessage {
                role: "user".into(),
                content: cfg.prompt.clone(),
                ..Default::default()
            });
            tok.encode_chat(&msgs, &cfg.reasoning_effort, "")
        } else {
            tok.encode(&cfg.prompt, true, false)
        }
    } else {
        eprintln!("[nemochonk] specify --prompt, --tokens, --port, or --serve");
        return 2;
    };

    if !cfg.logits_dump_path.is_empty() {
        let logits = match engine.forward(&prompt_ids, cfg.all_logits) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[nemochonk] forward failed: {e}");
                return 1;
            }
        };
        let file = match File::create(&cfg.logits_dump_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("[nemochonk] cannot write {}: {e}", cfg.logits_dump_path);
                return 1;
            }
        };
        let mut bw = BufWriter::new(file);
        for &val in &logits {
            if let Err(e) = bw.write_all(&val.to_le_bytes()) {
                eprintln!("[nemochonk] write error {}: {e}", cfg.logits_dump_path);
                return 1;
            }
        }
        if let Err(e) = bw.flush() {
            eprintln!("[nemochonk] flush error {}: {e}", cfg.logits_dump_path);
            return 1;
        }

        let v = engine.stats().vocab_size.max(1) as usize;
        let last_off = logits.len().saturating_sub(v);
        let last_slice = &logits[last_off..];
        let mut top: Vec<usize> = (0..last_slice.len()).collect();
        let top_k = last_slice.len().min(5);
        if top_k > 0 {
            top.select_nth_unstable_by(top_k - 1, |&a, &b| {
                last_slice[b]
                    .partial_cmp(&last_slice[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            top[..top_k].sort_by(|&a, &b| {
                last_slice[b]
                    .partial_cmp(&last_slice[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        print!(
            "logits dumped: {} floats -> {} | last_top5:",
            logits.len(),
            cfg.logits_dump_path
        );
        for &idx in &top[..top_k] {
            print!(" {}({:.5})", idx, last_slice[idx]);
        }
        println!();

        let st_after = engine.stats();
        if st_after.total_routed_experts > 0 {
            eprintln!(
                "[nemochonk] gpu_expert_hit_rate={:.2}% ({}/{})",
                st_after.gpu_expert_hit_rate() * 100.0,
                st_after.gpu_expert_hits,
                st_after.total_routed_experts
            );
        }
        if !cfg.opts.dump_routing_path.is_empty() {
            if let Err(e) = engine.save_routing_profile(&cfg.opts.dump_routing_path) {
                eprintln!("[nemochonk] failed to save routing profile: {e}");
                return 1;
            }
            eprintln!(
                "[nemochonk] saved routing profile -> {}",
                cfg.opts.dump_routing_path
            );
        }
        return 0;
    }

    let eos_id = if tok.is_loaded() { tok.eos_id() } else { 2 };
    let stdout = std::io::stdout();
    let mut cb = |tid: i32| -> bool {
        let mut handle = stdout.lock();
        if tok.is_loaded() {
            let s = tok.decode_token(tid, true);
            let _ = handle.write_all(s.as_bytes());
        } else {
            let _ = write!(handle, "{tid} ");
        }
        let _ = handle.flush();
        true
    };

    let (_gen, gs) = match engine.generate(&prompt_ids, cfg.max_tokens, &cfg.sp, eos_id, &mut cb) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("\n[nemochonk] generate failed: {e}");
            return 1;
        }
    };
    println!();

    if gs.mtp_steps > 0 {
        eprintln!(
            "[nemochonk] prompt={} tok ({:.1} ms, {:.1} tok/s) | gen={} tok ({:.1} ms, {:.1} tok/s) | \
             gpu_expert_hit_rate={:.2}% ({}/{}) | mtp_accept={:.1}% ({}/{}, {:.2} tok/step)",
            gs.prompt_tokens,
            gs.prefill_ms,
            gs.prefill_tps(),
            gs.generated_tokens,
            gs.decode_ms,
            gs.decode_tps(),
            gs.gpu_expert_hit_rate() * 100.0,
            gs.gpu_expert_hits,
            gs.total_routed_experts,
            gs.mtp_accept_rate() * 100.0,
            gs.mtp_accepted,
            gs.mtp_drafted,
            gs.mtp_tokens_per_step()
        );
    } else {
        eprintln!(
            "[nemochonk] prompt={} tok ({:.1} ms, {:.1} tok/s) | gen={} tok ({:.1} ms, {:.1} tok/s) | \
             gpu_expert_hit_rate={:.2}% ({}/{})",
            gs.prompt_tokens,
            gs.prefill_ms,
            gs.prefill_tps(),
            gs.generated_tokens,
            gs.decode_ms,
            gs.decode_tps(),
            gs.gpu_expert_hit_rate() * 100.0,
            gs.gpu_expert_hits,
            gs.total_routed_experts
        );
    }
    if !cfg.opts.dump_routing_path.is_empty() {
        if let Err(e) = engine.save_routing_profile(&cfg.opts.dump_routing_path) {
            eprintln!("[nemochonk] failed to save routing profile: {e}");
            return 1;
        }
        eprintln!(
            "[nemochonk] saved routing profile -> {}",
            cfg.opts.dump_routing_path
        );
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_all_flags() {
        let argv: Vec<String> = [
            "nemochonk-rs",
            "--model",
            "/tmp/m.strata",
            "--tekken",
            "/tmp/t.json",
            "--prompt",
            "hi",
            "--system",
            "sys",
            "--reasoning-effort",
            "max",
            "--max-tokens",
            "256",
            "--temp",
            "0.6",
            "--top-p",
            "0.95",
            "--top-k",
            "40",
            "--seed",
            "7",
            "--max-ctx",
            "262144",
            "--chunk",
            "256",
            "--gpu-experts",
            "300",
            "--decode-gpu-experts",
            "64",
            "--vram-reserve-mb",
            "320",
            "--threads",
            "16",
            "--mmap",
            "--hi-act",
            "--s8k-1term",
            "--s8k-1term-prefill",
            "--no-wmma",
            "--no-early-moe",
            "--no-doorbell",
            "--expert-order",
            "profile",
            "--routing-profile",
            "/tmp/r.json",
            "--dump-routing",
            "/tmp/out.json",
            "--mtp",
            "/tmp/mtp.strata",
            "--mtp-gpu-experts",
            "256",
            "--mtp-depth",
            "6",
            "--no-mtp-tree",
            "--tree-nodes",
            "16",
            "--full-mtp-vocab",
            "--shortlist-vocab",
            "16384",
            "--no-mtp-fp8-kv",
            "--logits-dump",
            "/tmp/l.f32",
            "--all-logits",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let ParseAction::Run(c) = parse_cli_args(&argv).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(c.model_path, "/tmp/m.strata");
        assert!(c.chat_mode);
        assert_eq!(c.opts.max_ctx, 262144);
        assert_eq!(c.opts.decode_gpu_experts, 64);
        assert_eq!(c.opts.vram_reserve_mb, 320);
        assert!(c.opts.use_mmap);
        assert!(c.opts.hi_precision);
        assert!(c.opts.s8k_1term);
        assert!(c.opts.s8k_1term_prefill);
        assert!(!c.opts.use_wmma);
        assert!(!c.opts.early_shortcut_moe);
        assert!(!c.opts.use_doorbell);
        assert_eq!(c.opts.mtp_depth, 6);
        assert_eq!(c.opts.mtp_gpu_experts, 256);
        assert!(!c.opts.enable_mtp_tree);
        assert_eq!(c.opts.tree_nodes, 16);
        assert!(c.opts.full_mtp_vocab);
        assert_eq!(c.opts.shortlist_vocab, 16384);
        assert_eq!(c.opts.mtp_fp8_kv, Some(false));
        assert!(c.all_logits);
        assert!(c.opts.alloc_all_logits);
    }

    #[test]
    fn test_defaults() {
        let argv = vec!["nemochonk-rs".into(), "-m".into(), "x.strata".into()];
        let ParseAction::Run(c) = parse_cli_args(&argv).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(c.opts.vram_reserve_mb, 192);
        assert_eq!(c.opts.chunk_size, 424);
        assert_eq!(c.opts.mtp_gpu_experts, -1);
        assert_eq!(c.opts.decode_gpu_experts, -1);
        assert_eq!(c.opts.shortlist_vocab, 65_536);
        assert!(!c.opts.s8k_1term);
        assert!(!c.opts.s8k_1term_prefill);
        assert!(!c.opts.s8k_2term);
        assert_eq!(c.opts.mtp_fp8_kv, None);
        assert!(!c.opts.full_mtp_vocab);
        assert!(c.opts.enable_mtp);
        assert!(c.opts.enable_mtp_tree);
        assert!(!c.opts.mtp_tree_explicit);
        assert_eq!(c.opts.tree_nodes, 12);
        assert!(!c.opts.tree_nodes_explicit);
        assert_eq!(c.opts.mtp_depth, -1);
    }

    #[test]
    fn test_tree_nodes_validation() {
        for &n in &["6", "8", "12", "16"] {
            let argv = vec!["nemochonk-rs".into(), "-m".into(), "x.strata".into(), "--tree-nodes".into(), n.into()];
            let ParseAction::Run(c) = parse_cli_args(&argv).unwrap() else {
                panic!("expected Run");
            };
            assert_eq!(c.opts.tree_nodes, n.parse::<i32>().unwrap());
            assert!(c.opts.tree_nodes_explicit);
        }
        let bad = vec!["nemochonk-rs".into(), "-m".into(), "x.strata".into(), "--tree-nodes".into(), "10".into()];
        assert!(parse_cli_args(&bad).is_err());
    }
}
