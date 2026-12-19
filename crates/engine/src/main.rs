use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use cpu_kernels::CpuExpertPool;
use nemochonk_engine::cli::{parse_cli_args, print_usage, run_cli_completion, ParseAction};
use nemochonk_engine::engine::EngineApi;
use nemochonk_engine::http::run_http_server;
use nemochonk_engine::nemo_runner::{cmd_info, NemoEngine};
use nemochonk_engine::paths::resolve_tekken_path;
use nemochonk_engine::serve::cmd_serve_lines;
use strata_core::TekkenTokenizer;

fn main() -> ExitCode {
    if std::env::var_os("HIP_VISIBLE_DEVICES").is_none() {
        std::env::set_var("HIP_VISIBLE_DEVICES", "0");
    }

    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().map(String::as_str).unwrap_or("nemochonk-rs");
    let cfg = match parse_cli_args(&args) {
        Ok(ParseAction::Help) => {
            print_usage(argv0);
            return ExitCode::SUCCESS;
        }
        Ok(ParseAction::Run(cfg)) => cfg,
        Err(e) => {
            eprintln!("{e}");
            print_usage(argv0);
            return ExitCode::from(2);
        }
    };

    if cfg.info_only {
        return ExitCode::from(cmd_info(&cfg.model_path) as u8);
    }

    let mut init_opts = cfg.opts.clone();
    if !cfg.serve_lines && cfg.port <= 0 {
        // One-shot CLI runs do not reuse multi-turn prefix checkpoints.
        init_opts.enable_prefix_cache = false;
    }

    let t_load0 = Instant::now();
    let mut engine = match NemoEngine::init(&cfg.model_path, init_opts) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[nemochonk] init failed: {e}");
            return ExitCode::from(1);
        }
    };
    let load_s = t_load0.elapsed().as_secs_f64();
    let st = engine.stats().clone();
    let mtp_desc = if st.mtp_enabled {
        format!("depth={}", st.mtp_depth)
    } else {
        "off".to_string()
    };
    let threads = if cfg.opts.cpu_threads > 0 {
        cfg.opts.cpu_threads as usize
    } else {
        CpuExpertPool::default_threads()
    };
    eprintln!(
        "[nemochonk] loaded in {load_s:.2}s | GPU={} ({}) | CPU={} ({threads} threads) | VRAM={:.2} GiB | RAM={:.2} GiB | experts/layer GPU={} CPU={} ({}) | mtp={mtp_desc}",
        st.gpu_name,
        st.gcn_arch,
        st.cpu_isa,
        st.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        st.ram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        st.gpu_experts_per_layer,
        st.cpu_experts_per_layer,
        st.expert_placement,
    );

    let tpath = resolve_tekken_path(&cfg.model_path, &engine.manifest().tekken_file, &cfg.tekken_path);
    let tok = if !tpath.is_empty() {
        match TekkenTokenizer::load(&tpath) {
            Ok(t) => {
                eprintln!(
                    "[nemochonk] tokenizer loaded from {} (vocab={})",
                    tpath,
                    t.num_vocab()
                );
                t
            }
            Err(e) => {
                eprintln!("[nemochonk] warning: failed to load tekken.json ({tpath}): {e}");
                TekkenTokenizer::default()
            }
        }
    } else {
        TekkenTokenizer::default()
    };

    if cfg.serve_lines {
        return ExitCode::from(cmd_serve_lines(&mut engine, &tok, &cfg.opts.dump_routing_path) as u8);
    }

    if cfg.port > 0 {
        return ExitCode::from(run_http_server(
            engine,
            Arc::new(tok),
            &cfg.host,
            cfg.port,
            &cfg.reasoning_effort,
        ) as u8);
    }

    ExitCode::from(run_cli_completion(&cfg, &mut engine, &tok) as u8)
}
