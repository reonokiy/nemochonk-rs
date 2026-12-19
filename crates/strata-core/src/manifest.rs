//! `.strata` manifest, config, 40-block layer schedule & tensor index
//! matching `nemo_manifest.hpp` and `nemo_manifest.cpp`.

use std::collections::HashMap;

use crate::fmt::WFmt;
use crate::json::{json_parse, JVal};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TInfo {
    pub name: String,
    pub fmt: WFmt,
    pub shape: Vec<i64>,
    pub off: u64,
    pub bytes: u64,
}

impl TInfo {
    #[inline]
    pub fn numel(&self) -> i64 {
        self.shape.iter().copied().product()
    }

    #[inline]
    pub fn rows(&self) -> i64 {
        if self.shape.len() > 1 {
            self.shape[0]
        } else {
            1
        }
    }

    #[inline]
    pub fn cols(&self) -> i64 {
        self.shape.last().copied().unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub mixer_type: char,                   // 'M' (GDP) or '*' (Sparse MQA)
    pub ffn_sublayer: Option<usize>,        // None if no FFN
    pub ffn_type: Option<char>,             // Some('-'), Some('E'), or None
    pub ffn_storage_sublayer: Option<usize>, // mixer_sublayer for 'E', ffn_sublayer for '-'
    pub moe_idx: Option<usize>,             // 0..n_moe_layers-1 if ffn_type == Some('E')
    pub attn_idx: Option<usize>,            // 0..n_attn_layers-1 if mixer_type == '*'
    pub gdp_idx: Option<usize>,             // 0..n_gdp_layers-1 if mixer_type == 'M'
}

#[derive(Debug, Clone, PartialEq)]
pub struct NemoCfg {
    pub dim: i32,
    pub n_layers: i32,
    pub vocab_size: i32,
    pub hidden_dim: i32,
    pub norm_eps: f32,
    pub hybrid_layer_pattern: String,

    // Sparse MQA + DSA Indexer
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub dsa_topk: i32,
    pub dsa_n_heads: i32,
    pub dsa_head_dim: i32,
    pub dsa_norm_eps: f32,
    pub dsa_fp8_indexer: bool,
    pub dsa_fp8_kv_cache: bool,

    // GDP
    pub gdp_n_qk_heads: i32,
    pub gdp_n_v_heads: i32,
    pub gdp_qk_head_dim: i32,
    pub gdp_v_head_dim: i32,
    pub gdp_conv_kernel_size: i32,
    pub gdp_num_householder: i32,
    pub gdp_has_decay_lb: bool,
    pub gdp_decay_lower_bound: f32,

    // Wide residual
    pub num_residuals: i32,
    pub wide_max_forget: f32,

    // FFN & MoE
    pub squared_relu_clamp_scale: f32,
    pub moe_num_experts: i32,
    pub moe_topk: i32,
    pub moe_routed_scale: f32,
    pub moe_expert_hidden_dim: i32,
    pub moe_expert_latent_dim: i32,
    pub moe_expert_latent_rms_norm: bool,
    pub moe_shortcut_pos1: bool,
    pub moe_use_load_balancing_bias: bool,

    // Optional Multi-Token Prediction (MTP)
    pub has_mtp: bool,
    pub mtp_n_layers: i32,
    pub mtp_depth: i32,
    pub mtp_norm_strategy: String,
    pub mtp_is_moe: bool,
    pub mtp_shortcut_moe: bool,
    pub mtp_dsa_topk: i32,
    pub mtp_dsa_n_heads: i32,
    pub mtp_dsa_head_dim: i32,
    pub mtp_dsa_norm_eps: f32,
    pub mtp_dsa_fp8_indexer: bool,
    pub mtp_dsa_fp8_kv_cache: bool,
}

impl Default for NemoCfg {
    fn default() -> Self {
        Self {
            dim: 3072,
            n_layers: 72,
            vocab_size: 262144,
            hidden_dim: 12288,
            norm_eps: 1e-5,
            hybrid_layer_pattern: String::new(),
            n_heads: 16,
            n_kv_heads: 1,
            head_dim: 256,
            dsa_topk: 2048,
            dsa_n_heads: 4,
            dsa_head_dim: 128,
            dsa_norm_eps: 1e-6,
            dsa_fp8_indexer: true,
            dsa_fp8_kv_cache: true,
            gdp_n_qk_heads: 24,
            gdp_n_v_heads: 24,
            gdp_qk_head_dim: 128,
            gdp_v_head_dim: 64,
            gdp_conv_kernel_size: 4,
            gdp_num_householder: 3,
            gdp_has_decay_lb: false,
            gdp_decay_lower_bound: 0.0,
            num_residuals: 3,
            wide_max_forget: 0.1,
            squared_relu_clamp_scale: 16.0,
            moe_num_experts: 512,
            moe_topk: 10,
            moe_routed_scale: 3.16,
            moe_expert_hidden_dim: 4096,
            moe_expert_latent_dim: 768,
            moe_expert_latent_rms_norm: true,
            moe_shortcut_pos1: true,
            moe_use_load_balancing_bias: true,
            has_mtp: false,
            mtp_n_layers: 0,
            mtp_depth: 0,
            mtp_norm_strategy: "megatron".to_string(),
            mtp_is_moe: true,
            mtp_shortcut_moe: true,
            mtp_dsa_topk: 2048,
            mtp_dsa_n_heads: 4,
            mtp_dsa_head_dim: 128,
            mtp_dsa_norm_eps: 1e-6,
            mtp_dsa_fp8_indexer: true,
            mtp_dsa_fp8_kv_cache: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NemoManifest {
    pub format: String,
    pub arch: String,
    pub expert_fmt: String,
    pub trunk_xform: String,
    pub expert_xform: String,
    pub mxfp4_layout: String,
    pub tekken_file: String,

    pub c: NemoCfg,
    pub blocks: Vec<BlockSpec>,
    pub moe_layer_ids: Vec<usize>,
    pub n_moe_layers: usize,
    pub n_gdp_layers: usize,
    pub n_attn_layers: usize,
    pub n_experts_per_layer: usize,

    pub trunk: HashMap<String, TInfo>,
}

impl Default for NemoManifest {
    fn default() -> Self {
        Self {
            format: String::new(),
            arch: String::new(),
            expert_fmt: String::new(),
            trunk_xform: "none".to_string(),
            expert_xform: "none".to_string(),
            mxfp4_layout: "ocp_planar".to_string(),
            tekken_file: "tekken.json".to_string(),
            c: NemoCfg::default(),
            blocks: Vec::new(),
            moe_layer_ids: Vec::new(),
            n_moe_layers: 0,
            n_gdp_layers: 0,
            n_attn_layers: 0,
            n_experts_per_layer: 0,
            trunk: HashMap::new(),
        }
    }
}

impl NemoManifest {
    #[inline]
    pub fn find_trunk(&self, name: &str) -> Option<&TInfo> {
        self.trunk.get(name)
    }

    #[inline]
    pub fn get_trunk(&self, name: &str) -> Result<&TInfo, String> {
        self.trunk
            .get(name)
            .ok_or_else(|| format!("Missing trunk tensor {name}"))
    }
}

pub fn parse_manifest(json_text: &str, allow_mtp_arch: bool) -> Result<NemoManifest, String> {
    parse_manifest_inner(json_text, allow_mtp_arch)
        .map_err(|e| format!("Manifest parse error: {e}"))
}

fn parse_manifest_inner(json_text: &str, allow_mtp_arch: bool) -> Result<NemoManifest, String> {
    let man = json_parse(json_text)?;
    let mut m = NemoManifest::default();

    if let Some(f) = man.get("format") {
        m.format = f.as_str()?.to_string();
    }
    if let Some(a) = man.get("arch") {
        m.arch = a.as_str()?.to_string();
    }
    let is_mtp_arch = m.arch == "nemochonk_mtp";
    if m.arch != "nemochonk" && !(allow_mtp_arch && is_mtp_arch) {
        return Err(format!(
            "Unexpected manifest arch='{}' (expected 'nemochonk')",
            m.arch
        ));
    }
    if let Some(ef) = man.get("expert_fmt") {
        m.expert_fmt = ef.as_str()?.to_string();
    }
    if let Some(tx) = man.get("trunk_xform") {
        m.trunk_xform = tx.as_str()?.to_string();
    }
    if let Some(ex) = man.get("expert_xform") {
        m.expert_xform = ex.as_str()?.to_string();
    }
    if let Some(ml) = man.get("mxfp4_layout") {
        m.mxfp4_layout = ml.as_str()?.to_string();
    }
    if let Some(JVal::Str(tf)) = man.get("tekken_file") {
        m.tekken_file = tf.clone();
    }

    let cfg = man.at("config")?;
    {
        let c = &mut m.c;
        c.dim = cfg.at("dim")?.as_i64()? as i32;
        c.n_layers = cfg.at("n_layers")?.as_i64()? as i32;
        c.vocab_size = cfg.at("vocab_size")?.as_i64()? as i32;
        c.hidden_dim = cfg.at("hidden_dim")?.as_i64()? as i32;
        if let Some(v) = cfg.get("norm_eps") {
            c.norm_eps = v.as_f64()? as f32;
        }
        c.hybrid_layer_pattern = cfg.at("hybrid_layer_pattern")?.as_str()?.to_string();

        c.n_heads = cfg.at("n_heads")?.as_i64()? as i32;
        c.n_kv_heads = cfg.at("n_kv_heads")?.as_i64()? as i32;
        c.head_dim = cfg.at("head_dim")?.as_i64()? as i32;

        let dsa = cfg.at("dsa")?;
        c.dsa_topk = dsa.at("topk")?.as_i64()? as i32;
        c.dsa_n_heads = dsa.at("n_heads")?.as_i64()? as i32;
        c.dsa_head_dim = dsa.at("head_dim")?.as_i64()? as i32;
        if let Some(v) = dsa.get("norm_eps") {
            c.dsa_norm_eps = v.as_f64()? as f32;
        }
        if let Some(v) = dsa.get("fp8_indexer") {
            c.dsa_fp8_indexer = v.as_bool()?;
        }
        if let Some(v) = dsa.get("fp8_kv_cache") {
            c.dsa_fp8_kv_cache = v.as_bool()?;
        }

        let gdp = cfg.at("gdp")?;
        c.gdp_n_qk_heads = gdp.at("n_qk_heads")?.as_i64()? as i32;
        c.gdp_n_v_heads = gdp.at("n_v_heads")?.as_i64()? as i32;
        c.gdp_qk_head_dim = gdp.at("qk_head_dim")?.as_i64()? as i32;
        c.gdp_v_head_dim = gdp.at("v_head_dim")?.as_i64()? as i32;
        c.gdp_conv_kernel_size = gdp.at("conv_kernel_size")?.as_i64()? as i32;
        c.gdp_num_householder = gdp.at("num_householder")?.as_i64()? as i32;
        if let Some(dec) = gdp.get("decay") {
            if let Some(lb) = dec.get("lower_bound") {
                if !lb.is_null() {
                    c.gdp_has_decay_lb = true;
                    c.gdp_decay_lower_bound = lb.as_f64()? as f32;
                }
            }
        }

        let wr = cfg.at("residual")?.at("wide_residual")?;
        c.num_residuals = wr.at("num_residuals")?.as_i64()? as i32;
        c.wide_max_forget = wr.at("retention")?.at("max_forget")?.as_f64()? as f32;

        if let Some(v) = cfg.get("squared_relu_tanh_clamp_scale") {
            c.squared_relu_clamp_scale = v.as_f64()? as f32;
        }

        let moe = cfg.at("moe")?;
        c.moe_num_experts = moe.at("num_experts")?.as_i64()? as i32;
        c.moe_topk = moe.at("num_experts_per_tok")?.as_i64()? as i32;
        c.moe_routed_scale = moe.at("routed_scale")?.as_f64()? as f32;
        c.moe_expert_hidden_dim = moe.at("expert_hidden_dim")?.as_i64()? as i32;
        c.moe_expert_latent_dim = moe.at("expert_latent_dim")?.as_i64()? as i32;
        if let Some(v) = moe.get("expert_latent_rms_norm") {
            c.moe_expert_latent_rms_norm = v.as_bool()?;
        }
        if let Some(v) = moe.get("shortcut_moe_pos1") {
            c.moe_shortcut_pos1 = v.as_bool()?;
        }
        if let Some(v) = moe.get("use_load_balancing_bias") {
            c.moe_use_load_balancing_bias = v.as_bool()?;
        }

        c.mtp_dsa_topk = c.dsa_topk;
        c.mtp_dsa_n_heads = c.dsa_n_heads;
        c.mtp_dsa_head_dim = c.dsa_head_dim;
        c.mtp_dsa_norm_eps = c.dsa_norm_eps;
        c.mtp_dsa_fp8_indexer = c.dsa_fp8_indexer;
        c.mtp_dsa_fp8_kv_cache = false;
        if let Some(mtp @ JVal::Obj(_)) = cfg.get("mtp") {
            if let Some(nl) = mtp.get("n_layers") {
                c.mtp_n_layers = nl.as_i64()? as i32;
            }
            c.has_mtp = c.mtp_n_layers > 0;
            if let Some(dp) = mtp.get("depth") {
                c.mtp_depth = dp.as_i64()? as i32;
            } else if c.has_mtp {
                c.mtp_depth = 3;
            }
            if let Some(JVal::Str(ns)) = mtp.get("norm_strategy") {
                c.mtp_norm_strategy = ns.clone();
            }
            if let Some(im) = mtp.get("is_moe") {
                c.mtp_is_moe = im.as_bool()?;
            }
            if let Some(sm) = mtp.get("shortcut_moe") {
                c.mtp_shortcut_moe = sm.as_bool()?;
            }
            if let Some(mdsa @ JVal::Obj(_)) = mtp.get("dsa") {
                if let Some(v) = mdsa.get("topk") {
                    c.mtp_dsa_topk = v.as_i64()? as i32;
                }
                if let Some(v) = mdsa.get("n_heads") {
                    c.mtp_dsa_n_heads = v.as_i64()? as i32;
                }
                if let Some(v) = mdsa.get("head_dim") {
                    c.mtp_dsa_head_dim = v.as_i64()? as i32;
                }
                if let Some(v) = mdsa.get("norm_eps") {
                    c.mtp_dsa_norm_eps = v.as_f64()? as f32;
                }
                if let Some(v) = mdsa.get("fp8_indexer") {
                    c.mtp_dsa_fp8_indexer = v.as_bool()?;
                }
                if let Some(v) = mdsa.get("fp8_kv_cache") {
                    c.mtp_dsa_fp8_kv_cache = v.as_bool()?;
                }
            }
        }
    }

    if is_mtp_arch {
        if !m.c.has_mtp {
            return Err("nemochonk_mtp manifest missing config.mtp.n_layers > 0".to_string());
        }
        m.n_attn_layers = m.c.mtp_n_layers as usize;
        m.n_moe_layers = if m.c.mtp_is_moe {
            m.c.mtp_n_layers as usize
        } else {
            0
        };
        m.moe_layer_ids = (0..m.n_moe_layers).collect();
    } else {
        let pat = m.c.hybrid_layer_pattern.as_bytes();
        let mut i = 0usize;
        while i < pat.len() {
            let mix = pat[i] as char;
            if mix != 'M' && mix != '*' {
                return Err(format!("Invalid mixer char in hybrid_layer_pattern: {mix}"));
            }
            let mut bs = BlockSpec {
                block_idx: m.blocks.len(),
                mixer_sublayer: i,
                mixer_type: mix,
                ffn_sublayer: None,
                ffn_type: None,
                ffn_storage_sublayer: None,
                moe_idx: None,
                attn_idx: None,
                gdp_idx: None,
            };
            if mix == 'M' {
                bs.gdp_idx = Some(m.n_gdp_layers);
                m.n_gdp_layers += 1;
            } else {
                bs.attn_idx = Some(m.n_attn_layers);
                m.n_attn_layers += 1;
            }
            if i + 1 < pat.len() && (pat[i + 1] == b'-' || pat[i + 1] == b'E') {
                let ft = pat[i + 1] as char;
                bs.ffn_type = Some(ft);
                bs.ffn_sublayer = Some(i + 1);
                let stor = if ft == 'E' { i } else { i + 1 };
                bs.ffn_storage_sublayer = Some(stor);
                if ft == 'E' {
                    bs.moe_idx = Some(m.n_moe_layers);
                    m.n_moe_layers += 1;
                    m.moe_layer_ids.push(stor);
                }
                i += 2;
            } else {
                i += 1;
            }
            m.blocks.push(bs);
        }
    }

    if let Some(nm) = man.get("n_moe_layers") {
        let expected = nm.as_i64()?;
        if expected != m.n_moe_layers as i64 {
            return Err("Manifest n_moe_layers mismatch vs hybrid_layer_pattern".to_string());
        }
    }

    m.n_experts_per_layer = m.c.moe_num_experts.max(0) as usize;
    if let Some(ne) = man.get("n_experts_per_layer") {
        m.n_experts_per_layer = ne.as_i64()?.max(0) as usize;
    }

    let tt = man.at("trunk_tensors")?.as_arr()?;
    m.trunk.reserve(tt.len());
    for t in tt {
        let name = t.at("name")?.as_str()?.to_string();
        let fmt_str = t.at("format")?.as_str()?;
        let fmt = WFmt::from_str(fmt_str)
            .ok_or_else(|| format!("Unknown trunk tensor format: {fmt_str}"))?;
        let mut shape = Vec::new();
        for d in t.at("shape")?.as_arr()? {
            shape.push(d.as_i64()?);
        }
        let off = t.at("offset")?.as_u64()?;
        let bytes = t.at("bytes")?.as_u64()?;
        m.trunk.insert(
            name.clone(),
            TInfo {
                name,
                fmt,
                shape,
                off,
                bytes,
            },
        );
    }

    Ok(m)
}
