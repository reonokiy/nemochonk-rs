use std::fs;
use std::path::PathBuf;

use strata_core::{
    bf16_to_f32, canonicalize_tools_v15, decode_embedding_rows, dequant_mxfp4_row, dequant_sk_row,
    f32_to_fp16, fp16_to_f32, fwht64_f32, fwht64_inplace, json_escape, json_escape_bytes,
    json_parse, json_stringify, load_routing_profile_checked, parse_manifest,
    save_routing_profile, strata_manifest_expert_count, strata_manifest_top_value,
    strata_parse_header_frame, ue8m0_to_f32, utf8_maybe_incomplete_tail, utf8_valid_char_len,
    ChatMessage, ChatToolCall, StrataLayout, StrataProfile, StrataReader, TekkenTokenizer, WFmt,
    STRATA_PAGE_SIZE, STRATA_PAGE_SIZE_16K,
};

fn pack_dir() -> PathBuf {
    std::env::var("STRATA_PACKS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../packs/nemochonk-nano")
        })
}

fn fnv1a_f32(vals: &[f32]) -> u64 {
    let mut h = 14695981039346656037u64;
    for &v in vals {
        h ^= v.to_bits() as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn sqnr_db(orig: &[f32], recon: &[f32]) -> f64 {
    assert_eq!(orig.len(), recon.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&o, &r) in orig.iter().zip(recon.iter()) {
        let d = o as f64 - r as f64;
        sig += (o as f64) * (o as f64);
        err += d * d;
    }
    10.0 * ((sig + 1e-18) / err.max(1e-18)).log10()
}

fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&0xFD2FB528u32.to_le_bytes());
    f.push(0xA0); // single segment, 4-byte content size, no checksum, no dict
    f.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let bh: u32 = 1u32 | ((payload.len() as u32) << 3); // last block, raw
    f.extend_from_slice(&bh.to_le_bytes()[..3]);
    f.extend_from_slice(payload);
    f
}

fn zstd_raw_frame_unknown_size(payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&0xFD2FB528u32.to_le_bytes());
    f.push(0x00); // Single_Segment=0, FCS=0 -> ZSTD_CONTENTSIZE_UNKNOWN
    f.push(0x00); // Window_Descriptor (1 KiB)
    let bh: u32 = 1u32 | ((payload.len() as u32) << 3); // last block, raw
    f.extend_from_slice(&bh.to_le_bytes()[..3]);
    f.extend_from_slice(payload);
    f
}
fn zstd_skippable_frame(payload_len: usize) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&0x184D2A50u32.to_le_bytes());
    f.extend_from_slice(&(payload_len as u32).to_le_bytes());
    f.resize(8 + payload_len, 0xAA);
    f
}

fn put_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn align_up(n: u64, a: u64) -> u64 {
    (n + a - 1) / a * a
}

struct SyntheticSpec {
    k16: bool,
    profile: u16,
    order: bool,
    layers: usize,
    experts: usize,
    manifest: String,
    pad_sec3: bool,
    s3_extra: u64,
    tile_id: u16,
    ext0: u64,
    ext1: u64,
    append_skippable_zstd: bool,
    unknown_zstd_size: bool,
}

impl Default for SyntheticSpec {
    fn default() -> Self {
        Self {
            k16: false,
            profile: 0,
            order: true,
            layers: 4,
            experts: 3,
            manifest: String::new(),
            pad_sec3: true,
            s3_extra: 0,
            tile_id: 7,
            ext0: 0,
            ext1: 0,
            append_skippable_zstd: false,
            unknown_zstd_size: false,
        }
    }
}

fn build_synthetic_strata(name: &str, sp: &SyntheticSpec) -> (PathBuf, [u64; 6], [u64; 6]) {
    let page = if sp.k16 {
        STRATA_PAGE_SIZE_16K as u64
    } else {
        STRATA_PAGE_SIZE as u64
    };
    let mut off = [0u64; 6];
    let mut len = [0u64; 6];
    let mut cur = page;

    let mut place = |id: usize, l: u64| {
        off[id] = cur;
        len[id] = l;
        cur = align_up(cur + l, page);
    };

    let n = sp.layers * sp.experts;
    let bodies = n.min(12);
    place(1, 100);
    place(4, (bodies as u64) * page);
    let s3_entry = if sp.order { 34u64 } else { 32u64 };
    let s3_base = if sp.k16 && sp.pad_sec3 {
        align_up((n as u64) * s3_entry, page)
    } else {
        (n as u64) * s3_entry
    };
    place(3, s3_base + sp.s3_extra);
    place(5, 83);

    let man_text = if sp.manifest.is_empty() {
        format!(
            "{{\"format\":\"strata-v1.1\",\"arch\":\"inkling2_loop\",\"config\":{{\"num_physical_layers\":99,\"vision_config\":{{\"model_type\":\"inkling2_vision\"}}}},\"chat_template\":\"say \\\"num_physical_layers\\\": 77 here\",\"num_physical_layers\":{},\"num_experts_per_layer\":{},\"build\":\"SQ-TEST\"}}",
            sp.layers, sp.experts
        )
    } else {
        sp.manifest.clone()
    };
    let mut man_bytes = if sp.unknown_zstd_size {
        zstd_raw_frame_unknown_size(man_text.as_bytes())
    } else {
        zstd_raw_frame(man_text.as_bytes())
    };
    if sp.append_skippable_zstd {
        man_bytes.extend_from_slice(&zstd_skippable_frame(64));
    }
    place(0, man_bytes.len() as u64);

    let mut f = vec![0u8; cur as usize];
    f[off[0] as usize..off[0] as usize + man_bytes.len()].copy_from_slice(&man_bytes);

    for k in 0..n {
        let e = off[3] as usize + k * 32;
        put_u16(&mut f, e, ((k % sp.experts + 1) % sp.experts) as u16);
        f[e + 2] = 2;
        f[e + 3] = 3;
        put_u64(&mut f, e + 8, ((k % bodies) as u64) * page);
        put_u32(&mut f, e + 16, 64);
        put_u32(&mut f, e + 20, 32);
        if k < bodies {
            let bo = off[4] as usize + k * page as usize;
            for byte in &mut f[bo..bo + 64] {
                *byte = (0x40 + k) as u8;
            }
        }
        if sp.order {
            let ord_off = off[3] as usize + n * 32 + k * 2;
            put_u16(&mut f, ord_off, (n - 1 - k) as u16);
        }
    }

    f[0..8].copy_from_slice(b"STRATA\x00\x01");
    put_u32(&mut f, 8, 1);
    put_u16(&mut f, 12, sp.profile);
    put_u16(&mut f, 14, 6);
    let table = if sp.k16 { 0x20usize } else { 0x10usize };
    if sp.k16 {
        if sp.ext0 != 0 {
            put_u64(&mut f, 0x10, (sp.ext0 & !0xFFFFu64) | sp.tile_id as u64);
        } else {
            put_u16(&mut f, 0x10, sp.tile_id);
        }
        if sp.ext1 != 0 {
            put_u64(&mut f, 0x18, sp.ext1);
        }
    }
    for i in 0..6 {
        let e = table + i * 64;
        put_u64(&mut f, e, if len[i] != 0 { off[i] } else { 0 });
        put_u64(&mut f, e + 8, len[i]);
        for j in 0..32 {
            f[e + 16 + j] = (0x10 + i * 7 + j) as u8;
        }
        put_u32(&mut f, e + 48, i as u32);
        put_u32(
            &mut f,
            e + 52,
            if i == 3 && sp.order { 1 } else { 0 },
        );
    }

    let path = std::env::temp_dir().join(name);
    fs::write(&path, &f).expect("write synthetic strata");
    (path, off, len)
}

#[test]
fn test_wfmt_conversions() {
    let cases = [
        ("S1_25", WFmt::S1_25, 0, "S1.25", 48),
        ("S1.25", WFmt::S1_25, 0, "S1.25", 48),
        ("S1_5", WFmt::S1_5, 1, "S1.5", 58),
        ("S1.5", WFmt::S1_5, 1, "S1.5", 58),
        ("S2_K", WFmt::S2_K, 2, "S2_K", 70),
        ("S3_K", WFmt::S3_K, 3, "S3_K", 102),
        ("S4_K", WFmt::S4_K, 4, "S4_K", 134),
        ("S5_K", WFmt::S5_K, 5, "S5_K", 166),
        ("S6_K", WFmt::S6_K, 6, "S6_K", 198),
        ("S8_K", WFmt::S8_K, 8, "S8_K", 262),
        ("MXFP4", WFmt::MXFP4, 39, "MXFP4", 0),
        ("mxfp4", WFmt::MXFP4, 39, "MXFP4", 0),
        ("Q8_ROW", WFmt::Q8Row, 100, "Q8_ROW", 0),
        ("F32", WFmt::F32, 101, "F32", 0),
        ("float32", WFmt::F32, 101, "F32", 0),
        ("BF16", WFmt::BF16, 102, "BF16", 0),
        ("bfloat16", WFmt::BF16, 102, "BF16", 0),
        ("F16", WFmt::F16, 103, "F16", 0),
        ("float16", WFmt::F16, 103, "F16", 0),
    ];
    for (s, exp_fmt, exp_id, exp_name, exp_sb) in cases {
        assert_eq!(WFmt::from_str(s), Some(exp_fmt));
        assert_eq!(exp_fmt as i32, exp_id);
        assert_eq!(WFmt::from_i32(exp_id), Some(exp_fmt));
        assert_eq!(exp_fmt.name(), exp_name);
        assert_eq!(exp_fmt.sk_superblock_bytes(), exp_sb);
        assert_eq!(exp_fmt.is_sk(), exp_sb > 0);
    }
    assert_eq!(WFmt::from_str("NOPE"), None);
    assert_eq!(WFmt::from_i32(7), None);
}

#[test]
fn test_real_tiny_strata_and_manifests() {
    // 1. tiny_test.strata (S2_K + fwht64)
    let p_s2 = pack_dir().join("tiny_test.strata");
    let rd = StrataReader::open(&p_s2).expect("open tiny_test.strata");
    assert_eq!(rd.header().layout, StrataLayout::Page4K);
    assert_eq!(rd.header().profile, StrataProfile::Tiered);
    assert_eq!(rd.file_path(), p_s2.as_path());
    let (s0_off, s0_len) = rd.section_offset_len(0).unwrap();
    assert!(s0_off > 0 && s0_len == 2614);
    assert!(parse_manifest(rd.manifest_json(), false).is_ok());

    let man = parse_manifest(rd.manifest_json(), false).unwrap();
    assert_eq!(man.arch, "nemochonk");
    assert_eq!(man.expert_fmt, "S2_K");
    assert_eq!(man.expert_xform, "fwht64");
    assert_eq!(man.trunk_xform, "none");
    assert_eq!(man.c.dim, 256);
    assert_eq!(man.c.n_layers, 7);
    assert_eq!(man.c.vocab_size, 512);
    assert_eq!(man.c.hybrid_layer_pattern, "M-M*EME");
    assert_eq!(man.blocks.len(), 4);
    assert_eq!(man.n_gdp_layers, 3);
    assert_eq!(man.n_attn_layers, 1);
    assert_eq!(man.n_moe_layers, 2);
    assert_eq!(man.n_experts_per_layer, 16);
    assert_eq!(man.moe_layer_ids, vec![3, 5]);
    assert_eq!(man.trunk.len(), 102);
    assert_eq!(rd.expert_directory().len(), 32);
    assert_eq!(rd.expert_directory()[0].gu_code_id, WFmt::S2_K as u8);
    assert_eq!(rd.expert_directory()[0].dn_code_id, WFmt::S2_K as u8);
    assert_eq!(rd.expert_directory()[0].body_bytes, 36864);

    // Read expert 0 body and verify S2_K dequantization produces finite non-zero weights
    let body0 = rd.read_expert_body(0).expect("read expert 0 body");
    assert_eq!(body0.len(), 36864);
    let mut w1_row0 = vec![0.0f32; 256];
    dequant_sk_row(&body0[..70], WFmt::S2_K, &mut w1_row0).unwrap();
    assert!(w1_row0.iter().all(|v| v.is_finite()));
    assert!(w1_row0.iter().any(|&v| v.abs() > 1e-6));

    // Compare S8_K tok_embeddings in tiny_test.strata vs F32 tok_embeddings in tiny_test_f32.strata
    let rd_f32 = StrataReader::open(pack_dir().join("tiny_test_f32.strata")).unwrap();
    let man_f32 = parse_manifest(rd_f32.manifest_json(), false).unwrap();
    let sec1_s2 = rd.read_section(1).unwrap();
    let sec1_f32 = rd_f32.read_section(1).unwrap();
    let ti_emb_s8 = man.get_trunk("tok_embeddings.weight").unwrap();
    let ti_emb_f32 = man_f32.get_trunk("tok_embeddings.weight").unwrap();
    assert_eq!(ti_emb_s8.fmt, WFmt::S8_K);
    assert_eq!(ti_emb_f32.fmt, WFmt::F32);
    let ids = [0i32, 1, 7, 42, 511];
    let mut out_s8 = vec![0.0f32; ids.len() * 256];
    let mut out_f32 = vec![0.0f32; ids.len() * 256];
    decode_embedding_rows(
        &sec1_s2[ti_emb_s8.off as usize..(ti_emb_s8.off + ti_emb_s8.bytes) as usize],
        ti_emb_s8.fmt,
        ti_emb_s8.rows() as usize,
        ti_emb_s8.cols() as usize,
        &ids,
        &mut out_s8,
    )
    .unwrap();
    decode_embedding_rows(
        &sec1_f32[ti_emb_f32.off as usize..(ti_emb_f32.off + ti_emb_f32.bytes) as usize],
        ti_emb_f32.fmt,
        ti_emb_f32.rows() as usize,
        ti_emb_f32.cols() as usize,
        &ids,
        &mut out_f32,
    )
    .unwrap();
    let emb_sqnr = sqnr_db(&out_f32, &out_s8);
    assert!(emb_sqnr > 40.0, "expected >40 dB SQNR, got {emb_sqnr}");

    // 2. tiny_test_mtp.strata
    let rd_mtp = StrataReader::open(pack_dir().join("tiny_test_mtp.strata")).unwrap();
    assert!(parse_manifest(rd_mtp.manifest_json(), false).is_err());
    let man_mtp = parse_manifest(rd_mtp.manifest_json(), true).unwrap();
    assert_eq!(man_mtp.arch, "nemochonk_mtp");
    assert!(man_mtp.c.has_mtp);
    assert_eq!(man_mtp.c.mtp_n_layers, 1);
    assert_eq!(man_mtp.c.mtp_depth, 3);
    assert_eq!(man_mtp.c.mtp_dsa_topk, 8);
    assert_eq!(man_mtp.n_moe_layers, 1);
    assert_eq!(man_mtp.n_experts_per_layer, 16);
    assert_eq!(rd_mtp.expert_directory().len(), 16);
    assert_eq!(man_mtp.trunk.len(), 25);

    // 3. tiny_test_s3k.strata
    let rd_s3 = StrataReader::open(pack_dir().join("tiny_test_s3k.strata")).unwrap();
    let man_s3 = parse_manifest(rd_s3.manifest_json(), false).unwrap();
    assert_eq!(man_s3.expert_fmt, "S3_K");
    assert_eq!(rd_s3.expert_directory()[0].gu_code_id, WFmt::S3_K as u8);
    let body_s3 = rd_s3.read_expert_body(0).unwrap();
    let mut w1_s3 = vec![0.0f32; 256];
    dequant_sk_row(&body_s3[..102], WFmt::S3_K, &mut w1_s3).unwrap();
    assert!(w1_s3.iter().all(|v| v.is_finite()));
    assert!(w1_s3.iter().any(|&v| v.abs() > 1e-6));

    // 4. tiny_test_s8k.strata
    let rd_s8 = StrataReader::open(pack_dir().join("tiny_test_s8k.strata")).unwrap();
    let man_s8 = parse_manifest(rd_s8.manifest_json(), false).unwrap();
    assert_eq!(man_s8.expert_fmt, "S8_K");
    assert_eq!(man_s8.expert_xform, "none");
    assert_eq!(rd_s8.expert_directory()[0].gu_code_id, WFmt::S8_K as u8);
    let body_s8_chk = rd_s8.read_expert_body(0).unwrap();
    let mut w1_s8 = vec![0.0f32; 256];
    dequant_sk_row(&body_s8_chk[..262], WFmt::S8_K, &mut w1_s8).unwrap();
    assert!(w1_s8.iter().all(|v| v.is_finite()));
    assert!(w1_s8.iter().any(|&v| v.abs() > 1e-6));

    // 5. tiny_test_mxfp4_s8k.strata -> compare decoded MXFP4 expert 0 row against tiny_test_s8k expert 0!
    let rd_mx = StrataReader::open(pack_dir().join("tiny_test_mxfp4_s8k.strata")).unwrap();
    let man_mx = parse_manifest(rd_mx.manifest_json(), false).unwrap();
    assert_eq!(man_mx.expert_fmt, "MXFP4");
    let ent_mx = rd_mx.expert_directory()[0];
    assert_eq!(ent_mx.gu_code_id, WFmt::MXFP4 as u8);
    let body_mx = rd_mx.read_expert_body(0).unwrap();
    let body_s8 = rd_s8.read_expert_body(0).unwrap();
    let mut row_mx = vec![0.0f32; 256];
    let mut row_s8 = vec![0.0f32; 256];
    dequant_mxfp4_row(
        &body_mx[..128],
        &body_mx[ent_mx.aux_offsets[0] as usize..ent_mx.aux_offsets[0] as usize + 8],
        &mut row_mx,
    )
    .unwrap();
    dequant_sk_row(&body_s8[..262], WFmt::S8_K, &mut row_s8).unwrap();
    let exp_sqnr = sqnr_db(&row_mx, &row_s8);
    assert!(exp_sqnr > 40.0, "expected >40 dB MXFP4 vs S8_K SQNR, got {exp_sqnr}");
}

#[test]
fn test_large_nemochonk_nano_header_and_manifest_without_reading_28gb() {
    let p_big = pack_dir().join("nemochonk-nano-s2k.strata");
    let rd = StrataReader::open(&p_big).expect("open 29.9GB nemochonk-nano-s2k.strata header");
    assert_eq!(rd.header().layout, StrataLayout::Page4K);
    assert!(rd.file_size() > 28_000_000_000);
    let man = parse_manifest(rd.manifest_json(), false).expect("parse 40-block manifest");
    assert_eq!(man.arch, "nemochonk");
    assert_eq!(man.expert_fmt, "S2_K");
    assert_eq!(man.expert_xform, "fwht64");
    assert_eq!(man.c.dim, 3072);
    assert_eq!(man.c.n_layers, 72);
    assert_eq!(man.c.vocab_size, 262144);
    assert_eq!(man.blocks.len(), 40);
    assert_eq!(man.n_gdp_layers, 32);
    assert_eq!(man.n_attn_layers, 8);
    assert_eq!(man.n_moe_layers, 28);
    assert_eq!(man.n_experts_per_layer, 512);
    assert_eq!(rd.expert_directory().len(), 28 * 512);
    assert_eq!(man.trunk.len(), 1056);
    assert!(man.c.has_mtp);
    assert_eq!(man.c.mtp_depth, 3);

    // Also check companion MTP pack header + manifest
    let p_mtp = pack_dir().join("nemochonk-nano-mtp-s2k.strata");
    let rd_mtp = StrataReader::open(&p_mtp).expect("open nemochonk-nano-mtp-s2k.strata");
    let man_mtp = parse_manifest(rd_mtp.manifest_json(), true).unwrap();
    assert_eq!(man_mtp.arch, "nemochonk_mtp");
    assert_eq!(man_mtp.n_moe_layers, 1);
    assert_eq!(man_mtp.n_experts_per_layer, 512);
    assert_eq!(rd_mtp.expert_directory().len(), 512);
    assert_eq!(man_mtp.trunk.len(), 25);
}

#[test]
fn test_synthetic_4k_16k_skippable_zstd_and_refusals() {
    // 16 KiB layout with trailing ZSTD skippable alignment frame, vram_load_order, padded sec3, and 0x10 decoy
    let sp = SyntheticSpec {
        k16: true,
        order: true,
        layers: 4,
        experts: 2000, // 8000 entries * 34 = 272000 B -> padded to 17*16K = 278528 B (exact multiple of 34!)
        tile_id: 7,
        ext0: 1u64 << 20,
        ext1: 4096,
        append_skippable_zstd: true,
        ..Default::default()
    };
    let (path, off, len) = build_synthetic_strata("strata_core_test_16k.strata", &sp);
    let rd = StrataReader::open(&path).expect("open synthetic 16K");
    assert_eq!(rd.header().layout, StrataLayout::Page16K);
    assert_eq!(rd.header().page_size, 16384);
    assert_eq!(rd.header().section_table_offset, 0x20);
    assert_eq!(rd.header().tile_layout_id, 7);
    assert_eq!(len[3], 278528);
    assert_eq!(len[3] % 34, 0);
    assert_eq!(rd.expert_directory().len(), 8000);
    assert_eq!(rd.vram_load_order().len(), 8000);
    assert_eq!(rd.vram_load_order()[0], 7999);
    assert_eq!(rd.vram_load_order()[7999], 0);
    assert_eq!(rd.section_offset_len(4), Some((off[4], len[4])));
    let body = rd.read_expert_body(7).unwrap();
    assert_eq!(body.len(), 64);
    assert!(body.iter().all(|&b| b == 0x47));
    assert_eq!(rd.manifest_top_uint("num_physical_layers"), Some(4));
    assert_eq!(rd.manifest_top_uint("num_experts_per_layer"), Some(2000));
    assert_eq!(rd.manifest_top_string("arch").as_deref(), Some("inkling2_loop"));
    assert!(!rd.is_vision_shard());
    drop(rd);
    let _ = fs::remove_file(&path);

    // 16K without manifest count trims zero-entry tail + exercises streaming ZSTD fallback (unknown content size)
    let sp_hy4 = SyntheticSpec {
        k16: true,
        order: false,
        manifest: "{\"format\":\"strata-v1.1\",\"arch\":\"hy4\"}".to_string(),
        unknown_zstd_size: true,
        append_skippable_zstd: true,
        ..Default::default()
    };
    let (p_hy4, _, _) = build_synthetic_strata("strata_core_test_16k_hy4.strata", &sp_hy4);
    let rd_hy4 = StrataReader::open(&p_hy4).unwrap();
    assert_eq!(rd_hy4.expert_directory().len(), 12);
    assert_eq!(
        rd_hy4.manifest_json(),
        "{\"format\":\"strata-v1.1\",\"arch\":\"hy4\"}"
    );
    drop(rd_hy4);
    let _ = fs::remove_file(&p_hy4);

    // Top-level JSON walker tests
    assert_eq!(
        strata_manifest_top_value("{\"a\":{\"k\":1},\"k\":22}", "k", false).as_deref(),
        Some("22")
    );
    assert_eq!(
        strata_manifest_top_value("{\"k\" : \"te\\\"xt\"}", "k", true).as_deref(),
        Some("te\"xt")
    );
    assert_eq!(
        strata_manifest_expert_count(
            "{\"num_physical_layers\":99999999999,\"num_experts_per_layer\":2}"
        ),
        u64::MAX
    );

    // Refusal cases in strata_parse_header_frame
    let mut f = vec![0u8; 4096];
    f[0..8].copy_from_slice(b"STRATA\x00\x01");
    put_u32(&mut f, 8, 1);
    put_u16(&mut f, 14, 6);
    assert!(strata_parse_header_frame(&f, 0).unwrap_err().contains("neither the 4 KiB layout"));

    // Ambiguous header (both strict at once)
    for i in 0..6 {
        put_u32(&mut f, 0x10 + i * 64 + 48, i as u32);
        put_u32(&mut f, 0x20 + i * 64 + 48, i as u32);
    }
    for i in 1..6 {
        put_u32(&mut f, 0x10 + i * 64, (i - 1) as u32);
    }
    put_u64(&mut f, 0x10, 65536);
    put_u64(&mut f, 0x18, 100);
    put_u64(&mut f, 0x20, 16384);
    put_u64(&mut f, 0x28, 100);
    assert!(strata_parse_header_frame(&f, 0).unwrap_err().contains("Ambiguous"));
}

#[test]
fn test_routing_profile_roundtrip_byte_exact() {
    let orig_path = pack_dir().join("nemochonk-nano.routing.json");
    let orig_bytes = fs::read(&orig_path).expect("read routing.json");
    let prof = load_routing_profile_checked(&orig_path, 28, 512).expect("load routing profile");
    assert_eq!(prof.format, "nemochonk_routing_profile_v1");
    assert_eq!(prof.arch, "nemochonk");
    assert_eq!(prof.n_moe_layers, 28);
    assert_eq!(prof.n_experts, 512);
    assert_eq!(prof.topk, 10);
    assert_eq!(prof.total_tokens, 945);
    assert_eq!(prof.total_routed, 264600);
    let sum: u64 = prof.counts.iter().flat_map(|r| r.iter()).sum();
    assert_eq!(sum, 264600);

    let tmp_path = std::env::temp_dir().join("strata_core_test_routing.json");
    save_routing_profile(&tmp_path, &prof).expect("save routing profile");
    let saved_bytes = fs::read(&tmp_path).expect("read saved routing profile");
    let _ = fs::remove_file(&tmp_path);
    assert_eq!(saved_bytes, orig_bytes, "saved routing profile must match original byte-for-byte");

    assert!(load_routing_profile_checked(&orig_path, 27, 512).is_err());
    assert!(load_routing_profile_checked(&orig_path, 28, 256).is_err());
}

#[test]
fn test_json_and_utf8_and_tools() {
    let v = json_parse(r#"{"a": 42, "b": -3.5, "c": true, "d": null, "u": "\uD83D\uDE80", "arr": [1, "x\n\"y"]}"#).unwrap();
    assert_eq!(v.at("a").unwrap().as_i64().unwrap(), 42);
    assert!((v.at("b").unwrap().as_f64().unwrap() + 3.5).abs() < 1e-12);
    assert!(v.at("c").unwrap().as_bool().unwrap());
    assert!(v.at("d").unwrap().is_null());
    assert_eq!(v.at("u").unwrap().as_str().unwrap(), "🚀");
    assert_eq!(v.at("arr").unwrap().at_idx(1).unwrap().as_str().unwrap(), "x\n\"y");
    assert_eq!(json_escape("a\nb\x01🚀"), "\"a\\nb\\u0001🚀\"");
    assert_eq!(json_escape_bytes(&[b'h', 0xFF, b'i']), "\"h\u{FFFD}i\"");
    assert_eq!(utf8_valid_char_len("🚀x".as_bytes()), 4);
    assert!(utf8_maybe_incomplete_tail(&"🚀".as_bytes()[..2]));
    assert!(!utf8_maybe_incomplete_tail(&[0xFF]));

    let tools = json_parse(
        r#"[
        {"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}},
        {"function":{"name":"ping"}}
    ]"#,
    )
    .unwrap();
    let ctools = canonicalize_tools_v15(&tools);
    assert_eq!(
        ctools,
        r#"[{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {}}}]"#
    );
    assert_eq!(json_stringify(&json_parse("[1,2]").unwrap(), false), "[1,2]");
}

#[test]
fn test_tekken_tokenizer_parity_with_cpp() {
    let tok = TekkenTokenizer::load(pack_dir().join("tekken.json")).expect("load tekken.json");
    assert!(tok.is_loaded());
    assert_eq!(tok.num_vocab(), 262144);
    assert_eq!(tok.bos_id(), 1);
    assert_eq!(tok.eos_id(), 2);
    assert_eq!(tok.inst_id(), 3);
    assert_eq!(tok.end_inst_id(), 4);
    assert_eq!(tok.avail_tools_id(), 5);
    assert_eq!(tok.end_avail_tools_id(), 6);
    assert_eq!(tok.tool_results_id(), 7);
    assert_eq!(tok.end_tool_results_id(), 8);
    assert_eq!(tok.tool_calls_id(), 9);
    assert_eq!(tok.args_id(), 32);
    assert_eq!(tok.call_id(), 33);
    assert_eq!(tok.think_id(), 34);
    assert_eq!(tok.end_think_id(), 35);

    // Exact match against C++ nemo_tekken.cpp oracle
    assert_eq!(
        tok.encode_piece("Hello, world! 1234567 camelCaseHTMLParser"),
        vec![21424, 1044, 7451, 1033, 1032, 1049, 16557, 28299, 132857, 11723, 14531, 18396]
    );
    assert_eq!(
        tok.encode_piece("café naïve 日本語 🚀✨ 42"),
        vec![2352, 61989, 191875, 1651, 72127, 54456, 14809, 1154, 1128, 199476, 1032, 4100]
    );
    assert_eq!(
        tok.decode(&[2352, 61989, 191875, 1651, 72127, 54456, 14809, 1154, 1128, 199476, 1032, 4100], true),
        "café naïve 日本語 🚀✨ 42"
    );

    let spec_ids = tok.encode("<s>[INST]Hello[/INST][THINK]hmm[/THINK]ok</s>", false, false);
    assert_eq!(spec_ids, vec![1, 3, 21424, 4, 34, 1104, 4734, 35, 1755, 2]);
    assert_eq!(tok.decode(&spec_ids, true), "Hello[THINK]hmm[/THINK]ok");
    assert_eq!(
        tok.decode(&spec_ids, false),
        "<s>[INST]Hello[/INST][THINK]hmm[/THINK]ok</s>"
    );
    assert_eq!(tok.decode_token(1, true), "");
    assert_eq!(tok.decode_token(1, false), "<s>");

    let tools = json_parse(
        r#"[
        {"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}},
        {"function":{"name":"ping"}}
    ]"#,
    )
    .unwrap();
    let ctools = canonicalize_tools_v15(&tools);

    let msgs = vec![
        ChatMessage {
            role: "developer".into(),
            content: "Be concise.".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "user".into(),
            content: "First part".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "user".into(),
            content: "Second part".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "assistant".into(),
            reasoning_content: "Check weather first".into(),
            tool_calls: vec![
                ChatToolCall {
                    id: "c2".into(),
                    name: "ping".into(),
                    arguments_json: "{}".into(),
                },
                ChatToolCall {
                    id: "c1".into(),
                    name: "get_weather".into(),
                    arguments_json: "{\"city\":\"Paris\"}".into(),
                },
            ],
            ..Default::default()
        },
        ChatMessage {
            role: "tool".into(),
            content: "{\"temp\":20}".into(),
            tool_call_id: "c1".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "tool".into(),
            content: "{\"ok\":true}".into(),
            tool_call_id: "c2".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "user".into(),
            content: "Summarize.".into(),
            ..Default::default()
        },
    ];
    let chat_ids = tok.encode_chat(&msgs, "medium", &ctools);
    assert_eq!(
        chat_ids,
        vec![
            1, 17, 5123, 81240, 1046, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980,
            1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588, 1418, 8490, 1557, 1418, 4180,
            29317, 1588, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557,
            6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003,
            27348, 6230, 3500, 2424, 6333, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333,
            2061, 1557, 1418, 26904, 1588, 1418, 8490, 1557, 29130, 1418, 27766, 1557, 1426, 3500,
            11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3,
            12826, 2134, 1266, 17744, 2134, 4, 34, 8956, 29317, 3682, 35, 9, 26904, 32, 25742, 9,
            1751, 1095, 45333, 32, 3745, 27348, 1951, 65852, 23665, 2, 7, 3745, 1755, 1557, 5810,
            1125, 8, 7, 3745, 10338, 1557, 1806, 1125, 8, 3, 24305, 82954, 1046, 4
        ]
    );

    // Inline [THINK]...[/THINK] in assistant.content + reasoning_effort = "none"
    let inline_think_msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "assistant".into(),
            content: "[THINK]plan[/THINK]answer".into(),
            ..Default::default()
        },
    ];
    let it_ids = tok.encode_chat(&inline_think_msgs, "none", "");
    assert_eq!(it_ids[0], tok.bos_id());
    assert!(!it_ids.contains(&tok.settings_id()));
    assert!(it_ids.contains(&tok.think_id()));
    assert!(it_ids.contains(&tok.end_think_id()));
    assert_eq!(*it_ids.last().unwrap(), tok.eos_id());
}

#[test]
fn test_scalar_sk_fwht64_mxfp4_and_embeddings_bit_exact() {
    // 1. All 8 S_K formats bit-exact vs C++ sk_codecs.cpp
    let mut raw_buf = [0u8; 2 * 262];
    let mut rng: u32 = 0x12345678;
    for b in &mut raw_buf {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (rng >> 24) as u8;
    }

    let golden = [
        (WFmt::S1_25, 0x78f02aeea7571994u64, [0x3e5edee0u32, 0xbe5edee0, 0x3f0091a3, 0xbd80c50a, 0xbd5b8631]),
        (WFmt::S1_5, 0x628d4813a062f983u64, [0xbe149495, 0xbe149495, 0x3f62e2e3, 0x3e828283, 0x00000000]),
        (WFmt::S2_K, 0xaa31a84b8a74c185u64, [0x3d949495, 0x3d949495, 0xbee2e2e3, 0x3e2fafb0, 0x3df0f0f2]),
        (WFmt::S3_K, 0x7916c5afc583041au64, [0x3eb9b9ba, 0x3eb9b9ba, 0x3faa2a2a, 0xbd149495, 0xbfa52525]),
        (WFmt::S4_K, 0xb6d20b28f36e890au64, [0x3eb9b9ba, 0x3f717172, 0xc0468687, 0xbe46c6c7, 0x40469697]),
        (WFmt::S5_K, 0xaa30236d84ca669fu64, [0xbf4c4c4d, 0x4006a6a7, 0xc1231313, 0xc0928a8b, 0x3e64e4e5]),
        (WFmt::S6_K, 0x0414e3fe46d525a7u64, [0x3fc30304, 0xc0228283, 0x407f3f3f, 0xc0188889, 0x3f139394]),
        (WFmt::S8_K, 0xa6616abfdbd42022u64, [0xc04c4c4d, 0xc0020202, 0xc2c13535, 0xc09e9e9f, 0x418d2d2d]),
    ];

    for (fmt, exp_fnv, exp_sample) in golden {
        let sb = fmt.sk_superblock_bytes();
        let mut in_b = raw_buf[..2 * sb].to_vec();
        in_b[0] = 0x00;
        in_b[1] = 0x3C; // 1.0
        in_b[sb] = 0x00;
        in_b[sb + 1] = 0x38; // 0.5
        if fmt == WFmt::S1_5 {
            for s in 0..2 {
                for k in 6..sb {
                    in_b[s * sb + k] %= 243;
                }
            }
        }
        let mut out = vec![0.0f32; 512];
        dequant_sk_row(&in_b, fmt, &mut out).unwrap();
        assert_eq!(fnv1a_f32(&out, ), exp_fnv, "FNV mismatch for {:?}", fmt);
        assert_eq!(
            [
                out[0].to_bits(),
                out[1].to_bits(),
                out[255].to_bits(),
                out[256].to_bits(),
                out[511].to_bits()
            ],
            exp_sample,
            "sample mismatch for {:?}",
            fmt
        );
    }

    // 2. FWHT64 bit-exact vs C++ + involutivity
    let orig_fw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.0625).collect();
    let mut fw = orig_fw.clone();
    fwht64_inplace(&mut fw).unwrap();
    assert_eq!(fnv1a_f32(&fw), 0xfc3c11b12686ed25u64);
    assert_eq!(
        [
            fw[0].to_bits(),
            fw[1].to_bits(),
            fw[63].to_bits(),
            fw[64].to_bits(),
            fw[127].to_bits()
        ],
        [0xc1820000u32, 0xbe800000, 0x00000000, 0x417c0000, 0x00000000]
    );
    let mut inv = vec![0.0f32; 128];
    fwht64_f32(&fw, &mut inv).unwrap();
    for (a, b) in orig_fw.iter().zip(inv.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // 3. MXFP4 scalar decode + UE8M0
    assert_eq!(ue8m0_to_f32(127), 1.0);
    assert_eq!(ue8m0_to_f32(128), 2.0);
    assert_eq!(ue8m0_to_f32(126), 0.5);
    assert_eq!(ue8m0_to_f32(255), 0.0);
    let mut mx_w = [0u8; 16];
    mx_w[0] = 0x93; // lo=3 (+1.5), hi=9 (-0.5)
    mx_w[15] = 0xF7; // lo=7 (+6.0), hi=15 (-6.0)
    let mx_s = [128u8]; // * 2.0
    let mut mx_out = [0.0f32; 32];
    dequant_mxfp4_row(&mx_w, &mx_s, &mut mx_out).unwrap();
    assert_eq!(mx_out[0], 3.0);
    assert_eq!(mx_out[1], -1.0);
    assert_eq!(mx_out[30], 12.0);
    assert_eq!(mx_out[31], -12.0);

    // 4. Q8_ROW / BF16 / F16 / F32 embeddings + fp16 roundtrip
    assert_eq!(f32_to_fp16(1.5), 0x3E00);
    assert_eq!(fp16_to_f32(0x3E00), 1.5);
    assert_eq!(bf16_to_f32(0x3FC0), 1.5);

    // Q8_ROW: vocab=2, dim=4
    let mut q8_buf = Vec::new();
    q8_buf.extend_from_slice(&0.5f32.to_le_bytes());
    q8_buf.extend_from_slice(&2.0f32.to_le_bytes());
    q8_buf.extend_from_slice(&[1i8 as u8, (-2i8) as u8, 3i8 as u8, (-4i8) as u8]);
    q8_buf.extend_from_slice(&[10i8 as u8, (-1i8) as u8, 0u8, 5i8 as u8]);
    let mut q8_out = [0.0f32; 8];
    decode_embedding_rows(&q8_buf, WFmt::Q8Row, 2, 4, &[1, 0], &mut q8_out).unwrap();
    assert_eq!(q8_out, [20.0, -2.0, 0.0, 10.0, 0.5, -1.0, 1.5, -2.0]);

    // BF16: vocab=2, dim=2
    let mut bf16_buf = Vec::new();
    for u in [0x3F80u16, 0xBF80, 0x4000, 0xC040] {
        bf16_buf.extend_from_slice(&u.to_le_bytes());
    }
    let mut bf_out = [0.0f32; 2];
    decode_embedding_rows(&bf16_buf, WFmt::BF16, 2, 2, &[1], &mut bf_out).unwrap();
    assert_eq!(bf_out, [2.0, -3.0]);

    // F16: vocab=2, dim=2
    let mut f16_buf = Vec::new();
    for u in [0x3C00u16, 0xBC00, 0x4000, 0xC200] {
        f16_buf.extend_from_slice(&u.to_le_bytes());
    }
    let mut f16_out = [0.0f32; 2];
    decode_embedding_rows(&f16_buf, WFmt::F16, 2, 2, &[1], &mut f16_out).unwrap();
    assert_eq!(f16_out, [2.0, -3.0]);
}
