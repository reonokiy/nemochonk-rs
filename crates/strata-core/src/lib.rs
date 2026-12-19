pub mod decode;
pub mod fmt;
pub mod json;
pub mod manifest;
pub mod reader;
pub mod routing;
pub mod tekken;
pub mod unicode;
mod zstd_ffi;

pub use decode::{
    bf16_to_f32, decode_embedding_rows, dequant_mxfp4_row, dequant_sk_row, f32_to_fp16,
    fp16_to_f32, fwht64_f32, fwht64_inplace, ue8m0_to_f32,
};
pub use fmt::{WFmt, NUM_SUB, QK_S, SUB_G};
pub use json::{
    canonicalize_tools_v15, json_escape, json_escape_bytes, json_parse, json_stringify,
    utf8_maybe_incomplete_tail, utf8_valid_char_len, JVal,
};
pub use manifest::{parse_manifest, BlockSpec, NemoCfg, NemoManifest, TInfo};
pub use reader::{
    strata_manifest_expert_count, strata_manifest_top_value, strata_parse_header_frame,
    strata_section3_entry_count, StrataExpertEntry, StrataHeader, StrataLayout, StrataProfile,
    StrataReader, StrataSectionEntry, STRATA_HEADER_NEED, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE,
    STRATA_PAGE_SIZE_16K, STRATA_TABLE_OFFSET_16K, STRATA_TABLE_OFFSET_4K,
};
pub use routing::{
    load_routing_profile, load_routing_profile_checked, save_routing_profile, RoutingProfile,
};
pub use tekken::{ChatMessage, ChatToolCall, TekkenTokenizer};
