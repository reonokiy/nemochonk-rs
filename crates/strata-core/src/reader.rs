//! Native `.strata` v1.0 / v1.1 container reader matching `strata_layout.hpp`,
//! `strata_reader.hpp`, and `strata_reader.cpp`.

use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::zstd_ffi::decompress_zstd_first_frame;

pub const STRATA_PAGE_SIZE: usize = 4096;
pub const STRATA_PAGE_SIZE_16K: usize = 16384;
pub const STRATA_TABLE_OFFSET_4K: usize = 0x10;
pub const STRATA_TABLE_OFFSET_16K: usize = 0x20;
pub const STRATA_NUM_SECTIONS: usize = 6;
pub const STRATA_HEADER_NEED: usize = 0x20 + STRATA_NUM_SECTIONS * 64 + 32;

extern "C" {
    fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataLayout {
    Page4K = 0,
    Page16K = 1,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataProfile {
    Tiered = 0,
    Unified = 1,
    EngramShard = 2,
    VisionShard = 3,
}

impl StrataProfile {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::Tiered),
            1 => Some(Self::Unified),
            2 => Some(Self::EngramShard),
            3 => Some(Self::VisionShard),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrataSectionEntry {
    pub file_offset: u64,
    pub byte_length: u64,
    pub sha256: [u8; 32],
    pub section_id: u32,
    pub flags: u32,
    pub reserved: u64,
}

const _: () = assert!(std::mem::size_of::<StrataSectionEntry>() == 64);

impl StrataSectionEntry {
    fn from_le_slice(b: &[u8]) -> Self {
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&b[16..48]);
        Self {
            file_offset: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            byte_length: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            sha256,
            section_id: u32::from_le_bytes(b[48..52].try_into().unwrap()),
            flags: u32::from_le_bytes(b[52..56].try_into().unwrap()),
            reserved: u64::from_le_bytes(b[56..64].try_into().unwrap()),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrataExpertEntry {
    pub expert_id: u16,
    pub gu_code_id: u8,
    pub dn_code_id: u8,
    pub cluster_id: u16,
    pub flags: u16,
    pub body_offset: u64,
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<StrataExpertEntry>() == 32);

impl StrataExpertEntry {
    fn from_le_slice(b: &[u8]) -> Self {
        Self {
            expert_id: u16::from_le_bytes(b[0..2].try_into().unwrap()),
            gu_code_id: b[2],
            dn_code_id: b[3],
            cluster_id: u16::from_le_bytes(b[4..6].try_into().unwrap()),
            flags: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            body_offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            body_bytes: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            dn_offset: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            aux_offsets: [
                u32::from_le_bytes(b[24..28].try_into().unwrap()),
                u32::from_le_bytes(b[28..32].try_into().unwrap()),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataHeader {
    pub flags: u32,
    pub profile: StrataProfile,
    pub profile_raw: u16,
    pub num_sections: u16,
    pub layout: StrataLayout,
    pub page_size: u32,
    pub section_table_offset: u32,
    pub tile_layout_id: u16,
    pub sections: [StrataSectionEntry; STRATA_NUM_SECTIONS],
    pub engram_shard_sha256: [u8; 32],
}

struct Probe {
    sec: [StrataSectionEntry; STRATA_NUM_SECTIONS],
    aligned: bool,
    ids: bool,
    ranges: bool,
    any_section: bool,
    why: String,
}

impl Probe {
    fn strict(&self) -> bool {
        self.aligned && self.ids && self.ranges && self.any_section
    }
}

fn probe_table(frame: &[u8], table_off: usize, page: u64, file_size: u64) -> Probe {
    let mut p = Probe {
        sec: [StrataSectionEntry::default(); STRATA_NUM_SECTIONS],
        aligned: true,
        ids: true,
        ranges: true,
        any_section: false,
        why: String::new(),
    };
    for i in 0..STRATA_NUM_SECTIONS {
        let off = table_off + i * 64;
        p.sec[i] = StrataSectionEntry::from_le_slice(&frame[off..off + 64]);
    }
    let mut fail = |flag: &mut bool, msg: String| {
        *flag = false;
        if p.why.is_empty() {
            p.why = msg;
        }
    };
    for i in 0..STRATA_NUM_SECTIONS {
        let s = p.sec[i];
        if s.section_id != i as u32 {
            fail(
                &mut p.ids,
                format!("entry {i} has section_id {}", s.section_id),
            );
        }
        if s.byte_length == 0 {
            continue;
        }
        p.any_section = true;
        if s.file_offset % page != 0 {
            fail(
                &mut p.aligned,
                format!(
                    "Section {i} is not {} KiB aligned (offset {})",
                    page / 1024,
                    s.file_offset
                ),
            );
        }
        let end = s.file_offset.checked_add(s.byte_length);
        if s.file_offset < STRATA_PAGE_SIZE as u64 || end.is_none() {
            fail(
                &mut p.ranges,
                format!("Section {i} has an impossible offset {}", s.file_offset),
            );
        } else if file_size != 0 && end.unwrap() > file_size {
            fail(
                &mut p.ranges,
                format!("Section {i} ends past the end of the file (truncated file?)"),
            );
        }
    }
    if p.ranges {
        let mut non_empty: Vec<StrataSectionEntry> = p
            .sec
            .iter()
            .copied()
            .filter(|s| s.byte_length != 0)
            .collect();
        non_empty.sort_by_key(|s| s.file_offset);
        for k in 1..non_empty.len() {
            let prev = non_empty[k - 1];
            let cur = non_empty[k];
            if cur.file_offset < prev.file_offset + prev.byte_length {
                fail(
                    &mut p.ranges,
                    format!(
                        "Sections {} and {} overlap",
                        prev.section_id, cur.section_id
                    ),
                );
                break;
            }
        }
    }
    p
}

/// Parses the 4 KiB header frame of a `.strata` file, distinguishing the 4 KiB and 16 KiB layouts
/// identically to `strata_parse_header_frame` in `strata_layout.hpp`.
pub fn strata_parse_header_frame(frame: &[u8], file_size: u64) -> Result<StrataHeader, String> {
    const MAGIC: [u8; 8] = *b"STRATA\x00\x01";
    if frame.len() < STRATA_HEADER_NEED {
        return Err("Short .strata header frame".to_string());
    }
    if frame[..8] != MAGIC {
        return Err("Invalid .strata magic (expected STRATA\\x00\\x01)".to_string());
    }
    let flags = u32::from_le_bytes(frame[8..12].try_into().unwrap());
    let profile_raw = u16::from_le_bytes(frame[12..14].try_into().unwrap());
    let profile = StrataProfile::from_u16(profile_raw).unwrap_or(StrataProfile::Tiered);
    let num_sections = u16::from_le_bytes(frame[14..16].try_into().unwrap());
    if num_sections != STRATA_NUM_SECTIONS as u16 {
        return Err(format!("Unexpected .strata num_sections: {num_sections}"));
    }

    let a = probe_table(frame, STRATA_TABLE_OFFSET_4K, STRATA_PAGE_SIZE as u64, file_size);
    let b = probe_table(
        frame,
        STRATA_TABLE_OFFSET_16K,
        STRATA_PAGE_SIZE_16K as u64,
        file_size,
    );

    let (layout, pick) = if a.strict() && b.strict() {
        return Err(
            "Ambiguous .strata header: the section table reads as both the 4 KiB layout (at 0x10) and the 16 KiB layout (at 0x20)"
                .to_string(),
        );
    } else if b.strict() {
        (StrataLayout::Page16K, b)
    } else if a.aligned && a.ids && a.any_section {
        (StrataLayout::Page4K, a)
    } else {
        let a_why = if a.why.is_empty() {
            "no section has any bytes"
        } else {
            a.why.as_str()
        };
        let b_why = if b.why.is_empty() {
            "no section has any bytes"
        } else {
            b.why.as_str()
        };
        return Err(format!(
            "Invalid .strata header: the section table is neither the 4 KiB layout ({a_why}) nor the 16 KiB layout ({b_why})"
        ));
    };

    let (page_size, section_table_offset, tile_layout_id) = match layout {
        StrataLayout::Page16K => (
            STRATA_PAGE_SIZE_16K as u32,
            STRATA_TABLE_OFFSET_16K as u32,
            u16::from_le_bytes(frame[0x10..0x12].try_into().unwrap()),
        ),
        StrataLayout::Page4K => (STRATA_PAGE_SIZE as u32, STRATA_TABLE_OFFSET_4K as u32, 0),
    };

    let sha_off = section_table_offset as usize + STRATA_NUM_SECTIONS * 64;
    let mut engram_shard_sha256 = [0u8; 32];
    engram_shard_sha256.copy_from_slice(&frame[sha_off..sha_off + 32]);

    Ok(StrataHeader {
        flags,
        profile,
        profile_raw,
        num_sections,
        layout,
        page_size,
        section_table_offset,
        tile_layout_id,
        sections: pick.sec,
        engram_shard_sha256,
    })
}

pub fn strata_section3_entry_count(
    h: &StrataHeader,
    s3_bytes: u64,
    has_order: bool,
    manifest_n: u64,
) -> Result<usize, String> {
    let entry: u64 = if has_order { 34 } else { 32 };
    let exact = s3_bytes / entry;
    if h.layout == StrataLayout::Page16K && manifest_n != 0 {
        if manifest_n > exact || s3_bytes - manifest_n * entry >= h.page_size as u64 {
            return Err(format!(
                "Section 3 ({s3_bytes} B) does not match the manifest's {manifest_n} expert entries"
            ));
        }
        return Ok(manifest_n as usize);
    }
    if s3_bytes % entry != 0 {
        return Err(if has_order {
            "Section 3 v1.1 byte_length not a multiple of 34 B (32 B entry + 2 B vram_load_order)"
                .to_string()
        } else {
            "Section 3 byte_length not a multiple of 32 B StrataExpertEntry".to_string()
        });
    }
    Ok(exact as usize)
}

/// Scans top-level JSON keys without building a DOM (matching `strata_manifest_top_value`).
pub fn strata_manifest_top_value(json: &str, key: &str, want_string: bool) -> Option<String> {
    let b = json.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut depth = 0i32;

    fn skip_string(b: &[u8], p: &mut usize, mut out: Option<&mut Vec<u8>>) {
        let n = b.len();
        *p += 1;
        while *p < n && b[*p] != b'"' {
            if b[*p] == b'\\' && *p + 1 < n {
                if let Some(ref mut buf) = out {
                    buf.push(b[*p + 1]);
                }
                *p += 2;
            } else {
                if let Some(ref mut buf) = out {
                    buf.push(b[*p]);
                }
                *p += 1;
            }
        }
        if *p < n {
            *p += 1;
        }
    }

    while i < n {
        let c = b[i];
        if c == b'{' || c == b'[' {
            depth += 1;
            i += 1;
        } else if c == b'}' || c == b']' {
            depth -= 1;
            i += 1;
        } else if c == b'"' {
            let mut s = Vec::new();
            skip_string(b, &mut i, if depth == 1 { Some(&mut s) } else { None });
            if depth != 1 || s != key.as_bytes() {
                continue;
            }
            let mut j = i;
            while j < n && matches!(b[j], b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            if j >= n || b[j] != b':' {
                continue;
            }
            j += 1;
            while j < n && matches!(b[j], b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            if j >= n {
                return None;
            }
            if want_string {
                if b[j] != b'"' {
                    return None;
                }
                let mut val = Vec::new();
                skip_string(b, &mut j, Some(&mut val));
                return String::from_utf8(val).ok();
            }
            let mut e = j;
            while e < n && b[e].is_ascii_digit() {
                e += 1;
            }
            if e == j {
                return None;
            }
            if e - j > 19 {
                return Some("9999999999999999999".to_string());
            }
            return std::str::from_utf8(&b[j..e]).ok().map(|s| s.to_string());
        } else {
            i += 1;
        }
    }
    None
}

/// Returns `num_physical_layers * num_experts_per_layer` from top-level manifest keys,
/// `0` if either key is absent, or `u64::MAX` on invalid/overflowing counts.
pub fn strata_manifest_expert_count(json: &str) -> u64 {
    let Some(a) = strata_manifest_top_value(json, "num_physical_layers", false) else {
        return 0;
    };
    let Some(b) = strata_manifest_top_value(json, "num_experts_per_layer", false) else {
        return 0;
    };
    let nl = a.parse::<u64>().unwrap_or(u64::MAX);
    let ne = b.parse::<u64>().unwrap_or(u64::MAX);
    if nl == 0 || ne == 0 || nl > (1u64 << 20) || ne > (1u64 << 20) {
        return u64::MAX;
    }
    nl * ne
}

pub struct StrataReader {
    file: File,
    path: PathBuf,
    file_size: u64,
    hdr: StrataHeader,
    manifest_json: String,
    experts: Vec<StrataExpertEntry>,
    vram_load_order: Vec<u16>,
}

impl StrataReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| format!("Failed to open .strata file {}: {e}", path_ref.display()))?;
        let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        let fd = file.as_raw_fd();

        let mut frame = [0u8; STRATA_PAGE_SIZE];
        pread_exact_fd(fd, 0, &mut frame)
            .map_err(|_| "Short read on .strata 4 KiB header frame".to_string())?;
        let hdr = strata_parse_header_frame(&frame, file_size)?;

        let mut reader = Self {
            file,
            path: path_ref.to_path_buf(),
            file_size,
            hdr,
            manifest_json: String::new(),
            experts: Vec::new(),
            vram_load_order: Vec::new(),
        };

        // Section 0: ZSTD-compressed JSON manifest
        let s0 = reader.read_section(0)?;
        if !s0.is_empty() {
            let dec = decompress_zstd_first_frame(&s0)?;
            reader.manifest_json = String::from_utf8(dec)
                .map_err(|_| "Section 0 manifest is not valid UTF-8".to_string())?;
        }

        // Section 3: expert directory (+ optional v1.1 vram_load_order table)
        if reader.hdr.sections[3].byte_length > 0 {
            let s3 = reader.read_section(3)?;
            let has_vram_order = (reader.hdr.sections[3].flags & 1) != 0;
            let manifest_n = if reader.hdr.layout == StrataLayout::Page16K {
                strata_manifest_expert_count(&reader.manifest_json)
            } else {
                0
            };
            let mut n = strata_section3_entry_count(
                &reader.hdr,
                s3.len() as u64,
                has_vram_order,
                manifest_n,
            )?;

            if !has_vram_order
                && reader.hdr.layout == StrataLayout::Page16K
                && manifest_n == 0
            {
                while n > 0 && s3[(n - 1) * 32..n * 32].iter().all(|&b| b == 0) {
                    n -= 1;
                }
            }

            let mut experts = Vec::with_capacity(n);
            for i in 0..n {
                experts.push(StrataExpertEntry::from_le_slice(&s3[i * 32..(i + 1) * 32]));
            }
            reader.experts = experts;

            if has_vram_order {
                let ord_off = n * 32;
                let mut vram_load_order = Vec::with_capacity(n);
                for i in 0..n {
                    let b = &s3[ord_off + i * 2..ord_off + (i + 1) * 2];
                    vram_load_order.push(u16::from_le_bytes([b[0], b[1]]));
                }
                reader.vram_load_order = vram_load_order;
            }
        }

        Ok(reader)
    }

    #[inline]
    pub fn header(&self) -> &StrataHeader {
        &self.hdr
    }

    #[inline]
    pub fn format_minor(&self) -> u8 {
        (self.hdr.flags & 0xFF) as u8
    }

    #[inline]
    pub fn manifest_json(&self) -> &str {
        &self.manifest_json
    }

    #[inline]
    pub fn expert_directory(&self) -> &[StrataExpertEntry] {
        &self.experts
    }

    #[inline]
    pub fn vram_load_order(&self) -> &[u16] {
        &self.vram_load_order
    }

    #[inline]
    pub fn file_path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    #[inline]
    pub fn section_offset_len(&self, section_id: usize) -> Option<(u64, u64)> {
        self.hdr
            .sections
            .get(section_id)
            .map(|s| (s.file_offset, s.byte_length))
    }

    #[inline]
    pub fn manifest_top_string(&self, key: &str) -> Option<String> {
        strata_manifest_top_value(&self.manifest_json, key, true)
    }

    #[inline]
    pub fn manifest_top_uint(&self, key: &str) -> Option<u64> {
        let s = strata_manifest_top_value(&self.manifest_json, key, false)?;
        s.parse::<u64>().ok()
    }

    #[inline]
    pub fn is_vision_shard(&self) -> bool {
        if self.hdr.profile == StrataProfile::VisionShard {
            return true;
        }
        matches!(self.manifest_top_string("arch").as_deref(), Some("inkling2_vision"))
    }

    pub fn pread_at(&self, abs_offset: u64, dst: &mut [u8]) -> Result<(), String> {
        pread_exact_fd(self.file.as_raw_fd(), abs_offset, dst)
    }

    pub fn read_section(&self, section_id: usize) -> Result<Vec<u8>, String> {
        if section_id >= STRATA_NUM_SECTIONS {
            return Err("Invalid section_id".to_string());
        }
        let sec = self.hdr.sections[section_id];
        if self.file_size != 0
            && sec.byte_length != 0
            && (sec.file_offset > self.file_size
                || sec.byte_length > self.file_size - sec.file_offset)
        {
            return Err(format!(
                "Section {section_id} extends past the end of the file (truncated file?)"
            ));
        }
        if sec.byte_length == 0 {
            return Ok(Vec::new());
        }
        let len = usize::try_from(sec.byte_length)
            .map_err(|_| format!("Section {section_id} byte_length overflows usize"))?;
        let mut out = vec![0u8; len];
        self.pread_at(sec.file_offset, &mut out)?;
        Ok(out)
    }

    pub fn read_expert_body(&self, dir_index: usize) -> Result<Vec<u8>, String> {
        let e = self
            .experts
            .get(dir_index)
            .ok_or_else(|| "Expert directory index out of bounds".to_string())?;
        let mut out = vec![0u8; e.body_bytes as usize];
        self.pread_at(self.hdr.sections[4].file_offset + e.body_offset, &mut out)?;
        Ok(out)
    }
}

fn pread_exact_fd(fd: i32, abs_offset: u64, dst: &mut [u8]) -> Result<(), String> {
    let mut done = 0usize;
    while done < dst.len() {
        let cur_off = i64::try_from(abs_offset + done as u64)
            .map_err(|_| "pread offset overflows i64".to_string())?;
        let ret = unsafe {
            pread(
                fd,
                dst[done..].as_mut_ptr().cast(),
                dst.len() - done,
                cur_off,
            )
        };
        if ret < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!(
                "pread failed at offset {}: {err}",
                abs_offset + done as u64
            ));
        }
        if ret == 0 {
            return Err(format!("Short read at offset {}", abs_offset + done as u64));
        }
        done += ret as usize;
    }
    Ok(())
}
