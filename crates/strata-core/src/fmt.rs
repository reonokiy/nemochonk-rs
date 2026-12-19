//! Weight and tensor format identifiers matching `nemo_manifest.hpp` and `sk_codecs.hpp`.

pub const QK_S: usize = 256;
pub const SUB_G: usize = 64;
pub const NUM_SUB: usize = 4;

#[repr(i32)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WFmt {
    S1_25 = 0,
    S1_5 = 1,
    S2_K = 2,
    S3_K = 3,
    S4_K = 4,
    S5_K = 5,
    S6_K = 6,
    S8_K = 8,
    MXFP4 = 39,
    Q8Row = 100,
    F32 = 101,
    BF16 = 102,
    F16 = 103,
}

impl WFmt {
    #[inline]
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "F32" | "float32" => Some(Self::F32),
            "BF16" | "bfloat16" => Some(Self::BF16),
            "F16" | "float16" => Some(Self::F16),
            "Q8_ROW" => Some(Self::Q8Row),
            "S1_25" | "S1.25" => Some(Self::S1_25),
            "S1_5" | "S1.5" => Some(Self::S1_5),
            "S2_K" => Some(Self::S2_K),
            "S3_K" => Some(Self::S3_K),
            "S4_K" => Some(Self::S4_K),
            "S5_K" => Some(Self::S5_K),
            "S6_K" => Some(Self::S6_K),
            "S8_K" => Some(Self::S8_K),
            "MXFP4" | "mxfp4" => Some(Self::MXFP4),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::S1_25),
            1 => Some(Self::S1_5),
            2 => Some(Self::S2_K),
            3 => Some(Self::S3_K),
            4 => Some(Self::S4_K),
            5 => Some(Self::S5_K),
            6 => Some(Self::S6_K),
            8 => Some(Self::S8_K),
            39 => Some(Self::MXFP4),
            100 => Some(Self::Q8Row),
            101 => Some(Self::F32),
            102 => Some(Self::BF16),
            103 => Some(Self::F16),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        Self::from_i32(v as i32)
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::Q8Row => "Q8_ROW",
            Self::S1_25 => "S1.25",
            Self::S1_5 => "S1.5",
            Self::S2_K => "S2_K",
            Self::S3_K => "S3_K",
            Self::S4_K => "S4_K",
            Self::S5_K => "S5_K",
            Self::S6_K => "S6_K",
            Self::S8_K => "S8_K",
            Self::MXFP4 => "MXFP4",
        }
    }

    #[inline]
    pub const fn sk_superblock_bytes(self) -> usize {
        match self {
            Self::S1_25 => 48,
            Self::S1_5 => 58,
            Self::S2_K => 70,
            Self::S3_K => 102,
            Self::S4_K => 134,
            Self::S5_K => 166,
            Self::S6_K => 198,
            Self::S8_K => 262,
            _ => 0,
        }
    }

    #[inline]
    pub const fn is_sk(self) -> bool {
        self.sk_superblock_bytes() != 0
    }
}

impl std::fmt::Display for WFmt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
