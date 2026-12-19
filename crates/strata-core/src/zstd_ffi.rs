//! Raw FFI bindings to `libzstd` matching `strata_reader.cpp`.

use std::ffi::{c_char, c_void, CStr};

const ZSTD_CONTENTSIZE_UNKNOWN: u64 = u64::MAX;
const ZSTD_CONTENTSIZE_ERROR: u64 = u64::MAX - 1;

#[repr(C)]
struct ZstdInBuffer {
    src: *const c_void,
    size: usize,
    pos: usize,
}

#[repr(C)]
struct ZstdOutBuffer {
    dst: *mut c_void,
    size: usize,
    pos: usize,
}

#[repr(C)]
struct ZstdDCtx {
    _private: [u8; 0],
}

extern "C" {
    fn ZSTD_isError(code: usize) -> u32;
    fn ZSTD_getErrorName(code: usize) -> *const c_char;
    fn ZSTD_findFrameCompressedSize(src: *const c_void, src_size: usize) -> usize;
    fn ZSTD_getFrameContentSize(src: *const c_void, src_size: usize) -> u64;
    fn ZSTD_decompress(
        dst: *mut c_void,
        dst_capacity: usize,
        src: *const c_void,
        compressed_size: usize,
    ) -> usize;
    fn ZSTD_createDCtx() -> *mut ZstdDCtx;
    fn ZSTD_freeDCtx(dctx: *mut ZstdDCtx) -> usize;
    fn ZSTD_decompressStream(
        zds: *mut ZstdDCtx,
        output: *mut ZstdOutBuffer,
        input: *mut ZstdInBuffer,
    ) -> usize;
}

struct DCtxGuard(*mut ZstdDCtx);

impl Drop for DCtxGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = ZSTD_freeDCtx(self.0);
            }
        }
    }
}

fn zstd_err_name(code: usize) -> String {
    unsafe {
        let ptr = ZSTD_getErrorName(code);
        if ptr.is_null() {
            return "unknown zstd error".to_string();
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// Decompresses the first ZSTD frame of `src`, trimming any trailing skippable alignment frames
/// identically to `StrataFileReader::open` in `strata_reader.cpp`.
pub fn decompress_zstd_first_frame(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Ok(Vec::new());
    }

    let first_frame = unsafe { ZSTD_findFrameCompressedSize(src.as_ptr().cast(), src.len()) };
    let frame = if unsafe { ZSTD_isError(first_frame) } == 0
        && first_frame > 0
        && first_frame <= src.len()
    {
        &src[..first_frame]
    } else {
        src
    };

    let rsize = unsafe { ZSTD_getFrameContentSize(frame.as_ptr().cast(), frame.len()) };
    if rsize == ZSTD_CONTENTSIZE_ERROR {
        return Err("Section 0 manifest is not valid ZSTD".to_string());
    }

    if rsize != ZSTD_CONTENTSIZE_UNKNOWN {
        let cap = usize::try_from(rsize)
            .map_err(|_| "ZSTD frame content size overflows address space".to_string())?;
        let mut out = vec![0u8; cap];
        let dsize = unsafe {
            ZSTD_decompress(
                if out.is_empty() {
                    std::ptr::NonNull::<u8>::dangling().as_ptr().cast()
                } else {
                    out.as_mut_ptr().cast()
                },
                out.len(),
                frame.as_ptr().cast(),
                frame.len(),
            )
        };
        if unsafe { ZSTD_isError(dsize) } != 0 {
            return Err(format!("ZSTD decompress failed: {}", zstd_err_name(dsize)));
        }
        out.truncate(dsize);
        return Ok(out);
    }

    // Streaming decompress fallback for frames without pledged content size.
    let dctx_ptr = unsafe { ZSTD_createDCtx() };
    if dctx_ptr.is_null() {
        return Err("ZSTD_createDCtx failed".to_string());
    }
    let dctx = DCtxGuard(dctx_ptr);
    let mut in_buf = ZstdInBuffer {
        src: frame.as_ptr().cast(),
        size: frame.len(),
        pos: 0,
    };
    let mut chunk = vec![0u8; 1 << 20];
    let mut out = Vec::new();
    while in_buf.pos < in_buf.size {
        let mut out_buf = ZstdOutBuffer {
            dst: chunk.as_mut_ptr().cast(),
            size: chunk.len(),
            pos: 0,
        };
        let ret = unsafe { ZSTD_decompressStream(dctx.0, &mut out_buf, &mut in_buf) };
        if unsafe { ZSTD_isError(ret) } != 0 {
            return Err(format!(
                "ZSTD stream decompress failed: {}",
                zstd_err_name(ret)
            ));
        }
        out.extend_from_slice(&chunk[..out_buf.pos]);
        if ret == 0 {
            break;
        }
    }
    Ok(out)
}
