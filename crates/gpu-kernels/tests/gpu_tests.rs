// Comprehensive < 64 MB VRAM parity & integration tests for gpu-kernels on RDNA4 (gfx1201)

use gpu_kernels::*;

struct PageAlignedBytes {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}
impl PageAlignedBytes {
    fn from_slice(src: &[u8]) -> Self {
        let sz = src.len().max(4096);
        let aligned_sz = (sz + 4095) & !4095;
        let layout = std::alloc::Layout::from_size_align(aligned_sz, 4096).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len()) };
        Self { ptr, layout, len: src.len() }
    }
    fn as_ptr(&self) -> *const u8 { self.ptr }
}
impl Drop for PageAlignedBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

// ---- Deterministic PRNG & Scalar Reference Helpers ----
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
    fn next_i8(&mut self, lo: i8, hi: i8) -> i8 {
        let span = (hi as i32 - lo as i32 + 1) as u64;
        (lo as i32 + (self.next_u64() % span) as i32) as i8
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xFF) as i32;
    let mant = u & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    let rounded = (mant + 0x1000) >> 13;
    if rounded >= 0x400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (rounded as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f)
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let round = 0x7FFF + ((u >> 16) & 1);
    ((u.wrapping_add(round)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

const S125_CB: [[i8; 4]; 32] = [
    [-1, -1, -1, -1], [-1, -1, -1,  1], [-1, -1,  1, -1], [-1, -1,  1,  1],
    [-1,  1, -1, -1], [-1,  1, -1,  1], [-1,  1,  1, -1], [-1,  1,  1,  1],
    [ 1, -1, -1, -1], [ 1, -1, -1,  1], [ 1, -1,  1, -1], [ 1, -1,  1,  1],
    [ 1,  1, -1, -1], [ 1,  1, -1,  1], [ 1,  1,  1, -1], [ 1,  1,  1,  1],
    [ 2,  0,  0,  0], [-2,  0,  0,  0], [ 0,  2,  0,  0], [ 0, -2,  0,  0],
    [ 0,  0,  2,  0], [ 0,  0, -2,  0], [ 0,  0,  0,  2], [ 0,  0,  0, -2],
    [ 0,  0,  0,  0], [ 2,  2,  0,  0], [-2, -2,  0,  0], [ 0,  0,  2,  2],
    [ 0,  0, -2, -2], [ 2, -2,  0,  0], [ 0,  0,  2, -2], [ 2,  0,  2,  0],
];

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Generate synthetic valid S_K weight bytes for `[rows, cols]` (`cols % 256 == 0`).
fn make_synthetic_sk_matrix(fmt: WeightFmt, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0u8; rows * nsb * sb_bytes];
    for r in 0..rows {
        for s in 0..nsb {
            let off = (r * nsb + s) * sb_bytes;
            let blk = &mut out[off..off + sb_bytes];
            let d = f32_to_f16_bits(rng.next_f32(0.05, 0.4));
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for g in 0..4 {
                blk[2 + g] = ((rng.next_u64() % 200) + 50) as u8;
            }
            let pl = &mut blk[6..];
            match fmt {
                WeightFmt::S1_25 => {
                    for b in &mut pl[..40] {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                    pl[40] = (rng.next_u64() & 0xFF) as u8;
                    pl[41] = (rng.next_u64() & 0xFF) as u8;
                }
                WeightFmt::S1_5 => {
                    for b in pl.iter_mut() {
                        *b = (rng.next_u64() % 243) as u8;
                    }
                }
                WeightFmt::S8K => {
                    for b in pl.iter_mut() {
                        *b = rng.next_i8(-100, 100) as u8;
                    }
                }
                _ => {
                    for b in pl.iter_mut() {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                }
            }
        }
    }
    out
}

fn decode_sk_row_scalar(fmt: WeightFmt, row: &[u8], cols: usize) -> Vec<f32> {
    let nsb = cols / 256;
    let sb_bytes = fmt.sk_superblock_bytes();
    let mut out = vec![0.0f32; cols];
    for s in 0..nsb {
        let blk = &row[s * sb_bytes..(s + 1) * sb_bytes];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let pl = &blk[6..];
        for g in 0..4 {
            let mut eff = d * (blk[2 + g] as f32 / 255.0);
            if fmt == WeightFmt::S1_25 {
                let fb = pl[40 + (g >> 1)];
                let fine = 0.5 + (((fb >> ((g & 1) * 4)) & 15) as f32) / 15.0;
                eff *= fine;
            }
            for i in 0..64 {
                let j = g * 64 + i;
                let w = match fmt {
                    WeightFmt::S8K => (pl[j] as i8) as f32,
                    WeightFmt::S2K => {
                        let q = ((pl[j >> 2] >> ((j & 3) * 2)) & 3) as f32;
                        q - 1.5
                    }
                    WeightFmt::S3K => {
                        let lo = (pl[j >> 2] >> ((j & 3) * 2)) & 3;
                        let hi = (pl[64 + (j >> 3)] >> (j & 7)) & 1;
                        let q = (lo | (hi << 2)) as f32;
                        q - 3.5
                    }
                    WeightFmt::S4K => {
                        let q = ((pl[j >> 1] >> ((j & 1) * 4)) & 15) as f32;
                        q - 7.5
                    }
                    WeightFmt::S5K => {
                        let lo = (pl[j >> 1] >> ((j & 1) * 4)) & 15;
                        let hi = (pl[128 + (j >> 3)] >> (j & 7)) & 1;
                        let q = (lo | (hi << 4)) as f32;
                        q - 15.5
                    }
                    WeightFmt::S6K => {
                        let lo = (pl[j >> 1] >> ((j & 1) * 4)) & 15;
                        let hi = (pl[128 + (j >> 2)] >> ((j & 3) * 2)) & 3;
                        let q = (lo | (hi << 4)) as f32;
                        q - 31.5
                    }
                    WeightFmt::S1_25 => {
                        let n = j >> 2;
                        let grp = n >> 3;
                        let jj = n & 7;
                        let bit = 5 * jj;
                        let p = grp * 5 + (bit >> 3);
                        let v = (pl[p] as u32) | ((pl[p + 1] as u32) << 8);
                        let idx = ((v >> (bit & 7)) & 31) as usize;
                        S125_CB[idx][j & 3] as f32
                    }
                    WeightFmt::S1_5 => {
                        let b = pl[j / 5] as u32;
                        if b >= 243 {
                            0.0
                        } else {
                            let mut x = b;
                            for _ in 0..(j % 5) {
                                x /= 3;
                            }
                            ((x % 3) as i32 - 1) as f32
                        }
                    }
                    _ => unreachable!(),
                };
                out[s * 256 + j] = eff * w;
            }
        }
    }
    out
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-30)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn clamped_relu2_f32(x: f32, clamp_scale: f32) -> f32 {
    let t = clamp_scale * (x / clamp_scale).tanh();
    let r = t.max(0.0);
    r * r
}

fn fwht64_scalar(x: &mut [f32]) {
    assert_eq!(x.len() % 64, 0);
    for chunk in x.chunks_exact_mut(64) {
        let mut h = 1;
        while h < 64 {
            let mut i = 0;
            while i < 64 {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= 0.125;
        }
    }
}

// ---- Tests ----

#[test]
fn test_device_hsaco_and_runtime_ops() {
    let dev = HipDevice::init(0).expect("GPU 0 must be RX 9070 XT gfx1201");
    assert!(dev.gcn_arch().starts_with("gfx1201"), "got {}", dev.gcn_arch());
    assert!(!dev.gcn_arch().contains("gfx1036"));
    assert_eq!(dev.warp_size(), 32);

    // Explicitly verify gfx1036 rejection if device 1 exists
    if let Err(e) = HipDevice::init(1) {
        let msg = e.to_string();
        assert!(
            msg.contains("gfx1036") || msg.contains("out of range"),
            "unexpected device 1 error: {msg}"
        );
    }

    let (free_b, total_b) = dev.mem_info().expect("mem_info");
    assert!(total_b > 0 && free_b <= total_b);

    let _kernels = Rdna4Kernels::load(&dev).expect("load kernels.hsaco");
    let st1 = HipStream::new().unwrap();
    let st2 = HipStream::new_nonblocking().unwrap();
    let ev = HipEvent::new_disable_timing().unwrap();

    let host_in: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let d_a = DevBuf::<f32>::alloc(1024).unwrap();
    let d_b = DevBuf::<f32>::alloc_zeroed(1024).unwrap();

    dev.memcpy_h2d_async(d_a.as_u64(), host_in.as_ptr() as *const u8, host_in.len() * 4, &st1)
        .unwrap();
    dev.event_record(&ev, &st1).unwrap();
    dev.stream_wait_event(&st2, &ev).unwrap();
    dev.memcpy_d2d_async(d_b.as_u64(), d_a.as_u64(), host_in.len() * 4, &st2)
        .unwrap();

    let mut host_out = vec![0.0f32; 1024];
    dev.memcpy_d2h_async(host_out.as_mut_ptr() as *mut u8, d_b.as_u64(), host_out.len() * 4, &st2)
        .unwrap();
    dev.stream_synchronize(&st2).unwrap();
    assert_eq!(host_in, host_out);

    dev.memset_async(d_b.as_u64(), 0, host_out.len() * 4, &st2).unwrap();
    dev.stream_synchronize(&st2).unwrap();
    d_b.copy_to_host(&mut host_out).unwrap();
    assert!(host_out.iter().all(|&x| x == 0.0));
}

#[test]
fn test_wide_read_rmsnorm_q8_fwht_and_norms() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x1234_5678_9abc_def0);

    let t = 5usize;
    let s = 3usize;
    let d = 768usize;
    let eps = 1e-5f32;

    let streams: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let r_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let norm_w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();

    let d_streams = DevBuf::from_slice(&streams).unwrap();
    let d_r = DevBuf::from_slice(&r_logit).unwrap();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let d_out_ref = DevBuf::<f32>::alloc(t * d).unwrap();
    let d_out_fused = DevBuf::<f32>::alloc(t * d).unwrap();

    let ng = d / 64;
    let d_q0 = DevBuf::<i8>::alloc(t * d).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(t * d).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(t * ng).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(t * ng).unwrap();
    let q8 = SkQ8ActScratch {
        q0: d_q0.as_u64(),
        q1: d_q1.as_u64(),
        d0: d_d0.as_u64(),
        d1: d_d1.as_u64(),
        cap_elems: t * d,
    };

    k.wide_read_rmsnorm(d_streams.as_u64(), d_r.as_u64(), d_nw.as_u64(), d_out_ref.as_u64(), t as i32, s as i32, d as i32, eps, &st)
        .unwrap();
    k.wide_read_rmsnorm_q8(
        d_streams.as_u64(),
        d_r.as_u64(),
        d_nw.as_u64(),
        d_out_fused.as_u64(),
        &q8,
        t as i32,
        s as i32,
        d as i32,
        eps,
        true,
        true,
        &st,
    )
    .unwrap();
    st.synchronize().unwrap();

    let mut out_ref = vec![0.0f32; t * d];
    let mut out_fused = vec![0.0f32; t * d];
    d_out_ref.copy_to_host(&mut out_ref).unwrap();
    d_out_fused.copy_to_host(&mut out_fused).unwrap();
    assert!(max_abs_diff(&out_ref, &out_fused) < 1e-5);

    // Reconstruct 2-term Q8_G64 and compare vs scalar FWHT64(out_ref)
    let mut h_q0 = vec![0i8; t * d];
    let mut h_q1 = vec![0i8; t * d];
    let mut h_d0 = vec![0.0f32; t * ng];
    let mut h_d1 = vec![0.0f32; t * ng];
    d_q0.copy_to_host(&mut h_q0).unwrap();
    d_q1.copy_to_host(&mut h_q1).unwrap();
    d_d0.copy_to_host(&mut h_d0).unwrap();
    d_d1.copy_to_host(&mut h_d1).unwrap();

    let mut scalar_fwht = out_ref.clone();
    fwht64_scalar(&mut scalar_fwht);
    let mut recon = vec![0.0f32; t * d];
    for ti in 0..t {
        for g in 0..ng {
            let d0v = h_d0[ti * ng + g];
            let d1v = h_d1[ti * ng + g];
            for i in 0..64 {
                let idx = ti * d + g * 64 + i;
                recon[idx] = d0v * (h_q0[idx] as f32) + d1v * (h_q1[idx] as f32);
            }
        }
    }
    assert!(max_abs_diff(&scalar_fwht, &recon) < 5e-4, "max diff {}", max_abs_diff(&scalar_fwht, &recon));
    assert!(cosine_sim(&scalar_fwht, &recon) > 0.999999);

    // Also test wide_write (float4 path) and layernorm
    let u_a: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let u_b: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let w_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let ret_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.0, 3.0)).collect();
    let d_ua = DevBuf::from_slice(&u_a).unwrap();
    let d_ub = DevBuf::from_slice(&u_b).unwrap();
    let d_wl = DevBuf::from_slice(&w_logit).unwrap();
    let d_rl = DevBuf::from_slice(&ret_logit).unwrap();
    let d_dst_streams = DevBuf::<f32>::alloc(t * s * d).unwrap();
    k.wide_write(
        d_streams.as_u64(),
        d_dst_streams.as_u64(),
        d_ua.as_u64(),
        d_ub.as_u64(),
        d_wl.as_u64(),
        d_rl.as_u64(),
        t as i32,
        s as i32,
        d as i32,
        0.1,
        &st,
    )
    .unwrap();
    st.synchronize().unwrap();
    let mut h_dst_streams = vec![0.0f32; t * s * d];
    d_dst_streams.copy_to_host(&mut h_dst_streams).unwrap();
    let mut ref_streams = vec![0.0f32; t * s * d];
    for ti in 0..t {
        for si in 0..s {
            let alpha = 2.0 * sigmoid_f32(w_logit[si]);
            let gamma = 1.0 - 0.1 * sigmoid_f32(-ret_logit[si]);
            for di in 0..d {
                let off = (ti * s + si) * d + di;
                let u = u_a[ti * d + di] + u_b[ti * d + di];
                ref_streams[off] = gamma * streams[off] + alpha * u;
            }
        }
    }
    assert!(max_abs_diff(&ref_streams, &h_dst_streams) < 1e-5);
}

#[test]
fn test_linear_sk_all_formats_and_dense_types() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0xdead_beef_cafe_0001);

    let k_dim = 512usize;
    let n_dim = 256usize;
    let max_m = 40usize;
    let ng = k_dim / 64;

    let d_q0 = DevBuf::<i8>::alloc(max_m * k_dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(max_m * k_dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
    let q8 = SkQ8ActScratch {
        q0: d_q0.as_u64(),
        q1: d_q1.as_u64(),
        d0: d_d0.as_u64(),
        d1: d_d1.as_u64(),
        cap_elems: max_m * k_dim,
    };

    let all_sk = [
        WeightFmt::S1_25,
        WeightFmt::S1_5,
        WeightFmt::S2K,
        WeightFmt::S3K,
        WeightFmt::S4K,
        WeightFmt::S5K,
        WeightFmt::S6K,
        WeightFmt::S8K,
    ];

    for &fmt in &all_sk {
        let w_bytes = make_synthetic_sk_matrix(fmt, n_dim, k_dim, &mut rng);
        let d_w = DevBuf::from_slice(&w_bytes).unwrap();
        let row_bytes = (k_dim / 256) * fmt.sk_superblock_bytes();
        let mut w_f32 = vec![0.0f32; n_dim * k_dim];
        for r in 0..n_dim {
            let dec = decode_sk_row_scalar(fmt, &w_bytes[r * row_bytes..(r + 1) * row_bytes], k_dim);
            w_f32[r * k_dim..(r + 1) * k_dim].copy_from_slice(&dec);
        }

        for &m in &[1usize, 3, 5, 19, 40] {
            let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_y = DevBuf::<f32>::alloc(m * n_dim).unwrap();

            let mut y_ref = vec![0.0f32; m * n_dim];
            for mi in 0..m {
                for ni in 0..n_dim {
                    let mut sum = 0.0f32;
                    for ki in 0..k_dim {
                        sum += w_f32[ni * k_dim + ki] * x[mi * k_dim + ki];
                    }
                    y_ref[mi * n_dim + ni] = sum;
                }
            }

            // 2-term check (sdot4 for M<=8, 8-wave WMMA for M>8)
            k.linear_sk(fmt, d_w.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, true, true, &st)
                .unwrap();
            st.synchronize().unwrap();
            let mut y_gpu = vec![0.0f32; m * n_dim];
            d_y.copy_to_host(&mut y_gpu).unwrap();
            let cos2 = cosine_sim(&y_ref, &y_gpu);
            assert!(cos2 > 0.99999, "2-term fmt={fmt:?} m={m} cos={cos2}");

            // 1-term check (sdot4 for M<=8, 8-wave WMMA for M>8)
            k.linear_sk(fmt, d_w.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_y.as_u64(), m as i32, false, true, &st)
                .unwrap();
            st.synchronize().unwrap();
            d_y.copy_to_host(&mut y_gpu).unwrap();
            let cos1 = cosine_sim(&y_ref, &y_gpu);
            assert!(cos1 > 0.9995, "1-term fmt={fmt:?} m={m} cos={cos1}");
        }
    }

    // Also verify Q8_ROW, F32, BF16, F16, MXFP4 + narrow N<32 hiocc
    let m = 5usize;
    let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_y = DevBuf::<f32>::alloc(m * n_dim).unwrap();

    // F32 narrow N=24
    let w_f32_n24: Vec<f32> = (0..24 * k_dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let d_wf32 = DevBuf::from_slice(&w_f32_n24).unwrap();
    k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), 24, k_dim as i32, d_x.as_u64(), None, d_y.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    let mut y_n24 = vec![0.0f32; m * 24];
    let d_y24 = DevBuf::<f32>::alloc(m * 24).unwrap();
    k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), 24, k_dim as i32, d_x.as_u64(), None, d_y24.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    d_y24.copy_to_host(&mut y_n24).unwrap();
    for mi in 0..m {
        for ni in 0..24 {
            let ref_v: f32 = (0..k_dim).map(|ki| w_f32_n24[ni * k_dim + ki] * x[mi * k_dim + ki]).sum();
            assert!((ref_v - y_n24[mi * 24 + ni]).abs() < 1e-4);
        }
    }

    // Q8_ROW
    let mut q8_bytes = vec![0u8; n_dim * 4 + n_dim * k_dim];
    let mut scales = vec![0.0f32; n_dim];
    for r in 0..n_dim {
        let sc = rng.next_f32(0.01, 0.1);
        scales[r] = sc;
        q8_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
        for c in 0..k_dim {
            q8_bytes[n_dim * 4 + r * k_dim + c] = rng.next_i8(-120, 120) as u8;
        }
    }
    let d_wq8 = DevBuf::from_slice(&q8_bytes).unwrap();
    k.linear_sk(WeightFmt::Q8Row, d_wq8.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), None, d_y.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    let mut y_q8 = vec![0.0f32; m * n_dim];
    d_y.copy_to_host(&mut y_q8).unwrap();
    for mi in 0..m {
        for ni in 0..n_dim {
            let qrow = &q8_bytes[n_dim * 4 + ni * k_dim..n_dim * 4 + (ni + 1) * k_dim];
            let ref_v: f32 = scales[ni] * (0..k_dim).map(|ki| (qrow[ki] as i8) as f32 * x[mi * k_dim + ki]).sum::<f32>();
            assert!((ref_v - y_q8[mi * n_dim + ni]).abs() < 1e-3);
        }
    }

    // BF16 & F16
    let w_bf16: Vec<u16> = (0..n_dim * k_dim).map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5))).collect();
    let d_wbf16 = DevBuf::from_slice(&w_bf16).unwrap();
    k.linear_sk(WeightFmt::Bf16, d_wbf16.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), None, d_y.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    d_y.copy_to_host(&mut y_q8).unwrap();
    for mi in 0..m {
        for ni in 0..n_dim {
            let ref_v: f32 = (0..k_dim).map(|ki| bf16_bits_to_f32(w_bf16[ni * k_dim + ki]) * x[mi * k_dim + ki]).sum();
            assert!((ref_v - y_q8[mi * n_dim + ni]).abs() < 1e-3);
        }
    }

    let w_f16: Vec<u16> = (0..n_dim * k_dim).map(|_| f32_to_f16_bits(rng.next_f32(-0.5, 0.5))).collect();
    let d_wf16 = DevBuf::from_slice(&w_f16).unwrap();
    k.linear_sk(WeightFmt::F16, d_wf16.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), None, d_y.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    d_y.copy_to_host(&mut y_q8).unwrap();
    for mi in 0..m {
        for ni in 0..n_dim {
            let ref_v: f32 = (0..k_dim).map(|ki| f16_bits_to_f32(w_f16[ni * k_dim + ki]) * x[mi * k_dim + ki]).sum();
            assert!((ref_v - y_q8[mi * n_dim + ni]).abs() < 1e-3);
        }
    }

    // MXFP4 contiguous [W; S]
    let nblk = k_dim / 32;
    let mut w_mx = vec![0u8; n_dim * (k_dim / 2) + n_dim * nblk];
    for i in 0..n_dim * (k_dim / 2) {
        w_mx[i] = (rng.next_u64() & 0xFF) as u8;
    }
    for i in 0..n_dim * nblk {
        w_mx[n_dim * (k_dim / 2) + i] = (124 + (rng.next_u64() % 6)) as u8;
    }
    let d_wmx = DevBuf::from_slice(&w_mx).unwrap();
    k.linear_sk(WeightFmt::Mxfp4, d_wmx.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), None, d_y.as_u64(), m as i32, false, false, &st)
        .unwrap();
    st.synchronize().unwrap();
    d_y.copy_to_host(&mut y_q8).unwrap();
    for mi in 0..m {
        for ni in 0..n_dim {
            let wp = &w_mx[ni * (k_dim / 2)..(ni + 1) * (k_dim / 2)];
            let sp = &w_mx[n_dim * (k_dim / 2) + ni * nblk..n_dim * (k_dim / 2) + (ni + 1) * nblk];
            let mut ref_v = 0.0f32;
            for b in 0..nblk {
                let sc = f32::from_bits((sp[b] as u32) << 23);
                for j in 0..16 {
                    let by = wp[b * 16 + j];
                    ref_v += (E2M1_LUT[(by & 0xF) as usize] * sc) * x[mi * k_dim + b * 32 + 2 * j];
                    ref_v += (E2M1_LUT[((by >> 4) & 0xF) as usize] * sc) * x[mi * k_dim + b * 32 + 2 * j + 1];
                }
            }
            assert!((ref_v - y_q8[mi * n_dim + ni]).abs() < 1e-3);
        }
    }
}

#[test]
fn test_gdp_with_4_checkpoint_slots() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x5555_aaaa_1111_9999);

    let t = 5usize;
    let h_qk = 4usize;
    let h_v = 4usize;
    let k_hh = 3usize;
    let d_k = 128usize;
    let d_v = 64usize;
    let c_q = h_qk * d_k;
    let c_k = h_qk * k_hh * d_k;
    let c_v = h_v * k_hh * d_v;
    let c_o = h_v * d_v;
    let c_beta = h_v * k_hh;
    let c_decay = h_v;
    let stride = c_q + c_k + c_v + c_o + c_beta + c_decay;

    let proj: Vec<f32> = (0..t * stride).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let wq_c: Vec<f32> = (0..c_q * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    let wk_c: Vec<f32> = (0..c_k * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    let wv_c: Vec<f32> = (0..c_v * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    let dt_bias: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-2.0, -0.5)).collect();
    let o_norm: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();

    let state_floats = (c_q + c_k + c_v) * 3 + h_v * d_v * d_k;
    let off_cq = 0usize;
    let off_ck = c_q * 3;
    let off_cv = (c_q + c_k) * 3;
    let off_s = (c_q + c_k + c_v) * 3;

    let init_state: Vec<f32> = (0..state_floats).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let d_proj = DevBuf::from_slice(&proj).unwrap();
    let d_wqc = DevBuf::from_slice(&wq_c).unwrap();
    let d_wkc = DevBuf::from_slice(&wk_c).unwrap();
    let d_wvc = DevBuf::from_slice(&wv_c).unwrap();
    let d_dtb = DevBuf::from_slice(&dt_bias).unwrap();
    let d_alog = DevBuf::from_slice(&a_log).unwrap();
    let d_onorm = DevBuf::from_slice(&o_norm).unwrap();

    // Run T=5 with ck_slots = 4
    let d_state5 = DevBuf::from_slice(&init_state).unwrap();
    let d_ckpt = DevBuf::<f32>::alloc(4 * state_floats).unwrap();
    let d_q0 = DevBuf::<f32>::alloc(t * c_q).unwrap();
    let d_k0 = DevBuf::<f32>::alloc(t * c_k).unwrap();
    let d_v0 = DevBuf::<f32>::alloc(t * c_v).unwrap();
    let d_o = DevBuf::<f32>::alloc(t * c_o).unwrap();
    let d_on = DevBuf::<f32>::alloc(t * c_o).unwrap();

    let off_k = (c_q * 4) as u64;
    let off_v = ((c_q + c_k) * 4) as u64;
    let off_og = ((c_q + c_k + c_v) * 4) as u64;
    let off_beta = ((c_q + c_k + c_v + c_o) * 4) as u64;
    let off_decay = ((c_q + c_k + c_v + c_o + c_beta) * 4) as u64;

    k.gdp_conv_silu_update_all(
        d_proj.as_u64(),
        d_proj.as_u64() + off_k,
        d_proj.as_u64() + off_v,
        stride as i32,
        d_state5.as_u64() + (off_cq * 4) as u64,
        d_state5.as_u64() + (off_ck * 4) as u64,
        d_state5.as_u64() + (off_cv * 4) as u64,
        d_wqc.as_u64(),
        d_wkc.as_u64(),
        d_wvc.as_u64(),
        d_q0.as_u64(),
        d_k0.as_u64(),
        d_v0.as_u64(),
        t as i32,
        c_q as i32,
        c_k as i32,
        c_v as i32,
        d_ckpt.as_u64() + (off_cq * 4) as u64,
        d_ckpt.as_u64() + (off_ck * 4) as u64,
        d_ckpt.as_u64() + (off_cv * 4) as u64,
        state_floats,
        4,
        &st,
    )
    .unwrap();
    k.gdp_l2_norm_qk(
        d_q0.as_u64(),
        d_k0.as_u64(),
        (t * h_qk) as i32,
        (t * h_qk * k_hh) as i32,
        d_k as i32,
        1.0 / (d_k as f32).sqrt(),
        1e-6,
        &st,
    )
    .unwrap();
    k.gdp_recurrent_scan(
        d_q0.as_u64(),
        d_k0.as_u64(),
        d_v0.as_u64(),
        d_proj.as_u64() + off_decay,
        d_proj.as_u64() + off_beta,
        d_dtb.as_u64(),
        d_alog.as_u64(),
        d_state5.as_u64() + (off_s * 4) as u64,
        d_o.as_u64(),
        t as i32,
        h_qk as i32,
        h_v as i32,
        k_hh as i32,
        d_k as i32,
        d_v as i32,
        stride as i32,
        false,
        0.0,
        d_ckpt.as_u64() + (off_s * 4) as u64,
        state_floats,
        4,
        &st,
    )
    .unwrap();
    k.gdp_rmsnorm_gated(
        d_o.as_u64(),
        d_proj.as_u64() + off_og,
        d_onorm.as_u64(),
        d_on.as_u64(),
        t as i32,
        h_v as i32,
        d_v as i32,
        stride as i32,
        1e-5,
        &st,
    )
    .unwrap();
    st.synchronize().unwrap();

    // Now run T=3 directly from init_state and verify checkpoint slot 2 matches!
    let d_state3 = DevBuf::from_slice(&init_state).unwrap();
    let t3 = 3usize;
    k.gdp_conv_silu_update_all(
        d_proj.as_u64(),
        d_proj.as_u64() + off_k,
        d_proj.as_u64() + off_v,
        stride as i32,
        d_state3.as_u64() + (off_cq * 4) as u64,
        d_state3.as_u64() + (off_ck * 4) as u64,
        d_state3.as_u64() + (off_cv * 4) as u64,
        d_wqc.as_u64(),
        d_wkc.as_u64(),
        d_wvc.as_u64(),
        d_q0.as_u64(),
        d_k0.as_u64(),
        d_v0.as_u64(),
        t3 as i32,
        c_q as i32,
        c_k as i32,
        c_v as i32,
        0,
        0,
        0,
        0,
        0,
        &st,
    )
    .unwrap();
    k.gdp_l2_norm_qk(
        d_q0.as_u64(),
        d_k0.as_u64(),
        (t3 * h_qk) as i32,
        (t3 * h_qk * k_hh) as i32,
        d_k as i32,
        1.0 / (d_k as f32).sqrt(),
        1e-6,
        &st,
    )
    .unwrap();
    k.gdp_recurrent_scan(
        d_q0.as_u64(),
        d_k0.as_u64(),
        d_v0.as_u64(),
        d_proj.as_u64() + off_decay,
        d_proj.as_u64() + off_beta,
        d_dtb.as_u64(),
        d_alog.as_u64(),
        d_state3.as_u64() + (off_s * 4) as u64,
        d_o.as_u64(),
        t3 as i32,
        h_qk as i32,
        h_v as i32,
        k_hh as i32,
        d_k as i32,
        d_v as i32,
        stride as i32,
        false,
        0.0,
        0,
        0,
        0,
        &st,
    )
    .unwrap();
    st.synchronize().unwrap();

    let mut h_ckpt = vec![0.0f32; 4 * state_floats];
    let mut h_state3 = vec![0.0f32; state_floats];
    d_ckpt.copy_to_host(&mut h_ckpt).unwrap();
    d_state3.copy_to_host(&mut h_state3).unwrap();
    assert!(max_abs_diff(&h_ckpt[2 * state_floats..3 * state_floats], &h_state3) < 1e-6);
}

#[test]
fn test_paged_fp8_sparse_mqa_and_dsa_topk() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7777_8888_2222_3333);

    // Cross the 4096-token page boundary: allocate 2 pages (positions 0..4127) -> < 12 MB VRAM!
    let n_pages = 2usize;
    let s_prev = 4120usize;
    let tc = 3usize;
    let s_total = s_prev + tc;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let kv_dim = head_dim;
    let kv_ng = (kv_dim + 127) / 128;
    let h_idx = 4usize;
    let d_idx = 128usize;
    let idx_ng = (d_idx + 127) / 128;
    let topk = 2048usize;

    // Page allocations (only 2 pages!)
    let mut k_q_pages = Vec::new();
    let mut k_s_pages = Vec::new();
    let mut v_q_pages = Vec::new();
    let mut v_s_pages = Vec::new();
    let mut idx_q_pages = Vec::new();
    let mut idx_s_pages = Vec::new();
    let mut k_f32_pages = Vec::new();
    let mut v_f32_pages = Vec::new();
    let mut idx_f32_pages = Vec::new();

    for _ in 0..n_pages {
        k_q_pages.push(DevBuf::<u8>::alloc_zeroed(KV_PAGE_SIZE * kv_dim).unwrap());
        k_s_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * kv_ng).unwrap());
        v_q_pages.push(DevBuf::<u8>::alloc_zeroed(KV_PAGE_SIZE * kv_dim).unwrap());
        v_s_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * kv_ng).unwrap());
        idx_q_pages.push(DevBuf::<u8>::alloc_zeroed(KV_PAGE_SIZE * d_idx).unwrap());
        idx_s_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * idx_ng).unwrap());
        k_f32_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * kv_dim).unwrap());
        v_f32_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * kv_dim).unwrap());
        idx_f32_pages.push(DevBuf::<f32>::alloc_zeroed(KV_PAGE_SIZE * d_idx).unwrap());
    }

    let d_kq_tbl = DevBuf::from_slice(&k_q_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_ks_tbl = DevBuf::from_slice(&k_s_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_vq_tbl = DevBuf::from_slice(&v_q_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_vs_tbl = DevBuf::from_slice(&v_s_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_ikq_tbl = DevBuf::from_slice(&idx_q_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_iks_tbl = DevBuf::from_slice(&idx_s_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_kf_tbl = DevBuf::from_slice(&k_f32_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_vf_tbl = DevBuf::from_slice(&v_f32_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();
    let d_ikf_tbl = DevBuf::from_slice(&idx_f32_pages.iter().map(|b| b.as_u64()).collect::<Vec<_>>()).unwrap();

    let kv_fp8 = PagedKvPtrs {
        k_q_pages: d_kq_tbl.as_u64(),
        k_s_pages: d_ks_tbl.as_u64(),
        v_q_pages: d_vq_tbl.as_u64(),
        v_s_pages: d_vs_tbl.as_u64(),
    };
    let kv_f32 = PagedKvF32Ptrs {
        k_pages: d_kf_tbl.as_u64(),
        v_pages: d_vf_tbl.as_u64(),
    };

    // Populate positions [0..s_total) in chunks crossing 4096 boundary
    let all_k: Vec<f32> = (0..s_total * kv_dim).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let all_v: Vec<f32> = (0..s_total * kv_dim).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let all_ik: Vec<f32> = (0..s_total * d_idx).map(|_| rng.next_f32(-1.5, 1.5)).collect();

    let d_src_k = DevBuf::from_slice(&all_k).unwrap();
    let d_src_v = DevBuf::from_slice(&all_v).unwrap();
    let d_src_ik = DevBuf::from_slice(&all_ik).unwrap();

    // First write [0..s_prev), then write [s_prev..s_prev+tc) to simulate prefill + decode!
    k.quant_kv_paged_fp8(d_src_k.as_u64(), d_src_v.as_u64(), kv_dim as i32, &kv_fp8, s_prev as i32, kv_dim as i32, 0, &st).unwrap();
    k.copy_kv_paged_f32(d_src_k.as_u64(), d_src_v.as_u64(), kv_dim as i32, &kv_f32, s_prev as i32, kv_dim as i32, 0, &st).unwrap();
    k.quant_idxk_paged_fp8(d_src_ik.as_u64(), d_ikq_tbl.as_u64(), d_iks_tbl.as_u64(), s_prev as i32, d_idx as i32, 0, &st).unwrap();
    k.copy_idxk_paged_f32(d_src_ik.as_u64(), d_ikf_tbl.as_u64(), s_prev as i32, d_idx as i32, 0, &st).unwrap();

    let off_kv = (s_prev * kv_dim * 4) as u64;
    let off_ik = (s_prev * d_idx * 4) as u64;
    k.quant_kv_paged_fp8(d_src_k.as_u64() + off_kv, d_src_v.as_u64() + off_kv, kv_dim as i32, &kv_fp8, tc as i32, kv_dim as i32, s_prev as i32, &st).unwrap();
    k.copy_kv_paged_f32(d_src_k.as_u64() + off_kv, d_src_v.as_u64() + off_kv, kv_dim as i32, &kv_f32, tc as i32, kv_dim as i32, s_prev as i32, &st).unwrap();
    k.quant_idxk_paged_fp8(d_src_ik.as_u64() + off_ik, d_ikq_tbl.as_u64(), d_iks_tbl.as_u64(), tc as i32, d_idx as i32, s_prev as i32, &st).unwrap();
    k.copy_idxk_paged_f32(d_src_ik.as_u64() + off_ik, d_ikf_tbl.as_u64(), tc as i32, d_idx as i32, s_prev as i32, &st).unwrap();

    let q_idx: Vec<f32> = (0..tc * h_idx * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let w_idx: Vec<f32> = (0..tc * h_idx).map(|_| rng.next_f32(0.1, 1.0)).collect();
    let q_mqa: Vec<f32> = (0..tc * n_heads * head_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();

    let d_qidx = DevBuf::from_slice(&q_idx).unwrap();
    let d_widx = DevBuf::from_slice(&w_idx).unwrap();
    let d_qmqa = DevBuf::from_slice(&q_mqa).unwrap();
    let d_scores_fp8 = DevBuf::<f32>::alloc(tc * s_total).unwrap();
    let d_scores_f32 = DevBuf::<f32>::alloc(tc * s_total).unwrap();
    let d_topk_fp8 = DevBuf::<i32>::alloc(tc * topk).unwrap();
    let d_topk_f32 = DevBuf::<i32>::alloc(tc * topk).unwrap();
    let d_out_fp8 = DevBuf::<f32>::alloc(tc * n_heads * head_dim).unwrap();
    let d_out_f32 = DevBuf::<f32>::alloc(tc * n_heads * head_dim).unwrap();
    let d_partial = DevBuf::<f32>::alloc(mqa_partial_floats(tc, n_heads, head_dim)).unwrap();

    let w_scale = 1.0 / ((h_idx * d_idx) as f32).sqrt();
    k.dsa_idx_scores_paged_f32(
        d_qidx.as_u64(), d_widx.as_u64(), d_ikf_tbl.as_u64(), d_scores_f32.as_u64(),
        tc as i32, s_total as i32, s_prev as i32, h_idx as i32, d_idx as i32, w_scale, &st,
    ).unwrap();
    k.dsa_topk_select(d_scores_f32.as_u64(), d_topk_f32.as_u64(), tc as i32, s_total as i32, s_prev as i32, topk as i32, &st).unwrap();
    k.sparse_mqa_attn_paged_f32(
        d_qmqa.as_u64(), &kv_f32, d_topk_f32.as_u64(), d_out_f32.as_u64(), d_partial.as_u64(),
        tc as i32, s_prev as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st,
    ).unwrap();

    let d_out_fp8_same_topk = DevBuf::<f32>::alloc(tc * n_heads * head_dim).unwrap();
    k.qdq_fp8_128_inplace(d_qidx.as_u64(), (tc * h_idx) as i32, d_idx as i32, &st).unwrap();
    k.dsa_idx_scores_paged_fp8(
        d_qidx.as_u64(), d_widx.as_u64(), d_ikq_tbl.as_u64(), d_iks_tbl.as_u64(), d_scores_fp8.as_u64(),
        tc as i32, s_total as i32, s_prev as i32, h_idx as i32, d_idx as i32, w_scale, &st,
    ).unwrap();
    k.dsa_topk_select(d_scores_fp8.as_u64(), d_topk_fp8.as_u64(), tc as i32, s_total as i32, s_prev as i32, topk as i32, &st).unwrap();
    k.sparse_mqa_attn_paged_fp8(
        d_qmqa.as_u64(), &kv_fp8, d_topk_fp8.as_u64(), d_out_fp8.as_u64(), d_partial.as_u64(),
        tc as i32, s_prev as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st,
    ).unwrap();
    k.sparse_mqa_attn_paged_fp8(
        d_qmqa.as_u64(), &kv_fp8, d_topk_f32.as_u64(), d_out_fp8_same_topk.as_u64(), d_partial.as_u64(),
        tc as i32, s_prev as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st,
    ).unwrap();
    st.synchronize().unwrap();

    // Verify F32 scores and topk against scalar
    let mut h_scores_f32 = vec![0.0f32; tc * s_total];
    let mut h_scores_fp8 = vec![0.0f32; tc * s_total];
    let mut h_topk_f32 = vec![0i32; tc * topk];
    let mut h_topk_fp8 = vec![0i32; tc * topk];
    let mut h_out_f32 = vec![0.0f32; tc * n_heads * head_dim];
    let mut h_out_fp8 = vec![0.0f32; tc * n_heads * head_dim];
    let mut h_out_fp8_same = vec![0.0f32; tc * n_heads * head_dim];
    d_scores_f32.copy_to_host(&mut h_scores_f32).unwrap();
    d_scores_fp8.copy_to_host(&mut h_scores_fp8).unwrap();
    d_topk_f32.copy_to_host(&mut h_topk_f32).unwrap();
    d_topk_fp8.copy_to_host(&mut h_topk_fp8).unwrap();
    d_out_f32.copy_to_host(&mut h_out_f32).unwrap();
    d_out_fp8.copy_to_host(&mut h_out_fp8).unwrap();
    d_out_fp8_same_topk.copy_to_host(&mut h_out_fp8_same).unwrap();

    let mut scalar_scores = vec![0.0f32; tc * s_total];
    for t in 0..tc {
        let qpos = s_prev + t;
        for s in 0..s_total {
            if s > qpos {
                scalar_scores[t * s_total + s] = f32::NEG_INFINITY;
            } else {
                let mut tot = 0.0f32;
                for h in 0..h_idx {
                    let mut dot = 0.0f32;
                    for d in 0..d_idx {
                        dot += q_idx[(t * h_idx + h) * d_idx + d] * all_ik[s * d_idx + d];
                    }
                    if dot > 0.0 {
                        tot += w_idx[t * h_idx + h] * dot;
                    }
                }
                scalar_scores[t * s_total + s] = tot * w_scale;
            }
        }
    }
    for t in 0..tc {
        let valid = s_prev + t + 1;
        let sl_ref = &scalar_scores[t * s_total..t * s_total + valid];
        let sl_gpu = &h_scores_f32[t * s_total..t * s_total + valid];
        assert!(max_abs_diff(sl_ref, sl_gpu) < 1e-4);
        assert!(cosine_sim(sl_ref, &h_scores_fp8[t * s_total..t * s_total + valid]) > 0.995);

        // Verify topk_f32 contains exact top-2048 indices (threshold check + uniqueness)
        let mut sorted = sl_gpu.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[topk - 1];
        let mut seen = std::collections::HashSet::new();
        for &idx in &h_topk_f32[t * topk..(t + 1) * topk] {
            assert!(idx >= 0 && (idx as usize) < valid);
            assert!(seen.insert(idx), "duplicate topk idx {idx}");
            assert!(sl_gpu[idx as usize] >= kth - 1e-6);
        }
    }

    // Verify F32 MQA output vs scalar using exact GPU topk_f32 indices, and FP8 MQA vs F32 MQA!
    let mut scalar_mqa = vec![0.0f32; tc * n_heads * head_dim];
    let q_scale = 1.0 / (head_dim as f32).sqrt();
    for t in 0..tc {
        let idxs = &h_topk_f32[t * topk..(t + 1) * topk];
        for h in 0..n_heads {
            let qp = &q_mqa[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            let mut logits = Vec::with_capacity(topk);
            let mut mx = f32::NEG_INFINITY;
            for &s_i in idxs {
                let s = s_i as usize;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qp[d] * q_scale * all_k[s * kv_dim + d];
                }
                mx = mx.max(dot);
                logits.push((s, dot));
            }
            let mut lsum = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            for (s, dot) in logits {
                let w = (dot - mx).exp();
                lsum += w;
                for d in 0..head_dim {
                    acc[d] += w * all_v[s * kv_dim + d];
                }
            }
            for d in 0..head_dim {
                scalar_mqa[(t * n_heads + h) * head_dim + d] = acc[d] / lsum;
            }
        }
    }
    // Verify exact scalar FP8-dequant MQA vs sparse_mqa_attn_paged_fp8 using exact GPU FP8 pages & h_topk_fp8!
    let e4m3_to_f32 = |b: u8| -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0xF;
        let mant = b & 0x7;
        if exp == 0 {
            sign * (mant as f32) * 2.0f32.powi(-9)
        } else {
            sign * (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi(exp as i32 - 7)
        }
    };
    let mut h_kq = vec![vec![0u8; KV_PAGE_SIZE * kv_dim]; n_pages];
    let mut h_ks = vec![vec![0.0f32; KV_PAGE_SIZE * kv_ng]; n_pages];
    let mut h_vq = vec![vec![0u8; KV_PAGE_SIZE * kv_dim]; n_pages];
    let mut h_vs = vec![vec![0.0f32; KV_PAGE_SIZE * kv_ng]; n_pages];
    for p in 0..n_pages {
        k_q_pages[p].copy_to_host(&mut h_kq[p]).unwrap();
        k_s_pages[p].copy_to_host(&mut h_ks[p]).unwrap();
        v_q_pages[p].copy_to_host(&mut h_vq[p]).unwrap();
        v_s_pages[p].copy_to_host(&mut h_vs[p]).unwrap();
    }
    let mut scalar_mqa_fp8 = vec![0.0f32; tc * n_heads * head_dim];
    for t in 0..tc {
        let idxs = &h_topk_fp8[t * topk..(t + 1) * topk];
        for h in 0..n_heads {
            let qp = &q_mqa[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            let mut logits = Vec::with_capacity(topk);
            let mut mx = f32::NEG_INFINITY;
            for &s_i in idxs {
                let s = s_i as usize;
                let pg = s >> KV_PAGE_SHIFT;
                let off = s & KV_PAGE_MASK;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let kv = e4m3_to_f32(h_kq[pg][off * kv_dim + d]) * h_ks[pg][off * kv_ng + (d >> 7)];
                    dot += qp[d] * q_scale * kv;
                }
                mx = mx.max(dot);
                logits.push((pg, off, dot));
            }
            let mut lsum = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            for (pg, off, dot) in logits {
                let w = (dot - mx).exp();
                lsum += w;
                for d in 0..head_dim {
                    let vv = e4m3_to_f32(h_vq[pg][off * kv_dim + d]) * h_vs[pg][off * kv_ng + (d >> 7)];
                    acc[d] += w * vv;
                }
            }
            for d in 0..head_dim {
                scalar_mqa_fp8[(t * n_heads + h) * head_dim + d] = acc[d] / lsum;
            }
        }
    }

    assert!(max_abs_diff(&scalar_mqa, &h_out_f32) < 1e-4, "max mqa f32 diff {}", max_abs_diff(&scalar_mqa, &h_out_f32));
    assert!(max_abs_diff(&scalar_mqa_fp8, &h_out_fp8) < 1e-4, "max mqa fp8 diff {}", max_abs_diff(&scalar_mqa_fp8, &h_out_fp8));
    let cos_same = cosine_sim(&h_out_f32, &h_out_fp8_same);
    let cos_e2e = cosine_sim(&h_out_f32, &h_out_fp8);
    assert!(cos_same > 0.995, "fp8 vs f32 mqa (same topk) cos {cos_same}");
    assert!(cos_e2e > 0.985, "fp8 vs f32 mqa (e2e fp8 idxk) cos {cos_e2e}");
}

#[test]
fn test_grouped_moe_tc1_tc5_tc16_and_w32_repack_bitexact() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9999_4444_aaaa_bbbb);

    let e_cnt = 12usize;
    let gpu_experts = 8usize; // experts 0..7 GPU-resident, 8..11 CPU
    let topk = 4usize;
    let latent = 256usize;
    let inter = 256usize;
    let clamp_scale = 16.0f32;

    for &fmt in &[WeightFmt::S2K, WeightFmt::S3K, WeightFmt::S8K] {
        let sb = fmt.sk_superblock_bytes();
        let w1_bytes = inter * (latent / 256) * sb;
        let w2_bytes = latent * (inter / 256) * sb;
        let exp_bytes = (w1_bytes + w2_bytes + 63) & !63;

        let mut arena_native = vec![0u8; gpu_experts * exp_bytes];
        let mut arena_w32 = vec![0u8; gpu_experts * exp_bytes];
        let mut descs_native = vec![GpuExpertDescDev::default(); e_cnt];
        let mut descs_w32 = vec![GpuExpertDescDev::default(); e_cnt];
        let mut w1_f32_all = Vec::new();
        let mut w2_f32_all = Vec::new();

        for e in 0..e_cnt {
            descs_native[e].code = fmt as i32 as u8;
            descs_w32[e].code = fmt as i32 as u8;
            let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);

            let mut w1_f = vec![0.0f32; inter * latent];
            for r in 0..inter {
                let rb = (latent / 256) * sb;
                w1_f[r * latent..(r + 1) * latent].copy_from_slice(&decode_sk_row_scalar(fmt, &w1[r * rb..(r + 1) * rb], latent));
            }
            let mut w2_f = vec![0.0f32; latent * inter];
            for r in 0..latent {
                let rb = (inter / 256) * sb;
                w2_f[r * inter..(r + 1) * inter].copy_from_slice(&decode_sk_row_scalar(fmt, &w2[r * rb..(r + 1) * rb], inter));
            }
            w1_f32_all.push(w1_f);
            w2_f32_all.push(w2_f);

            if e < gpu_experts {
                let off = e * exp_bytes;
                arena_native[off..off + w1_bytes].copy_from_slice(&w1);
                arena_native[off + w1_bytes..off + w1_bytes + w2_bytes].copy_from_slice(&w2);
                arena_w32[off..off + w1_bytes + w2_bytes].copy_from_slice(&arena_native[off..off + w1_bytes + w2_bytes]);
                let repacked = repack_sk_expert_w32(
                    fmt,
                    &mut arena_w32[off..off + exp_bytes],
                    0,
                    w1_bytes,
                    latent,
                    inter,
                );
                if matches!(fmt, WeightFmt::S2K | WeightFmt::S3K) {
                    assert!(repacked);
                }

                descs_native[e].w1_off = off as u64;
                descs_native[e].w2_off = (off + w1_bytes) as u64;
                descs_native[e].resident = 1;
                descs_native[e].layout_flags = 0;

                descs_w32[e] = descs_native[e];
                descs_w32[e].layout_flags = if repacked { 1 } else { 0 };
            }
        }

        let d_arena_nat = DevBuf::from_slice(&arena_native).unwrap();
        let d_arena_w32 = DevBuf::from_slice(&arena_w32).unwrap();
        let d_descs_nat = DevBuf::from_slice(&descs_native).unwrap();
        let d_descs_w32 = DevBuf::from_slice(&descs_w32).unwrap();

        let max_tc = 16usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot_grps = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wmma_tiles = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(),
            tok_ids: d_tok_ids.as_u64(),
            pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot_grps.as_u64(),
            wmma_tiles: d_wmma_tiles.as_u64(),
            counts: d_counts.as_u64(),
            cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch {
                q0: d_zq0.as_u64(),
                q1: d_zq1.as_u64(),
                d0: d_zd0.as_u64(),
                d1: d_zd1.as_u64(),
                cap_elems: max_tc * latent,
            },
            h_q8: SkQ8ActScratch {
                q0: d_hq0.as_u64(),
                q1: d_hq1.as_u64(),
                d0: d_hd0.as_u64(),
                d1: d_hd1.as_u64(),
                cap_elems: max_p * inter,
            },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };

        for &tc in &[1usize, 3, 5, 16] {
            let p = tc * topk;
            // Construct overlapping topk_idx so experts 0, 1 get >= 5 hits at Tc=16 and 2..5 hits at Tc=3..5!
            let mut topk_idx = vec![0i32; p];
            let mut topk_w = vec![0.0f32; p];
            for t in 0..tc {
                topk_idx[t * topk + 0] = 0; // always hit by every token!
                topk_idx[t * topk + 1] = 1; // always hit by every token!
                topk_idx[t * topk + 2] = (2 + (t % 3)) as i32; // mixed GPU hits
                topk_idx[t * topk + 3] = (8 + (t % 4)) as i32; // CPU resident (ignored by GPU)
                for ki in 0..topk {
                    topk_w[t * topk + ki] = 0.25;
                }
            }
            let z_rot: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-1.5, 1.5)).collect();

            let d_tidx = DevBuf::from_slice(&topk_idx).unwrap();
            let d_tw = DevBuf::from_slice(&topk_w).unwrap();
            let d_z = DevBuf::from_slice(&z_rot).unwrap();
            let d_out_nat = DevBuf::<f32>::alloc(tc * latent).unwrap();
            let d_out_w32 = DevBuf::<f32>::alloc(tc * latent).unwrap();

            // Scalar reference
            let mut ref_out = vec![0.0f32; tc * latent];
            for t in 0..tc {
                for ki in 0..topk {
                    let e = topk_idx[t * topk + ki] as usize;
                    if e >= gpu_experts {
                        continue;
                    }
                    let mut h = vec![0.0f32; inter];
                    for r in 0..inter {
                        let dot: f32 = (0..latent).map(|c| w1_f32_all[e][r * latent + c] * z_rot[t * latent + c]).sum();
                        h[r] = clamped_relu2_f32(dot, clamp_scale);
                    }
                    fwht64_scalar(&mut h);
                    for r in 0..latent {
                        let dot: f32 = (0..inter).map(|c| w2_f32_all[e][r * inter + c] * h[c]).sum();
                        ref_out[t * latent + r] += topk_w[t * topk + ki] * dot;
                    }
                }
            }

            for &two_term in &[false, true] {
                k.gpu_moe_grouped(
                    fmt, d_arena_nat.as_u64(), d_descs_nat.as_u64(),
                    d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                    &bufs, d_out_nat.as_u64(),
                    tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32,
                    clamp_scale, true, two_term, true, false, false, &st,
                ).unwrap();
                st.synchronize().unwrap();

                let mut h_nat = vec![0.0f32; tc * latent];
                d_out_nat.copy_to_host(&mut h_nat).unwrap();
                let cos = cosine_sim(&ref_out, &h_nat);
                assert!(cos > 0.999, "MoE parity failed fmt={fmt:?} tc={tc} two_term={two_term} cos={cos}");

                if matches!(fmt, WeightFmt::S2K | WeightFmt::S3K) {
                    k.gpu_moe_grouped(
                        fmt, d_arena_w32.as_u64(), d_descs_w32.as_u64(),
                        d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &bufs, d_out_w32.as_u64(),
                        tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32,
                        clamp_scale, true, two_term, false, true, false, &st,
                    ).unwrap();
                    st.synchronize().unwrap();
                    let mut h_w32_sdot = vec![0.0f32; tc * latent];
                    d_out_w32.copy_to_host(&mut h_w32_sdot).unwrap();

                    k.gpu_moe_grouped(
                        fmt, d_arena_w32.as_u64(), d_descs_w32.as_u64(),
                        d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                        &bufs, d_out_w32.as_u64(),
                        tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32,
                        clamp_scale, true, two_term, true, true, false, &st,
                    ).unwrap();
                    st.synchronize().unwrap();
                    let mut h_w32 = vec![0.0f32; tc * latent];
                    d_out_w32.copy_to_host(&mut h_w32).unwrap();
                    let diff_w32_nat_sdot = max_abs_diff(&h_nat, &h_w32_sdot);
                    if tc < 8 {
                        assert!(
                            diff_w32_nat_sdot < 1e-4,
                            "W32 SDOT vs Native mismatch fmt={fmt:?} tc={tc} two_term={two_term} diff={diff_w32_nat_sdot}"
                        );
                    }
                    let diff_w32_sdot = max_abs_diff(&h_w32_sdot, &h_w32);
                    let cos_w32 = cosine_sim(&ref_out, &h_w32);
                    assert!(cos_w32 > 0.999, "W32 MoE parity failed fmt={fmt:?} tc={tc} two_term={two_term} cos={cos_w32}");
                    let tol = if two_term { 5e-3 } else { 5e-2 };
                    let cos_nat = cosine_sim(&h_nat, &h_w32);
                    let cos_min = if two_term { 0.999999 } else { 0.9999 };
                    assert!(cos_nat > cos_min && diff_w32_sdot < tol, "W32 vs Native/SDOT mismatch fmt={fmt:?} tc={tc} two_term={two_term} diff_w32_sdot={diff_w32_sdot} cos_nat={cos_nat}");
                }
            }
        }
    }

    // Also verify MXFP4 grouped MoE (both Tc<=5 and Tc=16)
    let w1_nblk = latent / 32;
    let w2_nblk = inter / 32;
    let w1_qbytes = inter * (latent / 2);
    let w1_sbytes = inter * w1_nblk;
    let w2_qbytes = latent * (inter / 2);
    let w2_sbytes = latent * w2_nblk;
    let mx_exp_bytes = (w1_qbytes + w1_sbytes + w2_qbytes + w2_sbytes + 63) & !63;
    let mut mx_arena = vec![0u8; gpu_experts * mx_exp_bytes];
    let mut mx_descs = vec![GpuExpertDescDev::default(); e_cnt];
    let mut mx_w1_f32 = Vec::new();
    let mut mx_w2_f32 = Vec::new();

    for e in 0..e_cnt {
        mx_descs[e].code = WeightFmt::Mxfp4 as i32 as u8;
        let mut w1q = vec![0u8; w1_qbytes];
        let mut w1s = vec![0u8; w1_sbytes];
        let mut w2q = vec![0u8; w2_qbytes];
        let mut w2s = vec![0u8; w2_sbytes];
        for b in &mut w1q { *b = (rng.next_u64() & 0xFF) as u8; }
        for b in &mut w1s { *b = (124 + (rng.next_u64() % 5)) as u8; }
        for b in &mut w2q { *b = (rng.next_u64() & 0xFF) as u8; }
        for b in &mut w2s { *b = (124 + (rng.next_u64() % 5)) as u8; }

        let mut dec1 = vec![0.0f32; inter * latent];
        for r in 0..inter {
            for b in 0..w1_nblk {
                let sc = f32::from_bits((w1s[r * w1_nblk + b] as u32) << 23);
                for j in 0..16 {
                    let by = w1q[r * (latent / 2) + b * 16 + j];
                    dec1[r * latent + b * 32 + 2 * j] = E2M1_LUT[(by & 0xF) as usize] * sc;
                    dec1[r * latent + b * 32 + 2 * j + 1] = E2M1_LUT[((by >> 4) & 0xF) as usize] * sc;
                }
            }
        }
        let mut dec2 = vec![0.0f32; latent * inter];
        for r in 0..latent {
            for b in 0..w2_nblk {
                let sc = f32::from_bits((w2s[r * w2_nblk + b] as u32) << 23);
                for j in 0..16 {
                    let by = w2q[r * (inter / 2) + b * 16 + j];
                    dec2[r * inter + b * 32 + 2 * j] = E2M1_LUT[(by & 0xF) as usize] * sc;
                    dec2[r * inter + b * 32 + 2 * j + 1] = E2M1_LUT[((by >> 4) & 0xF) as usize] * sc;
                }
            }
        }
        mx_w1_f32.push(dec1);
        mx_w2_f32.push(dec2);

        if e < gpu_experts {
            let off = e * mx_exp_bytes;
            mx_arena[off..off + w1_qbytes].copy_from_slice(&w1q);
            mx_arena[off + w1_qbytes..off + w1_qbytes + w1_sbytes].copy_from_slice(&w1s);
            mx_arena[off + w1_qbytes + w1_sbytes..off + w1_qbytes + w1_sbytes + w2_qbytes].copy_from_slice(&w2q);
            mx_arena[off + w1_qbytes + w1_sbytes + w2_qbytes..off + w1_qbytes + w1_sbytes + w2_qbytes + w2_sbytes]
                .copy_from_slice(&w2s);
            mx_descs[e].w1_off = off as u64;
            mx_descs[e].w1_scale_off = (off + w1_qbytes) as u64;
            mx_descs[e].w2_off = (off + w1_qbytes + w1_sbytes) as u64;
            mx_descs[e].w2_scale_off = (off + w1_qbytes + w1_sbytes + w2_qbytes) as u64;
            mx_descs[e].resident = 1;
        }
    }

    let d_mx_arena = DevBuf::from_slice(&mx_arena).unwrap();
    let d_mx_descs = DevBuf::from_slice(&mx_descs).unwrap();
    let max_tc = 16usize;
    let max_p = max_tc * topk;
    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
    let d_sdot_grps = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wmma_tiles = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_hp = DevBuf::<f32>::alloc(max_p * inter).unwrap();
    let dummy = SkQ8ActScratch { q0: 0, q1: 0, d0: 0, d1: 0, cap_elems: 0 };
    let mx_bufs = GroupedMoeBuffers {
        groups: d_groups.as_u64(),
        tok_ids: d_tok_ids.as_u64(),
        pair_w: d_pair_w.as_u64(),
        sdot_grps: d_sdot_grps.as_u64(),
        wmma_tiles: d_wmma_tiles.as_u64(),
        counts: d_counts.as_u64(),
        cpu_cnt_opt: 0,
        z_q8: dummy,
        h_q8: dummy,
        orig_pair_ids: 0,
        y_pairs: 0,
        h_pairs_f32: d_hp.as_u64(),
    };
    for &tc in &[3usize, 16usize] {
        let p = tc * topk;
        let mut topk_idx = vec![0i32; p];
        let mut topk_w = vec![0.0f32; p];
        for t in 0..tc {
            topk_idx[t * topk + 0] = 0;
            topk_idx[t * topk + 1] = 1;
            topk_idx[t * topk + 2] = (2 + (t % 3)) as i32;
            topk_idx[t * topk + 3] = (8 + (t % 4)) as i32;
            for ki in 0..topk { topk_w[t * topk + ki] = 0.25; }
        }
        let z_rot: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_tidx = DevBuf::from_slice(&topk_idx).unwrap();
        let d_tw = DevBuf::from_slice(&topk_w).unwrap();
        let d_z = DevBuf::from_slice(&z_rot).unwrap();
        let d_out = DevBuf::<f32>::alloc(tc * latent).unwrap();
        k.gpu_moe_grouped(
            WeightFmt::Mxfp4, d_mx_arena.as_u64(), d_mx_descs.as_u64(),
            d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
            &mx_bufs, d_out.as_u64(),
            tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32,
            clamp_scale, false, false, false, false, false, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_out = vec![0.0f32; tc * latent];
        d_out.copy_to_host(&mut h_out).unwrap();
        let mut ref_out = vec![0.0f32; tc * latent];
        for t in 0..tc {
            for ki in 0..topk {
                let e = topk_idx[t * topk + ki] as usize;
                if e >= gpu_experts { continue; }
                let mut h = vec![0.0f32; inter];
                for r in 0..inter {
                    let dot: f32 = (0..latent).map(|c| mx_w1_f32[e][r * latent + c] * z_rot[t * latent + c]).sum();
                    h[r] = clamped_relu2_f32(dot, clamp_scale);
                }
                for r in 0..latent {
                    let dot: f32 = (0..inter).map(|c| mx_w2_f32[e][r * inter + c] * h[c]).sum();
                    ref_out[t * latent + r] += topk_w[t * topk + ki] * dot;
                }
            }
        }
        let mxd = max_abs_diff(&ref_out, &h_out);
        let cos = cosine_sim(&ref_out, &h_out);
        assert!(cos > 0.999999 && mxd < 5e-3, "MXFP4 grouped MoE cos={cos} diff={mxd}");
    }
}

#[test]
fn test_doorbell_autonomous_wait_add_shortlist_and_mapped_embed() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0xabcd_ef01_2345_6789);

    // 1. Test write_moe_doorbell at Tc = 16 + moe_route_topk
    let tc_db = 16usize;
    let e_cnt = 32usize;
    let topk = 4usize;
    let latent = 256usize;
    let n_pairs = tc_db * topk;
    let n_z = tc_db * latent;
    let gate_logits: Vec<f32> = (0..tc_db * e_cnt).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let biases: Vec<f32> = (0..e_cnt).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let z_rot: Vec<f32> = (0..n_z).map(|_| rng.next_f32(-1.0, 1.0)).collect();

    let d_glog = DevBuf::from_slice(&gate_logits).unwrap();
    let d_bias = DevBuf::from_slice(&biases).unwrap();
    let d_tidx = DevBuf::<i32>::alloc(n_pairs).unwrap();
    let d_tw = DevBuf::<f32>::alloc(n_pairs).unwrap();
    let d_z = DevBuf::from_slice(&z_rot).unwrap();

    let mapped_payload = PinnedMappedBuf::<u32>::alloc_mapped(2 * n_pairs + n_z).unwrap();
    let mapped_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();

    k.moe_route_topk(
        d_glog.as_u64(), d_bias.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
        tc_db as i32, e_cnt as i32, topk as i32, true, 3.16, &st,
    ).unwrap();
    k.write_moe_doorbell(
        d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
        mapped_payload.dev_ptr(), mapped_seq.dev_ptr(),
        n_pairs as i32, n_z as i32, 42, &st,
    ).unwrap();
    st.synchronize().unwrap();
    assert_eq!(mapped_seq.as_slice()[0], 42);
    let mut h_idx = vec![0i32; n_pairs];
    d_tidx.copy_to_host(&mut h_idx).unwrap();
    for i in 0..n_pairs {
        assert_eq!(mapped_payload.as_slice()[i] as i32, h_idx[i]);
    }
    for i in 0..n_z {
        assert_eq!(f32::from_bits(mapped_payload.as_slice()[2 * n_pairs + i]), z_rot[i]);
    }

    // 2. Test autonomous wait_add_mapped_cpu_moe across 32-slot ring wrap-around (seq = 1..35)
    let slots = 32usize;
    let mut mapped_cpu_z = PinnedMappedBuf::<f32>::alloc_mapped(slots * n_z).unwrap();
    let mapped_cpu_done = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    let mut d_z_gpu = DevBuf::<f32>::alloc(n_z).unwrap();
    let d_timed_out = DevBuf::<i32>::alloc_zeroed(1).unwrap();

    let gpu_consumed = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let gpu_consumed_bg = gpu_consumed.clone();
    let done_ptr = mapped_cpu_done.host_ptr() as usize;
    let z_ptr = mapped_cpu_z.host_mut_ptr() as usize;
    let handle = std::thread::spawn(move || {
        use std::sync::atomic::{fence, AtomicU64, Ordering};
        let seq_atom = unsafe { &*(done_ptr as *const AtomicU64) };
        let z_all = unsafe { std::slice::from_raw_parts_mut(z_ptr as *mut f32, slots * n_z) };
        for seq in 1u64..=35 {
            // Wait if reusing a ring slot before GPU consumed the previous occupant
            while seq > slots as u64 && gpu_consumed_bg.load(Ordering::Acquire) < seq - (slots as u64) {
                std::hint::spin_loop();
            }
            if seq == 1 || seq == 35 {
                // Sleep briefly BEFORE publishing so GPU stream actually spins in wait_add_mapped_cpu_moe!
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            let slot = (seq as usize) & (slots - 1);
            let z_slice = &mut z_all[slot * n_z..(slot + 1) * n_z];
            for (i, v) in z_slice.iter_mut().enumerate() {
                *v = (seq as f32) * 0.5 + (i as f32) * 0.001;
            }
            fence(Ordering::Release);
            seq_atom.store(seq, Ordering::Release);
        }
    });

    for seq in 1u64..=35 {
        let gpu_init: Vec<f32> = (0..n_z).map(|i| (i as f32) * 0.01).collect();
        d_z_gpu.copy_from_host(&gpu_init).unwrap();
        let slot = (seq as usize) & (slots - 1);
        let slot_dev_ptr = mapped_cpu_z.dev_ptr() + (slot * n_z * 4) as u64;
        k.wait_add_mapped_cpu_moe(
            d_z_gpu.as_u64(),
            slot_dev_ptr,
            mapped_cpu_done.dev_ptr(),
            seq,
            n_z as i32,
            200_000_000,
            d_timed_out.as_u64(),
            &st,
        ).unwrap();
        st.synchronize().unwrap();
        gpu_consumed.store(seq, std::sync::atomic::Ordering::Release);
        if seq == 1 || seq == 33 || seq == 35 {
            let mut h_out = vec![0.0f32; n_z];
            d_z_gpu.copy_to_host(&mut h_out).unwrap();
            for i in 0..n_z {
                let expected = (i as f32) * 0.01 + (seq as f32) * 0.5 + (i as f32) * 0.001;
                assert!((h_out[i] - expected).abs() < 1e-4, "seq={seq} i={i}: {} vs {expected}", h_out[i]);
            }
        }
    }
    handle.join().unwrap();
    let mut h_to = [0i32; 1];
    d_timed_out.copy_to_host(&mut h_to).unwrap();
    assert_eq!(h_to[0], 0);

    // 3. Test logits_shortlist_top256 vs logits_full_top256 (S8_K)
    let vocab = 1024usize;
    let dim = 256usize;
    let shortlist_n = 512usize;
    let extra_ids = vec![700i32, 950i32, 1020i32];
    let n_extra = extra_ids.len();

    let mut w_out = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
    // Boost row 950 (outside shortlist, inside extra_ids!) and row 10 (inside shortlist) so they become top-1 and top-2!
    let sb = WeightFmt::S8K.sk_superblock_bytes();
    for (row, val) in [(950usize, 120i8), (10usize, 90i8)] {
        let blk = &mut w_out[row * sb..(row + 1) * sb];
        let d = f32_to_f16_bits(1.0);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..6].copy_from_slice(&[255, 255, 255, 255]);
        blk[6..262].fill(val as u8);
    }
    let h_vec = vec![0.5f32; dim];

    let d_wout = DevBuf::from_slice(&w_out).unwrap();
    let d_h = DevBuf::from_slice(&h_vec).unwrap();
    let d_extra = DevBuf::from_slice(&extra_ids).unwrap();
    let d_logits = DevBuf::<f32>::alloc(vocab).unwrap();
    let d_stage1 = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_full_top = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_short_top = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_short_vals = DevBuf::<f32>::alloc(shortlist_n + n_extra).unwrap();
    let d_short_ids = DevBuf::<i32>::alloc(shortlist_n + n_extra).unwrap();
    let d_best = DevBuf::<i32>::alloc(1).unwrap();
    let d_margin = DevBuf::<f32>::alloc(1).unwrap();
    let d_q0 = DevBuf::<i8>::alloc(dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(dim / 64).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(dim / 64).unwrap();
    let q8 = SkQ8ActScratch {
        q0: d_q0.as_u64(),
        q1: d_q1.as_u64(),
        d0: d_d0.as_u64(),
        d1: d_d1.as_u64(),
        cap_elems: dim,
    };

    k.linear_sk(WeightFmt::S8K, d_wout.as_u64(), vocab as i32, dim as i32, d_h.as_u64(), Some(&q8), d_logits.as_u64(), 1, true, false, &st).unwrap();
    k.logits_full_top256(d_logits.as_u64(), d_stage1.as_u64(), d_full_top.as_u64(), 0, 0, vocab as i32, 1, &st).unwrap();
    k.logits_shortlist_top256(
        WeightFmt::S8K, d_wout.as_u64(), vocab as i32, dim as i32, shortlist_n as i32,
        d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8, false, true,
        d_short_vals.as_u64(), d_short_ids.as_u64(), d_stage1.as_u64(),
        d_short_top.as_u64(), d_best.as_u64(), d_margin.as_u64(), &st,
    ).unwrap();
    st.synchronize().unwrap();

    let mut full_top = vec![LogitCand::default(); 256];
    let mut short_top = vec![LogitCand::default(); 256];
    let mut best_id = [0i32; 1];
    let mut margin = [0.0f32; 1];
    d_full_top.copy_to_host(&mut full_top).unwrap();
    d_short_top.copy_to_host(&mut short_top).unwrap();
    d_best.copy_to_host(&mut best_id).unwrap();
    d_margin.copy_to_host(&mut margin).unwrap();

    assert_eq!(full_top[0].idx, 950);
    assert_eq!(short_top[0].idx, 950);
    assert_eq!(best_id[0], 950);
    assert_eq!(full_top[1].idx, 10);
    assert_eq!(short_top[1].idx, 10);
    assert!((full_top[0].val - short_top[0].val).abs() < 1e-4);
    assert!((margin[0] - (short_top[0].val - short_top[1].val)).abs() < 1e-5);

    // 4. Test mapped tok_embeddings gather via hipHostRegisterMapped + assemble_verify_ids
    let host_emb_vec = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
    let host_emb = PageAlignedBytes::from_slice(&host_emb_vec);
    // Keep page-aligned buffer alive while RegisteredMappedHost is live (no 4KB page sharing with heap Vecs)
    let reg = unsafe { RegisteredMappedHost::register(host_emb.as_ptr(), host_emb.len) }.unwrap();
    let d_drafts = DevBuf::from_slice(&[950i32, 10i32, 42i32]).unwrap();
    let d_verify_ids = DevBuf::<i32>::alloc(4).unwrap();
    let d_emb_out = DevBuf::<f32>::alloc(4 * dim).unwrap();

    k.assemble_verify_ids(7, d_drafts.as_u64(), 3, d_verify_ids.as_u64(), &st).unwrap();
    k.embed_gather_mapped(d_verify_ids.as_u64(), 4, reg.dev_ptr(), WeightFmt::S8K, vocab as i32, dim as i32, d_emb_out.as_u64(), &st).unwrap();
    st.synchronize().unwrap();

    let mut h_emb_out = vec![0.0f32; 4 * dim];
    d_emb_out.copy_to_host(&mut h_emb_out).unwrap();
    for (ti, &tok) in [7usize, 950, 10, 42].iter().enumerate() {
        let ref_row = decode_sk_row_scalar(WeightFmt::S8K, &host_emb_vec[tok * sb..(tok + 1) * sb], dim);
        assert!(max_abs_diff(&ref_row, &h_emb_out[ti * dim..(ti + 1) * dim]) < 1e-5);
    }
}

#[test]
fn test_s8k_w32_parity_shortlist_embed_and_tc1_moe() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x2026_1218_cafe_babe);

    // 1. S8_K W32 GEMV (narrow hiocc N=24 + general N=512) & all WMMA variants vs Native S8_K
    for &n_dim in &[24usize, 512] {
        let k_dim = 512usize;
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n_dim, k_dim, &mut rng);
        let mut w_w32 = w_nat.clone();
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n_dim, k_dim));
        let mut w_w32_out = vec![0u8; w_nat.len()];
        assert!(repack_sk_matrix_w32(WeightFmt::S8K, &w_nat, &mut w_w32_out, n_dim, k_dim));
        assert_eq!(w_w32, w_w32_out);

        let d_wnat = DevBuf::from_slice(&w_nat).unwrap();
        let d_ww32 = DevBuf::from_slice(&w_w32).unwrap();

        let max_m = 80usize;
        let ng = k_dim / 64;
        let d_q0 = DevBuf::<i8>::alloc(max_m * k_dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(max_m * k_dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
        let q8 = SkQ8ActScratch {
            q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * k_dim,
        };

        let ms: &[usize] = if n_dim < 64 { &[1, 4, 19] } else { &[1, 2, 4, 5, 8, 19, 40, 80] };
        for &m in ms {
            let x: Vec<f32> = (0..m * k_dim).map(|_| rng.next_f32(-1.2, 1.2)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_yn = DevBuf::<f32>::alloc(m * n_dim).unwrap();
            let d_yw = DevBuf::<f32>::alloc(m * n_dim).unwrap();
            let mut h_yn = vec![0.0f32; m * n_dim];
            let mut h_yw = vec![0.0f32; m * n_dim];

            for &two_term in &[false, true] {
                k.linear_sk(WeightFmt::S8K, d_wnat.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_yn.as_u64(), m as i32, two_term, true, &st).unwrap();
                k.linear_sk_w32(WeightFmt::S8K, d_ww32.as_u64(), n_dim as i32, k_dim as i32, d_x.as_u64(), Some(&q8), d_yw.as_u64(), m as i32, two_term, true, &st).unwrap();
                st.synchronize().unwrap();
                d_yn.copy_to_host(&mut h_yn).unwrap();
                d_yw.copy_to_host(&mut h_yw).unwrap();
                let mxd = max_abs_diff(&h_yn, &h_yw);
                assert!(mxd < 5e-4, "S8K W32 vs Native n={n_dim} m={m} two_term={two_term} diff={mxd}");

                if n_dim == 512 && (m == 1 || m == 4) {
                    for &var in &[0u32, 1] {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n_dim as i32, k_dim as i32, &q8, d_yw.as_u64(), m as i32, two_term, var, &st).unwrap();
                        st.synchronize().unwrap();
                        d_yw.copy_to_host(&mut h_yw).unwrap();
                        assert!(max_abs_diff(&h_yn, &h_yw) < 5e-4);
                    }
                }
                if n_dim == 512 && m >= 40 {
                    for &var in &[2u32, 3, 4] {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n_dim as i32, k_dim as i32, &q8, d_yw.as_u64(), m as i32, two_term, var, &st).unwrap();
                        st.synchronize().unwrap();
                        d_yw.copy_to_host(&mut h_yw).unwrap();
                        assert!(max_abs_diff(&h_yn, &h_yw) < 5e-4, "variant={var} m={m} diff={}", max_abs_diff(&h_yn, &h_yw));
                    }
                }
            }
        }
    }

    // 2. S8_K W32 shortlist & mapped embed_gather parity
    let vocab = 1032usize;
    let dim = 512usize;
    let shortlist_n = 516usize; // Deliberately non-multiple of 8 to test tail path!
    let extra_ids = vec![701i32, 950i32, 1029i32];
    let n_extra = extra_ids.len();
    let mut w_out_nat = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
    let sb = WeightFmt::S8K.sk_superblock_bytes();
    for (row, val) in [(950usize, 115i8), (11usize, 85i8)] {
        let blk = &mut w_out_nat[row * (dim / 256) * sb..(row * (dim / 256) + 1) * sb];
        let d = f32_to_f16_bits(1.0);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..6].copy_from_slice(&[255, 255, 255, 255]);
        blk[6..262].fill(val as u8);
    }
    let mut w_out_w32 = w_out_nat.clone();
    assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_out_w32, vocab, dim));
    let d_wnat = DevBuf::from_slice(&w_out_nat).unwrap();
    let d_ww32 = DevBuf::from_slice(&w_out_w32).unwrap();
    let h_vec: Vec<f32> = (0..dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let d_h = DevBuf::from_slice(&h_vec).unwrap();
    let d_extra = DevBuf::from_slice(&extra_ids).unwrap();
    let d_sv_n = DevBuf::<f32>::alloc(shortlist_n + n_extra).unwrap();
    let d_si_n = DevBuf::<i32>::alloc(shortlist_n + n_extra).unwrap();
    let d_sv_w = DevBuf::<f32>::alloc(shortlist_n + n_extra).unwrap();
    let d_si_w = DevBuf::<i32>::alloc(shortlist_n + n_extra).unwrap();
    let d_st1 = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_top_n = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_top_w = DevBuf::<LogitCand>::alloc(256).unwrap();
    let d_best_w = DevBuf::<i32>::alloc(1).unwrap();
    let d_marg_w = DevBuf::<f32>::alloc(1).unwrap();
    let d_q0 = DevBuf::<i8>::alloc(dim).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(dim).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(dim / 64).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(dim / 64).unwrap();
    let q8s = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: dim };

    for &two_term in &[false, true] {
        k.logits_shortlist_top256(
            WeightFmt::S8K, d_wnat.as_u64(), vocab as i32, dim as i32, shortlist_n as i32,
            d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8s, false, two_term,
            d_sv_n.as_u64(), d_si_n.as_u64(), d_st1.as_u64(), d_top_n.as_u64(), 0, 0, &st,
        ).unwrap();
        k.logits_shortlist_top256_w32(
            WeightFmt::S8K, d_ww32.as_u64(), vocab as i32, dim as i32, shortlist_n as i32,
            d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8s, false, two_term,
            d_sv_w.as_u64(), d_si_w.as_u64(), d_st1.as_u64(), d_top_w.as_u64(), d_best_w.as_u64(), d_marg_w.as_u64(), &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut tn = vec![LogitCand::default(); 256];
        let mut tw = vec![LogitCand::default(); 256];
        d_top_n.copy_to_host(&mut tn).unwrap();
        d_top_w.copy_to_host(&mut tw).unwrap();
        for i in 0..256 {
            assert_eq!(tn[i].idx, tw[i].idx);
            assert!((tn[i].val - tw[i].val).abs() < 1e-4, "shortlist w32 diff {}", (tn[i].val - tw[i].val).abs());
        }
    }

    let host_w_out_w32 = PageAlignedBytes::from_slice(&w_out_w32);
    let reg_w32 = unsafe { RegisteredMappedHost::register(host_w_out_w32.as_ptr(), host_w_out_w32.len) }.unwrap();
    let d_ids = DevBuf::from_slice(&[7i32, 950i32, 1029i32]).unwrap();
    let d_eout = DevBuf::<f32>::alloc(3 * dim).unwrap();
    k.embed_gather_mapped_w32(d_ids.as_u64(), 3, reg_w32.dev_ptr(), WeightFmt::S8K, vocab as i32, dim as i32, d_eout.as_u64(), &st).unwrap();
    st.synchronize().unwrap();
    let mut h_eout = vec![0.0f32; 3 * dim];
    d_eout.copy_to_host(&mut h_eout).unwrap();
    let row_bytes = (dim / 256) * sb;
    for (ti, &tok) in [7usize, 950, 1029].iter().enumerate() {
        let ref_row = decode_sk_row_scalar(WeightFmt::S8K, &w_out_nat[tok * row_bytes..(tok + 1) * row_bytes], dim);
        assert!(max_abs_diff(&ref_row, &h_eout[ti * dim..(ti + 1) * dim]) < 1e-5);
    }

    // 3. wait_add_or_write_mapped_cpu_moe (overwrite=true & false) + Tc=1 z_already_quantized=true/false
    let mut mapped_cpu_z = PinnedMappedBuf::<f32>::alloc_mapped(dim).unwrap();
    let mut mapped_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    mapped_cpu_z.as_mut_slice().iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32) * 0.25);
    mapped_seq.as_mut_slice()[0] = 7;
    let d_zgpu = DevBuf::from_slice(&vec![100.0f32; dim]).unwrap();
    k.wait_add_or_write_mapped_cpu_moe(d_zgpu.as_u64(), mapped_cpu_z.dev_ptr(), mapped_seq.dev_ptr(), 7, dim as i32, true, 10000, 0, &st).unwrap();
    st.synchronize().unwrap();
    let mut h_zgpu = vec![0.0f32; dim];
    d_zgpu.copy_to_host(&mut h_zgpu).unwrap();
    for (i, &v) in h_zgpu.iter().enumerate() {
        assert!((v - (i as f32) * 0.25).abs() < 1e-5);
    }
    k.wait_add_or_write_mapped_cpu_moe(d_zgpu.as_u64(), mapped_cpu_z.dev_ptr(), mapped_seq.dev_ptr(), 7, dim as i32, false, 10000, 0, &st).unwrap();
    st.synchronize().unwrap();
    d_zgpu.copy_to_host(&mut h_zgpu).unwrap();
    for (i, &v) in h_zgpu.iter().enumerate() {
        assert!((v - (i as f32) * 0.50).abs() < 1e-5);
    }

    // 4. Tc=1 S2_K_W32 with z_already_quantized=true vs false AND counts[3]/cpu_cnt parity
    let e_cnt = 6usize;
    let gpu_e = 4usize;
    let topk = 4usize;
    let lat = 256usize;
    let inter = 256usize;
    let sb2 = WeightFmt::S2K.sk_superblock_bytes();
    let w1_b = inter * (lat / 256) * sb2;
    let w2_b = lat * (inter / 256) * sb2;
    let exp_b = (w1_b + w2_b + 63) & !63;
    let mut arena = vec![0u8; gpu_e * exp_b];
    let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
    for e in 0..gpu_e {
        let off = e * exp_b;
        let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, lat, &mut rng);
        let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, lat, inter, &mut rng);
        arena[off..off + w1_b].copy_from_slice(&w1);
        arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
        assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, lat, inter));
        descs[e].code = WeightFmt::S2K as i32 as u8;
        descs[e].w1_off = off as u64;
        descs[e].w2_off = (off + w1_b) as u64;
        descs[e].resident = 1;
        descs[e].layout_flags = 1;
    }
    let d_arena = DevBuf::from_slice(&arena).unwrap();
    let d_descs = DevBuf::from_slice(&descs).unwrap();
    let tidx = vec![4i32, 0, 5, 2]; // slot 0 is CPU (tests k_slot==0 resident==0 zeroing!), 2 GPU hits (0,2), 2 CPU (4,5)
    let tw = vec![0.25f32; topk];
    let z_vec: Vec<f32> = (0..lat).map(|_| rng.next_f32(-0.8, 0.8)).collect();
    let d_tidx = DevBuf::from_slice(&tidx).unwrap();
    let d_tw = DevBuf::from_slice(&tw).unwrap();
    let d_z = DevBuf::from_slice(&z_vec).unwrap();
    let d_out_f32q = DevBuf::<f32>::alloc(lat).unwrap();
    let d_out_preq = DevBuf::<f32>::alloc(lat).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_cpu_cnt = DevBuf::<i32>::alloc(1).unwrap();
    let d_zq0 = DevBuf::<i8>::alloc(lat).unwrap();
    let d_zq1 = DevBuf::<i8>::alloc(lat).unwrap();
    let d_zd0 = DevBuf::<f32>::alloc(lat / 64).unwrap();
    let d_zd1 = DevBuf::<f32>::alloc(lat / 64).unwrap();
    let d_hq0 = DevBuf::<i8>::alloc(topk * inter).unwrap();
    let d_hq1 = DevBuf::<i8>::alloc(topk * inter).unwrap();
    let d_hd0 = DevBuf::<f32>::alloc(topk * (inter / 64)).unwrap();
    let d_hd1 = DevBuf::<f32>::alloc(topk * (inter / 64)).unwrap();
    let d_grp = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_ti = DevBuf::<i32>::alloc(topk).unwrap();
    let d_pw = DevBuf::<f32>::alloc(topk).unwrap();
    let d_sg = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(1).unwrap();
    let bufs = GroupedMoeBuffers {
        groups: d_grp.as_u64(), tok_ids: d_ti.as_u64(), pair_w: d_pw.as_u64(),
        sdot_grps: d_sg.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: d_cpu_cnt.as_u64(),
        z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: lat },
        h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: topk * inter },
        orig_pair_ids: 0,
        y_pairs: 0,
        h_pairs_f32: 0,
    };
    for &two_term in &[false, true] {
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_f32q.as_u64(), 1, e_cnt as i32, gpu_e as i32, topk as i32, lat as i32, inter as i32, 16.0, true, two_term, false, true, false, &st).unwrap();
        k.quant_x_q8_g64(d_z.as_u64(), &bufs.z_q8, 1, lat as i32, two_term, &st).unwrap();
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_preq.as_u64(), 1, e_cnt as i32, gpu_e as i32, topk as i32, lat as i32, inter as i32, 16.0, true, two_term, false, true, true, &st).unwrap();
        st.synchronize().unwrap();
        let mut cnt = [0i32; 4];
        let mut ccpu = [0i32; 1];
        d_counts.copy_to_host(&mut cnt).unwrap();
        d_cpu_cnt.copy_to_host(&mut ccpu).unwrap();
        assert_eq!(cnt[3], 2);
        assert_eq!(ccpu[0], 2);
        let mut h_a = vec![0.0f32; lat];
        let mut h_b = vec![0.0f32; lat];
        d_out_f32q.copy_to_host(&mut h_a).unwrap();
        d_out_preq.copy_to_host(&mut h_b).unwrap();
        assert!(max_abs_diff(&h_a, &h_b) < 1e-5, "Tc=1 f32 vs preq diff {}", max_abs_diff(&h_a, &h_b));
    }
}

#[test]
fn test_grouped_moe_nano_shape_tc16_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x5261_7665_u64);

    // Exact nemochonk-nano dimensions: latent=768, inter=4096, E=512, topk=10, tc=16
    // Peak VRAM stays < 42 MB (allocating 12 GPU experts at ~2.06 MB each, native OR w32 one at a time).
    let e_cnt = 512usize;
    let gpu_experts = 12usize;
    let topk = 10usize;
    let tc = 16usize;
    let p = tc * topk;
    let latent = 768usize;
    let inter = 4096usize;
    let clamp_scale = 16.0f32;

    // Construct routing across tokens 0..15 with mixed counts per GPU expert:
    // Spread the 12 GPU experts across ALL 16 waves (0..511) AND also test build_groups with 209 scattered resident experts!
    // e_gpu_ids = [3, 35, 70, 110, 150, 200, 260, 310, 380, 440, 490, 510]
    // cv =        [1,  2,  3,   4,   5,   7,  13,  16,   0,   0,   0,   0]
    let gpu_ids: [usize; 12] = [3, 35, 70, 110, 150, 200, 260, 310, 380, 440, 490, 510];
    let mut is_gpu_exp = vec![false; e_cnt];
    let mut gpu_slot_of = vec![None; e_cnt];
    for (slot, &eid) in gpu_ids.iter().enumerate() {
        is_gpu_exp[eid] = true;
        gpu_slot_of[eid] = Some(slot);
    }
    let mut hits_per_exp = vec![0usize; gpu_experts];
    let target_cv = [1usize, 2, 3, 4, 5, 7, 13, 16, 0, 0, 0, 0];
    let mut topk_idx = vec![0i32; p];
    let mut topk_w = vec![0.0f32; p];
    for t in 0..tc {
        for ki in 0..topk {
            // pick a CPU expert != any in gpu_ids
            let mut chosen = (((t * 37 + ki * 53) % (e_cnt - 1)) + 1) as usize;
            while is_gpu_exp[chosen] {
                chosen = (chosen + 1) % e_cnt;
            }
            if ki == 0 && t == 0 {
                chosen = e_cnt - 1; // test E-1 (511, wave 15, non-resident)
            }
            for slot in 0..gpu_experts {
                let eid = gpu_ids[slot];
                if hits_per_exp[slot] < target_cv[slot] {
                    let mut dup = false;
                    for prev in 0..ki {
                        if topk_idx[t * topk + prev] == eid as i32 {
                            dup = true;
                            break;
                        }
                    }
                    if !dup {
                        chosen = eid;
                        hits_per_exp[slot] += 1;
                        break;
                    }
                }
            }
            topk_idx[t * topk + ki] = chosen as i32;
            topk_w[t * topk + ki] = rng.next_f32(0.05, 0.35);
        }
    }
    assert_eq!(hits_per_exp, target_cv);

    let fmt = WeightFmt::S2K;
    let sb = fmt.sk_superblock_bytes();
    let w1_b = inter * (latent / 256) * sb;
    let w2_b = latent * (inter / 256) * sb;
    let exp_b = (w1_b + w2_b + 63) & !63;

    let mut arena_nat = vec![0u8; gpu_experts * exp_b];
    let mut w1_mats = Vec::with_capacity(gpu_experts);
    let mut w2_mats = Vec::with_capacity(gpu_experts);
    let mut descs_nat = vec![GpuExpertDescDev::default(); e_cnt];
    for (slot, &eid) in gpu_ids.iter().enumerate() {
        let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
        let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
        let off = slot * exp_b;
        arena_nat[off..off + w1_b].copy_from_slice(&w1);
        arena_nat[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
        descs_nat[eid].code = fmt as i32 as u8;
        descs_nat[eid].w1_off = off as u64;
        descs_nat[eid].w2_off = (off + w1_b) as u64;
        descs_nat[eid].resident = 1;
        descs_nat[eid].layout_flags = 0;
        w1_mats.push(w1);
        w2_mats.push(w2);
    }

    let z_rot: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();

    // Scalar reference (with and without fwht)
    let scalar_moe = |tidx: &[i32], tw: &[f32], slot_of: &[Option<usize>], do_fwht: bool| -> Vec<f32> {
        let mut out = vec![0.0f32; tc * latent];
        for t in 0..tc {
            let xt = &z_rot[t * latent..(t + 1) * latent];
            for ki in 0..topk {
                let eid = tidx[t * topk + ki] as usize;
                let Some(slot) = slot_of[eid] else {
                    continue;
                };
                let pw = tw[t * topk + ki];
                let w1_b_mat = &w1_mats[slot];
                let w2_b_mat = &w2_mats[slot];
                let mut h = vec![0.0f32; inter];
                let row1_b = (latent / 256) * sb;
                for r in 0..inter {
                    let wr = decode_sk_row_scalar(fmt, &w1_b_mat[r * row1_b..(r + 1) * row1_b], latent);
                    let mut s = 0.0f32;
                    for c in 0..latent {
                        s += wr[c] * xt[c];
                    }
                    let cr = if s > 0.0 { (s / clamp_scale).tanh() * clamp_scale } else { 0.0 };
                    h[r] = cr * cr;
                }
                if do_fwht {
                    let inv8 = 1.0f32 / 8.0f32;
                    for g in 0..(inter / 64) {
                        let s = &mut h[g * 64..(g + 1) * 64];
                        let mut len = 1usize;
                        while len < 64 {
                            let mut i = 0;
                            while i < 64 {
                                for j in 0..len {
                                    let a = s[i + j];
                                    let b = s[i + j + len];
                                    s[i + j] = a + b;
                                    s[i + j + len] = a - b;
                                }
                                i += len * 2;
                            }
                            len *= 2;
                        }
                        for v in s.iter_mut() {
                            *v *= inv8;
                        }
                    }
                }
                let row2_b = (inter / 256) * sb;
                for r in 0..latent {
                    let wr = decode_sk_row_scalar(fmt, &w2_b_mat[r * row2_b..(r + 1) * row2_b], inter);
                    let mut s = 0.0f32;
                    for c in 0..inter {
                        s += wr[c] * h[c];
                    }
                    out[t * latent + r] += pw * s;
                }
            }
        }
        out
    };
    let ref_fwht = scalar_moe(&topk_idx, &topk_w, &gpu_slot_of, true);
    let ref_nofwht = scalar_moe(&topk_idx, &topk_w, &gpu_slot_of, false);

    let d_z = DevBuf::from_slice(&z_rot).unwrap();
    let d_tidx = DevBuf::from_slice(&topk_idx).unwrap();
    let d_tw = DevBuf::from_slice(&topk_w).unwrap();
    let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
    let d_tok_ids = DevBuf::<i32>::alloc(p).unwrap();
    let d_pair_w = DevBuf::<f32>::alloc(p).unwrap();
    let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
    let d_wt = DevBuf::<MoeWmmaTile>::alloc(p).unwrap();
    let d_counts = DevBuf::<i32>::alloc(4).unwrap();
    let d_cpu_cnt = DevBuf::<i32>::alloc(1).unwrap();
    let d_zq0 = DevBuf::<i8>::alloc(tc * latent).unwrap();
    let d_zq1 = DevBuf::<i8>::alloc(tc * latent).unwrap();
    let d_zd0 = DevBuf::<f32>::alloc(tc * (latent / 64)).unwrap();
    let d_zd1 = DevBuf::<f32>::alloc(tc * (latent / 64)).unwrap();
    let d_hq0 = DevBuf::<i8>::alloc(p * inter).unwrap();
    let d_hq1 = DevBuf::<i8>::alloc(p * inter).unwrap();
    let d_hd0 = DevBuf::<f32>::alloc(p * (inter / 64)).unwrap();
    let d_hd1 = DevBuf::<f32>::alloc(p * (inter / 64)).unwrap();
    let mut d_out = DevBuf::<f32>::alloc(tc * latent).unwrap();
    let bufs = GroupedMoeBuffers {
        groups: d_groups.as_u64(),
        tok_ids: d_tok_ids.as_u64(),
        pair_w: d_pair_w.as_u64(),
        sdot_grps: d_sdot.as_u64(),
        wmma_tiles: d_wt.as_u64(),
        counts: d_counts.as_u64(),
        cpu_cnt_opt: d_cpu_cnt.as_u64(),
        z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: tc * latent },
        h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: p * inter },
        orig_pair_ids: 0,
        y_pairs: 0,
        h_pairs_f32: 0,
    };

    // 1) Check k_moe_build_gpu_groups(_z) exact parity against CPU reference for E=512, P=160
    let mut d_descs_nat = DevBuf::from_slice(&descs_nat).unwrap();
    for &use_wmma in &[false, true] {
        // Fill d_out with junk to verify z_out_gpu zeroing works cleanly
        let junk = vec![123.456f32; tc * latent];
        d_out.copy_from_host(&junk).unwrap();
        let d_arena_nat = DevBuf::from_slice(&arena_nat).unwrap();
        k.gpu_moe_grouped(
            fmt, d_arena_nat.as_u64(), d_descs_nat.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
            d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32,
            topk as i32, latent as i32, inter as i32, clamp_scale, true, false, use_wmma, false, false, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let mut h_cnt = [0i32; 4];
        let mut h_cpu = [0i32; 1];
        d_counts.copy_to_host(&mut h_cnt).unwrap();
        d_cpu_cnt.copy_to_host(&mut h_cpu).unwrap();
        assert_eq!(h_cnt[0], 8, "active experts mismatch (use_wmma={use_wmma}): {h_cnt:?}");
        assert_eq!(h_cnt[3], 51, "p_gpu_tot mismatch: {h_cnt:?}");
        assert_eq!(h_cpu[0], (p - 51) as i32, "cpu_cnt mismatch");
        if use_wmma {
            assert_eq!(h_cnt[1], 4, "sdot_tot mismatch");
            assert_eq!(h_cnt[2], 4, "wmma_tiles mismatch");
        } else {
            assert_eq!(h_cnt[1], 8, "sdot_tot mismatch");
            assert_eq!(h_cnt[2], 0, "wmma_tiles mismatch");
        }
        let mut h_groups = vec![GpuActiveGroup::default(); e_cnt];
        let mut h_tids = vec![-1i32; p];
        let mut h_pw = vec![0.0f32; p];
        d_groups.copy_to_host(&mut h_groups).unwrap();
        d_tok_ids.copy_to_host(&mut h_tids).unwrap();
        d_pair_w.copy_to_host(&mut h_pw).unwrap();
        let mut h_sdot = vec![-1i32; e_cnt];
        let mut h_wt = vec![MoeWmmaTile { grp_idx: -1, m_tile_off: -1 }; p];
        d_sdot.copy_to_host(&mut h_sdot).unwrap();
        d_wt.copy_to_host(&mut h_wt).unwrap();
        let mut seen = vec![vec![]; gpu_experts];
        for gi in 0..8 {
            let g = h_groups[gi];
            assert_eq!(g.expert_id, gpu_ids[gi] as i32, "group {gi} expert_id");
            assert_eq!(g.tok_cnt, target_cv[gi] as i32, "group {gi} tok_cnt");
            for pos in 0..(g.tok_cnt as usize) {
                let idx = g.tok_off as usize + pos;
                seen[gi].push((h_tids[idx], h_pw[idx]));
            }
            seen[gi].sort_by_key(|x| x.0);
        }
        if use_wmma {
            assert_eq!(&h_sdot[..4], &[0, 1, 2, 3], "sdot_grps wmma=true");
            assert_eq!(
                h_wt[..4].iter().map(|w| (w.grp_idx, w.m_tile_off)).collect::<Vec<_>>(),
                vec![(4, 0), (5, 0), (6, 0), (7, 0)]
            );
        } else {
            assert_eq!(&h_sdot[..8], &[0, 1, 2, 3, 4, 5, 6, 7], "sdot_grps wmma=false");
        }
        for slot in 0..8 {
            let eid = gpu_ids[slot];
            let mut expected = Vec::new();
            for t in 0..tc {
                for ki in 0..topk {
                    if topk_idx[t * topk + ki] == eid as i32 {
                        expected.push((t as i32, topk_w[t * topk + ki]));
                    }
                }
            }
            expected.sort_by_key(|x| x.0);
            assert_eq!(seen[slot], expected, "grouped pairs mismatch for slot {slot} expert {eid}");
        }
    }

    // 2) Compare Native vs W32 vs Scalar for all combinations of (two_term, use_wmma, do_fwht)
    let mut nat_outputs = Vec::new();
    {
        let d_arena_nat = DevBuf::from_slice(&arena_nat).unwrap();
        for &two_term in &[false, true] {
            for &use_wmma in &[false, true] {
                for &do_fwht in &[true, false] {
                    k.gpu_moe_grouped(
                        fmt, d_arena_nat.as_u64(), d_descs_nat.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                        d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32,
                        topk as i32, latent as i32, inter as i32, clamp_scale, do_fwht, two_term, use_wmma, false, false, &st,
                    ).unwrap();
                    st.synchronize().unwrap();
                    let mut out = vec![0.0f32; tc * latent];
                    d_out.copy_to_host(&mut out).unwrap();
                    let r = if do_fwht { &ref_fwht } else { &ref_nofwht };
                    let c = cosine_sim(&out, r);
                    println!("Native two_term={two_term} wmma={use_wmma} fwht={do_fwht}: cos={c:.7}");
                    assert!(c > 0.999, "Native nano Tc=16 two_term={two_term} wmma={use_wmma} fwht={do_fwht} cos={c}");
                    nat_outputs.push(out);
                }
            }
        }
    }

    // Repack same weights to W32
    let mut arena_w32 = arena_nat;
    let mut descs_w32 = descs_nat;
    for (slot, &eid) in gpu_ids.iter().enumerate() {
        let off = slot * exp_b;
        assert!(repack_sk_expert_w32(fmt, &mut arena_w32[off..off + exp_b], 0, w1_b, latent, inter));
        descs_w32[eid].layout_flags = 1;
    }
    let d_arena_w32 = DevBuf::from_slice(&arena_w32).unwrap();
    d_descs_nat.copy_from_host(&descs_w32).unwrap();

    let mut idx = 0usize;
    for &two_term in &[false, true] {
        for &use_wmma in &[false, true] {
            for &do_fwht in &[true, false] {
                k.gpu_moe_grouped(
                    fmt, d_arena_w32.as_u64(), d_descs_nat.as_u64(), d_tidx.as_u64(), d_tw.as_u64(),
                    d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32,
                    topk as i32, latent as i32, inter as i32, clamp_scale, do_fwht, two_term, use_wmma, true, false, &st,
                ).unwrap();
                st.synchronize().unwrap();
                let mut out_w32 = vec![0.0f32; tc * latent];
                d_out.copy_to_host(&mut out_w32).unwrap();
                let diff = max_abs_diff(&out_w32, &nat_outputs[idx]);
                let cos_nat = cosine_sim(&out_w32, &nat_outputs[idx]);
                let r = if do_fwht { &ref_fwht } else { &ref_nofwht };
                let c = cosine_sim(&out_w32, r);
                println!("W32    two_term={two_term} wmma={use_wmma} fwht={do_fwht}: cos={c:.7} vs_nat_cos={cos_nat:.7} vs_nat_max_diff={diff:.6}");
                let diff_tol = if !use_wmma { 1e-4 } else if two_term { 1e-3 } else { 5e-2 };
                assert!(diff < diff_tol && cos_nat > 0.9999, "W32 vs Native diff={diff} cos_nat={cos_nat} two_term={two_term} wmma={use_wmma} fwht={do_fwht}");
                assert!(c > 0.999, "W32 nano Tc=16 two_term={two_term} wmma={use_wmma} fwht={do_fwht} cos={c}");
                idx += 1;
            }
        }
    }

    // 3) Stress-test 209 resident experts scattered across 0..511 (all 16 waves, act_tot ~ 70+, aliasing 12 weight slots < 26 MB)
    {
        let mut res_flags = vec![false; e_cnt];
        let mut count_res = 0usize;
        let mut cur_e = 1usize;
        while count_res < 209 {
            if !res_flags[cur_e] {
                res_flags[cur_e] = true;
                count_res += 1;
            }
            cur_e = (cur_e + 7) % e_cnt;
        }
        let mut descs_209_nat = vec![GpuExpertDescDev::default(); e_cnt];
        let mut descs_209_w32 = vec![GpuExpertDescDev::default(); e_cnt];
        let mut slot_map = vec![None; e_cnt];
        for eid in 0..e_cnt {
            if res_flags[eid] {
                let slot = eid % gpu_experts;
                slot_map[eid] = Some(slot);
                let off = (slot * exp_b) as u64;
                descs_209_nat[eid] = GpuExpertDescDev {
                    code: fmt as i32 as u8,
                    resident: 1,
                    layout_flags: 0,
                    w1_off: off,
                    w2_off: off + w1_b as u64,
                    ..Default::default()
                };
                descs_209_w32[eid] = GpuExpertDescDev {
                    layout_flags: 1,
                    ..descs_209_nat[eid]
                };
            }
        }
        // Generate P=160 routes with explicit multi-wave cv=6 & cv=9 hits plus scattered cv=1..4 hits
        let res_eids: Vec<usize> = (0..e_cnt).filter(|&eid| res_flags[eid]).collect();
        let heavy_a = res_eids.iter().copied().find(|&eid| eid / 32 == 3).unwrap() as i32;
        let heavy_b = res_eids.iter().copied().find(|&eid| eid / 32 == 11).unwrap() as i32;
        assert_ne!(heavy_a, heavy_b);
        let mut tidx2 = vec![0i32; p];
        let mut tw2 = vec![0.0f32; p];
        for t in 0..tc {
            let mut used = Vec::with_capacity(topk);
            for ki in 0..topk {
                let cand = if t < 6 && ki == 0 {
                    heavy_a
                } else if t < 9 && ki == 1 {
                    heavy_b
                } else {
                    let mut c = ((rng.next_u64() as usize) % e_cnt) as i32;
                    while c == heavy_a || c == heavy_b || used.contains(&c) {
                        c = (c + 1) % (e_cnt as i32);
                    }
                    c
                };
                used.push(cand);
                tidx2[t * topk + ki] = cand;
                tw2[t * topk + ki] = rng.next_f32(0.05, 0.35);
            }
        }
        let ref_209_fwht = scalar_moe(&tidx2, &tw2, &slot_map, true);
        let d_tidx2 = DevBuf::from_slice(&tidx2).unwrap();
        let d_tw2 = DevBuf::from_slice(&tw2).unwrap();
        // Rebuild native arena temporarily (dropped W32 first)
        drop(d_arena_w32);
        let mut arena_nat2 = vec![0u8; gpu_experts * exp_b];
        for slot in 0..gpu_experts {
            let off = slot * exp_b;
            arena_nat2[off..off + w1_b].copy_from_slice(&w1_mats[slot]);
            arena_nat2[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2_mats[slot]);
        }
        let d_arena2 = DevBuf::from_slice(&arena_nat2).unwrap();
        d_descs_nat.copy_from_host(&descs_209_nat).unwrap();

        let mut nat_209 = Vec::new();
        for &two_term in &[false, true] {
            for &use_wmma in &[false, true] {
                k.gpu_moe_grouped(
                    fmt, d_arena2.as_u64(), d_descs_nat.as_u64(), d_tidx2.as_u64(), d_tw2.as_u64(),
                    d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, 209,
                    topk as i32, latent as i32, inter as i32, clamp_scale, true, two_term, use_wmma, false, false, &st,
                ).unwrap();
                st.synchronize().unwrap();
                let mut h_cnt = [0i32; 4];
                d_counts.copy_to_host(&mut h_cnt).unwrap();
                let exp_gpu_hits = tidx2.iter().filter(|&&x| res_flags[x as usize]).count() as i32;
                assert_eq!(h_cnt[3], exp_gpu_hits, "209-expert p_gpu_tot mismatch");
                if use_wmma {
                    assert!(h_cnt[1] >= 4 && h_cnt[2] >= 2, "expected simultaneous sdot4 + wmma hits: {h_cnt:?}");
                }
                let mut out = vec![0.0f32; tc * latent];
                d_out.copy_to_host(&mut out).unwrap();
                let cos_ref = cosine_sim(&out, &ref_209_fwht);
                if two_term {
                    assert!(cos_ref >= 0.99999, "209-expert Native 2t wmma={use_wmma} cos={cos_ref}");
                } else {
                    assert!(cos_ref > 0.999, "209-expert Native 1t wmma={use_wmma} cos={cos_ref}");
                }
                nat_209.push(out);
            }
        }
        drop(d_arena2);
        let d_arena_w32_2 = DevBuf::from_slice(&arena_w32).unwrap();
        d_descs_nat.copy_from_host(&descs_209_w32).unwrap();
        let mut vi = 0usize;
        for &two_term in &[false, true] {
            for &use_wmma in &[false, true] {
                k.gpu_moe_grouped(
                    fmt, d_arena_w32_2.as_u64(), d_descs_nat.as_u64(), d_tidx2.as_u64(), d_tw2.as_u64(),
                    d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, 209,
                    topk as i32, latent as i32, inter as i32, clamp_scale, true, two_term, use_wmma, true, false, &st,
                ).unwrap();
                st.synchronize().unwrap();
                let mut out_w32 = vec![0.0f32; tc * latent];
                d_out.copy_to_host(&mut out_w32).unwrap();
                let diff = max_abs_diff(&out_w32, &nat_209[vi]);
                let cos = cosine_sim(&out_w32, &nat_209[vi]);
                let cos_ref = cosine_sim(&out_w32, &ref_209_fwht);
                println!("209-expert Tc=16 2t={two_term} wmma={use_wmma}: W32 vs Native cos={cos:.7} max_diff={diff:.6} scalar_cos={cos_ref:.7}");
                let diff_tol = if !use_wmma { 1e-4 } else if two_term { 1e-3 } else { 5e-2 };
                assert!(diff < diff_tol && cos > 0.9999, "209-expert W32 vs Native 2t={two_term} wmma={use_wmma} diff={diff} cos={cos}");
                if two_term {
                    assert!(cos_ref >= 0.99999, "209-expert W32 2t wmma={use_wmma} scalar_cos={cos_ref}");
                }
                vi += 1;
            }
        }
    }
}

#[test]
fn test_iter3_fused_gdp_b32n128_nt_and_doorbell_wrap() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x3344_5566_u64);

    // 1. S8_K_W32 b32n128 (M=17, 27, 32) parity vs b16n128 & nt GEMV M=1..8 bit-exact parity
    {
        let n = 512usize;
        let kk = 512usize;
        let max_m = 32usize;
        let mut w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_nat, n, kk));
        let d_w = DevBuf::from_slice(&w_nat).unwrap();
        let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(max_m * (kk / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(max_m * (kk / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * kk };
        let d_ya = DevBuf::<f32>::alloc(max_m * n).unwrap();
        let d_yb = DevBuf::<f32>::alloc(max_m * n).unwrap();

        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, kk as i32, two_term, &st).unwrap();
            for &m in &[1i32, 2, 4, 5, 8] {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8, d_ya.as_u64(), m, two_term, true, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8, d_yb.as_u64(), m, two_term, false, &st).unwrap();
                st.synchronize().unwrap();
                let mut ha = vec![0.0f32; (m as usize) * n];
                let mut hb = vec![0.0f32; (m as usize) * n];
                d_ya.copy_to_host(&mut ha).unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                if m >= 3 && kk < 2048 {
                    assert!(max_abs_diff(&ha, &hb) < 1e-4, "N=512 K=512 M={m} wmma vs sdot diff={}", max_abs_diff(&ha, &hb));
                } else {
                    assert_eq!(ha, hb);
                }
                if m == 1 || m == 4 {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_yb.as_u64(), m, two_term, 11, &st).unwrap();
                    st.synchronize().unwrap();
                    d_yb.copy_to_host(&mut hb).unwrap();
                    if kk >= 2048 {
                        assert_eq!(ha, hb, "N=512 M={m} should select hiocc variant 11");
                    } else {
                        assert!(max_abs_diff(&ha, &hb) < 1e-4, "N=512 K={kk} M={m} auto vs hiocc diff={}", max_abs_diff(&ha, &hb));
                    }
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_ya.as_u64(), m, two_term, 0, &st).unwrap();
                    st.synchronize().unwrap();
                    d_ya.copy_to_host(&mut ha).unwrap();
                    assert!(max_abs_diff(&ha, &hb) < 1e-4, "hiocc vs kw1 M={m} diff={}", max_abs_diff(&ha, &hb));
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_yb.as_u64(), m, two_term, 1, &st).unwrap();
                    st.synchronize().unwrap();
                    d_yb.copy_to_host(&mut hb).unwrap();
                    assert_eq!(ha, hb, "nt variant 1 must remain bit-exact with normal variant 0");
                }
            }
            for &m in &[17i32, 27, 32] {
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_ya.as_u64(), m, two_term, 5, &st).unwrap();
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_yb.as_u64(), m, two_term, 7, &st).unwrap();
                st.synchronize().unwrap();
                let mut ha = vec![0.0f32; (m as usize) * n];
                let mut hb = vec![0.0f32; (m as usize) * n];
                d_ya.copy_to_host(&mut ha).unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                let diff = max_abs_diff(&ha, &hb);
                assert!(diff < 1e-4, "b32n128 vs b32n32 M={m} two_term={two_term} diff={diff}");
            }
            for &m in &[9i32, 16, 17, 27, 32] {
                let expect_var = if m <= 16 {
                    if !two_term && (9216..=16384).contains(&n) { 15 } else { 8 }
                } else if n > 8192 {
                    5
                } else {
                    7
                };
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_ya.as_u64(), m, two_term, expect_var, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8, d_yb.as_u64(), m, two_term, true, &st).unwrap();
                st.synchronize().unwrap();
                let mut ha = vec![0.0f32; (m as usize) * n];
                let mut hb = vec![0.0f32; (m as usize) * n];
                d_ya.copy_to_host(&mut ha).unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                assert_eq!(ha, hb, "linear_sk_preq_w32 M={m} two_term={two_term} should match expected variant {expect_var}");
            }
        }
    }

    // 2. Fused gdp_recurrent_scan_gated parity vs unfused (scan + rmsnorm_gated) for d_k=128/64 + generic fallback
    for &(d_k, d_v, k_hh) in &[(128usize, 64usize, 3usize), (64, 32, 3), (64, 32, 2)] {
        let h_qk = 4usize;
        let h_v = 8usize;
        let t_len = 16usize;
        let ck_slots = 3i32;
        let logit_stride = h_v * (k_hh + 1);
        let og_stride = h_v * d_v + 16;
        let q: Vec<f32> = (0..t_len * h_qk * d_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let kv: Vec<f32> = (0..t_len * h_qk * k_hh * d_k).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let vv: Vec<f32> = (0..t_len * h_v * k_hh * d_v).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let dl: Vec<f32> = (0..t_len * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let bl: Vec<f32> = (0..t_len * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let og: Vec<f32> = (0..t_len * og_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let dtb: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let alog: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.5, 0.5)).collect();
        let nw: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let init_s: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.2, 0.2)).collect();

        let buf_q = DevBuf::from_slice(&q).unwrap();
        let buf_k = DevBuf::from_slice(&kv).unwrap();
        let buf_v = DevBuf::from_slice(&vv).unwrap();
        let buf_dl = DevBuf::from_slice(&dl).unwrap();
        let buf_bl = DevBuf::from_slice(&bl).unwrap();
        let buf_og = DevBuf::from_slice(&og).unwrap();
        let buf_dtb = DevBuf::from_slice(&dtb).unwrap();
        let buf_alog = DevBuf::from_slice(&alog).unwrap();
        let buf_nw = DevBuf::from_slice(&nw).unwrap();

        let d_s_ref = DevBuf::from_slice(&init_s).unwrap();
        let d_s_fus = DevBuf::from_slice(&init_s).unwrap();
        let d_o = DevBuf::<f32>::alloc(t_len * h_v * d_v).unwrap();
        let d_out_ref = DevBuf::<f32>::alloc(t_len * h_v * d_v).unwrap();
        let d_out_fus = DevBuf::<f32>::alloc(t_len * h_v * d_v).unwrap();
        let state_stride = h_v * d_v * d_k;
        let d_ck_ref = DevBuf::<f32>::alloc(3 * state_stride).unwrap();
        let d_ck_fus = DevBuf::<f32>::alloc(3 * state_stride).unwrap();

        k.gdp_recurrent_scan(
            buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(),
            buf_dtb.as_u64(), buf_alog.as_u64(), d_s_ref.as_u64(), d_o.as_u64(),
            t_len as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, true, -2.0, d_ck_ref.as_u64(), state_stride, ck_slots, &st,
        ).unwrap();
        k.gdp_rmsnorm_gated(
            d_o.as_u64(), buf_og.as_u64(), buf_nw.as_u64(), d_out_ref.as_u64(),
            t_len as i32, h_v as i32, d_v as i32, og_stride as i32, 1e-6, &st,
        ).unwrap();

        k.gdp_recurrent_scan_gated(
            buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(),
            buf_dtb.as_u64(), buf_alog.as_u64(), d_s_fus.as_u64(), d_out_fus.as_u64(), if k_hh == 3 { 0 } else { d_o.as_u64() },
            buf_og.as_u64(), buf_nw.as_u64(),
            t_len as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            logit_stride as i32, og_stride as i32, true, -2.0, 1e-6,
            d_ck_fus.as_u64(), state_stride, ck_slots, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let mut hr = vec![0.0f32; t_len * h_v * d_v];
        let mut hf = vec![0.0f32; t_len * h_v * d_v];
        d_out_ref.copy_to_host(&mut hr).unwrap();
        d_out_fus.copy_to_host(&mut hf).unwrap();
        assert!(max_abs_diff(&hr, &hf) < 1e-5, "fused GDP out diff (dk={d_k}, dv={d_v}, khh={k_hh}): {}", max_abs_diff(&hr, &hf));

        let mut sr = vec![0.0f32; state_stride];
        let mut sf = vec![0.0f32; state_stride];
        d_s_ref.copy_to_host(&mut sr).unwrap();
        d_s_fus.copy_to_host(&mut sf).unwrap();
        assert!(max_abs_diff(&sr, &sf) < 1e-6, "fused GDP final state diff");

        let mut cr = vec![0.0f32; 3 * state_stride];
        let mut cf = vec![0.0f32; 3 * state_stride];
        d_ck_ref.copy_to_host(&mut cr).unwrap();
        d_ck_fus.copy_to_host(&mut cf).unwrap();
        assert!(max_abs_diff(&cr, &cf) < 1e-6, "fused GDP ck_S diff");
    }

    // 3. Vectorized Doorbell + Mapped Wait-Add ring-wrap coherence (uint4 loads) + cpu_cnt==0 fast skip
    {
        let n_elems = 768usize;
        let tc = 4usize;
        let topk = 10usize;
        let n_pairs = tc * topk;
        let n_z = tc * n_elems;
        let tidx: Vec<i32> = (0..n_pairs).map(|i| (i * 11) as i32 % 512).collect();
        let tw: Vec<f32> = (0..n_pairs).map(|i| 0.1 + (i as f32) * 0.001).collect();
        let z: Vec<f32> = (0..n_z).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let d_tidx = DevBuf::from_slice(&tidx).unwrap();
        let d_tw = DevBuf::from_slice(&tw).unwrap();
        let d_z = DevBuf::from_slice(&z).unwrap();

        let pay_words = 2 * n_pairs + n_z;
        let h_pay = PinnedMappedBuf::<u32>::alloc_mapped(pay_words).unwrap();
        let mut h_db_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        let mut h_cpu_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        let mut h_cpu_out = PinnedMappedBuf::<f32>::alloc_mapped(n_z).unwrap();
        h_db_seq.as_mut_slice()[0] = 0;
        h_cpu_seq.as_mut_slice()[0] = 0;
        let mut d_cpu_cnt = DevBuf::<i32>::alloc_zeroed(1).unwrap();
        let base_gpu: Vec<f32> = (0..n_z).map(|i| (i as f32) * 0.01).collect();
        let mut d_gpu_out = DevBuf::from_slice(&base_gpu).unwrap();

        k.write_moe_doorbell(
            d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
            h_pay.dev_ptr(), h_db_seq.dev_ptr(), n_pairs as i32, n_z as i32, 1, &st,
        ).unwrap();
        st.synchronize().unwrap();
        assert_eq!(h_db_seq.as_slice()[0], 1);
        for i in 0..n_pairs {
            assert_eq!(h_pay.as_slice()[i] as i32, tidx[i]);
            assert_eq!(f32::from_bits(h_pay.as_slice()[n_pairs + i]), tw[i]);
        }
        for i in 0..n_z {
            assert_eq!(f32::from_bits(h_pay.as_slice()[2 * n_pairs + i]), z[i]);
        }
        let _ = &mut h_db_seq;

        d_cpu_cnt.copy_from_host(&[1i32]).unwrap();
        for seq in 1u64..=32 {
            let pat = (seq as f32) * 1.25;
            for (i, dst) in h_cpu_out.as_mut_slice().iter_mut().enumerate() {
                *dst = pat + (i as f32) * 0.0005;
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            h_cpu_seq.as_mut_slice()[0] = seq;
            d_gpu_out.copy_from_host(&base_gpu).unwrap();
            k.wait_add_or_write_mapped_cpu_moe_skip(
                d_gpu_out.as_u64(), h_cpu_out.dev_ptr(), h_cpu_seq.dev_ptr(),
                seq, n_z as i32, false, 1_000_000, 0, d_cpu_cnt.as_u64(), &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut got = vec![0.0f32; n_z];
            d_gpu_out.copy_to_host(&mut got).unwrap();
            for i in 0..n_z {
                let want = base_gpu[i] + pat + (i as f32) * 0.0005;
                assert!((got[i] - want).abs() < 1e-5, "ring wrap seq={seq} i={i}: got={} want={want}", got[i]);
            }
        }

        d_cpu_cnt.copy_from_host(&[0i32]).unwrap();
        d_gpu_out.copy_from_host(&base_gpu).unwrap();
        k.wait_add_or_write_mapped_cpu_moe_skip(
            d_gpu_out.as_u64(), h_cpu_out.dev_ptr(), h_cpu_seq.dev_ptr(),
            9999, n_z as i32, false, 10, 0, d_cpu_cnt.as_u64(), &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut got_skip = vec![0.0f32; n_z];
        d_gpu_out.copy_to_host(&mut got_skip).unwrap();
        assert_eq!(got_skip, base_gpu);

        k.wait_add_or_write_mapped_cpu_moe_skip(
            d_gpu_out.as_u64(), h_cpu_out.dev_ptr(), h_cpu_seq.dev_ptr(),
            32, n_z as i32, true, 1_000_000, 0, d_cpu_cnt.as_u64(), &st,
        ).unwrap();
        st.synchronize().unwrap();
        d_gpu_out.copy_to_host(&mut got_skip).unwrap();
        assert_eq!(got_skip, h_cpu_out.as_slice());
    }

    // 4. Fused k_moe_build_gpu_groups_zq8 (Tc=4) & nt=true vs nt=false bit-exact MoE parity
    {
        let e_cnt = 16usize;
        let gpu_e = 8usize;
        let topk = 6usize;
        let tc = 4usize;
        let p = tc * topk;
        let latent = 512usize;
        let inter = 512usize;
        let fmt = WeightFmt::S2K;
        let sb = fmt.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_e * exp_b];
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_e {
            let off = e * exp_b;
            let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(fmt, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
            descs[e] = GpuExpertDescDev { code: fmt as i32 as u8, resident: 1, layout_flags: 1, w1_off: off as u64, w2_off: (off + w1_b) as u64, ..Default::default() };
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let tidx: Vec<i32> = (0..p).map(|i| (i % e_cnt) as i32).collect();
        let tw: Vec<f32> = (0..p).map(|i| 0.1 + 0.01 * (i as f32)).collect();
        let z: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_tidx = DevBuf::from_slice(&tidx).unwrap();
        let d_tw = DevBuf::from_slice(&tw).unwrap();
        let d_z = DevBuf::from_slice(&z).unwrap();

        let d_grp = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_ti = DevBuf::<i32>::alloc(p).unwrap();
        let d_pw = DevBuf::<f32>::alloc(p).unwrap();
        let d_sg = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(p).unwrap();
        let d_cnt = DevBuf::<i32>::alloc(4).unwrap();
        let d_ccnt = DevBuf::<i32>::alloc(1).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_grp.as_u64(), tok_ids: d_ti.as_u64(), pair_w: d_pw.as_u64(),
            sdot_grps: d_sg.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_cnt.as_u64(), cpu_cnt_opt: d_ccnt.as_u64(),
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let d_out_fus = DevBuf::<f32>::alloc(tc * latent).unwrap();
        let d_out_sep = DevBuf::<f32>::alloc(tc * latent).unwrap();
        for &two_term in &[false, true] {
            k.gpu_moe_grouped_with_nt(
                fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                &bufs, d_out_fus.as_u64(), tc as i32, e_cnt as i32, gpu_e as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, two_term, false, true, false, true, &st,
            ).unwrap();
            k.quant_x_q8_g64(d_z.as_u64(), &bufs.z_q8, tc as i32, latent as i32, two_term, &st).unwrap();
            k.gpu_moe_grouped_with_nt(
                fmt, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(),
                &bufs, d_out_sep.as_u64(), tc as i32, e_cnt as i32, gpu_e as i32, topk as i32,
                latent as i32, inter as i32, 16.0, true, two_term, false, true, true, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let mut ha = vec![0.0f32; tc * latent];
            let mut hb = vec![0.0f32; tc * latent];
            d_out_fus.copy_to_host(&mut ha).unwrap();
            d_out_sep.copy_to_host(&mut hb).unwrap();
            assert!(max_abs_diff(&ha, &hb) < 1e-4, "fused_zq8 + nt vs separate diff {}", max_abs_diff(&ha, &hb));
        }
    }
}

#[test]
#[ignore]
fn bench_rx9070xt_s8k_w32_and_moe() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let ev0 = HipEvent::new().unwrap();
    let ev1 = HipEvent::new().unwrap();
    let mut rng = Rng(0x7777_8888_9999_aaaa);

    // Phase 1: S8_K [N=12288, K=3072] (~38.6 MB, < 64 MB!) at M=1, 4, 512
    {
        let n = 12288usize;
        let kk = 3072usize;
        let w_bytes = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        let mut w_w32 = w_bytes.clone();
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, kk));
        let weight_gb = (w_bytes.len() as f64) / 1e9;
        println!("\n=== Phase 1: S8_K [N={n}, K={kk}] ({:.2} MB) ===", (w_bytes.len() as f64) / (1024.0 * 1024.0));

        let max_m = 512usize;
        let ng = kk / 64;
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * kk).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * kk).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * ng).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * kk };
        let d_y = DevBuf::<f32>::alloc(max_m * n).unwrap();

        let d_wnat = DevBuf::from_slice(&w_bytes).unwrap();
        for &m in &[1i32, 4] {
            for &two_term in &[false, true] {
                for _ in 0..5 {
                    k.linear_sk_preq(WeightFmt::S8K, d_wnat.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                let iters = 30;
                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.linear_sk_preq(WeightFmt::S8K, d_wnat.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let ms = ev1.elapsed_ms(&ev0).unwrap() / (iters as f32);
                let gbps = weight_gb / ((ms as f64) * 1e-3);
                println!("  Native   M={m} two_term={two_term:5} : {ms:6.3} ms ({gbps:6.1} GB/s)");
            }
        }
        {
            let m = 512i32;
            for &two_term in &[false, true] {
                for _ in 0..2 {
                    k.linear_sk_preq(WeightFmt::S8K, d_wnat.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                let iters = 10;
                ev0.record(&st).unwrap();
                for _ in 0..iters {
                    k.linear_sk_preq(WeightFmt::S8K, d_wnat.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let ms = ev1.elapsed_ms(&ev0).unwrap() / (iters as f32);
                let tops = (2.0 * (m as f64) * (n as f64) * (kk as f64)) / ((ms as f64) * 1e-3 * 1e12);
                println!("  Native   M=512 (b64) two_term={two_term:5}: {ms:6.3} ms ({tops:6.2} TOPS)");
            }
        }
        drop(d_wnat);

        let d_ww32 = DevBuf::from_slice(&w_w32).unwrap();
        for &m in &[1i32, 4] {
            for &two_term in &[false, true] {
                for &(var, name) in &[(0u32, "norm"), (1, "nt  ")] {
                    for _ in 0..5 {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, var, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    let iters = 30;
                    ev0.record(&st).unwrap();
                    for _ in 0..iters {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, var, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let ms = ev1.elapsed_ms(&ev0).unwrap() / (iters as f32);
                    let gbps = weight_gb / ((ms as f64) * 1e-3);
                    println!("  S8K_W32({name}) M={m} two_term={two_term:5}: {ms:6.3} ms ({gbps:6.1} GB/s)");
                }
            }
        }
        {
            let m = 512i32;
            for &two_term in &[false, true] {
                for &(var, name) in &[(2u32, "b64n64_k256 "), (3, "b64n128_k128"), (4, "b32n64_k256 ")] {
                    for _ in 0..2 {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, var, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    let iters = 10;
                    ev0.record(&st).unwrap();
                    for _ in 0..iters {
                        k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, var, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let ms = ev1.elapsed_ms(&ev0).unwrap() / (iters as f32);
                    let tops = (2.0 * (m as f64) * (n as f64) * (kk as f64)) / ((ms as f64) * 1e-3 * 1e12);
                    println!("  W32_WMMA({name}) M=512 two_term={two_term:5}: {ms:6.3} ms ({tops:6.2} TOPS)");
                }
            }
            for &m_p in &[27i32] {
                for &two_term in &[false, true] {
                    for &(var, name) in &[(6u32, "b16n128_k128"), (4, "b32n64_k256 "), (5, "b32n128_k128")] {
                        for _ in 0..3 {
                            k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m_p, two_term, var, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..20 {
                            k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m_p, two_term, var, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        let us = (ev1.elapsed_ms(&ev0).unwrap() / 20.0) * 1000.0;
                        let gbs = weight_gb / ((us as f64) * 1e-6);
                        println!("  W32_WMMA({name}) M={m_p} two_term={two_term:5}: {us:6.1} us ({gbs:6.1} GB/s)");
                    }
                }
            }
            {
                let hot_n = 4 * 1024 * 1024;
                let mut d_hot = DevBuf::<f32>::alloc(hot_n).unwrap();
                let d_hot_b = DevBuf::<f32>::alloc(hot_n).unwrap();
                k.add_f32(d_hot.as_u64(), d_hot_b.as_u64(), hot_n, &st).unwrap();
                st.synchronize().unwrap();
                for &(var, name) in &[(0u32, "temporal"), (1, "nt_load ")] {
                    k.add_f32(d_hot.as_u64(), d_hot_b.as_u64(), hot_n, &st).unwrap();
                    k.add_f32(d_hot.as_u64(), d_hot_b.as_u64(), hot_n, &st).unwrap();
                    st.synchronize().unwrap();
                    k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), 1, true, var, &st).unwrap();
                    st.synchronize().unwrap();
                    ev0.record(&st).unwrap();
                    k.add_f32(d_hot.as_u64(), d_hot_b.as_u64(), hot_n, &st).unwrap();
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let hot_us = ev1.elapsed_ms(&ev0).unwrap() * 1000.0;
                    let hot_gbs = (3.0 * (hot_n as f64) * 4.0) / 1e9 / ((hot_us as f64) * 1e-6);
                    println!("  L3 retention after 38.6 MB S8K_W32({name}): 16MB add_f32 = {hot_us:6.1} us ({hot_gbs:6.1} GB/s)");
                }
                let _ = &mut d_hot;
            }
            let xm: Vec<f32> = (0..16 * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let d_xm = DevBuf::from_slice(&xm).unwrap();
            let mut h_y1 = vec![0.0f32; 16 * n];
            let mut h_y2 = vec![0.0f32; 16 * n];
            k.linear_sk_w32(WeightFmt::S8K, d_ww32.as_u64(), n as i32, kk as i32, d_xm.as_u64(), Some(&q8), d_y.as_u64(), 16, false, true, &st).unwrap();
            st.synchronize().unwrap();
            let d_y16 = unsafe { std::slice::from_raw_parts(h_y1.as_ptr(), 0) };
            let _ = d_y16;
            let mut h_all = vec![0.0f32; 512 * n];
            d_y.copy_to_host(&mut h_all).unwrap();
            h_y1.copy_from_slice(&h_all[..16 * n]);
            k.linear_sk_w32(WeightFmt::S8K, d_ww32.as_u64(), n as i32, kk as i32, d_xm.as_u64(), Some(&q8), d_y.as_u64(), 16, true, true, &st).unwrap();
            st.synchronize().unwrap();
            d_y.copy_to_host(&mut h_all).unwrap();
            h_y2.copy_from_slice(&h_all[..16 * n]);
            println!("  S8K_W32 1-term vs 2-term cosine ([12288x3072, M=16]): {:.7}", cosine_sim(&h_y1, &h_y2));
        }
    }

    // Phase 2: Shortlist [16384 + 1024, 3072] (~54.6 MB < 64 MB)
    {
        let vocab = 17408usize;
        let sl = 16384usize;
        let n_extra = 1024usize;
        let dim = 3072usize;
        let mut w_bytes = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
        let h_vec: Vec<f32> = (0..dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_h = DevBuf::from_slice(&h_vec).unwrap();
        let d_q0 = DevBuf::<i8>::alloc(dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(dim / 64).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(dim / 64).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: dim };
        k.quant_x_q8_g64(d_h.as_u64(), &q8, 1, dim as i32, true, &st).unwrap();
        st.synchronize().unwrap();
        let extra: Vec<i32> = (0..n_extra).map(|i| (sl + i) as i32).collect();
        let d_extra = DevBuf::from_slice(&extra).unwrap();
        let d_sv = DevBuf::<f32>::alloc(vocab).unwrap();
        let d_si = DevBuf::<i32>::alloc(vocab).unwrap();
        let d_st1 = DevBuf::<LogitCand>::alloc(256 * 16).unwrap();
        let d_top = DevBuf::<LogitCand>::alloc(256).unwrap();
        let sl_gb = ((vocab * (dim / 256) * WeightFmt::S8K.sk_superblock_bytes()) as f64) / 1e9;
        println!("\n=== Phase 2: Shortlist [16384+1024, K={dim}] ({:.2} MB) ===", sl_gb * 1e9 / (1024.0 * 1024.0));

        let d_wnat = DevBuf::from_slice(&w_bytes).unwrap();
        for &two_term in &[false, true] {
            for _ in 0..5 {
                k.logits_shortlist_top256(WeightFmt::S8K, d_wnat.as_u64(), vocab as i32, dim as i32, sl as i32, d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.logits_shortlist_top256(WeightFmt::S8K, d_wnat.as_u64(), vocab as i32, dim as i32, sl as i32, d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let ms = ev1.elapsed_ms(&ev0).unwrap() / 30.0;
            println!("  Native shortlist  two_term={two_term:5}: {ms:6.3} ms ({:.1} GB/s)", sl_gb / ((ms as f64) * 1e-3));
        }
        drop(d_wnat);

        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_bytes, vocab, dim));
        let d_ww32 = DevBuf::from_slice(&w_bytes).unwrap();
        for &two_term in &[false, true] {
            for _ in 0..5 {
                k.logits_shortlist_top256_w32(WeightFmt::S8K, d_ww32.as_u64(), vocab as i32, dim as i32, sl as i32, d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.logits_shortlist_top256_w32(WeightFmt::S8K, d_ww32.as_u64(), vocab as i32, dim as i32, sl as i32, d_extra.as_u64(), n_extra as i32, d_h.as_u64(), &q8, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let ms = ev1.elapsed_ms(&ev0).unwrap() / 30.0;
            println!("  W32    shortlist  two_term={two_term:5}: {ms:6.3} ms ({:.1} GB/s)", sl_gb / ((ms as f64) * 1e-3));
        }
        // Also time pure linear_sk_preq_w32 M=1 on the exact same 52.2 MB buffer (isolating stage1+stage2!)
        for &two_term in &[false, true] {
            for &(var, name) in &[(0u32, "norm"), (1, "nt  ")] {
                for _ in 0..5 {
                    k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), vocab as i32, dim as i32, &q8, d_sv.as_u64(), 1, two_term, var, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..30 {
                    k.linear_s8k_w32_preq_variant(d_ww32.as_u64(), vocab as i32, dim as i32, &q8, d_sv.as_u64(), 1, two_term, var, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let ms = ev1.elapsed_ms(&ev0).unwrap() / 30.0;
                println!("  W32    gemv({name}) two_term={two_term:5}: {ms:6.3} ms ({:.1} GB/s)", sl_gb / ((ms as f64) * 1e-3));
            }
        }
        // Real >64MB Infinity Cache eviction check (using <=62 MB peak: 52.2 MB S8K + 9 MB state? Drop w_bytes or use 38.6 MB + 32 MB!)
        // Also time logits_full_top256 alone on d_sv
        for _ in 0..5 {
            k.logits_full_top256(d_sv.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, vocab as i32, 1, &st).unwrap();
        }
        st.synchronize().unwrap();
        ev0.record(&st).unwrap();
        for _ in 0..30 {
            k.logits_full_top256(d_sv.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, vocab as i32, 1, &st).unwrap();
        }
        ev1.record(&st).unwrap();
        ev1.synchronize().unwrap();
        let ms_top = ev1.elapsed_ms(&ev0).unwrap() / 30.0;
        println!("  Top256 reduce     (vocab={vocab})   : {ms_top:6.3} ms");
    }

    // Phase 3: Grouped MoE S2_K_W32 (8 experts [3072 -> 1536 -> 3072], ~20 MB) at Tc=1 & Tc=4
    {
        let e_cnt = 10usize;
        let gpu_experts = 8usize;
        let topk = 8usize;
        let latent = 3072usize;
        let inter = 1536usize;
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_experts * exp_b];
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 4usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        println!("\n=== Phase 3: Grouped MoE S2K_W32 (8 GPU experts [3072->1536->3072], {:.2} MB) ===", (arena.len() as f64) / (1024.0 * 1024.0));
        for &tc in &[1usize, 4] {
            let p = tc * topk;
            let mut tidx = vec![0i32; p];
            let tw = vec![0.125f32; p];
            for t in 0..tc {
                for ki in 0..topk { tidx[t * topk + ki] = ki as i32; }
            }
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_z = DevBuf::<f32>::alloc_zeroed(tc * latent).unwrap();
            let d_out = DevBuf::<f32>::alloc(tc * latent).unwrap();
            for &z_preq in &[false, true] {
                for &use_nt in &[false, true] {
                    for _ in 0..5 {
                        k.gpu_moe_grouped_with_nt(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, true, false, false, true, z_preq, use_nt, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    ev0.record(&st).unwrap();
                    for _ in 0..30 {
                        k.gpu_moe_grouped_with_nt(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, true, false, false, true, z_preq, use_nt, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
                    let gb = (arena.len() as f64) / 1e9;
                    println!("  MoE S2K_W32 tc={tc} z_preq={z_preq:5} nt={use_nt:5}: {us:6.1} us/layer ({:.2} ms x 28L, {:.1} GB/s)", us * 28.0 / 1000.0, gb / ((us as f64) * 1e-6));
                }
            }
        }
    }

    // Phase 4: Fused vs Unfused GDP scan+rmsnorm_gated across 32 simulated layers (24.0 MB state)
    {
        let n_layers = 32usize;
        let h_qk = 24usize;
        let h_v = 24usize;
        let d_k = 128usize;
        let d_v = 64usize;
        let k_hh = 3usize;
        let s_floats = h_v * d_v * d_k;
        let max_t = 64usize;
        let d_states = DevBuf::<f32>::alloc_zeroed(n_layers * s_floats).unwrap();
        let buf_q = DevBuf::<f32>::alloc_zeroed(max_t * h_qk * d_k).unwrap();
        let buf_k = DevBuf::<f32>::alloc_zeroed(max_t * h_qk * k_hh * d_k).unwrap();
        let buf_v = DevBuf::<f32>::alloc_zeroed(max_t * h_v * k_hh * d_v).unwrap();
        let buf_dl = DevBuf::<f32>::alloc_zeroed(max_t * h_v * 4).unwrap();
        let buf_bl = DevBuf::<f32>::alloc_zeroed(max_t * h_v * 4).unwrap();
        let buf_og = DevBuf::<f32>::alloc_zeroed(max_t * h_v * d_v).unwrap();
        let buf_dtb = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        let buf_alog = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        let buf_nw = DevBuf::<f32>::alloc_zeroed(h_v * d_v).unwrap();
        let d_o = DevBuf::<f32>::alloc_zeroed(max_t * h_v * d_v).unwrap();
        let d_on = DevBuf::<f32>::alloc_zeroed(max_t * h_v * d_v).unwrap();
        println!("\n=== Phase 4: GDP Scan + Gated RMSNorm (32 layers, 24.0 MB state) ===");
        for &tt in &[1i32, 4, 64] {
            for &fused in &[false, true] {
                for _ in 0..2 {
                    for l in 0..n_layers {
                        let s_ptr = d_states.as_u64() + (l * s_floats * 4) as u64;
                        if fused {
                            k.gdp_recurrent_scan_gated(buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(), buf_dtb.as_u64(), buf_alog.as_u64(), s_ptr, d_on.as_u64(), 0, buf_og.as_u64(), buf_nw.as_u64(), tt, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, (h_v * 4) as i32, (h_v * d_v) as i32, false, -1e9, 1e-6, 0, 0, 0, &st).unwrap();
                        } else {
                            k.gdp_recurrent_scan(buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(), buf_dtb.as_u64(), buf_alog.as_u64(), s_ptr, d_o.as_u64(), tt, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, (h_v * 4) as i32, false, -1e9, 0, 0, 0, &st).unwrap();
                            k.gdp_rmsnorm_gated(d_o.as_u64(), buf_og.as_u64(), buf_nw.as_u64(), d_on.as_u64(), tt, h_v as i32, d_v as i32, (h_v * d_v) as i32, 1e-6, &st).unwrap();
                        }
                    }
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..8 {
                    for l in 0..n_layers {
                        let s_ptr = d_states.as_u64() + (l * s_floats * 4) as u64;
                        if fused {
                            k.gdp_recurrent_scan_gated(buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(), buf_dtb.as_u64(), buf_alog.as_u64(), s_ptr, d_on.as_u64(), 0, buf_og.as_u64(), buf_nw.as_u64(), tt, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, (h_v * 4) as i32, (h_v * d_v) as i32, false, -1e9, 1e-6, 0, 0, 0, &st).unwrap();
                        } else {
                            k.gdp_recurrent_scan(buf_q.as_u64(), buf_k.as_u64(), buf_v.as_u64(), buf_dl.as_u64(), buf_bl.as_u64(), buf_dtb.as_u64(), buf_alog.as_u64(), s_ptr, d_o.as_u64(), tt, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, (h_v * 4) as i32, false, -1e9, 0, 0, 0, &st).unwrap();
                            k.gdp_rmsnorm_gated(d_o.as_u64(), buf_og.as_u64(), buf_nw.as_u64(), d_on.as_u64(), tt, h_v as i32, d_v as i32, (h_v * d_v) as i32, 1e-6, &st).unwrap();
                        }
                    }
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let ms32 = ev1.elapsed_ms(&ev0).unwrap() / 8.0;
                println!("  GDP T={tt:2} fused={fused:5}: {ms32:6.3} ms / 32 layers ({:.1} us/layer)", ms32 * 1000.0 / (n_layers as f32));
            }
        }
    }

    // Phase 5: Iteration-4 Decode KW=4/2/hiocc + M=27 b32n32/b16n32 + Flash-MQA + BF16x2 Gate
    {
        let kk = 3072usize;
        let max_n = 20016usize;
        let w_big = make_synthetic_sk_matrix(WeightFmt::S8K, max_n, kk, &mut rng);
        let mut w_big_w32 = w_big;
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_big_w32, max_n, kk));
        let d_wb = DevBuf::from_slice(&w_big_w32).unwrap();
        let max_m = 32usize;
        let d_q0 = DevBuf::<i8>::alloc_zeroed(max_m * kk).unwrap();
        let d_q1 = DevBuf::<i8>::alloc_zeroed(max_m * kk).unwrap();
        let d_d0 = DevBuf::<f32>::alloc_zeroed(max_m * (kk / 64)).unwrap();
        let d_d1 = DevBuf::<f32>::alloc_zeroed(max_m * (kk / 64)).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * kk };
        let d_y = DevBuf::<f32>::alloc(max_m * max_n).unwrap();

        println!("\n=== Phase 5A: S8K_W32 Decode M=1,4,6 across N=512..12288 (K={kk}) ===");
        for &nn in &[512usize, 768, 1536, 3072, 4096, 12288] {
            for &m in &[1i32, 4, 6] {
                let mut line = format!("  N={nn:5} M={m}:");
                let vars: &[(u32, &str)] = if nn <= 1024 {
                    &[(0, "kw1"), (9, "kw2"), (10, "kw4"), (11, "hiocc")]
                } else {
                    &[(0, "kw1"), (9, "kw2"), (10, "kw4")]
                };
                for &(v, nm) in vars {
                    if v == 0 && m == 6 { continue; }
                    for _ in 0..5 {
                        k.linear_s8k_w32_preq_variant(d_wb.as_u64(), nn as i32, kk as i32, &q8, d_y.as_u64(), m, true, v, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    ev0.record(&st).unwrap();
                    for _ in 0..40 {
                        k.linear_s8k_w32_preq_variant(d_wb.as_u64(), nn as i32, kk as i32, &q8, d_y.as_u64(), m, true, v, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                    line.push_str(&format!("  {nm}={us:5.1}us"));
                }
                println!("{line}");
            }
        }

        println!("\n=== Phase 5B: S8K_W32 WMMA M=16, 27 across N=768, 3072, 4096, 20016 (K={kk}) ===");
        for &nn in &[768usize, 3072, 4096, 20016] {
            for &m in &[16i32, 27] {
                for &two_term in &[false, true] {
                    let mut line = format!("  N={nn:5} M={m:2} 2t={two_term:5}:");
                    for &(v, nm) in &[(6u32, "b16n128"), (5, "b32n128"), (4, "b32n64"), (7, "b32n32"), (8, "b16n32")] {
                        for _ in 0..3 {
                            k.linear_s8k_w32_preq_variant(d_wb.as_u64(), nn as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, v, &st).unwrap();
                        }
                        st.synchronize().unwrap();
                        ev0.record(&st).unwrap();
                        for _ in 0..25 {
                            k.linear_s8k_w32_preq_variant(d_wb.as_u64(), nn as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, v, &st).unwrap();
                        }
                        ev1.record(&st).unwrap();
                        ev1.synchronize().unwrap();
                        let us = (ev1.elapsed_ms(&ev0).unwrap() / 25.0) * 1000.0;
                        line.push_str(&format!(" {nm}={us:5.1}us"));
                    }
                    println!("{line}");
                }
            }
        }
    }

    // Phase 5C: BF16x2 Gate [512, 3072] vs F32
    {
        let n = 512usize;
        let kk = 3072usize;
        let max_m = 256usize;
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let d_wf32 = DevBuf::from_slice(&wf32).unwrap();
        let mut wraw = vec![0u8; n * kk * 4];
        for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) {
            dst.copy_from_slice(&f.to_le_bytes());
        }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wbf = DevBuf::from_slice(&wraw).unwrap();
        let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_y = DevBuf::<f32>::alloc(max_m * n).unwrap();
        println!("\n=== Phase 5C: Gate [512, 3072] F32 vs BF16x2 GEMV/WMMA ===");
        for &m in &[1i32, 4, 27, 256] {
            for _ in 0..3 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..20 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f32 = (ev1.elapsed_ms(&ev0).unwrap() / 20.0) * 1000.0;

            for _ in 0..3 {
                k.linear_bf16x2_wmma(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..20 {
                k.linear_bf16x2_wmma(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_bf = (ev1.elapsed_ms(&ev0).unwrap() / 20.0) * 1000.0;
            println!("  Gate M={m:3}: F32={us_f32:6.1} us  BF16x2={us_bf:6.1} us  ({:.2}x)", us_f32 / us_bf);
        }
    }

    // Phase 5D: Flash-MQA vs Sparse-MQA (FP8 paged KV, head_dim=256, n_heads=16)
    {
        let n_heads = 16usize;
        let head_dim = 256usize;
        let topk = 2048usize;
        let max_ctx = 4096usize;
        let max_t = 256usize;
        let d_kq = DevBuf::<u8>::alloc_zeroed(max_ctx * head_dim).unwrap();
        let d_ks = DevBuf::<f32>::alloc_zeroed(max_ctx * 2).unwrap();
        let d_vq = DevBuf::<u8>::alloc_zeroed(max_ctx * head_dim).unwrap();
        let d_vs = DevBuf::<f32>::alloc_zeroed(max_ctx * 2).unwrap();
        let d_kqp = DevBuf::from_slice(&[d_kq.as_u64()]).unwrap();
        let d_ksp = DevBuf::from_slice(&[d_ks.as_u64()]).unwrap();
        let d_vqp = DevBuf::from_slice(&[d_vq.as_u64()]).unwrap();
        let d_vsp = DevBuf::from_slice(&[d_vs.as_u64()]).unwrap();
        let kv = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_vqp.as_u64(), v_s_pages: d_vsp.as_u64() };
        let d_q = DevBuf::<f32>::alloc_zeroed(max_t * n_heads * head_dim).unwrap();
        let d_out = DevBuf::<f32>::alloc(max_t * n_heads * head_dim).unwrap();
        let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(max_t, n_heads, head_dim)).unwrap();
        let tids: Vec<i32> = (0..max_t * topk).map(|i| (i % 3800) as i32).collect();
        let d_tidx = DevBuf::from_slice(&tids).unwrap();
        println!("\n=== Phase 5D: Flash-MQA vs Sparse-MQA (FP8, 16x256) ===");
        for &(t, sp_pos, tag) in &[(64i32, 0i32, "dense_64  "), (256, 256, "dense_256 "), (16, 2500, "sparse_16 "), (64, 2500, "sparse_64 ")] {
            for _ in 0..3 {
                k.sparse_mqa_attn_paged_fp8(d_q.as_u64(), &kv, d_tidx.as_u64(), d_out.as_u64(), d_part.as_u64(), t, sp_pos, 16, 256, 4096, topk as i32, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..10 {
                k.sparse_mqa_attn_paged_fp8(d_q.as_u64(), &kv, d_tidx.as_u64(), d_out.as_u64(), d_part.as_u64(), t, sp_pos, 16, 256, 4096, topk as i32, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let ms_sp = ev1.elapsed_ms(&ev0).unwrap() / 10.0;

            for _ in 0..3 {
                k.flash_mqa_paged_fp8(d_q.as_u64(), &kv, d_tidx.as_u64(), d_out.as_u64(), d_part.as_u64(), t, sp_pos, 16, 256, 4096, topk as i32, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..10 {
                k.flash_mqa_paged_fp8(d_q.as_u64(), &kv, d_tidx.as_u64(), d_out.as_u64(), d_part.as_u64(), t, sp_pos, 16, 256, 4096, topk as i32, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let ms_fl = ev1.elapsed_ms(&ev0).unwrap() / 10.0;
            println!("  MQA {tag} (start={sp_pos:4}): sparse={ms_sp:6.3} ms  flash={ms_fl:6.3} ms  ({:.2}x)", ms_sp / ms_fl);
        }
    }

    // Phase 5E: Iter-5 MoE Nano-Shape WMMA + W2 SDOT4 (16 GPU experts [768->2048->768], ~12 MB)
    {
        let e_cnt = 16usize;
        let gpu_experts = 16usize;
        let topk = 10usize;
        let latent = 768usize;
        let inter = 2048usize;
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_experts * exp_b];
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 32usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let d_z = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
        let d_out = DevBuf::<f32>::alloc(max_tc * latent).unwrap();
        println!("\n=== Phase 5E: Iter-5 Nano MoE S2K_W32 [768->2048->768] (16 GPU exp) ===");
        for &tc in &[1usize, 4, 16, 32] {
            let p = tc * topk;
            let mut tidx = vec![0i32; p];
            let tw = vec![0.1f32; p];
            for t in 0..tc {
                for ki in 0..topk {
                    tidx[t * topk + ki] = ((t * topk + ki) % gpu_experts) as i32;
                }
            }
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            for &use_wmma in &[false, true] {
                for _ in 0..5 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, use_wmma, false, false, true, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..30 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, use_wmma, false, false, true, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
                println!("  MoE [768->2048] tc={tc:2} wmma={use_wmma:5}: {us:6.1} us/layer");
            }
        }
    }

    // Phase 5F: Iter-5 GDP Prefill (k_hh=3, R_WAVE=1) + Decode Fusions
    {
        println!("\n=== Phase 5F: Iter-5 GDP Prefill & Decode Fusions ===");
        let h_qk = 16usize;
        let h_v = 16usize;
        let k_hh = 3usize;
        let d_k = 128usize;
        let d_v = 128usize;
        let c_q = h_qk * d_k;
        let c_k = h_qk * k_hh * d_k;
        let c_v = h_v * k_hh * d_v;
        let max_t = 128usize;
        let d_src = DevBuf::<f32>::alloc_zeroed(max_t * (c_q + c_k + c_v + h_v * 3)).unwrap();
        let d_sq = DevBuf::<f32>::alloc_zeroed(3 * c_q).unwrap();
        let d_sk = DevBuf::<f32>::alloc_zeroed(3 * c_k).unwrap();
        let d_sv = DevBuf::<f32>::alloc_zeroed(3 * c_v).unwrap();
        let d_wq = DevBuf::<f32>::alloc_zeroed(4 * c_q).unwrap();
        let d_wk = DevBuf::<f32>::alloc_zeroed(4 * c_k).unwrap();
        let d_wv = DevBuf::<f32>::alloc_zeroed(4 * c_v).unwrap();
        let d_oq = DevBuf::<f32>::alloc(max_t * c_q).unwrap();
        let d_ok = DevBuf::<f32>::alloc(max_t * c_k).unwrap();
        let d_ov = DevBuf::<f32>::alloc(max_t * c_v).unwrap();
        let d_s = DevBuf::<f32>::alloc_zeroed(h_v * d_v * d_k).unwrap();
        let d_o = DevBuf::<f32>::alloc(max_t * h_v * d_v).unwrap();
        let d_on = DevBuf::<f32>::alloc(max_t * h_v * d_v).unwrap();
        let d_dt = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        let d_al = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        let d_nw = DevBuf::<f32>::alloc_zeroed(d_v).unwrap();
        let src_stride = (c_q + c_k + c_v + h_v * 3) as i32;
        for &t in &[1i32, 4, 27, 64, 128] {
            for _ in 0..3 {
                k.gdp_conv_silu_l2norm(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride, d_sq.as_u64(), d_sk.as_u64(), d_sv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), t, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32, 1.0, 1e-6, 0, 0, 0, 0, 0, &st).unwrap();
                k.gdp_recurrent_scan(d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_src.as_u64(), d_src.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_s.as_u64(), d_o.as_u64(), t, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride, false, 0.0, 0, 0, 0, &st).unwrap();
                k.gdp_rmsnorm_gated(d_o.as_u64(), d_src.as_u64(), d_nw.as_u64(), d_on.as_u64(), t, h_v as i32, d_v as i32, src_stride, 1e-6, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..20 {
                k.gdp_conv_silu_l2norm(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride, d_sq.as_u64(), d_sk.as_u64(), d_sv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), t, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32, 1.0, 1e-6, 0, 0, 0, 0, 0, &st).unwrap();
                k.gdp_recurrent_scan(d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_src.as_u64(), d_src.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_s.as_u64(), d_o.as_u64(), t, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride, false, 0.0, 0, 0, 0, &st).unwrap();
                k.gdp_rmsnorm_gated(d_o.as_u64(), d_src.as_u64(), d_nw.as_u64(), d_on.as_u64(), t, h_v as i32, d_v as i32, src_stride, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_fused = (ev1.elapsed_ms(&ev0).unwrap() / 20.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..20 {
                k.gdp_conv_silu_update_all(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride, d_sq.as_u64(), d_sk.as_u64(), d_sv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), t, c_q as i32, c_k as i32, c_v as i32, 0, 0, 0, 0, 0, &st).unwrap();
                k.gdp_l2_norm_qk(d_oq.as_u64(), d_ok.as_u64(), (t as usize * h_qk) as i32, (t as usize * h_qk * k_hh) as i32, d_k as i32, 1.0, 1e-6, &st).unwrap();
                k.gdp_recurrent_scan(d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_src.as_u64(), d_src.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_s.as_u64(), d_o.as_u64(), t, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride, false, 0.0, 0, 0, 0, &st).unwrap();
                k.gdp_rmsnorm_gated(d_o.as_u64(), d_src.as_u64(), d_nw.as_u64(), d_on.as_u64(), t, h_v as i32, d_v as i32, src_stride, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_sep = (ev1.elapsed_ms(&ev0).unwrap() / 20.0) * 1000.0;
            println!("  GDP full (k_hh=3) T={t:3}: unfused_conv={us_sep:6.1} us  iter5={us_fused:6.1} us");
        }

        let d_dim = 3072usize;
        let s_dim = 4usize;
        let n_up = 4096usize;
        let d_st0 = DevBuf::<f32>::alloc_zeroed(4 * s_dim * d_dim).unwrap();
        let d_st1 = DevBuf::<f32>::alloc_zeroed(4 * s_dim * d_dim).unwrap();
        let d_ua = DevBuf::<f32>::alloc_zeroed(4 * d_dim).unwrap();
        let d_wl = DevBuf::<f32>::alloc_zeroed(4 * s_dim).unwrap();
        let d_rl = DevBuf::<f32>::alloc_zeroed(4 * s_dim).unwrap();
        let d_nwm = DevBuf::<f32>::alloc_zeroed(d_dim).unwrap();
        let d_nw_sc = DevBuf::<f32>::alloc_zeroed(d_dim).unwrap();
        let d_q0 = DevBuf::<i8>::alloc(4 * n_up).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(4 * n_up).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(4 * n_up / 64).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(4 * n_up / 64).unwrap();
        let q8_main = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: 4 * n_up };
        let d_sc_q0 = DevBuf::<i8>::alloc(4 * d_dim).unwrap();
        let d_sc_q1 = DevBuf::<i8>::alloc(4 * d_dim).unwrap();
        let d_sc_d0 = DevBuf::<f32>::alloc(4 * d_dim / 64).unwrap();
        let d_sc_d1 = DevBuf::<f32>::alloc(4 * d_dim / 64).unwrap();
        let q8_sc = SkQ8ActScratch { q0: d_sc_q0.as_u64(), q1: d_sc_q1.as_u64(), d0: d_sc_d0.as_u64(), d1: d_sc_d1.as_u64(), cap_elems: 4 * d_dim };
        let d_yq0 = DevBuf::<i8>::alloc(4 * n_up).unwrap();
        let d_yq1 = DevBuf::<i8>::alloc(4 * n_up).unwrap();
        let d_yd0 = DevBuf::<f32>::alloc(4 * n_up / 64).unwrap();
        let d_yd1 = DevBuf::<f32>::alloc(4 * n_up / 64).unwrap();
        let q8_out = SkQ8ActScratch { q0: d_yq0.as_u64(), q1: d_yq1.as_u64(), d0: d_yd0.as_u64(), d1: d_yd1.as_u64(), cap_elems: 4 * n_up };
        let d_yf = DevBuf::<f32>::alloc(4 * n_up).unwrap();
        let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n_up, d_dim, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n_up, d_dim));
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        for &m in &[1i32, 4] {
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.wide_write(d_st0.as_u64(), d_st1.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), m, s_dim as i32, d_dim as i32, 0.99, &st).unwrap();
                k.wide_read_rmsnorm_q8(d_st1.as_u64(), d_rl.as_u64(), d_nwm.as_u64(), 0, &q8_main, m, s_dim as i32, d_dim as i32, 1e-6, true, false, &st).unwrap();
                k.wide_read_rmsnorm_q8(d_st1.as_u64(), d_rl.as_u64(), d_nw_sc.as_u64(), 0, &q8_sc, m, s_dim as i32, d_dim as i32, 1e-6, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_u = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.wide_write_rmsnorm_q8(d_st0.as_u64(), d_st1.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.99, d_rl.as_u64(), d_nwm.as_u64(), 0, &q8_main, true, false, d_rl.as_u64(), d_nw_sc.as_u64(), 0, Some(&q8_sc), true, false, m, s_dim as i32, d_dim as i32, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            println!("  wide_write_rmsnorm_q8 (+early_moe) M={m}: 3-launch={us_u:5.1} us -> 1-launch={us_f:5.1} us ({:.2}x)", us_u / us_f);

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n_up as i32, d_dim as i32, &q8_main, d_yf.as_u64(), m, false, true, &st).unwrap();
                k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &q8_out, m, n_up as i32, 7.0, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_lu = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n_up as i32, d_dim as i32, &q8_main, &q8_out, 0, m, 7.0, true, false, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_lf = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            println!("  s8k_w32_relu2_fwht_q8 [4096x3072]    M={m}: 2-launch={us_lu:5.1} us -> 1-launch={us_lf:5.1} us ({:.2}x)", us_lu / us_lf);
        }
    }

    // Phase 5E.2: Nano-Exact Sparse Verify [768->4096->768] S2K MoE (211 GPU exp, cv=1..4)
    {
        println!("\n=== Phase 5E.2: Nano Sparse Verify [768->4096->768] (211 GPU exp, 12 physical slots) ===");
        let e_cnt = 512usize;
        let gpu_experts = 211usize;
        let phys_slots = 12usize;
        let topk = 10usize;
        let latent = 768usize;
        let inter = 4096usize;
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; phys_slots * exp_b];
        for s in 0..phys_slots {
            let off = s * exp_b;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
        }
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = (e % phys_slots) * exp_b;
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 8usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let d_z = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
        let d_out = DevBuf::<f32>::alloc(max_tc * latent).unwrap();
        for &tc in &[1usize, 4, 7] {
            let p = tc * topk;
            let mut tidx = vec![0i32; p];
            let tw = vec![0.1f32; p];
            // Realistic Nano verify hit profile (~40-50% GPU hit rate, mixing cv=1..2 and cv=3..4 hot experts)
            for t in 0..tc {
                tidx[t * topk] = 0; // cv = tc (WMMA at tc>=4)
                tidx[t * topk + 1] = 1; // cv = tc
                tidx[t * topk + 2] = if t < 3 { 2 } else { 20 + t as i32 }; // cv=3 at tc>=4
                for ki in 3..5 {
                    tidx[t * topk + ki] = (30 + t * 2 + ki) as i32; // cv=1
                }
                for ki in 5..topk {
                    tidx[t * topk + ki] = (250 + t * 5 + ki) as i32; // CPU experts
                }
            }
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            for &use_wmma in &[false, true] {
                for _ in 0..5 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, use_wmma, false, false, true, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, use_wmma, false, false, true, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                println!("  NanoMoE [768->4096] tc={tc} wmma={use_wmma:5}: {us:6.1} us/layer ({:5.2} ms x 28L)", us * 28.0 / 1000.0);
            }
        }
    }

    // Phase 5F.2: Nano-Exact GDP (H=24, D_k=128, D_v=64, K_hh=3) Scan R_WAVE=1 vs R_WAVE=2 & Conv
    {
        println!("\n=== Phase 5F.2: Nano-Exact GDP (H=24, D_k=128, D_v=64, K_hh=3) ===");
        let (h_qk, h_v, k_hh, d_k, d_v) = (24usize, 24usize, 3usize, 128usize, 64usize);
        let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
        let src_stride = c_q + c_k + c_v + h_v * d_v + h_v * k_hh + h_v;
        let max_t = 128usize;
        let d_src = DevBuf::<f32>::alloc_zeroed(max_t * src_stride).unwrap();
        let d_sq = DevBuf::<f32>::alloc_zeroed(3 * c_q).unwrap();
        let d_sk = DevBuf::<f32>::alloc_zeroed(3 * c_k).unwrap();
        let d_sv = DevBuf::<f32>::alloc_zeroed(3 * c_v).unwrap();
        let d_wq = DevBuf::<f32>::alloc_zeroed(4 * c_q).unwrap();
        let d_wk = DevBuf::<f32>::alloc_zeroed(4 * c_k).unwrap();
        let d_wv = DevBuf::<f32>::alloc_zeroed(4 * c_v).unwrap();
        let d_oq = DevBuf::<f32>::alloc(max_t * c_q).unwrap();
        let d_ok = DevBuf::<f32>::alloc(max_t * c_k).unwrap();
        let d_ov = DevBuf::<f32>::alloc(max_t * c_v).unwrap();
        let d_s = DevBuf::<f32>::alloc_zeroed(h_v * d_v * d_k).unwrap();
        let d_o = DevBuf::<f32>::alloc(max_t * h_v * d_v).unwrap();
        let d_dt = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        let d_al = DevBuf::<f32>::alloc_zeroed(h_v).unwrap();
        for &t in &[1i32, 4, 15, 16, 27, 64, 128] {
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.gdp_conv_silu_update_all(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32, d_sq.as_u64(), d_sk.as_u64(), d_sv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), t, c_q as i32, c_k as i32, c_v as i32, 0, 0, 0, 0, 0, &st).unwrap();
                k.gdp_l2_norm_qk(d_oq.as_u64(), d_ok.as_u64(), (t as usize * h_qk) as i32, (t as usize * h_qk * k_hh) as i32, d_k as i32, 1.0, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_conv_unfused = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.gdp_conv_silu_l2norm(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32, d_sq.as_u64(), d_sk.as_u64(), d_sv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), t, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32, 1.0, 1e-6, 0, 0, 0, 0, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_conv_fused = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.gdp_recurrent_scan_with_rw(d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_src.as_u64(), d_src.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_s.as_u64(), d_o.as_u64(), t, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride as i32, false, 0.0, 0, 0, 0, 2, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_rw2 = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.gdp_recurrent_scan_with_rw(d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_src.as_u64(), d_src.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_s.as_u64(), d_o.as_u64(), t, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride as i32, false, 0.0, 0, 0, 0, 1, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_rw1 = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            println!("  NanoGDP T={t:3}: conv unfused={us_conv_unfused:5.1} vs fused={us_conv_fused:5.1} us | scan rw2={us_rw2:5.1} vs rw1={us_rw1:5.1} us");
        }
    }

    // Phase 5G: Nano Trunk S8K GEMV Bandwidth Breakdown (<52 MB VRAM) vs Large Streaming Head
    {
        println!("\n=== Phase 5G: Nano Trunk S8K W32 Bandwidth by Matrix Size ===");
        let sb = WeightFmt::S8K.sk_superblock_bytes();
        for &(n, kk, two_term) in &[
            (3072usize, 768usize, false),
            (3072, 3072, false),
            (3072, 3072, true),
            (4096, 3072, false),
            (9984, 3072, false),
            (16384, 3072, false),
        ] {
            let bytes = n * (kk / 256) * sb;
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let d_q0 = DevBuf::<i8>::alloc_zeroed(4 * kk).unwrap();
            let d_q1 = DevBuf::<i8>::alloc_zeroed(4 * kk).unwrap();
            let d_d0 = DevBuf::<f32>::alloc_zeroed(4 * (kk / 64)).unwrap();
            let d_d1 = DevBuf::<f32>::alloc_zeroed(4 * (kk / 64)).unwrap();
            let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: 4 * kk };
            let d_y = DevBuf::<f32>::alloc(4 * n).unwrap();
            for &m in &[1i32, 4] {
                for _ in 0..5 {
                    k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m, two_term, true, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                let gbps = (bytes as f64) / ((us as f64) * 1e3);
                println!("  S8K_W32 [{n:5}x{kk:4}] 2t={two_term:5} M={m} ({:5.1} MB): {us:5.1} us ({gbps:5.1} GB/s)", bytes as f64 / (1024.0 * 1024.0));
            }
        }
    }

    // Phase 6: Iteration-6 RX 9070 XT Tuning Crossovers (< 64 MB VRAM per block)
    {
        println!("\n=== Phase 6A: Gate [512, 3072] New LDS BF16x2 GEMV & b16n64 vs b16n32 ===");
        let (n, kk, max_m) = (512usize, 3072usize, 32usize);
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let d_wf32 = DevBuf::from_slice(&wf32).unwrap();
        let mut wraw = vec![0u8; n * kk * 4];
        for (dst, &f) in wraw.chunks_exact_mut(4).zip(wf32.iter()) {
            dst.copy_from_slice(&f.to_le_bytes());
        }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wbf = DevBuf::from_slice(&wraw).unwrap();
        let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_y = DevBuf::<f32>::alloc(max_m * n).unwrap();
        for &m in &[1i32, 2, 4, 8] {
            for _ in 0..5 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f32 = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;

            for _ in 0..5 {
                k.linear_bf16x2_gemv(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.linear_bf16x2_gemv(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_bf = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            println!("  Gate M={m:2}: F32={us_f32:6.1} us  BF16x2_LDS={us_bf:6.1} us ({:.2}x)", us_f32 / us_bf);
        }
        for &m in &[16i32, 27] {
            let mut times = [0.0f32; 7];
            for _ in 0..5 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..30 {
                k.linear_sk(WeightFmt::F32, d_wf32.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_y.as_u64(), m, false, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            times[0] = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            for (vi, var) in [0u32, 1, 2, 3, 4, 5].into_iter().enumerate() {
                for _ in 0..5 {
                    k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, var, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..30 {
                    k.linear_bf16x2_wmma_variant(d_wbf.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, var, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                times[vi + 1] = (ev1.elapsed_ms(&ev0).unwrap() / 30.0) * 1000.0;
            }
            println!(
                "  Gate M={m:2}: F32={:5.1}us b16n64={:5.1}us b16n32={:5.1}us b32n64={:5.1}us splitk={:5.1}us lds_n4k512={:5.1}us lds_n4k256={:5.1}us",
                times[0], times[1], times[2], times[3], times[4], times[5], times[6]
            );
        }
    }

    {
        println!("\n=== Phase 6B: S8K_W32 KW clamp, >=16MB _nt, relu2_fwht_q8 KW=2 & shortlist NT ===");
        let sb = WeightFmt::S8K.sk_superblock_bytes();
        let time_s8k_var = |w: u64, n: usize, kk: usize, q8: &SkQ8ActScratch, y: u64, m: i32, two_term: bool, var: Option<u32>| -> f32 {
            let run_one = || {
                match var {
                    None => k.linear_sk_preq_w32(WeightFmt::S8K, w, n as i32, kk as i32, q8, y, m, two_term, true, &st).unwrap(),
                    Some(v) => k.linear_s8k_w32_preq_variant(w, n as i32, kk as i32, q8, y, m, two_term, v, &st).unwrap(),
                }
            };
            for _ in 0..5 { run_one(); }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 { run_one(); }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0
        };

        // 1) [3072 x 768] KW clamp check
        {
            let (n, kk) = (3072usize, 768usize);
            let bytes = n * (kk / 256) * sb;
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let qin = OwnedQ8Scratch::alloc(4 * kk);
            let d_y = DevBuf::<f32>::alloc(4 * n).unwrap();
            for &m in &[1i32, 4] {
                let us = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, None);
                let us_kw1 = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(0));
                let us_kw2 = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(9));
                let us_kw4 = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(10));
                println!("  [3072x768] M={m}: disp={us:5.1}us ({:5.1} GB/s) | kw1={us_kw1:5.1}us  kw2={us_kw2:5.1}us  kw4={us_kw4:5.1}us", (bytes as f64) / ((us as f64) * 1e3));
            }
        }
        // 2) [6144 x 3072] (>= 16 MB) _nt vs temporal vs kw2 & WMMA
        {
            let (n, kk) = (6144usize, 3072usize);
            let bytes = n * (kk / 256) * sb;
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let qin = OwnedQ8Scratch::alloc(32 * kk);
            let d_y = DevBuf::<f32>::alloc(32 * n).unwrap();
            for &m in &[1i32, 2, 4, 5, 6, 8] {
                let us_disp = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, None);
                let us_t1 = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(0));
                let us_nt = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(1));
                let us_kw2 = if m != 5 { time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(9)) } else { 0.0 };
                let gbps_nt = (bytes as f64) / ((us_nt as f64) * 1e3);
                println!("  [6144x3072] 1t M={m}: disp={us_disp:5.1}us  tmp={us_t1:5.1}us  nt={us_nt:5.1}us ({gbps_nt:5.1} GB/s)  kw2={us_kw2:5.1}us");
            }
            for &m in &[16i32, 27] {
                let us_disp = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, None);
                let us_b16nt = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(12));
                let us_b32t = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(5));
                let us_b32nt = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(13));
                println!("  [6144x3072] 1t M={m:2}: disp={us_disp:5.1}us  b16n128_nt={us_b16nt:5.1}us  b32n128={us_b32t:5.1}us  b32n128_nt={us_b32nt:5.1}us");
            }
        }
        // 3) [12288 x 3072] (n > 8192) WMMA _nt vs temporal
        {
            let (n, kk) = (12288usize, 3072usize);
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let qin = OwnedQ8Scratch::alloc(64 * kk);
            let d_y = DevBuf::<f32>::alloc(64 * n).unwrap();
            for &(m, tv, nv, tag) in &[(16i32, 6u32, 12u32, "b16n128"), (27, 5, 13, "b32n128"), (64, 3, 14, "b64n128")] {
                let us_t = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(tv));
                let us_nt = time_s8k_var(d_w.as_u64(), n, kk, &qin.scratch, d_y.as_u64(), m, false, Some(nv));
                println!("  [12288x3072] M={m:2} {tag}: tmp={us_t:5.1}us  nt={us_nt:5.1}us");
            }
        }
        // 4) [4096 x 3072] relu2_fwht_q8 finalized dispatch (KW=1 for M<=4, KW=2 for M=5..8 yf=0, unfused for M=5..8 yf!=0) vs manual unfused
        {
            let (n, kk) = (4096usize, 3072usize);
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let qin = OwnedQ8Scratch::alloc(8 * kk);
            let qout = OwnedQ8Scratch::alloc(8 * n);
            let d_yf = DevBuf::<f32>::alloc(8 * n).unwrap();
            for &m in &[1i32, 2, 4, 5] {
                for &(tag, yf_arg) in &[("yf=0 ", 0u64), ("yf!=0", d_yf.as_u64())] {
                    for _ in 0..5 {
                        k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n as i32, kk as i32, &qin.scratch, &qout.scratch, yf_arg, m, 16.0, true, false, false, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    ev0.record(&st).unwrap();
                    for _ in 0..40 {
                        k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n as i32, kk as i32, &qin.scratch, &qout.scratch, yf_arg, m, 16.0, true, false, false, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                    print!("  [4096x3072] relu2_fwht_q8 M={m} {tag}: {us:5.1}us |");
                }
                for _ in 0..5 {
                    k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &qin.scratch, d_yf.as_u64(), m, false, true, &st).unwrap();
                    k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &qout.scratch, m, n as i32, 16.0, true, false, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &qin.scratch, d_yf.as_u64(), m, false, true, &st).unwrap();
                    k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &qout.scratch, m, n as i32, 16.0, true, false, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_u = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                println!("  unfused={us_u:5.1}us");
            }
        }
        // 5) Shortlist NT [14336 x 3072] (12288 shortlist + 1024 extra)
        {
            let (vocab, dim, sn, n_extra) = (14336usize, 3072usize, 12288usize, 1024usize);
            let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
            assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, vocab, dim));
            let d_w = DevBuf::from_slice(&w_raw).unwrap();
            let qh = OwnedQ8Scratch::alloc(dim);
            let extra: Vec<i32> = (0..n_extra).map(|i| (i * 11 % vocab) as i32).collect();
            let d_ext = DevBuf::from_slice(&extra).unwrap();
            let m_tot = sn + n_extra;
            let d_sv = DevBuf::<f32>::alloc(m_tot).unwrap();
            let d_si = DevBuf::<i32>::alloc(m_tot).unwrap();
            let d_st1 = DevBuf::<LogitCand>::alloc(((m_tot + 4095) / 4096) * 256).unwrap();
            let d_top = DevBuf::<LogitCand>::alloc(256).unwrap();
            for &two_term in &[false, true] {
                for _ in 0..5 {
                    k.logits_shortlist_top256_w32(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sn as i32, d_ext.as_u64(), n_extra as i32, 0, &qh.scratch, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.logits_shortlist_top256_w32(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sn as i32, d_ext.as_u64(), n_extra as i32, 0, &qh.scratch, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), 0, 0, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
                println!("  shortlist_w32 NT ({sn}+{n_extra} x {dim}) 2t={two_term}: {us:5.1} us");
            }
        }
    }

    {
        println!("\n=== Phase 6C: MoE tc=16 SDOT4 vs WMMA crossover (cv=3..12) + W1/W2 verify ===");
        let (e_cnt, gpu_experts, phys_slots, topk, latent, inter) = (512usize, 211usize, 12usize, 8usize, 768usize, 4096usize);
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; phys_slots * exp_b];
        for s in 0..phys_slots {
            let off = s * exp_b;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
        }
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = (e % phys_slots) * exp_b;
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 16usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(max_tc * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(max_p * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let d_z = DevBuf::<f32>::alloc_zeroed(max_tc * latent).unwrap();
        let d_out = DevBuf::<f32>::alloc(max_tc * latent).unwrap();

        for &cv in &[3usize, 4, 5, 6, 8, 12] {
            let p = max_tc * topk;
            let n_gpu_exp = p / cv;
            let mut tidx = vec![400i32; p];
            let tw = vec![0.125f32; p];
            // Assign each active GPU expert [0..n_gpu_exp) exactly `cv` distinct tokens (`n_gpu_exp >= topk=8` here).
            for t in 0..max_tc {
                for k_i in 0..topk {
                    let slot = t * topk + k_i;
                    if slot < n_gpu_exp * cv {
                        tidx[slot] = ((t * topk + k_i) % n_gpu_exp) as i32;
                    }
                }
            }
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let mut times = [0.0f32; 2];
            for (ui, &use_wmma) in [false, true].iter().enumerate() {
                for _ in 0..5 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), max_tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, false, false, use_wmma, true, false, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..40 {
                    k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), max_tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, false, false, use_wmma, true, false, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                times[ui] = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            }
            println!("  tc=16 uniform cv={cv:2} ({n_gpu_exp:2} gpu exp): sdot={:6.1}us  wmma={:6.1}us  speedup={:.2}x", times[0], times[1], times[0] / times[1]);
        }

        // Finalized NanoMoE tc=1 (6 gpu exp) and tc=4 (22 active exp, cv=1..3) verify latencies
        let nano_topk = 10usize;
        {
            let tidx1: Vec<i32> = (0..nano_topk).map(|i| if i < 6 { i as i32 } else { 250 + i as i32 }).collect();
            let tw1 = vec![0.1f32; nano_topk];
            let d_tidx1 = DevBuf::from_slice(&tidx1).unwrap();
            let d_tw1 = DevBuf::from_slice(&tw1).unwrap();
            for _ in 0..5 {
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx1.as_u64(), d_tw1.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), 1, e_cnt as i32, gpu_experts as i32, nano_topk as i32, latent as i32, inter as i32, 16.0, false, false, true, true, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx1.as_u64(), d_tw1.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), 1, e_cnt as i32, gpu_experts as i32, nano_topk as i32, latent as i32, inter as i32, 16.0, false, false, true, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            println!("  NanoMoE tc=1 (6 gpu exp): {us:6.1} us/layer ({:5.2} ms x 28L)", us * 28.0 / 1000.0);
        }
        {
            let mut tidx4 = vec![300i32; 4 * nano_topk];
            let mut hits = [0usize; 22];
            for t in 0..4usize {
                let mut k_i = 0usize;
                for e in 0..22usize {
                    let cap = if e < 2 { 3 } else if e < 6 { 2 } else { 1 };
                    let target_ok = if e < 2 { t < 3 } else if e < 6 { (t + e) % 2 == 0 } else { (e - 6) / 4 == t };
                    if target_ok && hits[e] < cap && k_i < nano_topk {
                        tidx4[t * nano_topk + k_i] = e as i32;
                        hits[e] += 1;
                        k_i += 1;
                    }
                }
            }
            let tw4 = vec![0.1f32; 4 * nano_topk];
            let d_tidx4 = DevBuf::from_slice(&tidx4).unwrap();
            let d_tw4 = DevBuf::from_slice(&tw4).unwrap();
            for _ in 0..5 {
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), 4, e_cnt as i32, gpu_experts as i32, nano_topk as i32, latent as i32, inter as i32, 16.0, false, false, true, true, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z.as_u64(), &bufs, d_out.as_u64(), 4, e_cnt as i32, gpu_experts as i32, nano_topk as i32, latent as i32, inter as i32, 16.0, false, false, true, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            println!("  NanoMoE tc=4 (22 exp, cv=1..3, kc768_nr1 w2=kc2048_kw1): {us:6.1} us/layer ({:5.2} ms x 28L)", us * 28.0 / 1000.0);
        }
    }

    {
        println!("\n=== Phase 6D: Attention Prep Fused & layernorm_fwht_q8 Speedup ===");
        let (kv_dim, attn_stride, dsa_heads, dsa_hdim, max_t, ctx_rows) = (512usize, 1280usize, 16usize, 128usize, 64usize, 128usize);
        let d_proj = DevBuf::<f32>::alloc_zeroed(max_t * attn_stride).unwrap();
        let d_iq = DevBuf::<f32>::alloc_zeroed(max_t * dsa_heads * dsa_hdim).unwrap();
        let d_lnw = DevBuf::<f32>::alloc_zeroed(dsa_hdim).unwrap();
        let d_lnb = DevBuf::<f32>::alloc_zeroed(dsa_hdim).unwrap();
        let d_tmp_ik = DevBuf::<f32>::alloc_zeroed(max_t * dsa_hdim).unwrap();
        let d_kq = DevBuf::<u8>::alloc_zeroed(ctx_rows * kv_dim).unwrap();
        let d_ks = DevBuf::<f32>::alloc_zeroed(ctx_rows * 4).unwrap();
        let d_vq = DevBuf::<u8>::alloc_zeroed(ctx_rows * kv_dim).unwrap();
        let d_vs = DevBuf::<f32>::alloc_zeroed(ctx_rows * 4).unwrap();
        let d_ikq = DevBuf::<u8>::alloc_zeroed(ctx_rows * dsa_hdim).unwrap();
        let d_iks = DevBuf::<f32>::alloc_zeroed(ctx_rows).unwrap();
        let d_kqp = DevBuf::from_slice(&[d_kq.as_u64()]).unwrap();
        let d_ksp = DevBuf::from_slice(&[d_ks.as_u64()]).unwrap();
        let d_vqp = DevBuf::from_slice(&[d_vq.as_u64()]).unwrap();
        let d_vsp = DevBuf::from_slice(&[d_vs.as_u64()]).unwrap();
        let d_ikqp = DevBuf::from_slice(&[d_ikq.as_u64()]).unwrap();
        let d_iksp = DevBuf::from_slice(&[d_iks.as_u64()]).unwrap();
        let kvp = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_vqp.as_u64(), v_s_pages: d_vsp.as_u64() };
        for &t in &[1i32, 4, 16, 64] {
            for _ in 0..5 {
                k.quant_kv_paged_fp8(d_proj.as_u64(), d_proj.as_u64() + (kv_dim * 4) as u64, attn_stride as i32, &kvp, t, kv_dim as i32, 0, &st).unwrap();
                k.layernorm(d_proj.as_u64() + (2 * kv_dim * 4) as u64, d_lnw.as_u64(), d_lnb.as_u64(), d_tmp_ik.as_u64(), t, dsa_hdim as i32, attn_stride as i32, 1e-5, &st).unwrap();
                k.quant_idxk_paged_fp8(d_tmp_ik.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), t, dsa_hdim as i32, 0, &st).unwrap();
                k.qdq_fp8_128_inplace(d_iq.as_u64(), t * (dsa_heads as i32), dsa_hdim as i32, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.quant_kv_paged_fp8(d_proj.as_u64(), d_proj.as_u64() + (kv_dim * 4) as u64, attn_stride as i32, &kvp, t, kv_dim as i32, 0, &st).unwrap();
                k.layernorm(d_proj.as_u64() + (2 * kv_dim * 4) as u64, d_lnw.as_u64(), d_lnb.as_u64(), d_tmp_ik.as_u64(), t, dsa_hdim as i32, attn_stride as i32, 1e-5, &st).unwrap();
                k.quant_idxk_paged_fp8(d_tmp_ik.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), t, dsa_hdim as i32, 0, &st).unwrap();
                k.qdq_fp8_128_inplace(d_iq.as_u64(), t * (dsa_heads as i32), dsa_hdim as i32, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_unfused = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;

            for _ in 0..5 {
                k.attn_prep_kv_idx_paged_fp8(d_proj.as_u64(), d_proj.as_u64() + (kv_dim * 4) as u64, attn_stride as i32, &kvp, kv_dim as i32, d_proj.as_u64() + (2 * kv_dim * 4) as u64, d_lnw.as_u64(), d_lnb.as_u64(), 1e-5, d_ikqp.as_u64(), d_iksp.as_u64(), d_iq.as_u64(), dsa_heads as i32, dsa_hdim as i32, t, 0, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.attn_prep_kv_idx_paged_fp8(d_proj.as_u64(), d_proj.as_u64() + (kv_dim * 4) as u64, attn_stride as i32, &kvp, kv_dim as i32, d_proj.as_u64() + (2 * kv_dim * 4) as u64, d_lnw.as_u64(), d_lnb.as_u64(), 1e-5, d_ikqp.as_u64(), d_iksp.as_u64(), d_iq.as_u64(), dsa_heads as i32, dsa_hdim as i32, t, 0, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_fused = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            println!("  attn_prep T={t:2}: unfused={us_unfused:5.1}us  fused={us_fused:5.1}us ({:.2}x)", us_unfused / us_fused);
        }

        let (d_ln, ln_stride) = (3072usize, 3072usize);
        let d_xln = DevBuf::<f32>::alloc_zeroed(max_t * ln_stride).unwrap();
        let d_wln = DevBuf::<f32>::alloc_zeroed(d_ln).unwrap();
        let d_bln = DevBuf::<f32>::alloc_zeroed(d_ln).unwrap();
        let d_fln = DevBuf::<f32>::alloc_zeroed(max_t * d_ln).unwrap();
        let qln = OwnedQ8Scratch::alloc(max_t * d_ln);
        for &t in &[1i32, 4, 16] {
            for _ in 0..5 {
                k.layernorm(d_xln.as_u64(), d_wln.as_u64(), d_bln.as_u64(), d_fln.as_u64(), t, d_ln as i32, ln_stride as i32, 1e-5, &st).unwrap();
                k.fwht64_quant_q8_g64(d_fln.as_u64(), &qln.scratch, t, d_ln as i32, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.layernorm(d_xln.as_u64(), d_wln.as_u64(), d_bln.as_u64(), d_fln.as_u64(), t, d_ln as i32, ln_stride as i32, 1e-5, &st).unwrap();
                k.fwht64_quant_q8_g64(d_fln.as_u64(), &qln.scratch, t, d_ln as i32, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_u = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            for _ in 0..5 {
                k.layernorm_fwht_q8(d_xln.as_u64(), d_wln.as_u64(), d_bln.as_u64(), 0, &qln.scratch, t, d_ln as i32, ln_stride as i32, 1e-5, true, false, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..40 {
                k.layernorm_fwht_q8(d_xln.as_u64(), d_wln.as_u64(), d_bln.as_u64(), 0, &qln.scratch, t, d_ln as i32, ln_stride as i32, 1e-5, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_f = (ev1.elapsed_ms(&ev0).unwrap() / 40.0) * 1000.0;
            println!("  layernorm_fwht_q8 D=3072 T={t:2}: unfused={us_u:5.1}us  fused={us_f:5.1}us ({:.2}x)", us_u / us_f);
        }
    }
}

// ---- Iteration-4 Comprehensive Parity Tests (< 64 MB VRAM) ----

#[test]
fn test_iter4_kw_decode_and_b32n32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x4455_6677_8899_aabb);

    let max_n = 3072usize;
    let kk = 1024usize;
    let max_m = 32usize;
    let mut w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, max_n, kk, &mut rng);
    assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_nat, max_n, kk));
    let d_w = DevBuf::from_slice(&w_nat).unwrap();

    let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_q0 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(max_m * (kk / 64)).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(max_m * (kk / 64)).unwrap();
    let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * kk };
    let d_ya = DevBuf::<f32>::alloc(max_m * max_n).unwrap();
    let d_yb = DevBuf::<f32>::alloc(max_m * max_n).unwrap();

    for &two_term in &[false, true] {
        k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, kk as i32, two_term, &st).unwrap();
        for &nn in &[512i32, 768, 1536, 3072] {
            for &m in &[1i32, 2, 3, 4, 5, 6, 7, 8] {
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), nn, kk as i32, &q8, d_ya.as_u64(), m, two_term, false, &st).unwrap();
                let mut ha = vec![0.0f32; (m as usize) * (nn as usize)];
                let mut hb = vec![0.0f32; (m as usize) * (nn as usize)];
                st.synchronize().unwrap();
                d_ya.copy_to_host(&mut ha).unwrap();
                for &var in &[9u32, 10, 11] {
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), nn, kk as i32, &q8, d_yb.as_u64(), m, two_term, var, &st).unwrap();
                    st.synchronize().unwrap();
                    d_yb.copy_to_host(&mut hb).unwrap();
                    let diff = max_abs_diff(&ha, &hb);
                    let cos = cosine_sim(&ha, &hb);
                    assert!(diff < 5e-4 && cos > 0.9999999, "S8K_W32 N={nn} M={m} 2t={two_term} var={var} diff={diff} cos={cos}");
                }
            }
            for &m in &[9i32, 16, 17, 27, 32] {
                let ref_var = if m <= 16 { 6u32 } else { 5u32 };
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), nn, kk as i32, &q8, d_ya.as_u64(), m, two_term, ref_var, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), nn, kk as i32, &q8, d_yb.as_u64(), m, two_term, true, &st).unwrap();
                st.synchronize().unwrap();
                let mut ha = vec![0.0f32; (m as usize) * (nn as usize)];
                let mut hb = vec![0.0f32; (m as usize) * (nn as usize)];
                d_ya.copy_to_host(&mut ha).unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                let diff = max_abs_diff(&ha, &hb);
                let cos = cosine_sim(&ha, &hb);
                assert!(diff < 5e-4 && cos > 0.9999999, "b16n32/b32n32 N={nn} M={m} 2t={two_term} vs ref diff={diff} cos={cos}");
            }
        }
    }
}

#[test]
fn test_iter4_bf16x2_wmma_gemv_and_moe_grid_cap() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x5566_7788_1122_3344);

    // 1) BF16x2 inplace pack + GEMV (hiocc & non-hiocc) + WMMA parity vs F32
    {
        let kk = 3072usize;
        let max_m = 80usize;
        for &n in &[512usize, 768] {
            let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.04, 0.04)).collect();
            let mut wbytes = vec![0u8; n * kk * 4];
            for (dst, &v) in wbytes.chunks_exact_mut(4).zip(wf32.iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            assert!(pack_f32_to_bf16x2_inplace(&mut wbytes, n, kk));
            let d_wf = DevBuf::from_slice(&wf32).unwrap();
            let d_wb = DevBuf::from_slice(&wbytes).unwrap();
            let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_yf = DevBuf::<f32>::alloc(max_m * n).unwrap();
            let d_yb = DevBuf::<f32>::alloc(max_m * n).unwrap();

            for &m in &[1i32, 2, 4, 6, 8, 9, 27, 32, 64, 80] {
                k.linear_sk(WeightFmt::F32, d_wf.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_yf.as_u64(), m, false, false, &st).unwrap();
                k.linear_bf16x2_wmma(d_wb.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_yb.as_u64(), m, &st).unwrap();
                st.synchronize().unwrap();
                let mut hf = vec![0.0f32; (m as usize) * n];
                let mut hb = vec![0.0f32; (m as usize) * n];
                d_yf.copy_to_host(&mut hf).unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                let diff = max_abs_diff(&hf, &hb);
                let cos = cosine_sim(&hf, &hb);
                assert!(diff < 5e-5 && cos > 0.9999999, "BF16x2 N={n} M={m} diff={diff} cos={cos}");
            }
        }
    }

    // 2) MoE WMMA grid-stride cap (> 256 tiles) parity vs sdot4
    {
        let gpu_e = 8usize;
        let latent = 256usize;
        let inter = 256usize;
        let fmt = WeightFmt::S2K;
        let sb = fmt.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_e * exp_b];
        for slot in 0..gpu_e {
            let off = slot * exp_b;
            let w1 = make_synthetic_sk_matrix(fmt, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(fmt, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(fmt, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
        }
        let e2 = 288usize;
        let topk2 = 10usize;
        let tc2 = 160usize;
        let p2 = tc2 * topk2;
        let mut descs2 = vec![GpuExpertDescDev::default(); e2];
        for eid in 0..e2 {
            let off = (eid % gpu_e) * exp_b;
            descs2[eid] = GpuExpertDescDev { code: fmt as i32 as u8, resident: 1, layout_flags: 1, w1_off: off as u64, w2_off: (off + w1_b) as u64, ..Default::default() };
        }
        let mut tidx = vec![0i32; p2];
        let mut tw = vec![0.0f32; p2];
        // 28 groups of 5 tokens (rows 0..139) -> experts 0..279 get cv=5 (280 tiles > 256!); rows 140..159 hit experts 280..287 + 0..1
        let mut hits = vec![0i32; e2];
        for t in 0..tc2 {
            let grp_b = (t / 5) * 10;
            for ki in 0..topk2 {
                let e = if t < 140 {
                    grp_b + ki
                } else {
                    (280 + ki) % e2
                };
                tidx[t * topk2 + ki] = e as i32;
                hits[e] += 1;
                tw[t * topk2 + ki] = rng.next_f32(0.05, 0.2);
            }
        }
        let exp_tiles: i32 = hits
            .iter()
            .filter(|&&c| c >= 2)
            .map(|&c| {
                let mut rem = c;
                let mut n = 0;
                while rem > 16 {
                    n += 1;
                    rem -= 32;
                }
                if rem > 0 {
                    n += 1;
                }
                n
            })
            .sum();
        assert!(exp_tiles > 256, "need > 256 WMMA tiles to exercise ty += gridDim.y, got {exp_tiles}");

        let d_arena2 = DevBuf::from_slice(&arena).unwrap();
        let d_descs2 = DevBuf::from_slice(&descs2).unwrap();
        let d_tidx = DevBuf::from_slice(&tidx).unwrap();
        let d_tw = DevBuf::from_slice(&tw).unwrap();
        let z: Vec<f32> = (0..tc2 * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_z = DevBuf::from_slice(&z).unwrap();

        let d_grp = DevBuf::<GpuActiveGroup>::alloc(e2).unwrap();
        let d_ti = DevBuf::<i32>::alloc(p2).unwrap();
        let d_pw = DevBuf::<f32>::alloc(p2).unwrap();
        let d_sg = DevBuf::<i32>::alloc(e2).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(p2).unwrap();
        let d_cnt = DevBuf::<i32>::alloc(4).unwrap();
        let d_zq0 = DevBuf::<i8>::alloc(tc2 * latent).unwrap();
        let d_zq1 = DevBuf::<i8>::alloc(tc2 * latent).unwrap();
        let d_zd0 = DevBuf::<f32>::alloc(tc2 * (latent / 64)).unwrap();
        let d_zd1 = DevBuf::<f32>::alloc(tc2 * (latent / 64)).unwrap();
        let d_hq0 = DevBuf::<i8>::alloc(p2 * inter).unwrap();
        let d_hq1 = DevBuf::<i8>::alloc(p2 * inter).unwrap();
        let d_hd0 = DevBuf::<f32>::alloc(p2 * (inter / 64)).unwrap();
        let d_hd1 = DevBuf::<f32>::alloc(p2 * (inter / 64)).unwrap();
        let bufs = GroupedMoeBuffers {
            groups: d_grp.as_u64(), tok_ids: d_ti.as_u64(), pair_w: d_pw.as_u64(),
            sdot_grps: d_sg.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_cnt.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: tc2 * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: p2 * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let d_out_s = DevBuf::<f32>::alloc(tc2 * latent).unwrap();
        let d_out_w = DevBuf::<f32>::alloc(tc2 * latent).unwrap();
        for &two_term in &[false, true] {
            k.gpu_moe_grouped(fmt, d_arena2.as_u64(), d_descs2.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_s.as_u64(), tc2 as i32, e2 as i32, e2 as i32, topk2 as i32, latent as i32, inter as i32, 16.0, true, two_term, false, true, false, &st).unwrap();
            k.gpu_moe_grouped(fmt, d_arena2.as_u64(), d_descs2.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_w.as_u64(), tc2 as i32, e2 as i32, e2 as i32, topk2 as i32, latent as i32, inter as i32, 16.0, true, two_term, true, true, false, &st).unwrap();
            st.synchronize().unwrap();
            let mut h_cnt = [0i32; 4];
            d_cnt.copy_to_host(&mut h_cnt).unwrap();
            assert_eq!(h_cnt[2], exp_tiles);
            let mut hs = vec![0.0f32; tc2 * latent];
            let mut hw = vec![0.0f32; tc2 * latent];
            d_out_s.copy_to_host(&mut hs).unwrap();
            d_out_w.copy_to_host(&mut hw).unwrap();
            let diff = max_abs_diff(&hs, &hw);
            let cos = cosine_sim(&hs, &hw);
            assert!(
                diff < if two_term { 5e-4 } else { 1e-2 } && cos > 0.9999999,
                "MoE WMMA >256 tiles ({exp_tiles}) 2t={two_term} vs sdot4 diff={diff} cos={cos}"
            );
        }
    }
}

#[test]
fn test_iter4_flash_mqa_paged_fp8_f32_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9988_7766_5544_3322);

    let n_heads = 16usize;
    let head_dim = 256usize;
    let s_total = 4224usize; // crosses 4096-token page boundary cleanly!
    let topk = 2048usize;
    let max_t = 40usize;

    let k_host: Vec<f32> = (0..s_total * head_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let v_host: Vec<f32> = (0..s_total * head_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let d_k_tmp = DevBuf::from_slice(&k_host).unwrap();
    let d_v_tmp = DevBuf::from_slice(&v_host).unwrap();

    // Allocate 2 pages of FP8 KV & 2 pages of F32 KV
    let pg0 = KV_PAGE_SIZE;
    let pg1 = s_total - KV_PAGE_SIZE;
    let d_kq0 = DevBuf::<u8>::alloc(pg0 * head_dim).unwrap();
    let d_kq1 = DevBuf::<u8>::alloc(pg1 * head_dim).unwrap();
    let d_ks0 = DevBuf::<f32>::alloc(pg0 * 2).unwrap();
    let d_ks1 = DevBuf::<f32>::alloc(pg1 * 2).unwrap();
    let d_vq0 = DevBuf::<u8>::alloc(pg0 * head_dim).unwrap();
    let d_vq1 = DevBuf::<u8>::alloc(pg1 * head_dim).unwrap();
    let d_vs0 = DevBuf::<f32>::alloc(pg0 * 2).unwrap();
    let d_vs1 = DevBuf::<f32>::alloc(pg1 * 2).unwrap();
    let d_kqp = DevBuf::from_slice(&[d_kq0.as_u64(), d_kq1.as_u64()]).unwrap();
    let d_ksp = DevBuf::from_slice(&[d_ks0.as_u64(), d_ks1.as_u64()]).unwrap();
    let d_vqp = DevBuf::from_slice(&[d_vq0.as_u64(), d_vq1.as_u64()]).unwrap();
    let d_vsp = DevBuf::from_slice(&[d_vs0.as_u64(), d_vs1.as_u64()]).unwrap();
    let kv_fp8 = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_vqp.as_u64(), v_s_pages: d_vsp.as_u64() };
    k.quant_kv_paged_fp8(d_k_tmp.as_u64(), d_v_tmp.as_u64(), head_dim as i32, &kv_fp8, s_total as i32, head_dim as i32, 0, &st).unwrap();

    let d_kf0 = DevBuf::<f32>::alloc(pg0 * head_dim).unwrap();
    let d_kf1 = DevBuf::<f32>::alloc(pg1 * head_dim).unwrap();
    let d_vf0 = DevBuf::<f32>::alloc(pg0 * head_dim).unwrap();
    let d_vf1 = DevBuf::<f32>::alloc(pg1 * head_dim).unwrap();
    let d_kfp = DevBuf::from_slice(&[d_kf0.as_u64(), d_kf1.as_u64()]).unwrap();
    let d_vfp = DevBuf::from_slice(&[d_vf0.as_u64(), d_vf1.as_u64()]).unwrap();
    let kv_f32 = PagedKvF32Ptrs { k_pages: d_kfp.as_u64(), v_pages: d_vfp.as_u64() };
    k.copy_kv_paged_f32(d_k_tmp.as_u64(), d_v_tmp.as_u64(), head_dim as i32, &kv_f32, s_total as i32, head_dim as i32, 0, &st).unwrap();
    st.synchronize().unwrap();
    drop(d_k_tmp);
    drop(d_v_tmp);

    let q_stride = n_heads * head_dim + 64; // non-trivial padded q_stride
    let q_host: Vec<f32> = (0..max_t * q_stride).map(|_| rng.next_f32(-1.2, 1.2)).collect();
    let d_q = DevBuf::from_slice(&q_host).unwrap();
    let d_out_ref = DevBuf::<f32>::alloc(max_t * n_heads * head_dim).unwrap();
    let d_out_fl = DevBuf::<f32>::alloc(max_t * n_heads * head_dim).unwrap();
    let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(max_t, n_heads, head_dim)).unwrap();

    // Test Dense (start=0, T=35), Mixed boundary (start=2040, T=20), Sparse across page boundary (start=4180, T=16)
    for &(t, start_pos, topk_use, tag) in &[
        (35i32, 0i32, topk as i32, "dense_35"),
        (20i32, 2040i32, topk as i32, "mixed_2040"),
        (16i32, 4180i32, topk as i32, "sparse_page_cross"),
    ] {
        let mut tidx = vec![0i32; (t as usize) * (topk_use as usize)];
        for ti in 0..(t as usize) {
            let max_s = (start_pos as usize) + ti + 1;
            for ki in 0..(topk_use as usize) {
                tidx[ti * (topk_use as usize) + ki] = ((rng.next_u64() as usize) % max_s) as i32;
            }
        }
        let d_tidx = DevBuf::from_slice(&tidx).unwrap();
        let n_out = (t as usize) * n_heads * head_dim;
        let mut h_ref = vec![0.0f32; n_out];
        let mut h_fl = vec![0.0f32; n_out];

        // FP8 parity
        k.sparse_mqa_attn_paged_fp8(d_q.as_u64(), &kv_fp8, d_tidx.as_u64(), d_out_ref.as_u64(), d_part.as_u64(), t, start_pos, 16, 256, q_stride as i32, topk_use, &st).unwrap();
        k.flash_mqa_paged_fp8(d_q.as_u64(), &kv_fp8, d_tidx.as_u64(), d_out_fl.as_u64(), d_part.as_u64(), t, start_pos, 16, 256, q_stride as i32, topk_use, &st).unwrap();
        st.synchronize().unwrap();
        d_out_ref.copy_to_host(&mut h_ref).unwrap();
        d_out_fl.copy_to_host(&mut h_fl).unwrap();
        let cos_fp8 = cosine_sim(&h_ref, &h_fl);
        let diff_fp8 = max_abs_diff(&h_ref, &h_fl);
        println!("Flash-MQA FP8 {tag}: cos={cos_fp8:.7} max_diff={diff_fp8:.6}");
        assert!(cos_fp8 >= 0.99998, "Flash-MQA FP8 {tag} cos={cos_fp8}");

        // F32 parity
        k.sparse_mqa_attn_paged_f32(d_q.as_u64(), &kv_f32, d_tidx.as_u64(), d_out_ref.as_u64(), d_part.as_u64(), t, start_pos, 16, 256, q_stride as i32, topk_use, &st).unwrap();
        k.flash_mqa_paged_f32(d_q.as_u64(), &kv_f32, d_tidx.as_u64(), d_out_fl.as_u64(), d_part.as_u64(), t, start_pos, 16, 256, q_stride as i32, topk_use, &st).unwrap();
        st.synchronize().unwrap();
        d_out_ref.copy_to_host(&mut h_ref).unwrap();
        d_out_fl.copy_to_host(&mut h_fl).unwrap();
        let cos_f32 = cosine_sim(&h_ref, &h_fl);
        let diff_f32 = max_abs_diff(&h_ref, &h_fl);
        println!("Flash-MQA F32 {tag}: cos={cos_f32:.7} max_diff={diff_f32:.6}");
        assert!(cos_f32 >= 0.99998, "Flash-MQA F32 {tag} cos={cos_f32}");
    }
}

#[test]
fn test_iter4_fusions_fwht_gdp_moe_doorbell_and_gated_logits() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0xa1b2_c3d4_e5f6_0123);

    // 1. fwht64_quant_q8_g64 bit-exact parity vs fwht64_f32 + quant_x_q8_g64
    {
        for &(m, kk) in &[(1i32, 768i32), (6, 3072), (27, 768)] {
            let n = (m as usize) * (kk as usize);
            let ng = (m as usize) * ((kk as usize) / 64);
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_xf = DevBuf::<f32>::alloc(n).unwrap();
            let (d_q0a, d_q1a, d_d0a, d_d1a) = (DevBuf::<i8>::alloc(n).unwrap(), DevBuf::<i8>::alloc(n).unwrap(), DevBuf::<f32>::alloc(ng).unwrap(), DevBuf::<f32>::alloc(ng).unwrap());
            let (d_q0b, d_q1b, d_d0b, d_d1b) = (DevBuf::<i8>::alloc(n).unwrap(), DevBuf::<i8>::alloc(n).unwrap(), DevBuf::<f32>::alloc(ng).unwrap(), DevBuf::<f32>::alloc(ng).unwrap());
            let qa = SkQ8ActScratch { q0: d_q0a.as_u64(), q1: d_q1a.as_u64(), d0: d_d0a.as_u64(), d1: d_d1a.as_u64(), cap_elems: n };
            let qb = SkQ8ActScratch { q0: d_q0b.as_u64(), q1: d_q1b.as_u64(), d0: d_d0b.as_u64(), d1: d_d1b.as_u64(), cap_elems: n };
            for &two_term in &[false, true] {
                k.fwht64_f32(d_x.as_u64(), d_xf.as_u64(), m, kk, &st).unwrap();
                k.quant_x_q8_g64(d_xf.as_u64(), &qa, m, kk, two_term, &st).unwrap();
                k.fwht64_quant_q8_g64(d_x.as_u64(), &qb, m, kk, two_term, &st).unwrap();
                st.synchronize().unwrap();
                let (mut ha0, mut hb0) = (vec![0i8; n], vec![0i8; n]);
                let (mut da0, mut db0) = (vec![0.0f32; ng], vec![0.0f32; ng]);
                d_q0a.copy_to_host(&mut ha0).unwrap();
                d_q0b.copy_to_host(&mut hb0).unwrap();
                d_d0a.copy_to_host(&mut da0).unwrap();
                d_d0b.copy_to_host(&mut db0).unwrap();
                assert_eq!(ha0, hb0);
                assert_eq!(da0, db0);
                if two_term {
                    d_q1a.copy_to_host(&mut ha0).unwrap();
                    d_q1b.copy_to_host(&mut hb0).unwrap();
                    d_d1a.copy_to_host(&mut da0).unwrap();
                    d_d1b.copy_to_host(&mut db0).unwrap();
                    assert_eq!(ha0, hb0);
                    assert_eq!(da0, db0);
                }
            }
        }
    }

    // 2. gdp_conv_silu_l2norm parity vs gdp_conv_silu_update_all + gdp_l2_norm_qk
    {
        for &(t, h_qk, d_k, c_v) in &[(1usize, 4usize, 128usize, 1536usize), (27, 4, 128, 1536), (6, 4, 64, 512), (4, 2, 256, 256)] {
            let c_q = h_qk * d_k;
            let c_k = h_qk * d_k;
            let src_stride = c_q + c_k + c_v + 32;
            let ck_slots = 4i32;
            let src: Vec<f32> = (0..t * src_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let sq0: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sk0: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sv0: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let wq: Vec<f32> = (0..4 * c_q).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wk: Vec<f32> = (0..4 * c_k).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wv: Vec<f32> = (0..4 * c_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let d_src = DevBuf::from_slice(&src).unwrap();
            let d_wq = DevBuf::from_slice(&wq).unwrap();
            let d_wk = DevBuf::from_slice(&wk).unwrap();
            let d_wv = DevBuf::from_slice(&wv).unwrap();
            let q_sc = 1.0f32 / (d_k as f32).sqrt();
            let eps = 1e-6f32;
            let ck_stride = c_q + c_k + c_v;

            // Reference
            let d_sq_a = DevBuf::from_slice(&sq0).unwrap();
            let d_sk_a = DevBuf::from_slice(&sk0).unwrap();
            let d_sv_a = DevBuf::from_slice(&sv0).unwrap();
            let d_oq_a = DevBuf::<f32>::alloc(t * c_q).unwrap();
            let d_ok_a = DevBuf::<f32>::alloc(t * c_k).unwrap();
            let d_ov_a = DevBuf::<f32>::alloc(t * c_v).unwrap();
            let d_ck_a = DevBuf::<f32>::alloc_zeroed((ck_slots as usize) * ck_stride * 3).unwrap();
            let cka_q = d_ck_a.as_u64();
            let cka_k = cka_q + (3 * c_q * 4) as u64;
            let cka_v = cka_k + (3 * c_k * 4) as u64;
            k.gdp_conv_silu_update_all(
                d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32,
                d_sq_a.as_u64(), d_sk_a.as_u64(), d_sv_a.as_u64(),
                d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                d_oq_a.as_u64(), d_ok_a.as_u64(), d_ov_a.as_u64(),
                t as i32, c_q as i32, c_k as i32, c_v as i32,
                cka_q, cka_k, cka_v, ck_stride * 3, ck_slots, &st,
            ).unwrap();
            k.gdp_l2_norm_qk(d_oq_a.as_u64(), d_ok_a.as_u64(), (t * h_qk) as i32, (t * h_qk) as i32, d_k as i32, q_sc, eps, &st).unwrap();

            // Fused
            let d_sq_b = DevBuf::from_slice(&sq0).unwrap();
            let d_sk_b = DevBuf::from_slice(&sk0).unwrap();
            let d_sv_b = DevBuf::from_slice(&sv0).unwrap();
            let d_oq_b = DevBuf::<f32>::alloc(t * c_q).unwrap();
            let d_ok_b = DevBuf::<f32>::alloc(t * c_k).unwrap();
            let d_ov_b = DevBuf::<f32>::alloc(t * c_v).unwrap();
            let d_ck_b = DevBuf::<f32>::alloc_zeroed((ck_slots as usize) * ck_stride * 3).unwrap();
            let ckb_q = d_ck_b.as_u64();
            let ckb_k = ckb_q + (3 * c_q * 4) as u64;
            let ckb_v = ckb_k + (3 * c_k * 4) as u64;
            k.gdp_conv_silu_l2norm(
                d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32,
                d_sq_b.as_u64(), d_sk_b.as_u64(), d_sv_b.as_u64(),
                d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                d_oq_b.as_u64(), d_ok_b.as_u64(), d_ov_b.as_u64(),
                t as i32, h_qk as i32, 1, d_k as i32, c_v as i32,
                q_sc, eps, ckb_q, ckb_k, ckb_v, ck_stride * 3, ck_slots, &st,
            ).unwrap();
            st.synchronize().unwrap();

            for (da, db, len, lbl) in [
                (&d_oq_a, &d_oq_b, t * c_q, "oq"),
                (&d_ok_a, &d_ok_b, t * c_k, "ok"),
                (&d_ov_a, &d_ov_b, t * c_v, "ov"),
                (&d_sq_a, &d_sq_b, 3 * c_q, "sq"),
                (&d_sk_a, &d_sk_b, 3 * c_k, "sk"),
                (&d_sv_a, &d_sv_b, 3 * c_v, "sv"),
                (&d_ck_a, &d_ck_b, (ck_slots as usize) * ck_stride * 3, "ck"),
            ] {
                let (mut ha, mut hb) = (vec![0.0f32; len], vec![0.0f32; len]);
                da.copy_to_host(&mut ha).unwrap();
                db.copy_to_host(&mut hb).unwrap();
                assert!(max_abs_diff(&ha, &hb) < 1e-6, "gdp_conv_silu_l2norm T={t} d_k={d_k} {lbl} diff={}", max_abs_diff(&ha, &hb));
            }
        }
    }

    // 3. moe_fwht_route_topk_doorbell & fast warp moe_route_topk
    {
        let e = 512usize;
        let topk = 10usize;
        let latent = 768usize;
        for &t in &[1usize, 4, 16, 32] {
            let mut logits: Vec<f32> = (0..t * e).map(|_| rng.next_f32(-4.0, 4.0)).collect();
            // Inject exact ties on row 0 to validate deterministic higher-eid tie-breaker
            logits[10] = 5.0;
            logits[400] = 5.0;
            let biases: Vec<f32> = (0..e).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let z_in: Vec<f32> = (0..t * latent).map(|_| rng.next_f32(-1.5, 1.5)).collect();
            let d_logits = DevBuf::from_slice(&logits).unwrap();
            let d_bias = DevBuf::from_slice(&biases).unwrap();
            let d_zin = DevBuf::from_slice(&z_in).unwrap();
            let d_zr_a = DevBuf::<f32>::alloc(t * latent).unwrap();
            let d_zr_b = DevBuf::<f32>::alloc(t * latent).unwrap();
            let d_ti_a = DevBuf::<i32>::alloc(t * topk).unwrap();
            let d_ti_b = DevBuf::<i32>::alloc(t * topk).unwrap();
            let d_tw_a = DevBuf::<f32>::alloc(t * topk).unwrap();
            let d_tw_b = DevBuf::<f32>::alloc(t * topk).unwrap();

            k.fwht64_f32(d_zin.as_u64(), d_zr_a.as_u64(), t as i32, latent as i32, &st).unwrap();
            k.moe_route_topk(d_logits.as_u64(), d_bias.as_u64(), d_ti_a.as_u64(), d_tw_a.as_u64(), t as i32, e as i32, topk as i32, true, 2.5, &st).unwrap();

            let use_db = t <= 16;
            let pay_w = 2 * t * topk + t * latent;
            let h_pay = PinnedMappedBuf::<u32>::alloc_mapped(pay_w).unwrap();
            let mut h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
            h_seq.as_mut_slice()[0] = 0;
            k.moe_fwht_route_topk_doorbell(
                d_zin.as_u64(), d_zr_b.as_u64(), d_logits.as_u64(), d_bias.as_u64(),
                d_ti_b.as_u64(), d_tw_b.as_u64(),
                if use_db { h_pay.dev_ptr() } else { 0 },
                if use_db { h_seq.dev_ptr() } else { 0 },
                t as i32, e as i32, topk as i32, latent as i32, true, 2.5, 42, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let (mut tia, mut tib) = (vec![0i32; t * topk], vec![0i32; t * topk]);
            let (mut twa, mut twb) = (vec![0.0f32; t * topk], vec![0.0f32; t * topk]);
            let (mut zra, mut zrb) = (vec![0.0f32; t * latent], vec![0.0f32; t * latent]);
            d_ti_a.copy_to_host(&mut tia).unwrap();
            d_ti_b.copy_to_host(&mut tib).unwrap();
            d_tw_a.copy_to_host(&mut twa).unwrap();
            d_tw_b.copy_to_host(&mut twb).unwrap();
            d_zr_a.copy_to_host(&mut zra).unwrap();
            d_zr_b.copy_to_host(&mut zrb).unwrap();
            assert_eq!(tia, tib);
            assert_eq!(twa, twb);
            assert_eq!(zra, zrb);
            if use_db {
                assert_eq!(h_seq.as_slice()[0], 42);
                for i in 0..(t * topk) {
                    assert_eq!(h_pay.as_slice()[i] as i32, tib[i]);
                    assert_eq!(f32::from_bits(h_pay.as_slice()[t * topk + i]), twb[i]);
                }
                for i in 0..(t * latent) {
                    assert_eq!(f32::from_bits(h_pay.as_slice()[2 * t * topk + i]), zrb[i]);
                }
            }
            let _ = &mut h_seq;
        }
    }

    // 4. logits_shortlist_top256_w32_gated multi-step async draft stop parity
    {
        let vocab = 1280usize;
        let sl = 1024usize;
        let extra = vec![1100i32, 1200];
        let dim = 256usize;
        let mut w = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w, vocab, dim));
        let d_w = DevBuf::from_slice(&w).unwrap();
        let d_extra = DevBuf::from_slice(&extra).unwrap();

        // Build 3 hidden states: high margin, low margin, high margin
        let x: Vec<f32> = (0..dim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc(dim).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(dim).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(dim / 64).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(dim / 64).unwrap();
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: dim };

        let m_tot = sl + extra.len();
        let mut d_sv = DevBuf::<f32>::alloc(m_tot).unwrap();
        let d_si = DevBuf::<i32>::alloc(m_tot).unwrap();
        let d_st1 = DevBuf::<LogitCand>::alloc(((m_tot + 4095) / 4096) * 256).unwrap();
        let d_top = DevBuf::<LogitCand>::alloc(256).unwrap();
        let d_best = DevBuf::<i32>::alloc(1).unwrap();
        let d_margin = DevBuf::<f32>::alloc(1).unwrap();
        let mut d_stop = DevBuf::<i32>::alloc_zeroed(1).unwrap();

        // Measure actual margin of this synthetic sample with ungated call
        k.logits_shortlist_top256_w32_gated(
            WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sl as i32,
            d_extra.as_u64(), extra.len() as i32, d_x.as_u64(), &q8, false, true,
            d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(),
            d_best.as_u64(), d_margin.as_u64(), 0, 0.0, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_best0 = [0i32; 1];
        let mut h_mar0 = [0.0f32; 1];
        d_best.copy_to_host(&mut h_best0).unwrap();
        d_margin.copy_to_host(&mut h_mar0).unwrap();
        let mar = h_mar0[0];

        // Step 0 with margin_thresh = mar * 0.5 -> should PASS (keep stop=0)
        d_stop.copy_from_host(&[0i32]).unwrap();
        k.logits_shortlist_top256_w32_gated(
            WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sl as i32,
            d_extra.as_u64(), extra.len() as i32, d_x.as_u64(), &q8, false, true,
            d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(),
            d_best.as_u64(), d_margin.as_u64(), d_stop.as_u64(), mar * 0.5, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_stop = [0i32; 1];
        let mut h_best1 = [0i32; 1];
        d_stop.copy_to_host(&mut h_stop).unwrap();
        d_best.copy_to_host(&mut h_best1).unwrap();
        assert_eq!(h_stop[0], 0);
        assert_eq!(h_best1[0], h_best0[0]);

        // Step 1 with margin_thresh = mar + 1.0 -> should STILL output valid best_id AND set *d_stop = 1
        k.logits_shortlist_top256_w32_gated(
            WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sl as i32,
            d_extra.as_u64(), extra.len() as i32, d_x.as_u64(), &q8, false, true,
            d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(),
            d_best.as_u64(), d_margin.as_u64(), d_stop.as_u64(), mar + 1.0, &st,
        ).unwrap();
        st.synchronize().unwrap();
        d_stop.copy_to_host(&mut h_stop).unwrap();
        d_best.copy_to_host(&mut h_best1).unwrap();
        assert_eq!(h_stop[0], 1);
        assert_eq!(h_best1[0], h_best0[0]);

        // Step 2: *d_stop == 1 -> must skip GEMV (preserve sentinel in d_sv) and write -1 to d_best!
        let sentinel = vec![-77.75f32; m_tot];
        d_sv.copy_from_host(&sentinel).unwrap();
        k.logits_shortlist_top256_w32_gated(
            WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sl as i32,
            d_extra.as_u64(), extra.len() as i32, d_x.as_u64(), &q8, false, true,
            d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(),
            d_best.as_u64(), d_margin.as_u64(), d_stop.as_u64(), mar * 0.5, &st,
        ).unwrap();
        st.synchronize().unwrap();
        d_best.copy_to_host(&mut h_best1).unwrap();
        let mut sv_after = vec![0.0f32; m_tot];
        d_sv.copy_to_host(&mut sv_after).unwrap();
        assert_eq!(h_best1[0], -1, "gated step must write best_id = -1");
        assert_eq!(sv_after, sentinel, "gated step must skip shortlist GEMV");
    }
}

// ---- Iteration-5 Tests: MoE WMMA/SDOT4, Decode Fusions & 7-Node Tree Speculation (< 64 MB VRAM) ----

struct OwnedQ8Scratch {
    _q0: DevBuf<i8>,
    _q1: DevBuf<i8>,
    _d0: DevBuf<f32>,
    _d1: DevBuf<f32>,
    scratch: SkQ8ActScratch,
}

impl OwnedQ8Scratch {
    fn alloc(cap_elems: usize) -> Self {
        let cap = cap_elems.max(64);
        let q0 = DevBuf::<i8>::alloc_zeroed(cap).unwrap();
        let q1 = DevBuf::<i8>::alloc_zeroed(cap).unwrap();
        let d0 = DevBuf::<f32>::alloc_zeroed(cap / 64).unwrap();
        let d1 = DevBuf::<f32>::alloc_zeroed(cap / 64).unwrap();
        let scratch = SkQ8ActScratch {
            q0: q0.as_u64(),
            q1: q1.as_u64(),
            d0: d0.as_u64(),
            d1: d1.as_u64(),
            cap_elems: cap,
        };
        Self { _q0: q0, _q1: q1, _d0: d0, _d1: d1, scratch }
    }
}

#[test]
fn test_iter5_moe_and_decode_fusions() {
    let dev = HipDevice::init(0).unwrap();
    let st = HipStream::new().unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let mut rng = Rng(0x17e5_5a77);

    // 1. MoE WMMA thresholds (tc=4 cv=2 vs cv=3, tc=16..32), W32 double-load fix & 128-thr w2_sdot
    {
        let e_cnt = 10usize;
        let gpu_experts = 8usize;
        let topk = 4usize;
        let latent = 768usize;
        let inter = 512usize;
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_experts * exp_b];
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng);
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng);
            arena[off..off + w1_b].copy_from_slice(&w1);
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 24usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let zq = OwnedQ8Scratch::alloc(max_tc * latent);
        let hq = OwnedQ8Scratch::alloc(max_p * inter);
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: zq.scratch, h_q8: hq.scratch, orig_pair_ids: 0, y_pairs: 0, h_pairs_f32: 0,
        };

        let mut descs_nat = descs.clone();
        let mut arena_nat = vec![0u8; gpu_experts * exp_b];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            let unp = &arena[off..off + exp_b];
            let _ = unp;
            let w1 = make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut Rng(0x999 + e as u64));
            let w2 = make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut Rng(0x888 + e as u64));
            arena_nat[off..off + w1_b].copy_from_slice(&w1);
            arena_nat[off + w1_b..off + w1_b + w2_b].copy_from_slice(&w2);
            descs_nat[e].layout_flags = 0;
        }
        // Check tc=4 threshold: exp0 gets cv=2 (stays SDOT4), exp1 gets cv=3 (uses WMMA)
        let tidx_tc4 = vec![
            0, 1, 2, 3,
            0, 1, 4, 5,
            1, 6, 7, 8,
            2, 9, 3, 4,
        ];
        let d_tidx4 = DevBuf::from_slice(&tidx_tc4).unwrap();
        let d_tw4 = DevBuf::from_slice(&vec![0.25f32; tidx_tc4.len()]).unwrap();
        let d_z4 = DevBuf::from_slice(&(0..4 * latent).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<_>>()).unwrap();
        let d_o4_s = DevBuf::<f32>::alloc(4 * latent).unwrap();
        let d_o4_w = DevBuf::<f32>::alloc(4 * latent).unwrap();
        let d_o4_ns = DevBuf::<f32>::alloc(4 * latent).unwrap();
        let d_o4_nw = DevBuf::<f32>::alloc(4 * latent).unwrap();
        let d_arena_nat = DevBuf::from_slice(&arena_nat).unwrap();
        let d_descs_nat = DevBuf::from_slice(&descs_nat).unwrap();
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena_nat.as_u64(), d_descs_nat.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z4.as_u64(), &bufs, d_o4_ns.as_u64(), 4, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, false, false, false, false, &st).unwrap();
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena_nat.as_u64(), d_descs_nat.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z4.as_u64(), &bufs, d_o4_nw.as_u64(), 4, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, false, true, false, false, &st).unwrap();
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z4.as_u64(), &bufs, d_o4_s.as_u64(), 4, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, false, false, true, false, &st).unwrap();
        k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx4.as_u64(), d_tw4.as_u64(), d_z4.as_u64(), &bufs, d_o4_w.as_u64(), 4, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, false, true, true, false, &st).unwrap();
        let mut h_cnt = [0i32; 4];
        d_counts.copy_to_host(&mut h_cnt).unwrap();
        assert_eq!(h_cnt[1], 3, "tc=4 W32 expected 3 cv==1 groups on cv1 (eff_wmma_i=2)");
        assert_eq!(h_cnt[2], 5, "tc=4 W32 expected 5 wmma_b16 tiles for cv>=2 (eff_wmma_i=2)");
        let (mut ho4s, mut ho4w) = (vec![0.0f32; 4 * latent], vec![0.0f32; 4 * latent]);
        let (mut ho4ns, mut ho4nw) = (vec![0.0f32; 4 * latent], vec![0.0f32; 4 * latent]);
        d_o4_s.copy_to_host(&mut ho4s).unwrap();
        d_o4_w.copy_to_host(&mut ho4w).unwrap();
        d_o4_ns.copy_to_host(&mut ho4ns).unwrap();
        d_o4_nw.copy_to_host(&mut ho4nw).unwrap();
        let _ = (d_arena_nat, d_descs_nat);
        let c_ns_nw = cosine_sim(&ho4ns, &ho4nw);
        let c4 = cosine_sim(&ho4s, &ho4w);
        let d4 = max_abs_diff(&ho4s, &ho4w);
        assert!(c_ns_nw > 0.99999 && c4 > 0.99999 && d4 < 5e-4, "tc=4 cv=3 mixed sdot+wmma parity cos_w32={c4} cos_nat={c_ns_nw} diff={d4}");

        for &tc in &[1usize, 4, 20] {
            let p = tc * topk;
            let tidx: Vec<i32> = (0..p).map(|i| {
                if tc == 20 { ((i % 7).min(gpu_experts - 1)) as i32 } else { (i % gpu_experts) as i32 }
            }).collect();
            let tw: Vec<f32> = (0..p).map(|_| rng.next_f32(0.05, 0.4)).collect();
            let z: Vec<f32> = (0..tc * latent).map(|_| rng.next_f32(-1.2, 1.2)).collect();
            let d_tidx = DevBuf::from_slice(&tidx).unwrap();
            let d_tw = DevBuf::from_slice(&tw).unwrap();
            let d_z = DevBuf::from_slice(&z).unwrap();
            let d_out_sdot = DevBuf::<f32>::alloc(tc * latent).unwrap();
            let d_out_wmma = DevBuf::<f32>::alloc(tc * latent).unwrap();
            for &two_term in &[false, true] {
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_sdot.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, two_term, false, true, false, &st).unwrap();
                k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_wmma.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 12.0, true, two_term, true, true, false, &st).unwrap();
                let (mut hs, mut hw) = (vec![0.0f32; tc * latent], vec![0.0f32; tc * latent]);
                d_out_sdot.copy_to_host(&mut hs).unwrap();
                d_out_wmma.copy_to_host(&mut hw).unwrap();
                let cos = cosine_sim(&hs, &hw);
                assert!(cos > 0.99999, "MoE W32 tc={tc} two_term={two_term} sdot vs wmma cos={cos}");
            }
        }
    }

    // 2. moe_fwht_route_topk_doorbell multi-CTA path at t=27 with has_db=true
    {
        let (t, e, topk, latent) = (27usize, 512usize, 10usize, 768usize);
        let logits: Vec<f32> = (0..t * e).map(|_| rng.next_f32(-3.5, 3.5)).collect();
        let biases: Vec<f32> = (0..e).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let z_in: Vec<f32> = (0..t * latent).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let d_logits = DevBuf::from_slice(&logits).unwrap();
        let d_bias = DevBuf::from_slice(&biases).unwrap();
        let d_zin = DevBuf::from_slice(&z_in).unwrap();
        let d_zr_ref = DevBuf::<f32>::alloc(t * latent).unwrap();
        let d_zr_db = DevBuf::<f32>::alloc(t * latent).unwrap();
        let d_ti_ref = DevBuf::<i32>::alloc(t * topk).unwrap();
        let d_ti_db = DevBuf::<i32>::alloc(t * topk).unwrap();
        let d_tw_ref = DevBuf::<f32>::alloc(t * topk).unwrap();
        let d_tw_db = DevBuf::<f32>::alloc(t * topk).unwrap();
        let h_pay = PinnedMappedBuf::<u32>::alloc_mapped(2 * t * topk + t * latent).unwrap();
        let mut h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        h_seq.as_mut_slice()[0] = 0;

        k.fwht64_f32(d_zin.as_u64(), d_zr_ref.as_u64(), t as i32, latent as i32, &st).unwrap();
        k.moe_route_topk(d_logits.as_u64(), d_bias.as_u64(), d_ti_ref.as_u64(), d_tw_ref.as_u64(), t as i32, e as i32, topk as i32, true, 2.5, &st).unwrap();
        k.moe_fwht_route_topk_doorbell(d_zin.as_u64(), d_zr_db.as_u64(), d_logits.as_u64(), d_bias.as_u64(), d_ti_db.as_u64(), d_tw_db.as_u64(), h_pay.dev_ptr(), h_seq.dev_ptr(), t as i32, e as i32, topk as i32, latent as i32, true, 2.5, 99, &st).unwrap();
        st.synchronize().unwrap();

        assert_eq!(h_seq.as_slice()[0], 99);
        let (mut ti_a, mut ti_b) = (vec![0i32; t * topk], vec![0i32; t * topk]);
        let (mut tw_a, mut tw_b) = (vec![0.0f32; t * topk], vec![0.0f32; t * topk]);
        let (mut zr_a, mut zr_b) = (vec![0.0f32; t * latent], vec![0.0f32; t * latent]);
        d_ti_ref.copy_to_host(&mut ti_a).unwrap();
        d_ti_db.copy_to_host(&mut ti_b).unwrap();
        d_tw_ref.copy_to_host(&mut tw_a).unwrap();
        d_tw_db.copy_to_host(&mut tw_b).unwrap();
        d_zr_ref.copy_to_host(&mut zr_a).unwrap();
        d_zr_db.copy_to_host(&mut zr_b).unwrap();
        assert_eq!(ti_a, ti_b, "t=27 multi-CTA doorbell topk_idx mismatch");
        assert!(max_abs_diff(&tw_a, &tw_b) < 1e-6);
        assert!(max_abs_diff(&zr_a, &zr_b) < 1e-6);
    }

    // 3. GDP prefill k_hh=3 (conv+l2norm + R_WAVE=1 scan at T=16, 32)
    {
        let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 4usize, 3usize, 128usize, 64usize);
        let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
        for &t in &[4usize, 16, 32] {
            let src_stride = c_q + c_k + c_v;
            let src: Vec<f32> = (0..t * src_stride).map(|_| rng.next_f32(-1.5, 1.5)).collect();
            let sq_init: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sk_init: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sv_init: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let wq: Vec<f32> = (0..4 * c_q).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wk: Vec<f32> = (0..4 * c_k).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wv: Vec<f32> = (0..4 * c_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let logit_stride = h_v * k_hh;
            let decay_l: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let beta_l: Vec<f32> = (0..t * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let dt_b: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
            let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.0, 0.5)).collect();
            let s_init: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect();

            let d_src = DevBuf::from_slice(&src).unwrap();
            let (d_sq_a, d_sq_b) = (DevBuf::from_slice(&sq_init).unwrap(), DevBuf::from_slice(&sq_init).unwrap());
            let (d_sk_a, d_sk_b) = (DevBuf::from_slice(&sk_init).unwrap(), DevBuf::from_slice(&sk_init).unwrap());
            let (d_sv_a, d_sv_b) = (DevBuf::from_slice(&sv_init).unwrap(), DevBuf::from_slice(&sv_init).unwrap());
            let (d_wq, d_wk, d_wv) = (DevBuf::from_slice(&wq).unwrap(), DevBuf::from_slice(&wk).unwrap(), DevBuf::from_slice(&wv).unwrap());
            let (d_oq_a, d_oq_b) = (DevBuf::<f32>::alloc(t * c_q).unwrap(), DevBuf::<f32>::alloc(t * c_q).unwrap());
            let (d_ok_a, d_ok_b) = (DevBuf::<f32>::alloc(t * c_k).unwrap(), DevBuf::<f32>::alloc(t * c_k).unwrap());
            let (d_ov_a, d_ov_b) = (DevBuf::<f32>::alloc(t * c_v).unwrap(), DevBuf::<f32>::alloc(t * c_v).unwrap());
            k.gdp_conv_silu_update_all(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32, d_sq_a.as_u64(), d_sk_a.as_u64(), d_sv_a.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq_a.as_u64(), d_ok_a.as_u64(), d_ov_a.as_u64(), t as i32, c_q as i32, c_k as i32, c_v as i32, 0, 0, 0, 0, 0, &st).unwrap();
            k.gdp_l2_norm_qk(d_oq_a.as_u64(), d_ok_a.as_u64(), (t * h_qk) as i32, (t * h_qk * k_hh) as i32, d_k as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, &st).unwrap();
            k.gdp_conv_silu_l2norm(d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32, d_sq_b.as_u64(), d_sk_b.as_u64(), d_sv_b.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(), d_oq_b.as_u64(), d_ok_b.as_u64(), d_ov_b.as_u64(), t as i32, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0, &st).unwrap();
            st.synchronize().unwrap();
            for (da, db, len, lbl) in [
                (&d_oq_a, &d_oq_b, t * c_q, "oq"),
                (&d_ok_a, &d_ok_b, t * c_k, "ok"),
                (&d_ov_a, &d_ov_b, t * c_v, "ov"),
                (&d_sq_a, &d_sq_b, 3 * c_q, "sq"),
                (&d_sk_a, &d_sk_b, 3 * c_k, "sk"),
                (&d_sv_a, &d_sv_b, 3 * c_v, "sv"),
            ] {
                let (mut ha, mut hb) = (vec![0.0f32; len], vec![0.0f32; len]);
                da.copy_to_host(&mut ha).unwrap();
                db.copy_to_host(&mut hb).unwrap();
                assert!(max_abs_diff(&ha, &hb) < 1e-6, "gdp conv k_hh=3 T={t} {lbl} diff={}", max_abs_diff(&ha, &hb));
            }

            let d_dl = DevBuf::from_slice(&decay_l).unwrap();
            let d_bl = DevBuf::from_slice(&beta_l).unwrap();
            let d_dt = DevBuf::from_slice(&dt_b).unwrap();
            let d_al = DevBuf::from_slice(&a_log).unwrap();
            let (d_sa, d_sb) = (DevBuf::from_slice(&s_init).unwrap(), DevBuf::from_slice(&s_init).unwrap());
            let (d_oa, d_ob) = (DevBuf::<f32>::alloc(t * h_v * d_v).unwrap(), DevBuf::<f32>::alloc(t * h_v * d_v).unwrap());
            k.gdp_recurrent_scan(d_oq_a.as_u64(), d_ok_a.as_u64(), d_ov_a.as_u64(), d_dl.as_u64(), d_bl.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_sa.as_u64(), d_oa.as_u64(), t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, true, 0.25, 0, 0, 0, &st).unwrap();
            for ti in 0..t {
                let q_ti = d_oq_a.as_u64() + (ti * c_q * 4) as u64;
                let k_ti = d_ok_a.as_u64() + (ti * c_k * 4) as u64;
                let v_ti = d_ov_a.as_u64() + (ti * c_v * 4) as u64;
                let dl_ti = d_dl.as_u64() + (ti * logit_stride * 4) as u64;
                let bl_ti = d_bl.as_u64() + (ti * logit_stride * 4) as u64;
                let o_ti = d_ob.as_u64() + (ti * h_v * d_v * 4) as u64;
                k.gdp_recurrent_scan(q_ti, k_ti, v_ti, dl_ti, bl_ti, d_dt.as_u64(), d_al.as_u64(), d_sb.as_u64(), o_ti, 1, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, true, 0.25, 0, 0, 0, &st).unwrap();
            }
            st.synchronize().unwrap();
            let (mut hoa, mut hob, mut hsa, mut hsb) = (vec![0.0f32; t * h_v * d_v], vec![0.0f32; t * h_v * d_v], vec![0.0f32; s_init.len()], vec![0.0f32; s_init.len()]);
            d_oa.copy_to_host(&mut hoa).unwrap();
            d_ob.copy_to_host(&mut hob).unwrap();
            d_sa.copy_to_host(&mut hsa).unwrap();
            d_sb.copy_to_host(&mut hsb).unwrap();
            assert!(max_abs_diff(&hoa, &hob) < 1e-5 && cosine_sim(&hoa, &hob) > 0.9999999, "gdp k_hh=3 scan O T={t} diff={}", max_abs_diff(&hoa, &hob));
            assert!(max_abs_diff(&hsa, &hsb) < 1e-5 && cosine_sim(&hsa, &hsb) > 0.9999999, "gdp k_hh=3 scan S T={t} diff={}", max_abs_diff(&hsa, &hsb));
        }
    }

    // 4. wide_write_rmsnorm_q8 (T=1, 4, 8, 12; D=3072 & D=4352; do_early_moe=false/true)
    {
        for &(d, s) in &[(3072usize, 4usize), (4352usize, 4usize)] {
            for &t in &[1usize, 4, 8, 12] {
                for &early in &[false, true] {
                    let src: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-1.5, 1.5)).collect();
                    let ua: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
                    let ub: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-0.8, 0.8)).collect();
                    let wl: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
                    let rl: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
                    let r_l: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
                    let nw: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
                    let scr_l: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
                    let sc_nw: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();

                    let d_src = DevBuf::from_slice(&src).unwrap();
                    let d_dst_a = DevBuf::<f32>::alloc(t * s * d).unwrap();
                    let d_dst_b = DevBuf::<f32>::alloc(t * s * d).unwrap();
                    let d_ua = DevBuf::from_slice(&ua).unwrap();
                    let d_ub = DevBuf::from_slice(&ub).unwrap();
                    let d_wl = DevBuf::from_slice(&wl).unwrap();
                    let d_rl = DevBuf::from_slice(&rl).unwrap();
                    let d_r_l = DevBuf::from_slice(&r_l).unwrap();
                    let d_nw = DevBuf::from_slice(&nw).unwrap();
                    let d_scr_l = DevBuf::from_slice(&scr_l).unwrap();
                    let d_scnw = DevBuf::from_slice(&sc_nw).unwrap();
                    let d_of_a = DevBuf::<f32>::alloc(t * d).unwrap();
                    let d_of_b = DevBuf::<f32>::alloc(t * d).unwrap();
                    let d_scf_a = DevBuf::<f32>::alloc(t * d).unwrap();
                    let d_scf_b = DevBuf::<f32>::alloc(t * d).unwrap();
                    let qm_a = OwnedQ8Scratch::alloc(t * d);
                    let qm_b = OwnedQ8Scratch::alloc(t * d);
                    let qs_a = OwnedQ8Scratch::alloc(t * d);
                    let qs_b = OwnedQ8Scratch::alloc(t * d);

                    k.wide_write(d_src.as_u64(), d_dst_a.as_u64(), d_ua.as_u64(), d_ub.as_u64(), d_wl.as_u64(), d_rl.as_u64(), t as i32, s as i32, d as i32, 0.98, &st).unwrap();
                    k.wide_read_rmsnorm_q8(d_dst_a.as_u64(), d_r_l.as_u64(), d_nw.as_u64(), d_of_a.as_u64(), &qm_a.scratch, t as i32, s as i32, d as i32, 1e-6, true, true, &st).unwrap();
                    if early {
                        k.wide_read_rmsnorm_q8(d_dst_a.as_u64(), d_scr_l.as_u64(), d_scnw.as_u64(), d_scf_a.as_u64(), &qs_a.scratch, t as i32, s as i32, d as i32, 1e-6, true, false, &st).unwrap();
                    }

                    k.wide_write_rmsnorm_q8(
                        d_src.as_u64(), d_dst_b.as_u64(), d_ua.as_u64(), d_ub.as_u64(), d_wl.as_u64(), d_rl.as_u64(), 0.98,
                        d_r_l.as_u64(), d_nw.as_u64(), d_of_b.as_u64(), &qm_b.scratch, true, true,
                        if early { d_scr_l.as_u64() } else { 0 },
                        if early { d_scnw.as_u64() } else { 0 },
                        if early { d_scf_b.as_u64() } else { 0 },
                        if early { Some(&qs_b.scratch) } else { None },
                        true, false, t as i32, s as i32, d as i32, 1e-6, &st,
                    ).unwrap();
                    st.synchronize().unwrap();

                    let (mut da, mut db) = (vec![0.0f32; t * s * d], vec![0.0f32; t * s * d]);
                    d_dst_a.copy_to_host(&mut da).unwrap();
                    d_dst_b.copy_to_host(&mut db).unwrap();
                    assert!(max_abs_diff(&da, &db) < 1e-5, "wide_write dst T={t} D={d}");
                    let (mut ofa, mut ofb) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
                    d_of_a.copy_to_host(&mut ofa).unwrap();
                    d_of_b.copy_to_host(&mut ofb).unwrap();
                    assert!(max_abs_diff(&ofa, &ofb) < 1e-5, "wide_write main out T={t} D={d}");
                    let (mut q0a, mut q0b) = (vec![0i8; t * d], vec![0i8; t * d]);
                    qm_a._q0.copy_to_host(&mut q0a).unwrap();
                    qm_b._q0.copy_to_host(&mut q0b).unwrap();
                    assert_eq!(q0a, q0b, "wide_write q0 T={t} D={d}");
                    if early {
                        d_scf_a.copy_to_host(&mut ofa).unwrap();
                        d_scf_b.copy_to_host(&mut ofb).unwrap();
                        assert!(max_abs_diff(&ofa, &ofb) < 1e-5, "wide_write sc out T={t} D={d}");
                        qs_a._q0.copy_to_host(&mut q0a).unwrap();
                        qs_b._q0.copy_to_host(&mut q0b).unwrap();
                        assert_eq!(q0a, q0b, "wide_write sc q0 T={t} D={d}");
                    }
                }
            }
        }
    }

    // 5. wait_add_cpu_moe_rmsnorm_q8 (T=1, 4, 7, 10; overwrite=false/true; cpu_cnt=0 skip; do_fwht)
    {
        let latent = 768usize;
        for &t in &[1usize, 4, 7, 10] {
            for &overwrite in &[false, true] {
                for &cpu_cnt in &[0i32, 3] {
                    let z_gpu: Vec<f32> = (0..t * latent).map(|_| rng.next_f32(-1.5, 1.5)).collect();
                    let nw: Vec<f32> = (0..latent).map(|_| rng.next_f32(0.5, 1.5)).collect();
                    let mut h_cpu = PinnedMappedBuf::<f32>::alloc_mapped(t * latent).unwrap();
                    for x in h_cpu.as_mut_slice().iter_mut() { *x = rng.next_f32(-1.2, 1.2); }
                    let mut h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
                    h_seq.as_mut_slice()[0] = 55;
                    let d_cnt = DevBuf::from_slice(&[cpu_cnt]).unwrap();
                    let mut h_to = PinnedMappedBuf::<i32>::alloc_mapped(1).unwrap();
                    h_to.as_mut_slice()[0] = 0;

                    let d_zg_a = DevBuf::from_slice(&z_gpu).unwrap();
                    let d_zg_b = DevBuf::from_slice(&z_gpu).unwrap();
                    let d_nw = DevBuf::from_slice(&nw).unwrap();
                    let (d_fa, d_fb) = (DevBuf::<f32>::alloc(t * latent).unwrap(), DevBuf::<f32>::alloc(t * latent).unwrap());
                    let (qa, qb) = (OwnedQ8Scratch::alloc(t * latent), OwnedQ8Scratch::alloc(t * latent));

                    k.wait_add_or_write_mapped_cpu_moe_skip(d_zg_a.as_u64(), h_cpu.dev_ptr(), h_seq.dev_ptr(), 55, (t * latent) as i32, overwrite, 10000, h_to.dev_ptr(), d_cnt.as_u64(), &st).unwrap();
                    k.rmsnorm_q8(d_zg_a.as_u64(), d_nw.as_u64(), d_fa.as_u64(), &qa.scratch, t as i32, latent as i32, 1e-6, true, true, &st).unwrap();

                    k.wait_add_cpu_moe_rmsnorm_q8(d_zg_b.as_u64(), h_cpu.dev_ptr(), h_seq.dev_ptr(), 55, overwrite, 10000, h_to.dev_ptr(), d_cnt.as_u64(), d_nw.as_u64(), d_fb.as_u64(), &qb.scratch, t as i32, latent as i32, 1e-6, true, true, &st).unwrap();
                    st.synchronize().unwrap();

                    assert_eq!(h_to.as_slice()[0], 0);
                    let (mut zra, mut zrb) = (vec![0.0f32; t * latent], vec![0.0f32; t * latent]);
                    d_zg_a.copy_to_host(&mut zra).unwrap();
                    d_zg_b.copy_to_host(&mut zrb).unwrap();
                    assert!(max_abs_diff(&zra, &zrb) < 1e-6, "wait_add_cpu_moe z T={t} ov={overwrite} cnt={cpu_cnt}");
                    d_fa.copy_to_host(&mut zra).unwrap();
                    d_fb.copy_to_host(&mut zrb).unwrap();
                    assert!(max_abs_diff(&zra, &zrb) < 1e-5, "wait_add_cpu_moe out T={t} ov={overwrite} cnt={cpu_cnt}");
                    let (mut q0a, mut q0b) = (vec![0i8; t * latent], vec![0i8; t * latent]);
                    qa._q0.copy_to_host(&mut q0a).unwrap();
                    qb._q0.copy_to_host(&mut q0b).unwrap();
                    assert_eq!(q0a, q0b);
                }
            }
        }
    }

    // 6. linear_s8k_w32_preq_relu2_fwht_q8 (M=1, 2, 4, 6, 8, 12; N=4096, K=1024; two_term_in/out; do_fwht=false/true)
    {
        let (n, kk) = (4096usize, 1024usize);
        let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        for &m in &[1usize, 2, 4, 6, 8, 12] {
            let x: Vec<f32> = (0..m * kk).map(|_| rng.next_f32(-1.2, 1.2)).collect();
            let d_x = DevBuf::from_slice(&x).unwrap();
            let qin = OwnedQ8Scratch::alloc(m * kk);
            let qout_a = OwnedQ8Scratch::alloc(m * n);
            let qout_b = OwnedQ8Scratch::alloc(m * n);
            let d_yf = DevBuf::<f32>::alloc(m * n).unwrap();
            for &(tt_in, tt_out, do_fwht) in &[(false, false, true), (true, true, false), (true, false, true)] {
                k.quant_x_q8_g64(d_x.as_u64(), &qin.scratch, m as i32, kk as i32, tt_in, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &qin.scratch, d_yf.as_u64(), m as i32, tt_in, true, &st).unwrap();
                k.clamped_relu2_fwht_q8(d_yf.as_u64(), 0, &qout_a.scratch, m as i32, n as i32, 6.5, do_fwht, tt_out, &st).unwrap();
                k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n as i32, kk as i32, &qin.scratch, &qout_b.scratch, d_yf.as_u64(), m as i32, 6.5, do_fwht, tt_in, tt_out, &st).unwrap();
                st.synchronize().unwrap();

                let (mut q0a, mut q0b) = (vec![0i8; m * n], vec![0i8; m * n]);
                let (mut d0a, mut d0b) = (vec![0.0f32; m * n / 64], vec![0.0f32; m * n / 64]);
                qout_a._q0.copy_to_host(&mut q0a).unwrap();
                qout_b._q0.copy_to_host(&mut q0b).unwrap();
                qout_a._d0.copy_to_host(&mut d0a).unwrap();
                qout_b._d0.copy_to_host(&mut d0b).unwrap();
                let diff_max: i32 = q0a.iter().zip(q0b.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                assert!(diff_max <= 1 && max_abs_diff(&d0a, &d0b) < 1e-4, "relu2_fwht_q8 M={m} tt=({tt_in},{tt_out}) diff_q={diff_max}");
            }
        }
    }

    // 7. logits_shortlist_top256_w32_top2_gated ((A1, margin0, B1) + early-stop -1)
    {
        let (vocab, dim, shortlist_n, n_extra) = (1024usize, 512usize, 640usize, 16usize);
        let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, vocab, dim));
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        let h: Vec<f32> = (0..dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let extra_ids: Vec<i32> = (0..n_extra).map(|i| (shortlist_n + i * 20) as i32).collect();
        let d_h = DevBuf::from_slice(&h).unwrap();
        let d_ext = DevBuf::from_slice(&extra_ids).unwrap();
        let q8 = OwnedQ8Scratch::alloc(dim);
        let m_tot = shortlist_n + n_extra;
        let d_sv = DevBuf::<f32>::alloc(m_tot).unwrap();
        let d_si = DevBuf::<i32>::alloc(m_tot).unwrap();
        let d_st1 = DevBuf::<LogitCand>::alloc(256 * 256).unwrap();
        let d_top = DevBuf::<LogitCand>::alloc(256).unwrap();
        let d_best = DevBuf::<i32>::alloc(1).unwrap();
        let d_sec = DevBuf::<i32>::alloc(1).unwrap();
        let d_marg = DevBuf::<f32>::alloc(1).unwrap();
        let d_stop = DevBuf::<i32>::alloc_zeroed(1).unwrap();

        k.logits_shortlist_top256_w32_top2_gated(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, shortlist_n as i32, d_ext.as_u64(), n_extra as i32, d_h.as_u64(), &q8.scratch, false, false, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), d_best.as_u64(), d_sec.as_u64(), d_marg.as_u64(), d_stop.as_u64(), 100.0, &st).unwrap();
        st.synchronize().unwrap();
        let (mut best, mut sec, mut marg, mut top256) = ([0i32], [0i32], [0.0f32], vec![LogitCand::default(); 256]);
        let mut stop = [0i32];
        d_best.copy_to_host(&mut best).unwrap();
        d_sec.copy_to_host(&mut sec).unwrap();
        d_marg.copy_to_host(&mut marg).unwrap();
        d_top.copy_to_host(&mut top256).unwrap();
        d_stop.copy_to_host(&mut stop).unwrap();
        assert_eq!(best[0], top256[0].idx);
        assert_eq!(sec[0], top256[1].idx);
        assert!((marg[0] - (top256[0].val - top256[1].val)).abs() < 1e-5);
        assert_eq!(stop[0], 1, "margin < 100.0 must set stop=1");

        k.logits_shortlist_top256_w32_top2_gated(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, shortlist_n as i32, d_ext.as_u64(), n_extra as i32, d_h.as_u64(), &q8.scratch, false, false, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), d_best.as_u64(), d_sec.as_u64(), d_marg.as_u64(), d_stop.as_u64(), 100.0, &st).unwrap();
        st.synchronize().unwrap();
        d_best.copy_to_host(&mut best).unwrap();
        d_sec.copy_to_host(&mut sec).unwrap();
        assert_eq!(best[0], -1);
        assert_eq!(sec[0], -1);
    }
}

#[test]
fn test_iter5_tree_speculation_primitives() {
    let dev = HipDevice::init(0).unwrap();
    let st = HipStream::new().unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let mut rng = Rng(0x77ee_59ec);

    let parents = [-1i32, 0, 1, 2, 0, 4, 5];
    let tree_parent_packed = pack_tree_parents_u64(&parents);
    let tree_anc_mask = pack_tree_anc_masks_u64(&parents);
    let t_tree = parents.len();
    let branches: [&[usize]; 2] = [&[0, 1, 2, 3], &[0, 4, 5, 6]];

    // 1. GDP tree conv+silu+l2norm_tree & recurrent_scan_tree (< 1e-5 vs sequential branches)
    for &(h_qk, h_v, k_hh, d_k, d_v) in &[(4usize, 4usize, 3usize, 128usize, 64usize), (4, 4, 2, 64, 32)] {
        let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
        let src_stride = c_q + c_k + c_v;
        let src: Vec<f32> = (0..t_tree * src_stride).map(|_| rng.next_f32(-1.4, 1.4)).collect();
        let sq0: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let sk0: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let sv0: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let wq: Vec<f32> = (0..4 * c_q).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let wk: Vec<f32> = (0..4 * c_k).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let wv: Vec<f32> = (0..4 * c_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let logit_stride = h_v * k_hh;
        let dl: Vec<f32> = (0..t_tree * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let bl: Vec<f32> = (0..t_tree * logit_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let dt_b: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.0, 0.5)).collect();
        let s0: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect();

        let d_src = DevBuf::from_slice(&src).unwrap();
        let d_sq_t = DevBuf::from_slice(&sq0).unwrap();
        let d_sk_t = DevBuf::from_slice(&sk0).unwrap();
        let d_sv_t = DevBuf::from_slice(&sv0).unwrap();
        let (d_wq, d_wk, d_wv) = (DevBuf::from_slice(&wq).unwrap(), DevBuf::from_slice(&wk).unwrap(), DevBuf::from_slice(&wv).unwrap());
        let d_oq_t = DevBuf::<f32>::alloc(t_tree * c_q).unwrap();
        let d_ok_t = DevBuf::<f32>::alloc(t_tree * c_k).unwrap();
        let d_ov_t = DevBuf::<f32>::alloc(t_tree * c_v).unwrap();
        let d_ck_q = DevBuf::<f32>::alloc(t_tree * 3 * c_q).unwrap();
        let d_ck_k = DevBuf::<f32>::alloc(t_tree * 3 * c_k).unwrap();
        let d_ck_v = DevBuf::<f32>::alloc(t_tree * 3 * c_v).unwrap();

        k.gdp_conv_silu_l2norm_tree(
            d_src.as_u64(), d_src.as_u64() + (c_q * 4) as u64, d_src.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32,
            d_sq_t.as_u64(), d_sk_t.as_u64(), d_sv_t.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
            d_oq_t.as_u64(), d_ok_t.as_u64(), d_ov_t.as_u64(), t_tree as i32, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32,
            1.0 / (d_k as f32).sqrt(), 1e-6, d_ck_q.as_u64(), d_ck_k.as_u64(), d_ck_v.as_u64(), 0, t_tree as i32, tree_parent_packed, &st,
        ).unwrap();

        let d_dl = DevBuf::from_slice(&dl).unwrap();
        let d_bl = DevBuf::from_slice(&bl).unwrap();
        let d_dt = DevBuf::from_slice(&dt_b).unwrap();
        let d_al = DevBuf::from_slice(&a_log).unwrap();
        let d_s_t = DevBuf::from_slice(&s0).unwrap();
        let d_o_t = DevBuf::<f32>::alloc(t_tree * h_v * d_v).unwrap();
        let d_br_s = DevBuf::<f32>::alloc(t_tree * h_v * d_v * d_k).unwrap();
        let d_ck_s = DevBuf::<f32>::alloc(t_tree * h_v * d_v * d_k).unwrap();

        k.gdp_recurrent_scan_tree(
            d_oq_t.as_u64(), d_ok_t.as_u64(), d_ov_t.as_u64(), d_dl.as_u64(), d_bl.as_u64(),
            d_dt.as_u64(), d_al.as_u64(), d_s_t.as_u64(), d_o_t.as_u64(), d_br_s.as_u64(),
            t_tree as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32,
            true, 0.2, d_ck_s.as_u64(), h_v * d_v * d_k, t_tree as i32, tree_parent_packed, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let mut h_o_t = vec![0.0f32; t_tree * h_v * d_v];
        let mut h_cks = vec![0.0f32; t_tree * h_v * d_v * d_k];
        d_o_t.copy_to_host(&mut h_o_t).unwrap();
        d_ck_s.copy_to_host(&mut h_cks).unwrap();

        for br in branches {
            let blen = br.len();
            let mut br_src = vec![0.0f32; blen * src_stride];
            let mut br_dl = vec![0.0f32; blen * logit_stride];
            let mut br_bl = vec![0.0f32; blen * logit_stride];
            for (bi, &nid) in br.iter().enumerate() {
                br_src[bi * src_stride..(bi + 1) * src_stride].copy_from_slice(&src[nid * src_stride..(nid + 1) * src_stride]);
                br_dl[bi * logit_stride..(bi + 1) * logit_stride].copy_from_slice(&dl[nid * logit_stride..(nid + 1) * logit_stride]);
                br_bl[bi * logit_stride..(bi + 1) * logit_stride].copy_from_slice(&bl[nid * logit_stride..(nid + 1) * logit_stride]);
            }
            let d_bsrc = DevBuf::from_slice(&br_src).unwrap();
            let (d_bsq, d_bsk, d_bsv) = (DevBuf::from_slice(&sq0).unwrap(), DevBuf::from_slice(&sk0).unwrap(), DevBuf::from_slice(&sv0).unwrap());
            let (d_boq, d_bok, d_bov) = (DevBuf::<f32>::alloc(blen * c_q).unwrap(), DevBuf::<f32>::alloc(blen * c_k).unwrap(), DevBuf::<f32>::alloc(blen * c_v).unwrap());
            k.gdp_conv_silu_l2norm(
                d_bsrc.as_u64(), d_bsrc.as_u64() + (c_q * 4) as u64, d_bsrc.as_u64() + ((c_q + c_k) * 4) as u64, src_stride as i32,
                d_bsq.as_u64(), d_bsk.as_u64(), d_bsv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                d_boq.as_u64(), d_bok.as_u64(), d_bov.as_u64(), blen as i32, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32,
                1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0, &st,
            ).unwrap();
            let d_bdl = DevBuf::from_slice(&br_dl).unwrap();
            let d_bbl = DevBuf::from_slice(&br_bl).unwrap();
            let d_bs = DevBuf::from_slice(&s0).unwrap();
            let d_bo = DevBuf::<f32>::alloc(blen * h_v * d_v).unwrap();
            k.gdp_recurrent_scan(d_boq.as_u64(), d_bok.as_u64(), d_bov.as_u64(), d_bdl.as_u64(), d_bbl.as_u64(), d_dt.as_u64(), d_al.as_u64(), d_bs.as_u64(), d_bo.as_u64(), blen as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, logit_stride as i32, true, 0.2, 0, 0, 0, &st).unwrap();
            st.synchronize().unwrap();
            let mut h_bo = vec![0.0f32; blen * h_v * d_v];
            let mut h_bs = vec![0.0f32; s0.len()];
            d_bo.copy_to_host(&mut h_bo).unwrap();
            d_bs.copy_to_host(&mut h_bs).unwrap();
            for (bi, &nid) in br.iter().enumerate() {
                let sl_t = &h_o_t[nid * h_v * d_v..(nid + 1) * h_v * d_v];
                let sl_b = &h_bo[bi * h_v * d_v..(bi + 1) * h_v * d_v];
                assert!(max_abs_diff(sl_t, sl_b) < 1e-5, "GDP tree O node={nid} diff={}", max_abs_diff(sl_t, sl_b));
            }
            let last_nid = *br.last().unwrap();
            let ck_end = &h_cks[last_nid * s0.len()..(last_nid + 1) * s0.len()];
            assert!(max_abs_diff(ck_end, &h_bs) < 1e-5, "GDP tree ck_s node={last_nid}");
        }
    }

    // 2. DSA Indexer + Sparse MQA Tree (FP8 & F32, spanning page 4096) + compact_paged_kv_rows
    for &use_fp8 in &[true, false] {
        let base_pos = 4093usize;
        let s_total = base_pos + t_tree;
        let (n_heads, head_dim, h_idx, d_idx, topk) = (16usize, 256usize, 4usize, 64usize, 64usize);
        let ptok = 4096usize;

        let kv_all: Vec<f32> = (0..s_total * head_dim).map(|_| rng.next_f32(-1.2, 1.2)).collect();
        let idx_k_all: Vec<f32> = (0..s_total * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let q_tree: Vec<f32> = (0..t_tree * n_heads * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let q_idx_tree: Vec<f32> = (0..t_tree * h_idx * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let w_idx: Vec<f32> = (0..t_tree * h_idx).map(|_| rng.next_f32(0.1, 0.8)).collect();

        let d_kv_src = DevBuf::from_slice(&kv_all).unwrap();
        let d_ik_src = DevBuf::from_slice(&idx_k_all).unwrap();
        let d_qt = DevBuf::from_slice(&q_tree).unwrap();
        let d_qit = DevBuf::from_slice(&q_idx_tree).unwrap();
        let d_wit = DevBuf::from_slice(&w_idx).unwrap();
        let d_scores = DevBuf::<f32>::alloc(t_tree * s_total).unwrap();
        let d_tidx = DevBuf::<i32>::alloc(t_tree * topk).unwrap();
        let d_out_tree = DevBuf::<f32>::alloc(t_tree * n_heads * head_dim).unwrap();
        let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(t_tree, n_heads, head_dim)).unwrap();

        let (kq0, kq1) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap());
        let (ks0, ks1) = (DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (ikq0, ikq1) = (DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap());
        let (iks0, iks1) = (DevBuf::<f32>::alloc_zeroed(ptok).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok).unwrap());
        let (kf0, kf1) = (DevBuf::<f32>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * head_dim).unwrap());
        let (ikf0, ikf1) = (DevBuf::<f32>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * d_idx).unwrap());

        let d_kqp = DevBuf::from_slice(&[kq0.as_u64(), kq1.as_u64()]).unwrap();
        let d_ksp = DevBuf::from_slice(&[ks0.as_u64(), ks1.as_u64()]).unwrap();
        let d_ikqp = DevBuf::from_slice(&[ikq0.as_u64(), ikq1.as_u64()]).unwrap();
        let d_iksp = DevBuf::from_slice(&[iks0.as_u64(), iks1.as_u64()]).unwrap();
        let kv_fp8 = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_kqp.as_u64(), v_s_pages: d_ksp.as_u64() };
        let d_kfp = DevBuf::from_slice(&[kf0.as_u64(), kf1.as_u64()]).unwrap();
        let d_ikfp = DevBuf::from_slice(&[ikf0.as_u64(), ikf1.as_u64()]).unwrap();
        let kv_f32 = PagedKvF32Ptrs { k_pages: d_kfp.as_u64(), v_pages: d_kfp.as_u64() };

        if use_fp8 {
            k.quant_kv_paged_fp8(d_kv_src.as_u64(), d_kv_src.as_u64(), head_dim as i32, &kv_fp8, s_total as i32, head_dim as i32, 0, &st).unwrap();
            k.quant_idxk_paged_fp8(d_ik_src.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), s_total as i32, d_idx as i32, 0, &st).unwrap();
            k.dsa_idx_scores_paged_fp8_tree(d_qit.as_u64(), d_wit.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_scores.as_u64(), t_tree as i32, s_total as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), tree_anc_mask, &st).unwrap();
            k.dsa_topk_select(d_scores.as_u64(), d_tidx.as_u64(), t_tree as i32, s_total as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_fp8_tree(d_qt.as_u64(), &kv_fp8, d_tidx.as_u64(), d_out_tree.as_u64(), d_part.as_u64(), t_tree as i32, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, tree_anc_mask, &st).unwrap();
        } else {
            k.copy_kv_paged_f32(d_kv_src.as_u64(), d_kv_src.as_u64(), head_dim as i32, &kv_f32, s_total as i32, head_dim as i32, 0, &st).unwrap();
            k.copy_idxk_paged_f32(d_ik_src.as_u64(), d_ikfp.as_u64(), s_total as i32, d_idx as i32, 0, &st).unwrap();
            k.dsa_idx_scores_paged_f32_tree(d_qit.as_u64(), d_wit.as_u64(), d_ikfp.as_u64(), d_scores.as_u64(), t_tree as i32, s_total as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), tree_anc_mask, &st).unwrap();
            k.dsa_topk_select(d_scores.as_u64(), d_tidx.as_u64(), t_tree as i32, s_total as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_f32_tree(d_qt.as_u64(), &kv_f32, d_tidx.as_u64(), d_out_tree.as_u64(), d_part.as_u64(), t_tree as i32, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, tree_anc_mask, &st).unwrap();
        }
        st.synchronize().unwrap();

        let mut h_scores = vec![0.0f32; t_tree * s_total];
        let mut h_tidx = vec![0i32; t_tree * topk];
        let mut h_out_t = vec![0.0f32; t_tree * n_heads * head_dim];
        d_scores.copy_to_host(&mut h_scores).unwrap();
        d_tidx.copy_to_host(&mut h_tidx).unwrap();
        d_out_tree.copy_to_host(&mut h_out_t).unwrap();

        for ni in 0..t_tree {
            let mask = ((tree_anc_mask >> (ni * 8)) & 0xFF) as u8;
            for nj in 0..t_tree {
                let sc = h_scores[ni * s_total + base_pos + nj];
                if (mask & (1u8 << nj)) == 0 {
                    assert!(sc.is_infinite() && sc.is_sign_negative(), "node {ni} must mask non-ancestor {nj}, got {sc}");
                } else {
                    assert!(sc.is_finite(), "node {ni} ancestor {nj} should be finite");
                }
            }
            for &id in &h_tidx[ni * topk..(ni + 1) * topk] {
                if id >= base_pos as i32 {
                    let off = (id as usize) - base_pos;
                    assert!((mask & (1u8 << off)) != 0, "node {ni} topk included non-ancestor {id}");
                }
            }
        }

        let alt = branches[1];
        let mut alt_kv = kv_all[..(base_pos + 4) * head_dim].to_vec();
        let mut alt_ik = idx_k_all[..(base_pos + 4) * d_idx].to_vec();
        let mut alt_q = vec![0.0f32; 4 * n_heads * head_dim];
        let mut alt_qi = vec![0.0f32; 4 * h_idx * d_idx];
        let mut alt_wi = vec![0.0f32; 4 * h_idx];
        for (bi, &nid) in alt.iter().enumerate() {
            alt_kv[(base_pos + bi) * head_dim..(base_pos + bi + 1) * head_dim].copy_from_slice(&kv_all[(base_pos + nid) * head_dim..(base_pos + nid + 1) * head_dim]);
            alt_ik[(base_pos + bi) * d_idx..(base_pos + bi + 1) * d_idx].copy_from_slice(&idx_k_all[(base_pos + nid) * d_idx..(base_pos + nid + 1) * d_idx]);
            alt_q[bi * n_heads * head_dim..(bi + 1) * n_heads * head_dim].copy_from_slice(&q_tree[nid * n_heads * head_dim..(nid + 1) * n_heads * head_dim]);
            alt_qi[bi * h_idx * d_idx..(bi + 1) * h_idx * d_idx].copy_from_slice(&q_idx_tree[nid * h_idx * d_idx..(nid + 1) * h_idx * d_idx]);
            alt_wi[bi * h_idx..(bi + 1) * h_idx].copy_from_slice(&w_idx[nid * h_idx..(nid + 1) * h_idx]);
        }

        let packed_alt = pack_u8_path_u64(alt);
        if use_fp8 {
            k.compact_paged_kv_rows(Some(&kv_fp8), d_ikqp.as_u64(), d_iksp.as_u64(), None, 0, base_pos as i32, packed_alt, 4, head_dim as i32, d_idx as i32, &st).unwrap();
        } else {
            k.compact_paged_kv_rows(None, 0, 0, Some(&kv_f32), d_ikfp.as_u64(), base_pos as i32, packed_alt, 4, head_dim as i32, d_idx as i32, &st).unwrap();
        }

        let d_alt_kv = DevBuf::from_slice(&alt_kv).unwrap();
        let d_alt_ik = DevBuf::from_slice(&alt_ik).unwrap();
        let d_aq = DevBuf::from_slice(&alt_q).unwrap();
        let d_aqi = DevBuf::from_slice(&alt_qi).unwrap();
        let d_awi = DevBuf::from_slice(&alt_wi).unwrap();
        let d_asc_cmp = DevBuf::<f32>::alloc(4 * (base_pos + 4)).unwrap();
        let d_asc_ref = DevBuf::<f32>::alloc(4 * (base_pos + 4)).unwrap();
        let d_atidx_cmp = DevBuf::<i32>::alloc(4 * topk).unwrap();
        let d_atidx_ref = DevBuf::<i32>::alloc(4 * topk).unwrap();
        let d_aout_cmp = DevBuf::<f32>::alloc(4 * n_heads * head_dim).unwrap();
        let d_aout_ref = DevBuf::<f32>::alloc(4 * n_heads * head_dim).unwrap();

        let (rkq0, rkq1) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap());
        let (rks0, rks1) = (DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (rikq0, rikq1) = (DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap());
        let (riks0, riks1) = (DevBuf::<f32>::alloc_zeroed(ptok).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok).unwrap());
        let (rkf0, rkf1) = (DevBuf::<f32>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * head_dim).unwrap());
        let (rikf0, rikf1) = (DevBuf::<f32>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * d_idx).unwrap());
        let dr_kqp = DevBuf::from_slice(&[rkq0.as_u64(), rkq1.as_u64()]).unwrap();
        let dr_ksp = DevBuf::from_slice(&[rks0.as_u64(), rks1.as_u64()]).unwrap();
        let dr_ikqp = DevBuf::from_slice(&[rikq0.as_u64(), rikq1.as_u64()]).unwrap();
        let dr_iksp = DevBuf::from_slice(&[riks0.as_u64(), riks1.as_u64()]).unwrap();
        let rkv_fp8 = PagedKvPtrs { k_q_pages: dr_kqp.as_u64(), k_s_pages: dr_ksp.as_u64(), v_q_pages: dr_kqp.as_u64(), v_s_pages: dr_ksp.as_u64() };
        let dr_kfp = DevBuf::from_slice(&[rkf0.as_u64(), rkf1.as_u64()]).unwrap();
        let dr_ikfp = DevBuf::from_slice(&[rikf0.as_u64(), rikf1.as_u64()]).unwrap();
        let rkv_f32 = PagedKvF32Ptrs { k_pages: dr_kfp.as_u64(), v_pages: dr_kfp.as_u64() };

        if use_fp8 {
            k.quant_kv_paged_fp8(d_alt_kv.as_u64(), d_alt_kv.as_u64(), head_dim as i32, &rkv_fp8, (base_pos + 4) as i32, head_dim as i32, 0, &st).unwrap();
            k.quant_idxk_paged_fp8(d_alt_ik.as_u64(), dr_ikqp.as_u64(), dr_iksp.as_u64(), (base_pos + 4) as i32, d_idx as i32, 0, &st).unwrap();
            k.dsa_idx_scores_paged_fp8(d_aqi.as_u64(), d_awi.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_asc_cmp.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), &st).unwrap();
            k.dsa_idx_scores_paged_fp8(d_aqi.as_u64(), d_awi.as_u64(), dr_ikqp.as_u64(), dr_iksp.as_u64(), d_asc_ref.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), &st).unwrap();
            k.dsa_topk_select(d_asc_cmp.as_u64(), d_atidx_cmp.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.dsa_topk_select(d_asc_ref.as_u64(), d_atidx_ref.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_fp8(d_aq.as_u64(), &kv_fp8, d_atidx_cmp.as_u64(), d_aout_cmp.as_u64(), d_part.as_u64(), 4, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_fp8(d_aq.as_u64(), &rkv_fp8, d_atidx_ref.as_u64(), d_aout_ref.as_u64(), d_part.as_u64(), 4, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st).unwrap();
        } else {
            k.copy_kv_paged_f32(d_alt_kv.as_u64(), d_alt_kv.as_u64(), head_dim as i32, &rkv_f32, (base_pos + 4) as i32, head_dim as i32, 0, &st).unwrap();
            k.copy_idxk_paged_f32(d_alt_ik.as_u64(), dr_ikfp.as_u64(), (base_pos + 4) as i32, d_idx as i32, 0, &st).unwrap();
            k.dsa_idx_scores_paged_f32(d_aqi.as_u64(), d_awi.as_u64(), d_ikfp.as_u64(), d_asc_cmp.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), &st).unwrap();
            k.dsa_idx_scores_paged_f32(d_aqi.as_u64(), d_awi.as_u64(), dr_ikfp.as_u64(), d_asc_ref.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, h_idx as i32, d_idx as i32, 1.0 / (d_idx as f32).sqrt(), &st).unwrap();
            k.dsa_topk_select(d_asc_cmp.as_u64(), d_atidx_cmp.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.dsa_topk_select(d_asc_ref.as_u64(), d_atidx_ref.as_u64(), 4, (base_pos + 4) as i32, base_pos as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_f32(d_aq.as_u64(), &kv_f32, d_atidx_cmp.as_u64(), d_aout_cmp.as_u64(), d_part.as_u64(), 4, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st).unwrap();
            k.sparse_mqa_attn_paged_f32(d_aq.as_u64(), &rkv_f32, d_atidx_ref.as_u64(), d_aout_ref.as_u64(), d_part.as_u64(), 4, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, topk as i32, &st).unwrap();
        }
        st.synchronize().unwrap();

        let (mut hc_sc, mut hr_sc) = (vec![0.0f32; 4 * (base_pos + 4)], vec![0.0f32; 4 * (base_pos + 4)]);
        let (mut hc_out, mut hr_out) = (vec![0.0f32; 4 * n_heads * head_dim], vec![0.0f32; 4 * n_heads * head_dim]);
        d_asc_cmp.copy_to_host(&mut hc_sc).unwrap();
        d_asc_ref.copy_to_host(&mut hr_sc).unwrap();
        d_aout_cmp.copy_to_host(&mut hc_out).unwrap();
        d_aout_ref.copy_to_host(&mut hr_out).unwrap();

        for (bi, &nid) in alt.iter().enumerate() {
            for pos in 0..=base_pos + bi {
                let dsc = (hc_sc[bi * (base_pos + 4) + pos] - hr_sc[bi * (base_pos + 4) + pos]).abs();
                assert!(dsc < 1e-5, "compact dsa score fp8={use_fp8} bi={bi} pos={pos} dsc={dsc}");
            }
            let ot_sl = &h_out_t[nid * n_heads * head_dim..(nid + 1) * n_heads * head_dim];
            let or_sl = &hr_out[bi * n_heads * head_dim..(bi + 1) * n_heads * head_dim];
            let oc_sl = &hc_out[bi * n_heads * head_dim..(bi + 1) * n_heads * head_dim];
            assert!(max_abs_diff(ot_sl, or_sl) < 1e-5, "tree MQA fp8={use_fp8} node={nid} diff={}", max_abs_diff(ot_sl, or_sl));
            assert!(max_abs_diff(oc_sl, or_sl) < 1e-5, "compact MQA fp8={use_fp8} bi={bi} diff={}", max_abs_diff(oc_sl, or_sl));
        }

        k.compact_paged_kv_rows(Some(&kv_fp8), 0, 0, None, 0, base_pos as i32, packed_alt, 3, head_dim as i32, 0, &st).unwrap();
        st.synchronize().unwrap();
    }
}

#[test]
fn test_iter5_nano_gdp_m15_m16_m17_m27_and_decode_edge_cases() {
    let dev = HipDevice::init(0).unwrap();
    let st = HipStream::new().unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let mut rng = Rng(0x6d9_1516);

    // 1) Exact Nano GDP geometry: H_qk=16, H_v=16, K_hh=3, D_k=128, D_v=128 across T=15, 16, 17, 27
    let (h_qk, h_v, k_hh, d_k, d_v) = (16usize, 16usize, 3usize, 128usize, 128usize);
    let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
    let src_stride = c_q + c_k + c_v + h_v + h_v * k_hh + h_v * d_v; // Nano exact n_gdp_stack
    let off_k = c_q;
    let off_v = c_q + c_k;
    let off_decay = off_v + c_v;
    let off_beta = off_decay + h_v;
    for &t in &[15usize, 16, 17, 27] {
        let proj: Vec<f32> = (0..t * src_stride).map(|_| rng.next_f32(-1.4, 1.4)).collect();
        let sq0: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let sk0: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let sv0: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let wq: Vec<f32> = (0..4 * c_q).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let wk: Vec<f32> = (0..4 * c_k).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let wv: Vec<f32> = (0..4 * c_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let dt_b: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.0, 0.5)).collect();
        let s0: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect();

        let d_proj = DevBuf::from_slice(&proj).unwrap();
        let (d_sq_a, d_sq_b) = (DevBuf::from_slice(&sq0).unwrap(), DevBuf::from_slice(&sq0).unwrap());
        let (d_sk_a, d_sk_b) = (DevBuf::from_slice(&sk0).unwrap(), DevBuf::from_slice(&sk0).unwrap());
        let (d_sv_a, d_sv_b) = (DevBuf::from_slice(&sv0).unwrap(), DevBuf::from_slice(&sv0).unwrap());
        let (d_wq, d_wk, d_wv) = (DevBuf::from_slice(&wq).unwrap(), DevBuf::from_slice(&wk).unwrap(), DevBuf::from_slice(&wv).unwrap());
        let (d_oq_a, d_oq_b) = (DevBuf::<f32>::alloc(t * c_q).unwrap(), DevBuf::<f32>::alloc(t * c_q).unwrap());
        let (d_ok_a, d_ok_b) = (DevBuf::<f32>::alloc(t * c_k).unwrap(), DevBuf::<f32>::alloc(t * c_k).unwrap());
        let (d_ov_a, d_ov_b) = (DevBuf::<f32>::alloc(t * c_v).unwrap(), DevBuf::<f32>::alloc(t * c_v).unwrap());

        k.gdp_conv_silu_update_all(
            d_proj.as_u64(), d_proj.as_u64() + (off_k * 4) as u64, d_proj.as_u64() + (off_v * 4) as u64, src_stride as i32,
            d_sq_a.as_u64(), d_sk_a.as_u64(), d_sv_a.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
            d_oq_a.as_u64(), d_ok_a.as_u64(), d_ov_a.as_u64(), t as i32, c_q as i32, c_k as i32, c_v as i32,
            0, 0, 0, 0, 0, &st,
        ).unwrap();
        k.gdp_l2_norm_qk(
            d_oq_a.as_u64(), d_ok_a.as_u64(), (t * h_qk) as i32, (t * h_qk * k_hh) as i32,
            d_k as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, &st,
        ).unwrap();

        k.gdp_conv_silu_l2norm(
            d_proj.as_u64(), d_proj.as_u64() + (off_k * 4) as u64, d_proj.as_u64() + (off_v * 4) as u64, src_stride as i32,
            d_sq_b.as_u64(), d_sk_b.as_u64(), d_sv_b.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
            d_oq_b.as_u64(), d_ok_b.as_u64(), d_ov_b.as_u64(), t as i32, h_qk as i32, k_hh as i32,
            d_k as i32, c_v as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0, &st,
        ).unwrap();

        let d_dt = DevBuf::from_slice(&dt_b).unwrap();
        let d_al = DevBuf::from_slice(&a_log).unwrap();
        let (d_sa, d_sb) = (DevBuf::from_slice(&s0).unwrap(), DevBuf::from_slice(&s0).unwrap());
        let (d_oa, d_ob) = (DevBuf::<f32>::alloc(t * h_v * d_v).unwrap(), DevBuf::<f32>::alloc(t * h_v * d_v).unwrap());

        k.gdp_recurrent_scan(
            d_oq_b.as_u64(), d_ok_b.as_u64(), d_ov_b.as_u64(),
            d_proj.as_u64() + (off_decay * 4) as u64, d_proj.as_u64() + (off_beta * 4) as u64,
            d_dt.as_u64(), d_al.as_u64(), d_sb.as_u64(), d_ob.as_u64(),
            t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride as i32,
            true, -0.5, 0, 0, 0, &st,
        ).unwrap();
        for ti in 0..t {
            k.gdp_recurrent_scan(
                d_oq_a.as_u64() + (ti * c_q * 4) as u64,
                d_ok_a.as_u64() + (ti * c_k * 4) as u64,
                d_ov_a.as_u64() + (ti * c_v * 4) as u64,
                d_proj.as_u64() + ((ti * src_stride + off_decay) * 4) as u64,
                d_proj.as_u64() + ((ti * src_stride + off_beta) * 4) as u64,
                d_dt.as_u64(), d_al.as_u64(), d_sa.as_u64(),
                d_oa.as_u64() + (ti * h_v * d_v * 4) as u64,
                1, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32, src_stride as i32,
                true, -0.5, 0, 0, 0, &st,
            ).unwrap();
        }
        st.synchronize().unwrap();

        for (da, db, len, lbl) in [
            (&d_oq_a, &d_oq_b, t * c_q, "oq"),
            (&d_ok_a, &d_ok_b, t * c_k, "ok"),
            (&d_ov_a, &d_ov_b, t * c_v, "ov"),
            (&d_sq_a, &d_sq_b, 3 * c_q, "sq"),
            (&d_sk_a, &d_sk_b, 3 * c_k, "sk"),
            (&d_sv_a, &d_sv_b, 3 * c_v, "sv"),
        ] {
            let (mut ha, mut hb) = (vec![0.0f32; len], vec![0.0f32; len]);
            da.copy_to_host(&mut ha).unwrap();
            db.copy_to_host(&mut hb).unwrap();
            assert!(max_abs_diff(&ha, &hb) < 1e-6, "Nano GDP conv T={t} {lbl} diff={}", max_abs_diff(&ha, &hb));
        }

        let (mut hoa, mut hob, mut hsa, mut hsb) = (vec![0.0f32; t * h_v * d_v], vec![0.0f32; t * h_v * d_v], vec![0.0f32; s0.len()], vec![0.0f32; s0.len()]);
        d_oa.copy_to_host(&mut hoa).unwrap();
        d_ob.copy_to_host(&mut hob).unwrap();
        d_sa.copy_to_host(&mut hsa).unwrap();
        d_sb.copy_to_host(&mut hsb).unwrap();
        for row in 0..t {
            let sl_a = &hoa[row * h_v * d_v..(row + 1) * h_v * d_v];
            let sl_b = &hob[row * h_v * d_v..(row + 1) * h_v * d_v];
            let diff = max_abs_diff(sl_a, sl_b);
            let cos = cosine_sim(sl_a, sl_b);
            assert!(diff < 2e-5 && cos > 0.999999, "Nano GDP scan O T={t} row={row} diff={diff} cos={cos}");
        }
        assert!(max_abs_diff(&hsa, &hsb) < 2e-5 && cosine_sim(&hsa, &hsb) > 0.999999, "Nano GDP scan S T={t} diff={}", max_abs_diff(&hsa, &hsb));
    }

    // 2) Tiny/S3K wide_write_rmsnorm_q8 edge cases: D=256 (ng<8), u_b=0, in-place src==dst, out_f32=0 vs q0=0, has_sc=false
    for &(d, s, in_place, no_ub, no_sc, no_out_f32, no_q8) in &[
        (256usize, 4usize, false, true, true, true, false),
        (256, 4, true, false, false, false, false),
        (256, 4, true, true, true, false, true),
        (1024, 4, true, true, false, true, false),
    ] {
        for &t in &[1usize, 4] {
            let src: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-1.5, 1.5)).collect();
            let ua: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
            let ub: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-0.8, 0.8)).collect();
            let wl: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let rl: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let r_l: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let nw: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
            let scr_l: Vec<f32> = (0..t * s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let sc_nw: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();

            let d_src_a = DevBuf::from_slice(&src).unwrap();
            let d_src_b = DevBuf::from_slice(&src).unwrap();
            let d_dst_a = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
            let d_dst_b = DevBuf::<f32>::alloc_zeroed(t * s * d).unwrap();
            let d_ua = DevBuf::from_slice(&ua).unwrap();
            let d_ub = DevBuf::from_slice(&ub).unwrap();
            let d_wl = DevBuf::from_slice(&wl).unwrap();
            let d_rl = DevBuf::from_slice(&rl).unwrap();
            let d_r_l = DevBuf::from_slice(&r_l).unwrap();
            let d_nw = DevBuf::from_slice(&nw).unwrap();
            let d_scr_l = DevBuf::from_slice(&scr_l).unwrap();
            let d_scnw = DevBuf::from_slice(&sc_nw).unwrap();
            let d_of_a = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let d_of_b = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let d_scf_a = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let d_scf_b = DevBuf::<f32>::alloc_zeroed(t * d).unwrap();
            let qm_a = OwnedQ8Scratch::alloc(t * d);
            let qm_b = OwnedQ8Scratch::alloc(t * d);
            let qs_a = OwnedQ8Scratch::alloc(t * d);
            let qs_b = OwnedQ8Scratch::alloc(t * d);
            let zero_q8 = SkQ8ActScratch::default();

            let dst_ptr_a = if in_place { d_src_a.as_u64() } else { d_dst_a.as_u64() };
            let dst_ptr_b = if in_place { d_src_b.as_u64() } else { d_dst_b.as_u64() };
            let ub_p = if no_ub { 0 } else { d_ub.as_u64() };

            k.wide_write(d_src_a.as_u64(), dst_ptr_a, d_ua.as_u64(), ub_p, d_wl.as_u64(), d_rl.as_u64(), t as i32, s as i32, d as i32, 0.98, &st).unwrap();
            if no_q8 {
                k.wide_read_rmsnorm(dst_ptr_a, d_r_l.as_u64(), d_nw.as_u64(), d_of_a.as_u64(), t as i32, s as i32, d as i32, 1e-6, &st).unwrap();
            } else {
                k.wide_read_rmsnorm_q8(dst_ptr_a, d_r_l.as_u64(), d_nw.as_u64(), if no_out_f32 { 0 } else { d_of_a.as_u64() }, &qm_a.scratch, t as i32, s as i32, d as i32, 1e-6, true, false, &st).unwrap();
            }
            if !no_sc {
                k.wide_read_rmsnorm_q8(dst_ptr_a, d_scr_l.as_u64(), d_scnw.as_u64(), if no_out_f32 { 0 } else { d_scf_a.as_u64() }, &qs_a.scratch, t as i32, s as i32, d as i32, 1e-6, true, false, &st).unwrap();
            }

            k.wide_write_rmsnorm_q8(
                d_src_b.as_u64(), dst_ptr_b, d_ua.as_u64(), ub_p, d_wl.as_u64(), d_rl.as_u64(), 0.98,
                d_r_l.as_u64(), d_nw.as_u64(), if no_out_f32 { 0 } else { d_of_b.as_u64() },
                if no_q8 { &zero_q8 } else { &qm_b.scratch }, true, false,
                if no_sc { 0 } else { d_scr_l.as_u64() }, if no_sc { 0 } else { d_scnw.as_u64() },
                if no_sc || no_out_f32 { 0 } else { d_scf_b.as_u64() },
                if no_sc { None } else { Some(&qs_b.scratch) },
                true, false, t as i32, s as i32, d as i32, 1e-6, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let (mut ha, mut hb) = (vec![0.0f32; t * s * d], vec![0.0f32; t * s * d]);
            if in_place {
                d_src_a.copy_to_host(&mut ha).unwrap();
                d_src_b.copy_to_host(&mut hb).unwrap();
            } else {
                d_dst_a.copy_to_host(&mut ha).unwrap();
                d_dst_b.copy_to_host(&mut hb).unwrap();
            }
            assert!(max_abs_diff(&ha, &hb) < 1e-6, "edge dst D={d} in_place={in_place}");
            if !no_out_f32 {
                let (mut ofa, mut ofb) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
                d_of_a.copy_to_host(&mut ofa).unwrap();
                d_of_b.copy_to_host(&mut ofb).unwrap();
                assert!(max_abs_diff(&ofa, &ofb) < 1e-5, "edge of D={d}");
            }
            if !no_q8 {
                let (mut q0a, mut q0b) = (vec![0i8; t * d], vec![0i8; t * d]);
                qm_a._q0.copy_to_host(&mut q0a).unwrap();
                qm_b._q0.copy_to_host(&mut q0b).unwrap();
                assert_eq!(q0a, q0b, "edge q0 D={d}");
            }
        }
    }
}

#[test]
fn test_iter5_parity_regression_probes() {
    let dev = HipDevice::init(0).unwrap();
    let st = HipStream::new().unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let mut rng = Rng(0x529_1516);

    // A) Exact Nano GDP geometry: H_qk=24, H_v=24, K_hh=3, D_k=128, D_v=64, has_lb=false, T=15,16,17,27
    // plus Tiny GDP geometry: H_qk=4, H_v=4, K_hh=3, D_k=128, D_v=64, has_lb=false, T=15,16,17 + 16x(T=1) decode
    for &(h_qk, h_v, k_hh, d_k, d_v, has_lb, seq_steps) in &[
        (24usize, 24usize, 3usize, 128usize, 64usize, false, false),
        (4, 4, 3, 128, 64, false, false),
        (4, 4, 3, 128, 64, false, true),
    ] {
        let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
        let src_stride = c_q + c_k + c_v + h_v * d_v + h_v * k_hh + h_v;
        let off_k = c_q;
        let off_v = c_q + c_k;
        let off_decay = off_v + c_v + h_v * d_v;
        let off_beta = off_decay + h_v;
        let off_og = off_v + c_v;
        for &t in &[15usize, 16, 17, 27] {
            if seq_steps && t != 16 { continue; }
            let proj: Vec<f32> = (0..t * src_stride).map(|_| rng.next_f32(-1.4, 1.4)).collect();
            let sq0: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sk0: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let sv0: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let wq: Vec<f32> = (0..4 * c_q).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wk: Vec<f32> = (0..4 * c_k).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let wv: Vec<f32> = (0..4 * c_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
            let dt_b: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.2, 0.2)).collect();
            let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.0, 0.5)).collect();
            let nw: Vec<f32> = (0..h_v * d_v).map(|_| rng.next_f32(0.5, 1.5)).collect();
            let s0: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect();

            let d_proj = DevBuf::from_slice(&proj).unwrap();
            let (d_sq_u, d_sq_f) = (DevBuf::from_slice(&sq0).unwrap(), DevBuf::from_slice(&sq0).unwrap());
            let (d_sk_u, d_sk_f) = (DevBuf::from_slice(&sk0).unwrap(), DevBuf::from_slice(&sk0).unwrap());
            let (d_sv_u, d_sv_f) = (DevBuf::from_slice(&sv0).unwrap(), DevBuf::from_slice(&sv0).unwrap());
            let (d_wq, d_wk, d_wv) = (DevBuf::from_slice(&wq).unwrap(), DevBuf::from_slice(&wk).unwrap(), DevBuf::from_slice(&wv).unwrap());
            let (d_oq_u, d_oq_f) = (DevBuf::<f32>::alloc(t * c_q).unwrap(), DevBuf::<f32>::alloc(t * c_q).unwrap());
            let (d_ok_u, d_ok_f) = (DevBuf::<f32>::alloc(t * c_k).unwrap(), DevBuf::<f32>::alloc(t * c_k).unwrap());
            let (d_ov_u, d_ov_f) = (DevBuf::<f32>::alloc(t * c_v).unwrap(), DevBuf::<f32>::alloc(t * c_v).unwrap());

            if !seq_steps {
                k.gdp_conv_silu_update_all(
                    d_proj.as_u64(), d_proj.as_u64() + (off_k * 4) as u64, d_proj.as_u64() + (off_v * 4) as u64, src_stride as i32,
                    d_sq_u.as_u64(), d_sk_u.as_u64(), d_sv_u.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                    d_oq_u.as_u64(), d_ok_u.as_u64(), d_ov_u.as_u64(), t as i32, c_q as i32, c_k as i32, c_v as i32,
                    0, 0, 0, 0, 0, &st,
                ).unwrap();
                k.gdp_l2_norm_qk(
                    d_oq_u.as_u64(), d_ok_u.as_u64(), (t * h_qk) as i32, (t * h_qk * k_hh) as i32,
                    d_k as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, &st,
                ).unwrap();
                k.gdp_conv_silu_l2norm(
                    d_proj.as_u64(), d_proj.as_u64() + (off_k * 4) as u64, d_proj.as_u64() + (off_v * 4) as u64, src_stride as i32,
                    d_sq_f.as_u64(), d_sk_f.as_u64(), d_sv_f.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                    d_oq_f.as_u64(), d_ok_f.as_u64(), d_ov_f.as_u64(), t as i32, h_qk as i32, k_hh as i32,
                    d_k as i32, c_v as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0, &st,
                ).unwrap();
            } else {
                for ti in 0..t {
                    k.gdp_conv_silu_update_all(
                        d_proj.as_u64() + (ti * src_stride * 4) as u64,
                        d_proj.as_u64() + ((ti * src_stride + off_k) * 4) as u64,
                        d_proj.as_u64() + ((ti * src_stride + off_v) * 4) as u64,
                        src_stride as i32,
                        d_sq_u.as_u64(), d_sk_u.as_u64(), d_sv_u.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                        d_oq_u.as_u64() + (ti * c_q * 4) as u64,
                        d_ok_u.as_u64() + (ti * c_k * 4) as u64,
                        d_ov_u.as_u64() + (ti * c_v * 4) as u64,
                        1, c_q as i32, c_k as i32, c_v as i32, 0, 0, 0, 0, 0, &st,
                    ).unwrap();
                    k.gdp_l2_norm_qk(
                        d_oq_u.as_u64() + (ti * c_q * 4) as u64,
                        d_ok_u.as_u64() + (ti * c_k * 4) as u64,
                        h_qk as i32, (h_qk * k_hh) as i32, d_k as i32, 1.0 / (d_k as f32).sqrt(), 1e-6, &st,
                    ).unwrap();
                    k.gdp_conv_silu_l2norm(
                        d_proj.as_u64() + (ti * src_stride * 4) as u64,
                        d_proj.as_u64() + ((ti * src_stride + off_k) * 4) as u64,
                        d_proj.as_u64() + ((ti * src_stride + off_v) * 4) as u64,
                        src_stride as i32,
                        d_sq_f.as_u64(), d_sk_f.as_u64(), d_sv_f.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                        d_oq_f.as_u64() + (ti * c_q * 4) as u64,
                        d_ok_f.as_u64() + (ti * c_k * 4) as u64,
                        d_ov_f.as_u64() + (ti * c_v * 4) as u64,
                        1, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32, 1.0 / (d_k as f32).sqrt(), 1e-6,
                        0, 0, 0, 0, 0, &st,
                    ).unwrap();
                }
            }

            let d_dt = DevBuf::from_slice(&dt_b).unwrap();
            let d_al = DevBuf::from_slice(&a_log).unwrap();
            let d_nw = DevBuf::from_slice(&nw).unwrap();
            let (d_su, d_sf) = (DevBuf::from_slice(&s0).unwrap(), DevBuf::from_slice(&s0).unwrap());
            let (d_ou, d_of) = (DevBuf::<f32>::alloc(t * h_v * d_v).unwrap(), DevBuf::<f32>::alloc(t * h_v * d_v).unwrap());
            let d_osc = DevBuf::<f32>::alloc(t * h_v * d_v).unwrap();
            for ti in 0..t {
                k.gdp_recurrent_scan_gated(
                    d_oq_u.as_u64() + (ti * c_q * 4) as u64,
                    d_ok_u.as_u64() + (ti * c_k * 4) as u64,
                    d_ov_u.as_u64() + (ti * c_v * 4) as u64,
                    d_proj.as_u64() + ((ti * src_stride + off_decay) * 4) as u64,
                    d_proj.as_u64() + ((ti * src_stride + off_beta) * 4) as u64,
                    d_dt.as_u64(), d_al.as_u64(), d_su.as_u64(),
                    d_ou.as_u64() + (ti * h_v * d_v * 4) as u64, 0,
                    d_proj.as_u64() + ((ti * src_stride + off_og) * 4) as u64, d_nw.as_u64(),
                    1, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                    src_stride as i32, src_stride as i32, has_lb, 0.0, 1e-5, 0, 0, 0, &st,
                ).unwrap();
            }
            k.gdp_recurrent_scan_gated(
                d_oq_f.as_u64(), d_ok_f.as_u64(), d_ov_f.as_u64(),
                d_proj.as_u64() + (off_decay * 4) as u64,
                d_proj.as_u64() + (off_beta * 4) as u64,
                d_dt.as_u64(), d_al.as_u64(), d_sf.as_u64(),
                d_of.as_u64(), d_osc.as_u64(),
                d_proj.as_u64() + (off_og * 4) as u64, d_nw.as_u64(),
                t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                src_stride as i32, src_stride as i32, has_lb, 0.0, 1e-5, 0, 0, 0, &st,
            ).unwrap();
            st.synchronize().unwrap();

            for (da, db, len, lbl) in [
                (&d_oq_u, &d_oq_f, t * c_q, "oq"),
                (&d_ok_u, &d_ok_f, t * c_k, "ok"),
                (&d_ov_u, &d_ov_f, t * c_v, "ov"),
                (&d_ou, &d_of, t * h_v * d_v, "onorm"),
            ] {
                let (mut ha, mut hb) = (vec![0.0f32; len], vec![0.0f32; len]);
                da.copy_to_host(&mut ha).unwrap();
                db.copy_to_host(&mut hb).unwrap();
                let diff = max_abs_diff(&ha, &hb);
                let cos = cosine_sim(&ha, &hb);
                if lbl == "oq" || lbl == "ok" || lbl == "ov" {
                    assert!(diff < 1e-6 && cos > 0.9999999, "conv probe h={h_v} dv={d_v} seq={seq_steps} T={t} {lbl} diff={diff} cos={cos}");
                } else {
                    assert!(diff < 5e-5 && cos > 0.999998, "probe h={h_v} dv={d_v} seq={seq_steps} T={t} {lbl} diff={diff} cos={cos}");
                }
            }

            // Explicit pure CPU F32 scalar reference check on Nano scan R_WAVE=1 (T>=16) and R_WAVE=2 (T=15..27)
            if h_v == 24 && !seq_steps {
                let mut oq_cpu = vec![0.0f32; t * c_q];
                let mut ok_cpu = vec![0.0f32; t * c_k];
                let mut ov_cpu = vec![0.0f32; t * c_v];
                d_oq_u.copy_to_host(&mut oq_cpu).unwrap();
                d_ok_u.copy_to_host(&mut ok_cpu).unwrap();
                d_ov_u.copy_to_host(&mut ov_cpu).unwrap();
                let mut s_ref = s0.clone();
                let mut o_ref = vec![0.0f32; t * h_v * d_v];
                let softplus = |x: f32| if x > 20.0 { x } else { (1.0f32 + x.exp()).ln() };
                let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
                for tt in 0..t {
                    for h in 0..h_v {
                        let neg_exp_a = -(a_log[h].exp());
                        let dl = proj[tt * src_stride + off_decay + h] + dt_b[h];
                        let eg = (neg_exp_a * softplus(dl)).exp();
                        let sbase = h * d_v * d_k;
                        for v in &mut s_ref[sbase..sbase + d_v * d_k] {
                            *v *= eg;
                        }
                        for p in 0..k_hh {
                            let bp = sigmoid(proj[tt * src_stride + off_beta + h * k_hh + p]);
                            let k_sl = &ok_cpu[(tt * h_qk + h) * k_hh * d_k + p * d_k..(tt * h_qk + h) * k_hh * d_k + (p + 1) * d_k];
                            for r in 0..d_v {
                                let row = &mut s_ref[sbase + r * d_k..sbase + (r + 1) * d_k];
                                let dot: f32 = row.iter().zip(k_sl).map(|(&a, &b)| a * b).sum();
                                let v_val = ov_cpu[(tt * h_v + h) * k_hh * d_v + p * d_v + r];
                                let delta = bp * (v_val - dot);
                                for c_i in 0..d_k {
                                    row[c_i] += delta * k_sl[c_i];
                                }
                            }
                        }
                        let q_sl = &oq_cpu[(tt * h_qk + h) * d_k..(tt * h_qk + h + 1) * d_k];
                        for r in 0..d_v {
                            let row = &s_ref[sbase + r * d_k..sbase + (r + 1) * d_k];
                            o_ref[(tt * h_v + h) * d_v + r] = row.iter().zip(q_sl).map(|(&a, &b)| a * b).sum();
                        }
                    }
                }
                for &rw in &[1i32, 2i32] {
                    let d_sr = DevBuf::from_slice(&s0).unwrap();
                    let d_or = DevBuf::<f32>::alloc(t * h_v * d_v).unwrap();
                    k.gdp_recurrent_scan_with_rw(
                        d_oq_u.as_u64(), d_ok_u.as_u64(), d_ov_u.as_u64(),
                        d_proj.as_u64() + (off_decay * 4) as u64, d_proj.as_u64() + (off_beta * 4) as u64,
                        d_dt.as_u64(), d_al.as_u64(), d_sr.as_u64(), d_or.as_u64(),
                        t as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                        src_stride as i32, false, 0.0, 0, 0, 0, rw, &st,
                    ).unwrap();
                    st.synchronize().unwrap();
                    let (mut ho, mut hs) = (vec![0.0f32; o_ref.len()], vec![0.0f32; s_ref.len()]);
                    d_or.copy_to_host(&mut ho).unwrap();
                    d_sr.copy_to_host(&mut hs).unwrap();
                    for row in 0..t {
                        let d_row = max_abs_diff(&o_ref[row * h_v * d_v..(row + 1) * h_v * d_v], &ho[row * h_v * d_v..(row + 1) * h_v * d_v]);
                        let c_row = cosine_sim(&o_ref[row * h_v * d_v..(row + 1) * h_v * d_v], &ho[row * h_v * d_v..(row + 1) * h_v * d_v]);
                        assert!(d_row < 5e-5 && c_row > 0.999999, "CPU vs GPU rw={rw} T={t} row={row} diff={d_row} cos={c_row}");
                    }
                    let ds = max_abs_diff(&s_ref, &hs);
                    assert!(ds < 5e-5, "CPU vs GPU state rw={rw} T={t} diff={ds}");
                }
            }
        }
    }

    // B) Flash-MQA paged FP8 dense at exact Nano/Tiny boundary T=15, 16, 17 vs sparse_mqa_attn_paged_fp8
    let (n_heads, head_dim, q_stride, topk) = (16usize, 256usize, 16 * 256 + 512, 2048usize);
    let max_t = 20usize;
    let q_host: Vec<f32> = (0..max_t * q_stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let k_host: Vec<f32> = (0..max_t * head_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let v_host: Vec<f32> = (0..max_t * head_dim).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let d_q = DevBuf::from_slice(&q_host).unwrap();
    let d_k_in = DevBuf::from_slice(&k_host).unwrap();
    let d_v_in = DevBuf::from_slice(&v_host).unwrap();
    let d_kq_pg = DevBuf::<u8>::alloc_zeroed(4096 * head_dim).unwrap();
    let d_ks_pg = DevBuf::<f32>::alloc_zeroed(4096 * 2).unwrap();
    let d_vq_pg = DevBuf::<u8>::alloc_zeroed(4096 * head_dim).unwrap();
    let d_vs_pg = DevBuf::<f32>::alloc_zeroed(4096 * 2).unwrap();
    let d_kq_tbl = DevBuf::from_slice(&[d_kq_pg.as_u64()]).unwrap();
    let d_ks_tbl = DevBuf::from_slice(&[d_ks_pg.as_u64()]).unwrap();
    let d_vq_tbl = DevBuf::from_slice(&[d_vq_pg.as_u64()]).unwrap();
    let d_vs_tbl = DevBuf::from_slice(&[d_vs_pg.as_u64()]).unwrap();
    let kvp = PagedKvPtrs {
        k_q_pages: d_kq_tbl.as_u64(), k_s_pages: d_ks_tbl.as_u64(),
        v_q_pages: d_vq_tbl.as_u64(), v_s_pages: d_vs_tbl.as_u64(),
    };
    k.quant_kv_paged_fp8(d_k_in.as_u64(), d_v_in.as_u64(), 0, &kvp, max_t as i32, head_dim as i32, head_dim as i32, &st).unwrap();
    let mut topk_host = vec![-1i32; max_t * topk];
    for t_i in 0..max_t {
        for j in 0..=t_i { topk_host[t_i * topk + j] = j as i32; }
    }
    let d_topk = DevBuf::from_slice(&topk_host).unwrap();
    let d_partial = DevBuf::<f32>::alloc_zeroed(max_t * n_heads * 16 * (head_dim + 4)).unwrap();
    for &t in &[15usize, 16, 17] {
        let d_o_sp = DevBuf::<f32>::alloc_zeroed(t * n_heads * head_dim).unwrap();
        let d_o_fl = DevBuf::<f32>::alloc_zeroed(t * n_heads * head_dim).unwrap();
        k.sparse_mqa_attn_paged_fp8(d_q.as_u64(), &kvp, d_topk.as_u64(), d_o_sp.as_u64(), d_partial.as_u64(), t as i32, 0, n_heads as i32, head_dim as i32, q_stride as i32, topk as i32, &st).unwrap();
        k.flash_mqa_paged_fp8(d_q.as_u64(), &kvp, d_topk.as_u64(), d_o_fl.as_u64(), d_partial.as_u64(), t as i32, 0, n_heads as i32, head_dim as i32, q_stride as i32, topk as i32, &st).unwrap();
        st.synchronize().unwrap();
        let (mut hs, mut hf) = (vec![0.0f32; t * n_heads * head_dim], vec![0.0f32; t * n_heads * head_dim]);
        d_o_sp.copy_to_host(&mut hs).unwrap();
        d_o_fl.copy_to_host(&mut hf).unwrap();
        for row in 0..t {
            let s0 = &hs[row * n_heads * head_dim..(row + 1) * n_heads * head_dim];
            let s1 = &hf[row * n_heads * head_dim..(row + 1) * n_heads * head_dim];
            let diff = max_abs_diff(s0, s1);
            let cos = cosine_sim(s0, s1);
            assert!(cos > 0.9999 && diff < 2e-2, "flash_mqa vs sparse T={t} row={row} cos={cos} diff={diff}");
        }
    }

    // C) Tiny S3K exact wide_write_rmsnorm_q8 with do_fwht=false, S=3, D=256
    let (d, s, t) = (256usize, 3usize, 1usize);
    let src: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-1.5, 1.5)).collect();
    let ua: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let wl: Vec<f32> = (0..s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let rl: Vec<f32> = (0..s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let r_l: Vec<f32> = (0..s).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let nw: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let d_sa = DevBuf::from_slice(&src).unwrap();
    let d_sb = DevBuf::from_slice(&src).unwrap();
    let d_ua = DevBuf::from_slice(&ua).unwrap();
    let (d_wl, d_rl, d_r_l, d_nw) = (DevBuf::from_slice(&wl).unwrap(), DevBuf::from_slice(&rl).unwrap(), DevBuf::from_slice(&r_l).unwrap(), DevBuf::from_slice(&nw).unwrap());
    let qm_a = OwnedQ8Scratch::alloc(d);
    let qm_b = OwnedQ8Scratch::alloc(d);
    k.wide_write(d_sa.as_u64(), d_sa.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 1, s as i32, d as i32, 0.1, &st).unwrap();
    k.wide_read_rmsnorm_q8(d_sa.as_u64(), d_r_l.as_u64(), d_nw.as_u64(), 0, &qm_a.scratch, 1, s as i32, d as i32, 1e-5, false, false, &st).unwrap();
    k.wide_write_rmsnorm_q8(
        d_sb.as_u64(), d_sb.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.1,
        d_r_l.as_u64(), d_nw.as_u64(), 0, &qm_b.scratch, false, false,
        0, 0, 0, None, false, false, 1, s as i32, d as i32, 1e-5, &st,
    ).unwrap();
    st.synchronize().unwrap();
    let (mut q0a, mut q0b) = (vec![0i8; d], vec![0i8; d]);
    qm_a._q0.copy_to_host(&mut q0a).unwrap();
    qm_b._q0.copy_to_host(&mut q0b).unwrap();
    assert_eq!(q0a, q0b, "tiny_s3k wide_write_rmsnorm_q8 do_fwht=false mismatch");

    // D) Nano D=3072 wide_write_rmsnorm_q8 do_fwht=false at T=16, S=3 + S8K_W32 [12288x3072] & BF16x2 [512x3072] at M=15,16
    let (nd, ns, nt) = (3072usize, 3usize, 16usize);
    let n_src: Vec<f32> = (0..nt * ns * nd).map(|_| rng.next_f32(-1.2, 1.2)).collect();
    let n_ua: Vec<f32> = (0..nt * nd).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let n_wl: Vec<f32> = (0..ns).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let n_rl: Vec<f32> = (0..ns).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let n_r_l: Vec<f32> = (0..ns).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let n_nw: Vec<f32> = (0..nd).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let d_nsa = DevBuf::from_slice(&n_src).unwrap();
    let d_nsb = DevBuf::from_slice(&n_src).unwrap();
    let d_nua = DevBuf::from_slice(&n_ua).unwrap();
    let (d_nwl, d_nrl, d_nr_l, d_nnw) = (
        DevBuf::from_slice(&n_wl).unwrap(), DevBuf::from_slice(&n_rl).unwrap(),
        DevBuf::from_slice(&n_r_l).unwrap(), DevBuf::from_slice(&n_nw).unwrap(),
    );
    let nqa = OwnedQ8Scratch::alloc(nt * nd);
    let nqb = OwnedQ8Scratch::alloc(nt * nd);
    k.wide_write(d_nsa.as_u64(), d_nsa.as_u64(), d_nua.as_u64(), 0, d_nwl.as_u64(), d_nrl.as_u64(), nt as i32, ns as i32, nd as i32, 0.1, &st).unwrap();
    k.wide_read_rmsnorm_q8(d_nsa.as_u64(), d_nr_l.as_u64(), d_nnw.as_u64(), 0, &nqa.scratch, nt as i32, ns as i32, nd as i32, 1e-5, false, false, &st).unwrap();
    k.wide_write_rmsnorm_q8(
        d_nsb.as_u64(), d_nsb.as_u64(), d_nua.as_u64(), 0, d_nwl.as_u64(), d_nrl.as_u64(), 0.1,
        d_nr_l.as_u64(), d_nnw.as_u64(), 0, &nqb.scratch, false, false,
        0, 0, 0, None, false, false, nt as i32, ns as i32, nd as i32, 1e-5, &st,
    ).unwrap();
    st.synchronize().unwrap();
    let (mut nq0a, mut nq0b) = (vec![0i8; nt * nd], vec![0i8; nt * nd]);
    nqa._q0.copy_to_host(&mut nq0a).unwrap();
    nqb._q0.copy_to_host(&mut nq0b).unwrap();
    assert_eq!(nq0a, nq0b, "nano wide_write_rmsnorm_q8 do_fwht=false D=3072 T=16 mismatch");
    let n_s8k = 12288usize;
    let mut w_s8k = make_synthetic_sk_matrix(WeightFmt::S8K, n_s8k, nd, &mut rng);
    let d_y_nat15 = DevBuf::<f32>::alloc(15 * n_s8k).unwrap();
    let d_y_nat16 = DevBuf::<f32>::alloc(16 * n_s8k).unwrap();
    {
        let d_w_nat = DevBuf::from_slice(&w_s8k).unwrap();
        k.linear_sk_preq(WeightFmt::S8K, d_w_nat.as_u64(), n_s8k as i32, nd as i32, &nqa.scratch, d_y_nat15.as_u64(), 15, false, false, &st).unwrap();
        k.linear_sk_preq(WeightFmt::S8K, d_w_nat.as_u64(), n_s8k as i32, nd as i32, &nqa.scratch, d_y_nat16.as_u64(), 16, false, false, &st).unwrap();
        st.synchronize().unwrap();
    }
    assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_s8k, n_s8k, nd));
    {
        let d_w_w32 = DevBuf::from_slice(&w_s8k).unwrap();
        let d_y_w32 = DevBuf::<f32>::alloc(nt * n_s8k).unwrap();
        let d_y_sdot = DevBuf::<f32>::alloc(nt * n_s8k).unwrap();
        for (m, d_ref) in [(15i32, &d_y_nat15), (16i32, &d_y_nat16)] {
            k.linear_sk_preq_w32(WeightFmt::S8K, d_w_w32.as_u64(), n_s8k as i32, nd as i32, &nqb.scratch, d_y_w32.as_u64(), m, false, true, &st).unwrap();
            k.linear_sk_preq_w32(WeightFmt::S8K, d_w_w32.as_u64(), n_s8k as i32, nd as i32, &nqb.scratch, d_y_sdot.as_u64(), m, false, false, &st).unwrap();
            st.synchronize().unwrap();
            let len = (m as usize) * n_s8k;
            let (mut hn, mut hw, mut hs) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
            d_ref.copy_to_host(&mut hn).unwrap();
            d_y_w32.copy_to_host(&mut hw).unwrap();
            d_y_sdot.copy_to_host(&mut hs).unwrap();
            let dw = max_abs_diff(&hn, &hw);
            let cw = cosine_sim(&hn, &hw);
            let ds = max_abs_diff(&hn, &hs);
            let cs = cosine_sim(&hn, &hs);
            assert!(dw < 2e-3 && cw > 0.9999999, "S8K_W32 wmma M={m} diff={dw} cos={cw}");
            assert!(ds < 2e-3 && cs > 0.9999999, "S8K_W32 sdot M={m} diff={ds} cos={cs}");
        }
    }

    let n_gate = 512usize;
    let w_f32: Vec<f32> = (0..n_gate * nd).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let mut w_b16 = Vec::with_capacity(n_gate * nd * 4);
    for &v in &w_f32 { w_b16.extend_from_slice(&v.to_le_bytes()); }
    assert!(pack_f32_to_bf16x2_inplace(&mut w_b16, n_gate, nd));
    let d_wf = DevBuf::from_slice(&w_f32).unwrap();
    let d_wb = DevBuf::from_slice(&w_b16).unwrap();
    let x_f32: Vec<f32> = (0..nt * nd).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let d_xf = DevBuf::from_slice(&x_f32).unwrap();
    let d_yf = DevBuf::<f32>::alloc(nt * n_gate).unwrap();
    let d_yg = DevBuf::<f32>::alloc(nt * n_gate).unwrap();
    let d_yw = DevBuf::<f32>::alloc(nt * n_gate).unwrap();
    for &m in &[15i32, 16] {
        k.linear_sk(WeightFmt::F32, d_wf.as_u64(), n_gate as i32, nd as i32, d_xf.as_u64(), None, d_yf.as_u64(), m, false, false, &st).unwrap();
        k.linear_bf16x2_gemv(d_wb.as_u64(), n_gate as i32, nd as i32, d_xf.as_u64(), d_yg.as_u64(), m, &st).unwrap();
        k.linear_bf16x2_wmma(d_wb.as_u64(), n_gate as i32, nd as i32, d_xf.as_u64(), d_yw.as_u64(), m, &st).unwrap();
        st.synchronize().unwrap();
        let len = (m as usize) * n_gate;
        let (mut hf, mut hg, mut hw) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
        d_yf.copy_to_host(&mut hf).unwrap();
        d_yg.copy_to_host(&mut hg).unwrap();
        d_yw.copy_to_host(&mut hw).unwrap();
        let (dg, cg) = (max_abs_diff(&hf, &hg), cosine_sim(&hf, &hg));
        let (dw, cw) = (max_abs_diff(&hf, &hw), cosine_sim(&hf, &hw));
        assert!(dg < 5e-4 && cg > 0.999999, "bf16x2 gemv M={m} diff={dg} cos={cg}");
        assert!(dw < 5e-4 && cw > 0.999999, "bf16x2 wmma M={m} diff={dw} cos={cw}");
    }
}

#[test]
fn test_iter6_fusions_nt_and_doorbell() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x6677_8899_aabb_ccdd);

    // 1. bf16x2 HIOCC LDS (N=512 K=3072 & odd N=15 K=130) + WMMA b16n64/b16n32/b32n64 parity
    for &(n, kk, m_list) in &[
        (512usize, 3072usize, &[1i32, 2, 4, 6, 8, 15, 16, 27, 33][..]),
        (15usize, 130usize, &[1i32, 2, 4, 6, 8][..]),
    ] {
        let max_m = *m_list.iter().max().unwrap() as usize;
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let mut wraw = Vec::with_capacity(n * kk * 4);
        for &v in &wf32 { wraw.extend_from_slice(&v.to_le_bytes()); }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wf = DevBuf::from_slice(&wf32).unwrap();
        let d_wb = DevBuf::from_slice(&wraw).unwrap();
        let xf32: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let d_xf = DevBuf::from_slice(&xf32).unwrap();
        let (d_yf, d_yg, d_yw) = (
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
        );
        for &m in m_list {
            k.linear_sk(WeightFmt::F32, d_wf.as_u64(), n as i32, kk as i32, d_xf.as_u64(), None, d_yf.as_u64(), m, false, false, &st).unwrap();
            k.linear_bf16x2_gemv(d_wb.as_u64(), n as i32, kk as i32, d_xf.as_u64(), d_yg.as_u64(), m, &st).unwrap();
            st.synchronize().unwrap();
            let len = (m as usize) * n;
            let (mut hf, mut hg) = (vec![0.0f32; len], vec![0.0f32; len]);
            d_yf.copy_to_host(&mut hf).unwrap();
            d_yg.copy_to_host(&mut hg).unwrap();
            let (dg, cg) = (max_abs_diff(&hf, &hg), cosine_sim(&hf, &hg));
            assert!(dg < 5e-4 && cg > 0.999999, "bf16x2 gemv N={n} K={kk} M={m} diff={dg} cos={cg}");
            if m > 8 && (kk & 15) == 0 {
                k.linear_bf16x2_wmma(d_wb.as_u64(), n as i32, kk as i32, d_xf.as_u64(), d_yw.as_u64(), m, &st).unwrap();
                st.synchronize().unwrap();
                let mut hdef = vec![0.0f32; len];
                d_yw.copy_to_host(&mut hdef).unwrap();
                let (ddef, cdef) = (max_abs_diff(&hf, &hdef), cosine_sim(&hf, &hdef));
                assert!(ddef < 5e-4 && cdef > 0.999999, "bf16x2 wmma default M={m} diff={ddef} cos={cdef}");
                for &var in &[0u32, 1, 2, 3] {
                    k.linear_bf16x2_wmma_variant(d_wb.as_u64(), n as i32, kk as i32, d_xf.as_u64(), d_yw.as_u64(), m, var, &st).unwrap();
                    st.synchronize().unwrap();
                    let mut hw = vec![0.0f32; len];
                    d_yw.copy_to_host(&mut hw).unwrap();
                    let (dw, cw) = (max_abs_diff(&hf, &hw), cosine_sim(&hf, &hw));
                    assert!(dw < 5e-4 && cw > 0.999999, "bf16x2 wmma var={var} M={m} diff={dw} cos={cw}");
                }
            }
        }
    }

    // 2. S8K_W32 KW clamp [3072x768], >=16MB _nt [6144x3072] (all M + wmma_nt), relu2_fwht_q8 KW=2 [4096x3072]
    {
        let (n, kk) = (3072usize, 768usize);
        let w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        let mut w_w32 = w_nat.clone();
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, kk));
        let d_wn = DevBuf::from_slice(&w_nat).unwrap();
        let d_ww = DevBuf::from_slice(&w_w32).unwrap();
        let x: Vec<f32> = (0..4 * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let q8 = OwnedQ8Scratch::alloc(4 * kk);
        let (d_yn, d_yw) = (DevBuf::<f32>::alloc(4 * n).unwrap(), DevBuf::<f32>::alloc(4 * n).unwrap());
        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8.scratch, 4, kk as i32, two_term, &st).unwrap();
            k.linear_sk_preq(WeightFmt::S8K, d_wn.as_u64(), n as i32, kk as i32, &q8.scratch, d_yn.as_u64(), 4, two_term, false, &st).unwrap();
            k.linear_sk_preq_w32(WeightFmt::S8K, d_ww.as_u64(), n as i32, kk as i32, &q8.scratch, d_yw.as_u64(), 4, two_term, true, &st).unwrap();
            st.synchronize().unwrap();
            let (mut hn, mut hw) = (vec![0.0f32; 4 * n], vec![0.0f32; 4 * n]);
            d_yn.copy_to_host(&mut hn).unwrap();
            d_yw.copy_to_host(&mut hw).unwrap();
            assert!(max_abs_diff(&hn, &hw) < 2e-3 && cosine_sim(&hn, &hw) > 0.9999999);
        }
    }
    {
        let (n, kk) = (6144usize, 3072usize);
        let mut w_nat = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        let x: Vec<f32> = (0..65 * kk).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let q8 = OwnedQ8Scratch::alloc(65 * kk);
        let d_y = DevBuf::<f32>::alloc(65 * n).unwrap();
        let mut ref_outs = Vec::new();
        {
            let d_wn = DevBuf::from_slice(&w_nat).unwrap();
            for &two_term in &[false, true] {
                k.quant_x_q8_g64(d_x.as_u64(), &q8.scratch, 65, kk as i32, two_term, &st).unwrap();
                for &m in &[1usize, 2, 4, 5, 6, 8, 16, 27, 65] {
                    k.linear_sk_preq(WeightFmt::S8K, d_wn.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m as i32, two_term, false, &st).unwrap();
                    st.synchronize().unwrap();
                    let mut h = vec![0.0f32; m * n];
                    d_y.copy_to_host(&mut h).unwrap();
                    ref_outs.push((two_term, m, h));
                }
            }
        }
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_nat, n, kk));
        let d_ww = DevBuf::from_slice(&w_nat).unwrap();
        for (two_term, m, href) in &ref_outs {
            k.quant_x_q8_g64(d_x.as_u64(), &q8.scratch, *m as i32, kk as i32, *two_term, &st).unwrap();
            k.linear_sk_preq_w32(WeightFmt::S8K, d_ww.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), *m as i32, *two_term, true, &st).unwrap();
            st.synchronize().unwrap();
            let mut hw = vec![0.0f32; (*m) * n];
            d_y.copy_to_host(&mut hw).unwrap();
            let diff = max_abs_diff(href, &hw);
            let cos = cosine_sim(href, &hw);
            assert!(diff < 2e-3 && cos > 0.9999999, "S8K_W32 >=16MB _nt M={m} 2t={two_term} diff={diff} cos={cos}");
            if *m <= 8 {
                k.linear_s8k_w32_preq_variant(d_ww.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), *m as i32, *two_term, 1, &st).unwrap();
                st.synchronize().unwrap();
                d_y.copy_to_host(&mut hw).unwrap();
                assert!(max_abs_diff(href, &hw) < 2e-3 && cosine_sim(href, &hw) > 0.9999999);
            } else {
                let var = if *m <= 16 { 12 } else if *m <= 32 { 13 } else { 14 };
                k.linear_s8k_w32_preq_variant(d_ww.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), *m as i32, *two_term, var, &st).unwrap();
                st.synchronize().unwrap();
                d_y.copy_to_host(&mut hw).unwrap();
                assert!(max_abs_diff(href, &hw) < 2e-3 && cosine_sim(href, &hw) > 0.9999999);
            }
        }
    }
    {
        let (n, kk) = (4096usize, 3072usize);
        let mut w_w32 = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, kk));
        let d_w = DevBuf::from_slice(&w_w32).unwrap();
        let x: Vec<f32> = (0..8 * kk).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let qin = OwnedQ8Scratch::alloc(8 * kk);
        let (qa, qb) = (OwnedQ8Scratch::alloc(8 * n), OwnedQ8Scratch::alloc(8 * n));
        let (d_fa, d_fb) = (DevBuf::<f32>::alloc(8 * n).unwrap(), DevBuf::<f32>::alloc(8 * n).unwrap());
        for &m in &[1usize, 2, 4, 5, 6, 8] {
            for &(tt_in, tt_out, do_fwht) in &[(false, false, true), (true, false, false)] {
                k.quant_x_q8_g64(d_x.as_u64(), &qin.scratch, m as i32, kk as i32, tt_in, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &qin.scratch, d_fa.as_u64(), m as i32, tt_in, true, &st).unwrap();
                k.clamped_relu2_fwht_q8(d_fa.as_u64(), 0, &qa.scratch, m as i32, n as i32, 12.0, do_fwht, tt_out, &st).unwrap();
                // y_f32=0 exercises KW=1 for M<=4 and KW=2 for M=5..8
                k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n as i32, kk as i32, &qin.scratch, &qb.scratch, 0, m as i32, 12.0, do_fwht, tt_in, tt_out, &st).unwrap();
                st.synchronize().unwrap();
                let (mut q0a, mut q0b) = (vec![0i8; m * n], vec![0i8; m * n]);
                let (mut d0a, mut d0b) = (vec![0.0f32; m * n / 64], vec![0.0f32; m * n / 64]);
                qa._q0.copy_to_host(&mut q0a).unwrap();
                qb._q0.copy_to_host(&mut q0b).unwrap();
                qa._d0.copy_to_host(&mut d0a).unwrap();
                qb._d0.copy_to_host(&mut d0b).unwrap();
                let dq: i32 = q0a.iter().zip(q0b.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                assert!(dq <= 1 && max_abs_diff(&d0a, &d0b) < 1e-4, "relu2_fwht_q8 yf=0 M={m} dq={dq}");
                // y_f32!=0 exercises M=5..8 unfused fast fallback
                k.linear_s8k_w32_preq_relu2_fwht_q8(d_w.as_u64(), n as i32, kk as i32, &qin.scratch, &qb.scratch, d_fb.as_u64(), m as i32, 12.0, do_fwht, tt_in, tt_out, &st).unwrap();
                st.synchronize().unwrap();
                qb._q0.copy_to_host(&mut q0b).unwrap();
                qb._d0.copy_to_host(&mut d0b).unwrap();
                let dq2: i32 = q0a.iter().zip(q0b.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                assert!(dq2 <= 1 && max_abs_diff(&d0a, &d0b) < 1e-4, "relu2_fwht_q8 yf!=0 M={m} dq={dq2}");
            }
        }
    }

    // 3. NT shortlist top256 parity
    {
        let (vocab, dim, sn, n_extra) = (12288usize, 3072usize, 10240usize, 256usize);
        let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, vocab, dim, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, vocab, dim));
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        let h: Vec<f32> = (0..dim).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_h = DevBuf::from_slice(&h).unwrap();
        let qh = OwnedQ8Scratch::alloc(dim);
        let extra: Vec<i32> = (0..n_extra).map(|i| (sn + 1 + i * 7) as i32).collect();
        let d_ext = DevBuf::from_slice(&extra).unwrap();
        let d_yfull = DevBuf::<f32>::alloc(vocab).unwrap();
        let m_tot = sn + n_extra;
        let d_sv = DevBuf::<f32>::alloc(m_tot).unwrap();
        let d_si = DevBuf::<i32>::alloc(m_tot).unwrap();
        let d_st1 = DevBuf::<LogitCand>::alloc(((m_tot + 4095) / 4096) * 256).unwrap();
        let d_top = DevBuf::<LogitCand>::alloc(256).unwrap();
        let (d_best, d_marg) = (DevBuf::<i32>::alloc(1).unwrap(), DevBuf::<f32>::alloc(1).unwrap());
        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_h.as_u64(), &qh.scratch, 1, dim as i32, two_term, &st).unwrap();
            k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, &qh.scratch, d_yfull.as_u64(), 1, two_term, false, &st).unwrap();
            k.logits_shortlist_top256_w32(WeightFmt::S8K, d_w.as_u64(), vocab as i32, dim as i32, sn as i32, d_ext.as_u64(), n_extra as i32, 0, &qh.scratch, true, two_term, d_sv.as_u64(), d_si.as_u64(), d_st1.as_u64(), d_top.as_u64(), d_best.as_u64(), d_marg.as_u64(), &st).unwrap();
            st.synchronize().unwrap();
            let mut hy = vec![0.0f32; vocab];
            d_yfull.copy_to_host(&mut hy).unwrap();
            let mut cands: Vec<(f32, i32)> = (0..sn as i32).chain(extra.iter().copied()).map(|id| (hy[id as usize], id)).collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut htop = vec![LogitCand { val: 0.0, idx: 0 }; 256];
            d_top.copy_to_host(&mut htop).unwrap();
            assert_eq!(htop[0].idx, cands[0].1);
            assert!((htop[0].val - cands[0].0).abs() < 1e-4, "shortlist NT top1 mismatch");
            let mut best = [0i32; 1];
            let mut marg = [0.0f32; 1];
            d_best.copy_to_host(&mut best).unwrap();
            d_marg.copy_to_host(&mut marg).unwrap();
            assert_eq!(best[0], cands[0].1);
            assert!((marg[0] - (cands[0].0 - cands[1].0)).abs() < 1e-4);
        }
    }

    // 4. Multi-CTA write_moe_doorbell (> 16384 words)
    {
        let (tc, topk, latent) = (16usize, 10usize, 3072usize);
        let n_pairs = tc * topk;
        let n_z = tc * latent;
        assert!(2 * n_pairs + n_z > 16384);
        let h_idx: Vec<i32> = (0..n_pairs).map(|i| (i * 13 % 512) as i32).collect();
        let h_w: Vec<f32> = (0..n_pairs).map(|i| ((i % 7) as f32 + 1.0) * 0.1).collect();
        let h_z: Vec<f32> = (0..n_z).map(|_| rng.next_f32(-2.0, 2.0)).collect();
        let d_idx = DevBuf::from_slice(&h_idx).unwrap();
        let d_w = DevBuf::from_slice(&h_w).unwrap();
        let d_z = DevBuf::from_slice(&h_z).unwrap();
        let h_pay = PinnedMappedBuf::<u32>::alloc_mapped(2 * n_pairs + n_z).unwrap();
        let h_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
        k.write_moe_doorbell(d_idx.as_u64(), d_w.as_u64(), d_z.as_u64(), h_pay.dev_ptr(), h_seq.dev_ptr(), n_pairs as i32, n_z as i32, 0xCAFE_1234, &st).unwrap();
        st.synchronize().unwrap();
        assert_eq!(h_seq.as_slice()[0], 0xCAFE_1234);
        let pay = h_pay.as_slice();
        for i in 0..n_pairs {
            assert_eq!(pay[i] as i32, h_idx[i]);
            assert_eq!(f32::from_bits(pay[n_pairs + i]), h_w[i]);
        }
        for i in 0..n_z {
            assert_eq!(f32::from_bits(pay[2 * n_pairs + i]), h_z[i]);
        }
    }

    // 5. wide_write_rmsnorm_q8 simultaneous sc_out_f32 != 0 && q8_sc.is_some() && do_fwht_sc == true (verify pre-FWHT sc_out_f32!)
    for &(d, s, t) in &[(256usize, 3usize, 1usize), (3072usize, 3usize, 4usize)] {
        let src: Vec<f32> = (0..t * s * d).map(|_| rng.next_f32(-1.2, 1.2)).collect();
        let ua: Vec<f32> = (0..t * d).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let wl: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let rl: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let r_m: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let r_s: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let nw_m: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let nw_s: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let d_sa = DevBuf::from_slice(&src).unwrap();
        let d_sb = DevBuf::from_slice(&src).unwrap();
        let d_ua = DevBuf::from_slice(&ua).unwrap();
        let (d_wl, d_rl, d_rm, d_rs, d_nm, d_ns) = (
            DevBuf::from_slice(&wl).unwrap(), DevBuf::from_slice(&rl).unwrap(),
            DevBuf::from_slice(&r_m).unwrap(), DevBuf::from_slice(&r_s).unwrap(),
            DevBuf::from_slice(&nw_m).unwrap(), DevBuf::from_slice(&nw_s).unwrap(),
        );
        let d_sc_ref = DevBuf::<f32>::alloc(t * d).unwrap();
        let d_sc_out = DevBuf::<f32>::alloc(t * d).unwrap();
        let (qm, qs_ref, qs_out) = (OwnedQ8Scratch::alloc(t * d), OwnedQ8Scratch::alloc(t * d), OwnedQ8Scratch::alloc(t * d));
        k.wide_write(d_sa.as_u64(), d_sa.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), t as i32, s as i32, d as i32, 0.1, &st).unwrap();
        k.wide_read_rmsnorm(d_sa.as_u64(), d_rs.as_u64(), d_ns.as_u64(), d_sc_ref.as_u64(), t as i32, s as i32, d as i32, 1e-5, &st).unwrap();
        k.fwht64_quant_q8_g64(d_sc_ref.as_u64(), &qs_ref.scratch, t as i32, d as i32, false, &st).unwrap();
        k.wide_write_rmsnorm_q8(
            d_sb.as_u64(), d_sb.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.1,
            d_rm.as_u64(), d_nm.as_u64(), 0, &qm.scratch, false, false,
            d_rs.as_u64(), d_ns.as_u64(), d_sc_out.as_u64(), Some(&qs_out.scratch), true, false,
            t as i32, s as i32, d as i32, 1e-5, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let (mut hr, mut ho) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
        d_sc_ref.copy_to_host(&mut hr).unwrap();
        d_sc_out.copy_to_host(&mut ho).unwrap();
        assert!(max_abs_diff(&hr, &ho) < 1e-5, "wide_write sc_out_f32 must stay pre-FWHT D={d}");
        let (mut qra, mut qrb) = (vec![0i8; t * d], vec![0i8; t * d]);
        qs_ref._q0.copy_to_host(&mut qra).unwrap();
        qs_out._q0.copy_to_host(&mut qrb).unwrap();
        let dq: i32 = qra.iter().zip(qrb.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(dq <= 1, "wide_write q8_sc post-FWHT D={d} dq={dq}");
    }

    // 6. layernorm_fwht_q8 (D=256, 3072, 4608 (ng>64), T=1,4,16, strided, do_fwht, two_term, out_f32!=0/==0)
    for &(d, t, x_stride) in &[(256usize, 4usize, 384usize), (3072, 16, 3200), (4608, 2, 4608)] {
        let x: Vec<f32> = (0..t * x_stride).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let b: Vec<f32> = (0..d).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let (d_x, d_w, d_b) = (DevBuf::from_slice(&x).unwrap(), DevBuf::from_slice(&w).unwrap(), DevBuf::from_slice(&b).unwrap());
        let (d_fr, d_fo, d_fw) = (DevBuf::<f32>::alloc(t * d).unwrap(), DevBuf::<f32>::alloc(t * d).unwrap(), DevBuf::<f32>::alloc(t * d).unwrap());
        let (qr, qo) = (OwnedQ8Scratch::alloc(t * d), OwnedQ8Scratch::alloc(t * d));
        for &(do_fwht, two_term, write_f32) in &[(true, false, true), (false, true, true), (true, true, false)] {
            k.layernorm(d_x.as_u64(), d_w.as_u64(), d_b.as_u64(), d_fr.as_u64(), t as i32, d as i32, x_stride as i32, 1e-5, &st).unwrap();
            if do_fwht {
                k.fwht64_f32(d_fr.as_u64(), d_fw.as_u64(), t as i32, d as i32, &st).unwrap();
                k.quant_x_q8_g64(d_fw.as_u64(), &qr.scratch, t as i32, d as i32, two_term, &st).unwrap();
            } else {
                k.quant_x_q8_g64(d_fr.as_u64(), &qr.scratch, t as i32, d as i32, two_term, &st).unwrap();
            }
            let out_addr = if write_f32 { d_fo.as_u64() } else { 0 };
            k.layernorm_fwht_q8(d_x.as_u64(), d_w.as_u64(), d_b.as_u64(), out_addr, &qo.scratch, t as i32, d as i32, x_stride as i32, 1e-5, do_fwht, two_term, &st).unwrap();
            st.synchronize().unwrap();
            if write_f32 {
                let (mut hr, mut ho) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
                d_fr.copy_to_host(&mut hr).unwrap();
                d_fo.copy_to_host(&mut ho).unwrap();
                assert!(max_abs_diff(&hr, &ho) < 1e-5, "layernorm_fwht_q8 f32 mismatch D={d}");
            }
            let (mut q0r, mut q0o) = (vec![0i8; t * d], vec![0i8; t * d]);
            let (mut d0r, mut d0o) = (vec![0.0f32; t * d / 64], vec![0.0f32; t * d / 64]);
            qr._q0.copy_to_host(&mut q0r).unwrap();
            qo._q0.copy_to_host(&mut q0o).unwrap();
            qr._d0.copy_to_host(&mut d0r).unwrap();
            qo._d0.copy_to_host(&mut d0o).unwrap();
            let dq: i32 = q0r.iter().zip(q0o.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
            assert!(dq <= 1 && max_abs_diff(&d0r, &d0o) < 1e-5, "layernorm_fwht_q8 q8 D={d} dq={dq}");
        }
    }

    // 7. attn_prep_kv_idx_paged_fp8 (T=1, 4, 16, 70 across 4096 page boundary & dsa_hdim=128, 256)
    for &(dsa_hdim, start_pos, t) in &[(128usize, 4090usize, 70usize), (256usize, 4092usize, 16usize), (128usize, 0usize, 1usize), (256usize, 32usize, 4usize)] {
        let (kv_dim, dsa_heads) = (256usize, 4usize);
        let attn_stride = 2 * kv_dim + dsa_hdim + 128;
        let proj: Vec<f32> = (0..t * attn_stride).map(|_| rng.next_f32(-2.0, 2.0)).collect();
        let lnw: Vec<f32> = (0..dsa_hdim).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let lnb: Vec<f32> = (0..dsa_hdim).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let iq_orig: Vec<f32> = (0..t * dsa_heads * dsa_hdim).map(|_| rng.next_f32(-2.0, 2.0)).collect();
        let d_proj = DevBuf::from_slice(&proj).unwrap();
        let d_lnw = DevBuf::from_slice(&lnw).unwrap();
        let d_lnb = DevBuf::from_slice(&lnb).unwrap();
        let d_iq_ref = DevBuf::from_slice(&iq_orig).unwrap();
        let d_iq_fus = DevBuf::from_slice(&iq_orig).unwrap();
        let d_tmp_ik = DevBuf::<f32>::alloc(t * dsa_hdim).unwrap();
        let ptok = 4096usize;
        let kv_ng = (kv_dim + 127) / 128;
        let idx_ng = (dsa_hdim + 127) / 128;
        let (kqr0, kqr1) = (DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap());
        let (ksr0, ksr1) = (DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap());
        let (vqr0, vqr1) = (DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap());
        let (vsr0, vsr1) = (DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap());
        let (ikqr0, ikqr1) = (DevBuf::<u8>::alloc_zeroed(ptok * dsa_hdim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * dsa_hdim).unwrap());
        let (iksr0, iksr1) = (DevBuf::<f32>::alloc_zeroed(ptok * idx_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * idx_ng).unwrap());
        let (kqf0, kqf1) = (DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap());
        let (ksf0, ksf1) = (DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap());
        let (vqf0, vqf1) = (DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * kv_dim).unwrap());
        let (vsf0, vsf1) = (DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * kv_ng).unwrap());
        let (ikqf0, ikqf1) = (DevBuf::<u8>::alloc_zeroed(ptok * dsa_hdim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * dsa_hdim).unwrap());
        let (iksf0, iksf1) = (DevBuf::<f32>::alloc_zeroed(ptok * idx_ng).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * idx_ng).unwrap());
        let d_kqrp = DevBuf::from_slice(&[kqr0.as_u64(), kqr1.as_u64()]).unwrap();
        let d_ksrp = DevBuf::from_slice(&[ksr0.as_u64(), ksr1.as_u64()]).unwrap();
        let d_vqrp = DevBuf::from_slice(&[vqr0.as_u64(), vqr1.as_u64()]).unwrap();
        let d_vsrp = DevBuf::from_slice(&[vsr0.as_u64(), vsr1.as_u64()]).unwrap();
        let d_ikqrp = DevBuf::from_slice(&[ikqr0.as_u64(), ikqr1.as_u64()]).unwrap();
        let d_iksrp = DevBuf::from_slice(&[iksr0.as_u64(), iksr1.as_u64()]).unwrap();
        let d_kqfp = DevBuf::from_slice(&[kqf0.as_u64(), kqf1.as_u64()]).unwrap();
        let d_ksfp = DevBuf::from_slice(&[ksf0.as_u64(), ksf1.as_u64()]).unwrap();
        let d_vqfp = DevBuf::from_slice(&[vqf0.as_u64(), vqf1.as_u64()]).unwrap();
        let d_vsfp = DevBuf::from_slice(&[vsf0.as_u64(), vsf1.as_u64()]).unwrap();
        let d_ikqfp = DevBuf::from_slice(&[ikqf0.as_u64(), ikqf1.as_u64()]).unwrap();
        let d_iksfp = DevBuf::from_slice(&[iksf0.as_u64(), iksf1.as_u64()]).unwrap();
        let kv_ref = PagedKvPtrs { k_q_pages: d_kqrp.as_u64(), k_s_pages: d_ksrp.as_u64(), v_q_pages: d_vqrp.as_u64(), v_s_pages: d_vsrp.as_u64() };
        let kv_fus = PagedKvPtrs { k_q_pages: d_kqfp.as_u64(), k_s_pages: d_ksfp.as_u64(), v_q_pages: d_vqfp.as_u64(), v_s_pages: d_vsfp.as_u64() };
        let d_ak = d_proj.as_u64();
        let d_av = d_ak + (kv_dim * 4) as u64;
        let d_ik_raw = d_av + (kv_dim * 4) as u64;
        k.quant_kv_paged_fp8(d_ak, d_av, attn_stride as i32, &kv_ref, t as i32, kv_dim as i32, start_pos as i32, &st).unwrap();
        k.layernorm(d_ik_raw, d_lnw.as_u64(), d_lnb.as_u64(), d_tmp_ik.as_u64(), t as i32, dsa_hdim as i32, attn_stride as i32, 1e-5, &st).unwrap();
        k.quant_idxk_paged_fp8(d_tmp_ik.as_u64(), d_ikqrp.as_u64(), d_iksrp.as_u64(), t as i32, dsa_hdim as i32, start_pos as i32, &st).unwrap();
        k.qdq_fp8_128_inplace(d_iq_ref.as_u64(), (t * dsa_heads) as i32, dsa_hdim as i32, &st).unwrap();
        k.attn_prep_kv_idx_paged_fp8(d_ak, d_av, attn_stride as i32, &kv_fus, kv_dim as i32, d_ik_raw, d_lnw.as_u64(), d_lnb.as_u64(), 1e-5, d_ikqfp.as_u64(), d_iksfp.as_u64(), d_iq_fus.as_u64(), dsa_heads as i32, dsa_hdim as i32, t as i32, start_pos as i32, &st).unwrap();
        st.synchronize().unwrap();
        let (mut ir, mut ifus) = (vec![0.0f32; t * dsa_heads * dsa_hdim], vec![0.0f32; t * dsa_heads * dsa_hdim]);
        d_iq_ref.copy_to_host(&mut ir).unwrap();
        d_iq_fus.copy_to_host(&mut ifus).unwrap();
        assert_eq!(ir, ifus, "attn_prep idx_q QDQ mismatch hdim={dsa_hdim} t={t}");
        for (br, bf) in [(&kqr0, &kqf0), (&kqr1, &kqf1), (&vqr0, &vqf0), (&vqr1, &vqf1), (&ikqr0, &ikqf0), (&ikqr1, &ikqf1)] {
            let (mut hr, mut hf) = (vec![0u8; br.len()], vec![0u8; bf.len()]);
            br.copy_to_host(&mut hr).unwrap();
            bf.copy_to_host(&mut hf).unwrap();
            assert_eq!(hr, hf, "attn_prep paged byte mismatch hdim={dsa_hdim} start={start_pos} t={t}");
        }
        for (sr, sf) in [(&ksr0, &ksf0), (&ksr1, &ksf1), (&vsr0, &vsf0), (&vsr1, &vsf1), (&iksr0, &iksf0), (&iksr1, &iksf1)] {
            let (mut hr, mut hf) = (vec![0.0f32; sr.len()], vec![0.0f32; sf.len()]);
            sr.copy_to_host(&mut hr).unwrap();
            sf.copy_to_host(&mut hf).unwrap();
            assert_eq!(hr, hf, "attn_prep paged scale mismatch hdim={dsa_hdim} start={start_pos} t={t}");
        }
    }

    // 8. MoE finalized defaults (tc<8 WMMA off, tc>=8 min_wmma_cv=5, KC_1T=768 W1) parity vs SDOT baseline
    {
        let (e_cnt, gpu_experts, topk, latent, inter) = (16usize, 8usize, 8usize, 768usize, 512usize);
        let sb = WeightFmt::S2K.sk_superblock_bytes();
        let w1_b = inter * (latent / 256) * sb;
        let w2_b = latent * (inter / 256) * sb;
        let exp_b = (w1_b + w2_b + 63) & !63;
        let mut arena = vec![0u8; gpu_experts * exp_b];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            arena[off..off + w1_b].copy_from_slice(&make_synthetic_sk_matrix(WeightFmt::S2K, inter, latent, &mut rng));
            arena[off + w1_b..off + w1_b + w2_b].copy_from_slice(&make_synthetic_sk_matrix(WeightFmt::S2K, latent, inter, &mut rng));
            assert!(repack_sk_expert_w32(WeightFmt::S2K, &mut arena[off..off + exp_b], 0, w1_b, latent, inter));
        }
        let mut descs = vec![GpuExpertDescDev::default(); e_cnt];
        for e in 0..gpu_experts {
            let off = e * exp_b;
            descs[e].code = WeightFmt::S2K as i32 as u8;
            descs[e].w1_off = off as u64;
            descs[e].w2_off = (off + w1_b) as u64;
            descs[e].resident = 1;
            descs[e].layout_flags = 1;
        }
        let d_arena = DevBuf::from_slice(&arena).unwrap();
        let d_descs = DevBuf::from_slice(&descs).unwrap();
        let max_tc = 16usize;
        let max_p = max_tc * topk;
        let d_groups = DevBuf::<GpuActiveGroup>::alloc(e_cnt).unwrap();
        let d_tok_ids = DevBuf::<i32>::alloc(max_p).unwrap();
        let d_pair_w = DevBuf::<f32>::alloc(max_p).unwrap();
        let d_sdot = DevBuf::<i32>::alloc(e_cnt).unwrap();
        let d_wt = DevBuf::<MoeWmmaTile>::alloc(max_p).unwrap();
        let d_counts = DevBuf::<i32>::alloc(4).unwrap();
        let (d_zq0, d_zq1) = (DevBuf::<i8>::alloc(max_tc * latent).unwrap(), DevBuf::<i8>::alloc(max_tc * latent).unwrap());
        let (d_zd0, d_zd1) = (DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap(), DevBuf::<f32>::alloc(max_tc * (latent / 64)).unwrap());
        let (d_hq0, d_hq1) = (DevBuf::<i8>::alloc(max_p * inter).unwrap(), DevBuf::<i8>::alloc(max_p * inter).unwrap());
        let (d_hd0, d_hd1) = (DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap(), DevBuf::<f32>::alloc(max_p * (inter / 64)).unwrap());
        let bufs = GroupedMoeBuffers {
            groups: d_groups.as_u64(), tok_ids: d_tok_ids.as_u64(), pair_w: d_pair_w.as_u64(),
            sdot_grps: d_sdot.as_u64(), wmma_tiles: d_wt.as_u64(), counts: d_counts.as_u64(), cpu_cnt_opt: 0,
            z_q8: SkQ8ActScratch { q0: d_zq0.as_u64(), q1: d_zq1.as_u64(), d0: d_zd0.as_u64(), d1: d_zd1.as_u64(), cap_elems: max_tc * latent },
            h_q8: SkQ8ActScratch { q0: d_hq0.as_u64(), q1: d_hq1.as_u64(), d0: d_hd0.as_u64(), d1: d_hd1.as_u64(), cap_elems: max_p * inter },
            orig_pair_ids: 0,
            y_pairs: 0,
            h_pairs_f32: 0,
        };
        let z: Vec<f32> = (0..max_tc * latent).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_z = DevBuf::from_slice(&z).unwrap();
        let (d_out_ref, d_out_p) = (DevBuf::<f32>::alloc(max_tc * latent).unwrap(), DevBuf::<f32>::alloc(max_tc * latent).unwrap());
        for &tc in &[1usize, 4, 7, 16] {
            let p = tc * topk;
            // Expert 0 gets cv=tc, expert 1..4 get mixed hits so tc=16 mixes cv>=5 (WMMA) and cv<=4 (SDOT)
            let tidx: Vec<i32> = (0..p).map(|i| {
                let k_i = i % topk;
                if k_i == 0 { 0 } else if k_i == 7 { 12 } else if (i / topk) < 4 { k_i as i32 } else { 5 }
            }).collect();
            let tw: Vec<f32> = (0..p).map(|_| rng.next_f32(0.05, 0.4)).collect();
            let (d_tidx, d_tw) = (DevBuf::from_slice(&tidx).unwrap(), DevBuf::from_slice(&tw).unwrap());
            k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_ref.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, false, false, false, true, false, &st).unwrap();
            k.gpu_moe_grouped(WeightFmt::S2K, d_arena.as_u64(), d_descs.as_u64(), d_tidx.as_u64(), d_tw.as_u64(), d_z.as_u64(), &bufs, d_out_p.as_u64(), tc as i32, e_cnt as i32, gpu_experts as i32, topk as i32, latent as i32, inter as i32, 16.0, false, false, true, true, false, &st).unwrap();
            st.synchronize().unwrap();
            let mut h_cnt = [0i32; 4];
            d_counts.copy_to_host(&mut h_cnt).unwrap();
            if tc == 1 {
                assert_eq!(h_cnt[2], 0, "tc=1 must run on tc1 fast path (0 WMMA tiles)");
            } else {
                assert!(h_cnt[2] > 0, "tc={tc} W32 expected WMMA active for cv>=2 (eff_wmma_i=2): {h_cnt:?}");
            }
            let (mut href, mut hp) = (vec![0.0f32; tc * latent], vec![0.0f32; tc * latent]);
            d_out_ref.copy_to_host(&mut href).unwrap();
            d_out_p.copy_to_host(&mut hp).unwrap();
            assert!(max_abs_diff(&href, &hp) < 2e-3 && cosine_sim(&href, &hp) > 0.999999, "moe grouped tc={tc} wmma mismatch");
        }
    }
}

#[test]
fn test_iter6_wmma_m9_m27_repro() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x9988_7766_5544_3322);

    // 1. Check linear_bf16x2_wmma across [512, 3072], [512, 768], and tail [15, 272] for M=9,10,15,16,17,27,32
    //    with pre-poisoned NaN output buffer & wide non-uniform inputs across tokens.
    for &(n, kk) in &[(512usize, 3072usize), (512usize, 768usize), (15usize, 272usize)] {
        let max_m = 32usize;
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let mut wraw = Vec::with_capacity(n * kk * 4);
        for &v in &wf32 { wraw.extend_from_slice(&v.to_le_bytes()); }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wf = DevBuf::from_slice(&wf32).unwrap();
        let d_wb = DevBuf::from_slice(&wraw).unwrap();
        let mut x = vec![0.0f32; max_m * kk];
        for r in 0..max_m {
            let amp = if r == 3 || r == 15 || r == 26 { 12.0 } else { 0.8 };
            for c in 0..kk { x[r * kk + c] = rng.next_f32(-amp, amp); }
        }
        let d_x = DevBuf::from_slice(&x).unwrap();
        let (d_yf, d_yg, mut d_yw) = (
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
            DevBuf::<f32>::alloc(max_m * n).unwrap(),
        );
        let mut d_yb = DevBuf::<f32>::alloc(max_m * n).unwrap();
        let poison = vec![f32::NAN; max_m * n];
        for &m in &[9i32, 10, 15, 16, 17, 27, 32] {
            let len = (m as usize) * n;
            d_yw.copy_from_host(&poison).unwrap();
            k.linear_sk(WeightFmt::F32, d_wf.as_u64(), n as i32, kk as i32, d_x.as_u64(), None, d_yf.as_u64(), m, false, false, &st).unwrap();
            k.linear_bf16x2_gemv(d_wb.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_yg.as_u64(), m, &st).unwrap();
            k.linear_bf16x2_wmma(d_wb.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_yw.as_u64(), m, &st).unwrap();
            st.synchronize().unwrap();
            let (mut hf, mut hg, mut hw, mut hb) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
            d_yf.copy_to_host(&mut hf).unwrap();
            d_yg.copy_to_host(&mut hg).unwrap();
            d_yw.copy_to_host(&mut hw).unwrap();
            let (dfw, cfw) = (max_abs_diff(&hf, &hw), cosine_sim(&hf, &hw));
            let (dgw, cgw) = (max_abs_diff(&hg, &hw), cosine_sim(&hg, &hw));
            assert!(dfw < 1e-3 && cfw > 0.9999999, "bf16x2 wmma vs f32 N={n} K={kk} M={m} diff={dfw} cos={cfw}");
            assert!(dgw < 1e-4 && cgw > 0.9999999, "bf16x2 wmma vs gemv N={n} K={kk} M={m} diff={dgw} cos={cgw}");
            for var in [4u32, 5] {
                d_yb.copy_from_host(&poison).unwrap();
                k.linear_bf16x2_wmma_variant(d_wb.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_yb.as_u64(), m, var, &st).unwrap();
                st.synchronize().unwrap();
                d_yb.copy_to_host(&mut hb).unwrap();
                let (dbf, cbf) = (max_abs_diff(&hf, &hb), cosine_sim(&hf, &hb));
                let (dbg, cbg) = (max_abs_diff(&hg, &hb), cosine_sim(&hg, &hb));
                assert!(dbf < 1e-3 && cbf > 0.9999999, "bf16x2 lds var={var} vs f32 N={n} K={kk} M={m} diff={dbf} cos={cbf}");
                assert!(dbg < 1e-4 && cbg > 0.9999999, "bf16x2 lds var={var} vs gemv N={n} K={kk} M={m} diff={dbg} cos={cbg}");
            }
            for r in 0..(m as usize) {
                let s0 = &hg[r * n..(r + 1) * n];
                let s1 = &hw[r * n..(r + 1) * n];
                let rd = max_abs_diff(s0, s1);
                let rc = cosine_sim(s0, s1);
                assert!(rd < 1e-4 && rc > 0.9999999, "bf16x2 wmma row={r} N={n} K={kk} M={m} diff={rd} cos={rc}");
            }
        }
    }

    // 2. Check linear_sk_preq_w32 across BOTH n<=8192 (wmma_b16n32 / unaligned small N) and n>8192 (wmma_b*n128_nt),
    //    covering all realistic Nano K sizes (512, 768, 1024, 1536, 2048, 3072, 4096, 6144) and M=8,9,15,16,27,32,65
    for &(n, kk, max_m, m_list) in &[
        (8usize, 3072usize, 32usize, &[8i32, 9, 15, 16, 27, 32][..]),
        (16usize, 3072usize, 32usize, &[8i32, 9, 15, 16, 27, 32][..]),
        (24usize, 3072usize, 32usize, &[8i32, 9, 15, 16, 27, 32][..]),
        (48usize, 3072usize, 32usize, &[8i32, 9, 15, 16, 27, 32][..]),
        (128usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (512usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (768usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (1536usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 512usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 768usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 1024usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 1536usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 2048usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 4096usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (3072usize, 6144usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (6144usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (8192usize, 3072usize, 32usize, &[9i32, 15, 16, 27, 32][..]),
        (18528usize, 3072usize, 27usize, &[9i32, 15, 16, 27][..]),
        (9984usize, 3072usize, 65usize, &[9i32, 15, 16, 27, 65][..]),
    ] {
        let mut w_raw = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_raw, n, kk));
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        drop(w_raw);
        let x: Vec<f32> = (0..max_m * kk).map(|i| {
            let r = i / kk;
            let amp = if r == 3 || r == 15 || r == 26 { 6.0 } else { 0.8 };
            rng.next_f32(-amp, amp)
        }).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let q8 = OwnedQ8Scratch::alloc(max_m * kk);
        let mut d_y = DevBuf::<f32>::alloc(max_m * n).unwrap();
        let poison = vec![f32::NAN; max_m * n];
        for &two_term in &[false, true] {
            for &m in m_list {
                let len = (m as usize) * n;
                k.quant_x_q8_g64(d_x.as_u64(), &q8.scratch, m, kk as i32, two_term, &st).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m, two_term, false, &st).unwrap();
                st.synchronize().unwrap();
                let mut hs = vec![0.0f32; len];
                d_y.copy_to_host(&mut hs).unwrap();
                d_y.copy_from_host(&poison).unwrap();
                k.linear_sk_preq_w32(WeightFmt::S8K, d_w.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m, two_term, true, &st).unwrap();
                st.synchronize().unwrap();
                let mut hw = vec![0.0f32; len];
                d_y.copy_to_host(&mut hw).unwrap();
                let (max_dw, min_cw) = (max_abs_diff(&hs, &hw), cosine_sim(&hs, &hw));
                if n > 8192 {
                    let non_nt_var = if m <= 16 {
                        if !two_term && (9216..=16384).contains(&n) { 15 } else { 8 }
                    } else if m <= 32 {
                        5
                    } else {
                        3
                    };
                    k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m, two_term, non_nt_var, &st).unwrap();
                    st.synchronize().unwrap();
                    let mut hn = vec![0.0f32; len];
                    d_y.copy_to_host(&mut hn).unwrap();
                    let max_dn = max_abs_diff(&hn, &hw);
                    let min_cn = cosine_sim(&hn, &hw);
                    assert!(max_dn < 5e-3 && min_cn > 0.9999999, "s8k_w32 nt vs non_nt N={n} M={m} 2t={two_term} diff={max_dn} cos={min_cn}");
                }
                for r in 0..(m as usize) {
                    let s0 = &hs[r * n..(r + 1) * n];
                    let s1 = &hw[r * n..(r + 1) * n];
                    let dw = max_abs_diff(s0, s1);
                    let cw = cosine_sim(s0, s1);
                    assert!(dw < 3e-2 && cw > 0.999999, "s8k_w32 wmma vs sdot N={n} K={kk} M={m} r={r} 2t={two_term} diff={dw} cos={cw}");
                }
                let _ = (max_dw, min_cw);
            }
        }
    }

    // 3. Check non-W32 linear_sk_preq (wmma_1t_b16 / wmma_2t_b16 / b64) across S2K/S4K/S8K & unaligned N/K
    for &(fmt, n, kk) in &[
        (WeightFmt::S2K, 3072usize, 3072usize),
        (WeightFmt::S4K, 3072usize, 768usize),
        (WeightFmt::S8K, 3072usize, 768usize),
        (WeightFmt::S8K, 24usize, 3072usize),
        (WeightFmt::S8K, 48usize, 256usize),
    ] {
        let max_m = 27usize;
        let w_raw = make_synthetic_sk_matrix(fmt, n, kk, &mut rng);
        let d_w = DevBuf::from_slice(&w_raw).unwrap();
        let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-3.0, 3.0)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let q8 = OwnedQ8Scratch::alloc(max_m * kk);
        let d_y = DevBuf::<f32>::alloc(max_m * n).unwrap();
        for &two_term in &[false, true] {
            for &m in &[9i32, 15, 16, 27] {
                let len = (m as usize) * n;
                k.quant_x_q8_g64(d_x.as_u64(), &q8.scratch, m, kk as i32, two_term, &st).unwrap();
                k.linear_sk_preq(fmt, d_w.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m, two_term, false, &st).unwrap();
                st.synchronize().unwrap();
                let mut hs = vec![0.0f32; len];
                d_y.copy_to_host(&mut hs).unwrap();
                k.linear_sk_preq(fmt, d_w.as_u64(), n as i32, kk as i32, &q8.scratch, d_y.as_u64(), m, two_term, true, &st).unwrap();
                st.synchronize().unwrap();
                let mut hw = vec![0.0f32; len];
                d_y.copy_to_host(&mut hw).unwrap();
                for r in 0..(m as usize) {
                    let dw = max_abs_diff(&hs[r * n..(r + 1) * n], &hw[r * n..(r + 1) * n]);
                    let cw = cosine_sim(&hs[r * n..(r + 1) * n], &hw[r * n..(r + 1) * n]);
                    assert!(dw < 2e-2 && cw > 0.999999, "non-w32 {fmt:?} N={n} K={kk} M={m} r={r} 2t={two_term} diff={dw} cos={cw}");
                }
            }
        }
    }

    // 4. Repeat linear_bf16x2_wmma 32 times to enforce bit-exact determinism across runs at M=9,15,16,27
    {
        let (n, kk) = (512usize, 3072usize);
        let wf32: Vec<f32> = (0..n * kk).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let mut wraw = Vec::with_capacity(n * kk * 4);
        for &v in &wf32 { wraw.extend_from_slice(&v.to_le_bytes()); }
        assert!(pack_f32_to_bf16x2_inplace(&mut wraw, n, kk));
        let d_wb = DevBuf::from_slice(&wraw).unwrap();
        let x: Vec<f32> = (0..27 * kk).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_y = DevBuf::<f32>::alloc(27 * n).unwrap();
        for &m in &[9i32, 15, 16, 27] {
            let len = (m as usize) * n;
            let mut ref_hw = Vec::new();
            let mut max_nondet = 0.0f32;
            for rep in 0..32 {
                k.linear_bf16x2_wmma(d_wb.as_u64(), n as i32, kk as i32, d_x.as_u64(), d_y.as_u64(), m, &st).unwrap();
                st.synchronize().unwrap();
                let mut hw = vec![0.0f32; len];
                d_y.copy_to_host(&mut hw).unwrap();
                if rep == 0 {
                    ref_hw = hw;
                } else {
                    max_nondet = max_nondet.max(max_abs_diff(&ref_hw, &hw));
                }
            }
            assert_eq!(max_nondet, 0.0, "bf16x2 wmma non-deterministic at M={m}: max_nondet={max_nondet}");
        }
    }
}

#[test]
fn test_iter7_hip_graph_doorbell_probe() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new_nonblocking().unwrap();

    // Capture a kernel polling coherent mapped-host doorbell + writing mapped payload with Relaxed mode.
    let mut h_cpu_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    let mut h_db_seq = PinnedMappedBuf::<u64>::alloc_mapped(1).unwrap();
    let h_db_pay = PinnedMappedBuf::<u32>::alloc_mapped(1024).unwrap();
    let h_cpu_z = PinnedMappedBuf::<f32>::alloc_mapped(768).unwrap();
    h_cpu_seq.as_mut_slice()[0] = 0;
    h_db_seq.as_mut_slice()[0] = 0;

    let d_idx = DevBuf::from_slice(&[3i32, 7]).unwrap();
    let d_w = DevBuf::from_slice(&[0.5f32, 0.5]).unwrap();
    let d_z_rot = DevBuf::from_slice(&vec![1.0f32; 768]).unwrap();
    let mut d_z_gpu = DevBuf::<f32>::alloc(768).unwrap();
    let d_zero = DevBuf::<f32>::alloc_zeroed(768).unwrap();

    st.begin_capture_relaxed().unwrap();
    st.memcpy_d2d_async(&mut d_z_gpu, &d_zero, 768).unwrap();
    k.write_moe_doorbell(
        d_idx.as_u64(), d_w.as_u64(), d_z_rot.as_u64(),
        h_db_pay.dev_ptr(), h_db_seq.dev_ptr(), 2, 768, 1, &st,
    ).unwrap();
    k.wait_add_or_write_mapped_cpu_moe_skip(
        d_z_gpu.as_u64(), h_cpu_z.dev_ptr(), h_cpu_seq.dev_ptr(),
        1, 768, false, 0, 0, 0, &st,
    ).unwrap();
    let exec = st.end_capture_instantiate().expect("HIP graph capture/instantiate failed");

    // Replay 4 times with live concurrent CPU thread answering mapped doorbell while GPU graph is mid-flight!
    let db_addr = h_db_seq.host_ptr() as usize;
    let cpu_addr = h_cpu_seq.host_ptr() as usize;
    let z_addr = h_cpu_z.host_ptr() as usize;
    for iter in 1..=4usize {
        let expect_val = iter as f32;
        h_db_seq.as_mut_slice()[0] = 0;
        h_cpu_seq.as_mut_slice()[0] = 0;
        let t = std::thread::spawn(move || {
            let db_p = db_addr as *const std::sync::atomic::AtomicU64;
            let cpu_p = cpu_addr as *const std::sync::atomic::AtomicU64;
            let z_p = z_addr as *mut f32;
            unsafe {
                while (*db_p).load(std::sync::atomic::Ordering::Acquire) < 1 {
                    std::hint::spin_loop();
                }
                for i in 0..768 {
                    *z_p.add(i) = expect_val;
                }
                (*cpu_p).store(1, std::sync::atomic::Ordering::Release);
            }
        });
        exec.launch(&st).unwrap();
        st.synchronize().unwrap();
        t.join().unwrap();
        let mut got = vec![0.0f32; 768];
        d_z_gpu.copy_to_host(&mut got).unwrap();
        assert!(max_abs_diff(&got, &vec![expect_val; 768]) < 1e-6, "graph replay iter={iter}");
    }
    eprintln!("  [HIP Graph Doorbell Probe] PASS (4/4 capture + mapped-host doorbell replay!)");
}

#[test]
fn test_iter7_ver_b16n64_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7012_b164_6400_1111);

    for &(n, kk) in &[(768usize, 3072usize), (3072, 768), (4736, 3072)] {
        let w_bytes = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        let mut w_w32 = w_bytes.clone();
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, kk));
        let d_w = DevBuf::from_slice(&w_w32).unwrap();

        let max_m = 16usize;
        let ng = kk / 64;
        let x: Vec<f32> = (0..max_m * kk).map(|_| rng.next_f32(-0.8, 0.8)).collect();
        let d_x = DevBuf::from_slice(&x).unwrap();
        let d_q0 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
        let d_q1 = DevBuf::<i8>::alloc(max_m * kk).unwrap();
        let d_d0 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
        let d_d1 = DevBuf::<f32>::alloc(max_m * ng).unwrap();
        let q8 = SkQ8ActScratch {
            q0: d_q0.as_u64(),
            q1: d_q1.as_u64(),
            d0: d_d0.as_u64(),
            d1: d_d1.as_u64(),
            cap_elems: max_m * kk,
        };
        let d_y_ref = DevBuf::<f32>::alloc(max_m * n).unwrap();
        let d_y_ver = DevBuf::<f32>::alloc(max_m * n).unwrap();

        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, kk as i32, two_term, &st).unwrap();
            for &m in &[6usize, 8, 10, 12, 16] {
                // Variant 8 = wmma_b16n32 reference
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_y_ref.as_u64(), m as i32, two_term, 8, &st).unwrap();
                // Variant 15 = wmma_ver_b16n64
                k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_y_ver.as_u64(), m as i32, two_term, 15, &st).unwrap();
                st.synchronize().unwrap();
                let mut ref_h = vec![0.0f32; m * n];
                let mut ver_h = vec![0.0f32; m * n];
                d_y_ref.copy_to_host(&mut ref_h).unwrap();
                d_y_ver.copy_to_host(&mut ver_h).unwrap();
                let diff = max_abs_diff(&ref_h, &ver_h);
                let max_ref = ref_h.iter().fold(1.0f32, |a, &b| a.max(b.abs()));
                assert!(
                    diff / max_ref < 2e-6,
                    "ver_b16n64 parity failed n={n} k={kk} m={m} two_term={two_term} max_diff={diff} max_ref={max_ref}"
                );
            }
        }
    }
    eprintln!("  [ver_b16n64 parity] PASS (M=6,8,10,12,16 x 1T/2T < 1e-4)");
}

#[test]
#[ignore]
fn bench_iter7_ver_b16n64_shapes() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let ev0 = HipEvent::new().unwrap();
    let ev1 = HipEvent::new().unwrap();
    let mut rng = Rng(0x7012_be1c_b164_6400);

    let shapes = [
        (18528usize, 3072usize),
        (12288, 3072),
        (4736, 3072),
        (3072, 4096),
        (768, 3072),
        (3072, 768),
    ];
    let max_m = 16usize;
    let max_k = 4096usize;
    let max_n = 18528usize;
    let x: Vec<f32> = (0..max_m * max_k).map(|_| rng.next_f32(-0.8, 0.8)).collect();
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_q0 = DevBuf::<i8>::alloc(max_m * max_k).unwrap();
    let d_q1 = DevBuf::<i8>::alloc(max_m * max_k).unwrap();
    let d_d0 = DevBuf::<f32>::alloc(max_m * (max_k / 64)).unwrap();
    let d_d1 = DevBuf::<f32>::alloc(max_m * (max_k / 64)).unwrap();
    let q8 = SkQ8ActScratch {
        q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_m * max_k,
    };
    let d_y = DevBuf::<f32>::alloc(max_m * max_n).unwrap();

    for &(n, kk) in &shapes {
        let w_bytes = make_synthetic_sk_matrix(WeightFmt::S8K, n, kk, &mut rng);
        let mut w_w32 = w_bytes;
        assert!(repack_sk_matrix_w32_inplace(WeightFmt::S8K, &mut w_w32, n, kk));
        let d_w = DevBuf::from_slice(&w_w32).unwrap();

        for &two_term in &[false, true] {
            k.quant_x_q8_g64(d_x.as_u64(), &q8, max_m as i32, kk as i32, two_term, &st).unwrap();
            st.synchronize().unwrap();
            println!("\n=== ver_b16n64 [N={n}, K={kk}] two_term={two_term} ===");
            for &m in &[6usize, 8, 10, 12, 16] {
                let bench_v = |var: u32| -> f64 {
                    for _ in 0..8 {
                        k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m as i32, two_term, var, &st).unwrap();
                    }
                    st.synchronize().unwrap();
                    let iters = 40;
                    ev0.record(&st).unwrap();
                    for _ in 0..iters {
                        k.linear_s8k_w32_preq_variant(d_w.as_u64(), n as i32, kk as i32, &q8, d_y.as_u64(), m as i32, two_term, var, &st).unwrap();
                    }
                    ev1.record(&st).unwrap();
                    ev1.synchronize().unwrap();
                    (ev1.elapsed_ms(&ev0).unwrap() as f64) * 1000.0 / (iters as f64)
                };
                if m <= 8 {
                    let t_sdot = bench_v(0);
                    let t_kw2 = bench_v(9);
                    let t_kw4 = bench_v(10);
                    let t_hi = bench_v(11);
                    let t_b16n32 = bench_v(8);
                    let t_b16n128 = bench_v(6);
                    let t_ver = bench_v(15);
                    println!("  M={m:2}: sdot={t_sdot:5.1} kw2={t_kw2:5.1} kw4={t_kw4:5.1} hi={t_hi:5.1}  b16n32={t_b16n32:5.1}  b16n128={t_b16n128:5.1}  ver_b16n64={t_ver:5.1}us");
                } else {
                    let t_b16n32 = bench_v(8);
                    let t_b16n128 = bench_v(6);
                    let t_ver = bench_v(15);
                    println!("  M={m:2}: b16n32={t_b16n32:5.1}  b16n128={t_b16n128:5.1}  ver_b16n64={t_ver:5.1}us");
                }
            }
        }
    }
}

#[test]
fn test_iter7_tree16_ctrl_and_replay_parity() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7012_1616_ce71_9999);

    // 1. GDP Tree (T = 12, 16) + replay_gdp_from_proj_cache_tree parity vs sequential path
    for &t_tree in &[12usize, 16usize] {
        // Build branching 16-node tree with 4 root-to-leaf paths:
        // Branch A (accepted target path!): [0, 2, 5, 9, 11] (len 5)
        // Branch B: [0, 1, 4, 8]
        // Branch C: [0, 3, 6, 10]
        // Branch D (up to node t_tree-1): [0, 3, 7, ...]
        let parents_full: Vec<i32> = vec![
            -1, // 0
            0,  // 1
            0,  // 2
            0,  // 3
            1,  // 4
            2,  // 5
            3,  // 6
            3,  // 7
            4,  // 8
            5,  // 9
            6,  // 10
            9,  // 11
            7,  // 12
            12, // 13
            11, // 14
            13, // 15
        ];
        let parents = &parents_full[..t_tree];
        let accepted_path: Vec<usize> = if t_tree >= 15 {
            vec![0, 2, 5, 9, 11, 14]
        } else {
            vec![0, 2, 5, 9, 11]
        };
        let branches: &[&[usize]] = if t_tree == 16 {
            &[&[0, 1, 4, 8], &[0, 2, 5, 9, 11, 14], &[0, 3, 6, 10], &[0, 3, 7, 12, 13, 15]]
        } else {
            &[&[0, 1, 4, 8], &[0, 2, 5, 9, 11], &[0, 3, 6, 10], &[0, 3, 7]]
        };

        let (h_qk, h_v, k_hh, d_k, d_v) = (4usize, 4usize, 3usize, 128usize, 64usize);
        let (c_q, c_k, c_v) = (h_qk * d_k, h_qk * k_hh * d_k, h_v * k_hh * d_v);
        let (c_o, c_beta, c_decay) = (h_v * d_v, h_v * k_hh, h_v);
        let proj_stride = c_q + c_k + c_v + c_o + c_beta + c_decay;
        let off_k = c_q;
        let off_v = off_k + c_k;
        let off_beta = off_v + c_v + c_o;
        let off_decay = off_beta + c_beta;

        let proj_cache: Vec<f32> = (0..t_tree * proj_stride).map(|_| rng.next_f32(-0.6, 0.6)).collect();
        let sq0: Vec<f32> = (0..3 * c_q).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let sk0: Vec<f32> = (0..3 * c_k).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let sv0: Vec<f32> = (0..3 * c_v).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let wq: Vec<f32> = (0..c_q * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let wk: Vec<f32> = (0..c_k * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let wv: Vec<f32> = (0..c_v * 4).map(|_| rng.next_f32(-0.3, 0.3)).collect();
        let dt_b: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let a_log: Vec<f32> = (0..h_v).map(|_| rng.next_f32(-1.0, 0.5)).collect();
        let s0: Vec<f32> = (0..h_v * d_v * d_k).map(|_| rng.next_f32(-0.1, 0.1)).collect();

        let d_proj = DevBuf::from_slice(&proj_cache).unwrap();
        let d_snap_q = DevBuf::from_slice(&sq0).unwrap();
        let d_snap_k = DevBuf::from_slice(&sk0).unwrap();
        let d_snap_v = DevBuf::from_slice(&sv0).unwrap();
        let d_snap_s = DevBuf::from_slice(&s0).unwrap();
        let d_sq_t = DevBuf::from_slice(&sq0).unwrap();
        let d_sk_t = DevBuf::from_slice(&sk0).unwrap();
        let d_sv_t = DevBuf::from_slice(&sv0).unwrap();
        let d_s_t = DevBuf::from_slice(&s0).unwrap();
        let (d_wq, d_wk, d_wv) = (DevBuf::from_slice(&wq).unwrap(), DevBuf::from_slice(&wk).unwrap(), DevBuf::from_slice(&wv).unwrap());
        let d_dt = DevBuf::from_slice(&dt_b).unwrap();
        let d_al = DevBuf::from_slice(&a_log).unwrap();

        let d_oq = DevBuf::<f32>::alloc(t_tree * c_q).unwrap();
        let d_ok = DevBuf::<f32>::alloc(t_tree * c_k).unwrap();
        let d_ov = DevBuf::<f32>::alloc(t_tree * c_v).unwrap();
        let d_o_t = DevBuf::<f32>::alloc(t_tree * h_v * d_v).unwrap();
        let d_br_s = DevBuf::<f32>::alloc(t_tree * h_v * d_v * d_k).unwrap();
        let d_ck_s = DevBuf::<f32>::alloc(t_tree * h_v * d_v * d_k).unwrap();

        let mut h_ctrl = DevStepCtrl::default();
        h_ctrl.set_tree_parents(parents);
        h_ctrl.set_compact_offs(&accepted_path);
        let d_ctrl = DevBuf::from_slice(&[h_ctrl]).unwrap();

        let tp2 = pack_tree_parents_u64x2(parents);
        // Test tree_t16 with [u64; 2] on T=12 and with d_ctrl on T=16
        let (tp_lo, tp_hi, ctrl_ptr) = if t_tree == 12 { (tp2[0], tp2[1], 0u64) } else { (0, 0, d_ctrl.as_u64()) };

        k.gdp_conv_silu_l2norm_tree_t16(
            d_proj.as_u64(), d_proj.as_u64() + (off_k * 4) as u64, d_proj.as_u64() + (off_v * 4) as u64,
            proj_stride as i32,
            d_sq_t.as_u64(), d_sk_t.as_u64(), d_sv_t.as_u64(),
            d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
            d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(),
            t_tree as i32, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32,
            1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0,
            tp_lo, tp_hi, ctrl_ptr, &st,
        ).unwrap();
        k.gdp_recurrent_scan_tree_t16(
            d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(),
            d_proj.as_u64() + (off_decay * 4) as u64, d_proj.as_u64() + (off_beta * 4) as u64,
            d_dt.as_u64(), d_al.as_u64(), d_s_t.as_u64(), d_o_t.as_u64(), d_br_s.as_u64(),
            t_tree as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            proj_stride as i32, true, 0.2,
            d_ck_s.as_u64(), h_v * d_v * d_k, t_tree as i32,
            tp_lo, tp_hi, ctrl_ptr, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let mut h_o_t = vec![0.0f32; t_tree * h_v * d_v];
        let mut h_cks = vec![0.0f32; t_tree * h_v * d_v * d_k];
        d_o_t.copy_to_host(&mut h_o_t).unwrap();
        d_ck_s.copy_to_host(&mut h_cks).unwrap();

        // Now run replay_gdp_from_proj_cache_tree to recover committed state from d_snap_* -> d_s*_t!
        let d_o_rep = DevBuf::<f32>::alloc(t_tree * h_v * d_v).unwrap();
        k.replay_gdp_from_proj_cache_tree(
            d_proj.as_u64(),
            d_proj.as_u64() + (off_k * 4) as u64,
            d_proj.as_u64() + (off_v * 4) as u64,
            d_proj.as_u64() + (off_decay * 4) as u64,
            d_proj.as_u64() + (off_beta * 4) as u64,
            proj_stride as i32,
            d_snap_q.as_u64(), d_snap_k.as_u64(), d_snap_v.as_u64(), d_snap_s.as_u64(),
            d_sq_t.as_u64(), d_sk_t.as_u64(), d_sv_t.as_u64(), d_s_t.as_u64(),
            d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
            d_dt.as_u64(), d_al.as_u64(),
            d_oq.as_u64(), d_ok.as_u64(), d_ov.as_u64(), d_o_rep.as_u64(),
            h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
            true, 0.2, 1.0 / (d_k as f32).sqrt(), 1e-6, d_ctrl.as_u64(), &st,
        ).unwrap();
        st.synchronize().unwrap();

        let (mut rep_sq, mut rep_sk, mut rep_sv, mut rep_ss) = (
            vec![0.0f32; sq0.len()], vec![0.0f32; sk0.len()], vec![0.0f32; sv0.len()], vec![0.0f32; s0.len()]
        );
        d_sq_t.copy_to_host(&mut rep_sq).unwrap();
        d_sk_t.copy_to_host(&mut rep_sk).unwrap();
        d_sv_t.copy_to_host(&mut rep_sv).unwrap();
        d_s_t.copy_to_host(&mut rep_ss).unwrap();

        for br in branches {
            let blen = br.len();
            let mut br_proj = vec![0.0f32; blen * proj_stride];
            for (bi, &nid) in br.iter().enumerate() {
                br_proj[bi * proj_stride..(bi + 1) * proj_stride]
                    .copy_from_slice(&proj_cache[nid * proj_stride..(nid + 1) * proj_stride]);
            }
            let d_bp = DevBuf::from_slice(&br_proj).unwrap();
            let (d_bsq, d_bsk, d_bsv) = (DevBuf::from_slice(&sq0).unwrap(), DevBuf::from_slice(&sk0).unwrap(), DevBuf::from_slice(&sv0).unwrap());
            let (d_boq, d_bok, d_bov) = (DevBuf::<f32>::alloc(blen * c_q).unwrap(), DevBuf::<f32>::alloc(blen * c_k).unwrap(), DevBuf::<f32>::alloc(blen * c_v).unwrap());
            k.gdp_conv_silu_l2norm(
                d_bp.as_u64(), d_bp.as_u64() + (off_k * 4) as u64, d_bp.as_u64() + (off_v * 4) as u64, proj_stride as i32,
                d_bsq.as_u64(), d_bsk.as_u64(), d_bsv.as_u64(), d_wq.as_u64(), d_wk.as_u64(), d_wv.as_u64(),
                d_boq.as_u64(), d_bok.as_u64(), d_bov.as_u64(), blen as i32, h_qk as i32, k_hh as i32, d_k as i32, c_v as i32,
                1.0 / (d_k as f32).sqrt(), 1e-6, 0, 0, 0, 0, 0, &st,
            ).unwrap();
            let d_bs = DevBuf::from_slice(&s0).unwrap();
            let d_bo = DevBuf::<f32>::alloc(blen * h_v * d_v).unwrap();
            k.gdp_recurrent_scan(
                d_boq.as_u64(), d_bok.as_u64(), d_bov.as_u64(),
                d_bp.as_u64() + (off_decay * 4) as u64, d_bp.as_u64() + (off_beta * 4) as u64,
                d_dt.as_u64(), d_al.as_u64(), d_bs.as_u64(), d_bo.as_u64(),
                blen as i32, h_qk as i32, h_v as i32, k_hh as i32, d_k as i32, d_v as i32,
                proj_stride as i32, true, 0.2, 0, 0, 0, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let mut h_bo = vec![0.0f32; blen * h_v * d_v];
            let mut h_bs = vec![0.0f32; s0.len()];
            d_bo.copy_to_host(&mut h_bo).unwrap();
            d_bs.copy_to_host(&mut h_bs).unwrap();
            for (bi, &nid) in br.iter().enumerate() {
                let sl_t = &h_o_t[nid * h_v * d_v..(nid + 1) * h_v * d_v];
                let sl_b = &h_bo[bi * h_v * d_v..(bi + 1) * h_v * d_v];
                assert!(max_abs_diff(sl_t, sl_b) < 1e-5, "T={t_tree} GDP O node={nid} diff={}", max_abs_diff(sl_t, sl_b));
            }
            let last_nid = *br.last().unwrap();
            assert!(max_abs_diff(&h_cks[last_nid * s0.len()..(last_nid + 1) * s0.len()], &h_bs) < 1e-5, "T={t_tree} GDP ck_s");

            if *br == accepted_path.as_slice() {
                let (mut h_bsq, mut h_bsk, mut h_bsv) = (vec![0.0f32; sq0.len()], vec![0.0f32; sk0.len()], vec![0.0f32; sv0.len()]);
                d_bsq.copy_to_host(&mut h_bsq).unwrap();
                d_bsk.copy_to_host(&mut h_bsk).unwrap();
                d_bsv.copy_to_host(&mut h_bsv).unwrap();
                assert!(max_abs_diff(&rep_sq, &h_bsq) < 1e-5, "T={t_tree} replay conv_q mismatch");
                assert!(max_abs_diff(&rep_sk, &h_bsk) < 1e-5, "T={t_tree} replay conv_k mismatch");
                assert!(max_abs_diff(&rep_sv, &h_bsv) < 1e-5, "T={t_tree} replay conv_v mismatch");
                assert!(max_abs_diff(&rep_ss, &h_bs) < 1e-5, "T={t_tree} replay S mismatch");
            }
        }
    }

    // 2. T=16 DSA + Sparse MQA + Compaction (crossing page 4096) + Fixed-Bucket HIP Graph Replay!
    {
        let t_tree = 16usize;
        let parents = vec![-1, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9, 7, 12, 11, 13];
        let accepted = vec![0usize, 2, 5, 9, 11, 14];
        let base_pos = 4090usize; // 4090..4106 crosses page 4096!
        let max_s_bucket = 8192usize;
        let s_total = base_pos + t_tree;
        let (n_heads, head_dim, h_idx, d_idx, topk) = (16usize, 256usize, 4usize, 64usize, 64usize);
        let ptok = 4096usize;

        let kv_all: Vec<f32> = (0..s_total * head_dim).map(|_| rng.next_f32(-1.2, 1.2)).collect();
        let idx_k_all: Vec<f32> = (0..s_total * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let q_tree: Vec<f32> = (0..t_tree * n_heads * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let q_idx_tree: Vec<f32> = (0..t_tree * h_idx * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let w_idx: Vec<f32> = (0..t_tree * h_idx).map(|_| rng.next_f32(0.1, 0.8)).collect();

        let d_kv_src = DevBuf::from_slice(&kv_all).unwrap();
        let d_ik_src = DevBuf::from_slice(&idx_k_all).unwrap();
        let d_qt = DevBuf::from_slice(&q_tree).unwrap();
        let d_qit = DevBuf::from_slice(&q_idx_tree).unwrap();
        let d_wit = DevBuf::from_slice(&w_idx).unwrap();
        let d_scores = DevBuf::<f32>::alloc(t_tree * max_s_bucket).unwrap();
        let d_tidx = DevBuf::<i32>::alloc(t_tree * topk).unwrap();
        let d_out_tree = DevBuf::<f32>::alloc(t_tree * n_heads * head_dim).unwrap();
        let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(t_tree, n_heads, head_dim)).unwrap();

        let (kq0, kq1) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap());
        let (ks0, ks1) = (DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (ikq0, ikq1) = (DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap());
        let (iks0, iks1) = (DevBuf::<f32>::alloc_zeroed(ptok).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok).unwrap());
        let d_kqp = DevBuf::from_slice(&[kq0.as_u64(), kq1.as_u64()]).unwrap();
        let d_ksp = DevBuf::from_slice(&[ks0.as_u64(), ks1.as_u64()]).unwrap();
        let d_ikqp = DevBuf::from_slice(&[ikq0.as_u64(), ikq1.as_u64()]).unwrap();
        let d_iksp = DevBuf::from_slice(&[iks0.as_u64(), iks1.as_u64()]).unwrap();
        let kv_fp8 = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_kqp.as_u64(), v_s_pages: d_ksp.as_u64() };

        k.quant_kv_paged_fp8(d_kv_src.as_u64(), d_kv_src.as_u64(), head_dim as i32, &kv_fp8, s_total as i32, head_dim as i32, 0, &st).unwrap();
        k.quant_idxk_paged_fp8(d_ik_src.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), s_total as i32, d_idx as i32, 0, &st).unwrap();

        let mut h_ctrl = DevStepCtrl::default();
        h_ctrl.target_pos = base_pos as i32;
        h_ctrl.set_tree_parents(&parents);
        h_ctrl.set_compact_offs(&accepted);
        let d_ctrl = DevBuf::from_slice(&[h_ctrl]).unwrap();
        let anc4 = pack_tree_anc_masks_u16_u64x4(&parents);

        // Capture DSA + MQA + Compaction inside HIP Graph with fixed bucket grid & d_ctrl!
        let st_cap = HipStream::new_nonblocking().unwrap();
        st.synchronize().unwrap();
        st_cap.begin_capture_relaxed().unwrap();
        k.dsa_idx_scores_paged_fp8_tree_t16(
            d_qit.as_u64(), d_wit.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_scores.as_u64(),
            t_tree as i32, max_s_bucket as i32, 0, h_idx as i32, d_idx as i32,
            1.0 / (d_idx as f32).sqrt(), anc4, d_ctrl.as_u64(), false, &st_cap,
        ).unwrap();
        k.dsa_topk_select_ctrl(
            d_scores.as_u64(), d_tidx.as_u64(), t_tree as i32, max_s_bucket as i32, 0,
            topk as i32, d_ctrl.as_u64(), false, &st_cap,
        ).unwrap();
        k.sparse_mqa_attn_paged_fp8_tree_t16(
            d_qt.as_u64(), &kv_fp8, d_tidx.as_u64(), d_out_tree.as_u64(), d_part.as_u64(),
            t_tree as i32, 0, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32,
            topk as i32, anc4, d_ctrl.as_u64(), false, &st_cap,
        ).unwrap();
        k.compact_paged_kv_rows_ctrl(
            Some(&kv_fp8), d_ikqp.as_u64(), d_iksp.as_u64(), None, 0,
            0, 0, 0, 0, head_dim as i32, d_idx as i32, d_ctrl.as_u64(), false, &st_cap,
        ).unwrap();
        let exec = st_cap.end_capture_instantiate().unwrap();
        exec.launch(&st_cap).unwrap();
        st_cap.synchronize().unwrap();

        let mut h_scores = vec![0.0f32; t_tree * max_s_bucket];
        let mut h_tidx = vec![0i32; t_tree * topk];
        let mut h_out_t = vec![0.0f32; t_tree * n_heads * head_dim];
        d_scores.copy_to_host(&mut h_scores).unwrap();
        d_tidx.copy_to_host(&mut h_tidx).unwrap();
        d_out_tree.copy_to_host(&mut h_out_t).unwrap();

        for ni in 0..t_tree {
            let mask = h_ctrl.tree_anc_mask[ni];
            for nj in 0..t_tree {
                let sc = h_scores[ni * max_s_bucket + base_pos + nj];
                if (mask & (1u16 << nj)) == 0 {
                    assert!(sc.is_infinite() && sc.is_sign_negative(), "T=16 node {ni} must mask {nj}");
                } else {
                    assert!(sc.is_finite(), "T=16 node {ni} anc {nj} must be finite");
                }
            }
            for &id in &h_tidx[ni * topk..(ni + 1) * topk] {
                if id >= base_pos as i32 {
                    let off = (id as usize) - base_pos;
                    assert!((mask & (1u16 << off)) != 0, "T=16 node {ni} topk leaked {id}");
                }
            }
        }

        // Verify compacted KV produces identical attention along accepted_path!
        let n_keep = accepted.len();
        let mut alt_q = vec![0.0f32; n_keep * n_heads * head_dim];
        let mut alt_qi = vec![0.0f32; n_keep * h_idx * d_idx];
        let mut alt_wi = vec![0.0f32; n_keep * h_idx];
        for (bi, &nid) in accepted.iter().enumerate() {
            alt_q[bi * n_heads * head_dim..(bi + 1) * n_heads * head_dim]
                .copy_from_slice(&q_tree[nid * n_heads * head_dim..(nid + 1) * n_heads * head_dim]);
            alt_qi[bi * h_idx * d_idx..(bi + 1) * h_idx * d_idx]
                .copy_from_slice(&q_idx_tree[nid * h_idx * d_idx..(nid + 1) * h_idx * d_idx]);
            alt_wi[bi * h_idx..(bi + 1) * h_idx]
                .copy_from_slice(&w_idx[nid * h_idx..(nid + 1) * h_idx]);
        }
        let d_aq = DevBuf::from_slice(&alt_q).unwrap();
        let d_aqi = DevBuf::from_slice(&alt_qi).unwrap();
        let d_awi = DevBuf::from_slice(&alt_wi).unwrap();
        let d_asc = DevBuf::<f32>::alloc(n_keep * (base_pos + n_keep)).unwrap();
        let d_atidx = DevBuf::<i32>::alloc(n_keep * topk).unwrap();
        let d_aout = DevBuf::<f32>::alloc(n_keep * n_heads * head_dim).unwrap();
        k.dsa_idx_scores_paged_fp8(
            d_aqi.as_u64(), d_awi.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_asc.as_u64(),
            n_keep as i32, (base_pos + n_keep) as i32, base_pos as i32, h_idx as i32, d_idx as i32,
            1.0 / (d_idx as f32).sqrt(), &st,
        ).unwrap();
        k.dsa_topk_select(d_asc.as_u64(), d_atidx.as_u64(), n_keep as i32, (base_pos + n_keep) as i32, base_pos as i32, topk as i32, &st).unwrap();
        k.sparse_mqa_attn_paged_fp8(
            d_aq.as_u64(), &kv_fp8, d_atidx.as_u64(), d_aout.as_u64(), d_part.as_u64(),
            n_keep as i32, base_pos as i32, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32,
            topk as i32, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let mut h_aout = vec![0.0f32; n_keep * n_heads * head_dim];
        d_aout.copy_to_host(&mut h_aout).unwrap();
        for (bi, &nid) in accepted.iter().enumerate() {
            let ot_sl = &h_out_t[nid * n_heads * head_dim..(nid + 1) * n_heads * head_dim];
            let oa_sl = &h_aout[bi * n_heads * head_dim..(bi + 1) * n_heads * head_dim];
            assert!(max_abs_diff(ot_sl, oa_sl) < 1e-5, "T=16 MQA/compact node={nid} diff={}", max_abs_diff(ot_sl, oa_sl));
        }

        // Verify fixed gx=32 decode HIP Graph transitions seamlessly from eff_splits=1 (pos=10) to multi-split (pos=4090) when topk=256!
        let mut d_ctrl_dec = DevBuf::from_slice(&[DevStepCtrl { target_pos: 10, ..Default::default() }]).unwrap();
        let d_out_g = DevBuf::<f32>::alloc(n_heads * head_dim).unwrap();
        let d_out_ref1 = DevBuf::<f32>::alloc(n_heads * head_dim).unwrap();
        let d_sc_1 = DevBuf::<f32>::alloc(max_s_bucket).unwrap();
        let d_ti_1 = DevBuf::<i32>::alloc(256).unwrap();
        let st_dec = HipStream::new_nonblocking().unwrap();
        st_dec.begin_capture_relaxed().unwrap();
        k.dsa_idx_scores_paged_fp8_ctrl(
            d_aqi.as_u64(), d_awi.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_sc_1.as_u64(),
            1, max_s_bucket as i32, 0, h_idx as i32, d_idx as i32,
            1.0 / (d_idx as f32).sqrt(), d_ctrl_dec.as_u64(), false, &st_dec,
        ).unwrap();
        k.dsa_topk_select_ctrl(
            d_sc_1.as_u64(), d_ti_1.as_u64(), 1, max_s_bucket as i32, 0, 256,
            d_ctrl_dec.as_u64(), false, &st_dec,
        ).unwrap();
        k.sparse_mqa_attn_paged_fp8_ctrl(
            d_aq.as_u64(), &kv_fp8, d_ti_1.as_u64(), d_out_g.as_u64(), d_part.as_u64(),
            1, 0, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, 256,
            d_ctrl_dec.as_u64(), false, &st_dec,
        ).unwrap();
        let g_dec = st_dec.end_capture_instantiate().unwrap();
        for &pos in &[10i32, 4090i32] {
            d_ctrl_dec.copy_from_host(&[DevStepCtrl { target_pos: pos, ..Default::default() }]).unwrap();
            g_dec.launch(&st_dec).unwrap();
            st_dec.synchronize().unwrap();

            k.dsa_idx_scores_paged_fp8(
                d_aqi.as_u64(), d_awi.as_u64(), d_ikqp.as_u64(), d_iksp.as_u64(), d_sc_1.as_u64(),
                1, pos + 1, pos, h_idx as i32, d_idx as i32,
                1.0 / (d_idx as f32).sqrt(), &st,
            ).unwrap();
            k.dsa_topk_select(d_sc_1.as_u64(), d_ti_1.as_u64(), 1, pos + 1, pos, 256, &st).unwrap();
            k.sparse_mqa_attn_paged_fp8(
                d_aq.as_u64(), &kv_fp8, d_ti_1.as_u64(), d_out_ref1.as_u64(), d_part.as_u64(),
                1, pos, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32, 256, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let (mut hg, mut hr) = (vec![0.0f32; n_heads * head_dim], vec![0.0f32; n_heads * head_dim]);
            d_out_g.copy_to_host(&mut hg).unwrap();
            d_out_ref1.copy_to_host(&mut hr).unwrap();
            assert!(max_abs_diff(&hg, &hr) < 1e-5, "T=1 graph decode pos={pos} diff={}", max_abs_diff(&hg, &hr));
        }
    }
    eprintln!("  [T<=16 Tree GDP + DSA/MQA/Compact + Replay + Graph] PASS");
}

#[test]
fn test_iter8_wide_write_rmsnorm_q8_unbounded_t() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x8811_2233_4455_6677);

    let s = 4usize;
    let d = 3072usize;
    let ng = d / 64;
    let max_t = 304usize;

    let src_streams: Vec<f32> = (0..max_t * s * d).map(|_| rng.next_f32(-0.8, 0.8)).collect();
    let u_a: Vec<f32> = (0..max_t * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let u_b: Vec<f32> = (0..max_t * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let w_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let r_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let rd_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let sc_rd_logit: Vec<f32> = (0..s).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let norm_w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let sc_norm_w: Vec<f32> = (0..d).map(|_| rng.next_f32(0.5, 1.5)).collect();

    let d_src = DevBuf::from_slice(&src_streams).unwrap();
    let d_dst = DevBuf::<f32>::alloc(max_t * s * d).unwrap();
    let d_ua = DevBuf::from_slice(&u_a).unwrap();
    let d_ub = DevBuf::from_slice(&u_b).unwrap();
    let d_wl = DevBuf::from_slice(&w_logit).unwrap();
    let d_rl = DevBuf::from_slice(&r_logit).unwrap();
    let d_rdl = DevBuf::from_slice(&rd_logit).unwrap();
    let d_sc_rdl = DevBuf::from_slice(&sc_rd_logit).unwrap();
    let d_nw = DevBuf::from_slice(&norm_w).unwrap();
    let d_sc_nw = DevBuf::from_slice(&sc_norm_w).unwrap();

    let d_out = DevBuf::<f32>::alloc(max_t * d).unwrap();
    let d_sc_out = DevBuf::<f32>::alloc(max_t * d).unwrap();
    let (d_q0, d_q1) = (DevBuf::<i8>::alloc(max_t * d).unwrap(), DevBuf::<i8>::alloc(max_t * d).unwrap());
    let (d_d0, d_d1) = (DevBuf::<f32>::alloc(max_t * ng).unwrap(), DevBuf::<f32>::alloc(max_t * ng).unwrap());
    let (d_sq0, d_sq1) = (DevBuf::<i8>::alloc(max_t * d).unwrap(), DevBuf::<i8>::alloc(max_t * d).unwrap());
    let (d_sd0, d_sd1) = (DevBuf::<f32>::alloc(max_t * ng).unwrap(), DevBuf::<f32>::alloc(max_t * ng).unwrap());

    let q_scr = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_t * d };
    let sq_scr = SkQ8ActScratch { q0: d_sq0.as_u64(), q1: d_sq1.as_u64(), d0: d_sd0.as_u64(), d1: d_sd1.as_u64(), cap_elems: max_t * d };

    for &t in &[12usize, 27usize, 304usize] {
        for &two_term in &[false, true] {
            k.wide_write_rmsnorm_q8(
                d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), d_ub.as_u64(),
                d_wl.as_u64(), d_rl.as_u64(), 0.25,
                d_rdl.as_u64(), d_nw.as_u64(), d_out.as_u64(), &q_scr, true, two_term,
                d_sc_rdl.as_u64(), d_sc_nw.as_u64(), d_sc_out.as_u64(), Some(&sq_scr), true, two_term,
                t as i32, s as i32, d as i32, 1e-6, &st,
            ).unwrap();
            st.synchronize().unwrap();

            let (mut df, mut dr) = (vec![0.0f32; t * s * d], vec![0.0f32; t * s * d]);
            let (mut of, mut or) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
            let (mut sf, mut sr) = (vec![0.0f32; t * d], vec![0.0f32; t * d]);
            let (mut q0f, mut q0r) = (vec![0i8; t * d], vec![0i8; t * d]);
            let (mut sq0f, mut sq0r) = (vec![0i8; t * d], vec![0i8; t * d]);
            let (mut d0f, mut d0r) = (vec![0.0f32; t * ng], vec![0.0f32; t * ng]);
            let (mut sd0f, mut sd0r) = (vec![0.0f32; t * ng], vec![0.0f32; t * ng]);
            let (mut q1f, mut q1r) = (vec![0i8; t * d], vec![0i8; t * d]);
            let (mut sq1f, mut sq1r) = (vec![0i8; t * d], vec![0i8; t * d]);
            d_dst.copy_to_host(&mut df).unwrap();
            d_out.copy_to_host(&mut of).unwrap();
            d_sc_out.copy_to_host(&mut sf).unwrap();
            d_q0.copy_to_host(&mut q0f).unwrap();
            d_sq0.copy_to_host(&mut sq0f).unwrap();
            d_d0.copy_to_host(&mut d0f).unwrap();
            d_sd0.copy_to_host(&mut sd0f).unwrap();
            if two_term {
                d_q1.copy_to_host(&mut q1f).unwrap();
                d_sq1.copy_to_host(&mut sq1f).unwrap();
            }

            k.wide_write(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), d_ub.as_u64(), d_wl.as_u64(), d_rl.as_u64(), t as i32, s as i32, d as i32, 0.25, &st).unwrap();
            k.wide_read_rmsnorm_q8(d_dst.as_u64(), d_rdl.as_u64(), d_nw.as_u64(), d_out.as_u64(), &q_scr, t as i32, s as i32, d as i32, 1e-6, true, two_term, &st).unwrap();
            k.wide_read_rmsnorm_q8(d_dst.as_u64(), d_sc_rdl.as_u64(), d_sc_nw.as_u64(), d_sc_out.as_u64(), &sq_scr, t as i32, s as i32, d as i32, 1e-6, true, two_term, &st).unwrap();
            st.synchronize().unwrap();

            d_dst.copy_to_host(&mut dr).unwrap();
            d_out.copy_to_host(&mut or).unwrap();
            d_sc_out.copy_to_host(&mut sr).unwrap();
            d_q0.copy_to_host(&mut q0r).unwrap();
            d_sq0.copy_to_host(&mut sq0r).unwrap();
            d_d0.copy_to_host(&mut d0r).unwrap();
            d_sd0.copy_to_host(&mut sd0r).unwrap();
            assert!(max_abs_diff(&df, &dr) <= 1e-6, "T={t} 2t={two_term} dst diff={}", max_abs_diff(&df, &dr));
            assert!(max_abs_diff(&of, &or) <= 1e-6, "T={t} 2t={two_term} out diff={}", max_abs_diff(&of, &or));
            assert!(max_abs_diff(&sf, &sr) <= 1e-6, "T={t} 2t={two_term} sc_out diff={}", max_abs_diff(&sf, &sr));
            assert_eq!(q0f, q0r, "T={t} 2t={two_term} main q0 mismatch");
            assert_eq!(sq0f, sq0r, "T={t} 2t={two_term} sc q0 mismatch");
            assert!(max_abs_diff(&d0f, &d0r) <= 1e-6);
            assert!(max_abs_diff(&sd0f, &sd0r) <= 1e-6);
            if two_term {
                d_q1.copy_to_host(&mut q1r).unwrap();
                d_sq1.copy_to_host(&mut sq1r).unwrap();
                assert_eq!(q1f, q1r, "T={t} sc main q1 mismatch");
                assert_eq!(sq1f, sq1r, "T={t} sc q1 mismatch");
            }
        }
    }
}

#[test]
fn test_iter8_attn_prep_skip_idx_q_and_flash_mqa_tree_t16() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let mut rng = Rng(0x7711_5599_33AA_BBCC);

    let (n_heads, head_dim, h_idx, d_idx, topk) = (16usize, 256usize, 4usize, 64usize, 2048usize);
    let ptok = 4096usize;
    let s_max = 1320usize;

    // 1. Verify attn_prep_kv_idx_paged_fp8_ctrl with d_idx_q == 0 skips idx_q cleanly while populating identical K/V & idx_k
    {
        let t_prep = 12usize;
        let stride = 512usize;
        let (kq_a, ks_a) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (vq_a, vs_a) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (ikq_a, iks_a) = (DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok).unwrap());
        let (kq_b, ks_b) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (vq_b, vs_b) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (ikq_b, iks_b) = (DevBuf::<u8>::alloc_zeroed(ptok * d_idx).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok).unwrap());
        let d_kqp_a = DevBuf::from_slice(&[kq_a.as_u64()]).unwrap();
        let d_ksp_a = DevBuf::from_slice(&[ks_a.as_u64()]).unwrap();
        let d_vqp_a = DevBuf::from_slice(&[vq_a.as_u64()]).unwrap();
        let d_vsp_a = DevBuf::from_slice(&[vs_a.as_u64()]).unwrap();
        let d_ikqp_a = DevBuf::from_slice(&[ikq_a.as_u64()]).unwrap();
        let d_iksp_a = DevBuf::from_slice(&[iks_a.as_u64()]).unwrap();
        let d_kqp_b = DevBuf::from_slice(&[kq_b.as_u64()]).unwrap();
        let d_ksp_b = DevBuf::from_slice(&[ks_b.as_u64()]).unwrap();
        let d_vqp_b = DevBuf::from_slice(&[vq_b.as_u64()]).unwrap();
        let d_vsp_b = DevBuf::from_slice(&[vs_b.as_u64()]).unwrap();
        let d_ikqp_b = DevBuf::from_slice(&[ikq_b.as_u64()]).unwrap();
        let d_iksp_b = DevBuf::from_slice(&[iks_b.as_u64()]).unwrap();
        let kv_a = PagedKvPtrs { k_q_pages: d_kqp_a.as_u64(), k_s_pages: d_ksp_a.as_u64(), v_q_pages: d_vqp_a.as_u64(), v_s_pages: d_vsp_a.as_u64() };
        let kv_b = PagedKvPtrs { k_q_pages: d_kqp_b.as_u64(), k_s_pages: d_ksp_b.as_u64(), v_q_pages: d_vqp_b.as_u64(), v_s_pages: d_vsp_b.as_u64() };

        let ak: Vec<f32> = (0..t_prep * stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let av: Vec<f32> = (0..t_prep * stride).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let iq: Vec<f32> = (0..t_prep * h_idx * d_idx).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let iw: Vec<f32> = (0..d_idx).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let ib: Vec<f32> = (0..d_idx).map(|_| rng.next_f32(-0.1, 0.1)).collect();
        let (d_ak, d_av, d_iq) = (DevBuf::from_slice(&ak).unwrap(), DevBuf::from_slice(&av).unwrap(), DevBuf::from_slice(&iq).unwrap());
        let (d_iw, d_ib) = (DevBuf::from_slice(&iw).unwrap(), DevBuf::from_slice(&ib).unwrap());

        k.attn_prep_kv_idx_paged_fp8_ctrl(
            d_ak.as_u64(), d_av.as_u64(), stride as i32, &kv_a, head_dim as i32,
            d_ak.as_u64(), d_iw.as_u64(), d_ib.as_u64(), 1e-6, d_ikqp_a.as_u64(), d_iksp_a.as_u64(),
            d_iq.as_u64(), h_idx as i32, d_idx as i32, t_prep as i32, 32, 0, false, &st,
        ).unwrap();
        k.attn_prep_kv_idx_paged_fp8_ctrl(
            d_ak.as_u64(), d_av.as_u64(), stride as i32, &kv_b, head_dim as i32,
            d_ak.as_u64(), d_iw.as_u64(), d_ib.as_u64(), 1e-6, d_ikqp_b.as_u64(), d_iksp_b.as_u64(),
            0, h_idx as i32, d_idx as i32, t_prep as i32, 32, 0, false, &st,
        ).unwrap();
        st.synchronize().unwrap();

        let (mut qa, mut qb) = (vec![0u8; ptok * head_dim], vec![0u8; ptok * head_dim]);
        let (mut sa, mut sb) = (vec![0.0f32; ptok * 2], vec![0.0f32; ptok * 2]);
        let (mut iqa, mut iqb) = (vec![0u8; ptok * d_idx], vec![0u8; ptok * d_idx]);
        let (mut isa, mut isb) = (vec![0.0f32; ptok], vec![0.0f32; ptok]);
        kq_a.copy_to_host(&mut qa).unwrap();
        kq_b.copy_to_host(&mut qb).unwrap();
        ks_a.copy_to_host(&mut sa).unwrap();
        ks_b.copy_to_host(&mut sb).unwrap();
        ikq_a.copy_to_host(&mut iqa).unwrap();
        ikq_b.copy_to_host(&mut iqb).unwrap();
        iks_a.copy_to_host(&mut isa).unwrap();
        iks_b.copy_to_host(&mut isb).unwrap();
        assert_eq!(qa, qb);
        assert_eq!(sa, sb);
        assert_eq!(iqa, iqb);
        assert_eq!(isa, isb);
    }

    // 2. Verify flash_mqa_paged_fp8_tree_t16 vs sparse_mqa_attn_paged_fp8_tree_t16 + HIP Graph d_ctrl transitions
    let k_all: Vec<f32> = (0..s_max * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let v_all: Vec<f32> = (0..s_max * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let q_all: Vec<f32> = (0..16 * n_heads * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();

    let (kq, ks) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
    let (vq, vs) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
    let d_kqp = DevBuf::from_slice(&[kq.as_u64()]).unwrap();
    let d_ksp = DevBuf::from_slice(&[ks.as_u64()]).unwrap();
    let d_vqp = DevBuf::from_slice(&[vq.as_u64()]).unwrap();
    let d_vsp = DevBuf::from_slice(&[vs.as_u64()]).unwrap();
    let kv_fp8 = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_vqp.as_u64(), v_s_pages: d_vsp.as_u64() };
    let (d_ks, d_vs, d_q) = (DevBuf::from_slice(&k_all).unwrap(), DevBuf::from_slice(&v_all).unwrap(), DevBuf::from_slice(&q_all).unwrap());
    k.quant_kv_paged_fp8(d_ks.as_u64(), d_vs.as_u64(), head_dim as i32, &kv_fp8, s_max as i32, head_dim as i32, 0, &st).unwrap();

    let parents16 = vec![-1, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9, 7, 12, 11, 13];
    let d_out_flash = DevBuf::<f32>::alloc(16 * n_heads * head_dim).unwrap();
    let d_out_sparse = DevBuf::<f32>::alloc(16 * n_heads * head_dim).unwrap();
    let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(16, n_heads, head_dim)).unwrap();

    for &t_tree in &[2usize, 6, 12, 16] {
        let p_sl = &parents16[..t_tree];
        let anc4 = pack_tree_anc_masks_u16_u64x4(p_sl);
        for &start_pos in &[8usize, 350usize, 1300usize] {
            k.flash_mqa_paged_fp8_tree_t16(
                d_q.as_u64(), &kv_fp8, d_out_flash.as_u64(), d_part.as_u64(),
                t_tree as i32, start_pos as i32, n_heads as i32, head_dim as i32,
                (n_heads * head_dim) as i32, topk as i32, anc4, 0, false, &st,
            ).unwrap();
            k.sparse_mqa_attn_paged_fp8_tree_t16(
                d_q.as_u64(), &kv_fp8, 0, d_out_sparse.as_u64(), d_part.as_u64(),
                t_tree as i32, start_pos as i32, n_heads as i32, head_dim as i32,
                (n_heads * head_dim) as i32, topk as i32, anc4, 0, false, &st,
            ).unwrap();
            st.synchronize().unwrap();
            let (mut hf, mut hs) = (vec![0.0f32; t_tree * n_heads * head_dim], vec![0.0f32; t_tree * n_heads * head_dim]);
            d_out_flash.copy_to_host(&mut hf).unwrap();
            d_out_sparse.copy_to_host(&mut hs).unwrap();
            let cos = cosine_sim(&hf, &hs);
            let diff = max_abs_diff(&hf, &hs);
            assert!(cos >= 0.999999 && diff <= 1e-3, "flash_mqa T={t_tree} pos={start_pos} cos={cos} diff={diff}");
        }
    }

    // HIP Graph d_ctrl transition (pos=8 eff_splits=1 -> pos=350 -> pos=1300) at T=12
    let t_graph = 12usize;
    let p_graph = &parents16[..t_graph];
    let mut h_ctrl = DevStepCtrl::default();
    h_ctrl.target_pos = 8;
    h_ctrl.set_tree_parents(p_graph);
    let mut d_ctrl = DevBuf::from_slice(&[h_ctrl]).unwrap();
    let st_cap = HipStream::new_nonblocking().unwrap();
    st.synchronize().unwrap();
    st_cap.begin_capture_relaxed().unwrap();
    k.flash_mqa_paged_fp8_tree_t16(
        d_q.as_u64(), &kv_fp8, d_out_flash.as_u64(), d_part.as_u64(),
        t_graph as i32, 0, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32,
        topk as i32, [0; 4], d_ctrl.as_u64(), false, &st_cap,
    ).unwrap();
    let g_mqa = st_cap.end_capture_instantiate().unwrap();
    for &pos in &[8i32, 350i32, 1300i32] {
        h_ctrl.target_pos = pos;
        d_ctrl.copy_from_host(&[h_ctrl]).unwrap();
        g_mqa.launch(&st_cap).unwrap();
        st_cap.synchronize().unwrap();
        let anc4 = pack_tree_anc_masks_u16_u64x4(p_graph);
        k.sparse_mqa_attn_paged_fp8_tree_t16(
            d_q.as_u64(), &kv_fp8, 0, d_out_sparse.as_u64(), d_part.as_u64(),
            t_graph as i32, pos, n_heads as i32, head_dim as i32, (n_heads * head_dim) as i32,
            topk as i32, anc4, 0, false, &st,
        ).unwrap();
        st.synchronize().unwrap();
        let (mut hf, mut hs) = (vec![0.0f32; t_graph * n_heads * head_dim], vec![0.0f32; t_graph * n_heads * head_dim]);
        d_out_flash.copy_to_host(&mut hf).unwrap();
        d_out_sparse.copy_to_host(&mut hs).unwrap();
        let cos = cosine_sim(&hf, &hs);
        let diff = max_abs_diff(&hf, &hs);
        assert!(cos >= 0.999999 && diff <= 1e-3, "flash_mqa HIP Graph pos={pos} cos={cos} diff={diff}");
    }
}

#[test]
#[ignore]
fn bench_iter8_wide_write_and_flash_mqa_tree() {
    let dev = HipDevice::init(0).unwrap();
    let k = Rdna4Kernels::load(&dev).unwrap();
    let st = HipStream::new().unwrap();
    let (ev0, ev1) = (HipEvent::new().unwrap(), HipEvent::new().unwrap());
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);

    // 1. wide_write_rmsnorm_q8 vs split (T = 12, 27, 304)
    {
        let (s, d, max_t) = (4usize, 3072usize, 304usize);
        let ng = d / 64;
        let d_src = DevBuf::from_slice(&(0..max_t * s * d).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_dst = DevBuf::<f32>::alloc(max_t * s * d).unwrap();
        let d_ua = DevBuf::from_slice(&(0..max_t * d).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<f32>>()).unwrap();
        let d_wl = DevBuf::from_slice(&[0.2f32; 4]).unwrap();
        let d_rl = DevBuf::from_slice(&[-0.2f32; 4]).unwrap();
        let d_rdl = DevBuf::from_slice(&[0.1f32; 4]).unwrap();
        let d_nw = DevBuf::from_slice(&vec![1.0f32; d]).unwrap();
        let d_out = DevBuf::<f32>::alloc(max_t * d).unwrap();
        let (d_q0, d_q1) = (DevBuf::<i8>::alloc(max_t * d).unwrap(), DevBuf::<i8>::alloc(max_t * d).unwrap());
        let (d_d0, d_d1) = (DevBuf::<f32>::alloc(max_t * ng).unwrap(), DevBuf::<f32>::alloc(max_t * ng).unwrap());
        let q8 = SkQ8ActScratch { q0: d_q0.as_u64(), q1: d_q1.as_u64(), d0: d_d0.as_u64(), d1: d_d1.as_u64(), cap_elems: max_t * d };
        let (d_sq0, d_sq1) = (DevBuf::<i8>::alloc(max_t * d).unwrap(), DevBuf::<i8>::alloc(max_t * d).unwrap());
        let (d_sd0, d_sd1) = (DevBuf::<f32>::alloc(max_t * ng).unwrap(), DevBuf::<f32>::alloc(max_t * ng).unwrap());
        let sq8 = SkQ8ActScratch { q0: d_sq0.as_u64(), q1: d_sq1.as_u64(), d0: d_sd0.as_u64(), d1: d_sd1.as_u64(), cap_elems: max_t * d };

        println!("\n=== Iter-8 wide_write_rmsnorm_q8 Single-Launch Unbounded T (S=4, D=3072) ===");
        for &t in &[12usize, 27, 304] {
            for _ in 0..10 {
                k.wide_write_rmsnorm_q8(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.25, d_rdl.as_u64(), d_nw.as_u64(), d_out.as_u64(), &q8, true, false, d_rdl.as_u64(), d_nw.as_u64(), 0, Some(&sq8), true, false, t as i32, 4, 3072, 1e-6, &st).unwrap();
            }
            st.synchronize().unwrap();
            ev0.record(&st).unwrap();
            for _ in 0..50 {
                k.wide_write_rmsnorm_q8(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), 0.25, d_rdl.as_u64(), d_nw.as_u64(), d_out.as_u64(), &q8, true, false, d_rdl.as_u64(), d_nw.as_u64(), 0, Some(&sq8), true, false, t as i32, 4, 3072, 1e-6, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_fused = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;

            ev0.record(&st).unwrap();
            for _ in 0..50 {
                k.wide_write(d_src.as_u64(), d_dst.as_u64(), d_ua.as_u64(), 0, d_wl.as_u64(), d_rl.as_u64(), t as i32, 4, 3072, 0.25, &st).unwrap();
                k.wide_read_rmsnorm_q8(d_dst.as_u64(), d_rdl.as_u64(), d_nw.as_u64(), d_out.as_u64(), &q8, t as i32, 4, 3072, 1e-6, true, false, &st).unwrap();
                k.wide_read_rmsnorm_q8(d_dst.as_u64(), d_rdl.as_u64(), d_nw.as_u64(), 0, &sq8, t as i32, 4, 3072, 1e-6, true, false, &st).unwrap();
            }
            ev1.record(&st).unwrap();
            ev1.synchronize().unwrap();
            let us_split = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;
            println!("  T={t:3}: fused={us_fused:6.1} us/L  vs  3-launch split={us_split:6.1} us/L  (speedup={:.2}x)", us_split / us_fused);
        }
    }

    // 2. flash_mqa_paged_fp8_tree_t16 vs sparse_mqa_attn_paged_fp8_tree_t16 (T = 6, 12 at ctx = 350, 1300)
    {
        let (n_heads, head_dim, topk, ptok, s_max) = (16usize, 256usize, 2048usize, 4096usize, 1320usize);
        let k_all: Vec<f32> = (0..s_max * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let q_all: Vec<f32> = (0..12 * n_heads * head_dim).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let (kq, ks) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let (vq, vs) = (DevBuf::<u8>::alloc_zeroed(ptok * head_dim).unwrap(), DevBuf::<f32>::alloc_zeroed(ptok * 2).unwrap());
        let d_kqp = DevBuf::from_slice(&[kq.as_u64()]).unwrap();
        let d_ksp = DevBuf::from_slice(&[ks.as_u64()]).unwrap();
        let d_vqp = DevBuf::from_slice(&[vq.as_u64()]).unwrap();
        let d_vsp = DevBuf::from_slice(&[vs.as_u64()]).unwrap();
        let kv_fp8 = PagedKvPtrs { k_q_pages: d_kqp.as_u64(), k_s_pages: d_ksp.as_u64(), v_q_pages: d_vqp.as_u64(), v_s_pages: d_vsp.as_u64() };
        let (d_ks, d_q) = (DevBuf::from_slice(&k_all).unwrap(), DevBuf::from_slice(&q_all).unwrap());
        k.quant_kv_paged_fp8(d_ks.as_u64(), d_ks.as_u64(), head_dim as i32, &kv_fp8, s_max as i32, head_dim as i32, 0, &st).unwrap();
        let d_out = DevBuf::<f32>::alloc(12 * n_heads * head_dim).unwrap();
        let d_out_sp = DevBuf::<f32>::alloc(12 * n_heads * head_dim).unwrap();
        let d_part = DevBuf::<f32>::alloc(mqa_partial_floats(12, n_heads, head_dim)).unwrap();
        let parents = [-1, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 9];

        println!("\n=== Iter-8 flash_mqa_paged_fp8_tree_t16 vs sparse_mqa_attn_paged_fp8_tree_t16 ===");
        for &t_tree in &[6usize, 12usize] {
            let anc4 = pack_tree_anc_masks_u16_u64x4(&parents[..t_tree]);
            for &ctx in &[350usize, 1300usize] {
                for _ in 0..10 {
                    k.flash_mqa_paged_fp8_tree_t16(d_q.as_u64(), &kv_fp8, d_out.as_u64(), d_part.as_u64(), t_tree as i32, ctx as i32, 16, 256, 4096, topk as i32, anc4, 0, false, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..50 {
                    k.flash_mqa_paged_fp8_tree_t16(d_q.as_u64(), &kv_fp8, d_out.as_u64(), d_part.as_u64(), t_tree as i32, ctx as i32, 16, 256, 4096, topk as i32, anc4, 0, false, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_fl = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;

                for _ in 0..10 {
                    k.sparse_mqa_attn_paged_fp8_tree_t16(d_q.as_u64(), &kv_fp8, 0, d_out_sp.as_u64(), d_part.as_u64(), t_tree as i32, ctx as i32, 16, 256, 4096, topk as i32, anc4, 0, false, &st).unwrap();
                }
                st.synchronize().unwrap();
                ev0.record(&st).unwrap();
                for _ in 0..50 {
                    k.sparse_mqa_attn_paged_fp8_tree_t16(d_q.as_u64(), &kv_fp8, 0, d_out_sp.as_u64(), d_part.as_u64(), t_tree as i32, ctx as i32, 16, 256, 4096, topk as i32, anc4, 0, false, &st).unwrap();
                }
                ev1.record(&st).unwrap();
                ev1.synchronize().unwrap();
                let us_sp = ev1.elapsed_ms(&ev0).unwrap() * 1000.0 / 50.0;
                let (mut hf, mut hs) = (vec![0.0f32; t_tree * n_heads * head_dim], vec![0.0f32; t_tree * n_heads * head_dim]);
                d_out.copy_to_host(&mut hf).unwrap();
                d_out_sp.copy_to_host(&mut hs).unwrap();
                let cos = cosine_sim(&hf, &hs);
                let diff = max_abs_diff(&hf, &hs);
                assert!(cos >= 0.999999 && diff <= 1e-3, "T={t_tree} ctx={ctx} cos={cos} diff={diff}");
                println!("  T={t_tree:2} ctx={ctx:4}: flash_mqa_tree={us_fl:6.1} us/L  vs  sparse_mqa_tree={us_sp:6.1} us/L  (speedup={:.2}x)  cos={cos:.9} max_abs={diff:.2e}", us_sp / us_fl);
            }
        }
    }
}
