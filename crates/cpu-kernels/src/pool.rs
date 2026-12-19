use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sys::{
    self, AlignedRawBuf, AlignedVec, ArenaAlloc, MmapRegion, MADV_HUGEPAGE, MADV_RANDOM,
    MAP_FAILED, MAP_SHARED, POSIX_FADV_DONTNEED, PROT_READ,
};
use crate::{
    ActSB, ActSBHi, BlockQ8_1_G64, CpuExpertPoolConfig, CpuExpertSlot, CpuExpertSourceMeta,
    DOORBELL_SLOTS, F_MXFP4, F_S1_5, F_S8_K, has_zen5_avx512, superblock_bytes,
};

#[inline]
fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

#[repr(C, align(64))]
struct PadAtomicUsize(AtomicUsize);

impl PadAtomicUsize {
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

#[repr(C, align(64))]
struct SpinBarrier {
    count: AtomicI32,
    _pad0: [u8; 60],
    sense: AtomicI32,
    _pad1: [u8; 60],
    n: i32,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            count: AtomicI32::new(0),
            _pad0: [0; 60],
            sense: AtomicI32::new(0),
            _pad1: [0; 60],
            n: n.max(1) as i32,
        }
    }

    #[inline]
    fn wait(&self, local_sense: &mut i32) {
        *local_sense ^= 1;
        if self.n <= 1 {
            return;
        }
        if self.count.fetch_add(1, Ordering::AcqRel) == self.n - 1 {
            self.count.store(0, Ordering::Relaxed);
            self.sense.store(*local_sense, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.sense.load(Ordering::Acquire) != *local_sense {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
            }
        }
    }
}

const ARM_RING_CAP: usize = 256;
const ARM_RING_MASK: usize = ARM_RING_CAP - 1;

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct ArmedJob {
    seq: u64,
    moe_idx: usize,
    tc: usize,
}

#[derive(Clone, Copy, Default)]
struct ActiveExpBucket {
    expert_id: usize,
    pair_off: usize,
    m_e: usize,
    cursor: usize,
}

#[derive(Default)]
struct FallbackThreadScratch {
    xg0: Vec<BlockQ8_1_G64>,
    xg1: Vec<BlockQ8_1_G64>,
    tmp_out: Vec<f32>,
    tmp_out2: Vec<f32>,
    h_act_local: AlignedRawBuf,
}

struct MutableScratch {
    cap_t: usize,
    exp_cnt: Vec<u16>,
    active_experts: Vec<usize>,
    exp_to_bucket: Vec<isize>,
    buckets: Vec<ActiveExpBucket>,
    pair_tok: AlignedVec<i32>,
    pair_slot: AlignedVec<i32>,
    tok_slot_pair: AlignedVec<i32>,
    tok_used: AlignedVec<u8>,
    z_act_buf: AlignedRawBuf,
    h_act_buf: AlignedRawBuf,
    z_q0: AlignedVec<BlockQ8_1_G64>,
    z_q1: AlignedVec<BlockQ8_1_G64>,
    h_q0: AlignedVec<BlockQ8_1_G64>,
    h_q1: AlignedVec<BlockQ8_1_G64>,
    h_buf: AlignedVec<f32>,
    y_buf: AlignedVec<f32>,
    fb_scratch: Vec<UnsafeCell<FallbackThreadScratch>>,

    // Current job descriptor (written by coordinator before releasing worker_gen; read-only during job)
    cur_moe: usize,
    cur_t: usize,
    cur_n_buckets: usize,
    cur_total_pairs: usize,
    cur_chunk1: usize,
    cur_units1: usize,
    cur_total_items1: usize,
    cur_chunk2: usize,
    cur_units2: usize,
    cur_total_items2: usize,
    cur_any_sk: bool,
    cur_hi_z: bool,
    cur_need_phase0: bool,
    cur_need_inter_fb: bool,
    cur_parallel_combine: bool,
    cur_fused_head_buckets: usize,
    cur_p2_combine_fused: bool,
    cur_combine_done: bool,
    cur_z: *const f32,
    cur_idx: *const i32,
    cur_w: *const f32,
    cur_zout: *mut f32,

    // Doorbell ring bindings
    db_in_payload_ptr: *const u32,
    db_in_seq_ptr: *const u64,
    db_out_z_ring_ptr: *mut f32,
    db_out_done_seq_ptr: *mut u64,
    db_slot_words: usize,
    db_ring_slots: usize,
    db_max_spec_batch: usize,
    db_latent: usize,
    db_topk: usize,
}

unsafe impl Send for MutableScratch {}
unsafe impl Sync for MutableScratch {}

struct PoolShared {
    n_moe_layers: usize,
    n_experts: usize,
    topk: usize,
    latent: usize,
    inter: usize,
    clamp_scale: f32,
    hi_precision: bool,
    use_avx512: bool,

    slots: UnsafeCell<Vec<CpuExpertSlot>>,
    prefill_mapped_min_tc: AtomicUsize,
    resident_cnt: u64,
    arena_bytes: usize,
    _arena: Option<ArenaAlloc>,
    _mmaps: Vec<MmapRegion>,
    phys_cores: Vec<usize>,
    pin_enabled: bool,
    n_threads: usize,

    // Synchronization
    mu: Mutex<()>,
    cv_t0: Condvar,
    cv_workers: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,

    sync_gen: AtomicU64,
    worker_gen: AtomicU64,
    wake_gen: AtomicU64,
    arm_head: AtomicU64,
    arm_tail: AtomicU64,
    stop: AtomicBool,
    cancel_arm: AtomicBool,
    auto_done_seq: AtomicU64,
    sleeping_t0: AtomicBool,
    sleeping_workers: AtomicI32,
    workers_remaining: AtomicUsize,
    host_waiting: AtomicBool,

    bar: SpinBarrier,
    ctr0: PadAtomicUsize,
    ctr_fused: PadAtomicUsize,
    ctr1: PadAtomicUsize,
    ctr_inter: PadAtomicUsize,
    ctr2: PadAtomicUsize,
    ctr_comb: PadAtomicUsize,

    arm_ring: UnsafeCell<[ArmedJob; ARM_RING_CAP]>,
    sc: UnsafeCell<MutableScratch>,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

impl PoolShared {
    unsafe fn ensure_capacity(&self, t: usize, need_h_buf: bool, need_hi_act: bool, need_fb_q8: bool) -> bool {
        let sc = &mut *self.sc.get();
        if t > sc.cap_t {
            let new_t = t.max(if sc.cap_t == 0 { 512 } else { sc.cap_t * 2 });
            let new_p = new_t * self.topk;
            if !sc.pair_tok.ensure(new_p)
                || !sc.pair_slot.ensure(new_p)
                || !sc.tok_slot_pair.ensure(new_p)
                || !sc.tok_used.ensure(new_t)
                || !sc.y_buf.ensure(new_p * self.latent)
            {
                return false;
            }
            sc.cap_t = new_t;
        }
        let cur_p = sc.cap_t * self.topk;
        if self.use_avx512 {
            let sb_z = self.latent.div_ceil(256);
            let sb_h = self.inter.div_ceil(256);
            let sb_sz = if need_hi_act {
                core::mem::size_of::<ActSBHi>()
            } else {
                core::mem::size_of::<ActSB>()
            };
            let want_z_bytes = sc.cap_t * sb_z * sb_sz;
            let want_h_bytes = cur_p * sb_h * sb_sz;
            if !sc.z_act_buf.ensure(want_z_bytes) || !sc.h_act_buf.ensure(want_h_bytes) {
                return false;
            }
        }
        if need_h_buf && !sc.h_buf.ensure(cur_p * self.inter) {
            return false;
        }
        if need_fb_q8 {
            let z_blks = sc.cap_t * self.latent.div_ceil(64);
            let h_blks = cur_p * self.inter.div_ceil(64);
            if !sc.z_q0.ensure(z_blks) || !sc.h_q0.ensure(h_blks) {
                return false;
            }
            if need_hi_act && (!sc.z_q1.ensure(z_blks) || !sc.h_q1.ensure(h_blks)) {
                return false;
            }
        }
        true
    }

    #[inline]
    unsafe fn prep_z_token(&self, t: usize) {
        let sc = &*self.sc.get();
        let zp = sc.cur_z.add(t * self.latent);
        if self.use_avx512 {
            let sb_z = self.latent / 256;
            if sc.cur_hi_z {
                crate::k512::prep_act_sb_hi_avx512(
                    zp,
                    (sc.z_act_buf.ptr as *mut ActSBHi).add(t * sb_z),
                    self.latent,
                    false,
                );
            } else {
                crate::k512::prep_act_sb_avx512(
                    zp,
                    (sc.z_act_buf.ptr as *mut ActSB).add(t * sb_z),
                    self.latent,
                    false,
                );
            }
        }
        if sc.cur_need_inter_fb || !self.use_avx512 {
            let z_stride = self.latent / 64;
            let z_slice = std::slice::from_raw_parts(zp, self.latent);
            let q0 = std::slice::from_raw_parts_mut(sc.z_q0.ptr.add(t * z_stride), z_stride);
            if sc.cur_hi_z {
                let q1 = std::slice::from_raw_parts_mut(sc.z_q1.ptr.add(t * z_stride), z_stride);
                crate::scalar::quantize_q8_1_2term(z_slice, q0, q1);
            } else {
                crate::scalar::quantize_q8_1_g64(z_slice, q0);
            }
        }
    }

    unsafe fn run_phase1_unit(&self, tid: usize, bi: usize, r0: usize, r1: usize) {
        let sc = &*self.sc.get();
        let b = sc.buckets[bi];
        let slots = &*self.slots.get();
        let slot = &slots[sc.cur_moe * self.n_experts + b.expert_id];
        let m_e = b.m_e;
        let nrows = r1 - r0;
        let code = slot.code;

        if code == F_MXFP4 {
            let w1_w = slot.body;
            let w1_s = slot.body.add(slot.aux0 as usize);
            if self.use_avx512 {
                crate::k512::phase1_mxfp4_avx512(
                    w1_w,
                    w1_s,
                    r0,
                    nrows,
                    self.latent,
                    sc.cur_z,
                    sc.pair_tok.ptr.add(b.pair_off),
                    b.pair_off,
                    m_e,
                    sc.h_buf.ptr,
                    self.inter,
                    self.clamp_scale,
                );
            } else {
                crate::scalar::phase1_mxfp4_scalar(
                    w1_w,
                    w1_s,
                    r0,
                    nrows,
                    self.latent,
                    sc.cur_z,
                    sc.pair_tok.ptr.add(b.pair_off),
                    b.pair_off,
                    m_e,
                    sc.h_buf.ptr,
                    self.inter,
                    self.clamp_scale,
                );
            }
            return;
        }

        let hi_h = self.hi_precision || code == F_S8_K;
        let sb_b = superblock_bytes(code);
        let row_bytes = (self.latent / 256) * sb_b;

        if self.use_avx512 && code != F_S1_5 {
            crate::k512::phase1_sk_fused_avx512(
                code,
                slot.body.add(r0 * row_bytes),
                r0,
                nrows,
                self.latent,
                sc.z_act_buf.ptr,
                self.latent / 256,
                sc.pair_tok.ptr.add(b.pair_off),
                m_e,
                sc.cur_hi_z,
                sc.h_act_buf.ptr,
                self.inter / 256,
                b.pair_off,
                hi_h,
                slot.fwht,
                self.clamp_scale,
            );
            return;
        }

        // Fallback path (!use_avx512 or F_S1_5)
        let z_stride = self.latent / 64;
        let w1_rows = slot.body.add(r0 * row_bytes);
        let inv_c = 1.0f32 / self.clamp_scale;
        let fb = &mut *sc.fb_scratch[tid].get();
        const MT: usize = 16;
        if fb.xg0.len() < MT * z_stride {
            fb.xg0.resize(MT * z_stride, BlockQ8_1_G64::default());
        }
        if sc.cur_hi_z && fb.xg1.len() < MT * z_stride {
            fb.xg1.resize(MT * z_stride, BlockQ8_1_G64::default());
        }
        let need_out = MT * nrows;
        if fb.tmp_out.len() < need_out {
            fb.tmp_out.resize(need_out, 0.0);
        }
        if sc.cur_hi_z && fb.tmp_out2.len() < need_out {
            fb.tmp_out2.resize(need_out, 0.0);
        }

        let mut t0 = 0usize;
        while t0 < m_e {
            let mt = (m_e - t0).min(MT);
            for t in 0..mt {
                let tok = *sc.pair_tok.ptr.add(b.pair_off + t0 + t) as usize;
                ptr::copy_nonoverlapping(
                    sc.z_q0.ptr.add(tok * z_stride),
                    fb.xg0.as_mut_ptr().add(t * z_stride),
                    z_stride,
                );
                if sc.cur_hi_z {
                    ptr::copy_nonoverlapping(
                        sc.z_q1.ptr.add(tok * z_stride),
                        fb.xg1.as_mut_ptr().add(t * z_stride),
                        z_stride,
                    );
                }
            }
            crate::scalar::gemm_sk_q8_1_raw(
                w1_rows,
                code,
                fb.xg0.as_ptr(),
                fb.tmp_out.as_mut_ptr(),
                nrows,
                self.latent,
                mt,
                self.use_avx512,
            );
            if sc.cur_hi_z {
                crate::scalar::gemm_sk_q8_1_raw(
                    w1_rows,
                    code,
                    fb.xg1.as_ptr(),
                    fb.tmp_out2.as_mut_ptr(),
                    nrows,
                    self.latent,
                    mt,
                    self.use_avx512,
                );
                for i in 0..mt * nrows {
                    fb.tmp_out[i] += fb.tmp_out2[i];
                }
            }
            for t in 0..mt {
                let src = &fb.tmp_out[t * nrows..(t + 1) * nrows];
                let hp = sc.h_buf.ptr.add((b.pair_off + t0 + t) * self.inter + r0);
                for r in 0..nrows {
                    let tv = self.clamp_scale * (src[r] * inv_c).tanh();
                    let rv = if tv > 0.0 { tv } else { 0.0 };
                    *hp.add(r) = rv * rv;
                }
            }
            t0 += mt;
        }
    }

    unsafe fn run_inter_pair(&self, bi: usize, ti: usize) {
        let sc = &*self.sc.get();
        let b = sc.buckets[bi];
        let slots = &*self.slots.get();
        let slot = &slots[sc.cur_moe * self.n_experts + b.expert_id];
        if slot.code == F_MXFP4 {
            return;
        }
        if self.use_avx512 && slot.code != F_S1_5 {
            return;
        }
        let p = b.pair_off + ti;
        let hp = sc.h_buf.ptr.add(p * self.inter);
        if slot.fwht {
            if self.use_avx512 {
                crate::k512::fwht64_f32_avx512(hp, hp, self.inter);
            } else {
                let sl = std::slice::from_raw_parts(hp, self.inter);
                let mut tmp = sl.to_vec();
                crate::scalar::fwht64_f32_scalar(&tmp, std::slice::from_raw_parts_mut(hp, self.inter));
                tmp.clear();
            }
        }
        let h_stride = self.inter / 64;
        let hi_h = self.hi_precision || slot.code == F_S8_K;
        let hp_slice = std::slice::from_raw_parts(hp, self.inter);
        let q0 = std::slice::from_raw_parts_mut(sc.h_q0.ptr.add(p * h_stride), h_stride);
        if hi_h {
            let q1 = std::slice::from_raw_parts_mut(sc.h_q1.ptr.add(p * h_stride), h_stride);
            crate::scalar::quantize_q8_1_2term(hp_slice, q0, q1);
        } else {
            crate::scalar::quantize_q8_1_g64(hp_slice, q0);
        }
    }

    unsafe fn run_phase2_unit(&self, tid: usize, bi: usize, r0: usize, r1: usize) {
        let sc = &*self.sc.get();
        let b = sc.buckets[bi];
        let slots = &*self.slots.get();
        let slot = &slots[sc.cur_moe * self.n_experts + b.expert_id];
        let m_e = b.m_e;
        let nrows = r1 - r0;
        let code = slot.code;

        if code == F_MXFP4 {
            let w2_w = slot.body.add(slot.dn_off as usize);
            let w2_s = slot.body.add(slot.aux1 as usize);
            if self.use_avx512 {
                crate::k512::phase2_mxfp4_avx512(
                    w2_w,
                    w2_s,
                    r0,
                    nrows,
                    self.inter,
                    sc.h_buf.ptr,
                    self.inter,
                    b.pair_off,
                    m_e,
                    sc.y_buf.ptr,
                    self.latent,
                );
            } else {
                crate::scalar::phase2_mxfp4_scalar(
                    w2_w,
                    w2_s,
                    r0,
                    nrows,
                    self.inter,
                    sc.h_buf.ptr,
                    self.inter,
                    b.pair_off,
                    m_e,
                    sc.y_buf.ptr,
                    self.latent,
                );
            }
            return;
        }

        let hi_h = self.hi_precision || code == F_S8_K;
        let sb_b = superblock_bytes(code);
        let row_bytes = (self.inter / 256) * sb_b;

        if self.use_avx512 && code != F_S1_5 {
            crate::k512::phase2_sk_avx512(
                code,
                slot.body.add(slot.dn_off as usize + r0 * row_bytes),
                r0,
                nrows,
                self.inter,
                sc.h_act_buf.ptr,
                self.inter / 256,
                b.pair_off,
                m_e,
                hi_h,
                sc.y_buf.ptr,
                self.latent,
                b.pair_off,
            );
            return;
        }

        let h_stride = self.inter / 64;
        let w2_rows = slot.body.add(slot.dn_off as usize + r0 * row_bytes);
        let fb = &mut *sc.fb_scratch[tid].get();
        const MT: usize = 16;
        let need_out = MT * nrows;
        if fb.tmp_out.len() < need_out {
            fb.tmp_out.resize(need_out, 0.0);
        }
        if hi_h && fb.tmp_out2.len() < need_out {
            fb.tmp_out2.resize(need_out, 0.0);
        }

        let mut t0 = 0usize;
        while t0 < m_e {
            let mt = (m_e - t0).min(MT);
            let p_off = b.pair_off + t0;
            crate::scalar::gemm_sk_q8_1_raw(
                w2_rows,
                code,
                sc.h_q0.ptr.add(p_off * h_stride),
                fb.tmp_out.as_mut_ptr(),
                nrows,
                self.inter,
                mt,
                self.use_avx512,
            );
            if hi_h {
                crate::scalar::gemm_sk_q8_1_raw(
                    w2_rows,
                    code,
                    sc.h_q1.ptr.add(p_off * h_stride),
                    fb.tmp_out2.as_mut_ptr(),
                    nrows,
                    self.inter,
                    mt,
                    self.use_avx512,
                );
                for i in 0..mt * nrows {
                    fb.tmp_out[i] += fb.tmp_out2[i];
                }
            }
            for t in 0..mt {
                ptr::copy_nonoverlapping(
                    fb.tmp_out.as_ptr().add(t * nrows),
                    sc.y_buf.ptr.add((p_off + t) * self.latent + r0),
                    nrows,
                );
            }
            t0 += mt;
        }
    }

    #[inline]
    unsafe fn combine_token_range(&self, t_begin: usize, t_end: usize) {
        let sc = &*self.sc.get();
        if self.use_avx512 {
            crate::k512::combine_weighted_avx512(
                t_begin,
                t_end,
                self.topk,
                self.latent,
                sc.tok_slot_pair.ptr,
                sc.cur_w,
                sc.y_buf.ptr,
                sc.cur_zout,
            );
        } else {
            crate::scalar::combine_weighted_scalar(
                t_begin,
                t_end,
                self.topk,
                self.latent,
                sc.tok_slot_pair.ptr,
                sc.cur_w,
                sc.y_buf.ptr,
                sc.cur_zout,
            );
        }
    }

    #[inline]
    unsafe fn run_fused_p12_bucket(&self, tid: usize, bi: usize) {
        let sc = &*self.sc.get();
        let b = sc.buckets[bi];
        let slots = &*self.slots.get();
        let slot = &slots[sc.cur_moe * self.n_experts + b.expert_id];
        let m_e = b.m_e;
        let code = slot.code;
        let hi_h = self.hi_precision || code == F_S8_K;
        let sb_sz = if hi_h {
            core::mem::size_of::<ActSBHi>()
        } else {
            core::mem::size_of::<ActSB>()
        };
        let need_bytes = m_e * (self.inter / 256) * sb_sz;
        let fb = &mut *sc.fb_scratch[tid].get();
        assert!(
            fb.h_act_local.ensure(need_bytes),
            "Failed to grow thread-local h_act_local"
        );
        crate::k512::phase1_sk_fused_avx512(
            code,
            slot.body,
            0,
            self.inter,
            self.latent,
            sc.z_act_buf.ptr,
            self.latent / 256,
            sc.pair_tok.ptr.add(b.pair_off),
            m_e,
            sc.cur_hi_z,
            fb.h_act_local.ptr,
            self.inter / 256,
            0,
            hi_h,
            slot.fwht,
            self.clamp_scale,
        );
        crate::k512::phase2_sk_avx512(
            code,
            slot.body.add(slot.dn_off as usize),
            0,
            self.latent,
            self.inter,
            fb.h_act_local.ptr,
            self.inter / 256,
            0,
            m_e,
            hi_h,
            sc.y_buf.ptr,
            self.latent,
            b.pair_off,
        );
    }

    #[inline]
    unsafe fn run_p2_combine_unit(&self, r0: usize, r1: usize) {
        let sc = &*self.sc.get();
        let nrows = r1 - r0;
        let tc = sc.cur_t;
        let mut z_acc = [[0.0f32; 32]; 32];
        let mut y_tmp = [0.0f32; 32 * 32];
        debug_assert!(tc <= 32 && nrows <= 32);
        let n_buckets = sc.cur_n_buckets;
        let h_sb_stride = self.inter / 256;
        let slots = &*self.slots.get();

        for bi in 0..n_buckets {
            let b = sc.buckets[bi];
            debug_assert!(b.m_e <= 32);
            let slot = &slots[sc.cur_moe * self.n_experts + b.expert_id];
            let code = slot.code;
            let hi_h = self.hi_precision || code == F_S8_K;
            let row_bytes = h_sb_stride * superblock_bytes(code);
            crate::k512::phase2_sk_avx512(
                code,
                slot.body.add(slot.dn_off as usize + r0 * row_bytes),
                0,
                nrows,
                self.inter,
                sc.h_act_buf.ptr,
                h_sb_stride,
                b.pair_off,
                b.m_e,
                hi_h,
                y_tmp.as_mut_ptr(),
                32,
                0,
            );
            for ti in 0..b.m_e {
                let p = b.pair_off + ti;
                let t = *sc.pair_tok.ptr.add(p) as usize;
                let s = *sc.pair_slot.ptr.add(p) as usize;
                let wt = *sc.cur_w.add(t * self.topk + s);
                let yp = y_tmp.as_ptr().add(ti * 32);
                let za = z_acc[t].as_mut_ptr();
                for r in 0..nrows {
                    *za.add(r) += wt * *yp.add(r);
                }
            }
        }

        for t in 0..tc {
            ptr::copy_nonoverlapping(
                z_acc[t].as_ptr(),
                sc.cur_zout.add(t * self.latent + r0),
                nrows,
            );
        }
    }

    #[inline]
    unsafe fn run_parallel_combine(&self, cur_t: usize) {
        let step = if cur_t >= 64 { 8 } else { 1 };
        loop {
            let t0 = self.ctr_comb.0.fetch_add(step, Ordering::Relaxed);
            if t0 >= cur_t {
                break;
            }
            let t1 = (t0 + step).min(cur_t);
            self.combine_token_range(t0, t1);
        }
    }

    unsafe fn run_job_phases(&self, tid: usize, sense: &mut i32) {
        let sc = &*self.sc.get();
        if sc.cur_need_phase0 {
            let step = if sc.cur_t >= 64 { 8 } else { 1 };
            loop {
                let t0 = self.ctr0.0.fetch_add(step, Ordering::Relaxed);
                if t0 >= sc.cur_t {
                    break;
                }
                let t1 = (t0 + step).min(sc.cur_t);
                for t in t0..t1 {
                    if *sc.tok_used.ptr.add(t) != 0 {
                        self.prep_z_token(t);
                    }
                }
            }
            self.bar.wait(sense);
        }

        let head_nb = sc.cur_fused_head_buckets;
        if head_nb > 0 {
            loop {
                let bi = self.ctr_fused.0.fetch_add(1, Ordering::Relaxed);
                if bi >= head_nb {
                    break;
                }
                self.run_fused_p12_bucket(tid, bi);
            }
        }

        let tot1 = sc.cur_total_items1;
        let tot2 = sc.cur_total_items2;
        if head_nb > 0 && tot1 == 0 && tot2 == 0 && !sc.cur_need_inter_fb {
            if sc.cur_parallel_combine {
                self.bar.wait(sense);
                self.run_parallel_combine(sc.cur_t);
            }
            return;
        }
        loop {
            let idx = self.ctr1.0.fetch_add(1, Ordering::Relaxed);
            if idx >= tot1 {
                break;
            }
            let bi = head_nb + idx / sc.cur_units1;
            let u1 = idx % sc.cur_units1;
            let r0 = u1 * sc.cur_chunk1;
            let r1 = (r0 + sc.cur_chunk1).min(self.inter);
            self.run_phase1_unit(tid, bi, r0, r1);
        }
        self.bar.wait(sense);

        if sc.cur_need_inter_fb {
            let tot_p = sc.cur_total_pairs;
            loop {
                let idx = self.ctr_inter.0.fetch_add(1, Ordering::Relaxed);
                if idx >= tot_p {
                    break;
                }
                let mut bi = 0usize;
                while bi + 1 < sc.cur_n_buckets
                    && sc.buckets[bi].pair_off + sc.buckets[bi].m_e <= idx
                {
                    bi += 1;
                }
                let ti = idx - sc.buckets[bi].pair_off;
                self.run_inter_pair(bi, ti);
            }
            self.bar.wait(sense);
        }

        if sc.cur_p2_combine_fused {
            let chunk2 = sc.cur_chunk2;
            loop {
                let u2 = self.ctr2.0.fetch_add(1, Ordering::Relaxed);
                if u2 >= tot2 {
                    break;
                }
                let r0 = u2 * chunk2;
                let r1 = (r0 + chunk2).min(self.latent);
                self.run_p2_combine_unit(r0, r1);
            }
            return;
        }
        loop {
            let idx = self.ctr2.0.fetch_add(1, Ordering::Relaxed);
            if idx >= tot2 {
                break;
            }
            let bi = head_nb + idx / sc.cur_units2;
            let u2 = idx % sc.cur_units2;
            let r0 = u2 * sc.cur_chunk2;
            let r1 = (r0 + sc.cur_chunk2).min(self.latent);
            self.run_phase2_unit(tid, bi, r0, r1);
        }

        if sc.cur_parallel_combine {
            self.bar.wait(sense);
            self.run_parallel_combine(sc.cur_t);
        }
    }

    /// Build deterministic active-expert buckets and scratch plan. Returns `total_pairs`.
    unsafe fn prepare_job(
        &self,
        moe_idx: usize,
        tc: usize,
        z_rot: *const f32,
        topk_idx: *const i32,
        topk_w: *const f32,
        z_out: *mut f32,
    ) -> usize {
        let sc = &mut *self.sc.get();
        sc.cur_moe = moe_idx;
        sc.cur_t = tc;
        sc.cur_z = z_rot;
        sc.cur_idx = topk_idx;
        sc.cur_w = topk_w;
        sc.cur_zout = z_out;

        let base_slot = moe_idx * self.n_experts;
        let slots = &*self.slots.get();
        let min_tc = self.prefill_mapped_min_tc.load(Ordering::Acquire);
        let skip_mapped = min_tc > 0 && tc >= min_tc;

        // Ultra-fast single-token decode path (Tc == 1): topk experts are unique,
        // so zero exp_cnt clear and zero second pass are needed!
        if tc == 1 {
            let mut n_buckets = 0usize;
            let mut any_sk = false;
            let mut any_s8 = false;
            let mut any_mxfp4 = false;
            let mut any_s15 = false;

            // Ensure capacity for Tc=1 (normally pre-allocated to 512 at init)
            for s in 0..self.topk {
                let e = *topk_idx.add(s);
                if e < 0 || (e as usize) >= self.n_experts {
                    continue;
                }
                let slot = &slots[base_slot + e as usize];
                if !slot.resident || (skip_mapped && slot.prefill_gpu_mapped) {
                    continue;
                }
                n_buckets += 1;
                if slot.code == F_MXFP4 {
                    any_mxfp4 = true;
                } else {
                    any_sk = true;
                    if slot.code == F_S8_K {
                        any_s8 = true;
                    } else if slot.code == F_S1_5 {
                        any_s15 = true;
                    }
                }
            }
            if n_buckets == 0 {
                return 0;
            }
            let need_hbuf = any_mxfp4 || !self.use_avx512 || any_s15;
            let hi_z = self.hi_precision || any_s8;
            let need_fb_q8 = any_sk && (!self.use_avx512 || any_s15);
            if sc.cap_t < 1 || need_hbuf || hi_z || need_fb_q8 {
                assert!(
                    self.ensure_capacity(1, need_hbuf, hi_z, need_fb_q8),
                    "Failed to grow CPU expert scratch buffers for T=1"
                );
            }

            let mut bi = 0usize;
            for s in 0..self.topk {
                let e = *topk_idx.add(s);
                if e < 0 || (e as usize) >= self.n_experts {
                    *sc.tok_slot_pair.ptr.add(s) = -1;
                    continue;
                }
                let eu = e as usize;
                let slot = &slots[base_slot + eu];
                if !slot.resident || (skip_mapped && slot.prefill_gpu_mapped) {
                    *sc.tok_slot_pair.ptr.add(s) = -1;
                    continue;
                }
                sc.buckets[bi] = ActiveExpBucket {
                    expert_id: eu,
                    pair_off: bi,
                    m_e: 1,
                    cursor: bi + 1,
                };
                *sc.pair_tok.ptr.add(bi) = 0;
                *sc.pair_slot.ptr.add(bi) = s as i32;
                *sc.tok_slot_pair.ptr.add(s) = bi as i32;
                bi += 1;
            }
            *sc.tok_used.ptr = 1;

            let mut chunk1 = 64usize;
            if self.inter >= 256 && n_buckets * (self.inter / 256) >= 4 * self.n_threads {
                chunk1 = 256;
            } else if self.inter >= 128 && n_buckets * (self.inter / 128) >= 4 * self.n_threads {
                chunk1 = 128;
            } else if self.inter < 64 {
                chunk1 = self.inter;
            }
            let units1 = self.inter.div_ceil(chunk1);

            let p2_combine_fused = self.use_avx512
                && self.n_threads > 1
                && !any_mxfp4
                && !any_s15
                && !need_fb_q8
                && n_buckets <= 28
                && self.latent >= 64
                && (self.latent & 15) == 0;
            let chunk2 = if p2_combine_fused {
                if (self.latent & 31) == 0 && (self.latent / 32) >= 3 * self.n_threads {
                    32
                } else {
                    16
                }
            } else {
                let mut c2 = 64usize;
                if self.latent < 64 {
                    c2 = self.latent;
                } else if n_buckets * (self.latent / 64) < 3 * self.n_threads {
                    if self.latent % 32 == 0 && n_buckets * (self.latent / 32) >= 2 * self.n_threads {
                        c2 = 32;
                    } else if self.latent % 16 == 0 {
                        c2 = 16;
                    }
                }
                c2
            };
            let units2 = self.latent.div_ceil(chunk2);

            sc.cur_n_buckets = n_buckets;
            sc.cur_total_pairs = n_buckets;
            sc.cur_chunk1 = chunk1;
            sc.cur_units1 = units1;
            sc.cur_total_items1 = n_buckets * units1;
            sc.cur_chunk2 = chunk2;
            sc.cur_units2 = units2;
            sc.cur_total_items2 = if p2_combine_fused { units2 } else { n_buckets * units2 };
            sc.cur_any_sk = any_sk;
            sc.cur_hi_z = hi_z;
            sc.cur_need_phase0 = false;
            sc.cur_need_inter_fb = need_fb_q8;
            sc.cur_parallel_combine = false;
            sc.cur_fused_head_buckets = 0;
            sc.cur_p2_combine_fused = p2_combine_fused;
            sc.cur_combine_done = p2_combine_fused;
            return n_buckets;
        }

        // General path (Tc >= 2) with sparse active_experts tracking (avoids clearing all 512 counters!)
        sc.active_experts.clear();
        let mut total_pairs = 0usize;
        let mut any_sk = false;
        let mut any_s8 = false;
        let mut any_mxfp4 = false;
        let mut any_s15 = false;

        for t in 0..tc {
            for s in 0..self.topk {
                let ts = t * self.topk + s;
                let e = *topk_idx.add(ts);
                if e < 0 || (e as usize) >= self.n_experts {
                    continue;
                }
                let eu = e as usize;
                let slot = &slots[base_slot + eu];
                if !slot.resident || (skip_mapped && slot.prefill_gpu_mapped) {
                    continue;
                }
                let prev = sc.exp_cnt[eu];
                if prev == 0 {
                    sc.active_experts.push(eu);
                }
                sc.exp_cnt[eu] = prev + 1;
                total_pairs += 1;
                if slot.code == F_MXFP4 {
                    any_mxfp4 = true;
                } else {
                    any_sk = true;
                    if slot.code == F_S8_K {
                        any_s8 = true;
                    } else if slot.code == F_S1_5 {
                        any_s15 = true;
                    }
                }
            }
        }

        if total_pairs == 0 {
            return 0;
        }

        let need_hbuf = any_mxfp4 || !self.use_avx512 || any_s15;
        let hi_z = self.hi_precision || any_s8;
        let need_fb_q8 = any_sk && (!self.use_avx512 || any_s15);
        assert!(
            self.ensure_capacity(tc, need_hbuf, hi_z, need_fb_q8),
            "Failed to grow CPU expert scratch buffers for T={}",
            tc
        );

        let n_buckets = sc.active_experts.len();
        let mut pair_cursor = 0usize;
        let mut max_m_e = 0usize;
        for (bi, &e) in sc.active_experts.iter().enumerate() {
            let cnt = sc.exp_cnt[e] as usize;
            sc.exp_cnt[e] = 0; // sparse reset right here!
            sc.exp_to_bucket[e] = bi as isize;
            if cnt > max_m_e {
                max_m_e = cnt;
            }
            sc.buckets[bi] = ActiveExpBucket {
                expert_id: e,
                pair_off: pair_cursor,
                m_e: cnt,
                cursor: pair_cursor,
            };
            pair_cursor += cnt;
        }

        for t in 0..tc {
            let mut t_used = false;
            for s in 0..self.topk {
                let ts = t * self.topk + s;
                let e = *topk_idx.add(ts);
                if e < 0 || (e as usize) >= self.n_experts {
                    *sc.tok_slot_pair.ptr.add(ts) = -1;
                    continue;
                }
                let slot = &slots[base_slot + e as usize];
                if !slot.resident || (skip_mapped && slot.prefill_gpu_mapped) {
                    *sc.tok_slot_pair.ptr.add(ts) = -1;
                    continue;
                }
                t_used = true;
                let bi = sc.exp_to_bucket[e as usize] as usize;
                let p = sc.buckets[bi].cursor;
                sc.buckets[bi].cursor += 1;
                *sc.pair_tok.ptr.add(p) = t as i32;
                *sc.pair_slot.ptr.add(p) = s as i32;
                *sc.tok_slot_pair.ptr.add(ts) = p as i32;
            }
            *sc.tok_used.ptr.add(t) = if t_used { 1 } else { 0 };
        }

        // Fuse Phase 1 -> L2-resident h_act_local -> Phase 2 when enough balanced experts exist,
        // avoiding the intermediate SpinBarrier and DRAM round-trip for h_act_buf.
        let fused_ok = self.use_avx512
            && self.n_threads > 1
            && !any_mxfp4
            && !any_s15
            && !need_fb_q8
            && (self.inter & 255) == 0
            && self.inter > 0
            && (n_buckets >= 2 * self.n_threads
                || (max_m_e <= 4 && n_buckets >= self.n_threads + (self.n_threads >> 1)))
            && (16 + max_m_e) * self.n_threads <= 16 * n_buckets + total_pairs + 16 + max_m_e;
        let fused_head_buckets = if fused_ok { n_buckets } else { 0 };
        let tail_nb = n_buckets - fused_head_buckets;
        if !need_fb_q8 && n_buckets > 1 && max_m_e > 1 {
            sc.buckets[..n_buckets].sort_unstable_by(|a, b| b.m_e.cmp(&a.m_e));
        }

        let mut chunk1 = 64usize;
        if self.inter >= 512 && tail_nb * (self.inter / 512) >= 4 * self.n_threads {
            chunk1 = 512;
        } else if self.inter >= 256 && tail_nb * (self.inter / 256) >= 2 * self.n_threads {
            chunk1 = 256;
        } else if self.inter >= 128 && tail_nb * (self.inter / 128) >= 4 * self.n_threads {
            chunk1 = 128;
        } else if self.inter < 64 {
            chunk1 = self.inter;
        }
        let units1 = self.inter.div_ceil(chunk1);

        let p2_combine_fused = fused_head_buckets == 0
            && tc <= 32
            && max_m_e <= 32
            && n_buckets <= 40
            && self.use_avx512
            && self.n_threads > 1
            && !any_mxfp4
            && !any_s15
            && !need_fb_q8
            && self.latent >= 64
            && (self.latent & 15) == 0;

        let chunk2 = if p2_combine_fused {
            if (self.latent & 31) == 0 && (self.latent / 32) >= 3 * self.n_threads {
                32
            } else {
                16
            }
        } else {
            let mut c2 = 64usize;
            if self.latent >= 256
                && self.latent % 256 == 0
                && tail_nb * (self.latent / 256) >= 4 * self.n_threads
            {
                c2 = 256;
            } else if self.latent >= 128
                && self.latent % 128 == 0
                && tail_nb * (self.latent / 128) >= 4 * self.n_threads
            {
                c2 = 128;
            } else if self.latent < 64 {
                c2 = self.latent;
            } else if tail_nb * (self.latent / 64) < 3 * self.n_threads {
                if self.latent % 32 == 0 && tail_nb * (self.latent / 32) >= 2 * self.n_threads {
                    c2 = 32;
                } else if self.latent % 16 == 0 {
                    c2 = 16;
                }
            }
            c2
        };
        let units2 = self.latent.div_ceil(chunk2);

        sc.cur_n_buckets = n_buckets;
        sc.cur_total_pairs = total_pairs;
        sc.cur_chunk1 = chunk1;
        sc.cur_units1 = units1;
        sc.cur_total_items1 = tail_nb * units1;
        sc.cur_chunk2 = chunk2;
        sc.cur_units2 = units2;
        sc.cur_total_items2 = if p2_combine_fused { units2 } else { tail_nb * units2 };
        sc.cur_any_sk = any_sk;
        sc.cur_hi_z = hi_z;
        // Skip Barrier 0 for Tc <= 16 decode/spec-verify by quantizing up to 16 active tokens directly on tid=0.
        // For Tc <= 32 && max_m_e <= 32 && n_buckets <= 40 (when unfused), p2_combine_fused writes z_out in Phase 2 (skipping Barrier 2).
        sc.cur_need_phase0 = any_sk && tc > 16;
        sc.cur_need_inter_fb = need_fb_q8;
        sc.cur_parallel_combine =
            !p2_combine_fused && self.n_threads > 1 && (tc > 8 || (tc > 4 && total_pairs > 48));
        sc.cur_fused_head_buckets = fused_head_buckets;
        sc.cur_p2_combine_fused = p2_combine_fused;
        sc.cur_combine_done = p2_combine_fused;

        total_pairs
    }

    #[inline]
    fn reset_ctrs(&self) {
        self.ctr0.0.store(0, Ordering::Relaxed);
        self.ctr_fused.0.store(0, Ordering::Relaxed);
        self.ctr1.0.store(0, Ordering::Relaxed);
        self.ctr_inter.0.store(0, Ordering::Relaxed);
        self.ctr2.0.store(0, Ordering::Relaxed);
        self.ctr_comb.0.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn notify_done_if_waiting(&self) {
        if self.host_waiting.load(Ordering::SeqCst) {
            let _g = self.done_mu.lock().unwrap();
            self.done_cv.notify_all();
        }
    }
}

fn master_worker_loop(shared: Arc<PoolShared>) {
    if shared.pin_enabled {
        unsafe {
            sys::pin_pthread_to_cpu(sys::pthread_self(), shared.phys_cores[0]);
        }
    }
    let mut seen_sync = 0u64;
    let mut arm_head_local = 0u64;
    let mut sense = 0i32;

    loop {
        let t_spin0 = Instant::now();
        let mut spin_iters = 0u32;
        enum WakeKind {
            Sync(u64),
            Arm,
            Stop,
        }
        let kind: WakeKind;
        loop {
            if shared.stop.load(Ordering::Acquire) {
                kind = WakeKind::Stop;
                break;
            }
            if arm_head_local < shared.arm_tail.load(Ordering::Acquire) {
                kind = WakeKind::Arm;
                break;
            }
            let sg = shared.sync_gen.load(Ordering::Acquire);
            if sg != seen_sync {
                kind = WakeKind::Sync(sg);
                break;
            }
            core::hint::spin_loop();
            spin_iters = spin_iters.wrapping_add(1);
            if (spin_iters & 1023) == 0 && t_spin0.elapsed() >= Duration::from_millis(8) {
                let mut g = shared.mu.lock().unwrap();
                shared.sleeping_t0.store(true, Ordering::SeqCst);
                while !shared.stop.load(Ordering::SeqCst)
                    && shared.sync_gen.load(Ordering::SeqCst) == seen_sync
                    && arm_head_local == shared.arm_tail.load(Ordering::SeqCst)
                {
                    g = shared.cv_t0.wait(g).unwrap();
                }
                shared.sleeping_t0.store(false, Ordering::Relaxed);
                if shared.stop.load(Ordering::Acquire) {
                    return;
                }
                if arm_head_local < shared.arm_tail.load(Ordering::Acquire) {
                    kind = WakeKind::Arm;
                    break;
                }
                let sg = shared.sync_gen.load(Ordering::Acquire);
                if sg != seen_sync {
                    kind = WakeKind::Sync(sg);
                    break;
                }
            }
        }

        match kind {
            WakeKind::Stop => return,
            WakeKind::Sync(sg) => {
                seen_sync = sg;
                unsafe {
                    shared.run_job_phases(0, &mut sense);
                    while shared.workers_remaining.load(Ordering::Acquire) > 1 {
                        core::hint::spin_loop();
                    }
                    let sc = &*shared.sc.get();
                    if !sc.cur_parallel_combine && !sc.cur_combine_done {
                        shared.combine_token_range(0, sc.cur_t);
                    }
                }
                shared.workers_remaining.store(0, Ordering::SeqCst);
                shared.notify_done_if_waiting();
            }
            WakeKind::Arm => {
                // Drain queued autonomous layers back-to-back without going idle between layers
                while arm_head_local < shared.arm_tail.load(Ordering::Acquire) {
                    if shared.stop.load(Ordering::Acquire) {
                        return;
                    }
                    unsafe {
                        let job = (*shared.arm_ring.get())[(arm_head_local as usize) & ARM_RING_MASK];
                        let moe_idx = job.moe_idx;
                        let tc = job.tc;
                        let expected_seq = job.seq;

                        let sc = &*shared.sc.get();
                        let in_seq_ptr = sc.db_in_seq_ptr;
                        let out_done_seq_ptr = sc.db_out_done_seq_ptr;
                        let in_payload_ptr = sc.db_in_payload_ptr;
                        let out_z_ring_ptr = sc.db_out_z_ring_ptr;
                        let slot_words = sc.db_slot_words;
                        let ring_slots = sc.db_ring_slots;
                        let max_spec_batch = sc.db_max_spec_batch;

                        if tc == 0 || in_seq_ptr.is_null() || out_done_seq_ptr.is_null() {
                            if !out_done_seq_ptr.is_null() {
                                (&*(out_done_seq_ptr as *const AtomicU64))
                                    .store(expected_seq, Ordering::Release);
                            }
                            shared.auto_done_seq.store(expected_seq, Ordering::Release);
                            arm_head_local += 1;
                            shared.arm_head.store(arm_head_local, Ordering::Release);
                            shared.notify_done_if_waiting();
                            continue;
                        }

                        let in_seq_atomic = &*(in_seq_ptr as *const AtomicU64);
                        let mut cancelled = false;
                        loop {
                            if shared.cancel_arm.load(Ordering::Acquire) || shared.stop.load(Ordering::Acquire) {
                                cancelled = true;
                                break;
                            }
                            if in_seq_atomic.load(Ordering::Acquire) >= expected_seq {
                                break;
                            }
                            core::hint::spin_loop();
                        }

                        if cancelled {
                            arm_head_local = shared.arm_tail.load(Ordering::Acquire);
                            shared.arm_head.store(arm_head_local, Ordering::Release);
                            shared.notify_done_if_waiting();
                            break;
                        }

                        let slot = (expected_seq as usize) & (ring_slots - 1);
                        let z_out = out_z_ring_ptr.add(slot * max_spec_batch * shared.latent);

                        if shared.resident_cnt == 0 {
                            ptr::write_bytes(z_out, 0, tc * shared.latent);
                        } else {
                            let pkt = in_payload_ptr.add(slot * slot_words);
                            let n_pairs = tc * shared.topk;
                            let h_idx = pkt as *const i32;
                            let h_w = pkt.add(n_pairs) as *const f32;
                            let h_z = pkt.add(2 * n_pairs) as *const f32;

                            let total_pairs = shared.prepare_job(moe_idx, tc, h_z, h_idx, h_w, z_out);
                            if total_pairs == 0 {
                                ptr::write_bytes(z_out, 0, tc * shared.latent);
                            } else {
                                let sc_ref = &*shared.sc.get();
                                if sc_ref.cur_any_sk && !sc_ref.cur_need_phase0 {
                                    for t in 0..tc {
                                        if *sc_ref.tok_used.ptr.add(t) != 0 {
                                            shared.prep_z_token(t);
                                        }
                                    }
                                }
                                shared.reset_ctrs();
                                shared.workers_remaining.store(shared.n_threads, Ordering::Relaxed);
                                if shared.n_threads > 1 {
                                    shared.worker_gen.fetch_add(1, Ordering::SeqCst);
                                    if shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
                                        let _g = shared.mu.lock().unwrap();
                                        shared.cv_workers.notify_all();
                                    }
                                }
                                shared.run_job_phases(0, &mut sense);
                                while shared.workers_remaining.load(Ordering::Acquire) > 1 {
                                    core::hint::spin_loop();
                                }
                                if !sc_ref.cur_parallel_combine && !sc_ref.cur_combine_done {
                                    shared.combine_token_range(0, tc);
                                }
                            }
                        }

                        #[cfg(target_arch = "x86_64")]
                        core::arch::x86_64::_mm_sfence();
                        (&*(out_done_seq_ptr as *const AtomicU64)).store(expected_seq, Ordering::Release);
                        shared.auto_done_seq.store(expected_seq, Ordering::Release);
                        shared.workers_remaining.store(0, Ordering::Release);
                        arm_head_local += 1;
                        shared.arm_head.store(arm_head_local, Ordering::Release);
                        shared.notify_done_if_waiting();
                    }
                }
            }
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>, tid: usize) {
    if shared.pin_enabled {
        unsafe {
            sys::pin_pthread_to_cpu(sys::pthread_self(), shared.phys_cores[tid]);
        }
    }
    let mut seen_gen = 0u64;
    let mut seen_wake = 0u64;
    let mut sense = 0i32;

    loop {
        let t_spin0 = Instant::now();
        let mut spin_iters = 0u32;
        let mut got = false;
        loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let g = shared.worker_gen.load(Ordering::Acquire);
            if g != seen_gen {
                seen_gen = g;
                got = true;
                break;
            }
            let wg = shared.wake_gen.load(Ordering::Relaxed);
            if wg != seen_wake {
                seen_wake = wg;
            }
            core::hint::spin_loop();
            spin_iters = spin_iters.wrapping_add(1);
            if (spin_iters & 1023) == 0 {
                let arm_pending =
                    shared.arm_head.load(Ordering::Relaxed) != shared.arm_tail.load(Ordering::Relaxed);
                let limit_ms = if arm_pending { 25 } else { 8 };
                if t_spin0.elapsed() >= Duration::from_millis(limit_ms) {
                    break;
                }
            }
        }

        if !got {
            let mut g = shared.mu.lock().unwrap();
            shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            while !shared.stop.load(Ordering::SeqCst)
                && shared.worker_gen.load(Ordering::SeqCst) == seen_gen
                && shared.wake_gen.load(Ordering::SeqCst) == seen_wake
            {
                g = shared.cv_workers.wait(g).unwrap();
            }
            shared.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            seen_wake = shared.wake_gen.load(Ordering::Acquire);
            let wg = shared.worker_gen.load(Ordering::Acquire);
            if wg == seen_gen {
                continue;
            }
            seen_gen = wg;
        }

        if shared.stop.load(Ordering::Acquire) {
            return;
        }
        unsafe {
            shared.run_job_phases(tid, &mut sense);
        }
        shared.workers_remaining.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Multi-threaded Zen 5 AVX-512 VNNI/VBMI CPU MoE expert pool supporting both
/// synchronous batch evaluation and autonomous zero-copy PCIe mapped doorbell execution.
pub struct CpuExpertPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for CpuExpertPool {
    fn drop(&mut self) {
        self.disarm_autonomous();
        {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.stop.store(true, Ordering::SeqCst);
        }
        self.shared.cv_t0.notify_all();
        self.shared.cv_workers.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl CpuExpertPool {
    pub fn probe_physical_cores() -> &'static [usize] {
        sys::probe_physical_cores()
    }

    pub fn default_threads() -> usize {
        if let Ok(env) = std::env::var("NEMO_CPU_THREADS") {
            if let Ok(v) = env.trim().parse::<usize>() {
                if v > 0 {
                    return v;
                }
            }
        }
        let cores = sys::probe_physical_cores();
        let mut phys = if !cores.is_empty() {
            cores.len()
        } else {
            let hc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16);
            if hc > 1 { hc / 2 } else { 16 }
        };
        if let Some(cg) = sys::cgroup_cpu_limit() {
            let cg_cores = (cg.floor() as usize).max(1);
            if cg_cores < phys {
                phys = cg_cores;
            }
        }
        // On >= 16-core hosts, leave 1 physical core unpinned for HIP submission, KFD driver
        // threads, and OS scheduling while running 15 physical cores in SpinBarrier workers.
        // Override via NEMO_CPU_THREADS.
        if phys >= 16 {
            phys -= 1;
        }
        phys.max(1)
    }

    pub fn init_single(src: &CpuExpertSourceMeta<'_>, cfg: CpuExpertPoolConfig) -> Result<Self, String> {
        Self::init_multi(core::slice::from_ref(src), cfg)
    }

    pub fn init_multi(
        sources: &[CpuExpertSourceMeta<'_>],
        cfg: CpuExpertPoolConfig,
    ) -> Result<Self, String> {
        if cfg.n_experts_per_layer == 0 {
            return Err("n_experts_per_layer must be > 0".to_string());
        }
        let mut total_moe_layers = 0usize;
        for s in sources {
            total_moe_layers += s.n_moe_layers;
        }
        let n_experts = cfg.n_experts_per_layer;
        let total_slots = total_moe_layers * n_experts;
        let mut slots = vec![CpuExpertSlot::default(); total_slots];

        let mut cpu_bytes = 0usize;
        let mut resident_cnt = 0u64;
        let mut init_any_mxfp4 = false;
        let mut init_any_s8 = false;
        let mut init_any_s15 = false;

        for src in sources {
            let need_entries = src.n_moe_layers * n_experts;
            if src.directory.len() < need_entries {
                return Err(format!(
                    "Section 3 expert directory smaller than n_moe_layers * n_experts ({} < {}) in {}",
                    src.directory.len(),
                    need_entries,
                    src.strata_path
                ));
            }
            if src.gpu_resident.len() < need_entries {
                return Err(format!(
                    "gpu_resident mask smaller than n_moe_layers * n_experts ({} < {}) in {}",
                    src.gpu_resident.len(),
                    need_entries,
                    src.strata_path
                ));
            }
            for m in 0..src.n_moe_layers {
                for e in 0..n_experts {
                    let idx = m * n_experts + e;
                    if src.gpu_resident[idx] != 0 {
                        continue;
                    }
                    let ent = &src.directory[idx];
                    cpu_bytes += align_up_64(ent.body_bytes as usize);
                    resident_cnt += 1;
                    let code = ent.gu_code_id as i32;
                    if code == F_MXFP4 {
                        init_any_mxfp4 = true;
                    } else if code == F_S8_K {
                        init_any_s8 = true;
                    } else if code == F_S1_5 {
                        init_any_s15 = true;
                    }
                }
            }
        }

        let (mem_total_bytes, mem_avail_bytes) = sys::read_meminfo_bytes();
        let mut use_mmap = cfg.use_mmap;
        if !use_mmap && cpu_bytes > 0 && mem_avail_bytes > 0 && (cpu_bytes as u64) + (2u64 << 30) > mem_avail_bytes {
            eprintln!(
                "[nemochonk-rs] MemAvailable={:.2} GiB < CPU arena {:.2} GiB + 2 GiB headroom; falling back to mmap",
                (mem_avail_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                (cpu_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            use_mmap = true;
        }

        let mut arena: Option<ArenaAlloc> = None;
        let mut arena_bytes = 0usize;
        let mut mmaps: Vec<MmapRegion> = Vec::new();

        if use_mmap && cpu_bytes > 0 {
            let mut global_m = 0usize;
            for src in sources {
                let file = File::open(src.strata_path)
                    .map_err(|e| format!("Failed to open .strata for mmap {}: {}", src.strata_path, e))?;
                let file_len = file
                    .metadata()
                    .map_err(|e| format!("Failed to stat {}: {}", src.strata_path, e))?
                    .len() as usize;
                if file_len == 0 {
                    return Err(format!("Empty .strata file {}", src.strata_path));
                }
                let mp = unsafe {
                    sys::mmap(ptr::null_mut(), file_len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0)
                };
                if mp == MAP_FAILED {
                    return Err(format!("mmap failed on {}", src.strata_path));
                }
                let base = mp as *mut u8;
                let sec4_off = src.sec4_file_offset as usize;
                let sec4_len = (src.sec4_byte_length as usize).min(file_len.saturating_sub(sec4_off));
                if sec4_len > 0 {
                    unsafe {
                        let _ = sys::madvise(base.add(sec4_off) as *mut c_void, sec4_len, MADV_RANDOM);
                    }
                }
                mmaps.push(MmapRegion { _file: file, base, len: file_len });

                for m in 0..src.n_moe_layers {
                    for e in 0..n_experts {
                        let local_idx = m * n_experts + e;
                        if src.gpu_resident[local_idx] != 0 {
                            continue;
                        }
                        let ent = &src.directory[local_idx];
                        let body_abs = (src.sec4_file_offset as usize)
                            .checked_add(ent.body_offset as usize)
                            .ok_or_else(|| "Expert body offset overflow".to_string())?;
                        let body_end = body_abs
                            .checked_add(ent.body_bytes as usize)
                            .ok_or_else(|| "Expert body size overflow".to_string())?;
                        if body_end > file_len {
                            return Err(format!(
                                "Expert body extends past EOF in {} ({} > {})",
                                src.strata_path, body_end, file_len
                            ));
                        }
                        let global_idx = global_m * n_experts + e;
                        slots[global_idx] = CpuExpertSlot {
                            body: unsafe { base.add(body_abs) },
                            dn_off: ent.dn_offset,
                            aux0: ent.aux_offsets[0],
                            aux1: ent.aux_offsets[1],
                            body_bytes: ent.body_bytes,
                            code: ent.gu_code_id as i32,
                            fwht: src.expert_fwht && (ent.gu_code_id as i32) != F_MXFP4,
                            resident: true,
                            prefill_gpu_mapped: false,
                        };
                    }
                    global_m += 1;
                }
            }
        } else if cpu_bytes > 0 {
            let ptr = sys::alloc_aligned(cpu_bytes, 2usize << 20)
                .or_else(|| sys::alloc_aligned(cpu_bytes, 4096))
                .ok_or_else(|| format!("Failed to allocate CPU expert arena ({} MB)", cpu_bytes >> 20))?;
            unsafe {
                let _ = sys::madvise(ptr as *mut c_void, cpu_bytes, MADV_HUGEPAGE);
            }
            arena_bytes = cpu_bytes;
            arena = Some(ArenaAlloc { ptr, bytes: cpu_bytes });

            let drop_file_cache =
                mem_total_bytes > 0 && (cpu_bytes as u64) * 2 + (12u64 << 30) > mem_total_bytes;
            let mut since_drop = 0usize;
            let mut off = 0usize;
            let mut global_m = 0usize;

            for src in sources {
                let file = File::open(src.strata_path)
                    .map_err(|e| format!("Failed to open .strata for CPU expert pread {}: {}", src.strata_path, e))?;
                for m in 0..src.n_moe_layers {
                    for e in 0..n_experts {
                        let local_idx = m * n_experts + e;
                        if src.gpu_resident[local_idx] != 0 {
                            continue;
                        }
                        let ent = &src.directory[local_idx];
                        let foff = src.sec4_file_offset + ent.body_offset;
                        let dst = unsafe { ptr.add(off) };
                        sys::pread_exact(&file, dst, ent.body_bytes as usize, foff)?;
                        let global_idx = global_m * n_experts + e;
                        slots[global_idx] = CpuExpertSlot {
                            body: dst,
                            dn_off: ent.dn_offset,
                            aux0: ent.aux_offsets[0],
                            aux1: ent.aux_offsets[1],
                            body_bytes: ent.body_bytes,
                            code: ent.gu_code_id as i32,
                            fwht: src.expert_fwht && (ent.gu_code_id as i32) != F_MXFP4,
                            resident: true,
                            prefill_gpu_mapped: false,
                        };
                        off += align_up_64(ent.body_bytes as usize);
                        since_drop += ent.body_bytes as usize;
                        if drop_file_cache && since_drop >= (256usize << 20) {
                            unsafe {
                                let _ = sys::posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                            }
                            since_drop = 0;
                        }
                    }
                    global_m += 1;
                }
                if drop_file_cache {
                    unsafe {
                        let _ = sys::posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                    }
                }
            }
        }

        Self::finish_init(
            slots,
            total_moe_layers,
            resident_cnt,
            arena_bytes,
            arena,
            mmaps,
            cfg,
            init_any_mxfp4,
            init_any_s8,
            init_any_s15,
        )
    }

    /// Construct a `CpuExpertPool` directly from pre-populated in-memory slots (useful for unit tests and benchmarks).
    ///
    /// # Safety
    /// Caller guarantees every resident slot's `body` pointer stays valid and immutable for the lifetime of `CpuExpertPool`.
    pub unsafe fn from_in_memory_slots(
        slots: Vec<CpuExpertSlot>,
        cfg: CpuExpertPoolConfig,
    ) -> Result<Self, String> {
        if cfg.n_experts_per_layer == 0 || slots.len() % cfg.n_experts_per_layer != 0 {
            return Err("slots.len() must be a non-zero multiple of n_experts_per_layer".to_string());
        }
        let total_moe_layers = slots.len() / cfg.n_experts_per_layer;
        let mut resident_cnt = 0u64;
        let mut init_any_mxfp4 = false;
        let mut init_any_s8 = false;
        let mut init_any_s15 = false;
        for s in &slots {
            if s.resident {
                resident_cnt += 1;
                if s.code == F_MXFP4 {
                    init_any_mxfp4 = true;
                } else if s.code == F_S8_K {
                    init_any_s8 = true;
                } else if s.code == F_S1_5 {
                    init_any_s15 = true;
                }
            }
        }
        Self::finish_init(
            slots,
            total_moe_layers,
            resident_cnt,
            0,
            None,
            Vec::new(),
            cfg,
            init_any_mxfp4,
            init_any_s8,
            init_any_s15,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        slots: Vec<CpuExpertSlot>,
        n_moe_layers: usize,
        resident_cnt: u64,
        arena_bytes: usize,
        arena: Option<ArenaAlloc>,
        mmaps: Vec<MmapRegion>,
        cfg: CpuExpertPoolConfig,
        init_any_mxfp4: bool,
        init_any_s8: bool,
        init_any_s15: bool,
    ) -> Result<Self, String> {
        let n_threads = if cfg.n_threads == 0 {
            Self::default_threads()
        } else {
            cfg.n_threads.max(1)
        };
        let use_avx512 = has_zen5_avx512();
        let phys_cores = sys::probe_physical_cores().to_vec();
        let pin_enabled = n_threads <= phys_cores.len() && !phys_cores.is_empty();

        let mut fb_scratch = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            fb_scratch.push(UnsafeCell::new(FallbackThreadScratch::default()));
        }

        let sc = MutableScratch {
            cap_t: 0,
            exp_cnt: vec![0; cfg.n_experts_per_layer],
            active_experts: Vec::with_capacity(cfg.n_experts_per_layer),
            exp_to_bucket: vec![-1; cfg.n_experts_per_layer],
            buckets: vec![ActiveExpBucket::default(); cfg.n_experts_per_layer],
            pair_tok: AlignedVec::new(),
            pair_slot: AlignedVec::new(),
            tok_slot_pair: AlignedVec::new(),
            tok_used: AlignedVec::new(),
            z_act_buf: AlignedRawBuf::new(),
            h_act_buf: AlignedRawBuf::new(),
            z_q0: AlignedVec::new(),
            z_q1: AlignedVec::new(),
            h_q0: AlignedVec::new(),
            h_q1: AlignedVec::new(),
            h_buf: AlignedVec::new(),
            y_buf: AlignedVec::new(),
            fb_scratch,
            cur_moe: 0,
            cur_t: 0,
            cur_n_buckets: 0,
            cur_total_pairs: 0,
            cur_chunk1: 64,
            cur_units1: 1,
            cur_total_items1: 0,
            cur_chunk2: 64,
            cur_units2: 1,
            cur_total_items2: 0,
            cur_any_sk: false,
            cur_hi_z: false,
            cur_need_phase0: false,
            cur_need_inter_fb: false,
            cur_parallel_combine: false,
            cur_fused_head_buckets: 0,
            cur_p2_combine_fused: false,
            cur_combine_done: false,
            cur_z: ptr::null(),
            cur_idx: ptr::null(),
            cur_w: ptr::null(),
            cur_zout: ptr::null_mut(),
            db_in_payload_ptr: ptr::null(),
            db_in_seq_ptr: ptr::null(),
            db_out_z_ring_ptr: ptr::null_mut(),
            db_out_done_seq_ptr: ptr::null_mut(),
            db_slot_words: 0,
            db_ring_slots: DOORBELL_SLOTS,
            db_max_spec_batch: 0,
            db_latent: cfg.latent,
            db_topk: cfg.topk,
        };

        let shared = Arc::new(PoolShared {
            n_moe_layers,
            n_experts: cfg.n_experts_per_layer,
            topk: cfg.topk,
            latent: cfg.latent,
            inter: cfg.inter,
            clamp_scale: cfg.clamp_scale,
            hi_precision: cfg.hi_precision,
            use_avx512,
            slots: UnsafeCell::new(slots),
            prefill_mapped_min_tc: AtomicUsize::new(0),
            resident_cnt,
            arena_bytes,
            _arena: arena,
            _mmaps: mmaps,
            phys_cores,
            pin_enabled,
            n_threads,
            mu: Mutex::new(()),
            cv_t0: Condvar::new(),
            cv_workers: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            sync_gen: AtomicU64::new(0),
            worker_gen: AtomicU64::new(0),
            wake_gen: AtomicU64::new(0),
            arm_head: AtomicU64::new(0),
            arm_tail: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            cancel_arm: AtomicBool::new(false),
            auto_done_seq: AtomicU64::new(0),
            sleeping_t0: AtomicBool::new(false),
            sleeping_workers: AtomicI32::new(0),
            workers_remaining: AtomicUsize::new(0),
            host_waiting: AtomicBool::new(false),
            bar: SpinBarrier::new(n_threads),
            ctr0: PadAtomicUsize::new(0),
            ctr_fused: PadAtomicUsize::new(0),
            ctr1: PadAtomicUsize::new(0),
            ctr_inter: PadAtomicUsize::new(0),
            ctr2: PadAtomicUsize::new(0),
            ctr_comb: PadAtomicUsize::new(0),
            arm_ring: UnsafeCell::new([ArmedJob::default(); ARM_RING_CAP]),
            sc: UnsafeCell::new(sc),
        });

        if resident_cnt > 0 {
            let need_hbuf = init_any_mxfp4 || !use_avx512 || init_any_s15;
            let need_hi = cfg.hi_precision || init_any_s8;
            let need_fb = !use_avx512 || init_any_s15;
            let ok = unsafe { shared.ensure_capacity(512, need_hbuf, need_hi, need_fb) };
            if !ok {
                return Err("Failed to pre-allocate CPU expert scratch buffers".to_string());
            }
        }

        let mut workers = Vec::with_capacity(n_threads);
        {
            let s0 = Arc::clone(&shared);
            workers.push(
                thread::Builder::new()
                    .name("cpu-exp-0".to_string())
                    .spawn(move || master_worker_loop(s0))
                    .map_err(|e| format!("Failed to spawn cpu-exp-0: {}", e))?,
            );
        }
        for tid in 1..n_threads {
            let st = Arc::clone(&shared);
            workers.push(
                thread::Builder::new()
                    .name(format!("cpu-exp-{}", tid))
                    .spawn(move || worker_loop(st, tid))
                    .map_err(|e| format!("Failed to spawn cpu-exp-{}: {}", tid, e))?,
            );
        }

        Ok(Self { shared, workers })
    }

    pub fn arena_bytes(&self) -> usize {
        self.shared.arena_bytes
    }

    pub fn resident_count(&self) -> u64 {
        self.shared.resident_cnt
    }

    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    pub fn using_avx512(&self) -> bool {
        self.shared.use_avx512
    }

    pub fn physical_cores(&self) -> &[usize] {
        &self.shared.phys_cores
    }

    /// Physical core IDs left unpinned/idle by `CpuExpertPool` (e.g., for HIP submission / KFD).
    pub fn spare_physical_cores(&self) -> &[usize] {
        if self.shared.pin_enabled && self.shared.n_threads < self.shared.phys_cores.len() {
            &self.shared.phys_cores[self.shared.n_threads..]
        } else {
            &[]
        }
    }

    /// Pin the calling thread to a specific physical/logical CPU core (no-op if out of range).
    pub fn pin_current_thread_to_cpu(cpu: usize) {
        unsafe {
            sys::pin_pthread_to_cpu(sys::pthread_self(), cpu);
        }
    }

    /// Mark CPU-resident expert slots that are also GPU-mapped for prefill offload.
    ///
    /// When `min_tc > 0` and `tc >= min_tc`, any slot with `global_slot_mask[i] != 0`
    /// is skipped during CPU execution (its contribution is expected from GPU prefill).
    /// Decode/small batches (`tc < min_tc`) continue executing those slots on CPU.
    pub fn set_prefill_mapped_mask(&mut self, global_slot_mask: &[u8], min_tc: usize) {
        self.wait_auto_idle();
        self.wait_sync_done();
        unsafe {
            let slots = &mut *self.shared.slots.get();
            for (i, slot) in slots.iter_mut().enumerate() {
                slot.prefill_gpu_mapped = global_slot_mask.get(i).copied().unwrap_or(0) != 0;
            }
        }
        self.shared
            .prefill_mapped_min_tc
            .store(min_tc, Ordering::Release);
    }

    pub fn is_doorbell_bound(&self) -> bool {
        let sc = unsafe { &*self.shared.sc.get() };
        !sc.db_in_seq_ptr.is_null() && !sc.db_out_done_seq_ptr.is_null()
    }

    #[inline]
    fn is_auto_idle(&self) -> bool {
        self.shared.arm_head.load(Ordering::Acquire) == self.shared.arm_tail.load(Ordering::Acquire)
    }

    fn wait_auto_idle(&self) {
        let s = &self.shared;
        if s.arm_head.load(Ordering::Acquire) == s.arm_tail.load(Ordering::Acquire) {
            return;
        }
        let start = Instant::now();
        let mut spins = 0u32;
        while s.arm_head.load(Ordering::Acquire) != s.arm_tail.load(Ordering::Acquire) {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 1023) == 0 && start.elapsed() >= Duration::from_micros(200) {
                let mut g = s.done_mu.lock().unwrap();
                s.host_waiting.store(true, Ordering::SeqCst);
                while s.arm_head.load(Ordering::SeqCst) != s.arm_tail.load(Ordering::SeqCst) {
                    g = s.done_cv.wait(g).unwrap();
                }
                s.host_waiting.store(false, Ordering::Relaxed);
                break;
            }
        }
    }

    fn wait_sync_done(&self) {
        let s = &self.shared;
        let start = Instant::now();
        let mut spins = 0u32;
        while s.workers_remaining.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 1023) == 0 && start.elapsed() >= Duration::from_micros(200) {
                let mut g = s.done_mu.lock().unwrap();
                s.host_waiting.store(true, Ordering::SeqCst);
                while s.workers_remaining.load(Ordering::SeqCst) != 0 {
                    g = s.done_cv.wait(g).unwrap();
                }
                s.host_waiting.store(false, Ordering::Relaxed);
                break;
            }
        }
    }

    /// Synchronous MoE layer evaluation (for prefill `Tc > 64` or `--no-doorbell`).
    ///
    /// # Safety
    /// `z_rot` (`[tc * latent]`), `topk_idx` (`[tc * topk]`), `topk_w` (`[tc * topk]`),
    /// and `z_out` (`[tc * latent]`) must be valid for reads/writes across `tc` tokens.
    pub unsafe fn submit_and_wait(
        &self,
        moe_idx: usize,
        tc: usize,
        z_rot: *const f32,
        topk_idx: *const i32,
        topk_w: *const f32,
        z_out: *mut f32,
    ) {
        self.wait_auto_idle();
        if tc == 0 {
            return;
        }
        assert!(moe_idx < self.shared.n_moe_layers, "moe_idx out of bounds");
        if self.shared.resident_cnt == 0 {
            ptr::write_bytes(z_out, 0, tc * self.shared.latent);
            return;
        }

        let total_pairs = self.shared.prepare_job(moe_idx, tc, z_rot, topk_idx, topk_w, z_out);
        if total_pairs == 0 {
            ptr::write_bytes(z_out, 0, tc * self.shared.latent);
            return;
        }

        let sc = &*self.shared.sc.get();
        if sc.cur_any_sk && !sc.cur_need_phase0 {
            for t in 0..tc {
                if *sc.tok_used.ptr.add(t) != 0 {
                    self.shared.prep_z_token(t);
                }
            }
        }

        self.shared.reset_ctrs();
        self.shared.workers_remaining.store(self.shared.n_threads, Ordering::Relaxed);

        self.shared.sync_gen.fetch_add(1, Ordering::SeqCst);
        if self.shared.n_threads > 1 {
            self.shared.worker_gen.fetch_add(1, Ordering::SeqCst);
        }

        let need_t0 = self.shared.sleeping_t0.load(Ordering::SeqCst);
        let need_wk = self.shared.n_threads > 1 && self.shared.sleeping_workers.load(Ordering::SeqCst) > 0;
        if need_t0 || need_wk {
            let _g = self.shared.mu.lock().unwrap();
            if need_t0 {
                self.shared.cv_t0.notify_all();
            }
            if need_wk {
                self.shared.cv_workers.notify_all();
            }
        }

        self.wait_sync_done();
    }

    pub fn submit_and_wait_slices(
        &self,
        moe_idx: usize,
        tc: usize,
        z_rot: &[f32],
        topk_idx: &[i32],
        topk_w: &[f32],
        z_out: &mut [f32],
    ) {
        assert!(z_rot.len() >= tc * self.shared.latent);
        assert!(topk_idx.len() >= tc * self.shared.topk);
        assert!(topk_w.len() >= tc * self.shared.topk);
        assert!(z_out.len() >= tc * self.shared.latent);
        unsafe {
            self.submit_and_wait(
                moe_idx,
                tc,
                z_rot.as_ptr(),
                topk_idx.as_ptr(),
                topk_w.as_ptr(),
                z_out.as_mut_ptr(),
            );
        }
    }

    /// Bind zero-copy mapped host doorbell ring pointers using `DOORBELL_SLOTS = 128`.
    ///
    /// # Safety
    /// All pointers must remain valid, mapped, and appropriately aligned (`in_seq_ptr` & `out_done_seq_ptr`
    /// 8-byte aligned) while autonomous mode is armed or executing.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_doorbell_rings(
        &self,
        in_payload_ptr: *const u32,
        in_seq_ptr: *const u64,
        out_z_ring_ptr: *mut f32,
        out_done_seq_ptr: *mut u64,
        slot_words: usize,
        max_spec_batch: usize,
        latent: usize,
        topk: usize,
    ) {
        self.bind_doorbell_rings_with_slots(
            in_payload_ptr,
            in_seq_ptr,
            out_z_ring_ptr,
            out_done_seq_ptr,
            slot_words,
            DOORBELL_SLOTS,
            max_spec_batch,
            latent,
            topk,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_doorbell_rings_with_slots(
        &self,
        in_payload_ptr: *const u32,
        in_seq_ptr: *const u64,
        out_z_ring_ptr: *mut f32,
        out_done_seq_ptr: *mut u64,
        slot_words: usize,
        ring_slots: usize,
        max_spec_batch: usize,
        latent: usize,
        topk: usize,
    ) {
        assert!(ring_slots.is_power_of_two(), "ring_slots must be power of 2");
        assert!(ring_slots <= ARM_RING_CAP, "ring_slots exceeds ARM_RING_CAP ({})", ARM_RING_CAP);
        assert_eq!(latent, self.shared.latent, "doorbell latent mismatch");
        assert_eq!(topk, self.shared.topk, "doorbell topk mismatch");
        self.disarm_autonomous();
        self.wait_sync_done();
        self.shared.auto_done_seq.store(0, Ordering::Release);
        let sc = &mut *self.shared.sc.get();
        sc.db_in_payload_ptr = in_payload_ptr;
        sc.db_in_seq_ptr = in_seq_ptr;
        sc.db_out_z_ring_ptr = out_z_ring_ptr;
        sc.db_out_done_seq_ptr = out_done_seq_ptr;
        sc.db_slot_words = slot_words;
        sc.db_ring_slots = ring_slots;
        sc.db_max_spec_batch = max_spec_batch;
        sc.db_latent = latent;
        sc.db_topk = topk;
    }

    /// Non-blocking push onto the 128-slot lock-free autonomous SPSC queue.
    /// Host thread can enqueue all 28+ MoE layers in one burst without waiting between layers.
    #[inline]
    pub fn arm_autonomous_ring_push(&self, moe_idx: usize, tc: usize, expected_seq: u64) {
        assert!(moe_idx < self.shared.n_moe_layers, "moe_idx out of bounds");
        let s = &self.shared;
        let max_in_flight = unsafe {
            let sc = &*s.sc.get();
            assert!(
                tc <= sc.db_max_spec_batch || sc.db_max_spec_batch == 0,
                "tc {} exceeds doorbell max_spec_batch {}",
                tc,
                sc.db_max_spec_batch
            );
            sc.db_ring_slots.min(ARM_RING_CAP) as u64
        };

        let tail = s.arm_tail.load(Ordering::Relaxed);
        // Only wait if the entire ring (default 128 slots) is full
        while tail.wrapping_sub(s.arm_head.load(Ordering::Acquire)) >= max_in_flight {
            core::hint::spin_loop();
        }

        unsafe {
            (*s.arm_ring.get())[(tail as usize) & ARM_RING_MASK] = ArmedJob {
                seq: expected_seq,
                moe_idx,
                tc,
            };
        }
        s.cancel_arm.store(false, Ordering::Relaxed);
        s.arm_tail.store(tail + 1, Ordering::SeqCst);

        let need_t0 = s.sleeping_t0.load(Ordering::SeqCst);
        let need_wk = s.n_threads > 1 && s.sleeping_workers.load(Ordering::SeqCst) > 0;
        if need_t0 || need_wk {
            let _g = s.mu.lock().unwrap();
            if need_t0 {
                s.cv_t0.notify_all();
            }
            if need_wk {
                s.wake_gen.fetch_add(1, Ordering::SeqCst);
                s.cv_workers.notify_all();
            }
        }
    }

    /// Backwards-compatible alias for `arm_autonomous_ring_push` (now non-blocking via lock-free SPSC ring).
    #[inline]
    pub fn arm_autonomous_layer(&self, moe_idx: usize, tc: usize, expected_seq: u64) {
        self.arm_autonomous_ring_push(moe_idx, tc, expected_seq);
    }

    pub fn wait_autonomous_done(&self, expected_seq: u64) {
        let s = &self.shared;
        let done_ok = |seq: u64| {
            if seq == 0 {
                self.is_auto_idle()
            } else {
                s.auto_done_seq.load(Ordering::Acquire) >= seq
            }
        };
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if done_ok(expected_seq) {
                break;
            }
            if s.cancel_arm.load(Ordering::Acquire) && self.is_auto_idle() {
                break;
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 1023) == 0 && start.elapsed() >= Duration::from_micros(200) {
                let mut g = s.done_mu.lock().unwrap();
                s.host_waiting.store(true, Ordering::SeqCst);
                while !(s.auto_done_seq.load(Ordering::SeqCst) >= expected_seq
                    && (expected_seq > 0
                        || s.arm_head.load(Ordering::SeqCst) == s.arm_tail.load(Ordering::SeqCst)))
                {
                    if s.cancel_arm.load(Ordering::SeqCst)
                        && s.arm_head.load(Ordering::SeqCst) == s.arm_tail.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    g = s.done_cv.wait(g).unwrap();
                }
                s.host_waiting.store(false, Ordering::Relaxed);
                break;
            }
        }
    }

    #[inline]
    pub fn reset_auto_done_seq(&self) {
        self.shared.auto_done_seq.store(0, Ordering::Release);
    }

    pub fn disarm_autonomous(&self) {
        let s = &self.shared;
        s.cancel_arm.store(true, Ordering::SeqCst);
        if !self.is_auto_idle() {
            if s.sleeping_t0.load(Ordering::SeqCst) {
                let _g = s.mu.lock().unwrap();
                s.cv_t0.notify_all();
            }
            self.wait_auto_idle();
        }
        s.auto_done_seq.store(0, Ordering::Release);
        s.cancel_arm.store(false, Ordering::Release);
    }
}
