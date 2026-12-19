//! Paged on-demand 4096-token KV & DSA Indexer cache table manager.
//!
//! Allocates 4096-token pages lazily on demand up to `--max-ctx` (e.g. 262,144 tokens),
//! keeping VRAM usage under ~24 MiB at normal prompt lengths (< 4096 tokens).

pub use gpu_kernels::{KV_PAGE_MASK, KV_PAGE_SHIFT, KV_PAGE_SIZE};

#[derive(Debug, Clone, Copy)]
pub struct KvLayerShape {
    pub kv_dim: usize,
    pub dsa_hdim: usize,
    pub fp8_kv: bool,
    pub fp8_idx: bool,
    pub max_ctx: usize,
}

impl KvLayerShape {
    pub fn kv_ng(&self) -> usize {
        (self.kv_dim + 127) / 128
    }

    pub fn idx_ng(&self) -> usize {
        (self.dsa_hdim + 127) / 128
    }

    pub fn max_pages(&self) -> usize {
        (self.max_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE
    }

    pub fn bytes_per_page(&self) -> usize {
        let kv_bytes = if self.fp8_kv {
            // K_q, V_q (u8) + K_s, V_s (f32)
            2 * (KV_PAGE_SIZE * self.kv_dim + KV_PAGE_SIZE * self.kv_ng() * std::mem::size_of::<f32>())
        } else {
            // K_f32, V_f32
            2 * KV_PAGE_SIZE * self.kv_dim * std::mem::size_of::<f32>()
        };
        let idx_bytes = if self.fp8_idx {
            KV_PAGE_SIZE * self.dsa_hdim + KV_PAGE_SIZE * self.idx_ng() * std::mem::size_of::<f32>()
        } else {
            KV_PAGE_SIZE * self.dsa_hdim * std::mem::size_of::<f32>()
        };
        kv_bytes + idx_bytes
    }
}

/// Host-side page directory for one attention layer (Target or MTP).
/// Stores raw GPU device pointers (`u64`) for each allocated 4096-token page.
pub struct PagedKvDirectory {
    pub shape: KvLayerShape,
    pub k_q_or_f32_pages: Vec<u64>,
    pub k_s_pages: Vec<u64>,
    pub v_q_or_f32_pages: Vec<u64>,
    pub v_s_pages: Vec<u64>,
    pub idxk_q_or_f32_pages: Vec<u64>,
    pub idxk_s_pages: Vec<u64>,
    pub allocated_pages: usize,
    pub dirty_table: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct KvPagePtrs {
    pub k_q_or_f32: u64,
    pub k_s: u64,
    pub v_q_or_f32: u64,
    pub v_s: u64,
    pub idxk_q_or_f32: u64,
    pub idxk_s: u64,
}

impl PagedKvDirectory {
    pub fn new(shape: KvLayerShape) -> Self {
        let max_pages = shape.max_pages();
        Self {
            shape,
            k_q_or_f32_pages: vec![0; max_pages],
            k_s_pages: vec![0; max_pages],
            v_q_or_f32_pages: vec![0; max_pages],
            v_s_pages: vec![0; max_pages],
            idxk_q_or_f32_pages: vec![0; max_pages],
            idxk_s_pages: vec![0; max_pages],
            allocated_pages: 0,
            dirty_table: false,
        }
    }

    pub fn pages_needed(end_pos: usize) -> usize {
        if end_pos == 0 {
            0
        } else {
            (end_pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE
        }
    }

    pub fn vram_bytes(&self) -> usize {
        self.allocated_pages * self.shape.bytes_per_page()
    }

    /// Ensure enough 4096-token pages exist to cover positions `[0 .. end_pos)`.
    /// Calls `alloc_page(page_idx, shape)` for each newly needed page.
    pub fn ensure_pages<E, F>(&mut self, end_pos: usize, mut alloc_page: F) -> Result<usize, E>
    where
        F: FnMut(usize, KvLayerShape) -> Result<KvPagePtrs, E>,
    {
        let need = Self::pages_needed(end_pos).min(self.shape.max_pages());
        let mut newly_alloc = 0usize;
        while self.allocated_pages < need {
            let p = self.allocated_pages;
            let ptrs = alloc_page(p, self.shape)?;
            self.k_q_or_f32_pages[p] = ptrs.k_q_or_f32;
            self.k_s_pages[p] = ptrs.k_s;
            self.v_q_or_f32_pages[p] = ptrs.v_q_or_f32;
            self.v_s_pages[p] = ptrs.v_s;
            self.idxk_q_or_f32_pages[p] = ptrs.idxk_q_or_f32;
            self.idxk_s_pages[p] = ptrs.idxk_s;
            self.allocated_pages += 1;
            self.dirty_table = true;
            newly_alloc += 1;
        }
        Ok(newly_alloc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paged_kv_262k_low_vram_footprint() {
        // 8 Target + 1 MTP attention layers at max_ctx=262144 with 1 initial page each
        let shape = KvLayerShape {
            kv_dim: 256,
            dsa_hdim: 128,
            fp8_kv: true,
            fp8_idx: true,
            max_ctx: 262_144,
        };
        assert_eq!(shape.max_pages(), 64);

        let mut dirs: Vec<PagedKvDirectory> = (0..9).map(|_| PagedKvDirectory::new(shape)).collect();
        let mut fake_ptr = 0x1000_0000u64;
        for d in &mut dirs {
            d.ensure_pages::<(), _>(KV_PAGE_SIZE, |_, _| {
                fake_ptr += 0x100_0000;
                Ok(KvPagePtrs {
                    k_q_or_f32: fake_ptr,
                    k_s: fake_ptr + 1,
                    v_q_or_f32: fake_ptr + 2,
                    v_s: fake_ptr + 3,
                    idxk_q_or_f32: fake_ptr + 4,
                    idxk_s: fake_ptr + 5,
                })
            })
            .unwrap();
        }
        let total_vram: usize = dirs.iter().map(|d| d.vram_bytes()).sum();
        assert!(
            total_vram < 30 * 1024 * 1024,
            "expected < 30 MiB for 9 layers * 1 page, got {} bytes",
            total_vram
        );

        // Idempotent within page 0
        assert_eq!(
            dirs[0]
                .ensure_pages::<(), _>(4096, |_, _| unreachable!())
                .unwrap(),
            0
        );
        // Crossing 4096 allocates page 1
        assert_eq!(
            dirs[0]
                .ensure_pages::<(), _>(4097, |_, _| Ok(KvPagePtrs {
                    k_q_or_f32: 1,
                    k_s: 2,
                    v_q_or_f32: 3,
                    v_s: 4,
                    idxk_q_or_f32: 5,
                    idxk_s: 6,
                }))
                .unwrap(),
            1
        );
        assert_eq!(dirs[0].allocated_pages, 2);
    }
}
