use core::ffi::c_void;
use core::mem::{size_of, zeroed};
use core::ptr;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::io::AsRawFd;

pub const PROT_READ: i32 = 1;
pub const MAP_SHARED: i32 = 1;
pub const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;
pub const MADV_RANDOM: i32 = 1;
pub const MADV_HUGEPAGE: i32 = 14;
pub const POSIX_FADV_DONTNEED: i32 = 4;
pub const CPU_SETSIZE: usize = 1024;
const EINTR: i32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CpuSet {
    pub bits: [usize; CPU_SETSIZE / (8 * size_of::<usize>())],
}

impl Default for CpuSet {
    fn default() -> Self {
        Self { bits: [0; CPU_SETSIZE / (8 * size_of::<usize>())] }
    }
}

impl CpuSet {
    #[inline]
    pub fn zero(&mut self) {
        self.bits.fill(0);
    }

    #[inline]
    pub fn set(&mut self, cpu: usize) {
        if cpu < CPU_SETSIZE {
            let word = cpu / (8 * size_of::<usize>());
            let bit = cpu % (8 * size_of::<usize>());
            self.bits[word] |= 1usize << bit;
        }
    }

    #[inline]
    pub fn is_set(&self, cpu: usize) -> bool {
        if cpu >= CPU_SETSIZE {
            return false;
        }
        let word = cpu / (8 * size_of::<usize>());
        let bit = cpu % (8 * size_of::<usize>());
        (self.bits[word] & (1usize << bit)) != 0
    }
}

extern "C" {
    pub fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    pub fn free(ptr: *mut c_void);
    pub fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    pub fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, length: usize) -> i32;
    pub fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
    pub fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    pub fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
    pub fn pthread_self() -> usize;
    pub fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
}

/// Allocate `bytes` aligned to `align` (power of two >= sizeof(*mut c_void)) via `posix_memalign`.
pub fn alloc_aligned(bytes: usize, align: usize) -> Option<*mut u8> {
    if bytes == 0 {
        return None;
    }
    let aligned = (bytes + align - 1) & !(align - 1);
    let mut ptr_out: *mut c_void = ptr::null_mut();
    let rc = unsafe { posix_memalign(&mut ptr_out, align, aligned) };
    if rc != 0 || ptr_out.is_null() {
        None
    } else {
        Some(ptr_out as *mut u8)
    }
}

/// Allocate 64-byte-aligned buffer via `posix_memalign`.
pub fn alloc_aligned64(bytes: usize) -> Option<*mut u8> {
    alloc_aligned(bytes, 64)
}

/// Read exact `len` bytes from `file` at byte `offset` using `pread`, retrying on `EINTR`.
pub fn pread_exact(file: &File, mut dst: *mut u8, len: usize, offset: u64) -> Result<(), String> {
    let fd = file.as_raw_fd();
    let mut done = 0usize;
    while done < len {
        let cur_off = offset
            .checked_add(done as u64)
            .ok_or_else(|| "File offset overflow in pread".to_string())?;
        let n = unsafe {
            pread(
                fd,
                dst as *mut c_void,
                len - done,
                cur_off as i64,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(format!("pread failed at offset {}: {}", cur_off, err));
        }
        if n == 0 {
            return Err(format!(
                "Short pread at offset {} (read {} of {} bytes)",
                cur_off, done, len
            ));
        }
        let nu = n as usize;
        done += nu;
        dst = unsafe { dst.add(nu) };
    }
    Ok(())
}

/// Grow-only 64-byte-aligned vector for scratch buffers (zero per-submit allocations after warmup).
pub struct AlignedVec<T: Copy> {
    pub ptr: *mut T,
    pub cap: usize,
}

unsafe impl<T: Copy + Send> Send for AlignedVec<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedVec<T> {}

impl<T: Copy> Default for AlignedVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> AlignedVec<T> {
    pub const fn new() -> Self {
        Self { ptr: ptr::null_mut(), cap: 0 }
    }

    pub fn ensure(&mut self, count: usize) -> bool {
        if count <= self.cap {
            return true;
        }
        let bytes = match count.checked_mul(size_of::<T>()) {
            Some(b) => b,
            None => return false,
        };
        let Some(np) = alloc_aligned64(bytes) else {
            return false;
        };
        unsafe {
            ptr::write_bytes(np, 0, (bytes + 63) & !63);
            if !self.ptr.is_null() {
                free(self.ptr as *mut c_void);
            }
        }
        self.ptr = np as *mut T;
        self.cap = count;
        true
    }
}

impl<T: Copy> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { free(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
            self.cap = 0;
        }
    }
}

/// Grow-only 64-byte-aligned raw byte buffer for ActSB/ActSBHi arrays.
pub struct AlignedRawBuf {
    pub ptr: *mut u8,
    pub cap_bytes: usize,
}

unsafe impl Send for AlignedRawBuf {}
unsafe impl Sync for AlignedRawBuf {}

impl Default for AlignedRawBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedRawBuf {
    pub const fn new() -> Self {
        Self { ptr: ptr::null_mut(), cap_bytes: 0 }
    }

    pub fn ensure(&mut self, bytes: usize) -> bool {
        if bytes <= self.cap_bytes {
            return true;
        }
        let Some(np) = alloc_aligned64(bytes) else {
            return false;
        };
        unsafe {
            ptr::write_bytes(np, 0, (bytes + 63) & !63);
            if !self.ptr.is_null() {
                free(self.ptr as *mut c_void);
            }
        }
        self.ptr = np;
        self.cap_bytes = bytes;
        true
    }
}

impl Drop for AlignedRawBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { free(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
            self.cap_bytes = 0;
        }
    }
}

/// RAII handle for a `posix_memalign`-backed 2 MiB THP arena.
pub struct ArenaAlloc {
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for ArenaAlloc {}
unsafe impl Sync for ArenaAlloc {}

impl Drop for ArenaAlloc {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { free(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
            self.bytes = 0;
        }
    }
}

/// RAII handle for an `mmap`'d `.strata` file.
pub struct MmapRegion {
    pub _file: File,
    pub base: *mut u8,
    pub len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.base.is_null() && (self.base as *mut c_void) != MAP_FAILED && self.len > 0 {
            unsafe { munmap(self.base as *mut c_void, self.len) };
            self.base = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Parse minimum allowed CPU ID from a Linux cpulist string (e.g. `"0,16"` or `"0-1,16-17"`).
fn parse_min_sibling_cpu(s: &str, allowed: Option<&CpuSet>, fallback: usize) -> usize {
    let mut best: Option<usize> = None;
    for part in s.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (a, b) = if let Some((l, r)) = p.split_once('-') {
            let Ok(a) = l.trim().parse::<usize>() else { continue };
            let b = r.trim().parse::<usize>().unwrap_or(a);
            (a, b)
        } else {
            let Ok(a) = p.parse::<usize>() else { continue };
            (a, a)
        };
        for c in a..=b {
            if c < CPU_SETSIZE && allowed.map_or(true, |m| m.is_set(c)) {
                best = Some(match best {
                    Some(prev) => prev.min(c),
                    None => c,
                });
            }
        }
    }
    best.unwrap_or(fallback)
}

fn read_trimmed_small(path: &str) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let mut s = String::new();
    f.read_to_string(&mut s).ok()?;
    Some(s.trim().to_string())
}

/// Discover distinct physical CPU cores allowed by `sched_getaffinity`,
/// interleaved round-robin across L3/CCD cache domains (`cache/index3/shared_cpu_list`).
pub fn probe_physical_cores_uncached() -> Vec<usize> {
    let mut cs = CpuSet::default();
    let have_mask = unsafe { sched_getaffinity(0, size_of::<CpuSet>(), &mut cs) == 0 };
    let hc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16);
    let max_cpu = if have_mask { CPU_SETSIZE } else { hc };

    let mut seen_rep = vec![false; CPU_SETSIZE];
    let mut dom_map: HashMap<String, usize> = HashMap::new();
    let mut domains: Vec<Vec<usize>> = Vec::new();

    for c in 0..max_cpu {
        if have_mask && !cs.is_set(c) {
            continue;
        }
        let sib_path = format!("/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list", c);
        let rep = if let Some(s) = read_trimmed_small(&sib_path) {
            parse_min_sibling_cpu(&s, if have_mask { Some(&cs) } else { None }, c)
        } else if !have_mask {
            continue;
        } else {
            c
        };
        let rep = if rep < CPU_SETSIZE { rep } else { c };
        if seen_rep[rep] {
            continue;
        }
        seen_rep[rep] = true;

        let l3_path = format!("/sys/devices/system/cpu/cpu{}/cache/index3/shared_cpu_list", c);
        let pkg_path = format!("/sys/devices/system/cpu/cpu{}/topology/physical_package_id", c);
        let key = read_trimmed_small(&l3_path)
            .or_else(|| read_trimmed_small(&pkg_path))
            .unwrap_or_else(|| "0".to_string());

        let dom_id = if let Some(&id) = dom_map.get(&key) {
            id
        } else {
            let id = domains.len();
            dom_map.insert(key, id);
            domains.push(Vec::new());
            id
        };
        domains[dom_id].push(c);
    }

    let max_dom_len = domains.iter().map(|d| d.len()).max().unwrap_or(0);
    let mut out = Vec::with_capacity(domains.iter().map(|d| d.len()).sum());
    for r in 0..max_dom_len {
        for d in &domains {
            if r < d.len() {
                out.push(d[r]);
            }
        }
    }
    out
}

pub fn probe_physical_cores() -> &'static [usize] {
    static CORES: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    CORES.get_or_init(probe_physical_cores_uncached).as_slice()
}

pub fn cgroup_cpu_limit() -> Option<f64> {
    if let Ok(s) = fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut it = s.split_whitespace();
        if let (Some(q), Some(p)) = (it.next(), it.next()) {
            if q != "max" {
                if let (Ok(quota), Ok(period)) = (q.parse::<i64>(), p.parse::<i64>()) {
                    if quota > 0 && period > 0 {
                        return Some(quota as f64 / period as f64);
                    }
                }
            }
        }
    }
    if let (Ok(qs), Ok(ps)) = (
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ) {
        if let (Ok(quota), Ok(period)) = (qs.trim().parse::<i64>(), ps.trim().parse::<i64>()) {
            if quota > 0 && period > 0 {
                return Some(quota as f64 / period as f64);
            }
        }
    }
    None
}

pub fn pin_pthread_to_cpu(thr: usize, cpu: usize) {
    if cpu >= CPU_SETSIZE {
        return;
    }
    let mut cs = unsafe { zeroed::<CpuSet>() };
    cs.set(cpu);
    unsafe {
        let _ = pthread_setaffinity_np(thr, size_of::<CpuSet>(), &cs);
    }
}

pub fn read_meminfo_bytes() -> (u64, u64) {
    let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in txt.lines() {
        if total_kb == 0 {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    total_kb = v;
                }
            }
        }
        if avail_kb == 0 {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    avail_kb = v;
                }
            }
        }
        if total_kb > 0 && avail_kb > 0 {
            break;
        }
    }
    (total_kb * 1024, avail_kb * 1024)
}
