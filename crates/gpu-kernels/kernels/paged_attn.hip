// paged_attn.hip - Paged (4096-token pages) FP8 E4M3 & F32 Sparse MQA + DSA Indexer + Split-K FlashDecoding
#pragma once

#include "common.hip"

extern "C" {

// ---- Paged KV Write (FP8 E4M3FN & F32) ----
__global__ void __launch_bounds__(128) k_quant_kv_paged_fp8(
    uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    int32_t rows, int32_t kv_dim, int32_t dst_row_offset,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    __shared__ float s_amax[4];
    const float* __restrict__ src_k = reinterpret_cast<const float*>(src_k_addr);
    const float* __restrict__ src_v = reinterpret_cast<const float*>(src_v_addr);
    const uint64_t* __restrict__ k_q_pages = reinterpret_cast<const uint64_t*>(k_q_pages_addr);
    const uint64_t* __restrict__ k_s_pages = reinterpret_cast<const uint64_t*>(k_s_pages_addr);
    const uint64_t* __restrict__ v_q_pages = reinterpret_cast<const uint64_t*>(v_q_pages_addr);
    const uint64_t* __restrict__ v_s_pages = reinterpret_cast<const uint64_t*>(v_s_pages_addr);

    const int r = blockIdx.x;
    const int ng = (kv_dim + 127) >> 7;
    const int is_v = (blockIdx.y >= ng) ? 1 : 0;
    const int g = is_v ? (blockIdx.y - ng) : blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows) return;

    const float* src = is_v ? src_v : src_k;
    const uint64_t* q_pages = is_v ? v_q_pages : k_q_pages;
    const uint64_t* s_pages = is_v ? v_s_pages : k_s_pages;

    const int32_t base_off = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, dst_row_offset);
    const int pos = base_off + r;
    const int pg = pos >> PAGE_SHIFT;
    const int off = pos & PAGE_MASK;
    uint8_t* dq = reinterpret_cast<uint8_t*>(q_pages[pg]);
    float* ds = reinterpret_cast<float*>(s_pages[pg]);

    const int rem = kv_dim - g * 128;
    const int gs = (rem < 128) ? rem : 128;
    const float val = (tid < gs) ? src[static_cast<size_t>(r) * src_stride + g * 128 + tid] : 0.0f;
    const float wmax = wave32_max(fabsf(val));
    if ((tid & 31) == 0) s_amax[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        const float sc = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
        s_amax[0] = sc;
        ds[static_cast<size_t>(off) * ng + g] = sc;
    }
    __syncthreads();
    if (tid < gs) {
        const float sc = s_amax[0];
        dq[static_cast<size_t>(off) * kv_dim + g * 128 + tid] = f32_to_e4m3fn_rne(val / sc);
    }
}

__global__ void __launch_bounds__(256) k_copy_kv_paged_f32(
    uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t k_pages_addr, uint64_t v_pages_addr,
    int32_t rows, int32_t kv_dim, int32_t dst_row_offset,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    const float* __restrict__ src_k = reinterpret_cast<const float*>(src_k_addr);
    const float* __restrict__ src_v = reinterpret_cast<const float*>(src_v_addr);
    const uint64_t* __restrict__ k_pages = reinterpret_cast<const uint64_t*>(k_pages_addr);
    const uint64_t* __restrict__ v_pages = reinterpret_cast<const uint64_t*>(v_pages_addr);

    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || c >= kv_dim) return;
    const int pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, dst_row_offset) + r;
    const int pg = pos >> PAGE_SHIFT;
    const int off = pos & PAGE_MASK;
    float* dk = reinterpret_cast<float*>(k_pages[pg]);
    float* dv = reinterpret_cast<float*>(v_pages[pg]);
    const size_t dst_off = static_cast<size_t>(off) * kv_dim + c;
    const size_t src_off = static_cast<size_t>(r) * src_stride + c;
    dk[dst_off] = src_k[src_off];
    dv[dst_off] = src_v[src_off];
}

// ---- Indexer QDQ & Paged K Write ----
__global__ void __launch_bounds__(128) k_qdq_fp8_128_inplace(
    uint64_t data_addr, int32_t rows, int32_t dim) {
    __shared__ float s_amax[4];
    float* __restrict__ data = reinterpret_cast<float*>(data_addr);
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const int rem = dim - g * 128;
    const int gs = (rem < 128) ? rem : 128;
    const size_t idx = static_cast<size_t>(r) * dim + g * 128 + tid;
    const float val = (tid < gs) ? data[idx] : 0.0f;
    const float wmax = wave32_max(fabsf(val));
    if ((tid & 31) == 0) s_amax[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        s_amax[0] = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
    }
    __syncthreads();
    if (tid < gs) {
        const float sc = s_amax[0];
        data[idx] = c_e4m3_lut[f32_to_e4m3fn_rne(val / sc)] * sc;
    }
}

__global__ void __launch_bounds__(128) k_quant_idxk_paged_fp8(
    uint64_t src_addr, uint64_t dst_q_pages_addr, uint64_t dst_s_pages_addr,
    int32_t rows, int32_t dim, int32_t dst_row_offset,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    __shared__ float s_amax[4];
    const float* __restrict__ src = reinterpret_cast<const float*>(src_addr);
    const uint64_t* __restrict__ q_pages = reinterpret_cast<const uint64_t*>(dst_q_pages_addr);
    const uint64_t* __restrict__ s_pages = reinterpret_cast<const uint64_t*>(dst_s_pages_addr);

    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const int ng = (dim + 127) >> 7;
    const int rem = dim - g * 128;
    const int gs = (rem < 128) ? rem : 128;
    const float val = (tid < gs) ? src[static_cast<size_t>(r) * dim + g * 128 + tid] : 0.0f;
    const float wmax = wave32_max(fabsf(val));
    if ((tid & 31) == 0) s_amax[tid >> 5] = wmax;
    __syncthreads();

    const int pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, dst_row_offset) + r;
    const int pg = pos >> PAGE_SHIFT;
    const int off = pos & PAGE_MASK;
    uint8_t* dq = reinterpret_cast<uint8_t*>(q_pages[pg]);
    float* ds = reinterpret_cast<float*>(s_pages[pg]);

    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        const float sc = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
        s_amax[0] = sc;
        ds[static_cast<size_t>(off) * ng + g] = sc;
    }
    __syncthreads();
    if (tid < gs) {
        const float sc = s_amax[0];
        dq[static_cast<size_t>(off) * dim + g * 128 + tid] = f32_to_e4m3fn_rne(val / sc);
    }
}

__global__ void __launch_bounds__(256) k_copy_idxk_paged_f32(
    uint64_t src_addr, uint64_t dst_pages_addr,
    int32_t rows, int32_t dim, int32_t dst_row_offset,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    const float* __restrict__ src = reinterpret_cast<const float*>(src_addr);
    const uint64_t* __restrict__ pages = reinterpret_cast<const uint64_t*>(dst_pages_addr);
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || c >= dim) return;
    const int pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, dst_row_offset) + r;
    const int pg = pos >> PAGE_SHIFT;
    const int off = pos & PAGE_MASK;
    float* dst = reinterpret_cast<float*>(pages[pg]);
    dst[static_cast<size_t>(off) * dim + c] = src[static_cast<size_t>(r) * dim + c];
}

__global__ void __launch_bounds__(128) k_attn_prep_kv_idx_paged_fp8(
    uint64_t d_ak_addr, uint64_t d_av_addr, int32_t attn_stride,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    int32_t kv_dim,
    uint64_t raw_idxk_addr, uint64_t idxk_w_addr, uint64_t idxk_b_addr, float idx_eps,
    uint64_t ikq_pages_addr, uint64_t iks_pages_addr,
    uint64_t idx_q_addr, int32_t dsa_heads, int32_t dsa_hdim,
    int32_t T, int32_t start_pos_arg, uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    __shared__ float s_buf[4];
    __shared__ float s_buf2[4];
    const int r = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (r >= T) return;
    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);

    const int kv_ng = (kv_dim + 127) >> 7;
    if (by < 2 * kv_ng) {
        const int is_v = (by >= kv_ng) ? 1 : 0;
        const int g = is_v ? (by - kv_ng) : by;
        const float* src = reinterpret_cast<const float*>(is_v ? d_av_addr : d_ak_addr);
        const uint64_t* q_pages = reinterpret_cast<const uint64_t*>(is_v ? v_q_pages_addr : k_q_pages_addr);
        const uint64_t* s_pages = reinterpret_cast<const uint64_t*>(is_v ? v_s_pages_addr : k_s_pages_addr);
        const int pos = start_pos + r;
        const int pg = pos >> PAGE_SHIFT;
        const int off = pos & PAGE_MASK;
        uint8_t* dq = reinterpret_cast<uint8_t*>(q_pages[pg]);
        float* ds = reinterpret_cast<float*>(s_pages[pg]);
        const int rem = kv_dim - g * 128;
        const int gs = (rem < 128) ? rem : 128;
        const float val = (tid < gs) ? src[static_cast<size_t>(r) * attn_stride + g * 128 + tid] : 0.0f;
        const float wmax = wave32_max(fabsf(val));
        if (lane == 0) s_buf[wave] = wmax;
        __syncthreads();
        if (tid == 0) {
            const float amax = fmaxf(fmaxf(s_buf[0], s_buf[1]), fmaxf(s_buf[2], s_buf[3]));
            const float sc = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
            s_buf[0] = sc;
            ds[static_cast<size_t>(off) * kv_ng + g] = sc;
        }
        __syncthreads();
        if (tid < gs) {
            dq[static_cast<size_t>(off) * kv_dim + g * 128 + tid] = f32_to_e4m3fn_rne(val / s_buf[0]);
        }
        return;
    }

    if (by == 2 * kv_ng) {
        const float* __restrict__ raw_idxk = reinterpret_cast<const float*>(raw_idxk_addr);
        const float* __restrict__ w = reinterpret_cast<const float*>(idxk_w_addr);
        const float* __restrict__ b = reinterpret_cast<const float*>(idxk_b_addr);
        const uint64_t* __restrict__ q_pages = reinterpret_cast<const uint64_t*>(ikq_pages_addr);
        const uint64_t* __restrict__ s_pages = reinterpret_cast<const uint64_t*>(iks_pages_addr);
        const int ng_idx = (dsa_hdim + 127) >> 7;
        float vals[2] = {0.0f, 0.0f};
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = j * 128 + tid;
            if (d < dsa_hdim) {
                const float v = raw_idxk[static_cast<size_t>(r) * attn_stride + d];
                vals[j] = v;
                s1 += v;
                s2 = fmaf(v, v, s2);
            }
        }
        const float w1 = wave32_sum(s1);
        const float w2 = wave32_sum(s2);
        if (lane == 0) {
            s_buf[wave] = w1;
            s_buf2[wave] = w2;
        }
        __syncthreads();
        if (tid == 0) {
            const float t1 = s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3];
            const float t2 = s_buf2[0] + s_buf2[1] + s_buf2[2] + s_buf2[3];
            const float mean = t1 / static_cast<float>(dsa_hdim);
            const float var = fmaxf(0.0f, t2 / static_cast<float>(dsa_hdim) - mean * mean);
            s_buf[0] = mean;
            s_buf2[0] = rsqrtf(var + idx_eps);
        }
        __syncthreads();
        const float mean = s_buf[0];
        const float inv = s_buf2[0];
        const int pos = start_pos + r;
        const int pg = pos >> PAGE_SHIFT;
        const int off = pos & PAGE_MASK;
        uint8_t* dq = reinterpret_cast<uint8_t*>(q_pages[pg]);
        float* ds = reinterpret_cast<float*>(s_pages[pg]);
        for (int j = 0; j < ng_idx; ++j) {
            const int d = j * 128 + tid;
            float nv = 0.0f;
            if (d < dsa_hdim) nv = (vals[j] - mean) * inv * w[d] + b[d];
            const float wmax = wave32_max(fabsf(nv));
            if (lane == 0) s_buf[wave] = wmax;
            __syncthreads();
            if (tid == 0) {
                const float amax = fmaxf(fmaxf(s_buf[0], s_buf[1]), fmaxf(s_buf[2], s_buf[3]));
                const float sc = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
                s_buf[0] = sc;
                ds[static_cast<size_t>(off) * ng_idx + j] = sc;
            }
            __syncthreads();
            if (d < dsa_hdim) {
                dq[static_cast<size_t>(off) * dsa_hdim + d] = f32_to_e4m3fn_rne(nv / s_buf[0]);
            }
            if (j + 1 < ng_idx) __syncthreads();
        }
        return;
    }

    const int ng_idx = (dsa_hdim + 127) >> 7;
    const int ib = by - (2 * kv_ng + 1);
    const int h = ib / ng_idx;
    const int g = ib - h * ng_idx;
    if (idx_q_addr == 0 || h >= dsa_heads) return;
    float* __restrict__ q_ptr = reinterpret_cast<float*>(idx_q_addr);
    const int row_q = r * dsa_heads + h;
    const int rem = dsa_hdim - g * 128;
    const int gs = (rem < 128) ? rem : 128;
    const size_t qidx = static_cast<size_t>(row_q) * dsa_hdim + g * 128 + tid;
    const float val = (tid < gs) ? q_ptr[qidx] : 0.0f;
    const float wmax = wave32_max(fabsf(val));
    if (lane == 0) s_buf[wave] = wmax;
    __syncthreads();
    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_buf[0], s_buf[1]), fmaxf(s_buf[2], s_buf[3]));
        s_buf[0] = ceil_pow2_pos_f32(fmaxf(amax, 1e-10f) / 448.0f);
    }
    __syncthreads();
    if (tid < gs) {
        const float sc = s_buf[0];
        q_ptr[qidx] = c_e4m3_lut[f32_to_e4m3fn_rne(val / sc)] * sc;
    }
}

// ---- Paged DSA Indexer Scores (FP8 & F32, linear causal + tree DAG) ----
}  // extern "C"

template <bool TREE>
__device__ __forceinline__ void dsa_idx_scores_paged_fp8_impl(
    uint64_t q_idx_addr, uint64_t w_idx_addr,
    uint64_t k_idx_q_pages_addr, uint64_t k_idx_s_pages_addr,
    uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos_arg, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    __shared__ float s_q[16 * 128];
    __shared__ float s_w[16];
    const float* __restrict__ q_idx = reinterpret_cast<const float*>(q_idx_addr);
    const float* __restrict__ w_idx = reinterpret_cast<const float*>(w_idx_addr);
    const uint64_t* __restrict__ k_q_pages = reinterpret_cast<const uint64_t*>(k_idx_q_pages_addr);
    const uint64_t* __restrict__ k_s_pages = reinterpret_cast<const uint64_t*>(k_idx_s_pages_addr);
    float* __restrict__ scores = reinterpret_cast<float*>(scores_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * 8 + wave;
    const int t = blockIdx.y;
    if (t >= T) return;

    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);
    const int eff_s_total = d_ctrl_addr ? (start_pos + T) : s_total;
    if (static_cast<int>(blockIdx.x) * 8 >= eff_s_total) return;

    const bool fast_q = (H_idx <= 16 && D_idx == 128);
    if (fast_q) {
        const float* qt_base = q_idx + static_cast<size_t>(t) * H_idx * 128;
        const int tot_q = H_idx * 128;
        for (int i = threadIdx.x; i < tot_q; i += 256) {
            const int h = i >> 7;
            const int col = i & 127;
            const int l = col >> 2;
            const int ci = col & 3;
            s_q[(h * 4 + ci) * 32 + l] = qt_base[i];
        }
        if (threadIdx.x < H_idx) {
            s_w[threadIdx.x] = w_idx[static_cast<size_t>(t) * H_idx + threadIdx.x];
        }
        __syncthreads();
    }

    if (s >= eff_s_total) return;
    if constexpr (!TREE) {
        const int q_pos = start_pos + t;
        if (s > q_pos) {
            if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = -INFINITY;
            return;
        }
    } else {
        if (s >= start_pos) {
            const uint32_t mask_t = tree_anc_mask_at(d_ctrl_addr, anc0, anc1, anc2, anc3, t);
            const int j = s - start_pos;
            if (j >= T || ((mask_t >> j) & 1u) == 0u) {
                if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = -INFINITY;
                return;
            }
        }
    }

    const int pg = s >> PAGE_SHIFT;
    const int off = s & PAGE_MASK;
    const uint8_t* kq_p = reinterpret_cast<const uint8_t*>(k_q_pages[pg]);
    const float* ks_p = reinterpret_cast<const float*>(k_s_pages[pg]);
    const int ng_idx = (D_idx + 127) >> 7;

    if (fast_q) {
        const float k_sc = ks_p[off];
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kq_p + static_cast<size_t>(off) * 128 + lane * 4);
        const float kv0 = c_e4m3_lut[k4 & 0xFFu] * k_sc;
        const float kv1 = c_e4m3_lut[(k4 >> 8) & 0xFFu] * k_sc;
        const float kv2 = c_e4m3_lut[(k4 >> 16) & 0xFFu] * k_sc;
        const float kv3 = c_e4m3_lut[(k4 >> 24) & 0xFFu] * k_sc;
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int hb = h * 4;
            const float dot = fmaf(s_q[(hb + 0) * 32 + lane], kv0,
                              fmaf(s_q[(hb + 1) * 32 + lane], kv1,
                              fmaf(s_q[(hb + 2) * 32 + lane], kv2,
                                   s_q[(hb + 3) * 32 + lane] * kv3)));
            const float dh = wave32_sum(dot);
            if (lane == 0 && dh > 0.0f) total = fmaf(s_w[h], dh, total);
        }
        if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = total * w_scale;
    } else {
        float kv[4];
        const int nd = (D_idx + 31) >> 5;
        for (int ci = 0; ci < nd; ++ci) {
            const int col = lane + ci * 32;
            if (col < D_idx) {
                const float k_sc = ks_p[static_cast<size_t>(off) * ng_idx + (col >> 7)];
                kv[ci] = c_e4m3_lut[kq_p[static_cast<size_t>(off) * D_idx + col]] * k_sc;
            } else {
                kv[ci] = 0.0f;
            }
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const float* qp = q_idx + (static_cast<size_t>(t) * H_idx + h) * D_idx;
            float dot = 0.0f;
            for (int ci = 0; ci < nd; ++ci) {
                const int col = lane + ci * 32;
                if (col < D_idx) dot = fmaf(qp[col], kv[ci], dot);
            }
            const float dh = wave32_sum(dot);
            if (lane == 0 && dh > 0.0f) total = fmaf(w_idx[static_cast<size_t>(t) * H_idx + h], dh, total);
        }
        if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = total * w_scale;
    }
}

template <bool TREE>
__device__ __forceinline__ void dsa_idx_scores_paged_f32_impl(
    uint64_t q_idx_addr, uint64_t w_idx_addr, uint64_t k_idx_pages_addr, uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos_arg, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    const float* __restrict__ q_idx = reinterpret_cast<const float*>(q_idx_addr);
    const float* __restrict__ w_idx = reinterpret_cast<const float*>(w_idx_addr);
    const uint64_t* __restrict__ k_pages = reinterpret_cast<const uint64_t*>(k_idx_pages_addr);
    float* __restrict__ scores = reinterpret_cast<float*>(scores_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * 8 + wave;
    const int t = blockIdx.y;
    if (t >= T) return;
    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);
    const int eff_s_total = d_ctrl_addr ? (start_pos + T) : s_total;
    if (static_cast<int>(blockIdx.x) * 8 >= eff_s_total || s >= eff_s_total) return;

    if constexpr (!TREE) {
        const int q_pos = start_pos + t;
        if (s > q_pos) {
            if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = -INFINITY;
            return;
        }
    } else {
        if (s >= start_pos) {
            const uint32_t mask_t = tree_anc_mask_at(d_ctrl_addr, anc0, anc1, anc2, anc3, t);
            const int j = s - start_pos;
            if (j >= T || ((mask_t >> j) & 1u) == 0u) {
                if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = -INFINITY;
                return;
            }
        }
    }

    const int pg = s >> PAGE_SHIFT;
    const int off = s & PAGE_MASK;
    const float* kp = reinterpret_cast<const float*>(k_pages[pg]) + static_cast<size_t>(off) * D_idx;

    float kv[4];
    const int nd = (D_idx + 31) >> 5;
    for (int ci = 0; ci < nd; ++ci) {
        const int col = lane + ci * 32;
        kv[ci] = (col < D_idx) ? kp[col] : 0.0f;
    }

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const float* qp = q_idx + (static_cast<size_t>(t) * H_idx + h) * D_idx;
        float dot = 0.0f;
        for (int ci = 0; ci < nd; ++ci) {
            const int col = lane + ci * 32;
            if (col < D_idx) dot = fmaf(qp[col], kv[ci], dot);
        }
        const float dh = wave32_sum(dot);
        if (lane == 0 && dh > 0.0f) total = fmaf(w_idx[static_cast<size_t>(t) * H_idx + h], dh, total);
    }
    if (lane == 0) scores[static_cast<size_t>(t) * s_total + s] = total * w_scale;
}

extern "C" {

__global__ void __launch_bounds__(256) k_dsa_idx_scores_paged_fp8(
    uint64_t q_idx_addr, uint64_t w_idx_addr,
    uint64_t k_idx_q_pages_addr, uint64_t k_idx_s_pages_addr,
    uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    dsa_idx_scores_paged_fp8_impl<false>(
        q_idx_addr, w_idx_addr, k_idx_q_pages_addr, k_idx_s_pages_addr, scores_addr,
        T, s_total, start_pos, H_idx, D_idx, w_scale,
        0ULL, 0ULL, 0ULL, 0ULL, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_dsa_idx_scores_paged_fp8_tree(
    uint64_t q_idx_addr, uint64_t w_idx_addr,
    uint64_t k_idx_q_pages_addr, uint64_t k_idx_s_pages_addr,
    uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    dsa_idx_scores_paged_fp8_impl<true>(
        q_idx_addr, w_idx_addr, k_idx_q_pages_addr, k_idx_s_pages_addr, scores_addr,
        T, s_total, start_pos, H_idx, D_idx, w_scale,
        anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_dsa_idx_scores_paged_f32(
    uint64_t q_idx_addr, uint64_t w_idx_addr, uint64_t k_idx_pages_addr, uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    dsa_idx_scores_paged_f32_impl<false>(
        q_idx_addr, w_idx_addr, k_idx_pages_addr, scores_addr,
        T, s_total, start_pos, H_idx, D_idx, w_scale,
        0ULL, 0ULL, 0ULL, 0ULL, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_dsa_idx_scores_paged_f32_tree(
    uint64_t q_idx_addr, uint64_t w_idx_addr, uint64_t k_idx_pages_addr, uint64_t scores_addr,
    int32_t T, int32_t s_total, int32_t start_pos, int32_t H_idx, int32_t D_idx, float w_scale,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    dsa_idx_scores_paged_f32_impl<true>(
        q_idx_addr, w_idx_addr, k_idx_pages_addr, scores_addr,
        T, s_total, start_pos, H_idx, D_idx, w_scale,
        anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) return 0x80000000u;
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256) k_dsa_topk_select(
    uint64_t scores_addr, uint64_t topk_idx_addr,
    int32_t T, int32_t s_total, int32_t start_pos_arg, int32_t topk,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_wcnt[8];

    const float* __restrict__ scores = reinterpret_cast<const float*>(scores_addr);
    int32_t* __restrict__ topk_idx = reinterpret_cast<int32_t*>(topk_idx_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);
    const int valid_cnt = start_pos + t + 1;
    if (valid_cnt <= topk) return;

    const float* row = scores + static_cast<size_t>(t) * s_total;
    int32_t* out = topk_idx + static_cast<size_t>(t) * topk;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = static_cast<uint32_t>(topk);
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        for (int s = tid; s < valid_cnt; s += 256) {
            float fv = row[s];
            if (!isfinite(fv) && fv != -INFINITY) fv = -3.402823e38f;
            const uint32_t key = float_to_ordered_u32(fv);
            if ((key & mask) == pfx) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c >= rem) {
                    s_prefix = pfx | (static_cast<uint32_t>(b) << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    for (int s = tid; s < valid_cnt; s += 256) {
        float fv = row[s];
        if (!isfinite(fv) && fv != -INFINITY) fv = -3.402823e38f;
        if (float_to_ordered_u32(fv) > thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) out[pos] = s;
        }
    }
    __syncthreads();

    // Parallel wave ballot tie-fill from highest index down (matches reference tie order)
    for (int base = valid_cnt; base > 0; base -= 256) {
        const uint32_t base_cnt = s_cnt;
        if (base_cnt >= static_cast<uint32_t>(topk)) break;
        const int s = base - 1 - tid;
        bool eq = false;
        if (s >= 0) {
            float fv = row[s];
            if (!isfinite(fv) && fv != -INFINITY) fv = -3.402823e38f;
            eq = (float_to_ordered_u32(fv) == thresh);
        }
        const uint64_t bm = __ballot(eq ? 1 : 0);
        const uint32_t l_off = static_cast<uint32_t>(__popcll(bm & ((1ULL << lane) - 1ULL)));
        if (lane == 0) s_wcnt[wave] = static_cast<uint32_t>(__popcll(bm));
        __syncthreads();

        uint32_t w_off = 0u;
        for (int w = 0; w < wave; ++w) w_off += s_wcnt[w];
        if (eq) {
            const uint32_t pos = base_cnt + w_off + l_off;
            if (pos < static_cast<uint32_t>(topk)) out[pos] = s;
        }
        if (tid == 0) {
            uint32_t tot_w = 0u;
            for (int w = 0; w < 8; ++w) tot_w += s_wcnt[w];
            s_cnt = base_cnt + tot_w;
        }
        __syncthreads();
    }
}

// ---- Split-K 8-Head-Shared 4-KV-Tiled Paged Sparse MQA Attention ----
}  // extern "C"

__device__ __forceinline__ int32_t mqa_eff_splits(
    int32_t T, int32_t start_pos, int32_t topk, bool has_partial, int32_t max_splits_grid) {
    const int max_attend = min(start_pos + T, topk);
    if (max_attend <= 64 || !has_partial) return 1;
    int32_t ns = (max_attend + 63) / 64;
    const int32_t cap = (T == 1) ? 32 : 16;
    if (ns > cap) ns = cap;
    if (ns > max_splits_grid) ns = max_splits_grid;
    return (ns < 1) ? 1 : ns;
}

template <bool FP8, bool TREE = false>
__device__ void sparse_mqa_attn_paged_impl(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_q_pages,
    const uint64_t* __restrict__ k_s_pages,
    const uint64_t* __restrict__ v_q_pages,
    const uint64_t* __restrict__ v_s_pages,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out,
    float* __restrict__ partial_buf,
    int32_t T, int32_t start_pos_arg, int32_t n_heads, int32_t head_dim,
    int32_t q_stride, int32_t topk, int32_t n_splits_arg,
    uint64_t anc0 = 0ULL, uint64_t anc1 = 0ULL, uint64_t anc2 = 0ULL, uint64_t anc3 = 0ULL,
    uint64_t d_ctrl_addr = 0ULL, int32_t use_mtp_pos = 0) {
    __shared__ float sm[4][8][8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ float s_beta[8][4];
    __shared__ uint8_t s_slot_ok[4];

    const int sp = blockIdx.x;
    const int t = blockIdx.y;
    const int h0 = blockIdx.z * 8;
    const int tid = threadIdx.x;
    if (t >= T || h0 >= n_heads) return;

    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);
    const int n_splits = d_ctrl_addr
        ? mqa_eff_splits(T, start_pos, topk, partial_buf != nullptr, static_cast<int32_t>(gridDim.x))
        : n_splits_arg;
    if (sp >= n_splits) return;

    const int h_cnt = (n_heads - h0 < 8) ? (n_heads - h0) : 8;
    const int valid_cnt = start_pos + t + 1;
    const bool dense = (valid_cnt <= topk);
    const int n_attend = dense ? valid_cnt : topk;
    const uint32_t mask_t = TREE ? tree_anc_mask_at(d_ctrl_addr, anc0, anc1, anc2, anc3, t) : 0xFFFFu;
    const int i_beg = (n_attend * sp) / n_splits;
    const int i_end = (n_attend * (sp + 1)) / n_splits;

    const bool active_d = (tid < head_dim);
    const int pstride = head_dim + 2;

    if (i_beg >= i_end) {
        if (n_splits > 1) {
            for (int hh = 0; hh < h_cnt; ++hh) {
                const size_t pbase = ((static_cast<size_t>(t) * n_heads + h0 + hh) * n_splits + sp) * pstride;
                if (active_d) partial_buf[pbase + tid] = 0.0f;
                if (tid == 0) {
                    partial_buf[pbase + head_dim] = -1e30f;
                    partial_buf[pbase + head_dim + 1] = 0.0f;
                }
            }
        }
        return;
    }

    const int32_t* idx_row = dense ? nullptr : (topk_idx + static_cast<size_t>(t) * topk);
    const int ng = (head_dim + 127) >> 7;
    const int g = tid >> 7;
    const int n_waves = (head_dim + 31) >> 5;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));

    float q_reg[8];
    float o_acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        q_reg[hh] = (active_d && hh < h_cnt)
                        ? (q[static_cast<size_t>(t) * q_stride + (h0 + hh) * head_dim + tid] * q_scale)
                        : 0.0f;
        o_acc[hh] = 0.0f;
    }
    if (tid < 8) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    for (int i = i_beg; i < i_end; i += 4) {
        const int nb = (i_end - i < 4) ? (i_end - i) : 4;
        float kv[4], vv[4];
        for (int b = 0; b < nb; ++b) {
            const int s = dense ? (i + b) : idx_row[i + b];
            bool ok = true;
            if constexpr (TREE) {
                if (s >= start_pos) {
                    const int j = s - start_pos;
                    ok = (j >= 0 && j < T && (((mask_t >> j) & 1u) != 0u));
                }
            }
            if (tid == 0) s_slot_ok[b] = ok ? 1u : 0u;
            const int pg = s >> PAGE_SHIFT;
            const int off = s & PAGE_MASK;
            if (active_d && ok) {
                if constexpr (FP8) {
                    const uint8_t* kqp = reinterpret_cast<const uint8_t*>(k_q_pages[pg]);
                    const float*   ksp = reinterpret_cast<const float*>(k_s_pages[pg]);
                    const uint8_t* vqp = reinterpret_cast<const uint8_t*>(v_q_pages[pg]);
                    const float*   vsp = reinterpret_cast<const float*>(v_s_pages[pg]);
                    const float ksc = ksp[static_cast<size_t>(off) * ng + g];
                    const float vsc = vsp[static_cast<size_t>(off) * ng + g];
                    kv[b] = c_e4m3_lut[kqp[static_cast<size_t>(off) * head_dim + tid]] * ksc;
                    vv[b] = c_e4m3_lut[vqp[static_cast<size_t>(off) * head_dim + tid]] * vsc;
                } else {
                    const float* kp = reinterpret_cast<const float*>(k_q_pages[pg]);
                    const float* vp = reinterpret_cast<const float*>(v_q_pages[pg]);
                    kv[b] = kp[static_cast<size_t>(off) * head_dim + tid];
                    vv[b] = vp[static_cast<size_t>(off) * head_dim + tid];
                }
            } else {
                kv[b] = 0.0f;
                vv[b] = 0.0f;
            }
        }

        for (int b = 0; b < nb; ++b) {
            for (int hh = 0; hh < h_cnt; ++hh) {
                const float ws = wave32_sum(q_reg[hh] * kv[b]);
                if ((tid & 31) == 0) sm[b][hh][tid >> 5] = ws;
            }
        }
        __syncthreads();

        if (tid < h_cnt) {
            const int hh = tid;
            float dots[4];
            float m_blk = s_m[hh];
            for (int b = 0; b < nb; ++b) {
                if (!TREE || s_slot_ok[b]) {
                    float d = 0.0f;
                    for (int w = 0; w < n_waves; ++w) d += sm[b][hh][w];
                    dots[b] = d;
                    m_blk = fmaxf(m_blk, d);
                } else {
                    dots[b] = -1e30f;
                }
            }
            const float alpha = (s_l[hh] == 0.0f) ? 0.0f : __expf(s_m[hh] - m_blk);
            float l_new = s_l[hh] * alpha;
            for (int b = 0; b < nb; ++b) {
                const float bt = (!TREE || s_slot_ok[b]) ? __expf(dots[b] - m_blk) : 0.0f;
                s_beta[hh][b] = bt;
                l_new += bt;
            }
            s_alpha[hh] = alpha;
            s_m[hh] = m_blk;
            s_l[hh] = l_new;
        }
        __syncthreads();

        for (int hh = 0; hh < h_cnt; ++hh) {
            float acc = o_acc[hh] * s_alpha[hh];
            for (int b = 0; b < nb; ++b) {
                acc = fmaf(s_beta[hh][b], vv[b], acc);
            }
            o_acc[hh] = acc;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        for (int hh = 0; hh < h_cnt; ++hh) {
            const float inv_l = (s_l[hh] > 0.0f) ? (1.0f / s_l[hh]) : 0.0f;
            if (active_d) out[(static_cast<size_t>(t) * n_heads + h0 + hh) * head_dim + tid] = o_acc[hh] * inv_l;
        }
    } else {
        for (int hh = 0; hh < h_cnt; ++hh) {
            const size_t pbase = ((static_cast<size_t>(t) * n_heads + h0 + hh) * n_splits + sp) * pstride;
            if (active_d) partial_buf[pbase + tid] = o_acc[hh];
            if (tid == 0) {
                partial_buf[pbase + head_dim] = s_m[hh];
                partial_buf[pbase + head_dim + 1] = s_l[hh];
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_sparse_mqa_attn_paged_fp8(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t n_heads, int32_t head_dim,
    int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    sparse_mqa_attn_paged_impl<true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, n_heads, head_dim, q_stride, topk, n_splits,
        0ULL, 0ULL, 0ULL, 0ULL, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_sparse_mqa_attn_paged_f32(
    uint64_t q_addr, uint64_t k_pages_addr, uint64_t v_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t n_heads, int32_t head_dim,
    int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    sparse_mqa_attn_paged_impl<false>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_pages_addr),
        nullptr,
        reinterpret_cast<const uint64_t*>(v_pages_addr),
        nullptr,
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, n_heads, head_dim, q_stride, topk, n_splits,
        0ULL, 0ULL, 0ULL, 0ULL, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_mqa_reduce_splits(
    uint64_t partial_addr, uint64_t out_addr,
    int32_t T, int32_t n_heads, int32_t head_dim, int32_t n_splits_arg,
    int32_t topk, uint64_t d_ctrl_addr, int32_t use_mtp_pos, int32_t max_splits_grid) {
    const int32_t n_splits = d_ctrl_addr
        ? mqa_eff_splits(T, ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, 0), topk, true, max_splits_grid)
        : n_splits_arg;
    if (n_splits <= 1) return;
    const float* __restrict__ partial = reinterpret_cast<const float*>(partial_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= n_heads || t >= T || tid >= head_dim) return;

    const int pstride = head_dim + 2;
    const size_t base = (static_cast<size_t>(t) * n_heads + h) * n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t pbase = (base + sp) * pstride;
        const float l_sp = partial[pbase + head_dim + 1];
        if (l_sp > 0.0f) m_max = fmaxf(m_max, partial[pbase + head_dim]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t pbase = (base + sp) * pstride;
        const float l_sp = partial[pbase + head_dim + 1];
        if (l_sp > 0.0f) {
            const float w = __expf(partial[pbase + head_dim] - m_max);
            l_tot = fmaf(l_sp, w, l_tot);
            o_tot = fmaf(partial[pbase + tid], w, o_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[(static_cast<size_t>(t) * n_heads + h) * head_dim + tid] = o_tot * inv_l;
}

__global__ void __launch_bounds__(256) k_sparse_mqa_attn_paged_fp8_tree(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t n_heads, int32_t head_dim,
    int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    sparse_mqa_attn_paged_impl<true, true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, n_heads, head_dim, q_stride, topk, n_splits,
        anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_sparse_mqa_attn_paged_f32_tree(
    uint64_t q_addr, uint64_t k_pages_addr, uint64_t v_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t n_heads, int32_t head_dim,
    int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    sparse_mqa_attn_paged_impl<false, true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_pages_addr),
        nullptr,
        reinterpret_cast<const uint64_t*>(v_pages_addr),
        nullptr,
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, n_heads, head_dim, q_stride, topk, n_splits,
        anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

// Hazard-free compaction of <= 16 accepted non-contiguous paged tree rows into base_pos + [0..n_keep-1]
__global__ void __launch_bounds__(256) k_compact_paged_kv_rows_fp8(
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t ik_q_pages_addr, uint64_t ik_s_pages_addr,
    int32_t base_pos_arg, uint64_t offs_lo, uint64_t offs_hi, int32_t n_keep_arg,
    int32_t kv_dim, int32_t idx_k_dim,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    const DevStepCtrl* ctrl = d_ctrl_addr ? reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr) : nullptr;
    const int base_pos = ctrl ? (use_mtp_pos ? ctrl->mtp_pos : ctrl->target_pos) : base_pos_arg;
    const int n_keep = ctrl ? ctrl->n_keep : n_keep_arg;
    if (n_keep <= 0 || n_keep > 16) return;
    int offs[16];
    bool any_diff = false;
    for (int i = 0; i < n_keep; ++i) {
        offs[i] = ctrl ? static_cast<int>(ctrl->compact_offs[i])
                       : static_cast<int>(((i < 8 ? offs_lo : offs_hi) >> ((i & 7) * 8)) & 0xFFu);
        if (offs[i] != i) any_diff = true;
    }
    if (!any_diff) return;

    const uint64_t* __restrict__ kqp = reinterpret_cast<const uint64_t*>(k_q_pages_addr);
    const uint64_t* __restrict__ ksp = reinterpret_cast<const uint64_t*>(k_s_pages_addr);
    const uint64_t* __restrict__ vqp = reinterpret_cast<const uint64_t*>(v_q_pages_addr);
    const uint64_t* __restrict__ vsp = reinterpret_cast<const uint64_t*>(v_s_pages_addr);
    const uint64_t* __restrict__ ikqp = reinterpret_cast<const uint64_t*>(ik_q_pages_addr);
    const uint64_t* __restrict__ iksp = reinterpret_cast<const uint64_t*>(ik_s_pages_addr);

    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < kv_dim) {
        uint8_t kbuf[16], vbuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            kbuf[i] = reinterpret_cast<const uint8_t*>(kqp[pg])[static_cast<size_t>(ro) * kv_dim + col];
            vbuf[i] = reinterpret_cast<const uint8_t*>(vqp[pg])[static_cast<size_t>(ro) * kv_dim + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<uint8_t*>(kqp[pg])[static_cast<size_t>(ro) * kv_dim + col] = kbuf[i];
            reinterpret_cast<uint8_t*>(vqp[pg])[static_cast<size_t>(ro) * kv_dim + col] = vbuf[i];
        }
    }
    const int ng_kv = (kv_dim + 127) >> 7;
    if (col < ng_kv) {
        float ksbuf[16], vsbuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            ksbuf[i] = reinterpret_cast<const float*>(ksp[pg])[static_cast<size_t>(ro) * ng_kv + col];
            vsbuf[i] = reinterpret_cast<const float*>(vsp[pg])[static_cast<size_t>(ro) * ng_kv + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<float*>(ksp[pg])[static_cast<size_t>(ro) * ng_kv + col] = ksbuf[i];
            reinterpret_cast<float*>(vsp[pg])[static_cast<size_t>(ro) * ng_kv + col] = vsbuf[i];
        }
    }
    if (ikqp != nullptr && idx_k_dim > 0) {
        if (col < idx_k_dim) {
            uint8_t ibuf[16];
            for (int i = 0; i < n_keep; ++i) {
                const int sp = base_pos + offs[i];
                const int pg = sp >> PAGE_SHIFT;
                const int ro = sp & PAGE_MASK;
                ibuf[i] = reinterpret_cast<const uint8_t*>(ikqp[pg])[static_cast<size_t>(ro) * idx_k_dim + col];
            }
            for (int i = 0; i < n_keep; ++i) {
                if (offs[i] == i) continue;
                const int dp = base_pos + i;
                const int pg = dp >> PAGE_SHIFT;
                const int ro = dp & PAGE_MASK;
                reinterpret_cast<uint8_t*>(ikqp[pg])[static_cast<size_t>(ro) * idx_k_dim + col] = ibuf[i];
            }
        }
        const int ng_idx = (idx_k_dim + 127) >> 7;
        if (col < ng_idx && iksp != nullptr) {
            float isbuf[16];
            for (int i = 0; i < n_keep; ++i) {
                const int sp = base_pos + offs[i];
                const int pg = sp >> PAGE_SHIFT;
                const int ro = sp & PAGE_MASK;
                isbuf[i] = reinterpret_cast<const float*>(iksp[pg])[static_cast<size_t>(ro) * ng_idx + col];
            }
            for (int i = 0; i < n_keep; ++i) {
                if (offs[i] == i) continue;
                const int dp = base_pos + i;
                const int pg = dp >> PAGE_SHIFT;
                const int ro = dp & PAGE_MASK;
                reinterpret_cast<float*>(iksp[pg])[static_cast<size_t>(ro) * ng_idx + col] = isbuf[i];
            }
        }
    }
}

// Batched all-layer FP8 KV compaction (grid.z = n_layers, collapses n_attn_layers launches -> 1).
__global__ void __launch_bounds__(256) k_compact_paged_kv_all_layers_fp8_ctrl(
    uint64_t descs_addr, int32_t n_layers,
    int32_t base_pos_arg, uint64_t offs_lo, uint64_t offs_hi, int32_t n_keep_arg,
    uint64_t d_ctrl_addr) {
    const int layer = blockIdx.z;
    if (layer >= n_layers) return;
    const AttnCompactLayerDesc d = reinterpret_cast<const AttnCompactLayerDesc*>(descs_addr)[layer];
    const DevStepCtrl* ctrl = d_ctrl_addr ? reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr) : nullptr;
    const int base_pos = ctrl ? (d.use_mtp_pos ? ctrl->mtp_pos : ctrl->target_pos) : base_pos_arg;
    const int n_keep = ctrl ? ctrl->n_keep : n_keep_arg;
    if (n_keep <= 0 || n_keep > 16) return;
    int offs[16];
    bool any_diff = false;
    for (int i = 0; i < n_keep; ++i) {
        offs[i] = ctrl ? static_cast<int>(ctrl->compact_offs[i])
                       : static_cast<int>(((i < 8 ? offs_lo : offs_hi) >> ((i & 7) * 8)) & 0xFFu);
        if (offs[i] != i) any_diff = true;
    }
    if (!any_diff) return;

    const uint64_t* __restrict__ kqp = reinterpret_cast<const uint64_t*>(d.k_q_pages_addr);
    const uint64_t* __restrict__ ksp = reinterpret_cast<const uint64_t*>(d.k_s_pages_addr);
    const uint64_t* __restrict__ vqp = reinterpret_cast<const uint64_t*>(d.v_q_pages_addr);
    const uint64_t* __restrict__ vsp = reinterpret_cast<const uint64_t*>(d.v_s_pages_addr);
    const uint64_t* __restrict__ ikqp = reinterpret_cast<const uint64_t*>(d.ik_q_pages_addr);
    const uint64_t* __restrict__ iksp = reinterpret_cast<const uint64_t*>(d.ik_s_pages_addr);
    const int kv_dim = d.kv_dim;
    const int idx_k_dim = d.idx_k_dim;

    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < kv_dim) {
        uint8_t kbuf[16], vbuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            kbuf[i] = reinterpret_cast<const uint8_t*>(kqp[pg])[static_cast<size_t>(ro) * kv_dim + col];
            vbuf[i] = reinterpret_cast<const uint8_t*>(vqp[pg])[static_cast<size_t>(ro) * kv_dim + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<uint8_t*>(kqp[pg])[static_cast<size_t>(ro) * kv_dim + col] = kbuf[i];
            reinterpret_cast<uint8_t*>(vqp[pg])[static_cast<size_t>(ro) * kv_dim + col] = vbuf[i];
        }
    }
    const int ng_kv = (kv_dim + 127) >> 7;
    if (col < ng_kv) {
        float ksbuf[16], vsbuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            ksbuf[i] = reinterpret_cast<const float*>(ksp[pg])[static_cast<size_t>(ro) * ng_kv + col];
            vsbuf[i] = reinterpret_cast<const float*>(vsp[pg])[static_cast<size_t>(ro) * ng_kv + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<float*>(ksp[pg])[static_cast<size_t>(ro) * ng_kv + col] = ksbuf[i];
            reinterpret_cast<float*>(vsp[pg])[static_cast<size_t>(ro) * ng_kv + col] = vsbuf[i];
        }
    }
    if (ikqp != nullptr && idx_k_dim > 0) {
        if (col < idx_k_dim) {
            uint8_t ibuf[16];
            for (int i = 0; i < n_keep; ++i) {
                const int sp = base_pos + offs[i];
                const int pg = sp >> PAGE_SHIFT;
                const int ro = sp & PAGE_MASK;
                ibuf[i] = reinterpret_cast<const uint8_t*>(ikqp[pg])[static_cast<size_t>(ro) * idx_k_dim + col];
            }
            for (int i = 0; i < n_keep; ++i) {
                if (offs[i] == i) continue;
                const int dp = base_pos + i;
                const int pg = dp >> PAGE_SHIFT;
                const int ro = dp & PAGE_MASK;
                reinterpret_cast<uint8_t*>(ikqp[pg])[static_cast<size_t>(ro) * idx_k_dim + col] = ibuf[i];
            }
        }
        const int ng_idx = (idx_k_dim + 127) >> 7;
        if (col < ng_idx && iksp != nullptr) {
            float isbuf[16];
            for (int i = 0; i < n_keep; ++i) {
                const int sp = base_pos + offs[i];
                const int pg = sp >> PAGE_SHIFT;
                const int ro = sp & PAGE_MASK;
                isbuf[i] = reinterpret_cast<const float*>(iksp[pg])[static_cast<size_t>(ro) * ng_idx + col];
            }
            for (int i = 0; i < n_keep; ++i) {
                if (offs[i] == i) continue;
                const int dp = base_pos + i;
                const int pg = dp >> PAGE_SHIFT;
                const int ro = dp & PAGE_MASK;
                reinterpret_cast<float*>(iksp[pg])[static_cast<size_t>(ro) * ng_idx + col] = isbuf[i];
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_compact_paged_kv_rows_f32(
    uint64_t k_pages_addr, uint64_t v_pages_addr, uint64_t ik_pages_addr,
    int32_t base_pos_arg, uint64_t offs_lo, uint64_t offs_hi, int32_t n_keep_arg,
    int32_t kv_dim, int32_t idx_k_dim,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    const DevStepCtrl* ctrl = d_ctrl_addr ? reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr) : nullptr;
    const int base_pos = ctrl ? (use_mtp_pos ? ctrl->mtp_pos : ctrl->target_pos) : base_pos_arg;
    const int n_keep = ctrl ? ctrl->n_keep : n_keep_arg;
    if (n_keep <= 0 || n_keep > 16) return;
    int offs[16];
    bool any_diff = false;
    for (int i = 0; i < n_keep; ++i) {
        offs[i] = ctrl ? static_cast<int>(ctrl->compact_offs[i])
                       : static_cast<int>(((i < 8 ? offs_lo : offs_hi) >> ((i & 7) * 8)) & 0xFFu);
        if (offs[i] != i) any_diff = true;
    }
    if (!any_diff) return;

    const uint64_t* __restrict__ kp = reinterpret_cast<const uint64_t*>(k_pages_addr);
    const uint64_t* __restrict__ vp = reinterpret_cast<const uint64_t*>(v_pages_addr);
    const uint64_t* __restrict__ ikp = reinterpret_cast<const uint64_t*>(ik_pages_addr);
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < kv_dim) {
        float kbuf[16], vbuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            kbuf[i] = reinterpret_cast<const float*>(kp[pg])[static_cast<size_t>(ro) * kv_dim + col];
            vbuf[i] = reinterpret_cast<const float*>(vp[pg])[static_cast<size_t>(ro) * kv_dim + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<float*>(kp[pg])[static_cast<size_t>(ro) * kv_dim + col] = kbuf[i];
            reinterpret_cast<float*>(vp[pg])[static_cast<size_t>(ro) * kv_dim + col] = vbuf[i];
        }
    }
    if (ikp != nullptr && idx_k_dim > 0 && col < idx_k_dim) {
        float ibuf[16];
        for (int i = 0; i < n_keep; ++i) {
            const int sp = base_pos + offs[i];
            const int pg = sp >> PAGE_SHIFT;
            const int ro = sp & PAGE_MASK;
            ibuf[i] = reinterpret_cast<const float*>(ikp[pg])[static_cast<size_t>(ro) * idx_k_dim + col];
        }
        for (int i = 0; i < n_keep; ++i) {
            if (offs[i] == i) continue;
            const int dp = base_pos + i;
            const int pg = dp >> PAGE_SHIFT;
            const int ro = dp & PAGE_MASK;
            reinterpret_cast<float*>(ikp[pg])[static_cast<size_t>(ro) * idx_k_dim + col] = ibuf[i];
        }
    }
}

}  // extern "C"

// ---- Tiled FP16 WMMA Flash-MQA (head_dim == 256, n_heads == 16, T >= 8) ----
template <bool FP8, int BLOCK_THREADS>
__device__ __forceinline__ void flash_mqa_load_kv_tile(
    const uint64_t* __restrict__ q_pages,
    const uint64_t* __restrict__ s_pages,
    const int32_t* __restrict__ idx_row,
    bool dense,
    int k0,
    int nb,
    half_t* __restrict__ sKV) {
    const int n_pad = (nb + 15) & ~15;
    const int tot_chunks = n_pad * 32;
    for (int chunk = threadIdx.x; chunk < tot_chunks; chunk += BLOCK_THREADS) {
        const int kv = chunk >> 5;
        const int col8 = chunk & 31;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (kv < nb) {
            const int s = dense ? (k0 + kv) : idx_row[k0 + kv];
            const int pg = s >> PAGE_SHIFT;
            const int off = s & PAGE_MASK;
            half_t hv[8];
            if constexpr (FP8) {
                const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_pages[pg]);
                const float* sp = reinterpret_cast<const float*>(s_pages[pg]);
                const float sc = sp[static_cast<size_t>(off) * 2 + (col8 >> 4)];
                const uint2 qb = *reinterpret_cast<const uint2*>(qp + static_cast<size_t>(off) * 256 + (col8 << 3));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hv[i]     = static_cast<half_t>(c_e4m3_lut[(qb.x >> (8 * i)) & 0xFFu] * sc);
                    hv[i + 4] = static_cast<half_t>(c_e4m3_lut[(qb.y >> (8 * i)) & 0xFFu] * sc);
                }
            } else {
                const float* fp = reinterpret_cast<const float*>(q_pages[pg]) + static_cast<size_t>(off) * 256 + (col8 << 3);
                const float4 f0 = *reinterpret_cast<const float4*>(fp);
                const float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
                hv[0] = static_cast<half_t>(f0.x);
                hv[1] = static_cast<half_t>(f0.y);
                hv[2] = static_cast<half_t>(f0.z);
                hv[3] = static_cast<half_t>(f0.w);
                hv[4] = static_cast<half_t>(f1.x);
                hv[5] = static_cast<half_t>(f1.y);
                hv[6] = static_cast<half_t>(f1.z);
                hv[7] = static_cast<half_t>(f1.w);
            }
            __builtin_memcpy(&packed, hv, 16);
        }
        *reinterpret_cast<uint4*>(&sKV[kv * 264 + (col8 << 3)]) = packed;
    }
}

template <bool FP8>
__device__ void flash_mqa_paged_dense_impl(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_q_pages,
    const uint64_t* __restrict__ k_s_pages,
    const uint64_t* __restrict__ v_q_pages,
    const uint64_t* __restrict__ v_s_pages,
    float* __restrict__ out,
    int32_t T, int32_t start_pos, int32_t q_stride) {
    // 8 waves = 4 queries x 2 D-halves (128 dims each) -> 64 Q-rows sharing BK=32 KV in LDS!
    __shared__ __attribute__((aligned(16))) half_t sKV[32 * 264];
    __shared__ float sS[4][16][32];
    __shared__ __attribute__((aligned(16))) half_t sP[4][16][40];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];
    __shared__ float s_alpha[4][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int t_loc = wave >> 1;
    const int d_half = wave & 1;
    const int d_base = d_half * 128;
    const int t0 = static_cast<int>(blockIdx.y) * 4;
    const int t_q = t0 + t_loc;
    const bool q_valid = (t_q < T);

    const float q_scale = rsqrtf(256.0f);
    fp16x8 q_frag[8];
    fv8 o_acc[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        if (q_valid) {
            const float* qrow = q + static_cast<size_t>(t_q) * q_stride + l16 * 256 + d_base + dc * 16 + hi * 8;
            const float4 f0 = *reinterpret_cast<const float4*>(qrow);
            const float4 f1 = *reinterpret_cast<const float4*>(qrow + 4);
            q_frag[dc][0] = static_cast<half_t>(f0.x * q_scale);
            q_frag[dc][1] = static_cast<half_t>(f0.y * q_scale);
            q_frag[dc][2] = static_cast<half_t>(f0.z * q_scale);
            q_frag[dc][3] = static_cast<half_t>(f0.w * q_scale);
            q_frag[dc][4] = static_cast<half_t>(f1.x * q_scale);
            q_frag[dc][5] = static_cast<half_t>(f1.y * q_scale);
            q_frag[dc][6] = static_cast<half_t>(f1.z * q_scale);
            q_frag[dc][7] = static_cast<half_t>(f1.w * q_scale);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) q_frag[dc][i] = static_cast<half_t>(0.0f);
        }
        o_acc[dc] = fv8_zero();
    }

    if (tid < 64) {
        const int tl = tid >> 4;
        const int h = tid & 15;
        s_m[tl][h] = -1e30f;
        s_l[tl][h] = 0.0f;
        s_alpha[tl][h] = 0.0f;
    }
    sync_lds();

    const int n_q_blk = (T - t0 < 4) ? (T - t0) : 4;
    const int kv_end = start_pos + t0 + n_q_blk;

    for (int k0 = 0; k0 < kv_end; k0 += 32) {
        const int nb = (kv_end - k0 < 32) ? (kv_end - k0) : 32;
        const int n_kb = (nb + 15) >> 4;

        flash_mqa_load_kv_tile<FP8, 256>(k_q_pages, k_s_pages, nullptr, true, k0, nb, sKV);
        sync_lds();

        fv8 s_acc[2];
        s_acc[0] = fv8_zero();
        s_acc[1] = fv8_zero();
        if (q_valid) {
            for (int kb = 0; kb < n_kb; ++kb) {
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const uint4 k4 = *reinterpret_cast<const uint4*>(&sKV[(kb * 16 + l16) * 264 + d_base + dc * 16 + hi * 8]);
                    const fp16x8 kb_f = __builtin_bit_cast(fp16x8, k4);
                    s_acc[kb] = wmma_f16(q_frag[dc], kb_f, s_acc[kb]);
                }
            }
        }

        if (d_half == 0) {
            for (int kb = 0; kb < n_kb; ++kb) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sS[t_loc][8 * hi + r][kb * 16 + l16] = s_acc[kb][r];
                }
            }
        }
        sync_lds();
        if (d_half == 1) {
            for (int kb = 0; kb < n_kb; ++kb) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sS[t_loc][8 * hi + r][kb * 16 + l16] += s_acc[kb][r];
                }
            }
        }
        sync_lds();

        // Online softmax across 256 threads: 4 threads per (t_loc, head), 8 keys/thread
        {
            const int tl = tid >> 6;
            const int h = (tid >> 2) & 15;
            const int sub4 = tid & 3;
            const int t_cur = t0 + tl;
            const int q_pos = start_pos + t_cur;
            float sv[8];
            float m_loc = -1e30f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = (i << 2) + sub4;
                const float val = (t_cur < T && b < nb && (k0 + b <= q_pos)) ? sS[tl][h][b] : -1e30f;
                sv[i] = val;
                m_loc = fmaxf(m_loc, val);
            }
            m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 1, 32));
            m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 2, 32));

            const float m_prev = s_m[tl][h];
            const float l_prev = s_l[tl][h];
            const float m_new = fmaxf(m_prev, m_loc);
            float p_sum = 0.0f;
            float alpha = 1.0f;
            if (m_new <= -1e20f) {
                alpha = (l_prev > 0.0f) ? 1.0f : 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sP[tl][h][(i << 2) + sub4] = static_cast<half_t>(0.0f);
                }
            } else {
                alpha = (l_prev == 0.0f) ? 0.0f : __expf(m_prev - m_new);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float p = (sv[i] > -1e20f) ? __expf(sv[i] - m_new) : 0.0f;
                    p_sum += p;
                    sP[tl][h][(i << 2) + sub4] = static_cast<half_t>(p);
                }
                p_sum += __shfl_xor(p_sum, 1, 32);
                p_sum += __shfl_xor(p_sum, 2, 32);
            }
            if (sub4 == 0) {
                s_alpha[tl][h] = alpha;
                if (m_new > -1e20f) {
                    s_m[tl][h] = m_new;
                    s_l[tl][h] = l_prev * alpha + p_sum;
                }
            }
        }

        flash_mqa_load_kv_tile<FP8, 256>(v_q_pages, v_s_pages, nullptr, true, k0, nb, sKV);
        sync_lds();

        if (q_valid) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float al = s_alpha[t_loc][8 * hi + r];
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) o_acc[dc][r] *= al;
            }
            for (int kb = 0; kb < n_kb; ++kb) {
                const uint4 p4 = *reinterpret_cast<const uint4*>(&sP[t_loc][l16][kb * 16 + hi * 8]);
                const fp16x8 ap = __builtin_bit_cast(fp16x8, p4);
                const int kv0 = kb * 16 + hi * 8;
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int dcol = d_base + dc * 16 + l16;
                    fp16x8 bv;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        bv[i] = sKV[(kv0 + i) * 264 + dcol];
                    }
                    o_acc[dc] = wmma_f16(ap, bv, o_acc[dc]);
                }
            }
        }
        if (k0 + 32 < kv_end) sync_lds();
    }

    if (q_valid) {
        const size_t q_base_out = static_cast<size_t>(t_q) * 16 * 256;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int h = 8 * hi + r;
            const float lv = s_l[t_loc][h];
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int dcol = d_base + dc * 16 + l16;
                out[q_base_out + static_cast<size_t>(h) * 256 + dcol] = o_acc[dc][r] * inv_l;
            }
        }
    }
}

template <bool FP8>
__device__ void flash_mqa_paged_sparse_impl(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_q_pages,
    const uint64_t* __restrict__ k_s_pages,
    const uint64_t* __restrict__ v_q_pages,
    const uint64_t* __restrict__ v_s_pages,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out,
    float* __restrict__ partial_buf,
    int32_t T, int32_t start_pos, int32_t q_stride, int32_t topk, int32_t n_splits) {
    // 4 waves = 128 threads: kb = wave >> 1 (keys 0..15 vs 16..31), d_half = wave & 1 (128 dims each)
    union SharedSparse {
        half_t kv[32 * 264];
        float  o_red[16 * 264];
    };
    __shared__ __attribute__((aligned(16))) SharedSparse sh;
    __shared__ float sS[16][32];
    __shared__ __attribute__((aligned(16))) half_t sP[16][40];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    const int sp = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T || sp >= n_splits) return;

    const int valid_cnt = start_pos + t + 1;
    const bool dense = (valid_cnt <= topk);
    const int n_attend = dense ? valid_cnt : topk;
    const int i_beg = (n_attend * sp) / n_splits;
    const int i_end = (n_attend * (sp + 1)) / n_splits;
    const int pstride = 256 + 2;

    if (i_beg >= i_end) {
        if (n_splits > 1) {
            for (int hh = 0; hh < 16; ++hh) {
                const size_t pbase = ((static_cast<size_t>(t) * 16 + hh) * n_splits + sp) * pstride;
                for (int d = tid; d < 256; d += 128) partial_buf[pbase + d] = 0.0f;
                if (tid == 0) {
                    partial_buf[pbase + 256] = -1e30f;
                    partial_buf[pbase + 257] = 0.0f;
                }
            }
        }
        return;
    }

    const int32_t* idx_row = dense ? nullptr : (topk_idx + static_cast<size_t>(t) * topk);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int kb = wave >> 1;
    const int d_half = wave & 1;
    const int d_base = d_half * 128;

    const float q_scale = rsqrtf(256.0f);
    fp16x8 q_frag[8];
    fv8 o_acc[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        const float* qrow = q + static_cast<size_t>(t) * q_stride + l16 * 256 + d_base + dc * 16 + hi * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(qrow);
        const float4 f1 = *reinterpret_cast<const float4*>(qrow + 4);
        q_frag[dc][0] = static_cast<half_t>(f0.x * q_scale);
        q_frag[dc][1] = static_cast<half_t>(f0.y * q_scale);
        q_frag[dc][2] = static_cast<half_t>(f0.z * q_scale);
        q_frag[dc][3] = static_cast<half_t>(f0.w * q_scale);
        q_frag[dc][4] = static_cast<half_t>(f1.x * q_scale);
        q_frag[dc][5] = static_cast<half_t>(f1.y * q_scale);
        q_frag[dc][6] = static_cast<half_t>(f1.z * q_scale);
        q_frag[dc][7] = static_cast<half_t>(f1.w * q_scale);
        o_acc[dc] = fv8_zero();
    }

    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    sync_lds();

    for (int i = i_beg; i < i_end; i += 32) {
        const int nb = (i_end - i < 32) ? (i_end - i) : 32;
        const bool kb_active = (kb * 16 < nb);

        flash_mqa_load_kv_tile<FP8, 128>(k_q_pages, k_s_pages, idx_row, dense, i, nb, sh.kv);
        sync_lds();

        fv8 s_acc = fv8_zero();
        if (kb_active) {
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const uint4 k4 = *reinterpret_cast<const uint4*>(&sh.kv[(kb * 16 + l16) * 264 + d_base + dc * 16 + hi * 8]);
                const fp16x8 kb_f = __builtin_bit_cast(fp16x8, k4);
                s_acc = wmma_f16(q_frag[dc], kb_f, s_acc);
            }
            if (d_half == 0) {
#pragma unroll
                for (int r = 0; r < 8; ++r) sS[8 * hi + r][kb * 16 + l16] = s_acc[r];
            }
        }
        sync_lds();
        if (kb_active && d_half == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) sS[8 * hi + r][kb * 16 + l16] += s_acc[r];
        }
        sync_lds();

        // 128 threads = 8 threads/head across 16 heads (4 keys per thread)
        {
            const int h = tid >> 3;
            const int sub8 = tid & 7;
            float sv[4];
            float m_loc = -1e30f;
#pragma unroll
            for (int qk = 0; qk < 4; ++qk) {
                const int b = (qk << 3) + sub8;
                const float val = (b < nb) ? sS[h][b] : -1e30f;
                sv[qk] = val;
                m_loc = fmaxf(m_loc, val);
            }
            m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 1, 32));
            m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 2, 32));
            m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 4, 32));

            const float m_prev = s_m[h];
            const float l_prev = s_l[h];
            const float m_new = fmaxf(m_prev, m_loc);
            const float alpha = (l_prev == 0.0f) ? 0.0f : __expf(m_prev - m_new);
            float p_sum = 0.0f;
#pragma unroll
            for (int qk = 0; qk < 4; ++qk) {
                const float p = (sv[qk] > -1e20f) ? __expf(sv[qk] - m_new) : 0.0f;
                p_sum += p;
                sP[h][(qk << 3) + sub8] = static_cast<half_t>(p);
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);
            if (sub8 == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = l_prev * alpha + p_sum;
            }
        }

        flash_mqa_load_kv_tile<FP8, 128>(v_q_pages, v_s_pages, idx_row, dense, i, nb, sh.kv);
        sync_lds();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float al = s_alpha[8 * hi + r];
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) o_acc[dc][r] *= al;
        }
        if (kb_active) {
            const uint4 p4 = *reinterpret_cast<const uint4*>(&sP[l16][kb * 16 + hi * 8]);
            const fp16x8 ap = __builtin_bit_cast(fp16x8, p4);
            const int kv0 = kb * 16 + hi * 8;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int dcol = d_base + dc * 16 + l16;
                fp16x8 bv;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    bv[j] = sh.kv[(kv0 + j) * 264 + dcol];
                }
                o_acc[dc] = wmma_f16(ap, bv, o_acc[dc]);
            }
        }
        sync_lds();
    }

    if (kb == 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int h = 8 * hi + r;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int dcol = d_base + dc * 16 + l16;
                sh.o_red[h * 264 + dcol] = o_acc[dc][r];
            }
        }
    }
    sync_lds();
    if (kb == 0) {
        if (n_splits == 1) {
            const size_t q_base_out = static_cast<size_t>(t) * 16 * 256;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int h = 8 * hi + r;
                const float lv = s_l[h];
                const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int dcol = d_base + dc * 16 + l16;
                    const float ot = o_acc[dc][r] + sh.o_red[h * 264 + dcol];
                    out[q_base_out + static_cast<size_t>(h) * 256 + dcol] = ot * inv_l;
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int h = 8 * hi + r;
                const size_t pbase = ((static_cast<size_t>(t) * 16 + h) * n_splits + sp) * pstride;
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int dcol = d_base + dc * 16 + l16;
                    partial_buf[pbase + dcol] = o_acc[dc][r] + sh.o_red[h * 264 + dcol];
                }
                if (d_half == 0 && l16 == 0) {
                    partial_buf[pbase + 256] = s_m[h];
                    partial_buf[pbase + 257] = s_l[h];
                }
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_flash_mqa_paged_dense_fp8(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t out_addr, int32_t T, int32_t start_pos, int32_t q_stride) {
    flash_mqa_paged_dense_impl<true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<float*>(out_addr),
        T, start_pos, q_stride);
}

__global__ void __launch_bounds__(256) k_flash_mqa_paged_dense_f32(
    uint64_t q_addr, uint64_t k_pages_addr, uint64_t v_pages_addr,
    uint64_t out_addr, int32_t T, int32_t start_pos, int32_t q_stride) {
    flash_mqa_paged_dense_impl<false>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_pages_addr),
        nullptr,
        reinterpret_cast<const uint64_t*>(v_pages_addr),
        nullptr,
        reinterpret_cast<float*>(out_addr),
        T, start_pos, q_stride);
}

__global__ void __launch_bounds__(128) k_flash_mqa_paged_sparse_fp8(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t q_stride, int32_t topk, int32_t n_splits) {
    flash_mqa_paged_sparse_impl<true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, q_stride, topk, n_splits);
}

__global__ void __launch_bounds__(128) k_flash_mqa_paged_sparse_f32(
    uint64_t q_addr, uint64_t k_pages_addr, uint64_t v_pages_addr,
    uint64_t topk_idx_addr, uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t q_stride, int32_t topk, int32_t n_splits) {
    flash_mqa_paged_sparse_impl<false>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_pages_addr),
        nullptr,
        reinterpret_cast<const uint64_t*>(v_pages_addr),
        nullptr,
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, q_stride, topk, n_splits);
}

}  // extern "C"

// Shared-KV Wave32 F32 Dense Tree MQA (head_dim == 256, n_heads == 16, T in 1..=16, start_pos + T <= topk, d_ctrl compatible).
// Grid: (n_splits_or_16, 4, 1), Block: 256 = 8 Wave32s.
// All 8 waves load NB=8 K/V rows cooperatively into bank-conflict-free LDS, then each wave handles
// 1 (T<=8) or 2 (T<=16) tokens across H_BLK=4 heads, holding 8 dims/lane (32*8=256) in registers
// so wave32_sum reduces an entire 256-dim dot cleanly with zero cross-wave LDS or scratch spills.
template <bool TWO_TOK>
__device__ void flash_mqa_paged_fp8_tree_wave_impl(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_q_pages,
    const uint64_t* __restrict__ k_s_pages,
    const uint64_t* __restrict__ v_q_pages,
    const uint64_t* __restrict__ v_s_pages,
    float* __restrict__ out,
    float* __restrict__ partial_buf,
    int32_t T, int32_t start_pos_arg, int32_t q_stride, int32_t topk, int32_t n_splits_arg,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    constexpr int H_BLK = 4;
    constexpr int NB = 8;
    __shared__ float sK[NB][256];
    __shared__ float sV[NB][256];

    const int sp = blockIdx.x;
    const int h0 = blockIdx.y * H_BLK;
    const int tid = threadIdx.x;
    if (h0 >= 16) return;

    const int start_pos = ctrl_eff_pos(d_ctrl_addr, use_mtp_pos, start_pos_arg);
    const int n_splits = d_ctrl_addr
        ? mqa_eff_splits(T, start_pos, topk, partial_buf != nullptr, static_cast<int32_t>(gridDim.x))
        : n_splits_arg;
    if (sp >= n_splits) return;

    const int n_attend = (topk > 0 && start_pos + T > topk) ? topk : (start_pos + T);
    const int i_beg = (n_attend * sp) / n_splits;
    const int i_end = (n_attend * (sp + 1)) / n_splits;

    if (i_beg >= i_end) {
        if (n_splits > 1) {
            for (int tl = 0; tl < T; ++tl) {
                for (int hh = 0; hh < H_BLK; ++hh) {
                    const size_t pbase = ((static_cast<size_t>(tl) * 16 + h0 + hh) * n_splits + sp) * 258u;
                    partial_buf[pbase + tid] = 0.0f;
                    if (tid == 0) {
                        partial_buf[pbase + 256] = -1e30f;
                        partial_buf[pbase + 257] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = tid >> 7;
    const float q_scale = rsqrtf(256.0f);

    const int tl0 = wave;
    const bool en0 = (tl0 < T);
    const uint32_t mask0 = en0 ? tree_anc_mask_at(d_ctrl_addr, anc0, anc1, anc2, anc3, tl0) : 0u;
    const int tl1 = wave + 8;
    const bool en1 = TWO_TOK && (tl1 < T);
    const uint32_t mask1 = en1 ? tree_anc_mask_at(d_ctrl_addr, anc0, anc1, anc2, anc3, tl1) : 0u;

    float q0[H_BLK][8], o0[H_BLK][8];
    float m0[H_BLK], l0[H_BLK];
    float q1[H_BLK][8], o1[H_BLK][8];
    float m1[H_BLK], l1[H_BLK];

#pragma unroll
    for (int hh = 0; hh < H_BLK; ++hh) {
        m0[hh] = -1e30f;
        l0[hh] = 0.0f;
        m1[hh] = -1e30f;
        l1[hh] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + (j << 5);
            q0[hh][j] = en0 ? (q[static_cast<size_t>(tl0) * q_stride + (h0 + hh) * 256 + d] * q_scale) : 0.0f;
            o0[hh][j] = 0.0f;
            if constexpr (TWO_TOK) {
                q1[hh][j] = en1 ? (q[static_cast<size_t>(tl1) * q_stride + (h0 + hh) * 256 + d] * q_scale) : 0.0f;
                o1[hh][j] = 0.0f;
            }
        }
    }

    for (int i = i_beg; i < i_end; i += NB) {
        const int nb = (i_end - i < NB) ? (i_end - i) : NB;
        for (int b = 0; b < nb; ++b) {
            const int s = i + b;
            const int pg = s >> PAGE_SHIFT;
            const int off = s & PAGE_MASK;
            const uint8_t* kqp = reinterpret_cast<const uint8_t*>(k_q_pages[pg]);
            const float*   ksp = reinterpret_cast<const float*>(k_s_pages[pg]);
            const uint8_t* vqp = reinterpret_cast<const uint8_t*>(v_q_pages[pg]);
            const float*   vsp = reinterpret_cast<const float*>(v_s_pages[pg]);
            const float ksc = ksp[static_cast<size_t>(off) * 2 + g];
            const float vsc = vsp[static_cast<size_t>(off) * 2 + g];
            sK[b][tid] = c_e4m3_lut[kqp[static_cast<size_t>(off) * 256 + tid]] * ksc;
            sV[b][tid] = c_e4m3_lut[vqp[static_cast<size_t>(off) * 256 + tid]] * vsc;
        }
        sync_lds();

        if (en0) {
            uint32_t ok_bits = 0u;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b < nb) {
                    const int s = i + b;
                    if (s < start_pos || (((mask0 >> (s - start_pos)) & 1u) != 0u)) {
                        ok_bits |= (1u << b);
                    }
                }
            }
            if (ok_bits != 0u) {
#pragma unroll
                for (int hh = 0; hh < H_BLK; ++hh) {
                    float dots[NB];
                    float m_blk = m0[hh];
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        if ((ok_bits >> b) & 1u) {
                            float part = 0.0f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                part = fmaf(q0[hh][j], sK[b][lane + (j << 5)], part);
                            }
                            const float dot = wave32_sum(part);
                            dots[b] = dot;
                            m_blk = fmaxf(m_blk, dot);
                        } else {
                            dots[b] = -1e30f;
                        }
                    }
                    const float alpha = (l0[hh] == 0.0f) ? 0.0f : __expf(m0[hh] - m_blk);
                    float l_new = l0[hh] * alpha;
#pragma unroll
                    for (int j = 0; j < 8; ++j) o0[hh][j] *= alpha;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        if ((ok_bits >> b) & 1u) {
                            const float bt = __expf(dots[b] - m_blk);
                            l_new += bt;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                o0[hh][j] = fmaf(bt, sV[b][lane + (j << 5)], o0[hh][j]);
                            }
                        }
                    }
                    m0[hh] = m_blk;
                    l0[hh] = l_new;
                }
            }
        }

        if constexpr (TWO_TOK) {
            if (en1) {
                uint32_t ok_bits = 0u;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb) {
                        const int s = i + b;
                        if (s < start_pos || (((mask1 >> (s - start_pos)) & 1u) != 0u)) {
                            ok_bits |= (1u << b);
                        }
                    }
                }
                if (ok_bits != 0u) {
#pragma unroll
                    for (int hh = 0; hh < H_BLK; ++hh) {
                        float dots[NB];
                        float m_blk = m1[hh];
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            if ((ok_bits >> b) & 1u) {
                                float part = 0.0f;
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    part = fmaf(q1[hh][j], sK[b][lane + (j << 5)], part);
                                }
                                const float dot = wave32_sum(part);
                                dots[b] = dot;
                                m_blk = fmaxf(m_blk, dot);
                            } else {
                                dots[b] = -1e30f;
                            }
                        }
                        const float alpha = (l1[hh] == 0.0f) ? 0.0f : __expf(m1[hh] - m_blk);
                        float l_new = l1[hh] * alpha;
#pragma unroll
                        for (int j = 0; j < 8; ++j) o1[hh][j] *= alpha;
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            if ((ok_bits >> b) & 1u) {
                                const float bt = __expf(dots[b] - m_blk);
                                l_new += bt;
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    o1[hh][j] = fmaf(bt, sV[b][lane + (j << 5)], o1[hh][j]);
                                }
                            }
                        }
                        m1[hh] = m_blk;
                        l1[hh] = l_new;
                    }
                }
            }
        }
        if (i + NB < i_end) sync_lds();
    }

    if (en0) {
        if (n_splits == 1) {
#pragma unroll
            for (int hh = 0; hh < H_BLK; ++hh) {
                const float inv_l = (l0[hh] > 0.0f) ? (1.0f / l0[hh]) : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = lane + (j << 5);
                    out[(static_cast<size_t>(tl0) * 16 + h0 + hh) * 256 + d] = o0[hh][j] * inv_l;
                }
            }
        } else {
#pragma unroll
            for (int hh = 0; hh < H_BLK; ++hh) {
                const size_t pbase = ((static_cast<size_t>(tl0) * 16 + h0 + hh) * n_splits + sp) * 258u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = lane + (j << 5);
                    partial_buf[pbase + d] = o0[hh][j];
                }
                if (lane == 0) {
                    partial_buf[pbase + 256] = m0[hh];
                    partial_buf[pbase + 257] = l0[hh];
                }
            }
        }
    }
    if constexpr (TWO_TOK) {
        if (en1) {
            if (n_splits == 1) {
#pragma unroll
                for (int hh = 0; hh < H_BLK; ++hh) {
                    const float inv_l = (l1[hh] > 0.0f) ? (1.0f / l1[hh]) : 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = lane + (j << 5);
                        out[(static_cast<size_t>(tl1) * 16 + h0 + hh) * 256 + d] = o1[hh][j] * inv_l;
                    }
                }
            } else {
#pragma unroll
                for (int hh = 0; hh < H_BLK; ++hh) {
                    const size_t pbase = ((static_cast<size_t>(tl1) * 16 + h0 + hh) * n_splits + sp) * 258u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = lane + (j << 5);
                        partial_buf[pbase + d] = o1[hh][j];
                    }
                    if (lane == 0) {
                        partial_buf[pbase + 256] = m1[hh];
                        partial_buf[pbase + 257] = l1[hh];
                    }
                }
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_flash_mqa_paged_fp8_tree_t8(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    flash_mqa_paged_fp8_tree_wave_impl<false>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, q_stride, topk, n_splits, anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

__global__ void __launch_bounds__(256) k_flash_mqa_paged_fp8_tree_t16(
    uint64_t q_addr,
    uint64_t k_q_pages_addr, uint64_t k_s_pages_addr,
    uint64_t v_q_pages_addr, uint64_t v_s_pages_addr,
    uint64_t out_addr, uint64_t partial_addr,
    int32_t T, int32_t start_pos, int32_t q_stride, int32_t topk, int32_t n_splits,
    uint64_t anc0, uint64_t anc1, uint64_t anc2, uint64_t anc3,
    uint64_t d_ctrl_addr, int32_t use_mtp_pos) {
    flash_mqa_paged_fp8_tree_wave_impl<true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const uint64_t*>(k_q_pages_addr),
        reinterpret_cast<const uint64_t*>(k_s_pages_addr),
        reinterpret_cast<const uint64_t*>(v_q_pages_addr),
        reinterpret_cast<const uint64_t*>(v_s_pages_addr),
        reinterpret_cast<float*>(out_addr),
        reinterpret_cast<float*>(partial_addr),
        T, start_pos, q_stride, topk, n_splits, anc0, anc1, anc2, anc3, d_ctrl_addr, use_mtp_pos);
}

}  // extern "C"
