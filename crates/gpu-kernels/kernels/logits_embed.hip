// logits_embed.hip - Full/Shortlist Top-256 Logits Reduction + Device-Chained Mapped Embedding Gather
#pragma once

#include "common.hip"

__device__ __forceinline__ bool cand_better(const LogitCand& a, const LogitCand& b) {
    return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
}

__device__ __forceinline__ uint32_t ordered_u32_from_f32(float f) {
    if (!isfinite(f)) f = -3.402823e38f;
    if (f == 0.0f) return 0x80000000u;
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <int FMT, bool TWO_TERM>
__device__ void logits_shortlist_gemv_sk_impl(
    const uint8_t* __restrict__ W, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, const int32_t* __restrict__ extra_ids, int32_t n_extra,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    constexpr int RW = 4;
    constexpr int KC = 4096;
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC : 16];
    __shared__ float s_d0[NG_C];
    __shared__ float s_d1[TWO_TERM ? NG_C : 4];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int row0 = (blockIdx.x * 8 + wave) * RW;
    const int m_tot = shortlist_n + n_extra;
    const int nsb = dim >> 8;

    int32_t tok_id[RW];
    bool valid[RW];
    const uint8_t* rp[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int idx = row0 + r;
        if (idx < m_tot) {
            const int32_t tid_val = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
            const bool ok = (idx < shortlist_n)
                                ? (tid_val >= 0 && tid_val < vocab_size)
                                : (tid_val >= shortlist_n && tid_val < vocab_size);
            tok_id[r] = ok ? tid_val : 0x7fffffff;
            valid[r] = ok;
            rp[r] = W + static_cast<size_t>(ok ? tid_val : 0) * nsb * SB;
        } else {
            tok_id[r] = 0x7fffffff;
            valid[r] = false;
            rp[r] = W;
        }
    }

    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < dim; k0 += KC) {
        const int kc = (dim - k0 < KC) ? (dim - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < n16; i += 256) {
            const int c = i << 4;
            *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(X_q0 + k0 + c);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(X_q1 + k0 + c);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int gg = tid; gg < ngc; gg += 256) {
            s_d0[gg] = X_d0[g0 + gg];
            if constexpr (TWO_TERM) s_d1[gg] = X_d1[g0 + gg];
        }
        sync_lds();

        if (row0 < m_tot) {
            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = 0; s < nsbc; ++s) {
                const int sg_loc = (s << 2) + g;
                const int xoff = (s << 8) + (g << 6) + (u8 << 3);
                const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff);
                const int32_t x0a = static_cast<int32_t>(u0.x);
                const int32_t x0b = static_cast<int32_t>(u0.y);
                const float d0 = s_d0[sg_loc];
                int32_t x1a = 0, x1b = 0;
                float d1 = 0.0f;
                if constexpr (TWO_TERM) {
                    const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff);
                    x1a = static_cast<int32_t>(u1.x);
                    x1b = static_cast<int32_t>(u1.y);
                    d1 = s_d1[sg_loc];
                }
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    if (valid[r]) {
                        const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                        const float eff = sk_eff_i8<FMT>(blk, g);
                        int32_t w0, w1;
                        decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
                        int i0 = sdot4_i32(w0, x0a, 0);
                        i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0);
                            i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                }
            }
        }
        if (k0 + KC < dim) sync_lds();
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int idx = row0 + r;
        if (idx >= m_tot) break;
        const float sum = wave32_sum(acc[r]);
        if (lane == 0) {
            out_vals[idx] = valid[r] ? sum : -3.402823e38f;
            out_ids[idx] = tok_id[r];
        }
    }
}

template <int FMT>
__device__ void embed_gather_sk_impl(
    const int32_t* __restrict__ tok_ids, int32_t T,
    const uint8_t* __restrict__ emb, int32_t emb_vocab, int32_t dim, float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    constexpr int SB = sk_sb_bytes(FMT);
    const int nsb = dim >> 8;
    const uint8_t* row = emb + static_cast<size_t>(id) * nsb * SB;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int unit = threadIdx.x; unit < nsb * 32; unit += 256) {
        const int sbi = unit >> 5;
        const int u = unit & 31;
        const int g = u >> 3;
        const int j0 = (g << 6) + ((u & 7) << 3);
        float w[8];
        decode_sk_8<FMT>(row + static_cast<size_t>(sbi) * SB, j0, w);
        const int out_off = sbi * 256 + j0;
        *reinterpret_cast<float4*>(dst + out_off)     = make_float4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<float4*>(dst + out_off + 4) = make_float4(w[4], w[5], w[6], w[7]);
    }
}

template <bool TWO_TERM>
__device__ void logits_shortlist_s8k_w32_impl(
    const uint8_t* __restrict__ W, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, const int32_t* __restrict__ extra_ids, int32_t n_extra,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    constexpr int KC = 4096;
    constexpr int TILE_BYTES = 2096;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC : 16];
    __shared__ float s_d0[NG_C];
    __shared__ float s_d1[TWO_TERM ? NG_C : 4];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int wg = blockIdx.x * 8 + wave;

    const int32_t sn8 = (vocab_size >= 8) ? ((shortlist_n < vocab_size ? shortlist_n : vocab_size) & ~7) : 0;
    const int n_w32_tiles = sn8 >> 3;
    const int m_tot = shortlist_n + n_extra;
    const int nsb = dim >> 8;

    const bool is_w32_tile = (wg < n_w32_tiles);
    const int tail_row0 = sn8 + (wg - n_w32_tiles) * 4;
    const bool wave_active = is_w32_tile || (tail_row0 < m_tot);

    int32_t tok_id[4];
    bool valid[4];
    const uint8_t* row_tiles[4];
    uint8_t row_loc[4];
    const uint8_t* tile_base = W;
    if (is_w32_tile) {
        tile_base = W + static_cast<size_t>(wg) * nsb * TILE_BYTES;
    } else if (wave_active) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tail_row0 + r;
            if (idx < m_tot) {
                const int32_t tid_val = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
                const bool ok = (idx < shortlist_n)
                                    ? (tid_val >= 0 && tid_val < vocab_size)
                                    : (tid_val >= shortlist_n && tid_val < vocab_size);
                tok_id[r] = ok ? tid_val : 0x7fffffff;
                valid[r] = ok;
                const int32_t safe_id = ok ? tid_val : 0;
                row_tiles[r] = W + static_cast<size_t>(safe_id >> 3) * nsb * TILE_BYTES;
                row_loc[r] = static_cast<uint8_t>(safe_id & 7);
            } else {
                tok_id[r] = 0x7fffffff;
                valid[r] = false;
                row_tiles[r] = W;
                row_loc[r] = 0;
            }
        }
    }

    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < dim; k0 += KC) {
        const int kc = (dim - k0 < KC) ? (dim - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < n16; i += 256) {
            const int c = i << 4;
            *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(X_q0 + k0 + c);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(X_q1 + k0 + c);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int gg = tid; gg < ngc; gg += 256) {
            s_d0[gg] = X_d0[g0 + gg];
            if constexpr (TWO_TERM) s_d1[gg] = X_d1[g0 + gg];
        }
        sync_lds();

        if (wave_active) {
            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = 0; s < nsbc; ++s) {
                const int sg_loc = (s << 2) + g;
                const int xoff = (s << 8) + (g << 6) + (u8 << 3);
                const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff);
                const int32_t x0a = static_cast<int32_t>(u0.x);
                const int32_t x0b = static_cast<int32_t>(u0.y);
                const float d0 = s_d0[sg_loc];
                int32_t x1a = 0, x1b = 0;
                float d1 = 0.0f;
                if constexpr (TWO_TERM) {
                    const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff);
                    x1a = static_cast<int32_t>(u1.x);
                    x1b = static_cast<int32_t>(u1.y);
                    d1 = s_d1[sg_loc];
                }

                if (is_w32_tile) {
                    const uint8_t* tile = tile_base + static_cast<size_t>(sb0 + s) * TILE_BYTES;
                    const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
                    const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
                    uint32_t dp[4], sr[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);
#pragma unroll
                    for (int r = 0; r < 8; ++r) sr[r] = __shfl(sc_row, r, 32);

                    const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
                    const uint4 q01 = ld_u128_nt(qptr + 0 * 32);
                    const uint4 q23 = ld_u128_nt(qptr + 1 * 32);
                    const uint4 q45 = ld_u128_nt(qptr + 2 * 32);
                    const uint4 q67 = ld_u128_nt(qptr + 3 * 32);
                    const uint32_t w0s[8] = {q01.x, q01.z, q23.x, q23.z, q45.x, q45.z, q67.x, q67.z};
                    const uint32_t w1s[8] = {q01.y, q01.w, q23.y, q23.w, q45.y, q45.w, q67.y, q67.w};
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (1.0f / 255.0f));
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        int i0 = sdot4_i32(w0, x0a, 0);
                        i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0);
                            i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (valid[r]) {
                            const uint8_t* tile = row_tiles[r] + static_cast<size_t>(sb0 + s) * TILE_BYTES;
                            const int rl = row_loc[r];
                            const float eff = fp16_bits_to_f32(ld_u16(tile + rl * 2)) *
                                              (static_cast<float>(tile[16 + rl * 4 + g]) * (1.0f / 255.0f));
                            const uint2 qw = *reinterpret_cast<const uint2*>(
                                tile + 48 + (rl >> 1) * 512 + lane * 16 + (rl & 1) * 8);
                            const int32_t w0 = static_cast<int32_t>(qw.x);
                            const int32_t w1 = static_cast<int32_t>(qw.y);
                            int i0 = sdot4_i32(w0, x0a, 0);
                            i0 = sdot4_i32(w1, x0b, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a, 0);
                                i1 = sdot4_i32(w1, x1b, i1);
                                acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                            } else {
                                acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                            }
                        }
                    }
                }
            }
        }
        if (k0 + KC < dim) sync_lds();
    }

    if (is_w32_tile) {
        const int base_id = wg * 8;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) {
                out_vals[base_id + r] = sum;
                out_ids[base_id + r] = base_id + r;
            }
        }
    } else if (wave_active) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tail_row0 + r;
            if (idx >= m_tot) break;
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) {
                out_vals[idx] = valid[r] ? sum : -3.402823e38f;
                out_ids[idx] = tok_id[r];
            }
        }
    }
}

__device__ __forceinline__ void logits_top256_stage1_core(
    uint64_t logits_addr, uint64_t ids_or_null_addr, uint64_t stage1_addr,
    int32_t vocab, int32_t n_blk_per_row) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_wcnt[8];

    const float* __restrict__ logits = reinterpret_cast<const float*>(logits_addr);
    const int32_t* __restrict__ custom_ids = reinterpret_cast<const int32_t*>(ids_or_null_addr);
    LogitCand* __restrict__ stage1 = reinterpret_cast<LogitCand*>(stage1_addr);

    const int row = blockIdx.y;
    const float* row_logits = logits + static_cast<size_t>(row) * vocab;
    const int beg = blockIdx.x * 4096;
    const int end = (beg + 4096 < vocab) ? (beg + 4096) : vocab;
    const int cnt = end - beg;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    LogitCand* out = stage1 + (static_cast<size_t>(row) * n_blk_per_row + blockIdx.x) * 256;

    if (cnt <= 256) {
        if (tid < cnt) {
            float v = row_logits[beg + tid];
            if (!isfinite(v)) v = -3.402823e38f;
            const int32_t id = custom_ids ? custom_ids[beg + tid] : (beg + tid);
            out[tid] = LogitCand{v, id};
        } else {
            out[tid] = LogitCand{-3.402823e38f, 0x7fffffff};
        }
        return;
    }

    uint32_t keys[16];
    float vals[16];
    int32_t idxs[16];
    int n_loc = 0;
    for (int pos = beg + tid; pos < end; pos += 256) {
        float v = row_logits[pos];
        if (!isfinite(v)) v = -3.402823e38f;
        vals[n_loc] = v;
        idxs[n_loc] = custom_ids ? custom_ids[pos] : pos;
        keys[n_loc] = ordered_u32_from_f32(v);
        ++n_loc;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = 256u;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        for (int j = 0; j < n_loc; ++j) {
            if ((keys[j] & mask) == pfx) {
                atomicAdd(&hist[(keys[j] >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        const uint32_t c = hist[255 - tid];
        uint32_t inc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t a = __shfl_up(inc, d, 32);
            if (lane >= d) inc += a;
        }
        if (lane == 31) s_wcnt[wave] = inc;
        __syncthreads();
        if (tid < 32) {
            const uint32_t o = (tid < 8) ? s_wcnt[tid] : 0u;
            uint32_t wi = o;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const uint32_t a = __shfl_up(wi, d, 32);
                if (tid >= d) wi += a;
            }
            if (tid < 8) s_wcnt[tid] = wi - o;
        }
        __syncthreads();
        const uint32_t tot_incl = s_wcnt[wave] + inc;
        const uint32_t tot_excl = tot_incl - c;
        if (tot_excl < s_rem && tot_incl >= s_rem) {
            s_prefix = pfx | (static_cast<uint32_t>(255 - tid) << shift);
            s_rem = s_rem - tot_excl;
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    for (int j = 0; j < n_loc; ++j) {
        if (keys[j] > thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 256u) out[pos] = LogitCand{vals[j], idxs[j]};
        }
    }
    __syncthreads();

    for (int j = 0; j < 16; ++j) {
        const uint32_t base_cnt = s_cnt;
        if (base_cnt >= 256u) break;
        const bool eq = (j < n_loc && keys[j] == thresh);
        const uint64_t bm = __ballot(eq ? 1 : 0);
        const uint32_t l_off = static_cast<uint32_t>(__popcll(bm & ((1ULL << lane) - 1ULL)));
        if (lane == 0) s_wcnt[wave] = static_cast<uint32_t>(__popcll(bm));
        __syncthreads();

        uint32_t w_off = 0u;
        for (int w = 0; w < wave; ++w) w_off += s_wcnt[w];
        if (eq) {
            const uint32_t pos = base_cnt + w_off + l_off;
            if (pos < 256u) out[pos] = LogitCand{vals[j], idxs[j]};
        }
        if (tid == 0) {
            uint32_t tot_w = 0u;
            for (int w = 0; w < 8; ++w) tot_w += s_wcnt[w];
            s_cnt = base_cnt + tot_w;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void logits_top256_stage2_core(
    uint64_t stage1_addr, uint64_t raw_logits_addr, uint64_t custom_ids_addr,
    uint64_t out_addr, uint64_t best_ids_addr, uint64_t second_ids_addr, uint64_t margins_addr,
    int32_t vocab, int32_t n_cand, int32_t k_out, int32_t from_raw,
    int32_t* __restrict__ ds, float margin_thresh) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_wcnt[8];
    __shared__ LogitCand s_top[256];

    const LogitCand* __restrict__ stage1_all = reinterpret_cast<const LogitCand*>(stage1_addr);
    const float* __restrict__ raw_logits_all = reinterpret_cast<const float*>(raw_logits_addr);
    const int32_t* __restrict__ custom_ids = reinterpret_cast<const int32_t*>(custom_ids_addr);
    LogitCand* __restrict__ out_all = reinterpret_cast<LogitCand*>(out_addr);
    int32_t* __restrict__ best_ids = reinterpret_cast<int32_t*>(best_ids_addr);
    int32_t* __restrict__ second_ids = reinterpret_cast<int32_t*>(second_ids_addr);
    float* __restrict__ margins = reinterpret_cast<float*>(margins_addr);

    const int row = blockIdx.y;
    const LogitCand* stage1 = stage1_all + static_cast<size_t>(row) * n_cand;
    const float* raw_logits = raw_logits_all + static_cast<size_t>(row) * vocab;
    LogitCand* out = out_all + static_cast<size_t>(row) * 256;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (from_raw) {
        if (tid < k_out) {
            float v = raw_logits[tid];
            if (!isfinite(v)) v = -3.402823e38f;
            const int32_t id = custom_ids ? custom_ids[tid] : tid;
            s_top[tid] = LogitCand{v, id};
        } else {
            s_top[tid] = LogitCand{-3.402823e38f, 0x7fffffff};
        }
    } else if (n_cand <= 256) {
        s_top[tid] = (tid < n_cand) ? stage1[tid] : LogitCand{-3.402823e38f, 0x7fffffff};
    } else {
        if (tid == 0) {
            s_prefix = 0u;
            s_rem = static_cast<uint32_t>(k_out);
        }
        __syncthreads();
        uint32_t mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t pfx = s_prefix;
            for (int i = tid; i < n_cand; i += 256) {
                const LogitCand c = stage1[i];
                if (c.idx != 0x7fffffff) {
                    const uint32_t key = ordered_u32_from_f32(c.val);
                    if ((key & mask) == pfx) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            const uint32_t c = hist[255 - tid];
            uint32_t inc = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t a = __shfl_up(inc, d, 32);
                if (lane >= d) inc += a;
            }
            if (lane == 31) s_wcnt[wave] = inc;
            __syncthreads();
            if (tid < 32) {
                const uint32_t o = (tid < 8) ? s_wcnt[tid] : 0u;
                uint32_t wi = o;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const uint32_t a = __shfl_up(wi, d, 32);
                    if (tid >= d) wi += a;
                }
                if (tid < 8) s_wcnt[tid] = wi - o;
            }
            __syncthreads();
            const uint32_t tot_incl = s_wcnt[wave] + inc;
            const uint32_t tot_excl = tot_incl - c;
            if (tot_excl < s_rem && tot_incl >= s_rem) {
                s_prefix = pfx | (static_cast<uint32_t>(255 - tid) << shift);
                s_rem = s_rem - tot_excl;
            }
            __syncthreads();
            mask |= (0xFFu << shift);
        }
        const uint32_t thresh = s_prefix;
        if (tid == 0) s_cnt = 0u;
        s_top[tid] = LogitCand{-3.402823e38f, 0x7fffffff};
        __syncthreads();
        for (int i = tid; i < n_cand; i += 256) {
            const LogitCand c = stage1[i];
            if (c.idx != 0x7fffffff && ordered_u32_from_f32(c.val) > thresh) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < static_cast<uint32_t>(k_out)) s_top[pos] = c;
            }
        }
        __syncthreads();
        for (int base = 0; base < n_cand; base += 256) {
            const uint32_t base_cnt = s_cnt;
            if (base_cnt >= static_cast<uint32_t>(k_out)) break;
            const int i = base + tid;
            bool eq = false;
            LogitCand c{-3.402823e38f, 0x7fffffff};
            if (i < n_cand) {
                c = stage1[i];
                if (c.idx != 0x7fffffff && ordered_u32_from_f32(c.val) == thresh) eq = true;
            }
            const uint64_t bm = __ballot(eq ? 1 : 0);
            const uint32_t l_off = static_cast<uint32_t>(__popcll(bm & ((1ULL << lane) - 1ULL)));
            if (lane == 0) s_wcnt[wave] = static_cast<uint32_t>(__popcll(bm));
            __syncthreads();
            uint32_t w_off = 0u;
            for (int w = 0; w < wave; ++w) w_off += s_wcnt[w];
            if (eq) {
                const uint32_t pos = base_cnt + w_off + l_off;
                if (pos < static_cast<uint32_t>(k_out)) s_top[pos] = c;
            }
            if (tid == 0) {
                uint32_t tot_w = 0u;
                for (int w = 0; w < 8; ++w) tot_w += s_wcnt[w];
                s_cnt = base_cnt + tot_w;
            }
            __syncthreads();
        }
    }
    __syncthreads();

    LogitCand cur = s_top[tid];
    for (int k = 2; k <= 256; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (j >= 32) {
                s_top[tid] = cur;
                __syncthreads();
                const int ixj = tid ^ j;
                const LogitCand other = s_top[ixj];
                const bool take_other = (ixj > tid)
                    ? (asc ? cand_better(other, cur) : cand_better(cur, other))
                    : (asc ? cand_better(cur, other) : cand_better(other, cur));
                if (take_other) cur = other;
                __syncthreads();
            } else {
                const LogitCand other{__shfl_xor(cur.val, j, 32), __shfl_xor(cur.idx, j, 32)};
                const int ixj = tid ^ j;
                const bool take_other = (ixj > tid)
                    ? (asc ? cand_better(other, cur) : cand_better(cur, other))
                    : (asc ? cand_better(cur, other) : cand_better(other, cur));
                if (take_other) cur = other;
            }
        }
    }
    s_top[tid] = cur;
    __syncthreads();

    if (tid < k_out && out_addr) out[tid] = cur;
    if (tid == 0) {
        if (best_ids) best_ids[row] = s_top[0].idx;
        if (second_ids) second_ids[row] = (k_out >= 2) ? s_top[1].idx : -1;
        const float margin = (k_out >= 2) ? (s_top[0].val - s_top[1].val) : 0.0f;
        if (margins) margins[row] = margin;
        if (ds && margin < margin_thresh) *ds = 1;
    }
}

extern "C" {

// ---- Full & Indexed Top-256 Reduction ----
__global__ void __launch_bounds__(256) k_logits_top256_stage1(
    uint64_t logits_addr, uint64_t ids_or_null_addr, uint64_t stage1_addr,
    int32_t vocab, int32_t n_blk_per_row) {
    logits_top256_stage1_core(logits_addr, ids_or_null_addr, stage1_addr, vocab, n_blk_per_row);
}

__global__ void __launch_bounds__(256) k_logits_top256_stage1_gated(
    uint64_t logits_addr, uint64_t ids_or_null_addr, uint64_t stage1_addr,
    int32_t vocab, int32_t n_blk_per_row, uint64_t draft_stop_addr) {
    const int32_t* ds = reinterpret_cast<const int32_t*>(draft_stop_addr);
    if (ds && *ds != 0) return;
    logits_top256_stage1_core(logits_addr, ids_or_null_addr, stage1_addr, vocab, n_blk_per_row);
}

__global__ void __launch_bounds__(256) k_logits_top256_stage2(
    uint64_t stage1_addr, uint64_t raw_logits_addr, uint64_t custom_ids_addr,
    uint64_t out_addr, uint64_t best_ids_addr, uint64_t second_ids_addr, uint64_t margins_addr,
    int32_t vocab, int32_t n_cand, int32_t k_out, int32_t from_raw) {
    logits_top256_stage2_core(
        stage1_addr, raw_logits_addr, custom_ids_addr,
        out_addr, best_ids_addr, second_ids_addr, margins_addr,
        vocab, n_cand, k_out, from_raw, nullptr, 0.0f);
}

__global__ void __launch_bounds__(256) k_logits_top256_stage2_gated(
    uint64_t stage1_addr, uint64_t raw_logits_addr, uint64_t custom_ids_addr,
    uint64_t out_addr, uint64_t best_ids_addr, uint64_t second_ids_addr, uint64_t margins_addr,
    int32_t vocab, int32_t n_cand, int32_t k_out, int32_t from_raw,
    uint64_t draft_stop_addr, float margin_thresh) {
    int32_t* __restrict__ ds = reinterpret_cast<int32_t*>(draft_stop_addr);
    if (ds && *ds != 0) {
        if (threadIdx.x == 0) {
            const int row = blockIdx.y;
            if (best_ids_addr) reinterpret_cast<int32_t*>(best_ids_addr)[row] = -1;
            if (second_ids_addr) reinterpret_cast<int32_t*>(second_ids_addr)[row] = -1;
            if (margins_addr) reinterpret_cast<float*>(margins_addr)[row] = 0.0f;
            if (out_addr) {
                reinterpret_cast<LogitCand*>(out_addr)[static_cast<size_t>(row) * 256] = LogitCand{-3.402823e38f, -1};
            }
        }
        return;
    }
    logits_top256_stage2_core(
        stage1_addr, raw_logits_addr, custom_ids_addr,
        out_addr, best_ids_addr, second_ids_addr, margins_addr,
        vocab, n_cand, k_out, from_raw, ds, margin_thresh);
}

// ---- Shortlist GEMV for S8_K / S_K / Q8_ROW / F32 / BF16 / F16 ----
__global__ void __launch_bounds__(256) k_logits_shortlist_q8row(
    uint64_t W_addr, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, uint64_t extra_ids_addr, int32_t n_extra,
    uint64_t X_addr, uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const uint8_t* __restrict__ W = reinterpret_cast<const uint8_t*>(W_addr);
    const int32_t* __restrict__ extra_ids = reinterpret_cast<const int32_t*>(extra_ids_addr);
    const float* __restrict__ X = reinterpret_cast<const float*>(X_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wave;
    const int m_tot = shortlist_n + n_extra;
    if (idx >= m_tot) return;

    const int32_t tok = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
    const bool ok = (idx < shortlist_n) ? (tok >= 0 && tok < vocab_size) : (tok >= shortlist_n && tok < vocab_size);
    if (!ok) {
        if (lane == 0) {
            out_vals[idx] = -3.402823e38f;
            out_ids[idx] = 0x7fffffff;
        }
        return;
    }
    const float scale = reinterpret_cast<const float*>(W)[tok];
    const int8_t* q = reinterpret_cast<const int8_t*>(W + static_cast<size_t>(vocab_size) * 4) + static_cast<size_t>(tok) * dim;
    float acc = 0.0f;
    for (int d = lane; d < dim; d += 32) acc = fmaf(static_cast<float>(q[d]), X[d], acc);
    const float sum = wave32_sum(acc) * scale;
    if (lane == 0) {
        out_vals[idx] = sum;
        out_ids[idx] = tok;
    }
}

__global__ void __launch_bounds__(256) k_logits_shortlist_f32(
    uint64_t W_addr, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, uint64_t extra_ids_addr, int32_t n_extra,
    uint64_t X_addr, uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const float* __restrict__ W = reinterpret_cast<const float*>(W_addr);
    const int32_t* __restrict__ extra_ids = reinterpret_cast<const int32_t*>(extra_ids_addr);
    const float* __restrict__ X = reinterpret_cast<const float*>(X_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wave;
    const int m_tot = shortlist_n + n_extra;
    if (idx >= m_tot) return;

    const int32_t tok = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
    const bool ok = (idx < shortlist_n) ? (tok >= 0 && tok < vocab_size) : (tok >= shortlist_n && tok < vocab_size);
    if (!ok) {
        if (lane == 0) { out_vals[idx] = -3.402823e38f; out_ids[idx] = 0x7fffffff; }
        return;
    }
    const float* wp = W + static_cast<size_t>(tok) * dim;
    float acc = 0.0f;
    for (int d = lane; d < dim; d += 32) acc = fmaf(wp[d], X[d], acc);
    const float sum = wave32_sum(acc);
    if (lane == 0) { out_vals[idx] = sum; out_ids[idx] = tok; }
}

__global__ void __launch_bounds__(256) k_logits_shortlist_bf16(
    uint64_t W_addr, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, uint64_t extra_ids_addr, int32_t n_extra,
    uint64_t X_addr, uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const uint16_t* __restrict__ W = reinterpret_cast<const uint16_t*>(W_addr);
    const int32_t* __restrict__ extra_ids = reinterpret_cast<const int32_t*>(extra_ids_addr);
    const float* __restrict__ X = reinterpret_cast<const float*>(X_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wave;
    const int m_tot = shortlist_n + n_extra;
    if (idx >= m_tot) return;

    const int32_t tok = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
    const bool ok = (idx < shortlist_n) ? (tok >= 0 && tok < vocab_size) : (tok >= shortlist_n && tok < vocab_size);
    if (!ok) {
        if (lane == 0) { out_vals[idx] = -3.402823e38f; out_ids[idx] = 0x7fffffff; }
        return;
    }
    const uint16_t* wp = W + static_cast<size_t>(tok) * dim;
    float acc = 0.0f;
    for (int d = lane; d < dim; d += 32) acc = fmaf(bf16_bits_to_f32(wp[d]), X[d], acc);
    const float sum = wave32_sum(acc);
    if (lane == 0) { out_vals[idx] = sum; out_ids[idx] = tok; }
}

__global__ void __launch_bounds__(256) k_logits_shortlist_f16(
    uint64_t W_addr, int32_t vocab_size, int32_t dim,
    int32_t shortlist_n, uint64_t extra_ids_addr, int32_t n_extra,
    uint64_t X_addr, uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const uint16_t* __restrict__ W = reinterpret_cast<const uint16_t*>(W_addr);
    const int32_t* __restrict__ extra_ids = reinterpret_cast<const int32_t*>(extra_ids_addr);
    const float* __restrict__ X = reinterpret_cast<const float*>(X_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wave;
    const int m_tot = shortlist_n + n_extra;
    if (idx >= m_tot) return;

    const int32_t tok = (idx < shortlist_n) ? idx : extra_ids[idx - shortlist_n];
    const bool ok = (idx < shortlist_n) ? (tok >= 0 && tok < vocab_size) : (tok >= shortlist_n && tok < vocab_size);
    if (!ok) {
        if (lane == 0) { out_vals[idx] = -3.402823e38f; out_ids[idx] = 0x7fffffff; }
        return;
    }
    const uint16_t* wp = W + static_cast<size_t>(tok) * dim;
    float acc = 0.0f;
    for (int d = lane; d < dim; d += 32) acc = fmaf(fp16_bits_to_f32(wp[d]), X[d], acc);
    const float sum = wave32_sum(acc);
    if (lane == 0) { out_vals[idx] = sum; out_ids[idx] = tok; }
}

// ---- Mapped Host Embedding Gather ----
__global__ void __launch_bounds__(256) k_embed_gather_q8row(
    uint64_t tok_ids_addr, int32_t T, uint64_t emb_addr, int32_t emb_vocab, int32_t dim, uint64_t out_addr) {
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const uint8_t* __restrict__ emb = reinterpret_cast<const uint8_t*>(emb_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    const float scale = reinterpret_cast<const float*>(emb)[id];
    const int8_t* rq = reinterpret_cast<const int8_t*>(emb + static_cast<size_t>(emb_vocab) * 4) + static_cast<size_t>(id) * dim;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int d = threadIdx.x; d < dim; d += 256) {
        dst[d] = static_cast<float>(rq[d]) * scale;
    }
}

__global__ void __launch_bounds__(256) k_embed_gather_f32(
    uint64_t tok_ids_addr, int32_t T, uint64_t emb_addr, int32_t emb_vocab, int32_t dim, uint64_t out_addr) {
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const float* __restrict__ emb = reinterpret_cast<const float*>(emb_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    const float* src = emb + static_cast<size_t>(id) * dim;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int d = threadIdx.x; d < dim; d += 256) dst[d] = src[d];
}

__global__ void __launch_bounds__(256) k_embed_gather_bf16(
    uint64_t tok_ids_addr, int32_t T, uint64_t emb_addr, int32_t emb_vocab, int32_t dim, uint64_t out_addr) {
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const uint16_t* __restrict__ emb = reinterpret_cast<const uint16_t*>(emb_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    const uint16_t* src = emb + static_cast<size_t>(id) * dim;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int d = threadIdx.x; d < dim; d += 256) dst[d] = bf16_bits_to_f32(src[d]);
}

__global__ void __launch_bounds__(256) k_embed_gather_f16(
    uint64_t tok_ids_addr, int32_t T, uint64_t emb_addr, int32_t emb_vocab, int32_t dim, uint64_t out_addr) {
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const uint16_t* __restrict__ emb = reinterpret_cast<const uint16_t*>(emb_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    const uint16_t* src = emb + static_cast<size_t>(id) * dim;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int d = threadIdx.x; d < dim; d += 256) dst[d] = fp16_bits_to_f32(src[d]);
}

__global__ void __launch_bounds__(32) k_assemble_verify_ids(
    int32_t first_tok, uint64_t draft_ids_addr, int32_t k_draft, uint64_t verify_ids_addr) {
    const int32_t* __restrict__ draft_ids = reinterpret_cast<const int32_t*>(draft_ids_addr);
    int32_t* __restrict__ verify_ids = reinterpret_cast<int32_t*>(verify_ids_addr);
    const int tid = threadIdx.x;
    if (tid == 0) verify_ids[0] = first_tok;
    else if (tid <= k_draft) verify_ids[tid] = draft_ids[tid - 1];
}

}  // extern "C"

#define DEFINE_LOGIT_EMBED_SK(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_logits_shortlist_1t_##TAG( \
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra, \
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids) { \
    logits_shortlist_gemv_sk_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n, \
        reinterpret_cast<const int32_t*>(extra_ids), n_extra, \
        reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, \
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids)); \
} \
__global__ void __launch_bounds__(256) k_logits_shortlist_2t_##TAG( \
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra, \
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids) { \
    logits_shortlist_gemv_sk_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n, \
        reinterpret_cast<const int32_t*>(extra_ids), n_extra, \
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), \
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), \
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids)); \
} \
__global__ void __launch_bounds__(256) k_embed_gather_##TAG( \
    uint64_t tok_ids, int32_t T, uint64_t emb, int32_t emb_vocab, int32_t dim, uint64_t out) { \
    embed_gather_sk_impl<FMT>( \
        reinterpret_cast<const int32_t*>(tok_ids), T, \
        reinterpret_cast<const uint8_t*>(emb), emb_vocab, dim, reinterpret_cast<float*>(out)); \
} \
}

DEFINE_LOGIT_EMBED_SK(s1_25, FMT_S1_25)
DEFINE_LOGIT_EMBED_SK(s1_5,  FMT_S1_5)
DEFINE_LOGIT_EMBED_SK(s2_k,  FMT_S2_K)
DEFINE_LOGIT_EMBED_SK(s3_k,  FMT_S3_K)
DEFINE_LOGIT_EMBED_SK(s4_k,  FMT_S4_K)
DEFINE_LOGIT_EMBED_SK(s5_k,  FMT_S5_K)
DEFINE_LOGIT_EMBED_SK(s6_k,  FMT_S6_K)
DEFINE_LOGIT_EMBED_SK(s8_k,  FMT_S8_K)
#undef DEFINE_LOGIT_EMBED_SK

extern "C" {

__global__ void __launch_bounds__(256) k_logits_shortlist_1t_s8_k_w32(
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra,
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids) {
    logits_shortlist_s8k_w32_impl<false>(
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n,
        reinterpret_cast<const int32_t*>(extra_ids), n_extra,
        reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr,
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids));
}

__global__ void __launch_bounds__(256) k_logits_shortlist_2t_s8_k_w32(
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra,
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids) {
    logits_shortlist_s8k_w32_impl<true>(
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n,
        reinterpret_cast<const int32_t*>(extra_ids), n_extra,
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1),
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1),
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids));
}

__global__ void __launch_bounds__(256) k_logits_shortlist_1t_s8_k_w32_gated(
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra,
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids,
    uint64_t draft_stop_addr) {
    const int32_t* ds = reinterpret_cast<const int32_t*>(draft_stop_addr);
    if (ds && *ds != 0) return;
    logits_shortlist_s8k_w32_impl<false>(
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n,
        reinterpret_cast<const int32_t*>(extra_ids), n_extra,
        reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr,
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids));
}

__global__ void __launch_bounds__(256) k_logits_shortlist_2t_s8_k_w32_gated(
    uint64_t W, int32_t vocab_size, int32_t dim, int32_t shortlist_n, uint64_t extra_ids, int32_t n_extra,
    uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t out_vals, uint64_t out_ids,
    uint64_t draft_stop_addr) {
    const int32_t* ds = reinterpret_cast<const int32_t*>(draft_stop_addr);
    if (ds && *ds != 0) return;
    logits_shortlist_s8k_w32_impl<true>(
        reinterpret_cast<const uint8_t*>(W), vocab_size, dim, shortlist_n,
        reinterpret_cast<const int32_t*>(extra_ids), n_extra,
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1),
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1),
        reinterpret_cast<float*>(out_vals), reinterpret_cast<int32_t*>(out_ids));
}

__global__ void __launch_bounds__(256) k_embed_gather_s8_k_w32(
    uint64_t tok_ids_addr, int32_t T, uint64_t emb_addr, int32_t emb_vocab, int32_t dim, uint64_t out_addr) {
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const uint8_t* __restrict__ emb = reinterpret_cast<const uint8_t*>(emb_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = tok_ids[t];
    if (id < 0 || id >= emb_vocab) id = 0;
    constexpr int TILE_BYTES = 2096;
    const int nsb = dim >> 8;
    const int rt = id >> 3;
    const int rl = id & 7;
    const uint8_t* tile_base = emb + static_cast<size_t>(rt) * nsb * TILE_BYTES;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int unit = threadIdx.x; unit < nsb * 32; unit += 256) {
        const int sbi = unit >> 5;
        const int lane = unit & 31;
        const int g = lane >> 3;
        const uint8_t* tile = tile_base + static_cast<size_t>(sbi) * TILE_BYTES;
        const float eff = fp16_bits_to_f32(ld_u16(tile + rl * 2)) *
                          (static_cast<float>(tile[16 + rl * 4 + g]) * (1.0f / 255.0f));
        const uint2 qw = *reinterpret_cast<const uint2*>(
            tile + 48 + (rl >> 1) * 512 + lane * 16 + (rl & 1) * 8);
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i]     = static_cast<float>(static_cast<int8_t>((qw.x >> (8 * i)) & 0xFFu)) * eff;
            w[i + 4] = static_cast<float>(static_cast<int8_t>((qw.y >> (8 * i)) & 0xFFu)) * eff;
        }
        const int out_off = sbi * 256 + lane * 8;
        *reinterpret_cast<float4*>(dst + out_off)     = make_float4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<float4*>(dst + out_off + 4) = make_float4(w[4], w[5], w[6], w[7]);
    }
}

}  // extern "C"

// =================================================================================================
// Item 1.5: Lossless 0-MB Bit-Plane S8_K vhead (Argmax, Draft Top-3 Shortlist/Full-V, Full Linear)
// =================================================================================================

constexpr int VHEAD_MAX_SURV     = 65536;
constexpr int VHEAD_STAGE2_BLKS  = 64;
constexpr int VHEAD_DRAFT_BLKS        = 128;
constexpr int VHEAD_DRAFT_GEMV_BLKS   = 192;
constexpr int VHEAD_DRAFT_SCAN_SLOTS  = 2048;
constexpr int VHEAD_DRAFT_EXTRA       = 32;
constexpr int VHEAD_DRAFT_CAND_STRIDE = 2176;
constexpr int VHEAD_ACT_ROW_PAD       = 264;

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint32_t vhead_u16_to_s8x4(uint16_t u16) {
    const uint32_t w = (static_cast<uint32_t>(u16) & 0x000Fu) |
                       ((static_cast<uint32_t>(u16) & 0x00F0u) << 4) |
                       ((static_cast<uint32_t>(u16) & 0x0F00u) << 8) |
                       ((static_cast<uint32_t>(u16) & 0xF000u) << 12);
    return (w + 0x78787878u) ^ 0x80808080u;  // (u_h - 8) in [-8..7]
}

__device__ __forceinline__ int vhead_clamp_127(float x) {
    const int v = __float2int_rn(x);
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

// Reconstruct exact S8_K half-dot for up to MT tokens on row `row` in bit-plane layout.
// `part` in {0, 1} processes superblocks sb = part, part + 2, ...; lane 0..31 -> 8 elements j0 = lane * 8.
template <int MT>
__device__ __forceinline__ void exact_s8_bp_half_dot_mt(
    const uint8_t* __restrict__ w_bp, int32_t V, int32_t K, int32_t row,
    const float* __restrict__ X, int32_t m_cnt, int part, int lane,
    float (&acc)[MT]) {
    const int nsb = K >> 8;
    const uint8_t* __restrict__ plane_hi = w_bp;
    const uint8_t* __restrict__ plane_lo = w_bp + static_cast<size_t>(V) * nsb * 134u;

    const int g = lane >> 3;
    const int sub = (lane >> 1) & 3;
    const int hi = lane & 1;
    const int j0 = lane << 3;

    const int n_full = V >> 4;
    const bool is_full = (row < (n_full << 4));
    const int rem = V - (n_full << 4);
    const int rl = is_full ? (row & 15) : (row - (n_full << 4));
    const int rt = row >> 4;

    const uint8_t* hi_base = is_full
        ? (plane_hi + static_cast<size_t>(rt) * nsb * 2144u)
        : (plane_hi + static_cast<size_t>(n_full) * nsb * 2144u);
    const uint8_t* lo_row = plane_lo + static_cast<size_t>(row) * nsb * 128u;

#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int sb = part; sb < nsb; sb += 2) {
        uint16_t d16;
        uint8_t sc_b;
        uint32_t uh_p4;
        if (is_full) {
            const uint8_t* tile = hi_base + static_cast<size_t>(sb) * 2144u;
            d16 = ld_u16(tile + rl * 2);
            sc_b = tile[32 + rl * 4 + g];
            uh_p4 = ld_u32(tile + 96 + g * 512 + (hi * 16 + rl) * 16 + sub * 4);
        } else {
            const uint8_t* tile = hi_base + static_cast<size_t>(sb) * rem * 134u;
            d16 = ld_u16(tile + rl * 2);
            sc_b = tile[rem * 2 + rl * 4 + g];
            uh_p4 = ld_u32(tile + rem * 6 + static_cast<size_t>(rl) * 128 + (j0 >> 1));
        }
        const uint32_t lo_p4 = ld_u32(lo_row + static_cast<size_t>(sb) * 128u + (j0 >> 1));

        const uint32_t u_ev = uh_p4 & 0x0F0F0F0Fu;
        const uint32_t u_od = (uh_p4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t l_ev = lo_p4 & 0x0F0F0F0Fu;
        const uint32_t l_od = (lo_p4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t q_ev = ((u_ev << 4) | l_ev) ^ 0x80808080u;
        const uint32_t q_od = ((u_od << 4) | l_od) ^ 0x80808080u;

        const float q0 = static_cast<float>(static_cast<int8_t>(q_ev & 0xFFu));
        const float q1 = static_cast<float>(static_cast<int8_t>(q_od & 0xFFu));
        const float q2 = static_cast<float>(static_cast<int8_t>((q_ev >> 8) & 0xFFu));
        const float q3 = static_cast<float>(static_cast<int8_t>((q_od >> 8) & 0xFFu));
        const float q4 = static_cast<float>(static_cast<int8_t>((q_ev >> 16) & 0xFFu));
        const float q5 = static_cast<float>(static_cast<int8_t>((q_od >> 16) & 0xFFu));
        const float q6 = static_cast<float>(static_cast<int8_t>((q_ev >> 24) & 0xFFu));
        const float q7 = static_cast<float>(static_cast<int8_t>((q_od >> 24) & 0xFFu));

        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
        const int x_off = sb * 256 + j0;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < m_cnt) {
                const float* xt = X + static_cast<size_t>(m) * K + x_off;
                const float4 xa = *reinterpret_cast<const float4*>(xt);
                const float4 xb = *reinterpret_cast<const float4*>(xt + 4);
                const float s = q0 * xa.x + q1 * xa.y + q2 * xa.z + q3 * xa.w
                              + q4 * xb.x + q5 * xb.y + q6 * xb.z + q7 * xb.w;
                acc[m] += eff * s;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < m_cnt) acc[m] = wave32_sum(acc[m]);
    }
}

__device__ __forceinline__ float exact_s8_bp_half_dot(
    const uint8_t* __restrict__ w_bp, int32_t V, int32_t K, int32_t row,
    const float* __restrict__ x_tok, int part, int lane) {
    float acc[1];
    exact_s8_bp_half_dot_mt<1>(w_bp, V, K, row, x_tok, 1, part, lane, acc);
    return acc[0];
}

__device__ __forceinline__ float vhead_plane_hi_row_midpoint_dot(
    const uint8_t* __restrict__ w_bp, int32_t V, int32_t K, int32_t row,
    const float* __restrict__ x_tok, int lane) {
    const int nsb = K >> 8;
    const uint8_t* __restrict__ plane_hi = w_bp;
    const int g = lane >> 3;
    const int sub = (lane >> 1) & 3;
    const int hi = lane & 1;
    const int j0 = lane << 3;
    const int n_full = V >> 4;
    const bool is_full = (row < (n_full << 4));
    const int rem = V - (n_full << 4);
    const int rl = is_full ? (row & 15) : (row - (n_full << 4));
    const int rt = row >> 4;
    const uint8_t* hi_base = is_full
        ? (plane_hi + static_cast<size_t>(rt) * nsb * 2144u)
        : (plane_hi + static_cast<size_t>(n_full) * nsb * 2144u);

    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        uint16_t d16;
        uint8_t sc_b;
        uint32_t uh_p4;
        if (is_full) {
            const uint8_t* tile = hi_base + static_cast<size_t>(sb) * 2144u;
            d16 = ld_u16(tile + rl * 2);
            sc_b = tile[32 + rl * 4 + g];
            uh_p4 = ld_u32(tile + 96 + g * 512 + (hi * 16 + rl) * 16 + sub * 4);
        } else {
            const uint8_t* tile = hi_base + static_cast<size_t>(sb) * rem * 134u;
            d16 = ld_u16(tile + rl * 2);
            sc_b = tile[rem * 2 + rl * 4 + g];
            uh_p4 = ld_u32(tile + rem * 6 + static_cast<size_t>(rl) * 128 + (j0 >> 1));
        }
        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
        const float* xt = x_tok + sb * 256 + j0;
        const float4 xa = *reinterpret_cast<const float4*>(xt);
        const float4 xb = *reinterpret_cast<const float4*>(xt + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int uh = static_cast<int>((uh_p4 >> (4 * k)) & 0xFu);
            const float qw = static_cast<float>((uh - 8) * 16) + 7.5f;
            s = fmaf(qw, xs[k], s);
        }
        acc = fmaf(eff, s, acc);
    }
    return wave32_sum(acc);
}

extern "C" {

// Stage 0: Per-token 2-slice INT8 quant + exact Cauchy-Schwarz residual bounds (generalized K % 256 == 0).
__global__ void __launch_bounds__(256) k_vhead_bp_prep_tc(
    uint64_t x_addr, int32_t N, int32_t V, int32_t K,
    uint64_t xq1_addr, uint64_t xq2_addr, uint64_t xs_addr,
    uint64_t p_pos_addr, uint64_t p_neg_addr,
    uint64_t seed_pack_addr, uint64_t max_lb_addr,
    uint64_t surv_cnt_addr, uint64_t part_ctr_addr,
    uint64_t seed_buckets_or_zero_addr) {
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    int8_t* __restrict__ xq1 = reinterpret_cast<int8_t*>(xq1_addr);
    int8_t* __restrict__ xq2 = reinterpret_cast<int8_t*>(xq2_addr);
    float* __restrict__ xs = reinterpret_cast<float*>(xs_addr);
    float* __restrict__ p_pos = reinterpret_cast<float*>(p_pos_addr);
    float* __restrict__ p_neg = reinterpret_cast<float*>(p_neg_addr);
    unsigned long long* __restrict__ seed_pack = reinterpret_cast<unsigned long long*>(seed_pack_addr);
    unsigned int* __restrict__ max_lb = reinterpret_cast<unsigned int*>(max_lb_addr);
    int32_t* __restrict__ surv_cnt = reinterpret_cast<int32_t*>(surv_cnt_addr);
    unsigned int* __restrict__ part_ctr = reinterpret_cast<unsigned int*>(part_ctr_addr);
    unsigned long long* __restrict__ seed_buckets = reinterpret_cast<unsigned long long*>(seed_buckets_or_zero_addr);

    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = K >> 6;
    const float* xt = x + static_cast<size_t>(tok) * K;

    for (int g = warp; g < ng; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
        float sp = (v.x > 0.0f ? v.x : 0.0f) + (v.y > 0.0f ? v.y : 0.0f);
        float sn = (v.x < 0.0f ? -v.x : 0.0f) + (v.y < 0.0f ? -v.y : 0.0f);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            am = fmaxf(am, __shfl_xor(am, o, 32));
            sp += __shfl_xor(sp, o, 32);
            sn += __shfl_xor(sn, o, 32);
        }
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const float u0 = v.x * inv, u1 = v.y * inv;
        const int r0 = vhead_clamp_127(u0), r1 = vhead_clamp_127(u1);
        const int d0 = vhead_clamp_127((u0 - static_cast<float>(r0)) * 254.0f);
        const int d1 = vhead_clamp_127((u1 - static_cast<float>(r1)) * 254.0f);
        const uint32_t h1 = (static_cast<uint32_t>(r0) & 0xFFu) | ((static_cast<uint32_t>(r1) & 0xFFu) << 8);
        const uint32_t h2 = (static_cast<uint32_t>(d0) & 0xFFu) | ((static_cast<uint32_t>(d1) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(xq1 + static_cast<size_t>(tok) * K + g * 64 + lane * 2) = static_cast<uint16_t>(h1);
        *reinterpret_cast<uint16_t*>(xq2 + static_cast<size_t>(tok) * K + g * 64 + lane * 2) = static_cast<uint16_t>(h2);

        const float sc = am * (1.0f / (127.0f * 254.0f));
        const float xh0 = sc * fmaf(254.0f, static_cast<float>(r0), static_cast<float>(d0));
        const float xh1 = sc * fmaf(254.0f, static_cast<float>(r1), static_cast<float>(d1));
        float qerr = 128.0f * (fabsf(v.x - xh0) + fabsf(v.y - xh1));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) qerr += __shfl_xor(qerr, o, 32);
        if (lane == 0) {
            const float margin = qerr + 1e-3f * am;
            xs[static_cast<size_t>(tok) * ng + g] = 16.0f * sc;
            p_pos[static_cast<size_t>(tok) * ng + g] = 15.0f * sp + margin;
            p_neg[static_cast<size_t>(tok) * ng + g] = 15.0f * sn + margin;
        }
    }
    if (seed_buckets && threadIdx.x < 64) {
        seed_buckets[static_cast<size_t>(tok) * 64 + threadIdx.x] = 0ULL;
    }
    if (threadIdx.x == 0) {
        seed_pack[tok] = (static_cast<unsigned long long>(ordered_u32_from_f32(-3.402823e38f)) << 32) |
                         static_cast<unsigned long long>(static_cast<uint32_t>(V - 1));
        max_lb[tok] = ordered_u32_from_f32(-3.402823e38f);
        surv_cnt[tok] = 0;
        part_ctr[tok] = 0u;
    }
}

// Stage 1: Single-pass gfx1201 Wave32 16x16x16 INT8 WMMA Plane-Hi scan for nv in [1..16].
// Grid: ((V + 63) / 64), Block: 128 (4 waves x 16 rows). Seeds seed_pack via midpoint u + 0.5*(eh - el).
__global__ void __launch_bounds__(128) k_vhead_bp_stage1_tc(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xq2_addr, uint64_t xs_addr,
    uint64_t p_pos_addr, uint64_t p_neg_addr, int32_t V, int32_t K, int32_t nv,
    uint64_t ub_out_addr, uint64_t seed_pack_addr, uint64_t max_lb_addr,
    uint64_t seed_buckets_or_zero_addr) {
    const uint8_t* __restrict__ plane_hi = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const int8_t* __restrict__ xq1 = reinterpret_cast<const int8_t*>(xq1_addr);
    const int8_t* __restrict__ xq2 = reinterpret_cast<const int8_t*>(xq2_addr);
    const float* __restrict__ xs = reinterpret_cast<const float*>(xs_addr);
    const float* __restrict__ p_pos = reinterpret_cast<const float*>(p_pos_addr);
    const float* __restrict__ p_neg = reinterpret_cast<const float*>(p_neg_addr);
    float* __restrict__ ub_out = reinterpret_cast<float*>(ub_out_addr);
    unsigned long long* __restrict__ seed_pack = reinterpret_cast<unsigned long long*>(seed_pack_addr);
    unsigned int* __restrict__ max_lb = reinterpret_cast<unsigned int*>(max_lb_addr);
    unsigned long long* __restrict__ seed_buckets = reinterpret_cast<unsigned long long*>(seed_buckets_or_zero_addr);

    __shared__ __attribute__((aligned(8))) int8_t s_x1[16][VHEAD_ACT_ROW_PAD];
    __shared__ __attribute__((aligned(8))) int8_t s_x2[16][VHEAD_ACT_ROW_PAD];
    __shared__ float s_xs[16][4];
    __shared__ float s_pp[16][4];
    __shared__ float s_pn[16][4];
    __shared__ float s_bmid[4][2][16];
    __shared__ int   s_br[4][2][16];
    __shared__ float s_blb[4][2][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int rt = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row0 = rt * 16;
    const int nsb = K >> 8;
    const int ng = K >> 6;
    const int n_full = V >> 4;
    const int rem = V & 15;
    const bool is_full = (rt < n_full);
    const bool is_tail = (rt == n_full && rem > 0);

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= nv) {
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = make_uint2(0u, 0u);
        }
    }

    float u[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float eh[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float el[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = 0; sb < nsb; ++sb) {
        for (int i = tid; i < nv * 16; i += 128) {
            const int xt = i >> 4;
            const int c16 = i & 15;
            const size_t xo = static_cast<size_t>(xt) * K + sb * 256 + c16 * 16;
            const uint4 a0 = *reinterpret_cast<const uint4*>(xq1 + xo);
            const uint4 b0 = *reinterpret_cast<const uint4*>(xq2 + xo);
            *reinterpret_cast<uint2*>(&s_x1[xt][c16 * 16 + 0]) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(&s_x1[xt][c16 * 16 + 8]) = make_uint2(a0.z, a0.w);
            *reinterpret_cast<uint2*>(&s_x2[xt][c16 * 16 + 0]) = make_uint2(b0.x, b0.y);
            *reinterpret_cast<uint2*>(&s_x2[xt][c16 * 16 + 8]) = make_uint2(b0.z, b0.w);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g = tid & 3;
            const int gi = sb * 4 + g;
            s_xs[xt][g] = (xt < nv) ? xs[static_cast<size_t>(xt) * ng + gi] : 0.0f;
            s_pp[xt][g] = (xt < nv) ? p_pos[static_cast<size_t>(xt) * ng + gi] : 0.0f;
            s_pn[xt][g] = (xt < nv) ? p_neg[static_cast<size_t>(xt) * ng + gi] : 0.0f;
        }
        sync_lds();

        if (is_full) {
            const uint8_t* tile = plane_hi + (static_cast<size_t>(rt) * nsb + sb) * 2144u;
            const uint4 d_raw = ld_u128(tile + hi * 16);
            const uint4 sc_raw0 = ld_u128(tile + 32 + hi * 32);
            const uint4 sc_raw1 = ld_u128(tile + 48 + hi * 32);
            const uint32_t dw[4] = {d_raw.x, d_raw.y, d_raw.z, d_raw.w};
            const uint32_t sw[8] = {sc_raw0.x, sc_raw0.y, sc_raw0.z, sc_raw0.w,
                                    sc_raw1.x, sc_raw1.y, sc_raw1.z, sc_raw1.w};

#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const uint4 pk = ld_u128(tile + 96 + g * 512 + lane * 16);
                const uint32_t pkw[4] = {pk.x, pk.y, pk.z, pk.w};
                iv8 d0 = iv8_zero();
                iv8 d1 = iv8_zero();
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t psub = pkw[sub];
                    const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                    const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                    const iv2 a = {static_cast<int>(w0), static_cast<int>(w1)};
                    const int ko = g * 64 + sub * 16 + hi * 8;
                    const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                    const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                    d0 = wmma_i8(a, iv2{b1v.x, b1v.y}, d0);
                    d1 = wmma_i8(a, iv2{b2v.x, b2v.y}, d1);
                }
                const float c_xs = s_xs[l16][g];
                const float pp = s_pp[l16][g];
                const float pn = s_pn[l16][g];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint16_t d16 = static_cast<uint16_t>((dw[k >> 1] >> (16 * (k & 1))) & 0xFFFFu);
                    const uint8_t sc_b = static_cast<uint8_t>((sw[k] >> (8 * g)) & 0xFFu);
                    const float sc = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
                    const float f = fmaf(254.0f, static_cast<float>(d0[k]), static_cast<float>(d1[k]));
                    u[k] = fmaf(sc * c_xs, f, u[k]);
                    const float asc = fabsf(sc);
                    const bool pos = (sc >= 0.0f);
                    eh[k] = fmaf(asc, pos ? pp : pn, eh[k]);
                    el[k] = fmaf(asc, pos ? pn : pp, el[k]);
                }
            }
        } else if (is_tail) {
            const uint8_t* tile = plane_hi + static_cast<size_t>(n_full) * nsb * 2144u +
                                  static_cast<size_t>(sb) * rem * 134u;
            const uint8_t* row_uh = (l16 < rem) ? (tile + rem * 6 + static_cast<size_t>(l16) * 128u) : nullptr;
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                iv8 d0 = iv8_zero();
                iv8 d1 = iv8_zero();
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t psub = row_uh ? ld_u32(row_uh + g * 32 + sub * 8 + hi * 4) : 0u;
                    const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                    const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                    const iv2 a = {static_cast<int>(w0), static_cast<int>(w1)};
                    const int ko = g * 64 + sub * 16 + hi * 8;
                    const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                    const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                    d0 = wmma_i8(a, iv2{b1v.x, b1v.y}, d0);
                    d1 = wmma_i8(a, iv2{b2v.x, b2v.y}, d1);
                }
                const float c_xs = s_xs[l16][g];
                const float pp = s_pp[l16][g];
                const float pn = s_pn[l16][g];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int rl = 8 * hi + k;
                    if (rl < rem) {
                        const uint16_t d16 = ld_u16(tile + rl * 2);
                        const uint8_t sc_b = tile[rem * 2 + rl * 4 + g];
                        const float sc = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
                        const float f = fmaf(254.0f, static_cast<float>(d0[k]), static_cast<float>(d1[k]));
                        u[k] = fmaf(sc * c_xs, f, u[k]);
                        const float asc = fabsf(sc);
                        const bool pos = (sc >= 0.0f);
                        eh[k] = fmaf(asc, pos ? pp : pn, eh[k]);
                        el[k] = fmaf(asc, pos ? pn : pp, el[k]);
                    }
                }
            }
        }
        if (sb + 1 < nsb) sync_lds();
    }

    float best_mid = -3.402823e38f;
    int best_r = V;
    float best_lb = -3.402823e38f;
    if (l16 < nv && (is_full || is_tail)) {
        float* ub_row = ub_out + static_cast<size_t>(l16) * V;
        const int rbase = row0 + 8 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = rbase + k;
            if (r < V) {
                const float uv = u[k];
                const float ehv = eh[k];
                const float elv = el[k];
                const float ubv = uv + ehv;
                const float lbv = uv - elv;
                const float midv = uv + 0.5f * (ehv - elv);
                ub_row[r] = ubv;
                if (midv > best_mid || (midv == best_mid && r < best_r)) {
                    best_mid = midv;
                    best_r = r;
                }
                if (lbv > best_lb) best_lb = lbv;
            }
        }
    }
    s_bmid[wave][hi][l16] = best_mid;
    s_br[wave][hi][l16] = best_r;
    s_blb[wave][hi][l16] = best_lb;
    sync_lds();

    if (tid < nv) {
        const int tok = tid;
        float bm = -3.402823e38f;
        int br = V;
        float blb = -3.402823e38f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float mv = s_bmid[w][h][tok];
                const int rv = s_br[w][h][tok];
                const float lv = s_blb[w][h][tok];
                if (rv < V && (br >= V || mv > bm || (mv == bm && rv < br))) {
                    bm = mv;
                    br = rv;
                }
                if (lv > blb) blb = lv;
            }
        }
        if (br < V) {
            const unsigned long long pack =
                (static_cast<unsigned long long>(ordered_u32_from_f32(bm)) << 32) |
                static_cast<unsigned long long>(static_cast<uint32_t>((V - 1) - br));
            if (seed_pack) atomicMax(&seed_pack[tok], pack);
            if (seed_buckets) atomicMax(&seed_buckets[static_cast<size_t>(tok) * 64 + (blockIdx.x & 63u)], pack);
        }
        if (max_lb) atomicMax(&max_lb[tok], ordered_u32_from_f32(blb));
    }
}

// Stage 1.5: Exact S8_K dot on Stage-1 midpoint seed row to establish certified threshold + best_pack.
__global__ void __launch_bounds__(64) k_vhead_bp_seed_exact(
    uint64_t w_bp_addr, uint64_t x_addr, uint64_t seed_pack_addr, uint64_t max_lb_addr,
    int32_t N, int32_t V, int32_t K, uint64_t thresh_addr, uint64_t best_pack_addr) {
    __shared__ float s_part[2];
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const unsigned long long* __restrict__ seed_pack = reinterpret_cast<const unsigned long long*>(seed_pack_addr);
    const unsigned int* __restrict__ max_lb = reinterpret_cast<const unsigned int*>(max_lb_addr);
    float* __restrict__ thresh = reinterpret_cast<float*>(thresh_addr);
    unsigned long long* __restrict__ best_pack = reinterpret_cast<unsigned long long*>(best_pack_addr);

    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int part = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int r = (V - 1) - static_cast<int>(static_cast<uint32_t>(seed_pack[tok] & 0xFFFFFFFFull));
    if (r < 0 || r >= V) r = 0;
    const float hacc = exact_s8_bp_half_dot(w_bp, V, K, r, x + static_cast<size_t>(tok) * K, part, lane);
    if (lane == 0) s_part[part] = hacc;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float ex = s_part[0] + s_part[1];
        const float lb = ordered_u32_to_f32(max_lb[tok]);
        const float best = fmaxf(ex, lb);
        const float guard = 1e-4f * fabsf(best) + 1e-4f;
        thresh[tok] = best - guard;
        best_pack[tok] = (static_cast<unsigned long long>(ordered_u32_from_f32(ex)) << 32) |
                         static_cast<unsigned long long>(static_cast<uint32_t>((V - 1) - r));
    }
}

// Stage 2a: Compact survivor rows with ub[tok][r] >= thresh[tok] into surv_idx[tok][0..cnt-1].
__global__ void __launch_bounds__(256) k_vhead_bp_filter(
    uint64_t ub_addr, uint64_t thresh_addr, int32_t V, int32_t max_surv,
    uint64_t surv_idx_addr, uint64_t surv_cnt_addr) {
    const float* __restrict__ ub = reinterpret_cast<const float*>(ub_addr);
    const float* __restrict__ thresh = reinterpret_cast<const float*>(thresh_addr);
    int32_t* __restrict__ surv_idx = reinterpret_cast<int32_t*>(surv_idx_addr);
    int32_t* __restrict__ surv_cnt = reinterpret_cast<int32_t*>(surv_cnt_addr);

    const int tok = blockIdx.y;
    const int r = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const float th = thresh[tok];
    const bool keep = (r < V) && (ub[static_cast<size_t>(tok) * V + r] >= th);
    const uint64_t mask = __ballot(keep ? 1 : 0);
    if (mask == 0ULL) return;
    const int lane = threadIdx.x & 31;
    const int n_warp = static_cast<int>(__popcll(mask));
    int base = 0;
    if (lane == 0) base = atomicAdd(&surv_cnt[tok], n_warp);
    base = __shfl(base, 0, 32);
    if (keep) {
        const int off = static_cast<int>(__popcll(mask & ((1ULL << lane) - 1ULL)));
        const int pos = base + off;
        if (pos < max_surv) surv_idx[static_cast<size_t>(tok) * max_surv + pos] = r;
    }
}

// Stage 2b: Fixed-grid 64 x N exact S8_K evaluation over survivors -> certified bit-exact argmax.
__global__ void __launch_bounds__(128) k_vhead_bp_stage2_exact(
    uint64_t w_bp_addr, uint64_t x_addr, uint64_t surv_idx_addr, uint64_t surv_cnt_addr,
    uint64_t best_pack_addr, uint64_t part_ctr_addr, int32_t V, int32_t K, int32_t max_surv,
    uint64_t argmax_out_addr) {
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const int32_t* __restrict__ surv_idx = reinterpret_cast<const int32_t*>(surv_idx_addr);
    const int32_t* __restrict__ surv_cnt = reinterpret_cast<const int32_t*>(surv_cnt_addr);
    unsigned long long* __restrict__ best_pack = reinterpret_cast<unsigned long long*>(best_pack_addr);
    unsigned int* __restrict__ part_ctr = reinterpret_cast<unsigned int*>(part_ctr_addr);
    int32_t* __restrict__ argmax_out = reinterpret_cast<int32_t*>(argmax_out_addr);

    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;
    const int part = warp & 1;

    const int raw_cnt = surv_cnt[tok];
    const bool overflow = (raw_cnt > max_surv);
    const int total = overflow ? V : raw_cnt;
    const int32_t* sidx = surv_idx + static_cast<size_t>(tok) * max_surv;
    const float* x_tok = x + static_cast<size_t>(tok) * K;

    __shared__ float s_part[2][2];
    __shared__ float s_bv[2];
    __shared__ int   s_bi[2];

    float best_v = -3.402823e38f;
    int best_i = V;

    const int stride = nb * 2;
    for (int base = b * 2; base < total; base += stride) {
        const int idx = base + rslot;
        const bool active = (idx < total);
        const int r = active ? (overflow ? idx : sidx[idx]) : 0;
        if (active) {
            const float hacc = exact_s8_bp_half_dot(w_bp, V, K, r, x_tok, part, lane);
            if (lane == 0) s_part[rslot][part] = hacc;
        }
        __syncthreads();
        if (active && part == 0 && lane == 0) {
            const float val = s_part[rslot][0] + s_part[rslot][1];
            if (best_i >= V || val > best_v || (val == best_v && r < best_i)) {
                best_v = val;
                best_i = r;
            }
        }
        __syncthreads();
    }

    if (part == 0 && lane == 0) {
        s_bv[rslot] = best_v;
        s_bi[rslot] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_bv[0];
        int bi = s_bi[0];
        if (s_bi[1] < V && (bi >= V || s_bv[1] > bv || (s_bv[1] == bv && s_bi[1] < bi))) {
            bv = s_bv[1];
            bi = s_bi[1];
        }
        if (bi < V) {
            const unsigned long long pack =
                (static_cast<unsigned long long>(ordered_u32_from_f32(bv)) << 32) |
                static_cast<unsigned long long>(static_cast<uint32_t>((V - 1) - bi));
            atomicMax(&best_pack[tok], pack);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (__hip_atomic_fetch_add(&part_ctr[tok], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            static_cast<unsigned int>(nb - 1)) {
            const unsigned long long win = __hip_atomic_load(&best_pack[tok], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            argmax_out[tok] = (V - 1) - static_cast<int>(static_cast<uint32_t>(win & 0xFFFFFFFFull));
            part_ctr[tok] = 0u;
        }
    }
}

// ---- Exact Full-V Top-3 Seed & Stage 2b ----
__global__ void __launch_bounds__(256) k_vhead_bp_seed_top3_exact(
    uint64_t w_bp_addr, uint64_t x_addr, uint64_t seed_buckets_addr,
    int32_t N, int32_t V, int32_t K, uint64_t thresh_addr) {
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const unsigned long long* __restrict__ seed_buckets = reinterpret_cast<const unsigned long long*>(seed_buckets_addr);
    float* __restrict__ thresh = reinterpret_cast<float*>(thresh_addr);

    const int tok = blockIdx.x;
    if (tok >= N) return;
    __shared__ int s_rows[64];
    __shared__ float s_ex[64];
    __shared__ int s_n_seeds;
    __shared__ float s_p[4][2];

    if (threadIdx.x == 0) {
        int cnt = 0;
        const unsigned long long* sbk = seed_buckets + static_cast<size_t>(tok) * 64;
        for (int i = 0; i < 64; ++i) {
            const unsigned long long pk = sbk[i];
            if (pk == 0ULL) continue;
            const int r = (V - 1) - static_cast<int>(static_cast<uint32_t>(pk & 0xFFFFFFFFull));
            if (r < 0 || r >= V) continue;
            bool dup = false;
            for (int j = 0; j < cnt; ++j) {
                if (s_rows[j] == r) { dup = true; break; }
            }
            if (!dup) s_rows[cnt++] = r;
        }
        s_n_seeds = cnt;
    }
    __syncthreads();

    const int n_seeds = s_n_seeds;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;
    const int part = warp & 1;
    const float* x_tok = x + static_cast<size_t>(tok) * K;

    for (int base = 0; base < n_seeds; base += 4) {
        const int idx = base + rslot;
        const bool active = (idx < n_seeds);
        if (active) {
            const float hacc = exact_s8_bp_half_dot(w_bp, V, K, s_rows[idx], x_tok, part, lane);
            if (lane == 0) s_p[rslot][part] = hacc;
        }
        __syncthreads();
        if (active && part == 0 && lane == 0) {
            s_ex[idx] = s_p[rslot][0] + s_p[rslot][1];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (n_seeds < 3 || V <= 256) {
            thresh[tok] = -3.402823e38f;
        } else {
            float top0 = -3.402823e38f, top1 = -3.402823e38f, top2 = -3.402823e38f;
            for (int i = 0; i < n_seeds; ++i) {
                const float v = s_ex[i];
                if (v > top0) { top2 = top1; top1 = top0; top0 = v; }
                else if (v > top1) { top2 = top1; top1 = v; }
                else if (v > top2) { top2 = v; }
            }
            const float guard = 1e-4f * fabsf(top2) + 1e-4f;
            thresh[tok] = top2 - guard;
        }
    }
}

__global__ void __launch_bounds__(128) k_vhead_bp_stage2_top3_exact(
    uint64_t w_bp_addr, uint64_t x_addr, uint64_t surv_idx_addr, uint64_t surv_cnt_addr,
    uint64_t part_v3_addr, uint64_t part_i3_addr, uint64_t part_ctr_addr,
    int32_t V, int32_t K, int32_t max_surv, uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const int32_t* __restrict__ surv_idx = reinterpret_cast<const int32_t*>(surv_idx_addr);
    const int32_t* __restrict__ surv_cnt = reinterpret_cast<const int32_t*>(surv_cnt_addr);
    uint32_t* __restrict__ part_v3_u = reinterpret_cast<uint32_t*>(part_v3_addr);
    int32_t* __restrict__ part_i3 = reinterpret_cast<int32_t*>(part_i3_addr);
    unsigned int* __restrict__ part_ctr = reinterpret_cast<unsigned int*>(part_ctr_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;
    const int part = warp & 1;

    const int raw_cnt = surv_cnt[tok];
    const bool overflow = (raw_cnt > max_surv);
    const int total = overflow ? V : raw_cnt;
    const int32_t* sidx = surv_idx + static_cast<size_t>(tok) * max_surv;
    const float* x_tok = x + static_cast<size_t>(tok) * K;

    __shared__ float s_part[2][2];
    __shared__ float s_tv[2][3];
    __shared__ int32_t s_ti[2][3];
    __shared__ bool s_last;

    float bv[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t bi[3] = {0x7fffffff, 0x7fffffff, 0x7fffffff};

    auto push3 = [](float (&tv)[3], int32_t (&ti)[3], float val, int32_t id) {
        if (id < 0 || id == 0x7fffffff) return;
        if (val > tv[0] || (val == tv[0] && id < ti[0])) {
            tv[2] = tv[1]; ti[2] = ti[1];
            tv[1] = tv[0]; ti[1] = ti[0];
            tv[0] = val; ti[0] = id;
        } else if (val > tv[1] || (val == tv[1] && id < ti[1])) {
            tv[2] = tv[1]; ti[2] = ti[1];
            tv[1] = val; ti[1] = id;
        } else if (val > tv[2] || (val == tv[2] && id < ti[2])) {
            tv[2] = val; ti[2] = id;
        }
    };

    const int stride = nb * 2;
    for (int base = b * 2; base < total; base += stride) {
        const int idx = base + rslot;
        const bool active = (idx < total);
        const int r = active ? (overflow ? idx : sidx[idx]) : 0;
        if (active) {
            const float hacc = exact_s8_bp_half_dot(w_bp, V, K, r, x_tok, part, lane);
            if (lane == 0) s_part[rslot][part] = hacc;
        }
        __syncthreads();
        if (active && part == 0 && lane == 0) {
            push3(bv, bi, s_part[rslot][0] + s_part[rslot][1], r);
        }
        __syncthreads();
    }

    if (part == 0 && lane == 0) {
        for (int k = 0; k < 3; ++k) {
            s_tv[rslot][k] = bv[k];
            s_ti[rslot][k] = bi[k];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tv[3] = {s_tv[0][0], s_tv[0][1], s_tv[0][2]};
        int32_t ti[3] = {s_ti[0][0], s_ti[0][1], s_ti[0][2]};
        for (int k = 0; k < 3; ++k) push3(tv, ti, s_tv[1][k], s_ti[1][k]);
        const size_t base_p = static_cast<size_t>(tok) * VHEAD_STAGE2_BLKS * 3u + static_cast<size_t>(b) * 3u;
        for (int k = 0; k < 3; ++k) {
            __hip_atomic_store(&part_v3_u[base_p + k], __builtin_bit_cast(uint32_t, tv[k]),
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&part_i3[base_p + k], ti[k],
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (__hip_atomic_fetch_add(&part_ctr[tok], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                  static_cast<unsigned int>(nb - 1));
    }
    __syncthreads();
    if (!s_last) return;

    if (threadIdx.x == 0) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        float tv[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t ti[3] = {0x7fffffff, 0x7fffffff, 0x7fffffff};
        const size_t tok_base = static_cast<size_t>(tok) * VHEAD_STAGE2_BLKS * 3u;
        for (int k = 0; k < nb * 3; ++k) {
            const uint32_t vu = __hip_atomic_load(&part_v3_u[tok_base + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const int32_t id = __hip_atomic_load(&part_i3[tok_base + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            push3(tv, ti, __builtin_bit_cast(float, vu), id);
        }
        for (int k = 0; k < 3; ++k) {
            out_vals[static_cast<size_t>(tok) * 3 + k] = (ti[k] == 0x7fffffff) ? -3.402823e38f : tv[k];
            out_ids[static_cast<size_t>(tok) * 3 + k] = (ti[k] == 0x7fffffff) ? -1 : ti[k];
        }
        part_ctr[tok] = 0u;
    }
}

// ---- Draft Top-3 Shortlist Plane-Hi Scan + Top-32 Exact S8_K Rescore ----
__global__ void __launch_bounds__(256) k_vhead_bp_draft_quant(
    uint64_t x_rot_addr, int32_t ndraft, int32_t K,
    uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    uint64_t cand_v_addr, uint64_t cand_i_addr, int32_t cand_stride) {
    const float* __restrict__ x_rot = reinterpret_cast<const float*>(x_rot_addr);
    int8_t* __restrict__ xq1 = reinterpret_cast<int8_t*>(xq1_addr);
    float* __restrict__ xs = reinterpret_cast<float*>(xs_addr);
    float* __restrict__ xbias = reinterpret_cast<float*>(xbias_addr);
    float* __restrict__ cand_v = reinterpret_cast<float*>(cand_v_addr);
    int32_t* __restrict__ cand_i = reinterpret_cast<int32_t*>(cand_i_addr);

    const int tok = blockIdx.x;
    if (tok >= ndraft) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = K >> 6;
    const float* xt = x_rot + static_cast<size_t>(tok) * K;
    for (int g = warp; g < ng; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
        float sum_v = v.x + v.y;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            am = fmaxf(am, __shfl_xor(am, o, 32));
            sum_v += __shfl_xor(sum_v, o, 32);
        }
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int r0 = vhead_clamp_127(v.x * inv);
        const int r1 = vhead_clamp_127(v.y * inv);
        const uint32_t h1 = (static_cast<uint32_t>(r0) & 0xFFu) | ((static_cast<uint32_t>(r1) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(xq1 + static_cast<size_t>(tok) * K + g * 64 + lane * 2) = static_cast<uint16_t>(h1);
        if (lane == 0) {
            xs[static_cast<size_t>(tok) * ng + g] = 16.0f * (am * (1.0f / 127.0f));
            xbias[static_cast<size_t>(tok) * ng + g] = 7.5f * sum_v;
        }
    }
    for (int i = threadIdx.x; i < cand_stride; i += 256) {
        cand_v[static_cast<size_t>(tok) * cand_stride + i] = -3.402823e38f;
        cand_i[static_cast<size_t>(tok) * cand_stride + i] = -1;
    }
}

__global__ void __launch_bounds__(128) k_vhead_bp_draft_scan_tc(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    int32_t V, int32_t K, int32_t shortlist_rows, int32_t nv,
    uint64_t cand_v_addr, uint64_t cand_i_addr, int32_t cand_stride) {
    const uint8_t* __restrict__ plane_hi = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const int8_t* __restrict__ xq1 = reinterpret_cast<const int8_t*>(xq1_addr);
    const float* __restrict__ xs = reinterpret_cast<const float*>(xs_addr);
    const float* __restrict__ xbias = reinterpret_cast<const float*>(xbias_addr);
    float* __restrict__ cand_v = reinterpret_cast<float*>(cand_v_addr);
    int32_t* __restrict__ cand_i = reinterpret_cast<int32_t*>(cand_i_addr);

    __shared__ __attribute__((aligned(8))) int8_t s_x1[16][VHEAD_ACT_ROW_PAD];
    __shared__ float s_xs[16][4];
    __shared__ float s_xb[16][4];
    __shared__ float s_tv[4][2][3][16];
    __shared__ int32_t s_ti[4][2][3][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int sn = (shortlist_rows < V) ? shortlist_rows : V;
    const int nsb = K >> 8;
    const int ng = K >> 6;
    const int n_full = V >> 4;
    const int rem = V & 15;
    const int n_tiles = (sn + 15) >> 4;

    float top_v[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t top_i[3] = {-1, -1, -1};

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= nv) *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
    }

    for (int rt = static_cast<int>(blockIdx.x) * 4 + wave; ; rt += VHEAD_DRAFT_BLKS * 4) {
        const int base_rt = rt - wave;
        if (base_rt >= n_tiles) break;
        const bool rt_active = (rt < n_tiles);
        const bool is_full = rt_active && (rt < n_full);
        const bool is_tail = rt_active && (rt == n_full && rem > 0);
        const int row0 = rt * 16;

        float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int sb = 0; sb < nsb; ++sb) {
            for (int i = tid; i < nv * 16; i += 128) {
                const int xt = i >> 4;
                const int c16 = i & 15;
                const size_t xo = static_cast<size_t>(xt) * K + sb * 256 + c16 * 16;
                const uint4 a0 = *reinterpret_cast<const uint4*>(xq1 + xo);
                *reinterpret_cast<uint2*>(&s_x1[xt][c16 * 16 + 0]) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(&s_x1[xt][c16 * 16 + 8]) = make_uint2(a0.z, a0.w);
            }
            if (tid < 64) {
                const int xt = tid >> 2;
                const int g = tid & 3;
                const int gi = sb * 4 + g;
                s_xs[xt][g] = (xt < nv) ? xs[static_cast<size_t>(xt) * ng + gi] : 0.0f;
                s_xb[xt][g] = (xt < nv) ? xbias[static_cast<size_t>(xt) * ng + gi] : 0.0f;
            }
            sync_lds();

            if (is_full) {
                const uint8_t* tile = plane_hi + (static_cast<size_t>(rt) * nsb + sb) * 2144u;
                const uint4 d_raw = ld_u128(tile + hi * 16);
                const uint4 sc_raw0 = ld_u128(tile + 32 + hi * 32);
                const uint4 sc_raw1 = ld_u128(tile + 48 + hi * 32);
                const uint32_t dw[4] = {d_raw.x, d_raw.y, d_raw.z, d_raw.w};
                const uint32_t sw[8] = {sc_raw0.x, sc_raw0.y, sc_raw0.z, sc_raw0.w,
                                        sc_raw1.x, sc_raw1.y, sc_raw1.z, sc_raw1.w};
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint4 pk = ld_u128(tile + 96 + g * 512 + lane * 16);
                    const uint32_t pkw[4] = {pk.x, pk.y, pk.z, pk.w};
                    iv8 d0 = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t psub = pkw[sub];
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                        const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][g * 64 + sub * 16 + hi * 8]);
                        d0 = wmma_i8(iv2{static_cast<int>(w0), static_cast<int>(w1)}, iv2{b1v.x, b1v.y}, d0);
                    }
                    const float c_xs = s_xs[l16][g];
                    const float c_xb = s_xb[l16][g];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint16_t d16 = static_cast<uint16_t>((dw[k >> 1] >> (16 * (k & 1))) & 0xFFFFu);
                        const uint8_t sc_b = static_cast<uint8_t>((sw[k] >> (8 * g)) & 0xFFu);
                        const float sc = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
                        u[k] = fmaf(sc, fmaf(c_xs, static_cast<float>(d0[k]), c_xb), u[k]);
                    }
                }
            } else if (is_tail) {
                const uint8_t* tile = plane_hi + static_cast<size_t>(n_full) * nsb * 2144u +
                                      static_cast<size_t>(sb) * rem * 134u;
                const uint8_t* row_uh = (l16 < rem) ? (tile + rem * 6 + static_cast<size_t>(l16) * 128u) : nullptr;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    iv8 d0 = iv8_zero();
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t psub = row_uh ? ld_u32(row_uh + g * 32 + sub * 8 + hi * 4) : 0u;
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                        const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][g * 64 + sub * 16 + hi * 8]);
                        d0 = wmma_i8(iv2{static_cast<int>(w0), static_cast<int>(w1)}, iv2{b1v.x, b1v.y}, d0);
                    }
                    const float c_xs = s_xs[l16][g];
                    const float c_xb = s_xb[l16][g];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int rl = 8 * hi + k;
                        if (rl < rem) {
                            const uint16_t d16 = ld_u16(tile + rl * 2);
                            const uint8_t sc_b = tile[rem * 2 + rl * 4 + g];
                            const float sc = fp16_bits_to_f32(d16) * (static_cast<float>(sc_b) * (1.0f / 255.0f));
                            u[k] = fmaf(sc, fmaf(c_xs, static_cast<float>(d0[k]), c_xb), u[k]);
                        }
                    }
                }
            }
            sync_lds();
        }
        if (rt_active && l16 < nv) {
            const int rbase = row0 + 8 * hi;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = rbase + k;
                if (r < sn) {
                    const float uv = u[k];
                    if (uv > top_v[0] || (uv == top_v[0] && r < top_i[0])) {
                        top_v[2] = top_v[1]; top_i[2] = top_i[1];
                        top_v[1] = top_v[0]; top_i[1] = top_i[0];
                        top_v[0] = uv; top_i[0] = r;
                    } else if (uv > top_v[1] || (uv == top_v[1] && r < top_i[1])) {
                        top_v[2] = top_v[1]; top_i[2] = top_i[1];
                        top_v[1] = uv; top_i[1] = r;
                    } else if (uv > top_v[2] || (uv == top_v[2] && r < top_i[2])) {
                        top_v[2] = uv; top_i[2] = r;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 3; ++m) {
        s_tv[wave][hi][m][l16] = top_v[m];
        s_ti[wave][hi][m][l16] = top_i[m];
    }
    sync_lds();
    if (tid < nv) {
        const int tok = tid;
        float bv[4] = {-3.402823e38f, -3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t bi[4] = {-1, -1, -1, -1};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    const float v = s_tv[w][h][m][tok];
                    const int32_t id = s_ti[w][h][m][tok];
                    if (id >= 0) {
                        if (v > bv[0] || (v == bv[0] && id < bi[0])) {
                            bv[3] = bv[2]; bi[3] = bi[2];
                            bv[2] = bv[1]; bi[2] = bi[1];
                            bv[1] = bv[0]; bi[1] = bi[0];
                            bv[0] = v; bi[0] = id;
                        } else if (v > bv[1] || (v == bv[1] && id < bi[1])) {
                            bv[3] = bv[2]; bi[3] = bi[2];
                            bv[2] = bv[1]; bi[2] = bi[1];
                            bv[1] = v; bi[1] = id;
                        } else if (v > bv[2] || (v == bv[2] && id < bi[2])) {
                            bv[3] = bv[2]; bi[3] = bi[2];
                            bv[2] = v; bi[2] = id;
                        } else if (v > bv[3] || (v == bv[3] && id < bi[3])) {
                            bv[3] = v; bi[3] = id;
                        }
                    }
                }
            }
        }
        const size_t base = static_cast<size_t>(tok) * cand_stride + static_cast<size_t>(blockIdx.x) * 4u;
        for (int m = 0; m < 4; ++m) {
            cand_v[base + m] = bv[m];
            cand_i[base + m] = bi[m];
        }
    }
}

__device__ __forceinline__ void vhead_insert_top4(
    float (&bv)[4], int32_t (&bi)[4], float v, int32_t id) {
    if (id < 0 || id == bi[0] || id == bi[1] || id == bi[2] || id == bi[3]) return;
    if (v > bv[0] || (v == bv[0] && id < bi[0])) {
        bv[3] = bv[2]; bi[3] = bi[2];
        bv[2] = bv[1]; bi[2] = bi[1];
        bv[1] = bv[0]; bi[1] = bi[0];
        bv[0] = v; bi[0] = id;
    } else if (v > bv[1] || (v == bv[1] && id < bi[1])) {
        bv[3] = bv[2]; bi[3] = bi[2];
        bv[2] = bv[1]; bi[2] = bi[1];
        bv[1] = v; bi[1] = id;
    } else if (v > bv[2] || (v == bv[2] && id < bi[2])) {
        bv[3] = bv[2]; bi[3] = bi[2];
        bv[2] = v; bi[2] = id;
    } else if (v > bv[3] || (v == bv[3] && id < bi[3])) {
        bv[3] = v; bi[3] = id;
    }
}

}  // extern "C"

template <bool IS_K3072>
__device__ void vhead_bp_draft_gemv_m1_impl(
    const uint8_t* __restrict__ plane_hi,
    const int8_t* __restrict__ xq1,
    const float* __restrict__ xs,
    const float* __restrict__ xbias,
    int32_t V, int32_t K, int32_t shortlist_rows,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nsb = IS_K3072 ? 12 : (K >> 8);
    const int sn = (shortlist_rows < V) ? shortlist_rows : V;
    const int n_full = V >> 4;
    const int rem = V & 15;
    const int n_tiles = (sn + 15) >> 4;

    __shared__ uint2 s_xq1[384];
    __shared__ float s_xs[48];
    __shared__ float s_xbias[48];
    if constexpr (IS_K3072) {
        if (tid < 192) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xq1 + tid * 16);
            s_xq1[tid * 2 + 0] = make_uint2(xv.x, xv.y);
            s_xq1[tid * 2 + 1] = make_uint2(xv.z, xv.w);
        }
        if (tid < 48) {
            s_xs[tid] = xs[tid];
            s_xbias[tid] = xbias[tid];
        }
        __syncthreads();
    }

    float top_v[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t top_i[3] = {-1, -1, -1};

    for (int rt = static_cast<int>(blockIdx.x) * 8 + wave; rt < n_tiles; rt += static_cast<int>(gridDim.x) * 8) {
        const bool is_full = (rt < n_full);
        const bool is_tail = (!is_full && rem > 0);
        const int r = rt * 16 + l16;
        float acc = 0.0f;

        if (is_full) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(rt) * nsb * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * 2144u;
                const uint16_t d16 = (hi == 0) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0) ? ld_u32(tile + 32 + l16 * 4) : 0u;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint4 pk = ld_u128(tile + 96 + g * 512 + lane * 16);
                    const uint32_t pkw[4] = {pk.x, pk.y, pk.z, pk.w};
                    int32_t idot = 0;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint2 xv;
                        if constexpr (IS_K3072) {
                            xv = s_xq1[x_sb + g * 8 + sub * 2];
                        } else {
                            xv = *reinterpret_cast<const uint2*>(
                                xq1 + sb * 256 + g * 64 + sub * 16 + hi * 8);
                        }
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] >> 16));
                        idot = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv.x), idot);
                        idot = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv.y), idot);
                    }
                    const int32_t d_tot = idot + __shfl_xor(idot, 16, 32);
                    if (hi == 0) {
                        const uint32_t sc_b = (sc4 >> (8 * g)) & 0xFFu;
                        const float sc = d_row * static_cast<float>(sc_b);
                        const float c_xs = IS_K3072 ? s_xs[gi_base + g] : xs[gi_base + g];
                        const float c_xb = IS_K3072 ? s_xbias[gi_base + g] : xbias[gi_base + g];
                        acc = fmaf(sc, fmaf(c_xs, static_cast<float>(d_tot), c_xb), acc);
                    }
                }
            }
        } else if (is_tail) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(n_full) * nsb * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * rem * 134u;
                const uint16_t d16 = (hi == 0 && l16 < rem) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0 && l16 < rem) ? ld_u32(tile + rem * 2 + l16 * 4) : 0u;
                const uint8_t* row_uh = (l16 < rem) ? (tile + rem * 6 + static_cast<size_t>(l16) * 128u) : nullptr;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    int32_t idot = 0;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint2 xv;
                        if constexpr (IS_K3072) {
                            xv = s_xq1[x_sb + g * 8 + sub * 2];
                        } else {
                            xv = *reinterpret_cast<const uint2*>(
                                xq1 + sb * 256 + g * 64 + sub * 16 + hi * 8);
                        }
                        const uint32_t psub = row_uh ? ld_u32(row_uh + g * 32 + sub * 8 + hi * 4) : 0u;
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                        idot = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv.x), idot);
                        idot = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv.y), idot);
                    }
                    const int32_t d_tot = idot + __shfl_xor(idot, 16, 32);
                    if (hi == 0 && l16 < rem) {
                        const uint32_t sc_b = (sc4 >> (8 * g)) & 0xFFu;
                        const float sc = d_row * static_cast<float>(sc_b);
                        const float c_xs = IS_K3072 ? s_xs[gi_base + g] : xs[gi_base + g];
                        const float c_xb = IS_K3072 ? s_xbias[gi_base + g] : xbias[gi_base + g];
                        acc = fmaf(sc, fmaf(c_xs, static_cast<float>(d_tot), c_xb), acc);
                    }
                }
            }
        }

        if (hi == 0 && r < sn) {
            if (acc > top_v[0] || (acc == top_v[0] && r < top_i[0])) {
                top_v[2] = top_v[1]; top_i[2] = top_i[1];
                top_v[1] = top_v[0]; top_i[1] = top_i[0];
                top_v[0] = acc; top_i[0] = r;
            } else if (acc > top_v[1] || (acc == top_v[1] && r < top_i[1])) {
                top_v[2] = top_v[1]; top_i[2] = top_i[1];
                top_v[1] = acc; top_i[1] = r;
            } else if (acc > top_v[2] || (acc == top_v[2] && r < top_i[2])) {
                top_v[2] = acc; top_i[2] = r;
            }
        }
    }

    float bv[4] = {
        (hi == 0) ? top_v[0] : -3.402823e38f,
        (hi == 0) ? top_v[1] : -3.402823e38f,
        (hi == 0) ? top_v[2] : -3.402823e38f,
        -3.402823e38f,
    };
    int32_t bi[4] = {
        (hi == 0) ? top_i[0] : -1,
        (hi == 0) ? top_i[1] : -1,
        (hi == 0) ? top_i[2] : -1,
        -1,
    };
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float ov = __shfl_xor(bv[m], off, 32);
            const int32_t oi = __shfl_xor(bi[m], off, 32);
            vhead_insert_top4(bv, bi, ov, oi);
        }
    }

    __shared__ float s_wv[8][3];
    __shared__ int32_t s_wi[8][3];
    if (lane < 3) {
        s_wv[wave][lane] = bv[lane];
        s_wi[wave][lane] = bi[lane];
    }
    __syncthreads();
    if (tid == 0) {
        float cv[4] = {-3.402823e38f, -3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t ci[4] = {-1, -1, -1, -1};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                vhead_insert_top4(cv, ci, s_wv[w][m], s_wi[w][m]);
            }
        }
        const size_t base = static_cast<size_t>(blockIdx.x) * 3u;
        for (int m = 0; m < 3; ++m) {
            cand_v[base + m] = cv[m];
            cand_i[base + m] = ci[m];
        }
    }
}

__device__ __forceinline__ bool bp_cand_better(float av, int32_t ai, float bv, int32_t bi) {
    if (ai == 0x7fffffff) return false;
    if (bi == 0x7fffffff) return true;
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void bp_cand_cswap(
    float& va, int32_t& ia, float& vb, int32_t& ib, bool want_better_at_a) {
    if (bp_cand_better(va, ia, vb, ib) != want_better_at_a) {
        const float tv = va; va = vb; vb = tv;
        const int32_t ti = ia; ia = ib; ib = ti;
    }
}

template <int K, int J>
__device__ __forceinline__ void bp_bitonic_steps(
    float (&tv)[4], int32_t (&ti)[4],
    float (&s_bv)[2][4][256], int32_t (&s_bi)[2][4][256], int& ping, int tid) {
    const bool dir = (((tid * 4) & K) == 0);
    if constexpr (J >= 128) {
        constexpr int thr_xor = J >> 2;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            s_bv[ping][m][tid] = tv[m];
            s_bi[ping][m][tid] = ti[m];
        }
        __syncthreads();
        const int partner = tid ^ thr_xor;
        const bool want_mine_better = (dir == ((tid & thr_xor) == 0));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float pv = s_bv[ping][m][partner];
            const int32_t pi = s_bi[ping][m][partner];
            if (want_mine_better ? bp_cand_better(pv, pi, tv[m], ti[m])
                                 : bp_cand_better(tv[m], ti[m], pv, pi)) {
                tv[m] = pv;
                ti[m] = pi;
            }
        }
        ping ^= 1;
    } else if constexpr (J >= 4) {
        constexpr int lane_xor = J >> 2;
        const bool want_mine_better = (dir == ((tid & lane_xor) == 0));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float pv = __shfl_xor(tv[m], lane_xor, 32);
            const int32_t pi = __shfl_xor(ti[m], lane_xor, 32);
            if (want_mine_better ? bp_cand_better(pv, pi, tv[m], ti[m])
                                 : bp_cand_better(tv[m], ti[m], pv, pi)) {
                tv[m] = pv;
                ti[m] = pi;
            }
        }
    } else if constexpr (J == 2) {
        bp_cand_cswap(tv[0], ti[0], tv[2], ti[2], dir);
        bp_cand_cswap(tv[1], ti[1], tv[3], ti[3], dir);
    } else {
        const bool dir2 = (K == 2) ? false : dir;
        bp_cand_cswap(tv[0], ti[0], tv[1], ti[1], dir);
        bp_cand_cswap(tv[2], ti[2], tv[3], ti[3], dir2);
    }
    if constexpr (J > 1) {
        bp_bitonic_steps<K, (J >> 1)>(tv, ti, s_bv, s_bi, ping, tid);
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_vhead_bp_draft_gemv_m1_k3072(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    int32_t V, int32_t K, int32_t shortlist_rows,
    uint64_t cand_v_addr, uint64_t cand_i_addr) {
    vhead_bp_draft_gemv_m1_impl<true>(
        reinterpret_cast<const uint8_t*>(w_bp_addr),
        reinterpret_cast<const int8_t*>(xq1_addr),
        reinterpret_cast<const float*>(xs_addr),
        reinterpret_cast<const float*>(xbias_addr),
        V, K, shortlist_rows,
        reinterpret_cast<float*>(cand_v_addr),
        reinterpret_cast<int32_t*>(cand_i_addr));
}

__global__ void __launch_bounds__(256) k_vhead_bp_draft_gemv_m2_k3072(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    int32_t V, int32_t K, int32_t shortlist_rows,
    uint64_t cand_v_addr, uint64_t cand_i_addr, int32_t cand_stride) {
    const uint8_t* __restrict__ plane_hi = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const int8_t* __restrict__ xq1 = reinterpret_cast<const int8_t*>(xq1_addr);
    const float* __restrict__ xs = reinterpret_cast<const float*>(xs_addr);
    const float* __restrict__ xbias = reinterpret_cast<const float*>(xbias_addr);
    float* __restrict__ cand_v = reinterpret_cast<float*>(cand_v_addr);
    int32_t* __restrict__ cand_i = reinterpret_cast<int32_t*>(cand_i_addr);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nsb = 12;
    const int sn = (shortlist_rows < V) ? shortlist_rows : V;
    const int n_full = V >> 4;
    const int rem = V & 15;
    const int n_tiles = (sn + 15) >> 4;

    __shared__ uint2 s_xq1[2][384];
    __shared__ float s_xs[2][48];
    __shared__ float s_xbias[2][48];
    if (tid < 192) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xq1 + static_cast<size_t>(b) * 3072u + tid * 16);
            s_xq1[b][tid * 2 + 0] = make_uint2(xv.x, xv.y);
            s_xq1[b][tid * 2 + 1] = make_uint2(xv.z, xv.w);
        }
    }
    if (tid < 48) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            s_xs[b][tid] = xs[b * 48 + tid];
            s_xbias[b][tid] = xbias[b * 48 + tid];
        }
    }
    __syncthreads();

    float top_v0[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t top_i0[3] = {-1, -1, -1};
    float top_v1[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t top_i1[3] = {-1, -1, -1};

    for (int rt = static_cast<int>(blockIdx.x) * 8 + wave; rt < n_tiles; rt += static_cast<int>(gridDim.x) * 8) {
        const bool is_full = (rt < n_full);
        const bool is_tail = (!is_full && rem > 0);
        const int r = rt * 16 + l16;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (is_full) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(rt) * 12u * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * 2144u;
                const uint16_t d16 = (hi == 0) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0) ? ld_u32(tile + 32 + l16 * 4) : 0u;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint4 pk = ld_u128(tile + 96 + g * 512 + lane * 16);
                    const uint32_t pkw[4] = {pk.x, pk.y, pk.z, pk.w};
                    int32_t idot0 = 0;
                    int32_t idot1 = 0;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint2 xv0 = s_xq1[0][x_sb + g * 8 + sub * 2];
                        const uint2 xv1 = s_xq1[1][x_sb + g * 8 + sub * 2];
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] >> 16));
                        idot0 = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv0.x), idot0);
                        idot0 = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv0.y), idot0);
                        idot1 = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv1.x), idot1);
                        idot1 = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv1.y), idot1);
                    }
                    const int32_t d_tot0 = idot0 + __shfl_xor(idot0, 16, 32);
                    const int32_t d_tot1 = idot1 + __shfl_xor(idot1, 16, 32);
                    if (hi == 0) {
                        const uint32_t sc_b = (sc4 >> (8 * g)) & 0xFFu;
                        const float sc = d_row * static_cast<float>(sc_b);
                        acc0 = fmaf(sc, fmaf(s_xs[0][gi_base + g], static_cast<float>(d_tot0), s_xbias[0][gi_base + g]), acc0);
                        acc1 = fmaf(sc, fmaf(s_xs[1][gi_base + g], static_cast<float>(d_tot1), s_xbias[1][gi_base + g]), acc1);
                    }
                }
            }
        } else if (is_tail) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(n_full) * 12u * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * rem * 134u;
                const uint16_t d16 = (hi == 0 && l16 < rem) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0 && l16 < rem) ? ld_u32(tile + rem * 2 + l16 * 4) : 0u;
                const uint8_t* row_uh = (l16 < rem) ? (tile + rem * 6 + static_cast<size_t>(l16) * 128u) : nullptr;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    int32_t idot0 = 0;
                    int32_t idot1 = 0;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint2 xv0 = s_xq1[0][x_sb + g * 8 + sub * 2];
                        const uint2 xv1 = s_xq1[1][x_sb + g * 8 + sub * 2];
                        const uint32_t psub = row_uh ? ld_u32(row_uh + g * 32 + sub * 8 + hi * 4) : 0u;
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
                        idot0 = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv0.x), idot0);
                        idot0 = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv0.y), idot0);
                        idot1 = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv1.x), idot1);
                        idot1 = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv1.y), idot1);
                    }
                    const int32_t d_tot0 = idot0 + __shfl_xor(idot0, 16, 32);
                    const int32_t d_tot1 = idot1 + __shfl_xor(idot1, 16, 32);
                    if (hi == 0 && l16 < rem) {
                        const uint32_t sc_b = (sc4 >> (8 * g)) & 0xFFu;
                        const float sc = d_row * static_cast<float>(sc_b);
                        acc0 = fmaf(sc, fmaf(s_xs[0][gi_base + g], static_cast<float>(d_tot0), s_xbias[0][gi_base + g]), acc0);
                        acc1 = fmaf(sc, fmaf(s_xs[1][gi_base + g], static_cast<float>(d_tot1), s_xbias[1][gi_base + g]), acc1);
                    }
                }
            }
        }

        if (hi == 0 && r < sn) {
            if (acc0 > top_v0[0] || (acc0 == top_v0[0] && r < top_i0[0])) {
                top_v0[2] = top_v0[1]; top_i0[2] = top_i0[1];
                top_v0[1] = top_v0[0]; top_i0[1] = top_i0[0];
                top_v0[0] = acc0; top_i0[0] = r;
            } else if (acc0 > top_v0[1] || (acc0 == top_v0[1] && r < top_i0[1])) {
                top_v0[2] = top_v0[1]; top_i0[2] = top_i0[1];
                top_v0[1] = acc0; top_i0[1] = r;
            } else if (acc0 > top_v0[2] || (acc0 == top_v0[2] && r < top_i0[2])) {
                top_v0[2] = acc0; top_i0[2] = r;
            }
            if (acc1 > top_v1[0] || (acc1 == top_v1[0] && r < top_i1[0])) {
                top_v1[2] = top_v1[1]; top_i1[2] = top_i1[1];
                top_v1[1] = top_v1[0]; top_i1[1] = top_i1[0];
                top_v1[0] = acc1; top_i1[0] = r;
            } else if (acc1 > top_v1[1] || (acc1 == top_v1[1] && r < top_i1[1])) {
                top_v1[2] = top_v1[1]; top_i1[2] = top_i1[1];
                top_v1[1] = acc1; top_i1[1] = r;
            } else if (acc1 > top_v1[2] || (acc1 == top_v1[2] && r < top_i1[2])) {
                top_v1[2] = acc1; top_i1[2] = r;
            }
        }
    }

    __shared__ float s_wv[2][8][3];
    __shared__ int32_t s_wi[2][8][3];
    float bv0[4] = {(hi == 0) ? top_v0[0] : -3.402823e38f, (hi == 0) ? top_v0[1] : -3.402823e38f, (hi == 0) ? top_v0[2] : -3.402823e38f, -3.402823e38f};
    int32_t bi0[4] = {(hi == 0) ? top_i0[0] : -1, (hi == 0) ? top_i0[1] : -1, (hi == 0) ? top_i0[2] : -1, -1};
    float bv1[4] = {(hi == 0) ? top_v1[0] : -3.402823e38f, (hi == 0) ? top_v1[1] : -3.402823e38f, (hi == 0) ? top_v1[2] : -3.402823e38f, -3.402823e38f};
    int32_t bi1[4] = {(hi == 0) ? top_i1[0] : -1, (hi == 0) ? top_i1[1] : -1, (hi == 0) ? top_i1[2] : -1, -1};
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            vhead_insert_top4(bv0, bi0, __shfl_xor(bv0[m], off, 32), __shfl_xor(bi0[m], off, 32));
            vhead_insert_top4(bv1, bi1, __shfl_xor(bv1[m], off, 32), __shfl_xor(bi1[m], off, 32));
        }
    }
    if (lane < 3) {
        s_wv[0][wave][lane] = bv0[lane];
        s_wi[0][wave][lane] = bi0[lane];
        s_wv[1][wave][lane] = bv1[lane];
        s_wi[1][wave][lane] = bi1[lane];
    }
    __syncthreads();
    if (tid < 2) {
        const int b = tid;
        float cv[4] = {-3.402823e38f, -3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t ci[4] = {-1, -1, -1, -1};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                vhead_insert_top4(cv, ci, s_wv[b][w][m], s_wi[b][w][m]);
            }
        }
        const size_t base = static_cast<size_t>(b) * cand_stride + static_cast<size_t>(blockIdx.x) * 3u;
        for (int m = 0; m < 3; ++m) {
            cand_v[base + m] = cv[m];
            cand_i[base + m] = ci[m];
        }
    }
}

__global__ void __launch_bounds__(256) k_vhead_bp_draft_gemv_m3_k3072(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    int32_t V, int32_t K, int32_t shortlist_rows,
    uint64_t cand_v_addr, uint64_t cand_i_addr, int32_t cand_stride) {
    const uint8_t* __restrict__ plane_hi = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const int8_t* __restrict__ xq1 = reinterpret_cast<const int8_t*>(xq1_addr);
    const float* __restrict__ xs = reinterpret_cast<const float*>(xs_addr);
    const float* __restrict__ xbias = reinterpret_cast<const float*>(xbias_addr);
    float* __restrict__ cand_v = reinterpret_cast<float*>(cand_v_addr);
    int32_t* __restrict__ cand_i = reinterpret_cast<int32_t*>(cand_i_addr);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nsb = 12;
    const int sn = (shortlist_rows < V) ? shortlist_rows : V;
    const int n_full = V >> 4;
    const int rem = V & 15;
    const int n_tiles = (sn + 15) >> 4;

    __shared__ uint2 s_xq1[3][384];
    __shared__ float s_xs[3][48];
    __shared__ float s_xbias[3][48];
    if (tid < 192) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xq1 + static_cast<size_t>(b) * 3072u + tid * 16);
            s_xq1[b][tid * 2 + 0] = make_uint2(xv.x, xv.y);
            s_xq1[b][tid * 2 + 1] = make_uint2(xv.z, xv.w);
        }
    }
    if (tid < 48) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            s_xs[b][tid] = xs[b * 48 + tid];
            s_xbias[b][tid] = xbias[b * 48 + tid];
        }
    }
    __syncthreads();

    float top_v[3][3];
    int32_t top_i[3][3];
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        top_v[b][0] = top_v[b][1] = top_v[b][2] = -3.402823e38f;
        top_i[b][0] = top_i[b][1] = top_i[b][2] = -1;
    }

    for (int rt = static_cast<int>(blockIdx.x) * 8 + wave; rt < n_tiles; rt += static_cast<int>(gridDim.x) * 8) {
        const bool is_full = (rt < n_full);
        const bool is_tail = (!is_full && rem > 0);
        const int r = rt * 16 + l16;
        float acc[3] = {0.0f, 0.0f, 0.0f};

        if (is_full) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(rt) * 12u * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * 2144u;
                const uint16_t d16 = (hi == 0) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0) ? ld_u32(tile + 32 + l16 * 4) : 0u;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint4 pk = ld_u128(tile + 96 + g * 512 + lane * 16);
                    const uint32_t pkw[4] = {pk.x, pk.y, pk.z, pk.w};
                    int32_t idot[3] = {0, 0, 0};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(pkw[sub] >> 16));
#pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            const uint2 xv = s_xq1[b][x_sb + g * 8 + sub * 2];
                            idot[b] = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv.x), idot[b]);
                            idot[b] = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv.y), idot[b]);
                        }
                    }
                    const int32_t d0 = idot[0] + __shfl_xor(idot[0], 16, 32);
                    const int32_t d1 = idot[1] + __shfl_xor(idot[1], 16, 32);
                    const int32_t d2 = idot[2] + __shfl_xor(idot[2], 16, 32);
                    if (hi == 0) {
                        const float sc = d_row * static_cast<float>((sc4 >> (8 * g)) & 0xFFu);
                        acc[0] = fmaf(sc, fmaf(s_xs[0][gi_base + g], static_cast<float>(d0), s_xbias[0][gi_base + g]), acc[0]);
                        acc[1] = fmaf(sc, fmaf(s_xs[1][gi_base + g], static_cast<float>(d1), s_xbias[1][gi_base + g]), acc[1]);
                        acc[2] = fmaf(sc, fmaf(s_xs[2][gi_base + g], static_cast<float>(d2), s_xbias[2][gi_base + g]), acc[2]);
                    }
                }
            }
        } else if (is_tail) {
            const uint8_t* tile_base = plane_hi + static_cast<size_t>(n_full) * 12u * 2144u;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb) * rem * 134u;
                const uint16_t d16 = (hi == 0 && l16 < rem) ? ld_u16(tile + l16 * 2) : 0u;
                const uint32_t sc4 = (hi == 0 && l16 < rem) ? ld_u32(tile + rem * 2 + l16 * 4) : 0u;
                const uint8_t* row_uh = (l16 < rem) ? (tile + rem * 6 + static_cast<size_t>(l16) * 128u) : nullptr;
                const float d_row = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                const int gi_base = sb * 4;
                const int x_sb = sb * 32 + hi;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    int32_t idot[3] = {0, 0, 0};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t psub = row_uh ? ld_u32(row_uh + g * 32 + sub * 8 + hi * 4) : 0u;
                        const uint32_t w0 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub & 0xFFFFu));
                        const uint32_t w1 = vhead_u16_to_s8x4(static_cast<uint16_t>(psub >> 16));
#pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            const uint2 xv = s_xq1[b][x_sb + g * 8 + sub * 2];
                            idot[b] = sdot4_i32(static_cast<int>(w0), static_cast<int>(xv.x), idot[b]);
                            idot[b] = sdot4_i32(static_cast<int>(w1), static_cast<int>(xv.y), idot[b]);
                        }
                    }
                    const int32_t d0 = idot[0] + __shfl_xor(idot[0], 16, 32);
                    const int32_t d1 = idot[1] + __shfl_xor(idot[1], 16, 32);
                    const int32_t d2 = idot[2] + __shfl_xor(idot[2], 16, 32);
                    if (hi == 0 && l16 < rem) {
                        const float sc = d_row * static_cast<float>((sc4 >> (8 * g)) & 0xFFu);
                        acc[0] = fmaf(sc, fmaf(s_xs[0][gi_base + g], static_cast<float>(d0), s_xbias[0][gi_base + g]), acc[0]);
                        acc[1] = fmaf(sc, fmaf(s_xs[1][gi_base + g], static_cast<float>(d1), s_xbias[1][gi_base + g]), acc[1]);
                        acc[2] = fmaf(sc, fmaf(s_xs[2][gi_base + g], static_cast<float>(d2), s_xbias[2][gi_base + g]), acc[2]);
                    }
                }
            }
        }

        if (hi == 0 && r < sn) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const float av = acc[b];
                if (av > top_v[b][0] || (av == top_v[b][0] && r < top_i[b][0])) {
                    top_v[b][2] = top_v[b][1]; top_i[b][2] = top_i[b][1];
                    top_v[b][1] = top_v[b][0]; top_i[b][1] = top_i[b][0];
                    top_v[b][0] = av; top_i[b][0] = r;
                } else if (av > top_v[b][1] || (av == top_v[b][1] && r < top_i[b][1])) {
                    top_v[b][2] = top_v[b][1]; top_i[b][2] = top_i[b][1];
                    top_v[b][1] = av; top_i[b][1] = r;
                } else if (av > top_v[b][2] || (av == top_v[b][2] && r < top_i[b][2])) {
                    top_v[b][2] = av; top_i[b][2] = r;
                }
            }
        }
    }

    __shared__ float s_wv[3][8][3];
    __shared__ int32_t s_wi[3][8][3];
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        float bv[4] = {
            (hi == 0) ? top_v[b][0] : -3.402823e38f,
            (hi == 0) ? top_v[b][1] : -3.402823e38f,
            (hi == 0) ? top_v[b][2] : -3.402823e38f,
            -3.402823e38f};
        int32_t bi[4] = {
            (hi == 0) ? top_i[b][0] : -1,
            (hi == 0) ? top_i[b][1] : -1,
            (hi == 0) ? top_i[b][2] : -1,
            -1};
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                vhead_insert_top4(bv, bi, __shfl_xor(bv[m], off, 32), __shfl_xor(bi[m], off, 32));
            }
        }
        if (lane < 3) {
            s_wv[b][wave][lane] = bv[lane];
            s_wi[b][wave][lane] = bi[lane];
        }
    }
    __syncthreads();
    if (tid < 3) {
        const int b = tid;
        float cv[4] = {-3.402823e38f, -3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t ci[4] = {-1, -1, -1, -1};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                vhead_insert_top4(cv, ci, s_wv[b][w][m], s_wi[b][w][m]);
            }
        }
        const size_t base = static_cast<size_t>(b) * cand_stride + static_cast<size_t>(blockIdx.x) * 3u;
        for (int m = 0; m < 3; ++m) {
            cand_v[base + m] = cv[m];
            cand_i[base + m] = ci[m];
        }
    }
}

__global__ void __launch_bounds__(256) k_mtp_pack_3beam(
    uint64_t prev_top3_ids_addr, uint64_t d_last_h_addr,
    uint64_t beam_toks_out_addr, uint64_t beam_h_out_addr, int32_t dim) {
    const int32_t* prev_ids = reinterpret_cast<const int32_t*>(prev_top3_ids_addr);
    const float* last_h = reinterpret_cast<const float*>(d_last_h_addr);
    int32_t* b_toks = reinterpret_cast<int32_t*>(beam_toks_out_addr);
    float* b_h = reinterpret_cast<float*>(beam_h_out_addr);
    const int tid = threadIdx.x;
    if (tid < 3) {
        b_toks[tid] = prev_ids[tid];
    }
    for (int i = tid; i < dim; i += 256) {
        const float hv = last_h[i];
        b_h[i] = hv;
        b_h[static_cast<size_t>(dim) + i] = hv;
        b_h[static_cast<size_t>(dim) * 2u + i] = hv;
    }
}

__global__ void __launch_bounds__(32) k_mtp_unpack_3beam(
    uint64_t in_ids_addr, uint64_t in_vals_addr,
    uint64_t out_ids_addr, uint64_t out_vals_addr, uint64_t fork_cont_out_addr) {
    const int tid = threadIdx.x;
    const int32_t* in_ids = reinterpret_cast<const int32_t*>(in_ids_addr);
    const float* in_vals = reinterpret_cast<const float*>(in_vals_addr);
    int32_t* out_ids = reinterpret_cast<int32_t*>(out_ids_addr);
    float* out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* fc = reinterpret_cast<int32_t*>(fork_cont_out_addr);
    if (tid < 3) {
        if (out_ids) out_ids[tid] = in_ids[tid];
        if (out_vals) out_vals[tid] = in_vals[tid];
    }
    if (fc && tid == 0) {
        fc[0] = in_ids[3];
        fc[1] = in_ids[4];
        fc[2] = in_ids[6];
    }
}

__global__ void __launch_bounds__(256) k_mtp_pack_2beam_d1(
    uint64_t d0_top3_ids_addr, uint64_t d0_h_addr,
    uint64_t beam_toks_out_addr, uint64_t beam_h_out_addr, int32_t dim) {
    const int32_t* d0_ids = reinterpret_cast<const int32_t*>(d0_top3_ids_addr);
    const float* d0_h = reinterpret_cast<const float*>(d0_h_addr);
    int32_t* b_toks = reinterpret_cast<int32_t*>(beam_toks_out_addr);
    float* b_h = reinterpret_cast<float*>(beam_h_out_addr);
    const int tid = threadIdx.x;
    if (tid < 2) {
        b_toks[tid] = d0_ids[tid];
    }
    for (int i = tid; i < dim; i += 256) {
        const float hv = d0_h[i];
        b_h[i] = hv;
        b_h[static_cast<size_t>(dim) + i] = hv;
    }
}

__global__ void __launch_bounds__(32) k_mtp_unpack_2beam_d1(
    uint64_t d1_2beam_top3_ids_addr, uint64_t d1_2beam_top3_vals_addr,
    uint64_t mtp_d1_top3_ids_out, uint64_t mtp_d1_top3_vals_out, uint64_t fork0_cont_out) {
    const int tid = threadIdx.x;
    const int32_t* in_ids = reinterpret_cast<const int32_t*>(d1_2beam_top3_ids_addr);
    const float* in_vals = reinterpret_cast<const float*>(d1_2beam_top3_vals_addr);
    int32_t* out_ids = reinterpret_cast<int32_t*>(mtp_d1_top3_ids_out);
    float* out_vals = reinterpret_cast<float*>(mtp_d1_top3_vals_out);
    if (tid < 3) {
        if (out_ids) out_ids[tid] = in_ids[tid];
        if (out_vals) out_vals[tid] = in_vals[tid];
    }
    if (fork0_cont_out && tid == 0) {
        int32_t* fc = reinterpret_cast<int32_t*>(fork0_cont_out);
        fc[0] = in_ids[3];
        fc[1] = in_ids[4];
        fc[2] = -1;
    }
}

__global__ void __launch_bounds__(256) k_mtp_pack_3beam_chain(
    uint64_t prev_top3_ids_addr, uint64_t prev_fork_cont_addr, uint64_t last_h_addr,
    uint64_t beam_toks_out_addr, uint64_t beam_h_out_addr, int32_t dim) {
    const int32_t* prev_ids = reinterpret_cast<const int32_t*>(prev_top3_ids_addr);
    const int32_t* prev_fc = reinterpret_cast<const int32_t*>(prev_fork_cont_addr);
    const float* last_h = reinterpret_cast<const float*>(last_h_addr);
    int32_t* b_toks = reinterpret_cast<int32_t*>(beam_toks_out_addr);
    float* b_h = reinterpret_cast<float*>(beam_h_out_addr);
    const int tid = threadIdx.x;
    const int32_t c_prev = prev_fc ? prev_fc[0] : -1;
    if (tid == 0) {
        b_toks[0] = prev_ids[0];
        b_toks[1] = prev_ids[1];
        b_toks[2] = (c_prev >= 0) ? c_prev : prev_ids[2];
    }
    const float* h2_src = (c_prev >= 0) ? (last_h + static_cast<size_t>(dim)) : last_h;
    for (int i = tid; i < dim; i += 256) {
        const float h0 = last_h[i];
        b_h[i] = h0;
        b_h[static_cast<size_t>(dim) + i] = h0;
        b_h[static_cast<size_t>(dim) * 2 + i] = h2_src[i];
    }
}

__global__ void __launch_bounds__(256) k_vhead_bp_draft_gemv_m1(
    uint64_t w_bp_addr, uint64_t xq1_addr, uint64_t xs_addr, uint64_t xbias_addr,
    int32_t V, int32_t K, int32_t shortlist_rows,
    uint64_t cand_v_addr, uint64_t cand_i_addr) {
    vhead_bp_draft_gemv_m1_impl<false>(
        reinterpret_cast<const uint8_t*>(w_bp_addr),
        reinterpret_cast<const int8_t*>(xq1_addr),
        reinterpret_cast<const float*>(xs_addr),
        reinterpret_cast<const float*>(xbias_addr),
        V, K, shortlist_rows,
        reinterpret_cast<float*>(cand_v_addr),
        reinterpret_cast<int32_t*>(cand_i_addr));
}

__global__ void __launch_bounds__(256) k_vhead_bp_draft_extra_scan(
    uint64_t w_bp_addr, uint64_t x_rot_addr, uint64_t extra_ids_addr,
    int32_t V, int32_t K, int32_t shortlist_rows, int32_t n_extra, int32_t nv,
    uint64_t cand_v_addr, uint64_t cand_i_addr, int32_t cand_stride) {
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x_rot = reinterpret_cast<const float*>(x_rot_addr);
    const int32_t* __restrict__ extra_ids = reinterpret_cast<const int32_t*>(extra_ids_addr);
    float* __restrict__ cand_v = reinterpret_cast<float*>(cand_v_addr);
    int32_t* __restrict__ cand_i = reinterpret_cast<int32_t*>(cand_i_addr);

    const int tok = blockIdx.y;
    if (tok >= nv) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sn = (shortlist_rows < V) ? shortlist_rows : V;
    const float* x_tok = x_rot + static_cast<size_t>(tok) * K;

    float bv[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t bi[3] = {-1, -1, -1};
    for (int i = static_cast<int>(blockIdx.x) * 8 + wave; i < n_extra; i += static_cast<int>(gridDim.x) * 8) {
        const int32_t row = extra_ids[i];
        if (row >= sn && row < V) {
            const float val = vhead_plane_hi_row_midpoint_dot(w_bp, V, K, row, x_tok, lane);
            if (lane == 0) {
                if (val > bv[0] || (val == bv[0] && row < bi[0])) {
                    bv[2] = bv[1]; bi[2] = bi[1];
                    bv[1] = bv[0]; bi[1] = bi[0];
                    bv[0] = val; bi[0] = row;
                } else if (val > bv[1] || (val == bv[1] && row < bi[1])) {
                    bv[2] = bv[1]; bi[2] = bi[1];
                    bv[1] = val; bi[1] = row;
                } else if (val > bv[2] || (val == bv[2] && row < bi[2])) {
                    bv[2] = val; bi[2] = row;
                }
            }
        }
    }

    __shared__ float s_v[8][3];
    __shared__ int32_t s_i[8][3];
    if (lane == 0) {
        for (int m = 0; m < 3; ++m) {
            s_v[wave][m] = bv[m];
            s_i[wave][m] = bi[m];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ob_v[3] = {-3.402823e38f, -3.402823e38f, -3.402823e38f};
        int32_t ob_i[3] = {-1, -1, -1};
        for (int w = 0; w < 8; ++w) {
            for (int m = 0; m < 3; ++m) {
                const int32_t id = s_i[w][m];
                const float v = s_v[w][m];
                if (id >= 0) {
                    if (v > ob_v[0] || (v == ob_v[0] && id < ob_i[0])) {
                        ob_v[2] = ob_v[1]; ob_i[2] = ob_i[1];
                        ob_v[1] = ob_v[0]; ob_i[1] = ob_i[0];
                        ob_v[0] = v; ob_i[0] = id;
                    } else if (v > ob_v[1] || (v == ob_v[1] && id < ob_i[1])) {
                        ob_v[2] = ob_v[1]; ob_i[2] = ob_i[1];
                        ob_v[1] = v; ob_i[1] = id;
                    } else if (v > ob_v[2] || (v == ob_v[2] && id < ob_i[2])) {
                        ob_v[2] = v; ob_i[2] = id;
                    }
                }
            }
        }
        const size_t base = static_cast<size_t>(tok) * cand_stride + VHEAD_DRAFT_SCAN_SLOTS +
                            static_cast<size_t>(blockIdx.x) * 3u;
        for (int m = 0; m < 3; ++m) {
            cand_v[base + m] = ob_v[m];
            cand_i[base + m] = ob_i[m];
        }
    }
}

__global__ void __launch_bounds__(256) k_vhead_bp_draft_select32(
    uint64_t cand_v_addr, uint64_t cand_i_addr,
    int32_t V, int32_t nv, int32_t cand_stride,
    uint64_t top32_ids_addr, uint64_t ntop_addr) {
    const float* __restrict__ cand_v = reinterpret_cast<const float*>(cand_v_addr);
    const int32_t* __restrict__ cand_i = reinterpret_cast<const int32_t*>(cand_i_addr);
    int32_t* __restrict__ top32_ids = reinterpret_cast<int32_t*>(top32_ids_addr);
    int32_t* __restrict__ ntop_out = reinterpret_cast<int32_t*>(ntop_addr);

    const int tok = blockIdx.x;
    if (tok >= nv) return;
    const int tid = threadIdx.x;
    const int nc = (cand_stride < VHEAD_DRAFT_CAND_STRIDE) ? cand_stride : VHEAD_DRAFT_CAND_STRIDE;

    float tv[4] = {-3.402823e38f, -3.402823e38f, -3.402823e38f, -3.402823e38f};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int j = tid; j < nc; j += 256) {
        const int32_t id = cand_i[static_cast<size_t>(tok) * cand_stride + j];
        if (id >= 0 && id < V) {
            vhead_insert_top4(tv, ti, cand_v[static_cast<size_t>(tok) * cand_stride + j], id);
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (ti[m] < 0) {
            ti[m] = 0x7fffffff;
            tv[m] = -3.402823e38f;
        }
    }

    __shared__ float s_bv[2][4][256];
    __shared__ int32_t s_bi[2][4][256];
    int ping = 0;

    bp_bitonic_steps<2, 1>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<4, 2>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<8, 4>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<16, 8>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<32, 16>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<64, 32>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<128, 64>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<256, 128>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<512, 256>(tv, ti, s_bv, s_bi, ping, tid);
    bp_bitonic_steps<1024, 512>(tv, ti, s_bv, s_bi, ping, tid);

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        s_bi[0][m][tid] = ti[m];
    }
    __syncthreads();

    if (tid < 32) {
        const int32_t id = s_bi[0][tid & 3][tid >> 2];
        const int32_t prev_id = __shfl_up(id, 1, 32);
        const bool bad = (id == 0x7fffffff) || ((tid > 0) && (id == prev_id));
        if (__ballot(bad) == 0ULL) {
            top32_ids[static_cast<size_t>(tok) * 32 + tid] = id;
            if (tid == 0) ntop_out[tok] = 32;
        } else if (tid == 0) {
            int32_t ntop = 0;
            int32_t prev = 0x7fffffff;
            for (int i = 0; i < nc && ntop < 32; ++i) {
                const int32_t sid = s_bi[0][i & 3][i >> 2];
                if (sid == 0x7fffffff) break;
                if (sid != prev) {
                    top32_ids[static_cast<size_t>(tok) * 32 + ntop] = sid;
                    ++ntop;
                    prev = sid;
                }
            }
            ntop_out[tok] = ntop;
        }
    }
}

__global__ void __launch_bounds__(64) k_vhead_bp_draft_rescore32(
    uint64_t w_bp_addr, uint64_t x_rot_addr, uint64_t top32_ids_addr, uint64_t ntop_addr,
    int32_t V, int32_t K, int32_t nv, uint64_t scores_addr) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= nv || c >= 32) return;
    const int32_t* __restrict__ ntop_in = reinterpret_cast<const int32_t*>(ntop_addr);
    if (c >= ntop_in[tok]) return;

    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x_rot = reinterpret_cast<const float*>(x_rot_addr);
    const int32_t* __restrict__ top32_ids = reinterpret_cast<const int32_t*>(top32_ids_addr);
    float* __restrict__ scores = reinterpret_cast<float*>(scores_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t row = top32_ids[static_cast<size_t>(tok) * 32 + c];
    const float hacc = exact_s8_bp_half_dot(
        w_bp, V, K, row, x_rot + static_cast<size_t>(tok) * K, wave, lane);
    __shared__ float s_half[2];
    if (lane == 0) s_half[wave] = hacc;
    __syncthreads();
    if (threadIdx.x == 0) {
        scores[static_cast<size_t>(tok) * 32 + c] = s_half[0] + s_half[1];
    }
}

__global__ void __launch_bounds__(32) k_vhead_bp_draft_top3_from32(
    uint64_t scores_addr, uint64_t top32_ids_addr, uint64_t ntop_addr, int32_t nv,
    uint64_t out_vals_addr, uint64_t out_ids_addr) {
    const int tok = blockIdx.x;
    if (tok >= nv) return;
    const float* __restrict__ scores = reinterpret_cast<const float*>(scores_addr);
    const int32_t* __restrict__ ids = reinterpret_cast<const int32_t*>(top32_ids_addr);
    const int32_t* __restrict__ ntop_in = reinterpret_cast<const int32_t*>(ntop_addr);
    float* __restrict__ out_vals = reinterpret_cast<float*>(out_vals_addr);
    int32_t* __restrict__ out_ids = reinterpret_cast<int32_t*>(out_ids_addr);

    const int tid = threadIdx.x;
    const int ntop = ntop_in[tok];
    float cv = (tid < ntop) ? scores[static_cast<size_t>(tok) * 32 + tid] : -3.402823e38f;
    int32_t ci = (tid < ntop) ? ids[static_cast<size_t>(tok) * 32 + tid] : 0x7fffffff;

    for (int k = 0; k < 3; ++k) {
        float bv = cv;
        int32_t bi = ci;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            if (oi != 0x7fffffff && (bi == 0x7fffffff || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        const int32_t win = __shfl(bi, 0, 32);
        if (tid == 0) {
            out_vals[static_cast<size_t>(tok) * 3 + k] = (win == 0x7fffffff) ? -3.402823e38f : bv;
            out_ids[static_cast<size_t>(tok) * 3 + k] = (win == 0x7fffffff) ? -1 : win;
        }
        if (ci == win) {
            cv = -3.402823e38f;
            ci = 0x7fffffff;
        }
    }
}

}  // extern "C"

// ---- Exact S8_K Bit-Plane Linear (M x V) ----
template <int MT>
__device__ void linear_s8k_bitplane_full_impl(
    uint64_t w_bp_addr, int32_t V, int32_t K, uint64_t x_addr, uint64_t y_addr, int32_t M) {
    const uint8_t* __restrict__ w_bp = reinterpret_cast<const uint8_t*>(w_bp_addr);
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    float* __restrict__ y = reinterpret_cast<float*>(y_addr);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rslot = warp >> 1;  // 0..3
    const int part = warp & 1;    // 0..1
    const int row = static_cast<int>(blockIdx.x) * 4 + rslot;
    const int m0 = static_cast<int>(blockIdx.y) * MT;
    const int m_cnt = (M - m0 < MT) ? (M - m0) : MT;
    if (m_cnt <= 0) return;

    __shared__ float s_part[4][MT][2];
    float acc[MT];
    if (row < V) {
        exact_s8_bp_half_dot_mt<MT>(
            w_bp, V, K, row, x + static_cast<size_t>(m0) * K, m_cnt, part, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < m_cnt) s_part[rslot][m][part] = acc[m];
            }
        }
    }
    __syncthreads();
    if (row < V && part == 0 && lane == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < m_cnt) {
                y[static_cast<size_t>(m0 + m) * V + row] = s_part[rslot][m][0] + s_part[rslot][m][1];
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_linear_s8k_bitplane_full_m1(
    uint64_t w_bp_addr, int32_t V, int32_t K, uint64_t x_addr, uint64_t y_addr, int32_t M) {
    linear_s8k_bitplane_full_impl<1>(w_bp_addr, V, K, x_addr, y_addr, M);
}

__global__ void __launch_bounds__(256) k_linear_s8k_bitplane_full_m8(
    uint64_t w_bp_addr, int32_t V, int32_t K, uint64_t x_addr, uint64_t y_addr, int32_t M) {
    linear_s8k_bitplane_full_impl<8>(w_bp_addr, V, K, x_addr, y_addr, M);
}

}  // extern "C"

// =================================================================================================
// Item 1.6: GPU SuffixIndex (Ring 32768 + 16/6/3/2-gram Hash Tables) + Hybrid Tree + Tree Accept
// =================================================================================================

constexpr int SFX_RING_CAP   = 32768;
constexpr int SFX_RING_MASK  = SFX_RING_CAP - 1;
constexpr int SFX_BUCKETS    = 65536;
constexpr int SFX_HASH_MASK  = SFX_BUCKETS - 1;
constexpr int SFX_WAYS16     = 4;
constexpr int SFX_WAYS6      = 4;
constexpr int SFX_WAYS4      = 4;
constexpr int SFX_WAYS3      = 8;
constexpr int SFX_WAYS2      = 4;
constexpr int SFX_WAYS1      = 2;
constexpr int SFX_MAX_DRAFT  = 63;
constexpr int SFX_MAX_CTX_SC = 64;

// Byte offsets inside a single contiguous `d_sfx` allocation (`8,520,192` bytes = 8.125 MiB):
constexpr size_t SFX_OFF_HDR   = 0;
constexpr size_t SFX_OFF_RING  = 512;
constexpr size_t SFX_OFF_TAB16 = SFX_OFF_RING + static_cast<size_t>(SFX_RING_CAP) * 4u;
constexpr size_t SFX_OFF_TAB6  = SFX_OFF_TAB16 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS16 * 4u;
constexpr size_t SFX_OFF_TAB4  = SFX_OFF_TAB6 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS6 * 4u;
constexpr size_t SFX_OFF_TAB3  = SFX_OFF_TAB4 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS4 * 4u;
constexpr size_t SFX_OFF_TAB2  = SFX_OFF_TAB3 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS3 * 4u;
constexpr size_t SFX_OFF_CNT16 = SFX_OFF_TAB2 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS2 * 4u;
constexpr size_t SFX_OFF_CNT6  = SFX_OFF_CNT16 + static_cast<size_t>(SFX_BUCKETS) * 4u;
constexpr size_t SFX_OFF_CNT4  = SFX_OFF_CNT6 + static_cast<size_t>(SFX_BUCKETS) * 4u;
constexpr size_t SFX_OFF_CNT3  = SFX_OFF_CNT4 + static_cast<size_t>(SFX_BUCKETS) * 4u;
constexpr size_t SFX_OFF_CNT2  = SFX_OFF_CNT3 + static_cast<size_t>(SFX_BUCKETS) * 4u;
constexpr size_t SFX_OFF_TAB1  = SFX_OFF_CNT2 + static_cast<size_t>(SFX_BUCKETS) * 4u;
constexpr size_t SFX_OFF_CNT1  = SFX_OFF_TAB1 + static_cast<size_t>(SFX_BUCKETS) * SFX_WAYS1 * 4u;

struct SfxHeader {
    int32_t ring_len;
    int32_t out_len;
    int32_t out_ctx_len;
    int32_t reserved;
    int32_t out_toks[64];
};

__device__ __forceinline__ SfxHeader* sfx_hdr(uint8_t* base) {
    return reinterpret_cast<SfxHeader*>(base + SFX_OFF_HDR);
}
__device__ __forceinline__ int32_t* sfx_ring(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_RING);
}
__device__ __forceinline__ int32_t* sfx_tab16(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB16);
}
__device__ __forceinline__ int32_t* sfx_tab6(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB6);
}
__device__ __forceinline__ int32_t* sfx_tab4(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB4);
}
__device__ __forceinline__ int32_t* sfx_tab3(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB3);
}
__device__ __forceinline__ int32_t* sfx_tab2(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB2);
}
__device__ __forceinline__ int32_t* sfx_tab1(uint8_t* base) {
    return reinterpret_cast<int32_t*>(base + SFX_OFF_TAB1);
}
__device__ __forceinline__ uint32_t* sfx_cnt16(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT16);
}
__device__ __forceinline__ uint32_t* sfx_cnt6(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT6);
}
__device__ __forceinline__ uint32_t* sfx_cnt4(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT4);
}
__device__ __forceinline__ uint32_t* sfx_cnt3(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT3);
}
__device__ __forceinline__ uint32_t* sfx_cnt2(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT2);
}
__device__ __forceinline__ uint32_t* sfx_cnt1(uint8_t* base) {
    return reinterpret_cast<uint32_t*>(base + SFX_OFF_CNT1);
}

__device__ __forceinline__ uint32_t sfx_hash4(int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
    uint32_t h = static_cast<uint32_t>(t0) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(t1) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t2) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t3) * 0x27D4EB2Fu + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(SFX_HASH_MASK);
}

__device__ __forceinline__ uint32_t sfx_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(c) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(SFX_HASH_MASK);
}

__device__ __forceinline__ uint32_t sfx_hash2(int32_t a, int32_t b) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(SFX_HASH_MASK);
}

__device__ __forceinline__ uint32_t sfx_hash6(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5) {
    uint32_t h = static_cast<uint32_t>(t0) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(t1) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t2) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t3) * 0x27D4EB2Fu + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t4) * 0x165667B1u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t5) * 0x9E3779B9u + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(SFX_HASH_MASK);
}

__device__ __forceinline__ uint32_t sfx_hash_ngram(const int32_t* __restrict__ ring, int pos, int ord) {
    uint64_t h = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(ord) * 0x9E3779B97F4A7C15ULL);
    for (int i = ord - 1; i >= 0; --i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ring[(pos - i) & SFX_RING_MASK])) +
             0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
    }
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & static_cast<uint32_t>(SFX_HASH_MASK);
}

__device__ __forceinline__ void sfx_index_pos_parallel(
    uint8_t* base, const int32_t* __restrict__ ring, int pos, int min_valid) {
    if (pos - 15 >= min_valid) {
        const uint32_t h16 = sfx_hash_ngram(ring, pos, 16);
        const uint32_t slot = atomicAdd(&sfx_cnt16(base)[h16], 1u) & static_cast<uint32_t>(SFX_WAYS16 - 1);
        sfx_tab16(base)[static_cast<size_t>(h16) * SFX_WAYS16 + slot] = pos;
    }
    if (pos - 5 >= min_valid) {
        const uint32_t h6 = sfx_hash6(
            ring[(pos - 5) & SFX_RING_MASK], ring[(pos - 4) & SFX_RING_MASK],
            ring[(pos - 3) & SFX_RING_MASK], ring[(pos - 2) & SFX_RING_MASK],
            ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
        const uint32_t slot = atomicAdd(&sfx_cnt6(base)[h6], 1u) & static_cast<uint32_t>(SFX_WAYS6 - 1);
        sfx_tab6(base)[static_cast<size_t>(h6) * SFX_WAYS6 + slot] = pos;
    }
    if (pos - 3 >= min_valid) {
        const uint32_t h4 = sfx_hash4(
            ring[(pos - 3) & SFX_RING_MASK], ring[(pos - 2) & SFX_RING_MASK],
            ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
        const uint32_t slot = atomicAdd(&sfx_cnt4(base)[h4], 1u) & static_cast<uint32_t>(SFX_WAYS4 - 1);
        sfx_tab4(base)[static_cast<size_t>(h4) * SFX_WAYS4 + slot] = pos;
    }
    if (pos - 2 >= min_valid) {
        const uint32_t h3 = sfx_hash3(
            ring[(pos - 2) & SFX_RING_MASK], ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
        const uint32_t slot = atomicAdd(&sfx_cnt3(base)[h3], 1u) & static_cast<uint32_t>(SFX_WAYS3 - 1);
        sfx_tab3(base)[static_cast<size_t>(h3) * SFX_WAYS3 + slot] = pos;
    }
    if (pos - 1 >= min_valid) {
        const uint32_t h2 = sfx_hash2(ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
        const uint32_t slot = atomicAdd(&sfx_cnt2(base)[h2], 1u) & static_cast<uint32_t>(SFX_WAYS2 - 1);
        sfx_tab2(base)[static_cast<size_t>(h2) * SFX_WAYS2 + slot] = pos;
    }
    const int32_t tok0 = ring[pos & SFX_RING_MASK];
    if (tok0 >= 8192) {
        const uint32_t h1 = static_cast<uint32_t>(tok0) & static_cast<uint32_t>(SFX_HASH_MASK);
        const uint32_t slot = atomicAdd(&sfx_cnt1(base)[h1], 1u) & static_cast<uint32_t>(SFX_WAYS1 - 1);
        sfx_tab1(base)[static_cast<size_t>(h1) * SFX_WAYS1 + slot] = pos;
    }
}

__device__ __forceinline__ int tree_find_child(
    const int32_t* toks, const int8_t* parents, int cnt, int u, int32_t tok) {
    for (int v = u + 1; v < cnt; ++v) {
        if (static_cast<int>(parents[v]) == u && toks[v] == tok) return v;
    }
    return -1;
}

extern "C" {

__global__ void __launch_bounds__(256) k_suffix_reset(uint64_t sfx_addr) {
    uint8_t* base = reinterpret_cast<uint8_t*>(sfx_addr);
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i == 0) {
        SfxHeader* h = sfx_hdr(base);
        h->ring_len = 0;
        h->out_len = 0;
        h->out_ctx_len = 0;
        h->reserved = 0;
    }
    if (i < 64) sfx_hdr(base)->out_toks[i] = 0;
    if (i < SFX_RING_CAP) sfx_ring(base)[i] = 0;
    if (i < SFX_BUCKETS) {
        sfx_cnt16(base)[i] = 0u;
        sfx_cnt6(base)[i] = 0u;
        sfx_cnt4(base)[i] = 0u;
        sfx_cnt3(base)[i] = 0u;
        sfx_cnt2(base)[i] = 0u;
        sfx_cnt1(base)[i] = 0u;
        int32_t* t16 = sfx_tab16(base);
        int32_t* t6 = sfx_tab6(base);
        int32_t* t4 = sfx_tab4(base);
        int32_t* t3 = sfx_tab3(base);
        int32_t* t2 = sfx_tab2(base);
        int32_t* t1 = sfx_tab1(base);
        for (int w = 0; w < SFX_WAYS16; ++w) t16[static_cast<size_t>(i) * SFX_WAYS16 + w] = -1;
        for (int w = 0; w < SFX_WAYS6; ++w)  t6[static_cast<size_t>(i) * SFX_WAYS6 + w] = -1;
        for (int w = 0; w < SFX_WAYS4; ++w)  t4[static_cast<size_t>(i) * SFX_WAYS4 + w] = -1;
        for (int w = 0; w < SFX_WAYS3; ++w)  t3[static_cast<size_t>(i) * SFX_WAYS3 + w] = -1;
        for (int w = 0; w < SFX_WAYS2; ++w)  t2[static_cast<size_t>(i) * SFX_WAYS2 + w] = -1;
        for (int w = 0; w < SFX_WAYS1; ++w)  t1[static_cast<size_t>(i) * SFX_WAYS1 + w] = -1;
    }
}

__global__ void __launch_bounds__(256) k_suffix_ingest_bulk_write(
    uint64_t sfx_addr, uint64_t toks_addr, int32_t n) {
    uint8_t* base = reinterpret_cast<uint8_t*>(sfx_addr);
    const int32_t* __restrict__ toks = reinterpret_cast<const int32_t*>(toks_addr);
    const int prev = sfx_hdr(base)->ring_len;
    int32_t* ring = sfx_ring(base);
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        ring[(prev + i) & SFX_RING_MASK] = toks[i];
    }
}

__global__ void __launch_bounds__(256) k_suffix_ingest_bulk_index(uint64_t sfx_addr, int32_t n) {
    uint8_t* base = reinterpret_cast<uint8_t*>(sfx_addr);
    const int prev = sfx_hdr(base)->ring_len;
    const int start_p = (prev > 0) ? (prev - 1) : 0;
    const int end_p = prev + n - 1;
    const int min_valid = ((prev + n) > SFX_RING_CAP) ? ((prev + n) - SFX_RING_CAP) : 0;
    const int32_t* ring = sfx_ring(base);
    const int pos = start_p + static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (pos < end_p) {
        sfx_index_pos_parallel(base, ring, pos, min_valid);
    }
}

__global__ void __launch_bounds__(32) k_suffix_advance_len(uint64_t sfx_addr, int32_t n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sfx_hdr(reinterpret_cast<uint8_t*>(sfx_addr))->ring_len += n;
    }
}

__global__ void __launch_bounds__(32) k_suffix_ingest_keep(
    uint64_t sfx_addr, uint64_t toks_addr, uint64_t keep_or_zero_addr, int32_t max_n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint8_t* base = reinterpret_cast<uint8_t*>(sfx_addr);
    const int32_t* __restrict__ toks = reinterpret_cast<const int32_t*>(toks_addr);
    const int32_t* __restrict__ d_keep = reinterpret_cast<const int32_t*>(keep_or_zero_addr);

    int n = d_keep ? *d_keep : max_n;
    if (n < 0) n = 0;
    if (n > max_n) n = max_n;
    if (n <= 0) return;

    SfxHeader* hdr = sfx_hdr(base);
    int32_t* ring = sfx_ring(base);
    const int prev = hdr->ring_len;
    for (int i = 0; i < n; ++i) {
        ring[(prev + i) & SFX_RING_MASK] = toks[i];
    }
    const int new_len = prev + n;
    const int min_valid = (new_len > SFX_RING_CAP) ? (new_len - SFX_RING_CAP) : 0;
    const int start_p = (prev > 0) ? ((prev - 1) > min_valid ? (prev - 1) : min_valid) : 0;
    const int end_p = new_len - 1;

    int32_t* t16 = sfx_tab16(base);
    int32_t* t6 = sfx_tab6(base);
    int32_t* t4 = sfx_tab4(base);
    int32_t* t3 = sfx_tab3(base);
    int32_t* t2 = sfx_tab2(base);
    int32_t* t1 = sfx_tab1(base);
    uint32_t* c16 = sfx_cnt16(base);
    uint32_t* c6 = sfx_cnt6(base);
    uint32_t* c4 = sfx_cnt4(base);
    uint32_t* c3 = sfx_cnt3(base);
    uint32_t* c2 = sfx_cnt2(base);
    uint32_t* c1 = sfx_cnt1(base);

    for (int pos = start_p; pos < end_p; ++pos) {
        if (pos - 15 >= min_valid) {
            const uint32_t h16 = sfx_hash_ngram(ring, pos, 16);
            const uint32_t slot = (c16[h16]++) & static_cast<uint32_t>(SFX_WAYS16 - 1);
            t16[static_cast<size_t>(h16) * SFX_WAYS16 + slot] = pos;
        }
        if (pos - 5 >= min_valid) {
            const uint32_t h6 = sfx_hash6(
                ring[(pos - 5) & SFX_RING_MASK], ring[(pos - 4) & SFX_RING_MASK],
                ring[(pos - 3) & SFX_RING_MASK], ring[(pos - 2) & SFX_RING_MASK],
                ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
            const uint32_t slot = (c6[h6]++) & static_cast<uint32_t>(SFX_WAYS6 - 1);
            t6[static_cast<size_t>(h6) * SFX_WAYS6 + slot] = pos;
        }
        if (pos - 3 >= min_valid) {
            const uint32_t h4 = sfx_hash4(
                ring[(pos - 3) & SFX_RING_MASK], ring[(pos - 2) & SFX_RING_MASK],
                ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
            const uint32_t slot = (c4[h4]++) & static_cast<uint32_t>(SFX_WAYS4 - 1);
            t4[static_cast<size_t>(h4) * SFX_WAYS4 + slot] = pos;
        }
        if (pos - 2 >= min_valid) {
            const uint32_t h3 = sfx_hash3(
                ring[(pos - 2) & SFX_RING_MASK], ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
            const uint32_t slot = (c3[h3]++) & static_cast<uint32_t>(SFX_WAYS3 - 1);
            t3[static_cast<size_t>(h3) * SFX_WAYS3 + slot] = pos;
        }
        if (pos - 1 >= min_valid) {
            const uint32_t h2 = sfx_hash2(ring[(pos - 1) & SFX_RING_MASK], ring[pos & SFX_RING_MASK]);
            const uint32_t slot = (c2[h2]++) & static_cast<uint32_t>(SFX_WAYS2 - 1);
            t2[static_cast<size_t>(h2) * SFX_WAYS2 + slot] = pos;
        }
        const int32_t tok0 = ring[pos & SFX_RING_MASK];
        if (tok0 >= 8192) {
            const uint32_t h1 = static_cast<uint32_t>(tok0) & static_cast<uint32_t>(SFX_HASH_MASK);
            const uint32_t slot = (c1[h1]++) & static_cast<uint32_t>(SFX_WAYS1 - 1);
            t1[static_cast<size_t>(h1) * SFX_WAYS1 + slot] = pos;
        }
    }
    hdr->ring_len = new_len;
}

__global__ void __launch_bounds__(32) k_suffix_query(
    uint64_t sfx_addr, int32_t max_draft,
    uint64_t out_toks_or_zero_addr, uint64_t out_len_or_zero_addr, uint64_t out_order_or_zero_addr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint8_t* base = reinterpret_cast<uint8_t*>(sfx_addr);
    SfxHeader* hdr = sfx_hdr(base);
    const int32_t* ring = sfx_ring(base);
    const int ring_len = hdr->ring_len;
    int32_t* ext_toks = reinterpret_cast<int32_t*>(out_toks_or_zero_addr);
    int32_t* ext_len = reinterpret_cast<int32_t*>(out_len_or_zero_addr);
    int32_t* ext_ord = reinterpret_cast<int32_t*>(out_order_or_zero_addr);

    int best_pos = -1;
    int best_ctx = 0;
    int best_score = -1;

    const int cur_end = ring_len - 1;
    const int min_valid = (ring_len > SFX_RING_CAP) ? (ring_len - SFX_RING_CAP) : 0;
    const int active_len = ring_len - min_valid;

    auto score_cand = [&](int p, int ord) {
        int ctx = ord;
        const int max_p_ctx = p - min_valid + 1;
        const int max_e_ctx = cur_end - min_valid + 1;
        int lim_ctx = (max_p_ctx < max_e_ctx) ? max_p_ctx : max_e_ctx;
        if (lim_ctx > SFX_MAX_CTX_SC) lim_ctx = SFX_MAX_CTX_SC;
        while (ctx < lim_ctx &&
               ring[(p - ctx) & SFX_RING_MASK] == ring[(cur_end - ctx) & SFX_RING_MASK]) {
            ++ctx;
        }
        const int avail = cur_end - p;
        const int av_bonus = (avail >= 8) ? 16 : (avail * 2);
        const int dist = cur_end - p;
        const int rec_bonus = (dist <= 1024) ? 12 : ((dist <= 4096) ? 8 : ((dist <= 16384) ? 4 : 0));
        const int sc = ctx * 64 + av_bonus + rec_bonus;
        if (sc > best_score || (sc == best_score && p > best_pos)) {
            best_score = sc;
            best_ctx = ctx;
            best_pos = p;
        }
    };

    // 16-gram lookup
    if (active_len >= 17) {
        const uint32_t h16 = sfx_hash_ngram(ring, cur_end, 16);
        const int32_t* row16 = sfx_tab16(base) + static_cast<size_t>(h16) * SFX_WAYS16;
#pragma unroll
        for (int w = 0; w < SFX_WAYS16; ++w) {
            const int p = row16[w];
            if (p - 15 < min_valid || p >= cur_end) continue;
            bool ok = true;
            for (int j = 0; j < 16; ++j) {
                if (ring[(p - j) & SFX_RING_MASK] != ring[(cur_end - j) & SFX_RING_MASK]) {
                    ok = false;
                    break;
                }
            }
            if (ok) score_cand(p, 16);
        }
    }

    // 6-gram lookup
    if (best_ctx < 16 && active_len >= 7) {
        const int32_t t0 = ring[(cur_end - 5) & SFX_RING_MASK];
        const int32_t t1 = ring[(cur_end - 4) & SFX_RING_MASK];
        const int32_t t2 = ring[(cur_end - 3) & SFX_RING_MASK];
        const int32_t t3 = ring[(cur_end - 2) & SFX_RING_MASK];
        const int32_t t4 = ring[(cur_end - 1) & SFX_RING_MASK];
        const int32_t t5 = ring[cur_end & SFX_RING_MASK];
        const int32_t* row6 = sfx_tab6(base) + static_cast<size_t>(sfx_hash6(t0, t1, t2, t3, t4, t5)) * SFX_WAYS6;
#pragma unroll
        for (int w = 0; w < SFX_WAYS6; ++w) {
            const int p = row6[w];
            if (p - 5 < min_valid || p >= cur_end) continue;
            if (ring[p & SFX_RING_MASK] == t5 &&
                ring[(p - 1) & SFX_RING_MASK] == t4 &&
                ring[(p - 2) & SFX_RING_MASK] == t3 &&
                ring[(p - 3) & SFX_RING_MASK] == t2 &&
                ring[(p - 4) & SFX_RING_MASK] == t1 &&
                ring[(p - 5) & SFX_RING_MASK] == t0) {
                score_cand(p, 6);
            }
        }
    }

    // 4-gram lookup
    if (best_ctx < 6 && active_len >= 5) {
        const int32_t a = ring[(cur_end - 3) & SFX_RING_MASK];
        const int32_t b = ring[(cur_end - 2) & SFX_RING_MASK];
        const int32_t c = ring[(cur_end - 1) & SFX_RING_MASK];
        const int32_t d = ring[cur_end & SFX_RING_MASK];
        const int32_t* row4 = sfx_tab4(base) + static_cast<size_t>(sfx_hash4(a, b, c, d)) * SFX_WAYS4;
#pragma unroll
        for (int w = 0; w < SFX_WAYS4; ++w) {
            const int p = row4[w];
            if (p - 3 < min_valid || p >= cur_end) continue;
            if (ring[p & SFX_RING_MASK] == d &&
                ring[(p - 1) & SFX_RING_MASK] == c &&
                ring[(p - 2) & SFX_RING_MASK] == b &&
                ring[(p - 3) & SFX_RING_MASK] == a) {
                score_cand(p, 4);
            }
        }
    }

    // 3-gram lookup
    if (best_ctx < 4 && active_len >= 4) {
        const int32_t a = ring[(cur_end - 2) & SFX_RING_MASK];
        const int32_t b = ring[(cur_end - 1) & SFX_RING_MASK];
        const int32_t c = ring[cur_end & SFX_RING_MASK];
        const int32_t* row3 = sfx_tab3(base) + static_cast<size_t>(sfx_hash3(a, b, c)) * SFX_WAYS3;
#pragma unroll
        for (int w = 0; w < SFX_WAYS3; ++w) {
            const int p = row3[w];
            if (p - 2 < min_valid || p >= cur_end) continue;
            if (ring[p & SFX_RING_MASK] == c &&
                ring[(p - 1) & SFX_RING_MASK] == b &&
                ring[(p - 2) & SFX_RING_MASK] == a) {
                score_cand(p, 3);
            }
        }
    }

    // 2-gram fallback
    if (best_pos < 0 && active_len >= 3) {
        const int32_t b = ring[(cur_end - 1) & SFX_RING_MASK];
        const int32_t c = ring[cur_end & SFX_RING_MASK];
        const int32_t* row2 = sfx_tab2(base) + static_cast<size_t>(sfx_hash2(b, c)) * SFX_WAYS2;
#pragma unroll
        for (int w = 0; w < SFX_WAYS2; ++w) {
            const int p = row2[w];
            if (p - 1 < min_valid || p >= cur_end) continue;
            if (ring[p & SFX_RING_MASK] == c && ring[(p - 1) & SFX_RING_MASK] == b) {
                const int avail = cur_end - p;
                const bool good_av = (avail >= 4);
                const bool best_good = (best_pos >= 0) && ((cur_end - best_pos) >= 4);
                if (best_pos < 0 || (good_av != best_good ? good_av : (p > best_pos))) {
                    best_ctx = 2;
                    best_pos = p;
                }
            }
        }
    }

    // 1-gram identifier recency fallback (tok >= 8192)
    if (best_pos < 0 && active_len >= 2) {
        const int32_t c = ring[cur_end & SFX_RING_MASK];
        if (c >= 8192) {
            const uint32_t h1 = static_cast<uint32_t>(c) & static_cast<uint32_t>(SFX_HASH_MASK);
            const int32_t* row1 = sfx_tab1(base) + static_cast<size_t>(h1) * SFX_WAYS1;
#pragma unroll
            for (int w = 0; w < SFX_WAYS1; ++w) {
                const int p = row1[w];
                if (p < min_valid || p >= cur_end) continue;
                if (ring[p & SFX_RING_MASK] == c) {
                    const int avail = cur_end - p;
                    const bool good_av = (avail >= 3);
                    const bool best_good = (best_pos >= 0) && ((cur_end - best_pos) >= 3);
                    if (best_pos < 0 || (good_av != best_good ? good_av : (p > best_pos))) {
                        best_ctx = 1;
                        best_pos = p;
                    }
                }
            }
        }
    }

    if (best_pos < 0 || max_draft <= 0) {
        hdr->out_len = 0;
        hdr->out_ctx_len = 0;
        if (ext_len) *ext_len = 0;
        if (ext_ord) *ext_ord = 0;
        return;
    }

    int lim = max_draft;
    if (lim > SFX_MAX_DRAFT) lim = SFX_MAX_DRAFT;
    const int avail = cur_end - best_pos;
    if (avail < lim) lim = avail;

    for (int k = 0; k < lim; ++k) {
        const int32_t tk = ring[(best_pos + 1 + k) & SFX_RING_MASK];
        hdr->out_toks[k] = tk;
        if (ext_toks) ext_toks[k] = tk;
    }
    hdr->out_len = lim;
    hdr->out_ctx_len = best_ctx;
    if (ext_len) *ext_len = lim;
    if (ext_ord) *ext_ord = best_ctx;
}

// 1-CTA Hybrid Verify Tree Builder (N in {8, 12, 16}) modeled on q4_tree_bw.cu:700-858.
__global__ void __launch_bounds__(32) k_build_hybrid_tree(
    int32_t N, uint64_t root_tok_or_zero_addr,
    uint64_t mtp_top3_ids_addr, uint64_t mtp_top3_vals_addr, int32_t K_mtp,
    uint64_t sfx_toks_or_zero_addr, uint64_t sfx_len_or_zero_addr, uint64_t sfx_order_or_zero_addr,
    uint64_t fork0_cont_or_zero_addr, uint64_t verify_tok_ids_addr, uint64_t ctrl_addr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (N < 2) N = 2;
    if (N > 16) N = 16;

    const int32_t* d_root_tok = reinterpret_cast<const int32_t*>(root_tok_or_zero_addr);
    const int32_t* mtp_ids = reinterpret_cast<const int32_t*>(mtp_top3_ids_addr);
    const float* mtp_vals = reinterpret_cast<const float*>(mtp_top3_vals_addr);
    const int32_t* d_suf_tok = reinterpret_cast<const int32_t*>(sfx_toks_or_zero_addr);
    const int32_t* d_suf_len = reinterpret_cast<const int32_t*>(sfx_len_or_zero_addr);
    const int32_t* d_suf_ord = reinterpret_cast<const int32_t*>(sfx_order_or_zero_addr);
    const int32_t* d_fork0_cont = reinterpret_cast<const int32_t*>(fork0_cont_or_zero_addr);
    int32_t* tokens = reinterpret_cast<int32_t*>(verify_tok_ids_addr);
    DevStepCtrl* ctrl = reinterpret_cast<DevStepCtrl*>(ctrl_addr);

    int8_t parent[16];
    for (int i = 0; i < 16; ++i) {
        parent[i] = -1;
        ctrl->tree_parents[i] = -1;
        ctrl->tree_anc_mask[i] = 0u;
    }

    tokens[0] = d_root_tok ? *d_root_tok : ctrl->next_root_tok;
    parent[0] = -1;
    int cnt = 1;

    const int suf_l_raw = (d_suf_tok && d_suf_len) ? *d_suf_len : 0;
    const int suf_l = (suf_l_raw < 0) ? 0 : ((suf_l_raw > 15) ? 15 : suf_l_raw);
    const int suf_ctx = d_suf_ord ? ((*d_suf_ord > 0) ? *d_suf_ord : 0) : (suf_l >= 4 ? 3 : 0);
    const bool strong_suf = (suf_ctx >= 6 && suf_l >= 3);
    const int k_mtp = (mtp_ids && K_mtp > 0) ? ((K_mtp < 15) ? K_mtp : 15) : 0;
    constexpr int MAX_GDN_SAVE = 12;

    auto mtp_tok = [&](int i, int rank) -> int32_t {
        return mtp_ids[i * 3 + rank];
    };
    auto mtp_prob0 = [&](int i) -> float {
        if (!mtp_vals) return 0.5f;
        const float v0 = mtp_vals[i * 3 + 0];
        const float v1 = mtp_vals[i * 3 + 1];
        const float v2 = mtp_vals[i * 3 + 2];
        const float e1 = (mtp_ids[i * 3 + 1] >= 0) ? __expf(fminf(0.0f, v1 - v0)) : 0.0f;
        const float e2 = (mtp_ids[i * 3 + 2] >= 0) ? __expf(fminf(0.0f, v2 - v0)) : 0.0f;
        return 1.0f / (1.0f + e1 + e2);
    };

    if (strong_suf) {
        int max_suf = N - 1;
        if (k_mtp > 0 && N >= 8) {
            max_suf = (N >= 16 && suf_ctx >= 10) ? (N - 2) : (N - 3);
        }
        const int take_suf = (suf_l < max_suf) ? suf_l : max_suf;
        for (int i = 0; i < take_suf; ++i) {
            tokens[cnt] = d_suf_tok[i];
            parent[cnt] = static_cast<int8_t>(cnt - 1);
            ++cnt;
        }
        if (cnt < N && k_mtp > 0) {
            int cur = 0, mi = 0;
            while (mi < k_mtp) {
                const int ch = tree_find_child(tokens, parent, cnt, cur, mtp_tok(mi, 0));
                if (ch < 0) break;
                cur = ch;
                ++mi;
            }
            while (mi < k_mtp && cnt < N) {
                tokens[cnt] = mtp_tok(mi, 0);
                parent[cnt] = static_cast<int8_t>(cur);
                cur = cnt;
                ++cnt;
                ++mi;
            }
        }
    } else if (k_mtp > 0) {
        // 1. Full primary MTP chain
        const int n_prim = (k_mtp < N - 1) ? k_mtp : (N - 1);
        for (int i = 0; i < n_prim && cnt < N; ++i) {
            tokens[cnt] = mtp_tok(i, 0);
            parent[cnt] = static_cast<int8_t>(cnt - 1);
            ++cnt;
        }
        auto graft_suffix = [&](int max_add) {
            if (suf_l <= 0 || max_add <= 0 || cnt >= N) return;
            int cur = 0, si = 0, added = 0;
            while (si < suf_l) {
                const int ch = tree_find_child(tokens, parent, cnt, cur, d_suf_tok[si]);
                if (ch < 0) break;
                cur = ch;
                ++si;
            }
            if (si >= suf_l) return;
            int cur_saves = 0;
            bool par_counted = false;
            for (int s = 1; s < cnt; ++s) {
                if (static_cast<int>(parent[s]) != s - 1) {
                    bool seen = false;
                    for (int q = 1; q < s; ++q) {
                        if (static_cast<int>(parent[q]) != q - 1 && parent[q] == parent[s]) seen = true;
                    }
                    if (!seen) ++cur_saves;
                    if (static_cast<int>(parent[s]) == cur) par_counted = true;
                }
            }
            if (!par_counted && cur != cnt - 1 && cur_saves >= MAX_GDN_SAVE) return;
            while (si < suf_l && added < max_add && cnt < N) {
                tokens[cnt] = d_suf_tok[si];
                parent[cnt] = static_cast<int8_t>(cur);
                cur = cnt;
                ++cnt;
                ++si;
                ++added;
            }
        };

        auto count_saves_and_parent = [&](int par_i, int& cur_saves, bool& par_counted) {
            cur_saves = 0;
            par_counted = false;
            for (int s = 1; s < cnt; ++s) {
                if (static_cast<int>(parent[s]) != s - 1) {
                    bool seen = false;
                    for (int q = 1; q < s; ++q) {
                        if (static_cast<int>(parent[q]) != q - 1 && parent[q] == parent[s]) seen = true;
                    }
                    if (!seen) ++cur_saves;
                    if (static_cast<int>(parent[s]) == par_i) par_counted = true;
                }
            }
        };

        auto try_add_fork = [&](int par_i, int32_t tok) -> int {
            if (par_i < 0 || par_i >= cnt || cnt >= N || tok < 0 ||
                tree_find_child(tokens, parent, cnt, par_i, tok) >= 0) {
                return -1;
            }
            int cur_saves = 0;
            bool par_counted = false;
            count_saves_and_parent(par_i, cur_saves, par_counted);
            if (par_counted || cur_saves < MAX_GDN_SAVE) {
                const int slot = cnt;
                tokens[cnt] = tok;
                parent[cnt] = static_cast<int8_t>(par_i);
                ++cnt;
                return slot;
            }
            return -1;
        };

        // 2. 3..5-gram sibling branch
        if (suf_ctx >= 3 && suf_l >= 2 && cnt < N) {
            graft_suffix(N >= 10 ? 3 : 2);
        }

        // 3. fork0 + 2-beam cont0 (+ cont0_d2 chain at N>=9) (ALWAYS before suf_ctx <= 2)
        int fork0 = -1;
        int cont0 = -1;
        bool deferred_cont0 = false;
        if (cnt < N && mtp_tok(0, 1) >= 0 && mtp_prob0(0) < 0.98f &&
            tree_find_child(tokens, parent, cnt, 0, mtp_tok(0, 1)) < 0) {
            fork0 = try_add_fork(0, mtp_tok(0, 1));
            if (fork0 >= 0 && d_fork0_cont && d_fork0_cont[0] >= 0) {
                if (N >= 7 || suf_l == 0 || mtp_prob0(0) < 0.85f) {
                    cont0 = try_add_fork(fork0, d_fork0_cont[0]);
                    if (cont0 >= 0 && k_mtp >= 3 && N >= 9 && d_fork0_cont[5] >= 0) {
                        try_add_fork(cont0, d_fork0_cont[5]);
                    }
                } else {
                    deferred_cont0 = true;
                }
            }
        }

        // 4. fork1 + 2-beam cont1 (+ cont1_d3 chain at N>=11)
        int fork1 = -1;
        int cont1 = -1;
        bool deferred_cont1 = false;
        if (n_prim >= 2 && cnt < N && mtp_tok(1, 1) >= 0 && mtp_prob0(1) < 0.98f &&
            tree_find_child(tokens, parent, cnt, 1, mtp_tok(1, 1)) < 0) {
            fork1 = try_add_fork(1, mtp_tok(1, 1));
            if (fork1 >= 0 && k_mtp >= 3 && d_fork0_cont && d_fork0_cont[3] >= 0) {
                if (N >= 9 || suf_l == 0) {
                    cont1 = try_add_fork(fork1, d_fork0_cont[3]);
                    if (cont1 >= 0 && k_mtp >= 4 && N >= 11 && d_fork0_cont[8] >= 0) {
                        try_add_fork(cont1, d_fork0_cont[8]);
                    }
                } else {
                    deferred_cont1 = true;
                }
            }
        }

        // 5. 2-gram / 1g_8k+ suffix continuation grafting
        if (suf_ctx <= 2 && suf_l >= 2 && cnt < N) {
            graft_suffix(2);
        }

        // 6. Remaining slots up to N (respecting MAX_GDN_SAVE = 12)
        if (deferred_cont0 && fork0 >= 0 && d_fork0_cont && cnt < N) {
            cont0 = try_add_fork(fork0, d_fork0_cont[0]);
            if (cont0 >= 0 && k_mtp >= 3 && N >= 9 && d_fork0_cont[5] >= 0) {
                try_add_fork(cont0, d_fork0_cont[5]);
            }
        }
        if (deferred_cont1 && fork1 >= 0 && d_fork0_cont && cnt < N) {
            cont1 = try_add_fork(fork1, d_fork0_cont[3]);
            if (cont1 >= 0 && k_mtp >= 4 && N >= 11 && d_fork0_cont[8] >= 0) {
                try_add_fork(cont1, d_fork0_cont[8]);
            }
        }
        const int fork0_r2 = try_add_fork(0, mtp_tok(0, 2));
        if (fork0_r2 >= 0 && N >= 10 && d_fork0_cont && cnt < N && d_fork0_cont[2] >= 0) {
            try_add_fork(fork0_r2, d_fork0_cont[2]);
        }
        if (n_prim >= 3) {
            const int fork2 = try_add_fork(2, mtp_tok(2, 1));
            if (fork2 >= 0 && k_mtp >= 4 && d_fork0_cont && cnt < N && d_fork0_cont[6] >= 0) {
                try_add_fork(fork2, d_fork0_cont[6]);
            }
        }
        if (fork0 >= 0 && d_fork0_cont && cnt < N && d_fork0_cont[1] >= 0) {
            try_add_fork(fork0, d_fork0_cont[1]);
        }
        if (n_prim >= 2) try_add_fork(1, mtp_tok(1, 2));
        for (int i = 0; i < n_prim && cnt < N; ++i) try_add_fork(i, mtp_tok(i, 1));
        for (int i = 0; i < n_prim && cnt < N; ++i) try_add_fork(i, mtp_tok(i, 2));
        if (suf_l > 0 && suf_ctx >= 2 && cnt < N) graft_suffix(1);
    } else if (suf_l > 0) {
        const int take_suf = (suf_l < N - 1) ? suf_l : (N - 1);
        for (int i = 0; i < take_suf; ++i) {
            tokens[cnt] = d_suf_tok[i];
            parent[cnt] = static_cast<int8_t>(cnt - 1);
            ++cnt;
        }
    }

    while (cnt < N) {
        tokens[cnt] = tokens[cnt - 1];
        parent[cnt] = static_cast<int8_t>(cnt - 1);
        ++cnt;
    }

    uint16_t anc_masks[16];
    for (int s = 0; s < N; ++s) {
        const int p = static_cast<int>(parent[s]);
        uint16_t m = static_cast<uint16_t>(1u << s);
        if (p >= 0 && p < s) m |= anc_masks[p];
        anc_masks[s] = m;
        ctrl->tree_parents[s] = parent[s];
        ctrl->tree_anc_mask[s] = m;
    }
}

// 1-CTA Exact DP Longest-Path Greedy Tree Accept modeled on q4_tree_bw.cu:861-905.
__global__ void __launch_bounds__(32) k_tree_accept(
    uint64_t verify_tok_ids_addr, uint64_t target_argmax_addr, int32_t N,
    uint64_t ctrl_addr, uint64_t h_step_out_or_zero_addr, uint64_t d_accepted_toks_or_zero_addr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (N < 1) N = 1;
    if (N > 16) N = 16;

    const int32_t* tokens = reinterpret_cast<const int32_t*>(verify_tok_ids_addr);
    const int32_t* target_argmax = reinterpret_cast<const int32_t*>(target_argmax_addr);
    DevStepCtrl* ctrl = reinterpret_cast<DevStepCtrl*>(ctrl_addr);
    int32_t* h_step_out = reinterpret_cast<int32_t*>(h_step_out_or_zero_addr);
    int32_t* d_accepted = reinterpret_cast<int32_t*>(d_accepted_toks_or_zero_addr);

    int best_len[16];
    int best_next[16];
    for (int u = N - 1; u >= 0; --u) {
        const int32_t want = target_argmax[u];
        int bl = 1;
        int bn = -1;
        for (int v = u + 1; v < N; ++v) {
            if (static_cast<int>(ctrl->tree_parents[v]) == u && tokens[v] == want) {
                if (1 + best_len[v] > bl) {
                    bl = 1 + best_len[v];
                    bn = v;
                }
            }
        }
        best_len[u] = bl;
        best_next[u] = bn;
    }

    int k = 0;
    int cur = 0;
    int32_t last_tok = 0;
    while (cur >= 0 && k < N) {
        const int32_t tok = target_argmax[cur];
        ctrl->compact_offs[k] = static_cast<uint8_t>(cur);
        if (h_step_out) h_step_out[k] = tok;
        if (d_accepted) d_accepted[k] = tok;
        last_tok = tok;
        ++k;
        cur = best_next[cur];
    }
    for (int i = k; i < 16; ++i) ctrl->compact_offs[i] = 0u;
    ctrl->n_keep = k;
    ctrl->next_root_tok = last_tok;
    if (h_step_out) __threadfence_system();
}

}  // extern "C"
