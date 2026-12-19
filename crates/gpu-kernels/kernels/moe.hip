// moe.hip - MoE Router, Doorbell, Autonomous Mapped Wait-Add, and Grouped GPU MoE (Tc=1..5 & Tc>5, Native & W32)
#pragma once

#include "common.hip"
#include "linear.hip"

__device__ __forceinline__ const uint8_t* moe_arena_ptr(const uint8_t* arena, uint64_t off) {
    return reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(arena) + off);
}

template <int FMT>
__device__ __forceinline__ void prefetch_raw_w32_tiles(
    const uint8_t* __restrict__ w_mat, int32_t nsb, int32_t bn, int32_t sb,
    uint32_t d_pair_sv[2], uint32_t sc_row_sv[2], uint4 pl_sv[2], uint2 hi_sv[2]) {
    constexpr int TILE_BYTES = (FMT == FMT_S2_K) ? 560 : 816;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int rt = (bn >> 3) + wave * 2 + t;
        const uint8_t* tile = w_mat + (static_cast<size_t>(rt) * nsb + sb) * TILE_BYTES;
        d_pair_sv[t] = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
        sc_row_sv[t] = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
        pl_sv[t] = *reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
        if constexpr (FMT == FMT_S3_K) {
            hi_sv[t] = *reinterpret_cast<const uint2*>(tile + 560 + lane * 8);
        } else {
            hi_sv[t] = make_uint2(0u, 0u);
        }
    }
}

template <int FMT>
__device__ __forceinline__ void unpack_raw_w32_tile_half(
    const uint32_t d_pair_sv[2], const uint32_t sc_row_sv[2],
    const uint4 pl_sv[2], const uint2 hi_sv[2], int32_t sub,
    int8_t* __restrict__ sWq, float* __restrict__ sWs, int32_t ldw) {
    // BN_W = 128 -> 16 W32 tiles of 8 rows; 8 waves each unpack 2 tiles (16 rows) for sub-half (2 subgroups: dg = sub*2 + {0,1})
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;   // 0..3
    const int u8 = lane & 7;   // 0..7
    const int sg = g - sub * 2;

#pragma unroll
    for (int t = 0; t < 2; ++t) {
        uint32_t dp_arr[4];
        uint32_t sr_arr[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dp_arr[k] = __shfl(d_pair_sv[t], k, 32);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sr_arr[r] = __shfl(sc_row_sv[t], r, 32);
        }
        if (sg == 0 || sg == 1) {
            const uint4 pl_v = pl_sv[t];
            const uint2 hi_v = hi_sv[t];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t dp = dp_arr[r >> 1];
                const uint16_t d16 = static_cast<uint16_t>((dp >> (16 * (r & 1))) & 0xFFFFu);
                const uint32_t sr = sr_arr[r];
                const uint8_t sc_g = static_cast<uint8_t>((sr >> (8 * g)) & 0xFFu);
                const int drow = (wave * 2 + t) * 8 + r;
                if (u8 == 0) {
                    sWs[drow * 2 + sg] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                }
                const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                int32_t w0, w1;
                if constexpr (FMT == FMT_S2_K) {
                    decode_s2k_u16_i8(lo16, w0, w1);
                } else {
                    const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                    const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                    decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                }
                *reinterpret_cast<uint2*>(&sWq[drow * ldw + sg * 64 + u8 * 8]) =
                    make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1));
            }
        }
    }
}

template <int FMT, bool NT_LOAD>
__device__ __forceinline__ void load_w32_moe_tile(
    const uint8_t* __restrict__ w_base, int32_t row0, int32_t nsb, int32_t sb_idx, int32_t lane,
    uint32_t dp[4], uint32_t sr[8], uint4& pl_v, uint2& hi_v) {
    constexpr int TILE_BYTES = (FMT == FMT_S2_K) ? 560 : 816;
    const int rt = row0 >> 3;
    const uint8_t* tile = w_base + (static_cast<size_t>(rt) * nsb + sb_idx) * TILE_BYTES;
    const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
    const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);
#pragma unroll
    for (int r = 0; r < 8; ++r) sr[r] = __shfl(sc_row, r, 32);
    pl_v = NT_LOAD ? ld_u128_nt(tile + 48 + lane * 16) : *reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
    if constexpr (FMT == FMT_S3_K) {
        hi_v = NT_LOAD ? ld_u64_nt(tile + 560 + lane * 8) : *reinterpret_cast<const uint2*>(tile + 560 + lane * 8);
    } else {
        hi_v = make_uint2(0, 0);
    }
}

template <int FMT, int RW, bool TWO_TERM, bool W32, bool NT_LOAD = false, int NR_TILES = 1, int KC_1T = 768>
__device__ void moe_grouped_w1_sdot4_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    if (static_cast<int32_t>(blockIdx.y) >= counts[1]) return;
    const GpuActiveGroup grp = groups[sdot_grps[blockIdx.y]];
    const GpuExpertDescDev ed = descs[grp.expert_id];

    constexpr int CHUNK_M = 5;
    constexpr int KC = TWO_TERM ? 1024 : KC_1T;
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[CHUNK_M * KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? (CHUNK_M * KC) : 16];
    __shared__ float s_d0[CHUNK_M * NG_C];
    __shared__ float s_d1[TWO_TERM ? (CHUNK_M * NG_C) : 4];
    __shared__ float sH[NR_TILES * CHUNK_M * 64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * (64 * NR_TILES);
    const int row0 = col0 + wave * RW;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x * NR_TILES;

    const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
    const uint8_t* rp[RW];
    if constexpr (!W32) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int rr = (row0 + r < inter) ? (row0 + r) : (inter - 1);
            rp[r] = w_base + static_cast<size_t>(rr) * nsb * SB;
        }
    }

    for (int m0 = 0; m0 < grp.tok_cnt; m0 += CHUNK_M) {
        const int n_m = (grp.tok_cnt - m0 < CHUNK_M) ? (grp.tok_cnt - m0) : CHUNK_M;
        int toks[CHUNK_M];
#pragma unroll
        for (int m = 0; m < CHUNK_M; ++m) toks[m] = (m < n_m) ? tok_ids[grp.tok_off + m0 + m] : 0;

        float acc[NR_TILES * RW][CHUNK_M];
#pragma unroll
        for (int r = 0; r < NR_TILES * RW; ++r)
#pragma unroll
            for (int m = 0; m < CHUNK_M; ++m) acc[r][m] = 0.0f;

        for (int k0 = 0; k0 < latent; k0 += KC) {
            const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n_m * n16; i += 256) {
                const int m = i / n16;
                const int c = (i - m * n16) << 4;
                const size_t goff = static_cast<size_t>(toks[m]) * latent + k0 + c;
                const size_t loff = static_cast<size_t>(m) * KC + c;
                *reinterpret_cast<uint4*>(s_q0 + loff) = *reinterpret_cast<const uint4*>(z_q0 + goff);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + loff) = *reinterpret_cast<const uint4*>(z_q1 + goff);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int i = tid; i < n_m * ngc; i += 256) {
                const int m = i / ngc;
                const int gg = i - m * ngc;
                s_d0[m * NG_C + gg] = z_d0[static_cast<size_t>(toks[m]) * ng_tot + g0 + gg];
                if constexpr (TWO_TERM) {
                    s_d1[m * NG_C + gg] = z_d1[static_cast<size_t>(toks[m]) * ng_tot + g0 + gg];
                }
            }
            sync_lds();

            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = 0; s < nsbc; ++s) {
                const int sg_loc = (s << 2) + g;
                const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                int32_t x0a[CHUNK_M], x0b[CHUNK_M];
                int32_t x1a[TWO_TERM ? CHUNK_M : 1], x1b[TWO_TERM ? CHUNK_M : 1];
                float d0[CHUNK_M];
                float d1[TWO_TERM ? CHUNK_M : 1];
#pragma unroll
                for (int m = 0; m < CHUNK_M; ++m) {
                    if (m < n_m) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + m * KC + xoff_base);
                        x0a[m] = static_cast<int32_t>(u0.x); x0b[m] = static_cast<int32_t>(u0.y);
                        d0[m] = s_d0[m * NG_C + sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + m * KC + xoff_base);
                            x1a[m] = static_cast<int32_t>(u1.x); x1b[m] = static_cast<int32_t>(u1.y);
                            d1[m] = s_d1[m * NG_C + sg_loc];
                        }
                    }
                }
                if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
#pragma unroll
                    for (int nt = 0; nt < NR_TILES; ++nt) {
                        const int r_tile = col0 + nt * 64 + wave * 8;
                        if (r_tile >= inter) break;
                        uint32_t dp[4], sr[8];
                        uint4 pl_v;
                        uint2 hi_v;
                        load_w32_moe_tile<FMT, NT_LOAD>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                            const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                            const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                            const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                            const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                            int32_t w0, w1;
                            if constexpr (FMT == FMT_S2_K) {
                                decode_s2k_u16_i8(lo16, w0, w1);
                            } else {
                                const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                                const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                                decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                            }
#pragma unroll
                            for (int m = 0; m < CHUNK_M; ++m) {
                                if (m < n_m) {
                                    int i0 = sdot4_i32(w0, x0a[m], 0); i0 = sdot4_i32(w1, x0b[m], i0);
                                    if constexpr (TWO_TERM) {
                                        int i1 = sdot4_i32(w0, x1a[m], 0); i1 = sdot4_i32(w1, x1b[m], i1);
                                        acc[nt * RW + r][m] = fmaf(static_cast<float>(i0), eff * d0[m],
                                                                   fmaf(static_cast<float>(i1), eff * d1[m], acc[nt * RW + r][m]));
                                    } else {
                                        acc[nt * RW + r][m] = fmaf(static_cast<float>(i0), eff * d0[m], acc[nt * RW + r][m]);
                                    }
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                        const float eff = sk_eff_i8<FMT>(blk, g);
                        int32_t w0, w1;
                        decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
#pragma unroll
                        for (int m = 0; m < CHUNK_M; ++m) {
                            if (m < n_m) {
                                int i0 = sdot4_i32(w0, x0a[m], 0); i0 = sdot4_i32(w1, x0b[m], i0);
                                if constexpr (TWO_TERM) {
                                    int i1 = sdot4_i32(w0, x1a[m], 0); i1 = sdot4_i32(w1, x1b[m], i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m],
                                                     fmaf(static_cast<float>(i1), eff * d1[m], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m], acc[r][m]);
                                }
                            }
                        }
                    }
                }
            }
            sync_lds();
        }

#pragma unroll
        for (int nt = 0; nt < NR_TILES; ++nt) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int m = 0; m < CHUNK_M; ++m) {
                    if (m < n_m) {
                        const float sum = wave32_sum(acc[nt * RW + r][m]);
                        if (lane == 0) sH[(nt * CHUNK_M + m) * 64 + wave * RW + r] = d_clamped_relu2(sum, clamp_scale);
                    }
                }
            }
        }
        sync_lds();

        if (wave < n_m) {
#pragma unroll
            for (int nt = 0; nt < NR_TILES; ++nt) {
                const int col_t = col0 + nt * 64;
                if (col_t < inter) {
                    float u0 = sH[(nt * CHUNK_M + wave) * 64 + lane];
                    float u1 = sH[(nt * CHUNK_M + wave) * 64 + lane + 32];
                    if (do_fwht) wave32_fwht64(u0, u1, lane);
                    const int pid = grp.tok_off + m0 + wave;
                    const size_t qbase = static_cast<size_t>(pid) * inter + col_t;
                    const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0 + nt;
                    wave32_quant_q8_g64<TWO_TERM>(u0, u1, lane, h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr, h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
                }
            }
        }
        if (m0 + CHUNK_M < grp.tok_cnt) sync_lds();
    }
}

template <int FMT, int RW, bool TWO_TERM, bool W32, bool NT_LOAD = false, int NWAVES = 8, int KW = 1, int KC_1T = 2048>
__device__ void moe_grouped_w2_sdot4_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    if (static_cast<int32_t>(blockIdx.y) >= counts[1]) return;
    const GpuActiveGroup grp = groups[sdot_grps[blockIdx.y]];
    const GpuExpertDescDev ed = descs[grp.expert_id];

    constexpr int CHUNK_M = TWO_TERM ? 5 : 4;
    constexpr int KC = TWO_TERM ? 1024 : KC_1T;
    constexpr int TB = NWAVES * 32;
    constexpr int NTILES_W = NWAVES / KW;
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NG_C = KC >> 6;
    union SharedW2 {
        struct {
            __attribute__((aligned(16))) int8_t s_q0[CHUNK_M * KC];
            __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? (CHUNK_M * KC) : 16];
            float s_d0[CHUNK_M * NG_C];
            float s_d1[TWO_TERM ? (CHUNK_M * NG_C) : 4];
        } k;
        float red[KW > 1 ? (NTILES_W * CHUNK_M * 16) : 4];
    };
    __shared__ SharedW2 sh;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int tile_loc = (KW == 1) ? wave : (wave / KW);
    const int k_wave = (KW == 1) ? 0 : (wave & (KW - 1));
    const int row0 = (blockIdx.x * NTILES_W + tile_loc) * RW;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
    const uint8_t* rp[RW];
    if constexpr (!W32) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int rr = (row0 + r < latent) ? (row0 + r) : (latent - 1);
            rp[r] = w_base + static_cast<size_t>(rr) * nsb * SB;
        }
    }

    for (int m0 = 0; m0 < grp.tok_cnt; m0 += CHUNK_M) {
        const int n_m = (grp.tok_cnt - m0 < CHUNK_M) ? (grp.tok_cnt - m0) : CHUNK_M;
        float acc[RW][CHUNK_M];
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int m = 0; m < CHUNK_M; ++m) acc[r][m] = 0.0f;

        for (int k0 = 0; k0 < inter; k0 += KC) {
            const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n_m * n16; i += TB) {
                const int m = i / n16;
                const int c = (i - m * n16) << 4;
                const int pid = grp.tok_off + m0 + m;
                const size_t goff = static_cast<size_t>(pid) * inter + k0 + c;
                const size_t loff = static_cast<size_t>(m) * KC + c;
                *reinterpret_cast<uint4*>(sh.k.s_q0 + loff) = *reinterpret_cast<const uint4*>(h_q0 + goff);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(sh.k.s_q1 + loff) = *reinterpret_cast<const uint4*>(h_q1 + goff);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int i = tid; i < n_m * ngc; i += TB) {
                const int m = i / ngc;
                const int gg = i - m * ngc;
                const int pid = grp.tok_off + m0 + m;
                sh.k.s_d0[m * NG_C + gg] = h_d0[static_cast<size_t>(pid) * ng_tot + g0 + gg];
                if constexpr (TWO_TERM) {
                    sh.k.s_d1[m * NG_C + gg] = h_d1[static_cast<size_t>(pid) * ng_tot + g0 + gg];
                }
            }
            sync_lds();

            if (row0 < latent) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = k_wave; s < nsbc; s += KW) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    int32_t x0a[CHUNK_M], x0b[CHUNK_M];
                    int32_t x1a[TWO_TERM ? CHUNK_M : 1], x1b[TWO_TERM ? CHUNK_M : 1];
                    float d0[CHUNK_M];
                    float d1[TWO_TERM ? CHUNK_M : 1];
#pragma unroll
                    for (int m = 0; m < CHUNK_M; ++m) {
                        if (m < n_m) {
                            const uint2 u0 = *reinterpret_cast<const uint2*>(sh.k.s_q0 + m * KC + xoff_base);
                            x0a[m] = static_cast<int32_t>(u0.x); x0b[m] = static_cast<int32_t>(u0.y);
                            d0[m] = sh.k.s_d0[m * NG_C + sg_loc];
                            if constexpr (TWO_TERM) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(sh.k.s_q1 + m * KC + xoff_base);
                                x1a[m] = static_cast<int32_t>(u1.x); x1b[m] = static_cast<int32_t>(u1.y);
                                d1[m] = sh.k.s_d1[m * NG_C + sg_loc];
                            }
                        }
                    }
                    if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
                        uint32_t dp[4], sr[8];
                        uint4 pl_v;
                        uint2 hi_v;
                        load_w32_moe_tile<FMT, NT_LOAD>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                            const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                            const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                            const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                            const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                            int32_t w0, w1;
                            if constexpr (FMT == FMT_S2_K) {
                                decode_s2k_u16_i8(lo16, w0, w1);
                            } else {
                                const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                                const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                                decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                            }
#pragma unroll
                            for (int m = 0; m < CHUNK_M; ++m) {
                                if (m < n_m) {
                                    int i0 = sdot4_i32(w0, x0a[m], 0); i0 = sdot4_i32(w1, x0b[m], i0);
                                    if constexpr (TWO_TERM) {
                                        int i1 = sdot4_i32(w0, x1a[m], 0); i1 = sdot4_i32(w1, x1b[m], i1);
                                        acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m],
                                                         fmaf(static_cast<float>(i1), eff * d1[m], acc[r][m]));
                                    } else {
                                        acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m], acc[r][m]);
                                    }
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                            const float eff = sk_eff_i8<FMT>(blk, g);
                            int32_t w0, w1;
                            decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
#pragma unroll
                            for (int m = 0; m < CHUNK_M; ++m) {
                                if (m < n_m) {
                                    int i0 = sdot4_i32(w0, x0a[m], 0); i0 = sdot4_i32(w1, x0b[m], i0);
                                    if constexpr (TWO_TERM) {
                                        int i1 = sdot4_i32(w0, x1a[m], 0); i1 = sdot4_i32(w1, x1b[m], i1);
                                        acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m],
                                                         fmaf(static_cast<float>(i1), eff * d1[m], acc[r][m]));
                                    } else {
                                        acc[r][m] = fmaf(static_cast<float>(i0), eff * d0[m], acc[r][m]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            sync_lds();
        }

        if constexpr (KW == 1) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (row0 + r >= latent) break;
#pragma unroll
                for (int m = 0; m < CHUNK_M; ++m) {
                    if (m < n_m) {
                        const float sum = wave32_sum(acc[r][m]);
                        if (lane == 0) {
                            const int pid = grp.tok_off + m0 + m;
                            if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                                y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = sum;
                            } else {
                                atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * sum);
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int m = 0; m < CHUNK_M; ++m) {
                    if (m < n_m && row0 + r < latent) {
                        const float sum = wave32_sum(acc[r][m]);
                        if (lane == 0) sh.red[((tile_loc * CHUNK_M + m) << 4) + k_wave * 8 + r] = sum;
                    }
                }
            }
            sync_lds();
            if (k_wave == 0 && lane == 0) {
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    if (row0 + r >= latent) break;
#pragma unroll
                    for (int m = 0; m < CHUNK_M; ++m) {
                        if (m < n_m) {
                            const int b = (tile_loc * CHUNK_M + m) << 4;
                            const float sum = sh.red[b + r] + sh.red[b + 8 + r];
                            const int pid = grp.tok_off + m0 + m;
                            if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                                y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = sum;
                            } else {
                                atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * sum);
                            }
                        }
                    }
                }
            }
            if (m0 + CHUNK_M < grp.tok_cnt) sync_lds();
        }
    }
}

template <int FMT, bool TWO_TERM, bool W32>
__device__ void moe_grouped_w1_wmma_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = 16, BN_W = 128, BK = 128, G = 2, ST = 2, LDW = BK + 8;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
    __shared__ __attribute__((aligned(16))) float sWs[BN_W * G];
    __shared__ __attribute__((aligned(16))) int8_t sXq0[BMT * 72];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (BMT * 72) : 16];
    __shared__ float sXd0[BMT];
    __shared__ float sXd1[TWO_TERM ? BMT : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int qr = tid >> 4;
    const int qsub = tid & 15;
    const int drow = tid >> 1, sg_t = tid & 1;
    int wrow = bn + drow;
    wrow = (wrow < inter) ? wrow : (inter - 1);
    const int brow[1] = {wave * 16};

    if constexpr (FMT == FMT_S1_25) { s125_i8_lut_init(); sync_lds(); }

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int m_base = tile.m_tile_off;
        const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

        const int qr_clamped = (qr < n_m) ? qr : (n_m - 1);
        const int tok = tok_ids[grp.tok_off + m_base + qr_clamped];
        const int8_t* x0_row = z_q0 + static_cast<size_t>(tok) * latent;
        const int8_t* x1_row = TWO_TERM ? (z_q1 + static_cast<size_t>(tok) * latent) : nullptr;
        const float* d0_row = z_d0 + static_cast<size_t>(tok) * ng_tot;
        const float* d1_row = TWO_TERM ? (z_d1 + static_cast<size_t>(tok) * ng_tot) : nullptr;

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w1_off);
        const uint8_t* wr = w_mat + static_cast<size_t>(wrow) * nsb * SB;

        fv8 acc[1][1];
        acc[0][0] = fv8_zero();

        if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint32_t d_pair_sv[2], sc_row_sv[2];
                uint4 pl_sv[2];
                uint2 hi_sv[2];
                prefetch_raw_w32_tiles<FMT>(w_mat, nsb, bn, sb, d_pair_sv, sc_row_sv, pl_sv, hi_sv);
                for (int sub = 0; sub < 2; ++sub) {
                    unpack_raw_w32_tile_half<FMT>(d_pair_sv, sc_row_sv, pl_sv, hi_sv, sub, sWq, sWs, LDW);
                    for (int sg = 0; sg < 2; ++sg) {
                        const int g_idx = (sb << 2) + (sub << 1) + sg;
                        const int k0 = g_idx << 6;
                        uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * 4);
                        dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                        if constexpr (TWO_TERM) {
                            uint32_t* dst1 = reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * 4);
                            dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                        }
                        if (qsub == 0) {
                            sXd0[qr] = d0_row[g_idx];
                            if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
                        }
                        sync_lds();

                        float ws_n[1] = {sWs[(brow[0] + l16) * G + sg]};
                        wmma_i8_sg_term<1, 1, LDW>(sXq0, sWq, sXd0, ws_n, 0, brow, sg, l16, hi, acc);
                        if constexpr (TWO_TERM) {
                            wmma_i8_sg_term<1, 1, LDW>(sXq1, sWq, sXd1, ws_n, 0, brow, sg, l16, hi, acc);
                        }
                        sync_lds();
                    }
                }
            }
        } else {
            RawSub<FMT> cur;
            load_raw<FMT>(wr, sg_t, cur);

            const int niter = nsb * ST;
            for (int it = 0; it < niter; ++it) {
                const int sb = it >> 1;
                const int sub = it & 1;

                dequant_sub_i8<FMT>(cur, &sWq[drow * LDW + sg_t * 64]);
                sWs[drow * G + sg_t] = raw_eff_i8<FMT>(cur);
                if (it + 1 < niter) {
                    const int sb_n = (it + 1) >> 1;
                    const int dg_n = (((it + 1) & 1) << 1) + sg_t;
                    load_raw<FMT>(wr + static_cast<size_t>(sb_n) * SB, dg_n, cur);
                }

                for (int sg = 0; sg < 2; ++sg) {
                    const int g_idx = (sb << 2) + (sub << 1) + sg;
                    const int k0 = g_idx << 6;
                    uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * 4);
                    dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                    if constexpr (TWO_TERM) {
                        uint32_t* dst1 = reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * 4);
                        dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                    }
                    if (qsub == 0) {
                        sXd0[qr] = d0_row[g_idx];
                        if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
                    }
                    sync_lds();

                    float ws_n[1] = {sWs[(brow[0] + l16) * G + sg]};
                    wmma_i8_sg_term<1, 1, LDW>(sXq0, sWq, sXd0, ws_n, 0, brow, sg, l16, hi, acc);
                    if constexpr (TWO_TERM) {
                        wmma_i8_sg_term<1, 1, LDW>(sXq1, sWq, sXd1, ws_n, 0, brow, sg, l16, hi, acc);
                    }
                    sync_lds();
                }
            }
        }

        float* sH = reinterpret_cast<float*>(sWq);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int mr = 8 * hi + r;
            const int cl = wave * 16 + l16;
            sH[mr * 128 + cl] = d_clamped_relu2(acc[0][0][r], clamp_scale);
        }
        sync_lds();

        for (int idx = wave; idx < n_m * 2; idx += 8) {
            const int mr = idx >> 1;
            const int g64 = idx & 1;
            float u0 = sH[mr * 128 + g64 * 64 + lane];
            float u1 = sH[mr * 128 + g64 * 64 + lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const int pid = grp.tok_off + m_base + mr;
            const size_t qbase = static_cast<size_t>(pid) * inter + bn + g64 * 64;
            const size_t dbase = static_cast<size_t>(pid) * ng_inter + (bn >> 6) + g64;
            wave32_quant_q8_g64<TWO_TERM>(u0, u1, lane, h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr, h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

template <int FMT, bool TWO_TERM, bool W32>
__device__ void moe_grouped_w2_wmma_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = 16, BN_W = 128, BK = 128, G = 2, ST = 2, LDW = BK + 8;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
    __shared__ __attribute__((aligned(16))) float sWs[BN_W * G];
    __shared__ __attribute__((aligned(16))) int8_t sXq0[BMT * 72];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (BMT * 72) : 16];
    __shared__ float sXd0[BMT];
    __shared__ float sXd1[TWO_TERM ? BMT : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;
    const int qr = tid >> 4;
    const int qsub = tid & 15;
    const int drow = tid >> 1, sg_t = tid & 1;
    int wrow = bn + drow;
    wrow = (wrow < latent) ? wrow : (latent - 1);
    const int brow[1] = {wave * 16};

    if constexpr (FMT == FMT_S1_25) { s125_i8_lut_init(); sync_lds(); }

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int m_base = tile.m_tile_off;
        const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

        const int qr_clamped = (qr < n_m) ? qr : (n_m - 1);
        const int pid_row = grp.tok_off + m_base + qr_clamped;
        const int8_t* x0_row = h_q0 + static_cast<size_t>(pid_row) * inter;
        const int8_t* x1_row = TWO_TERM ? (h_q1 + static_cast<size_t>(pid_row) * inter) : nullptr;
        const float* d0_row = h_d0 + static_cast<size_t>(pid_row) * ng_tot;
        const float* d1_row = TWO_TERM ? (h_d1 + static_cast<size_t>(pid_row) * ng_tot) : nullptr;

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w2_off);
        const uint8_t* wr = w_mat + static_cast<size_t>(wrow) * nsb * SB;

        fv8 acc[1][1];
        acc[0][0] = fv8_zero();

        if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint32_t d_pair_sv[2], sc_row_sv[2];
                uint4 pl_sv[2];
                uint2 hi_sv[2];
                prefetch_raw_w32_tiles<FMT>(w_mat, nsb, bn, sb, d_pair_sv, sc_row_sv, pl_sv, hi_sv);
                for (int sub = 0; sub < 2; ++sub) {
                    unpack_raw_w32_tile_half<FMT>(d_pair_sv, sc_row_sv, pl_sv, hi_sv, sub, sWq, sWs, LDW);
                    for (int sg = 0; sg < 2; ++sg) {
                        const int g_idx = (sb << 2) + (sub << 1) + sg;
                        const int k0 = g_idx << 6;
                        uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * 4);
                        dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                        if constexpr (TWO_TERM) {
                            uint32_t* dst1 = reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * 4);
                            dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                        }
                        if (qsub == 0) {
                            sXd0[qr] = d0_row[g_idx];
                            if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
                        }
                        sync_lds();

                        float ws_n[1] = {sWs[(brow[0] + l16) * G + sg]};
                        wmma_i8_sg_term<1, 1, LDW>(sXq0, sWq, sXd0, ws_n, 0, brow, sg, l16, hi, acc);
                        if constexpr (TWO_TERM) {
                            wmma_i8_sg_term<1, 1, LDW>(sXq1, sWq, sXd1, ws_n, 0, brow, sg, l16, hi, acc);
                        }
                        sync_lds();
                    }
                }
            }
        } else {
            RawSub<FMT> cur;
            load_raw<FMT>(wr, sg_t, cur);

            const int niter = nsb * ST;
            for (int it = 0; it < niter; ++it) {
                const int sb = it >> 1;
                const int sub = it & 1;

                dequant_sub_i8<FMT>(cur, &sWq[drow * LDW + sg_t * 64]);
                sWs[drow * G + sg_t] = raw_eff_i8<FMT>(cur);
                if (it + 1 < niter) {
                    const int sb_n = (it + 1) >> 1;
                    const int dg_n = (((it + 1) & 1) << 1) + sg_t;
                    load_raw<FMT>(wr + static_cast<size_t>(sb_n) * SB, dg_n, cur);
                }

                for (int sg = 0; sg < 2; ++sg) {
                    const int g_idx = (sb << 2) + (sub << 1) + sg;
                    const int k0 = g_idx << 6;
                    uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * 4);
                    dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                    if constexpr (TWO_TERM) {
                        uint32_t* dst1 = reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * 4);
                        dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                    }
                    if (qsub == 0) {
                        sXd0[qr] = d0_row[g_idx];
                        if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
                    }
                    sync_lds();

                    float ws_n[1] = {sWs[(brow[0] + l16) * G + sg]};
                    wmma_i8_sg_term<1, 1, LDW>(sXq0, sWq, sXd0, ws_n, 0, brow, sg, l16, hi, acc);
                    if constexpr (TWO_TERM) {
                        wmma_i8_sg_term<1, 1, LDW>(sXq1, sWq, sXd1, ws_n, 0, brow, sg, l16, hi, acc);
                    }
                    sync_lds();
                }
            }
        }

        const int n = bn + wave * 16 + l16;
        if (n < latent) {
            if (y_pairs != nullptr && orig_pair_ids != nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + n] = acc[0][0][r];
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + n], pair_w[pid] * acc[0][0][r]);
                    }
                }
            }
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

// ---- 3-Tier Low-LDS W32 Grouped MoE (cv1 sdot4, BMT=16 reg-xpose WMMA, BMT=32 shared-sWq WMMA) ----
template <int FMT>
__device__ __forceinline__ void load_w32_16rows_xpose(
    const uint8_t* __restrict__ w_mat, int32_t r_t0, int32_t r_t1, int32_t nsb, int32_t sb,
    int32_t lane, int32_t l16,
    uint32_t a[8], uint32_t h[4], float ws_sg[4]) {
    constexpr int TILE_BYTES = (FMT == FMT_S2_K) ? 560 : 816;
    const uint8_t* tile0 = w_mat + (static_cast<size_t>(r_t0 >> 3) * nsb + sb) * TILE_BYTES;
    const uint8_t* tile1 = w_mat + (static_cast<size_t>(r_t1 >> 3) * nsb + sb) * TILE_BYTES;

    const uint32_t dp0_word = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile0 + lane * 4) : 0u;
    const uint32_t sr0_word = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile0 + 16 + lane * 4) : 0u;
    const uint32_t dp1_word = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile1 + lane * 4) : 0u;
    const uint32_t sr1_word = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile1 + 16 + lane * 4) : 0u;

    const int r_loc = l16 & 7;
    const uint32_t d_w0 = __shfl(dp0_word, r_loc >> 1, 32);
    const uint32_t d_w1 = __shfl(dp1_word, r_loc >> 1, 32);
    const uint32_t s_w0 = __shfl(sr0_word, r_loc, 32);
    const uint32_t s_w1 = __shfl(sr1_word, r_loc, 32);
    const uint32_t d_w = (l16 < 8) ? d_w0 : d_w1;
    const uint32_t s_w = (l16 < 8) ? s_w0 : s_w1;
    const uint16_t d16 = static_cast<uint16_t>((d_w >> (16 * (r_loc & 1))) & 0xFFFFu);
    const float df = fp16_bits_to_f32(d16) * (0.5f / 255.0f);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
        ws_sg[sg] = df * static_cast<float>((s_w >> (8 * sg)) & 0xFFu);
    }

    const uint4 pl0 = *reinterpret_cast<const uint4*>(tile0 + 48 + lane * 16);
    const uint4 pl1 = *reinterpret_cast<const uint4*>(tile1 + 48 + lane * 16);
    a[0] = pl0.x; a[1] = pl0.y; a[2] = pl0.z; a[3] = pl0.w;
    a[4] = pl1.x; a[5] = pl1.y; a[6] = pl1.z; a[7] = pl1.w;

    const int p = lane & 7;
    const int b0 = p & 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t send = b0 ? a[2 * k] : a[2 * k + 1];
        const uint32_t recv = __shfl_xor(send, 1, 32);
        if (b0) a[2 * k] = recv;
        else    a[2 * k + 1] = recv;
    }
    const int b1 = (p >> 1) & 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx0 = (k & 1) + ((k >> 1) << 2);
        const int idx1 = idx0 + 2;
        const uint32_t send = b1 ? a[idx0] : a[idx1];
        const uint32_t recv = __shfl_xor(send, 2, 32);
        if (b1) a[idx0] = recv;
        else    a[idx1] = recv;
    }
    const int b2 = (p >> 2) & 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t send = b2 ? a[k] : a[k + 4];
        const uint32_t recv = __shfl_xor(send, 4, 32);
        if (b2) a[k] = recv;
        else    a[k + 4] = recv;
    }

    if constexpr (FMT == FMT_S3_K) {
        const uint2 hi0 = *reinterpret_cast<const uint2*>(tile0 + 560 + lane * 8);
        const uint2 hi1 = *reinterpret_cast<const uint2*>(tile1 + 560 + lane * 8);
        h[0] = hi0.x; h[1] = hi0.y; h[2] = hi1.x; h[3] = hi1.y;
        {
            const uint32_t s0 = b1 ? h[0] : h[1];
            const uint32_t r0 = __shfl_xor(s0, 2, 32);
            if (b1) h[0] = r0; else h[1] = r0;
            const uint32_t s1 = b1 ? h[2] : h[3];
            const uint32_t r1 = __shfl_xor(s1, 2, 32);
            if (b1) h[2] = r1; else h[3] = r1;
        }
        {
            const uint32_t s0 = b2 ? h[0] : h[2];
            const uint32_t r0 = __shfl_xor(s0, 4, 32);
            if (b2) h[0] = r0; else h[2] = r0;
            const uint32_t s1 = b2 ? h[1] : h[3];
            const uint32_t r1 = __shfl_xor(s1, 4, 32);
            if (b2) h[1] = r1; else h[3] = r1;
        }
    } else {
        h[0] = h[1] = h[2] = h[3] = 0u;
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w1_cv1_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = 768;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC : 16];
    __shared__ float s_d0[NG_C];
    __shared__ float s_d1[TWO_TERM ? NG_C : 4];
    __shared__ float sH[64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * 64;
    const int r_tile = col0 + wave * 8;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int pid = grp.tok_off;
        const int tok = tok_ids[pid];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
        const int8_t* x0_row = z_q0 + static_cast<size_t>(tok) * latent;
        const int8_t* x1_row = TWO_TERM ? (z_q1 + static_cast<size_t>(tok) * latent) : nullptr;
        const float* d0_row = z_d0 + static_cast<size_t>(tok) * ng_tot;
        const float* d1_row = TWO_TERM ? (z_d1 + static_cast<size_t>(tok) * ng_tot) : nullptr;

        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int k0 = 0; k0 < latent; k0 += KC) {
            const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n16; i += 256) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            if (tid < ngc) {
                s_d0[tid] = d0_row[g0 + tid];
                if constexpr (TWO_TERM) s_d1[tid] = d1_row[g0 + tid];
            }
            sync_lds();

            if (r_tile < inter) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
                    const int32_t x0a = static_cast<int32_t>(u0.x);
                    const int32_t x0b = static_cast<int32_t>(u0.y);
                    const float d0 = s_d0[sg_loc];
                    int32_t x1a = 0, x1b = 0;
                    float d1 = 0.0f;
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                        x1a = static_cast<int32_t>(u1.x);
                        x1b = static_cast<int32_t>(u1.y);
                        d1 = s_d1[sg_loc];
                    }
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                }
            }
            if (k0 + KC < latent) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) sH[wave * 8 + r] = d_clamped_relu2(sum, clamp_scale);
        }
        sync_lds();

        if (wave == 0 && col0 < inter) {
            float u0 = sH[lane];
            float u1 = sH[lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(pid) * inter + col0;
            const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0;
            wave32_quant_q8_g64<TWO_TERM>(
                u0, u1, lane,
                h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w2_cv1_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = TWO_TERM ? 1024 : 2048;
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
    const int row0 = (blockIdx.x * 4 + wave) * 8;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int pid = grp.tok_off;
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
        const int8_t* x0_row = h_q0 + static_cast<size_t>(pid) * inter;
        const int8_t* x1_row = TWO_TERM ? (h_q1 + static_cast<size_t>(pid) * inter) : nullptr;
        const float* d0_row = h_d0 + static_cast<size_t>(pid) * ng_tot;
        const float* d1_row = TWO_TERM ? (h_d1 + static_cast<size_t>(pid) * ng_tot) : nullptr;

        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int k0 = 0; k0 < inter; k0 += KC) {
            const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n16; i += 128) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            if (tid < ngc) {
                s_d0[tid] = d0_row[g0 + tid];
                if constexpr (TWO_TERM) s_d1[tid] = d1_row[g0 + tid];
            }
            sync_lds();

            if (row0 < latent) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
                    const int32_t x0a = static_cast<int32_t>(u0.x);
                    const int32_t x0b = static_cast<int32_t>(u0.y);
                    const float d0 = s_d0[sg_loc];
                    int32_t x1a = 0, x1b = 0;
                    float d1 = 0.0f;
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                        x1a = static_cast<int32_t>(u1.x);
                        x1b = static_cast<int32_t>(u1.y);
                        d1 = s_d1[sg_loc];
                    }
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                }
            }
            if (k0 + KC < inter) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r >= latent) break;
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) {
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = sum;
                } else {
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * sum);
                }
            }
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot) sync_lds();
    }
}

// Low-VGPR (target <=76 VGPRs, <3 KB LDS) W32 grouped cv==2 kernels reading sdot_grps[E - 1 - gi] (count = counts[3]).
template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w1_cv2_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht, int32_t E) {
    const int n_cv2 = counts[3];
    if (static_cast<int32_t>(blockIdx.y) >= n_cv2) return;

    constexpr int KC = 512;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[2][KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? 2 : 1][TWO_TERM ? KC : 16];
    __shared__ float s_d0[2][NG_C];
    __shared__ float s_d1[TWO_TERM ? 2 : 1][NG_C];
    __shared__ float sH[2][64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * 64;
    const int r_tile = col0 + wave * 8;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_cv2; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[E - 1 - gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
        const int pid0 = grp.tok_off;
        const int tok0 = tok_ids[pid0];
        const int tok1 = tok_ids[pid0 + 1];

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int k0 = 0; k0 < latent; k0 += KC) {
            const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
            const int n16 = kc >> 4;
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int i = tid; i < n16; i += 256) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0[0] + c) = *reinterpret_cast<const uint4*>(z_q0 + static_cast<size_t>(tok0) * latent + k0 + c);
                *reinterpret_cast<uint4*>(s_q0[1] + c) = *reinterpret_cast<const uint4*>(z_q0 + static_cast<size_t>(tok1) * latent + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1[0] + c) = *reinterpret_cast<const uint4*>(z_q1 + static_cast<size_t>(tok0) * latent + k0 + c);
                    *reinterpret_cast<uint4*>(s_q1[1] + c) = *reinterpret_cast<const uint4*>(z_q1 + static_cast<size_t>(tok1) * latent + k0 + c);
                }
            }
            if (tid < ngc) {
                s_d0[0][tid] = z_d0[static_cast<size_t>(tok0) * ng_tot + g0 + tid];
                s_d0[1][tid] = z_d0[static_cast<size_t>(tok1) * ng_tot + g0 + tid];
                if constexpr (TWO_TERM) {
                    s_d1[0][tid] = z_d1[static_cast<size_t>(tok0) * ng_tot + g0 + tid];
                    s_d1[1][tid] = z_d1[static_cast<size_t>(tok1) * ng_tot + g0 + tid];
                }
            }
            sync_lds();

            if (r_tile < inter) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u00 = *reinterpret_cast<const uint2*>(s_q0[0] + xoff);
                    const uint2 u01 = *reinterpret_cast<const uint2*>(s_q0[1] + xoff);
                    const float d0_0 = s_d0[0][sg_loc];
                    const float d0_1 = s_d0[1][sg_loc];
                    const int32_t x0a0 = static_cast<int32_t>(u00.x), x0b0 = static_cast<int32_t>(u00.y);
                    const int32_t x0a1 = static_cast<int32_t>(u01.x), x0b1 = static_cast<int32_t>(u01.y);
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                    int32_t x1a0 = 0, x1b0 = 0, x1a1 = 0, x1b1 = 0;
                    float d1_0 = 0.f, d1_1 = 0.f;
                    if constexpr (TWO_TERM) {
                        const uint2 u10 = *reinterpret_cast<const uint2*>(s_q1[0] + xoff);
                        const uint2 u11 = *reinterpret_cast<const uint2*>(s_q1[1] + xoff);
                        x1a0 = static_cast<int32_t>(u10.x); x1b0 = static_cast<int32_t>(u10.y);
                        x1a1 = static_cast<int32_t>(u11.x); x1b1 = static_cast<int32_t>(u11.y);
                        d1_0 = s_d1[0][sg_loc]; d1_1 = s_d1[1][sg_loc];
                    }
#pragma unroll 1
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a0, 0); i0 = sdot4_i32(w1, x0b0, i0);
                        int j0 = sdot4_i32(w0, x0a1, 0); j0 = sdot4_i32(w1, x0b1, j0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a0, 0); i1 = sdot4_i32(w1, x1b0, i1);
                            int j1 = sdot4_i32(w0, x1a1, 0); j1 = sdot4_i32(w1, x1b1, j1);
                            const float t0 = fmaf(static_cast<float>(i0), eff * d0_0, static_cast<float>(i1) * (eff * d1_0));
                            const float t1 = fmaf(static_cast<float>(j0), eff * d0_1, static_cast<float>(j1) * (eff * d1_1));
                            acc0[r] += t0;
                            acc1[r] += t1;
                        } else {
                            acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, acc0[r]);
                            acc1[r] = fmaf(static_cast<float>(j0), eff * d0_1, acc1[r]);
                        }
                    }
                }
            }
            if (k0 + KC < latent) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s0 = wave32_sum(acc0[r]);
            const float s1 = wave32_sum(acc1[r]);
            if (lane == 0) {
                sH[0][wave * 8 + r] = d_clamped_relu2(s0, clamp_scale);
                sH[1][wave * 8 + r] = d_clamped_relu2(s1, clamp_scale);
            }
        }
        sync_lds();

        if (wave < 2 && col0 < inter) {
            float u0 = sH[wave][lane];
            float u1 = sH[wave][lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const int pid = pid0 + wave;
            const size_t qbase = static_cast<size_t>(pid) * inter + col0;
            const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0;
            wave32_quant_q8_g64<TWO_TERM>(
                u0, u1, lane,
                h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
        if (gi + static_cast<int>(gridDim.y) < n_cv2) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w2_cv2_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter, int32_t E) {
    const int n_cv2 = counts[3];
    if (static_cast<int32_t>(blockIdx.y) >= n_cv2) return;

    constexpr int KC = 512;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[2][KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? 2 : 1][TWO_TERM ? KC : 16];
    __shared__ float s_d0[2][NG_C];
    __shared__ float s_d1[TWO_TERM ? 2 : 1][NG_C];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int row0 = (blockIdx.x * 4 + wave) * 8;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_cv2; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[E - 1 - gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
        const int pid0 = grp.tok_off;

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int k0 = 0; k0 < inter; k0 += KC) {
            const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
            const int n16 = kc >> 4;
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int i = tid; i < n16; i += 128) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0[0] + c) = *reinterpret_cast<const uint4*>(h_q0 + static_cast<size_t>(pid0) * inter + k0 + c);
                *reinterpret_cast<uint4*>(s_q0[1] + c) = *reinterpret_cast<const uint4*>(h_q0 + static_cast<size_t>(pid0 + 1) * inter + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1[0] + c) = *reinterpret_cast<const uint4*>(h_q1 + static_cast<size_t>(pid0) * inter + k0 + c);
                    *reinterpret_cast<uint4*>(s_q1[1] + c) = *reinterpret_cast<const uint4*>(h_q1 + static_cast<size_t>(pid0 + 1) * inter + k0 + c);
                }
            }
            if (tid < ngc) {
                s_d0[0][tid] = h_d0[static_cast<size_t>(pid0) * ng_tot + g0 + tid];
                s_d0[1][tid] = h_d0[static_cast<size_t>(pid0 + 1) * ng_tot + g0 + tid];
                if constexpr (TWO_TERM) {
                    s_d1[0][tid] = h_d1[static_cast<size_t>(pid0) * ng_tot + g0 + tid];
                    s_d1[1][tid] = h_d1[static_cast<size_t>(pid0 + 1) * ng_tot + g0 + tid];
                }
            }
            sync_lds();

            if (row0 < latent) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u00 = *reinterpret_cast<const uint2*>(s_q0[0] + xoff);
                    const uint2 u01 = *reinterpret_cast<const uint2*>(s_q0[1] + xoff);
                    const float d0_0 = s_d0[0][sg_loc];
                    const float d0_1 = s_d0[1][sg_loc];
                    const int32_t x0a0 = static_cast<int32_t>(u00.x), x0b0 = static_cast<int32_t>(u00.y);
                    const int32_t x0a1 = static_cast<int32_t>(u01.x), x0b1 = static_cast<int32_t>(u01.y);
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                    int32_t x1a0 = 0, x1b0 = 0, x1a1 = 0, x1b1 = 0;
                    float d1_0 = 0.f, d1_1 = 0.f;
                    if constexpr (TWO_TERM) {
                        const uint2 u10 = *reinterpret_cast<const uint2*>(s_q1[0] + xoff);
                        const uint2 u11 = *reinterpret_cast<const uint2*>(s_q1[1] + xoff);
                        x1a0 = static_cast<int32_t>(u10.x); x1b0 = static_cast<int32_t>(u10.y);
                        x1a1 = static_cast<int32_t>(u11.x); x1b1 = static_cast<int32_t>(u11.y);
                        d1_0 = s_d1[0][sg_loc]; d1_1 = s_d1[1][sg_loc];
                    }
#pragma unroll 1
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a0, 0); i0 = sdot4_i32(w1, x0b0, i0);
                        int j0 = sdot4_i32(w0, x0a1, 0); j0 = sdot4_i32(w1, x0b1, j0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a0, 0); i1 = sdot4_i32(w1, x1b0, i1);
                            int j1 = sdot4_i32(w0, x1a1, 0); j1 = sdot4_i32(w1, x1b1, j1);
                            const float t0 = fmaf(static_cast<float>(i0), eff * d0_0, static_cast<float>(i1) * (eff * d1_0));
                            const float t1 = fmaf(static_cast<float>(j0), eff * d0_1, static_cast<float>(j1) * (eff * d1_1));
                            acc0[r] += t0;
                            acc1[r] += t1;
                        } else {
                            acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, acc0[r]);
                            acc1[r] = fmaf(static_cast<float>(j0), eff * d0_1, acc1[r]);
                        }
                    }
                }
            }
            if (k0 + KC < inter) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r >= latent) break;
            const float s0 = wave32_sum(acc0[r]);
            const float s1 = wave32_sum(acc1[r]);
            if (lane == 0) {
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid0]) * latent + row0 + r] = s0;
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid0 + 1]) * latent + row0 + r] = s1;
                } else {
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid0]) * latent + row0 + r], pair_w[pid0] * s0);
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid0 + 1]) * latent + row0 + r], pair_w[pid0 + 1] * s1);
                }
            }
        }
        if (gi + static_cast<int>(gridDim.y) < n_cv2) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w1_sdot_m4_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = 768;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[4][KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? 4 : 1][TWO_TERM ? KC : 16];
    __shared__ float s_d0[4][NG_C];
    __shared__ float s_d1[TWO_TERM ? 4 : 1][NG_C];
    __shared__ float sH[4][64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * 64;
    const int r_tile = col0 + wave * 8;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
        for (int m0 = 0; m0 < grp.tok_cnt; m0 += 4) {
        const int tc_g = ((grp.tok_cnt - m0) < 4) ? (grp.tok_cnt - m0) : 4;
        const int pid0 = grp.tok_off + m0;

        float acc0[8], acc1[8], acc2[8], acc3[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
            acc2[r] = 0.0f;
            acc3[r] = 0.0f;
        }

        for (int k0 = 0; k0 < latent; k0 += KC) {
            const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
            const int n16 = kc >> 4;
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int m = 0; m < tc_g; ++m) {
                const int tok = tok_ids[pid0 + m];
                const int8_t* x0_row = z_q0 + static_cast<size_t>(tok) * latent + k0;
                const float* d0_row = z_d0 + static_cast<size_t>(tok) * ng_tot + g0;
                for (int i = tid; i < n16; i += 256) {
                    const int c = i << 4;
                    *reinterpret_cast<uint4*>(s_q0[m] + c) = *reinterpret_cast<const uint4*>(x0_row + c);
                }
                if (tid < ngc) s_d0[m][tid] = d0_row[tid];
                if constexpr (TWO_TERM) {
                    const int8_t* x1_row = z_q1 + static_cast<size_t>(tok) * latent + k0;
                    const float* d1_row = z_d1 + static_cast<size_t>(tok) * ng_tot + g0;
                    for (int i = tid; i < n16; i += 256) {
                        const int c = i << 4;
                        *reinterpret_cast<uint4*>(s_q1[m] + c) = *reinterpret_cast<const uint4*>(x1_row + c);
                    }
                    if (tid < ngc) s_d1[m][tid] = d1_row[tid];
                }
            }
            sync_lds();

            if (r_tile < inter) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    int32_t x0a0 = 0, x0b0 = 0, x0a1 = 0, x0b1 = 0, x0a2 = 0, x0b2 = 0, x0a3 = 0, x0b3 = 0;
                    int32_t x1a0 = 0, x1b0 = 0, x1a1 = 0, x1b1 = 0, x1a2 = 0, x1b2 = 0, x1a3 = 0, x1b3 = 0;
                    float d0_0 = 0.f, d0_1 = 0.f, d0_2 = 0.f, d0_3 = 0.f;
                    float d1_0 = 0.f, d1_1 = 0.f, d1_2 = 0.f, d1_3 = 0.f;
                    {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[0] + xoff_base);
                        x0a0 = static_cast<int32_t>(u0.x); x0b0 = static_cast<int32_t>(u0.y);
                        d0_0 = s_d0[0][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[0] + xoff_base);
                            x1a0 = static_cast<int32_t>(u1.x); x1b0 = static_cast<int32_t>(u1.y);
                            d1_0 = s_d1[0][sg_loc];
                        }
                    }
                    if (tc_g > 1) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[1] + xoff_base);
                        x0a1 = static_cast<int32_t>(u0.x); x0b1 = static_cast<int32_t>(u0.y);
                        d0_1 = s_d0[1][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[1] + xoff_base);
                            x1a1 = static_cast<int32_t>(u1.x); x1b1 = static_cast<int32_t>(u1.y);
                            d1_1 = s_d1[1][sg_loc];
                        }
                    }
                    if (tc_g > 2) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[2] + xoff_base);
                        x0a2 = static_cast<int32_t>(u0.x); x0b2 = static_cast<int32_t>(u0.y);
                        d0_2 = s_d0[2][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[2] + xoff_base);
                            x1a2 = static_cast<int32_t>(u1.x); x1b2 = static_cast<int32_t>(u1.y);
                            d1_2 = s_d1[2][sg_loc];
                        }
                    }
                    if (tc_g > 3) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[3] + xoff_base);
                        x0a3 = static_cast<int32_t>(u0.x); x0b3 = static_cast<int32_t>(u0.y);
                        d0_3 = s_d0[3][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[3] + xoff_base);
                            x1a3 = static_cast<int32_t>(u1.x); x1b3 = static_cast<int32_t>(u1.y);
                            d1_3 = s_d1[3][sg_loc];
                        }
                    }
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        {
                            int i0 = sdot4_i32(w0, x0a0, 0); i0 = sdot4_i32(w1, x0b0, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a0, 0); i1 = sdot4_i32(w1, x1b0, i1);
                                acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, fmaf(static_cast<float>(i1), eff * d1_0, acc0[r]));
                            } else {
                                acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, acc0[r]);
                            }
                        }
                        if (tc_g > 1) {
                            int i0 = sdot4_i32(w0, x0a1, 0); i0 = sdot4_i32(w1, x0b1, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a1, 0); i1 = sdot4_i32(w1, x1b1, i1);
                                acc1[r] = fmaf(static_cast<float>(i0), eff * d0_1, fmaf(static_cast<float>(i1), eff * d1_1, acc1[r]));
                            } else {
                                acc1[r] = fmaf(static_cast<float>(i0), eff * d0_1, acc1[r]);
                            }
                        }
                        if (tc_g > 2) {
                            int i0 = sdot4_i32(w0, x0a2, 0); i0 = sdot4_i32(w1, x0b2, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a2, 0); i1 = sdot4_i32(w1, x1b2, i1);
                                acc2[r] = fmaf(static_cast<float>(i0), eff * d0_2, fmaf(static_cast<float>(i1), eff * d1_2, acc2[r]));
                            } else {
                                acc2[r] = fmaf(static_cast<float>(i0), eff * d0_2, acc2[r]);
                            }
                        }
                        if (tc_g > 3) {
                            int i0 = sdot4_i32(w0, x0a3, 0); i0 = sdot4_i32(w1, x0b3, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a3, 0); i1 = sdot4_i32(w1, x1b3, i1);
                                acc3[r] = fmaf(static_cast<float>(i0), eff * d0_3, fmaf(static_cast<float>(i1), eff * d1_3, acc3[r]));
                            } else {
                                acc3[r] = fmaf(static_cast<float>(i0), eff * d0_3, acc3[r]);
                            }
                        }
                    }
                }
            }
            if (k0 + KC < latent) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sum0 = wave32_sum(acc0[r]);
            if (lane == 0) sH[0][wave * 8 + r] = d_clamped_relu2(sum0, clamp_scale);
            if (tc_g > 1) {
                const float sum1 = wave32_sum(acc1[r]);
                if (lane == 0) sH[1][wave * 8 + r] = d_clamped_relu2(sum1, clamp_scale);
            }
            if (tc_g > 2) {
                const float sum2 = wave32_sum(acc2[r]);
                if (lane == 0) sH[2][wave * 8 + r] = d_clamped_relu2(sum2, clamp_scale);
            }
            if (tc_g > 3) {
                const float sum3 = wave32_sum(acc3[r]);
                if (lane == 0) sH[3][wave * 8 + r] = d_clamped_relu2(sum3, clamp_scale);
            }
        }
        sync_lds();

        if (wave < tc_g && col0 < inter) {
            float u0 = sH[wave][lane];
            float u1 = sH[wave][lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const int pid = pid0 + wave;
            const size_t qbase = static_cast<size_t>(pid) * inter + col0;
            const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0;
            wave32_quant_q8_g64<TWO_TERM>(
                u0, u1, lane,
                h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot || m0 + 4 < grp.tok_cnt) sync_lds();
        }
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w2_sdot_m4_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = 512;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[4][KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? 4 : 1][TWO_TERM ? KC : 16];
    __shared__ float s_d0[4][NG_C];
    __shared__ float s_d1[TWO_TERM ? 4 : 1][NG_C];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int row0 = (blockIdx.x * 4 + wave) * 8;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
        for (int m0 = 0; m0 < grp.tok_cnt; m0 += 4) {
        const int tc_g = ((grp.tok_cnt - m0) < 4) ? (grp.tok_cnt - m0) : 4;
        const int pid0 = grp.tok_off + m0;

        float acc0[8], acc1[8], acc2[8], acc3[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
            acc2[r] = 0.0f;
            acc3[r] = 0.0f;
        }

        for (int k0 = 0; k0 < inter; k0 += KC) {
            const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
            const int n16 = kc >> 4;
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            for (int m = 0; m < tc_g; ++m) {
                const int pid = pid0 + m;
                const int8_t* x0_row = h_q0 + static_cast<size_t>(pid) * inter + k0;
                const float* d0_row = h_d0 + static_cast<size_t>(pid) * ng_tot + g0;
                for (int i = tid; i < n16; i += 128) {
                    const int c = i << 4;
                    *reinterpret_cast<uint4*>(s_q0[m] + c) = *reinterpret_cast<const uint4*>(x0_row + c);
                }
                if (tid < ngc) s_d0[m][tid] = d0_row[tid];
                if constexpr (TWO_TERM) {
                    const int8_t* x1_row = h_q1 + static_cast<size_t>(pid) * inter + k0;
                    const float* d1_row = h_d1 + static_cast<size_t>(pid) * ng_tot + g0;
                    for (int i = tid; i < n16; i += 128) {
                        const int c = i << 4;
                        *reinterpret_cast<uint4*>(s_q1[m] + c) = *reinterpret_cast<const uint4*>(x1_row + c);
                    }
                    if (tid < ngc) s_d1[m][tid] = d1_row[tid];
                }
            }
            sync_lds();

            if (row0 < latent) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                for (int s = 0; s < nsbc; ++s) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    int32_t x0a0 = 0, x0b0 = 0, x0a1 = 0, x0b1 = 0, x0a2 = 0, x0b2 = 0, x0a3 = 0, x0b3 = 0;
                    int32_t x1a0 = 0, x1b0 = 0, x1a1 = 0, x1b1 = 0, x1a2 = 0, x1b2 = 0, x1a3 = 0, x1b3 = 0;
                    float d0_0 = 0.f, d0_1 = 0.f, d0_2 = 0.f, d0_3 = 0.f;
                    float d1_0 = 0.f, d1_1 = 0.f, d1_2 = 0.f, d1_3 = 0.f;
                    {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[0] + xoff_base);
                        x0a0 = static_cast<int32_t>(u0.x); x0b0 = static_cast<int32_t>(u0.y);
                        d0_0 = s_d0[0][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[0] + xoff_base);
                            x1a0 = static_cast<int32_t>(u1.x); x1b0 = static_cast<int32_t>(u1.y);
                            d1_0 = s_d1[0][sg_loc];
                        }
                    }
                    if (tc_g > 1) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[1] + xoff_base);
                        x0a1 = static_cast<int32_t>(u0.x); x0b1 = static_cast<int32_t>(u0.y);
                        d0_1 = s_d0[1][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[1] + xoff_base);
                            x1a1 = static_cast<int32_t>(u1.x); x1b1 = static_cast<int32_t>(u1.y);
                            d1_1 = s_d1[1][sg_loc];
                        }
                    }
                    if (tc_g > 2) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[2] + xoff_base);
                        x0a2 = static_cast<int32_t>(u0.x); x0b2 = static_cast<int32_t>(u0.y);
                        d0_2 = s_d0[2][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[2] + xoff_base);
                            x1a2 = static_cast<int32_t>(u1.x); x1b2 = static_cast<int32_t>(u1.y);
                            d1_2 = s_d1[2][sg_loc];
                        }
                    }
                    if (tc_g > 3) {
                        const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0[3] + xoff_base);
                        x0a3 = static_cast<int32_t>(u0.x); x0b3 = static_cast<int32_t>(u0.y);
                        d0_3 = s_d0[3][sg_loc];
                        if constexpr (TWO_TERM) {
                            const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1[3] + xoff_base);
                            x1a3 = static_cast<int32_t>(u1.x); x1b3 = static_cast<int32_t>(u1.y);
                            d1_3 = s_d1[3][sg_loc];
                        }
                    }
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        {
                            int i0 = sdot4_i32(w0, x0a0, 0); i0 = sdot4_i32(w1, x0b0, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a0, 0); i1 = sdot4_i32(w1, x1b0, i1);
                                acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, fmaf(static_cast<float>(i1), eff * d1_0, acc0[r]));
                            } else {
                                acc0[r] = fmaf(static_cast<float>(i0), eff * d0_0, acc0[r]);
                            }
                        }
                        if (tc_g > 1) {
                            int i0 = sdot4_i32(w0, x0a1, 0); i0 = sdot4_i32(w1, x0b1, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a1, 0); i1 = sdot4_i32(w1, x1b1, i1);
                                acc1[r] = fmaf(static_cast<float>(i0), eff * d0_1, fmaf(static_cast<float>(i1), eff * d1_1, acc1[r]));
                            } else {
                                acc1[r] = fmaf(static_cast<float>(i0), eff * d0_1, acc1[r]);
                            }
                        }
                        if (tc_g > 2) {
                            int i0 = sdot4_i32(w0, x0a2, 0); i0 = sdot4_i32(w1, x0b2, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a2, 0); i1 = sdot4_i32(w1, x1b2, i1);
                                acc2[r] = fmaf(static_cast<float>(i0), eff * d0_2, fmaf(static_cast<float>(i1), eff * d1_2, acc2[r]));
                            } else {
                                acc2[r] = fmaf(static_cast<float>(i0), eff * d0_2, acc2[r]);
                            }
                        }
                        if (tc_g > 3) {
                            int i0 = sdot4_i32(w0, x0a3, 0); i0 = sdot4_i32(w1, x0b3, i0);
                            if constexpr (TWO_TERM) {
                                int i1 = sdot4_i32(w0, x1a3, 0); i1 = sdot4_i32(w1, x1b3, i1);
                                acc3[r] = fmaf(static_cast<float>(i0), eff * d0_3, fmaf(static_cast<float>(i1), eff * d1_3, acc3[r]));
                            } else {
                                acc3[r] = fmaf(static_cast<float>(i0), eff * d0_3, acc3[r]);
                            }
                        }
                    }
                }
            }
            if (k0 + KC < inter) sync_lds();
        }

        auto emit_w2 = [&](int m, float val, int r) {
            if (lane == 0) {
                const int pid = pid0 + m;
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = val;
                } else {
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * val);
                }
            }
        };
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r >= latent) break;
            emit_w2(0, wave32_sum(acc0[r]), r);
            if (tc_g > 1) emit_w2(1, wave32_sum(acc1[r]), r);
            if (tc_g > 2) emit_w2(2, wave32_sum(acc2[r]), r);
            if (tc_g > 3) emit_w2(3, wave32_sum(acc3[r]), r);
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot || m0 + 4 < grp.tok_cnt) sync_lds();
        }
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w1_wmma_b16_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    union SharedB16W1 {
        struct {
            __attribute__((aligned(16))) int8_t sXq0[16 * 264];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (16 * 264) : 16];
            float sXd0[16 * 4];
            float sXd1[TWO_TERM ? (16 * 4) : 4];
        } k;
        float sH[16 * 64];
    };
    __shared__ SharedB16W1 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * 64;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int qr = tid >> 4;      // 0..7
    const int qsub = tid & 15;    // 0..15
    const int r_tile = bn + wave * 16;
    const int r_t0 = (r_tile < inter) ? r_tile : (inter - 8);
    const int r_t1 = (r_tile + 8 < inter) ? (r_tile + 8) : (inter - 8);

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        if (tile.m_tile_off < 0) continue;
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int m_base = tile.m_tile_off;
        const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

        const bool v0 = (qr < n_m);
        const bool v1 = (qr + 8 < n_m);
        const int tok0 = v0 ? tok_ids[grp.tok_off + m_base + qr] : 0;
        const int tok1 = v1 ? tok_ids[grp.tok_off + m_base + qr + 8] : 0;
        const int8_t* x0_r0 = z_q0 + static_cast<size_t>(tok0) * latent;
        const int8_t* x0_r1 = z_q0 + static_cast<size_t>(tok1) * latent;
        const int8_t* x1_r0 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok0) * latent) : nullptr;
        const int8_t* x1_r1 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok1) * latent) : nullptr;
        const float* d0_r0 = z_d0 + static_cast<size_t>(tok0) * ng_tot;
        const float* d0_r1 = z_d0 + static_cast<size_t>(tok1) * ng_tot;
        const float* d1_r0 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok0) * ng_tot) : nullptr;
        const float* d1_r1 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok1) * ng_tot) : nullptr;

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w1_off);
        fv8 acc = fv8_zero();

        for (int sb = 0; sb < nsb; ++sb) {
            const uint4 a0 = v0 ? *reinterpret_cast<const uint4*>(x0_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1 = v1 ? *reinterpret_cast<const uint4*>(x0_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t* p0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + qr * 264 + qsub * 16);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + (qr + 8) * 264 + qsub * 16);
            *reinterpret_cast<uint2*>(p0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(p0 + 2) = make_uint2(a0.z, a0.w);
            *reinterpret_cast<uint2*>(p1 + 0) = make_uint2(a1.x, a1.y);
            *reinterpret_cast<uint2*>(p1 + 2) = make_uint2(a1.z, a1.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = v0 ? *reinterpret_cast<const uint4*>(x1_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 b1 = v1 ? *reinterpret_cast<const uint4*>(x1_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t* q0p = reinterpret_cast<uint32_t*>(sh.k.sXq1 + qr * 264 + qsub * 16);
                uint32_t* q1p = reinterpret_cast<uint32_t*>(sh.k.sXq1 + (qr + 8) * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(q0p + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(q0p + 2) = make_uint2(b0.z, b0.w);
                *reinterpret_cast<uint2*>(q1p + 0) = make_uint2(b1.x, b1.y);
                *reinterpret_cast<uint2*>(q1p + 2) = make_uint2(b1.z, b1.w);
            }
            if (qsub < 4) {
                sh.k.sXd0[qr * 4 + qsub] = v0 ? d0_r0[sb * 4 + qsub] : 0.0f;
                sh.k.sXd0[(qr + 8) * 4 + qsub] = v1 ? d0_r1[sb * 4 + qsub] : 0.0f;
                if constexpr (TWO_TERM) {
                    sh.k.sXd1[qr * 4 + qsub] = v0 ? d1_r0[sb * 4 + qsub] : 0.0f;
                    sh.k.sXd1[(qr + 8) * 4 + qsub] = v1 ? d1_r1[sb * 4 + qsub] : 0.0f;
                }
            }

            uint32_t wa[8], wh[4];
            float ws_sg[4];
            load_w32_16rows_xpose<FMT>(w_mat, r_t0, r_t1, nsb, sb, lane, l16, wa, wh, ws_sg);
            sync_lds();

#pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                iv8 iacc0 = iv8_zero();
                iv8 iacc1 = iv8_zero();
                const int src_a = sg * 8 + (l16 >> 1);
                const int src_h = sg * 8 + ((l16 >> 2) << 1) + hi;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint32_t w_even = __shfl(wa[2 * kk], src_a, 32);
                    const uint32_t w_odd  = __shfl(wa[2 * kk + 1], src_a, 32);
                    const uint32_t pword  = hi ? w_odd : w_even;
                    const uint32_t lo16   = (pword >> (16 * (l16 & 1))) & 0xFFFFu;
                    int32_t w0, w1;
                    if constexpr (FMT == FMT_S2_K) {
                        decode_s2k_u16_i8(lo16, w0, w1);
                    } else {
                        const uint32_t hword = __shfl(wh[kk], src_h, 32);
                        const uint32_t hi8   = (hword >> (8 * (l16 & 3))) & 0xFFu;
                        decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                    }
                    const iv2 b = __builtin_bit_cast(iv2, make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)));
                    const iv2 x0_a = ld_iv2(&sh.k.sXq0[l16 * 264 + sg * 64 + kk * 16], hi);
                    iacc0 = wmma_i8(x0_a, b, iacc0);
                    if constexpr (TWO_TERM) {
                        const iv2 x1_a = ld_iv2(&sh.k.sXq1[l16 * 264 + sg * 64 + kk * 16], hi);
                        iacc1 = wmma_i8(x1_a, b, iacc1);
                    }
                }
                const float wn = ws_sg[sg];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    acc[r] = fmaf(static_cast<float>(iacc0[r]), sh.k.sXd0[mr * 4 + sg] * wn, acc[r]);
                    if constexpr (TWO_TERM) {
                        acc[r] = fmaf(static_cast<float>(iacc1[r]), sh.k.sXd1[mr * 4 + sg] * wn, acc[r]);
                    }
                }
            }
            sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int mr = 8 * hi + r;
            const int cl = wave * 16 + l16;
            sh.sH[mr * 64 + cl] = d_clamped_relu2(acc[r], clamp_scale);
        }
        sync_lds();

        if (bn < inter) {
            for (int mr = wave; mr < n_m; mr += 4) {
                float u0 = sh.sH[mr * 64 + lane];
                float u1 = sh.sH[mr * 64 + lane + 32];
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const int pid = grp.tok_off + m_base + mr;
                const size_t qbase = static_cast<size_t>(pid) * inter + bn;
                const size_t dbase = static_cast<size_t>(pid) * ng_inter + (bn >> 6);
                wave32_quant_q8_g64<TWO_TERM>(
                    u0, u1, lane,
                    h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                    h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
            }
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w2_wmma_b16_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    __shared__ __attribute__((aligned(16))) int8_t sXq0[16 * 264];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (16 * 264) : 16];
    __shared__ float sXd0[16 * 4];
    __shared__ float sXd1[TWO_TERM ? (16 * 4) : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * 64;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;
    const int qr = tid >> 4;
    const int qsub = tid & 15;
    const int r_tile = bn + wave * 16;
    const int r_t0 = (r_tile < latent) ? r_tile : (latent - 8);
    const int r_t1 = (r_tile + 8 < latent) ? (r_tile + 8) : (latent - 8);

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        if (tile.m_tile_off < 0) continue;
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int m_base = tile.m_tile_off;
        const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

        const bool v0 = (qr < n_m);
        const bool v1 = (qr + 8 < n_m);
        const int pid0 = grp.tok_off + m_base + (v0 ? qr : 0);
        const int pid1 = grp.tok_off + m_base + (v1 ? (qr + 8) : 0);
        const int8_t* x0_r0 = h_q0 + static_cast<size_t>(pid0) * inter;
        const int8_t* x0_r1 = h_q0 + static_cast<size_t>(pid1) * inter;
        const int8_t* x1_r0 = TWO_TERM ? (h_q1 + static_cast<size_t>(pid0) * inter) : nullptr;
        const int8_t* x1_r1 = TWO_TERM ? (h_q1 + static_cast<size_t>(pid1) * inter) : nullptr;
        const float* d0_r0 = h_d0 + static_cast<size_t>(pid0) * ng_tot;
        const float* d0_r1 = h_d0 + static_cast<size_t>(pid1) * ng_tot;
        const float* d1_r0 = TWO_TERM ? (h_d1 + static_cast<size_t>(pid0) * ng_tot) : nullptr;
        const float* d1_r1 = TWO_TERM ? (h_d1 + static_cast<size_t>(pid1) * ng_tot) : nullptr;

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w2_off);
        fv8 acc = fv8_zero();

        for (int sb = 0; sb < nsb; ++sb) {
            const uint4 a0 = v0 ? *reinterpret_cast<const uint4*>(x0_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1 = v1 ? *reinterpret_cast<const uint4*>(x0_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t* p0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 264 + qsub * 16);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(sXq0 + (qr + 8) * 264 + qsub * 16);
            *reinterpret_cast<uint2*>(p0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(p0 + 2) = make_uint2(a0.z, a0.w);
            *reinterpret_cast<uint2*>(p1 + 0) = make_uint2(a1.x, a1.y);
            *reinterpret_cast<uint2*>(p1 + 2) = make_uint2(a1.z, a1.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = v0 ? *reinterpret_cast<const uint4*>(x1_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 b1 = v1 ? *reinterpret_cast<const uint4*>(x1_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t* q0p = reinterpret_cast<uint32_t*>(sXq1 + qr * 264 + qsub * 16);
                uint32_t* q1p = reinterpret_cast<uint32_t*>(sXq1 + (qr + 8) * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(q0p + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(q0p + 2) = make_uint2(b0.z, b0.w);
                *reinterpret_cast<uint2*>(q1p + 0) = make_uint2(b1.x, b1.y);
                *reinterpret_cast<uint2*>(q1p + 2) = make_uint2(b1.z, b1.w);
            }
            if (qsub < 4) {
                sXd0[qr * 4 + qsub] = v0 ? d0_r0[sb * 4 + qsub] : 0.0f;
                sXd0[(qr + 8) * 4 + qsub] = v1 ? d0_r1[sb * 4 + qsub] : 0.0f;
                if constexpr (TWO_TERM) {
                    sXd1[qr * 4 + qsub] = v0 ? d1_r0[sb * 4 + qsub] : 0.0f;
                    sXd1[(qr + 8) * 4 + qsub] = v1 ? d1_r1[sb * 4 + qsub] : 0.0f;
                }
            }

            uint32_t wa[8], wh[4];
            float ws_sg[4];
            load_w32_16rows_xpose<FMT>(w_mat, r_t0, r_t1, nsb, sb, lane, l16, wa, wh, ws_sg);
            sync_lds();

#pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                iv8 iacc0 = iv8_zero();
                iv8 iacc1 = iv8_zero();
                const int src_a = sg * 8 + (l16 >> 1);
                const int src_h = sg * 8 + ((l16 >> 2) << 1) + hi;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint32_t w_even = __shfl(wa[2 * kk], src_a, 32);
                    const uint32_t w_odd  = __shfl(wa[2 * kk + 1], src_a, 32);
                    const uint32_t pword  = hi ? w_odd : w_even;
                    const uint32_t lo16   = (pword >> (16 * (l16 & 1))) & 0xFFFFu;
                    int32_t w0, w1;
                    if constexpr (FMT == FMT_S2_K) {
                        decode_s2k_u16_i8(lo16, w0, w1);
                    } else {
                        const uint32_t hword = __shfl(wh[kk], src_h, 32);
                        const uint32_t hi8   = (hword >> (8 * (l16 & 3))) & 0xFFu;
                        decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                    }
                    const iv2 b = __builtin_bit_cast(iv2, make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)));
                    const iv2 x0_a = ld_iv2(&sXq0[l16 * 264 + sg * 64 + kk * 16], hi);
                    iacc0 = wmma_i8(x0_a, b, iacc0);
                    if constexpr (TWO_TERM) {
                        const iv2 x1_a = ld_iv2(&sXq1[l16 * 264 + sg * 64 + kk * 16], hi);
                        iacc1 = wmma_i8(x1_a, b, iacc1);
                    }
                }
                const float wn = ws_sg[sg];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    acc[r] = fmaf(static_cast<float>(iacc0[r]), sXd0[mr * 4 + sg] * wn, acc[r]);
                    if constexpr (TWO_TERM) {
                        acc[r] = fmaf(static_cast<float>(iacc1[r]), sXd1[mr * 4 + sg] * wn, acc[r]);
                    }
                }
            }
            if (sb + 1 < nsb) sync_lds();
        }

        const int n = bn + wave * 16 + l16;
        if (n < latent) {
            if (y_pairs != nullptr && orig_pair_ids != nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + n] = acc[r];
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + n], pair_w[pid] * acc[r]);
                    }
                }
            }
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w1_wmma_b32_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    constexpr int LDW_W = 136;
    union SharedB32W1 {
        struct {
            __attribute__((aligned(16))) int8_t sWq[64 * LDW_W];
            float sWs[64 * 2];
            __attribute__((aligned(16))) int8_t sXq0[32 * 264];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (32 * 264) : 16];
            float sXd0[32 * 4];
            float sXd1[TWO_TERM ? (32 * 4) : 4];
        } k;
        float sH[32 * 64];
    };
    __shared__ SharedB32W1 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int g = lane >> 3, u8 = lane & 7;
    const int bn = blockIdx.x * 64;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int qr = tid >> 4;      // 0..15
    const int qsub = tid & 15;    // 0..15
    const int wm = wave >> 2;     // 0..1
    const int wn = wave & 3;      // 0..3
    const int wm_base = wm * 16;
    const int wn_base = wn * 16;
    const int r_tile = (bn + wave * 8 < inter) ? (bn + wave * 8) : (inter - 8);

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        if (tile.m_tile_off >= 0) continue;
        const int m_base = static_cast<int32_t>(static_cast<uint32_t>(tile.m_tile_off) & 0x7FFFFFFFu);
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int n_m = (grp.tok_cnt - m_base < 32) ? (grp.tok_cnt - m_base) : 32;

        const int c0 = (qr < n_m) ? qr : (n_m - 1);
        const int c1 = (qr + 16 < n_m) ? (qr + 16) : (n_m - 1);
        const int tok0 = tok_ids[grp.tok_off + m_base + c0];
        const int tok1 = tok_ids[grp.tok_off + m_base + c1];
        const int8_t* x0_r0 = z_q0 + static_cast<size_t>(tok0) * latent;
        const int8_t* x0_r1 = z_q0 + static_cast<size_t>(tok1) * latent;
        const int8_t* x1_r0 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok0) * latent) : nullptr;
        const int8_t* x1_r1 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok1) * latent) : nullptr;
        const float* d0_r0 = z_d0 + static_cast<size_t>(tok0) * ng_tot;
        const float* d0_r1 = z_d0 + static_cast<size_t>(tok1) * ng_tot;
        const float* d1_r0 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok0) * ng_tot) : nullptr;
        const float* d1_r1 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok1) * ng_tot) : nullptr;

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w1_off);
        fv8 acc = fv8_zero();

        for (int sb = 0; sb < nsb; ++sb) {
            uint32_t dp[4], sr[8];
            uint4 pl_v;
            uint2 hi_v;
            load_w32_moe_tile<FMT, false>(w_mat, r_tile, nsb, sb, lane, dp, sr, pl_v, hi_v);

            const uint4 a0 = *reinterpret_cast<const uint4*>(x0_r0 + sb * 256 + qsub * 16);
            const uint4 a1 = *reinterpret_cast<const uint4*>(x0_r1 + sb * 256 + qsub * 16);
            uint32_t* p0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + qr * 264 + qsub * 16);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + (qr + 16) * 264 + qsub * 16);
            *reinterpret_cast<uint2*>(p0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(p0 + 2) = make_uint2(a0.z, a0.w);
            *reinterpret_cast<uint2*>(p1 + 0) = make_uint2(a1.x, a1.y);
            *reinterpret_cast<uint2*>(p1 + 2) = make_uint2(a1.z, a1.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(x1_r0 + sb * 256 + qsub * 16);
                const uint4 b1 = *reinterpret_cast<const uint4*>(x1_r1 + sb * 256 + qsub * 16);
                uint32_t* q0p = reinterpret_cast<uint32_t*>(sh.k.sXq1 + qr * 264 + qsub * 16);
                uint32_t* q1p = reinterpret_cast<uint32_t*>(sh.k.sXq1 + (qr + 16) * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(q0p + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(q0p + 2) = make_uint2(b0.z, b0.w);
                *reinterpret_cast<uint2*>(q1p + 0) = make_uint2(b1.x, b1.y);
                *reinterpret_cast<uint2*>(q1p + 2) = make_uint2(b1.z, b1.w);
            }
            if (qsub < 4) {
                sh.k.sXd0[qr * 4 + qsub] = d0_r0[sb * 4 + qsub];
                sh.k.sXd0[(qr + 16) * 4 + qsub] = d0_r1[sb * 4 + qsub];
                if constexpr (TWO_TERM) {
                    sh.k.sXd1[qr * 4 + qsub] = d1_r0[sb * 4 + qsub];
                    sh.k.sXd1[(qr + 16) * 4 + qsub] = d1_r1[sb * 4 + qsub];
                }
            }

            for (int sub = 0; sub < 2; ++sub) {
                const int sg_loc = g - sub * 2;
                if (sg_loc == 0 || sg_loc == 1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const int drow = wave * 8 + r;
                        if (u8 == 0) {
                            sh.k.sWs[drow * 2 + sg_loc] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        }
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        *reinterpret_cast<uint2*>(&sh.k.sWq[drow * LDW_W + sg_loc * 64 + u8 * 8]) =
                            make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1));
                    }
                }
                sync_lds();

#pragma unroll
                for (int sg_l = 0; sg_l < 2; ++sg_l) {
                    const int sg = (sub << 1) + sg_l;
                    const float wn_s = sh.k.sWs[(wn_base + l16) * 2 + sg_l];
                    iv8 iacc0 = iv8_zero();
                    iv8 iacc1 = iv8_zero();
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const iv2 a = ld_iv2(&sh.k.sXq0[(wm_base + l16) * 264 + sg * 64 + kk * 16], hi);
                        const iv2 b = ld_iv2(&sh.k.sWq[(wn_base + l16) * LDW_W + sg_l * 64 + kk * 16], hi);
                        iacc0 = wmma_i8(a, b, iacc0);
                        if constexpr (TWO_TERM) {
                            const iv2 a1 = ld_iv2(&sh.k.sXq1[(wm_base + l16) * 264 + sg * 64 + kk * 16], hi);
                            iacc1 = wmma_i8(a1, b, iacc1);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = wm_base + 8 * hi + r;
                        acc[r] = fmaf(static_cast<float>(iacc0[r]), sh.k.sXd0[mr * 4 + sg] * wn_s, acc[r]);
                        if constexpr (TWO_TERM) {
                            acc[r] = fmaf(static_cast<float>(iacc1[r]), sh.k.sXd1[mr * 4 + sg] * wn_s, acc[r]);
                        }
                    }
                }
                sync_lds();
            }
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int mr = wm_base + 8 * hi + r;
            const int cl = wn_base + l16;
            sh.sH[mr * 64 + cl] = d_clamped_relu2(acc[r], clamp_scale);
        }
        sync_lds();

        if (bn < inter) {
            for (int mr = wave; mr < n_m; mr += 8) {
                float u0 = sh.sH[mr * 64 + lane];
                float u1 = sh.sH[mr * 64 + lane + 32];
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const int pid = grp.tok_off + m_base + mr;
                const size_t qbase = static_cast<size_t>(pid) * inter + bn;
                const size_t dbase = static_cast<size_t>(pid) * ng_inter + (bn >> 6);
                wave32_quant_q8_g64<TWO_TERM>(
                    u0, u1, lane,
                    h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                    h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
            }
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

template <int FMT, bool TWO_TERM>
__device__ void moe_w32_grouped_w2_wmma_b32_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_tiles = counts[2];
    if (static_cast<int32_t>(blockIdx.y) >= n_tiles) return;

    constexpr int LDW_W = 264;
    __shared__ __attribute__((aligned(16))) int8_t sWq[32 * LDW_W];
    __shared__ float sWs[32 * 4];
    __shared__ __attribute__((aligned(16))) int8_t sXq0[32 * 264];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (32 * 264) : 16];
    __shared__ float sXd0[32 * 4];
    __shared__ float sXd1[TWO_TERM ? (32 * 4) : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int g = lane >> 3, u8 = lane & 7;
    const int bn = blockIdx.x * 32;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;
    const int qr = tid >> 4;      // 0..7
    const int qsub = tid & 15;    // 0..15
    const int wm = wave >> 1;     // 0..1
    const int wn = wave & 1;      // 0..1
    const int wm_base = wm * 16;
    const int wn_base = wn * 16;
    const int r_tile = (bn + wave * 8 < latent) ? (bn + wave * 8) : (latent - 8);

    for (int ty = static_cast<int>(blockIdx.y); ty < n_tiles; ty += static_cast<int>(gridDim.y)) {
        const MoeWmmaTile tile = wmma_tiles[ty];
        if (tile.m_tile_off >= 0) continue;
        const int m_base = static_cast<int32_t>(static_cast<uint32_t>(tile.m_tile_off) & 0x7FFFFFFFu);
        const GpuActiveGroup grp = groups[tile.grp_idx];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int n_m = (grp.tok_cnt - m_base < 32) ? (grp.tok_cnt - m_base) : 32;

        const int8_t* x0_rows[4];
        const int8_t* x1_rows[4];
        const float* d0_rows[4];
        const float* d1_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = qr + k * 8;
            const int cr = (r < n_m) ? r : (n_m - 1);
            const int pid = grp.tok_off + m_base + cr;
            x0_rows[k] = h_q0 + static_cast<size_t>(pid) * inter;
            d0_rows[k] = h_d0 + static_cast<size_t>(pid) * ng_tot;
            if constexpr (TWO_TERM) {
                x1_rows[k] = h_q1 + static_cast<size_t>(pid) * inter;
                d1_rows[k] = h_d1 + static_cast<size_t>(pid) * ng_tot;
            }
        }

        const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w2_off);
        fv8 acc = fv8_zero();

        for (int sb = 0; sb < nsb; ++sb) {
            uint32_t dp[4], sr[8];
            uint4 pl_v;
            uint2 hi_v;
            load_w32_moe_tile<FMT, false>(w_mat, r_tile, nsb, sb, lane, dp, sr, pl_v, hi_v);

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                const int drow = wave * 8 + r;
                if (u8 == 0) {
                    sWs[drow * 4 + g] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                }
                const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                int32_t w0, w1;
                if constexpr (FMT == FMT_S2_K) {
                    decode_s2k_u16_i8(lo16, w0, w1);
                } else {
                    const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                    const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                    decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                }
                *reinterpret_cast<uint2*>(&sWq[drow * LDW_W + g * 64 + u8 * 8]) =
                    make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1));
            }

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = qr + k * 8;
                const uint4 a = *reinterpret_cast<const uint4*>(x0_rows[k] + sb * 256 + qsub * 16);
                uint32_t* p = reinterpret_cast<uint32_t*>(sXq0 + r * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(p + 0) = make_uint2(a.x, a.y);
                *reinterpret_cast<uint2*>(p + 2) = make_uint2(a.z, a.w);
                if constexpr (TWO_TERM) {
                    const uint4 b = *reinterpret_cast<const uint4*>(x1_rows[k] + sb * 256 + qsub * 16);
                    uint32_t* q = reinterpret_cast<uint32_t*>(sXq1 + r * 264 + qsub * 16);
                    *reinterpret_cast<uint2*>(q + 0) = make_uint2(b.x, b.y);
                    *reinterpret_cast<uint2*>(q + 2) = make_uint2(b.z, b.w);
                }
                if (qsub < 4) {
                    sXd0[r * 4 + qsub] = d0_rows[k][sb * 4 + qsub];
                    if constexpr (TWO_TERM) sXd1[r * 4 + qsub] = d1_rows[k][sb * 4 + qsub];
                }
            }
            sync_lds();

#pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const float wn_s = sWs[(wn_base + l16) * 4 + sg];
                iv8 iacc0 = iv8_zero();
                iv8 iacc1 = iv8_zero();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const iv2 a = ld_iv2(&sXq0[(wm_base + l16) * 264 + sg * 64 + kk * 16], hi);
                    const iv2 b = ld_iv2(&sWq[(wn_base + l16) * LDW_W + sg * 64 + kk * 16], hi);
                    iacc0 = wmma_i8(a, b, iacc0);
                    if constexpr (TWO_TERM) {
                        const iv2 a1 = ld_iv2(&sXq1[(wm_base + l16) * 264 + sg * 64 + kk * 16], hi);
                        iacc1 = wmma_i8(a1, b, iacc1);
                    }
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = wm_base + 8 * hi + r;
                    acc[r] = fmaf(static_cast<float>(iacc0[r]), sXd0[mr * 4 + sg] * wn_s, acc[r]);
                    if constexpr (TWO_TERM) {
                        acc[r] = fmaf(static_cast<float>(iacc1[r]), sXd1[mr * 4 + sg] * wn_s, acc[r]);
                    }
                }
            }
            if (sb + 1 < nsb) sync_lds();
        }

        const int n = bn + wn_base + l16;
        if (n < latent) {
            if (y_pairs != nullptr && orig_pair_ids != nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = wm_base + 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + n] = acc[r];
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = wm_base + 8 * hi + r;
                    if (mr < n_m) {
                        const int pid = grp.tok_off + m_base + mr;
                        atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + n], pair_w[pid] * acc[r]);
                    }
                }
            }
        }
        if (ty + static_cast<int>(gridDim.y) < n_tiles) sync_lds();
    }
}

// Fast Tc == 1 W1/W2 (zero grouping, zero memset, optional fused z_rot->Q8 quantization)
template <int FMT, int RW, bool TWO_TERM, bool W32, bool FROM_F32, bool NT_LOAD = false, int NR_TILES = 1, int KC_1T = 1024>
__device__ void moe_tc1_w1_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const int32_t* __restrict__ topk_idx,
    int32_t E, int32_t topk,
    const float* __restrict__ z_rot,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu, int32_t* __restrict__ counts, int32_t* __restrict__ cpu_cnt,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    constexpr int KC = TWO_TERM ? 2048 : KC_1T;
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC : 16];
    __shared__ float s_d0[NG_C];
    __shared__ float s_d1[TWO_TERM ? NG_C : 4];
    __shared__ float sH[NR_TILES * 64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int k_slot = blockIdx.y;

    if (k_slot == 0) {
        // Zero z_out_gpu in parallel across all gx1 * 256 threads before w2 launches
        if (z_out_gpu != nullptr) {
            const int g_tid = blockIdx.x * 256 + tid;
            const int g_str = gridDim.x * 256;
            if ((latent & 3) == 0 && (reinterpret_cast<uintptr_t>(z_out_gpu) & 15u) == 0u) {
                const int n4 = latent >> 2;
                float4* z4 = reinterpret_cast<float4*>(z_out_gpu);
                for (int i = g_tid; i < n4; i += g_str) z4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                for (int i = g_tid; i < latent; i += g_str) z_out_gpu[i] = 0.0f;
            }
        }
        if (blockIdx.x == 0 && wave == 0) {
            bool hit = false;
            if (lane < topk) {
                const int e_k = topk_idx[lane];
                hit = (e_k >= 0 && e_k < E && descs[e_k].resident != 0);
            }
            const int gpu_hits = static_cast<int>(__popcll(__ballot(hit ? 1 : 0)));
            if (lane == 0) {
                if (counts != nullptr) {
                    counts[0] = gpu_hits;
                    counts[1] = gpu_hits;
                    counts[2] = 0;
                    counts[3] = gpu_hits;
                }
                if (cpu_cnt != nullptr) *cpu_cnt = topk - gpu_hits;
            }
        }
    }

    if (k_slot >= topk) return;
    const int e = topk_idx[k_slot];
    if (e < 0 || e >= E || !descs[e].resident) return;
    const GpuExpertDescDev ed = descs[e];

    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * (64 * NR_TILES);
    const int row0 = col0 + wave * RW;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x * NR_TILES;

    const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
    const uint8_t* rp[RW];
    if constexpr (!W32) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int rr = (row0 + r < inter) ? (row0 + r) : (inter - 1);
            rp[r] = w_base + static_cast<size_t>(rr) * nsb * SB;
        }
    }

    float acc[NR_TILES * RW];
#pragma unroll
    for (int r = 0; r < NR_TILES * RW; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < latent; k0 += KC) {
        const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        if constexpr (FROM_F32) {
            for (int gg = wave; gg < ngc; gg += 8) {
                const int col = k0 + (gg << 6);
                const float u0 = z_rot[col + lane];
                const float u1 = z_rot[col + lane + 32];
                wave32_quant_q8_g64<TWO_TERM>(
                    u0, u1, lane,
                    s_q0 + (gg << 6), TWO_TERM ? (s_q1 + (gg << 6)) : nullptr,
                    s_d0 + gg, TWO_TERM ? (s_d1 + gg) : nullptr);
            }
        } else {
            const int n16 = kc >> 4;
            for (int i = tid; i < n16; i += 256) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(z_q0 + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(z_q1 + k0 + c);
                }
            }
            for (int gg = tid; gg < ngc; gg += 256) {
                s_d0[gg] = z_d0[g0 + gg];
                if constexpr (TWO_TERM) s_d1[gg] = z_d1[g0 + gg];
            }
        }
        sync_lds();

        const int sb0 = k0 >> 8;
        const int nsbc = kc >> 8;
        for (int s = 0; s < nsbc; ++s) {
            const int sg_loc = (s << 2) + g;
            const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
            const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
            const int32_t x0a = static_cast<int32_t>(u0.x);
            const int32_t x0b = static_cast<int32_t>(u0.y);
            const float d0 = s_d0[sg_loc];
            int32_t x1a = 0, x1b = 0;
            float d1 = 0.0f;
            if constexpr (TWO_TERM) {
                const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                x1a = static_cast<int32_t>(u1.x);
                x1b = static_cast<int32_t>(u1.y);
                d1 = s_d1[sg_loc];
            }
            if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
#pragma unroll
                for (int nt = 0; nt < NR_TILES; ++nt) {
                    const int r_tile = col0 + nt * 64 + wave * 8;
                    if (r_tile >= inter) break;
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, NT_LOAD>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[nt * RW + r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[nt * RW + r]));
                        } else {
                            acc[nt * RW + r] = fmaf(static_cast<float>(i0), eff * d0, acc[nt * RW + r]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                    const float eff = sk_eff_i8<FMT>(blk, g);
                    int32_t w0, w1;
                    decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
                    int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                    if constexpr (TWO_TERM) {
                        int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                        acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                    } else {
                        acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                    }
                }
            }
        }
        if (k0 + KC < latent) sync_lds();
    }

#pragma unroll
    for (int nt = 0; nt < NR_TILES; ++nt) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float sum = wave32_sum(acc[nt * RW + r]);
            if (lane == 0) sH[nt * 64 + wave * RW + r] = d_clamped_relu2(sum, clamp_scale);
        }
    }
    sync_lds();

    if (wave < NR_TILES) {
        const int col_t = col0 + wave * 64;
        if (col_t < inter) {
            float u0 = sH[wave * 64 + lane];
            float u1 = sH[wave * 64 + lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(k_slot) * inter + col_t;
            const size_t dbase = static_cast<size_t>(k_slot) * ng_inter + g_inter0 + wave;
            wave32_quant_q8_g64<TWO_TERM>(
                u0, u1, lane, h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
    }
}

template <int FMT, int RW, bool TWO_TERM, bool W32, bool NT_LOAD = false>
__device__ void moe_tc1_w2_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t E, int32_t topk,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int k_slot = blockIdx.y;
    if (k_slot >= topk) return;
    const int e = topk_idx[k_slot];
    if (e < 0 || e >= E || !descs[e].resident) return;
    const GpuExpertDescDev ed = descs[e];
    const float pw = topk_w[k_slot];

    constexpr int KC = TWO_TERM ? 2048 : 4096;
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
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
    const uint8_t* rp[RW];
    if constexpr (!W32) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int rr = (row0 + r < latent) ? (row0 + r) : (latent - 1);
            rp[r] = w_base + static_cast<size_t>(rr) * nsb * SB;
        }
    }

    const int8_t* x0_row = h_q0 + static_cast<size_t>(k_slot) * inter;
    const int8_t* x1_row = TWO_TERM ? (h_q1 + static_cast<size_t>(k_slot) * inter) : nullptr;
    const float* d0_row = h_d0 + static_cast<size_t>(k_slot) * ng_tot;
    const float* d1_row = TWO_TERM ? (h_d1 + static_cast<size_t>(k_slot) * ng_tot) : nullptr;

    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < inter; k0 += KC) {
        const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < n16; i += 256) {
            const int c = i << 4;
            *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int gg = tid; gg < ngc; gg += 256) {
            s_d0[gg] = d0_row[g0 + gg];
            if constexpr (TWO_TERM) s_d1[gg] = d1_row[g0 + gg];
        }
        sync_lds();

        if (row0 < latent) {
            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = 0; s < nsbc; ++s) {
                const int sg_loc = (s << 2) + g;
                const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
                const int32_t x0a = static_cast<int32_t>(u0.x);
                const int32_t x0b = static_cast<int32_t>(u0.y);
                const float d0 = s_d0[sg_loc];
                int32_t x1a = 0, x1b = 0;
                float d1 = 0.0f;
                if constexpr (TWO_TERM) {
                    const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                    x1a = static_cast<int32_t>(u1.x);
                    x1b = static_cast<int32_t>(u1.y);
                    d1 = s_d1[sg_loc];
                }
                if constexpr (W32 && (FMT == FMT_S2_K || FMT == FMT_S3_K)) {
                    uint32_t dp[4], sr[8];
                    uint4 pl_v;
                    uint2 hi_v;
                    load_w32_moe_tile<FMT, NT_LOAD>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                        const float eff = sk_eff_i8<FMT>(blk, g);
                        int32_t w0, w1;
                        decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                }
            }
        }
        if (k0 + KC < inter) sync_lds();
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r >= latent) break;
        const float sum = wave32_sum(acc[r]);
        if (lane == 0) {
            if (y_pairs != nullptr) {
                y_pairs[static_cast<size_t>(k_slot) * latent + row0 + r] = sum;
            } else {
                atomicAdd(&z_out_gpu[row0 + r], pw * sum);
            }
        }
    }
}

extern "C" {

__device__ __forceinline__ void warp_route_topk_token(
    const float* __restrict__ logits_row,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_idx_row,
    float* __restrict__ topk_w_row,
    int32_t E, int32_t topk, int32_t use_bias, float routed_scale, int lane) {
    float p_r[16];
    float sel_r[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int eid = (c << 5) + lane;
        if (eid < E) {
            const float p = d_sigmoid(logits_row[eid]);
            p_r[c] = p;
            sel_r[c] = p + ((use_bias && biases) ? biases[eid] : 0.0f);
        } else {
            p_r[c] = 0.0f;
            sel_r[c] = -1e30f;
        }
    }

    float sum_p = 0.0f;
    int32_t chosen_idx[16];
    float chosen_p[16];
    for (int k = 0; k < topk; ++k) {
        float best_v = -1e30f;
        int32_t best_id = -1;
        float best_p = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int eid = (c << 5) + lane;
            const float sv = sel_r[c];
            if (eid < E && (best_id < 0 || sv > best_v || (sv == best_v && eid > best_id))) {
                best_v = sv;
                best_id = eid;
                best_p = p_r[c];
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oid = __shfl_xor(best_id, off, 32);
            const float op = __shfl_xor(best_p, off, 32);
            if (oid >= 0 && (best_id < 0 || ov > best_v || (ov == best_v && oid > best_id))) {
                best_v = ov;
                best_id = oid;
                best_p = op;
            }
        }
        if ((best_id & 31) == lane && best_id >= 0) sel_r[best_id >> 5] = -1e30f;
        if (lane == 0) {
            chosen_idx[k] = best_id;
            chosen_p[k] = best_p;
            sum_p += best_p;
        }
    }
    if (lane == 0) {
        const float inv = (sum_p > 0.0f) ? (routed_scale / sum_p) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            topk_idx_row[k] = chosen_idx[k];
            topk_w_row[k] = chosen_p[k] * inv;
        }
    }
}

}  // extern "C"

template <bool NT_STORE = false>
__device__ __forceinline__ void copy_moe_doorbell_payload_core(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ z_rot,
    uint64_t mapped_payload_addr,
    int32_t n_pairs,
    int32_t n_z) {
    uint32_t* __restrict__ mapped_payload = reinterpret_cast<uint32_t*>(mapped_payload_addr);
    const int tot = 2 * n_pairs + n_z;
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstr = gridDim.x * blockDim.x;
    auto load_w = [&](int idx) -> uint32_t {
        if (idx < n_pairs) return static_cast<uint32_t>(topk_idx[idx]);
        if (idx < 2 * n_pairs) return __builtin_bit_cast(uint32_t, topk_w[idx - n_pairs]);
        return __builtin_bit_cast(uint32_t, z_rot[idx - 2 * n_pairs]);
    };

    if ((mapped_payload_addr & 15u) == 0u && tot >= 4) {
        const int tot4 = tot >> 2;
        uint4* __restrict__ pay4 = reinterpret_cast<uint4*>(mapped_payload);
        const bool z_aligned = ((n_pairs & 1) == 0) && ((reinterpret_cast<uintptr_t>(z_rot) & 15u) == 0u);
        for (int q = gtid; q < tot4; q += gstr) {
            const int idx = q << 2;
            uint4 v;
            if (z_aligned && idx >= 2 * n_pairs) {
                v = *reinterpret_cast<const uint4*>(z_rot + (idx - 2 * n_pairs));
            } else {
                v = make_uint4(load_w(idx), load_w(idx + 1), load_w(idx + 2), load_w(idx + 3));
            }
            if constexpr (NT_STORE) {
                __builtin_nontemporal_store(__builtin_bit_cast(uv4_t, v), reinterpret_cast<uv4_t*>(&pay4[q]));
            } else {
                pay4[q] = v;
            }
        }
        for (int idx = (tot4 << 2) + gtid; idx < tot; idx += gstr) {
            mapped_payload[idx] = load_w(idx);
        }
    } else {
        for (int idx = gtid; idx < tot; idx += gstr) {
            mapped_payload[idx] = load_w(idx);
        }
    }
}

template <bool NT_STORE = false>
__device__ __forceinline__ void write_moe_doorbell_core(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ z_rot,
    uint64_t mapped_payload_addr,
    uint64_t mapped_seq_addr,
    int32_t n_pairs,
    int32_t n_z,
    uint64_t seq_val) {
    uint64_t* __restrict__ mapped_seq = reinterpret_cast<uint64_t*>(mapped_seq_addr);
    copy_moe_doorbell_payload_core<NT_STORE>(topk_idx, topk_w, z_rot, mapped_payload_addr, n_pairs, n_z);
    __syncthreads();
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(mapped_seq, seq_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

extern "C" {

__global__ void __launch_bounds__(32) k_moe_route_topk(
    uint64_t logits_addr, uint64_t biases_addr,
    uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t T, int32_t E, int32_t topk, int32_t use_bias, float routed_scale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    warp_route_topk_token(
        reinterpret_cast<const float*>(logits_addr) + static_cast<size_t>(t) * E,
        reinterpret_cast<const float*>(biases_addr),
        reinterpret_cast<int32_t*>(topk_idx_addr) + static_cast<size_t>(t) * topk,
        reinterpret_cast<float*>(topk_w_addr) + static_cast<size_t>(t) * topk,
        E, topk, use_bias, routed_scale, threadIdx.x & 31);
}

__global__ void __launch_bounds__(256) k_pack_moe_d2h(
    uint64_t topk_idx_addr, uint64_t topk_w_addr, uint64_t z_rot_addr,
    uint64_t packed_out_addr, int32_t n_pairs, int32_t n_z) {
    const int32_t* __restrict__ topk_idx = reinterpret_cast<const int32_t*>(topk_idx_addr);
    const float* __restrict__ topk_w = reinterpret_cast<const float*>(topk_w_addr);
    const float* __restrict__ z_rot = reinterpret_cast<const float*>(z_rot_addr);
    uint32_t* __restrict__ packed_out = reinterpret_cast<uint32_t*>(packed_out_addr);

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = 2 * n_pairs + n_z;
    if (idx >= tot) return;
    if (idx < n_pairs) {
        packed_out[idx] = static_cast<uint32_t>(topk_idx[idx]);
    } else if (idx < 2 * n_pairs) {
        packed_out[idx] = __builtin_bit_cast(uint32_t, topk_w[idx - n_pairs]);
    } else {
        packed_out[idx] = __builtin_bit_cast(uint32_t, z_rot[idx - 2 * n_pairs]);
    }
}

// Extended up to Tc <= 64 using 512 threads + coalesced uint4 writes + single __threadfence_system()
__global__ void __launch_bounds__(512) k_write_moe_doorbell(
    uint64_t topk_idx_addr, uint64_t topk_w_addr, uint64_t z_rot_addr,
    uint64_t mapped_payload_addr, uint64_t mapped_seq_addr,
    int32_t n_pairs, int32_t n_z, uint64_t seq_val) {
    write_moe_doorbell_core<false>(
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        reinterpret_cast<const float*>(z_rot_addr),
        mapped_payload_addr, mapped_seq_addr, n_pairs, n_z, seq_val);
}

__global__ void __launch_bounds__(512) k_write_moe_doorbell_nt(
    uint64_t topk_idx_addr, uint64_t topk_w_addr, uint64_t z_rot_addr,
    uint64_t mapped_payload_addr, uint64_t mapped_seq_addr,
    int32_t n_pairs, int32_t n_z, uint64_t seq_val) {
    write_moe_doorbell_core<true>(
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        reinterpret_cast<const float*>(z_rot_addr),
        mapped_payload_addr, mapped_seq_addr, n_pairs, n_z, seq_val);
}

__global__ void __launch_bounds__(256) k_copy_moe_doorbell_payload(
    uint64_t topk_idx_addr, uint64_t topk_w_addr, uint64_t z_rot_addr,
    uint64_t mapped_payload_addr, int32_t n_pairs, int32_t n_z) {
    copy_moe_doorbell_payload_core(
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        reinterpret_cast<const float*>(z_rot_addr),
        mapped_payload_addr, n_pairs, n_z);
}

__global__ void __launch_bounds__(32) k_signal_moe_doorbell_seq(
    uint64_t mapped_seq_addr, uint64_t seq_val) {
    __threadfence_system();
    if (threadIdx.x == 0) {
        __hip_atomic_store(
            reinterpret_cast<uint64_t*>(mapped_seq_addr), seq_val,
            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Fuses fwht64(z_in -> z_rot) + warp-register moe_route_topk + optional uint4 doorbell + seq store
__global__ void __launch_bounds__(512) k_moe_fwht_route_topk_doorbell(
    uint64_t z_in_addr, uint64_t z_rot_addr,
    uint64_t logits_addr, uint64_t biases_addr,
    uint64_t topk_idx_addr, uint64_t topk_w_addr,
    uint64_t mapped_payload_addr, uint64_t mapped_seq_addr,
    int32_t T, int32_t E, int32_t topk, int32_t latent,
    int32_t use_bias, float routed_scale, uint64_t seq_val) {
    const float* __restrict__ z_in = reinterpret_cast<const float*>(z_in_addr);
    float* __restrict__ z_rot = reinterpret_cast<float*>(z_rot_addr);
    const float* __restrict__ logits = reinterpret_cast<const float*>(logits_addr);
    const float* __restrict__ biases = reinterpret_cast<const float*>(biases_addr);
    int32_t* __restrict__ topk_idx = reinterpret_cast<int32_t*>(topk_idx_addr);
    float* __restrict__ topk_w = reinterpret_cast<float*>(topk_w_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (z_in != nullptr && latent > 0) {
        const int ng = latent >> 6;
        const int tot_g = T * ng;
        for (int gi = wave; gi < tot_g; gi += 16) {
            const int tok = gi / ng;
            const int gg = gi - tok * ng;
            const size_t base = static_cast<size_t>(tok) * latent + (gg << 6);
            float v0 = z_in[base + lane];
            float v1 = z_in[base + lane + 32];
            wave32_fwht64(v0, v1, lane);
            z_rot[base + lane] = v0;
            z_rot[base + lane + 32] = v1;
        }
    }

    for (int t = wave; t < T; t += 16) {
        warp_route_topk_token(
            logits + static_cast<size_t>(t) * E,
            biases,
            topk_idx + static_cast<size_t>(t) * topk,
            topk_w + static_cast<size_t>(t) * topk,
            E, topk, use_bias, routed_scale, lane);
    }

    if (mapped_payload_addr != 0u && mapped_seq_addr != 0u) {
        __syncthreads();
        write_moe_doorbell_core<true>(
            topk_idx, topk_w, z_rot,
            mapped_payload_addr, mapped_seq_addr,
            T * topk, T * latent, seq_val);
    }
}

__device__ __forceinline__ void wait_add_or_write_mapped_cpu_moe_core(
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    int32_t n_elems, int32_t overwrite, uint64_t max_spins, uint64_t timed_out_addr,
    const int32_t* __restrict__ cpu_cnt_ptr) {
    __shared__ int32_t s_ok;
    float* __restrict__ z_out_gpu = reinterpret_cast<float*>(z_out_gpu_addr);
    const uint32_t* __restrict__ mapped_cpu_u32 = reinterpret_cast<const uint32_t*>(mapped_z_out_cpu_addr);
    const uint64_t* __restrict__ cpu_done_seq = reinterpret_cast<const uint64_t*>(mapped_cpu_done_seq_addr);
    int32_t* __restrict__ timed_out = reinterpret_cast<int32_t*>(timed_out_addr);

    if (threadIdx.x == 0) {
        if (!overwrite && cpu_cnt_ptr != nullptr && *cpu_cnt_ptr == 0) {
            s_ok = 2; // Fast skip: 0 CPU experts hit this layer
        } else {
            uint64_t spins = 0;
            int32_t ok = 1;
            while (__hip_atomic_load(cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_val) {
                __builtin_amdgcn_s_sleep(4);
                if (max_spins > 0 && ++spins >= max_spins) {
                    ok = 0;
                    break;
                }
            }
            s_ok = ok;
            if (!ok && timed_out) *timed_out = 1;
        }
    }
    __syncthreads();
    if (s_ok != 1) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if ((n_elems & 3) == 0 && (mapped_z_out_cpu_addr & 15u) == 0u && (z_out_gpu_addr & 15u) == 0u) {
        const uv4_t* __restrict__ src4 = reinterpret_cast<const uv4_t*>(mapped_z_out_cpu_addr);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(z_out_gpu);
        const int n4 = n_elems >> 2;
        for (int i = threadIdx.x; i < n4; i += 512) {
            const uint4 raw = __builtin_bit_cast(uint4, __builtin_nontemporal_load(src4 + i));
            const float4 v = make_float4(
                __builtin_bit_cast(float, raw.x),
                __builtin_bit_cast(float, raw.y),
                __builtin_bit_cast(float, raw.z),
                __builtin_bit_cast(float, raw.w));
            if (overwrite) {
                dst4[i] = v;
            } else {
                const float4 prev = dst4[i];
                dst4[i] = make_float4(prev.x + v.x, prev.y + v.y, prev.z + v.z, prev.w + v.w);
            }
        }
    } else if ((n_elems & 1) == 0 && (mapped_z_out_cpu_addr & 7u) == 0u && (z_out_gpu_addr & 7u) == 0u) {
        const uint64_t* __restrict__ src64 = reinterpret_cast<const uint64_t*>(mapped_z_out_cpu_addr);
        float2* __restrict__ dst2 = reinterpret_cast<float2*>(z_out_gpu);
        const int n2 = n_elems >> 1;
        for (int i = threadIdx.x; i < n2; i += 512) {
            const uint64_t raw = __hip_atomic_load(src64 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float v0 = __builtin_bit_cast(float, static_cast<uint32_t>(raw & 0xFFFFFFFFu));
            const float v1 = __builtin_bit_cast(float, static_cast<uint32_t>(raw >> 32));
            if (overwrite) {
                dst2[i] = make_float2(v0, v1);
            } else {
                const float2 prev = dst2[i];
                dst2[i] = make_float2(prev.x + v0, prev.y + v1);
            }
        }
    } else {
        for (int i = threadIdx.x; i < n_elems; i += 512) {
            const uint32_t bits = __hip_atomic_load(mapped_cpu_u32 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float v = __builtin_bit_cast(float, bits);
            if (overwrite) z_out_gpu[i] = v;
            else z_out_gpu[i] += v;
        }
    }
}

__global__ void __launch_bounds__(512) k_wait_add_mapped_cpu_moe(
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    int32_t n_elems, uint64_t max_spins, uint64_t timed_out_addr) {
    wait_add_or_write_mapped_cpu_moe_core(
        z_out_gpu_addr, mapped_z_out_cpu_addr, mapped_cpu_done_seq_addr, seq_val,
        n_elems, 0, max_spins, timed_out_addr, nullptr);
}

__global__ void __launch_bounds__(512) k_wait_add_or_write_mapped_cpu_moe(
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    int32_t n_elems, int32_t overwrite, uint64_t max_spins, uint64_t timed_out_addr) {
    wait_add_or_write_mapped_cpu_moe_core(
        z_out_gpu_addr, mapped_z_out_cpu_addr, mapped_cpu_done_seq_addr, seq_val,
        n_elems, overwrite, max_spins, timed_out_addr, nullptr);
}

__global__ void __launch_bounds__(512) k_wait_add_or_write_mapped_cpu_moe_skip(
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    int32_t n_elems, int32_t overwrite, uint64_t max_spins, uint64_t timed_out_addr,
    uint64_t cpu_cnt_addr) {
    wait_add_or_write_mapped_cpu_moe_core(
        z_out_gpu_addr, mapped_z_out_cpu_addr, mapped_cpu_done_seq_addr, seq_val,
        n_elems, overwrite, max_spins, timed_out_addr, reinterpret_cast<const int32_t*>(cpu_cnt_addr));
}

// Fuses waiting/adding mapped CPU MoE output + RMSNorm (+ optional out_f32, FWHT64, Q8_G64 quant) for T <= 8, latent == 768
__global__ void __launch_bounds__(512) k_wait_add_cpu_moe_rmsnorm_q8(
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    int32_t overwrite, uint64_t max_spins, uint64_t timed_out_addr, uint64_t cpu_cnt_addr,
    uint64_t norm_w_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ int32_t s_ok;
    __shared__ float s_z[8 * 768];
    __shared__ float s_g_ss[8][12];
    __shared__ float s_inv[8];

    float* __restrict__ z_out_gpu = reinterpret_cast<float*>(z_out_gpu_addr);
    const uint32_t* __restrict__ mapped_cpu_u32 = reinterpret_cast<const uint32_t*>(mapped_z_out_cpu_addr);
    const uint64_t* __restrict__ cpu_done_seq = reinterpret_cast<const uint64_t*>(mapped_cpu_done_seq_addr);
    int32_t* __restrict__ timed_out = reinterpret_cast<int32_t*>(timed_out_addr);
    const int32_t* __restrict__ cpu_cnt_ptr = reinterpret_cast<const int32_t*>(cpu_cnt_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        if (!overwrite && cpu_cnt_ptr != nullptr && *cpu_cnt_ptr == 0) {
            s_ok = 2;
        } else {
            uint64_t spins = 0;
            int32_t ok = 1;
            while (__hip_atomic_load(cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_val) {
                __builtin_amdgcn_s_sleep(4);
                if (max_spins > 0 && ++spins >= max_spins) {
                    ok = 0;
                    break;
                }
            }
            s_ok = ok;
            if (!ok && timed_out) *timed_out = 1;
        }
    }
    __syncthreads();
    if (s_ok == 0) return;

    const int n_elems = T * 768;
    if (s_ok == 1) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((mapped_z_out_cpu_addr & 15u) == 0u && (z_out_gpu_addr & 15u) == 0u) {
            const uv4_t* __restrict__ src4 = reinterpret_cast<const uv4_t*>(mapped_z_out_cpu_addr);
            float4* __restrict__ dst4 = reinterpret_cast<float4*>(z_out_gpu);
            float4* __restrict__ sz4 = reinterpret_cast<float4*>(s_z);
            const int n4 = n_elems >> 2;
            for (int i = tid; i < n4; i += 512) {
                const uint4 raw = __builtin_bit_cast(uint4, __builtin_nontemporal_load(src4 + i));
                float4 v = make_float4(
                    __builtin_bit_cast(float, raw.x),
                    __builtin_bit_cast(float, raw.y),
                    __builtin_bit_cast(float, raw.z),
                    __builtin_bit_cast(float, raw.w));
                if (!overwrite) {
                    const float4 prev = dst4[i];
                    v = make_float4(prev.x + v.x, prev.y + v.y, prev.z + v.z, prev.w + v.w);
                }
                dst4[i] = v;
                sz4[i] = v;
            }
        } else {
            for (int i = tid; i < n_elems; i += 512) {
                const uint32_t bits = __hip_atomic_load(mapped_cpu_u32 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float v = __builtin_bit_cast(float, bits);
                if (!overwrite) v += z_out_gpu[i];
                z_out_gpu[i] = v;
                s_z[i] = v;
            }
        }
    } else {
        if ((z_out_gpu_addr & 15u) == 0u) {
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(z_out_gpu);
            float4* __restrict__ sz4 = reinterpret_cast<float4*>(s_z);
            const int n4 = n_elems >> 2;
            for (int i = tid; i < n4; i += 512) sz4[i] = src4[i];
        } else {
            for (int i = tid; i < n_elems; i += 512) s_z[i] = z_out_gpu[i];
        }
    }
    __syncthreads();

    const int n_t_groups = T * 12;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int gi = wave + k * 16;
        if (gi < n_t_groups) {
            const int tok = gi / 12;
            const int g = gi - tok * 12;
            const int d0 = g * 64 + lane;
            const float v0 = s_z[tok * 768 + d0];
            const float v1 = s_z[tok * 768 + d0 + 32];
            const float wss = wave32_sum(fmaf(v0, v0, v1 * v1));
            if (lane == 0) s_g_ss[tok][g] = wss;
        }
    }
    __syncthreads();
    if (tid < T) {
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < 12; ++g) tot += s_g_ss[tid][g];
        s_inv[tid] = rsqrtf(tot * (1.0f / 768.0f) + eps);
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int gi = wave + k * 16;
        if (gi < n_t_groups) {
            const int tok = gi / 12;
            const int g = gi - tok * 12;
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            const float inv = s_inv[tok];
            float u0 = s_z[tok * 768 + d0] * inv * norm_w[d0];
            float u1 = s_z[tok * 768 + d1] * inv * norm_w[d1];
            const size_t qbase = static_cast<size_t>(tok) * 768 + d0 - lane;
            if (out_f32) {
                const size_t ob = static_cast<size_t>(tok) * 768;
                out_f32[ob + d0] = u0;
                out_f32[ob + d1] = u1;
            }
            if (q0_out) {
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t dbase = static_cast<size_t>(tok) * 12 + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    }
}

// Single-CTA y_pairs reduction + optional mapped CPU MoE wait-add (ld_nt) + optional z_out_gpu + RMSNorm + FWHT64 + Q8_G64 (T <= 16, latent == 768)
__global__ void __launch_bounds__(512) k_reduce_moe_pairs_wait_cpu_rmsnorm_q8(
    uint64_t y_pairs_addr, uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t topk,
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    uint64_t max_spins, uint64_t timed_out_addr, uint64_t cpu_cnt_addr,
    uint64_t norm_w_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ int32_t s_ok;
    __shared__ float s_g_ss[16][12];
    __shared__ float s_inv[16];
    __shared__ uint8_t s_pair_res[512];
    __shared__ float s_pair_w[512];

    const float* __restrict__ y_pairs = reinterpret_cast<const float*>(y_pairs_addr);
    const GpuExpertDescDev* __restrict__ descs = reinterpret_cast<const GpuExpertDescDev*>(descs_addr);
    const int32_t* __restrict__ topk_idx = reinterpret_cast<const int32_t*>(topk_idx_addr);
    const float* __restrict__ topk_w = reinterpret_cast<const float*>(topk_w_addr);
    float* __restrict__ z_out_gpu = reinterpret_cast<float*>(z_out_gpu_addr);
    const float* __restrict__ mapped_z_out_cpu = reinterpret_cast<const float*>(mapped_z_out_cpu_addr);
    const uint64_t* __restrict__ cpu_done_seq = reinterpret_cast<const uint64_t*>(mapped_cpu_done_seq_addr);
    int32_t* __restrict__ timed_out = reinterpret_cast<int32_t*>(timed_out_addr);
    const int32_t* __restrict__ cpu_cnt_ptr = reinterpret_cast<const int32_t*>(cpu_cnt_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_pairs = T * topk;

    if (y_pairs != nullptr && n_pairs <= 512 && tid < n_pairs) {
        const int e = topk_idx[tid];
        const bool res = (e >= 0 && e < E && descs[e].resident != 0);
        s_pair_res[tid] = res ? 1 : 0;
        s_pair_w[tid] = res ? topk_w[tid] : 0.0f;
    }
    __syncthreads();

    // Accumulate ALL GPU y_pairs BEFORE spinning on CPU doorbell completion!
    const int n_t_groups = T * 12;
    const bool cached_pairs = (n_pairs <= 512);
    float u0_arr[12], u1_arr[12];
#pragma unroll
    for (int k_it = 0; k_it < 12; ++k_it) {
        const int gi = wave + k_it * 16;
        if (gi >= n_t_groups) break;
        const int tok = gi / 12;
        const int g = gi - tok * 12;
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        float a0 = 0.0f, a1 = 0.0f;
        if (y_pairs != nullptr) {
            const int base_k = tok * topk;
            if (cached_pairs) {
                for (int k = 0; k < topk; ++k) {
                    const int pair = base_k + k;
                    if (s_pair_res[pair]) {
                        const size_t yoff = static_cast<size_t>(pair) * 768;
                        const float w = s_pair_w[pair];
                        a0 = fmaf(w, y_pairs[yoff + d0], a0);
                        a1 = fmaf(w, y_pairs[yoff + d1], a1);
                    }
                }
            } else {
                for (int k = 0; k < topk; ++k) {
                    const int pair = base_k + k;
                    const int e = topk_idx[pair];
                    if (e >= 0 && e < E && descs[e].resident) {
                        const size_t yoff = static_cast<size_t>(pair) * 768;
                        const float w = topk_w[pair];
                        a0 = fmaf(w, y_pairs[yoff + d0], a0);
                        a1 = fmaf(w, y_pairs[yoff + d1], a1);
                    }
                }
            }
        }
        u0_arr[k_it] = a0;
        u1_arr[k_it] = a1;
    }

    if (tid == 0) {
        if (mapped_z_out_cpu == nullptr || cpu_done_seq == nullptr ||
            (cpu_cnt_ptr != nullptr && *cpu_cnt_ptr == 0)) {
            s_ok = 2;
        } else {
            uint64_t spins = 0;
            int32_t ok = 1;
            while (__hip_atomic_load(cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_val) {
                __builtin_amdgcn_s_sleep(4);
                if (max_spins > 0 && ++spins >= max_spins) {
                    ok = 0;
                    break;
                }
            }
            s_ok = ok;
            if (!ok && timed_out) *timed_out = 1;
        }
    }
    __syncthreads();
    if (s_ok == 0) return;
    if (s_ok == 1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

#pragma unroll
    for (int k_it = 0; k_it < 12; ++k_it) {
        const int gi = wave + k_it * 16;
        if (gi >= n_t_groups) break;
        const int tok = gi / 12;
        const int g = gi - tok * 12;
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        float a0 = u0_arr[k_it];
        float a1 = u1_arr[k_it];
        if (s_ok == 1) {
            const size_t zoff = static_cast<size_t>(tok) * 768;
            a0 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + zoff + d0));
            a1 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + zoff + d1));
        }
        if (z_out_gpu) {
            const size_t zoff = static_cast<size_t>(tok) * 768;
            z_out_gpu[zoff + d0] = a0;
            z_out_gpu[zoff + d1] = a1;
        }
        u0_arr[k_it] = a0;
        u1_arr[k_it] = a1;
        const float wss = wave32_sum(fmaf(a0, a0, a1 * a1));
        if (lane == 0) s_g_ss[tok][g] = wss;
    }

    if (norm_w == nullptr || (out_f32 == nullptr && q0_out == nullptr)) return;
    __syncthreads();
    if (tid < T) {
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < 12; ++g) tot += s_g_ss[tid][g];
        s_inv[tid] = rsqrtf(tot * (1.0f / 768.0f) + eps);
    }
    __syncthreads();

#pragma unroll
    for (int k_it = 0; k_it < 12; ++k_it) {
        const int gi = wave + k_it * 16;
        if (gi >= n_t_groups) break;
        const int tok = gi / 12;
        const int g = gi - tok * 12;
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        const float inv = s_inv[tok];
        float u0 = u0_arr[k_it] * inv * norm_w[d0];
        float u1 = u1_arr[k_it] * inv * norm_w[d1];
        if (out_f32) {
            const size_t ob = static_cast<size_t>(tok) * 768;
            out_f32[ob + d0] = u0;
            out_f32[ob + d1] = u1;
        }
        if (q0_out) {
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(tok) * 768 + d0 - lane;
            const size_t dbase = static_cast<size_t>(tok) * 12 + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(32) k_wait_cpu_moe_done_seq(
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    uint64_t max_spins, uint64_t timed_out_addr, uint64_t cpu_cnt_addr) {
    if (threadIdx.x != 0) return;
    const int32_t* __restrict__ cpu_cnt_ptr = reinterpret_cast<const int32_t*>(cpu_cnt_addr);
    if (cpu_cnt_ptr != nullptr && *cpu_cnt_ptr == 0) return;
    const uint64_t* __restrict__ cpu_done_seq = reinterpret_cast<const uint64_t*>(mapped_cpu_done_seq_addr);
    int32_t* __restrict__ timed_out = reinterpret_cast<int32_t*>(timed_out_addr);
    uint64_t spins = 0;
    while (__hip_atomic_load(cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_val) {
        __builtin_amdgcn_s_sleep(4);
        if (max_spins > 0 && ++spins >= max_spins) {
            if (timed_out) *timed_out = 1;
            return;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Multi-CTA fallback for any T >= 1 and any latent % 64 == 0
__global__ void __launch_bounds__(256) k_reduce_moe_pairs_wait_cpu_rmsnorm_q8_multi(
    uint64_t y_pairs_addr, uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t topk,
    uint64_t z_out_gpu_addr, uint64_t mapped_z_out_cpu_addr,
    uint64_t mapped_cpu_done_seq_addr, uint64_t seq_val,
    uint64_t max_spins, uint64_t timed_out_addr, uint64_t cpu_cnt_addr,
    uint64_t norm_w_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t latent, float eps, int32_t do_fwht, int32_t two_term, int32_t do_spin) {
    __shared__ int32_t s_ok;
    __shared__ float sm[8];

    const int tok = blockIdx.x;
    if (tok >= T) return;

    const float* __restrict__ y_pairs = reinterpret_cast<const float*>(y_pairs_addr);
    const GpuExpertDescDev* __restrict__ descs = reinterpret_cast<const GpuExpertDescDev*>(descs_addr);
    const int32_t* __restrict__ topk_idx = reinterpret_cast<const int32_t*>(topk_idx_addr);
    const float* __restrict__ topk_w = reinterpret_cast<const float*>(topk_w_addr);
    float* __restrict__ z_out_gpu = reinterpret_cast<float*>(z_out_gpu_addr);
    const float* __restrict__ mapped_z_out_cpu = reinterpret_cast<const float*>(mapped_z_out_cpu_addr);
    const uint64_t* __restrict__ cpu_done_seq = reinterpret_cast<const uint64_t*>(mapped_cpu_done_seq_addr);
    int32_t* __restrict__ timed_out = reinterpret_cast<int32_t*>(timed_out_addr);
    const int32_t* __restrict__ cpu_cnt_ptr = reinterpret_cast<const int32_t*>(cpu_cnt_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ng = latent >> 6;

    const bool need_norm = (norm_w != nullptr && (out_f32 != nullptr || q0_out != nullptr));
    const int base_k = tok * topk;
    const size_t tok_off = static_cast<size_t>(tok) * latent;

    auto wait_cpu = [&]() -> int32_t {
        if (do_spin) {
            if (tid == 0) {
                if (mapped_z_out_cpu == nullptr || cpu_done_seq == nullptr ||
                    (cpu_cnt_ptr != nullptr && *cpu_cnt_ptr == 0)) {
                    s_ok = 2;
                } else {
                    uint64_t spins = 0;
                    int32_t ok = 1;
                    while (__hip_atomic_load(cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_val) {
                        __builtin_amdgcn_s_sleep(4);
                        if (max_spins > 0 && ++spins >= max_spins) {
                            ok = 0;
                            break;
                        }
                    }
                    s_ok = ok;
                    if (!ok && timed_out) *timed_out = 1;
                }
            }
            __syncthreads();
            const int32_t st = s_ok;
            if (st == 1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            return st;
        }
        const int32_t st = (mapped_z_out_cpu != nullptr && (cpu_cnt_ptr == nullptr || *cpu_cnt_ptr != 0)) ? 1 : 2;
        if (st == 1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        return st;
    };

    if (ng <= 64) {
        float x0[8], x1[8];
#pragma unroll
        for (int k_it = 0; k_it < 8; ++k_it) {
            const int g = wave + k_it * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float a0 = 0.0f, a1 = 0.0f;
                if (y_pairs != nullptr) {
                    for (int k = 0; k < topk; ++k) {
                        const int pair = base_k + k;
                        const int e = topk_idx[pair];
                        if (e >= 0 && e < E && descs[e].resident) {
                            const size_t yoff = static_cast<size_t>(pair) * latent;
                            const float w = topk_w[pair];
                            a0 = fmaf(w, y_pairs[yoff + d0], a0);
                            a1 = fmaf(w, y_pairs[yoff + d1], a1);
                        }
                    }
                }
                x0[k_it] = a0;
                x1[k_it] = a1;
            }
        }
        const int32_t ok_state = wait_cpu();
        if (ok_state == 0) return;

        float ss = 0.0f;
#pragma unroll
        for (int k_it = 0; k_it < 8; ++k_it) {
            const int g = wave + k_it * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float a0 = x0[k_it];
                float a1 = x1[k_it];
                if (ok_state == 1) {
                    a0 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d0));
                    a1 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d1));
                }
                if (z_out_gpu) {
                    z_out_gpu[tok_off + d0] = a0;
                    z_out_gpu[tok_off + d1] = a1;
                }
                x0[k_it] = a0;
                x1[k_it] = a1;
                ss = fmaf(a0, a0, fmaf(a1, a1, ss));
            }
        }
        if (!need_norm) return;
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(latent) + eps);
        }
        __syncthreads();
        const float inv = sm[0];

#pragma unroll
        for (int k_it = 0; k_it < 8; ++k_it) {
            const int g = wave + k_it * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = x0[k_it] * inv * norm_w[d0];
                float u1 = x1[k_it] * inv * norm_w[d1];
                if (out_f32) {
                    out_f32[tok_off + d0] = u0;
                    out_f32[tok_off + d1] = u1;
                }
                if (q0_out) {
                    if (do_fwht) wave32_fwht64(u0, u1, lane);
                    const size_t qbase = tok_off + static_cast<size_t>(g) * 64;
                    const size_t dbase = static_cast<size_t>(tok) * ng + g;
                    if (two_term) {
                        wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                    } else {
                        wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                    }
                }
            }
        }
    } else {
        const int32_t ok_state = wait_cpu();
        if (ok_state == 0) return;
        float ss = 0.0f;
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float a0 = 0.0f, a1 = 0.0f;
            if (y_pairs != nullptr) {
                for (int k = 0; k < topk; ++k) {
                    const int pair = base_k + k;
                    const int e = topk_idx[pair];
                    if (e >= 0 && e < E && descs[e].resident) {
                        const size_t yoff = static_cast<size_t>(pair) * latent;
                        const float w = topk_w[pair];
                        a0 = fmaf(w, y_pairs[yoff + d0], a0);
                        a1 = fmaf(w, y_pairs[yoff + d1], a1);
                    }
                }
            }
            if (ok_state == 1) {
                a0 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d0));
                a1 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d1));
            }
            if (z_out_gpu) {
                z_out_gpu[tok_off + d0] = a0;
                z_out_gpu[tok_off + d1] = a1;
            } else if (out_f32) {
                out_f32[tok_off + d0] = a0;
                out_f32[tok_off + d1] = a1;
            }
            ss = fmaf(a0, a0, fmaf(a1, a1, ss));
        }
        if (!need_norm) return;
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(latent) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float a0, a1;
            if (z_out_gpu) {
                a0 = z_out_gpu[tok_off + d0];
                a1 = z_out_gpu[tok_off + d1];
            } else if (out_f32) {
                a0 = out_f32[tok_off + d0];
                a1 = out_f32[tok_off + d1];
            } else {
                a0 = 0.0f; a1 = 0.0f;
                if (y_pairs != nullptr) {
                    for (int k = 0; k < topk; ++k) {
                        const int pair = base_k + k;
                        const int e = topk_idx[pair];
                        if (e >= 0 && e < E && descs[e].resident) {
                            const size_t yoff = static_cast<size_t>(pair) * latent;
                            const float w = topk_w[pair];
                            a0 = fmaf(w, y_pairs[yoff + d0], a0);
                            a1 = fmaf(w, y_pairs[yoff + d1], a1);
                        }
                    }
                }
                if (ok_state == 1) {
                    a0 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d0));
                    a1 += __builtin_bit_cast(float, ld_u32_nt(mapped_z_out_cpu + tok_off + d1));
                }
            }
            float u0 = a0 * inv * norm_w[d0];
            float u1 = a1 * inv * norm_w[d1];
            if (out_f32) {
                out_f32[tok_off + d0] = u0;
                out_f32[tok_off + d1] = u1;
            }
            if (q0_out) {
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = tok_off + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(tok) * ng + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    }
}

__device__ __forceinline__ void moe_build_gpu_groups_core(
    const GpuExpertDescDev* __restrict__ descs,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t E, int32_t P, int32_t topk, int32_t use_wmma, int32_t max_wmma_tiles,
    GpuActiveGroup* __restrict__ groups,
    int32_t* __restrict__ tok_ids,
    float* __restrict__ pair_w,
    int32_t* __restrict__ orig_pair_ids,
    int32_t* __restrict__ sdot_grps,
    MoeWmmaTile* __restrict__ wmma_tiles,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ cpu_cnt,
    float* __restrict__ z_out_gpu,
    int32_t zero_floats,
    const float* __restrict__ z_rot,
    int8_t* __restrict__ z_q0, int8_t* __restrict__ z_q1,
    float* __restrict__ z_d0, float* __restrict__ z_d1,
    int32_t latent, int32_t tc, int32_t two_term) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_fill[512];
    __shared__ int32_t s_w0[16];
    __shared__ int32_t s_w1[16];
    __shared__ int32_t s_w2[16];

    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;

    if (z_out_gpu != nullptr && zero_floats > 0) {
        if ((zero_floats & 3) == 0 && (reinterpret_cast<uintptr_t>(z_out_gpu) & 15u) == 0u) {
            const int n4 = zero_floats >> 2;
            float4* z4 = reinterpret_cast<float4*>(z_out_gpu);
            for (int i = t; i < n4; i += 512) z4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int i = t; i < zero_floats; i += 512) z_out_gpu[i] = 0.0f;
        }
    }

    s_cnt[t] = 0;
    s_fill[t] = 0;
    __syncthreads();

    for (int i = t; i < P; i += 512) {
        const int e = topk_idx[i];
        if (e >= 0 && e < E && descs[e].resident) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cv = (t < E) ? s_cnt[t] : 0;
    const int is_act = (cv > 0) ? 1 : 0;

    int inc0 = cv, inc1 = is_act;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int a0 = __shfl_up(inc0, d, 32);
        const int a1 = __shfl_up(inc1, d, 32);
        if (lane >= d) { inc0 += a0; inc1 += a1; }
    }
    if (lane == 31) {
        s_w0[w] = inc0;
        s_w1[w] = inc1;
    }
    __syncthreads();
    if (t < 32) {
        const int o0 = (t < 16) ? s_w0[t] : 0;
        const int o1 = (t < 16) ? s_w1[t] : 0;
        int wi0 = o0, wi1 = o1;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int a0 = __shfl_up(wi0, d, 32);
            const int a1 = __shfl_up(wi1, d, 32);
            if (t >= d) { wi0 += a0; wi1 += a1; }
        }
        if (t < 16) {
            s_w0[t] = wi0 - o0;
            s_w1[t] = wi1 - o1;
        }
    }
    __syncthreads();

    const int off_e = s_w0[w] + inc0 - cv;
    const int g_idx = s_w1[w] + inc1 - is_act;
    const int p_gpu_tot = s_w0[15] + inc0;
    const int act_tot = s_w1[15] + inc1;
    s_off[t] = off_e;
    if (is_act) {
        groups[g_idx] = GpuActiveGroup{t, off_e, cv};
    }
    __syncthreads();

    const int tc_val = (topk > 0) ? (P / topk) : 0;
    const int min_wmma_cv = (use_wmma == 4) ? ((tc_val >= 5) ? 5 : 0x7fffffff)
                          : (use_wmma == 3) ? ((tc_val >= 2) ? 3 : 0x7fffffff)
                          : (use_wmma == 2 || use_wmma == 6) ? ((tc_val >= 2) ? 2 : 0x7fffffff)
                                            : ((use_wmma != 0 && tc_val >= 8) ? 5 : 0x7fffffff);
    const bool allow_b32 = ((use_wmma == 2 || use_wmma == 4) && tc_val > 16) ||
                           (use_wmma == 3 && tc_val >= 33);
    const int is_sdot = (is_act && (!use_wmma || (use_wmma == 3 ? (cv == 1) : (cv < min_wmma_cv)))) ? 1 : 0;
    const int is_cv2 = (is_act && use_wmma == 3 && cv == 2) ? 1 : 0;
    int n_wt = 0;
    if (is_act && use_wmma && cv >= min_wmma_cv) {
        if (allow_b32) {
            int rem = cv;
            while (rem > 16) { ++n_wt; rem -= 32; }
            if (rem > 0) ++n_wt;
        } else {
            n_wt = (cv + 15) >> 4;
        }
    }
    int sinc0 = is_sdot, sinc1 = n_wt, sinc2 = is_cv2;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int a0 = __shfl_up(sinc0, d, 32);
        const int a1 = __shfl_up(sinc1, d, 32);
        const int a2 = __shfl_up(sinc2, d, 32);
        if (lane >= d) { sinc0 += a0; sinc1 += a1; sinc2 += a2; }
    }
    if (lane == 31) {
        s_w0[w] = sinc0;
        s_w1[w] = sinc1;
        s_w2[w] = sinc2;
    }
    __syncthreads();
    if (t < 32) {
        const int o0 = (t < 16) ? s_w0[t] : 0;
        const int o1 = (t < 16) ? s_w1[t] : 0;
        const int o2 = (t < 16) ? s_w2[t] : 0;
        int wi0 = o0, wi1 = o1, wi2 = o2;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int a0 = __shfl_up(wi0, d, 32);
            const int a1 = __shfl_up(wi1, d, 32);
            const int a2 = __shfl_up(wi2, d, 32);
            if (t >= d) { wi0 += a0; wi1 += a1; wi2 += a2; }
        }
        if (t < 16) {
            s_w0[t] = wi0 - o0;
            s_w1[t] = wi1 - o1;
            s_w2[t] = wi2 - o2;
        }
    }
    __syncthreads();

    const int sdot_inc = s_w0[w] + sinc0;
    const int wtile_inc = s_w1[w] + sinc1;
    const int cv2_inc = s_w2[w] + sinc2;
    if (is_sdot) sdot_grps[sdot_inc - 1] = g_idx;
    if (is_cv2) sdot_grps[E - cv2_inc] = g_idx;
    if (n_wt > 0) {
        const int base_wt = wtile_inc - n_wt;
        if (allow_b32) {
            int m_off = 0;
            int rem = cv;
            int ty = 0;
            while (rem > 16) {
                if (base_wt + ty < max_wmma_tiles) {
                    wmma_tiles[base_wt + ty] = MoeWmmaTile{
                        g_idx, static_cast<int32_t>(static_cast<uint32_t>(m_off) | 0x80000000u)};
                }
                m_off += 32;
                rem -= 32;
                ++ty;
            }
            if (rem > 0 && base_wt + ty < max_wmma_tiles) {
                wmma_tiles[base_wt + ty] = MoeWmmaTile{g_idx, m_off};
            }
        } else {
            for (int ty = 0; ty < n_wt; ++ty) {
                if (base_wt + ty < max_wmma_tiles) {
                    wmma_tiles[base_wt + ty] = MoeWmmaTile{g_idx, ty * 16};
                }
            }
        }
    }
    if (t == 511) {
        counts[0] = act_tot;
        counts[1] = sdot_inc;
        counts[2] = (wtile_inc < max_wmma_tiles) ? wtile_inc : max_wmma_tiles;
        counts[3] = (use_wmma == 3) ? cv2_inc : p_gpu_tot;
        if (cpu_cnt) *cpu_cnt = P - p_gpu_tot;
    }

    for (int i = t; i < P; i += 512) {
        const int e = topk_idx[i];
        if (e >= 0 && e < E && descs[e].resident) {
            const int pos = atomicAdd(&s_fill[e], 1);
            const int dst = s_off[e] + pos;
            tok_ids[dst] = i / topk;
            pair_w[dst] = topk_w[i];
            if (orig_pair_ids != nullptr) orig_pair_ids[dst] = i;
        }
    }

    if (z_rot != nullptr && z_q0 != nullptr && latent > 0) {
        const int ng_z = latent >> 6;
        const int tot_g = tc * ng_z;
        for (int gi = w; gi < tot_g; gi += 16) {
            const int tok = gi / ng_z;
            const int gg = gi - tok * ng_z;
            const size_t qbase = static_cast<size_t>(tok) * latent + (gg << 6);
            const size_t dbase = static_cast<size_t>(tok) * ng_z + gg;
            const float u0 = z_rot[qbase + lane];
            const float u1 = z_rot[qbase + lane + 32];
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, z_q0 + qbase, z_q1 + qbase, z_d0 + dbase, z_d1 + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, z_q0 + qbase, nullptr, z_d0 + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(512) k_moe_build_gpu_groups(
    uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t P, int32_t topk, int32_t use_wmma, int32_t max_wmma_tiles,
    uint64_t groups_addr, uint64_t tok_ids_addr, uint64_t pair_w_addr,
    uint64_t sdot_grps_addr, uint64_t wmma_tiles_addr, uint64_t counts_addr,
    uint64_t cpu_cnt_addr) {
    moe_build_gpu_groups_core(
        reinterpret_cast<const GpuExpertDescDev*>(descs_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        E, P, topk, use_wmma, max_wmma_tiles,
        reinterpret_cast<GpuActiveGroup*>(groups_addr),
        reinterpret_cast<int32_t*>(tok_ids_addr),
        reinterpret_cast<float*>(pair_w_addr),
        nullptr,
        reinterpret_cast<int32_t*>(sdot_grps_addr),
        reinterpret_cast<MoeWmmaTile*>(wmma_tiles_addr),
        reinterpret_cast<int32_t*>(counts_addr),
        reinterpret_cast<int32_t*>(cpu_cnt_addr),
        nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
}

__global__ void __launch_bounds__(512) k_moe_build_gpu_groups_z(
    uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t P, int32_t topk, int32_t use_wmma, int32_t max_wmma_tiles,
    uint64_t groups_addr, uint64_t tok_ids_addr, uint64_t pair_w_addr,
    uint64_t sdot_grps_addr, uint64_t wmma_tiles_addr, uint64_t counts_addr,
    uint64_t cpu_cnt_addr, uint64_t z_out_gpu_addr, int32_t zero_floats) {
    moe_build_gpu_groups_core(
        reinterpret_cast<const GpuExpertDescDev*>(descs_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        E, P, topk, use_wmma, max_wmma_tiles,
        reinterpret_cast<GpuActiveGroup*>(groups_addr),
        reinterpret_cast<int32_t*>(tok_ids_addr),
        reinterpret_cast<float*>(pair_w_addr),
        nullptr,
        reinterpret_cast<int32_t*>(sdot_grps_addr),
        reinterpret_cast<MoeWmmaTile*>(wmma_tiles_addr),
        reinterpret_cast<int32_t*>(counts_addr),
        reinterpret_cast<int32_t*>(cpu_cnt_addr),
        reinterpret_cast<float*>(z_out_gpu_addr),
        zero_floats, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
}

__global__ void __launch_bounds__(512) k_moe_build_gpu_groups_zq8(
    uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t P, int32_t topk, int32_t use_wmma, int32_t max_wmma_tiles,
    uint64_t groups_addr, uint64_t tok_ids_addr, uint64_t pair_w_addr,
    uint64_t sdot_grps_addr, uint64_t wmma_tiles_addr, uint64_t counts_addr,
    uint64_t cpu_cnt_addr, uint64_t z_out_gpu_addr, int32_t zero_floats,
    uint64_t z_rot_addr, uint64_t zq0_addr, uint64_t zq1_addr, uint64_t zd0_addr, uint64_t zd1_addr,
    int32_t latent, int32_t tc, int32_t two_term) {
    moe_build_gpu_groups_core(
        reinterpret_cast<const GpuExpertDescDev*>(descs_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        E, P, topk, use_wmma, max_wmma_tiles,
        reinterpret_cast<GpuActiveGroup*>(groups_addr),
        reinterpret_cast<int32_t*>(tok_ids_addr),
        reinterpret_cast<float*>(pair_w_addr),
        nullptr,
        reinterpret_cast<int32_t*>(sdot_grps_addr),
        reinterpret_cast<MoeWmmaTile*>(wmma_tiles_addr),
        reinterpret_cast<int32_t*>(counts_addr),
        reinterpret_cast<int32_t*>(cpu_cnt_addr),
        reinterpret_cast<float*>(z_out_gpu_addr),
        zero_floats,
        reinterpret_cast<const float*>(z_rot_addr),
        reinterpret_cast<int8_t*>(zq0_addr), reinterpret_cast<int8_t*>(zq1_addr),
        reinterpret_cast<float*>(zd0_addr), reinterpret_cast<float*>(zd1_addr),
        latent, tc, two_term);
}

__global__ void __launch_bounds__(512) k_moe_build_gpu_groups_yp_zq8(
    uint64_t descs_addr, uint64_t topk_idx_addr, uint64_t topk_w_addr,
    int32_t E, int32_t P, int32_t topk, int32_t use_wmma, int32_t max_wmma_tiles,
    uint64_t groups_addr, uint64_t tok_ids_addr, uint64_t pair_w_addr, uint64_t orig_pair_ids_addr,
    uint64_t sdot_grps_addr, uint64_t wmma_tiles_addr, uint64_t counts_addr,
    uint64_t cpu_cnt_addr, uint64_t z_out_gpu_addr, int32_t zero_floats,
    uint64_t z_rot_addr, uint64_t zq0_addr, uint64_t zq1_addr, uint64_t zd0_addr, uint64_t zd1_addr,
    int32_t latent, int32_t tc, int32_t two_term) {
    moe_build_gpu_groups_core(
        reinterpret_cast<const GpuExpertDescDev*>(descs_addr),
        reinterpret_cast<const int32_t*>(topk_idx_addr),
        reinterpret_cast<const float*>(topk_w_addr),
        E, P, topk, use_wmma, max_wmma_tiles,
        reinterpret_cast<GpuActiveGroup*>(groups_addr),
        reinterpret_cast<int32_t*>(tok_ids_addr),
        reinterpret_cast<float*>(pair_w_addr),
        reinterpret_cast<int32_t*>(orig_pair_ids_addr),
        reinterpret_cast<int32_t*>(sdot_grps_addr),
        reinterpret_cast<MoeWmmaTile*>(wmma_tiles_addr),
        reinterpret_cast<int32_t*>(counts_addr),
        reinterpret_cast<int32_t*>(cpu_cnt_addr),
        reinterpret_cast<float*>(z_out_gpu_addr),
        zero_floats,
        reinterpret_cast<const float*>(z_rot_addr),
        reinterpret_cast<int8_t*>(zq0_addr), reinterpret_cast<int8_t*>(zq1_addr),
        reinterpret_cast<float*>(zd0_addr), reinterpret_cast<float*>(zd1_addr),
        latent, tc, two_term);
}

// Grouped MXFP4 W1 + W2 (handles Tc=1..5 and Tc>5 uniformly)
__global__ void __launch_bounds__(256) k_moe_grouped_w1_mxfp4(
    uint64_t arena_addr, uint64_t descs_addr, uint64_t groups_addr,
    uint64_t tok_ids_addr, uint64_t counts_addr,
    uint64_t z_in_addr, uint64_t h_pairs_addr,
    int32_t latent, int32_t inter, float clamp_scale) {
    const uint8_t* __restrict__ arena = reinterpret_cast<const uint8_t*>(arena_addr);
    const GpuExpertDescDev* __restrict__ descs = reinterpret_cast<const GpuExpertDescDev*>(descs_addr);
    const GpuActiveGroup* __restrict__ groups = reinterpret_cast<const GpuActiveGroup*>(groups_addr);
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const int32_t* __restrict__ counts = reinterpret_cast<const int32_t*>(counts_addr);
    const float* __restrict__ z_in = reinterpret_cast<const float*>(z_in_addr);
    float* __restrict__ h_pairs = reinterpret_cast<float*>(h_pairs_addr);

    if (static_cast<int32_t>(blockIdx.y) >= counts[0]) return;
    const GpuActiveGroup grp = groups[blockIdx.y];
    const GpuExpertDescDev ed = descs[grp.expert_id];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= inter) return;

    const int nblk = latent >> 5;
    const uint8_t* wp = moe_arena_ptr(arena, ed.w1_off) + static_cast<size_t>(row) * (latent >> 1);
    const uint8_t* sp = moe_arena_ptr(arena, ed.w1_scale_off) + static_cast<size_t>(row) * nblk;

    for (int m0 = 0; m0 < grp.tok_cnt; m0 += 5) {
        const int n_m = (grp.tok_cnt - m0 < 5) ? (grp.tok_cnt - m0) : 5;
        int toks[5];
        for (int m = 0; m < 5; ++m) toks[m] = (m < n_m) ? tok_ids[grp.tok_off + m0 + m] : 0;
        float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nblk; ++b) {
            const uint8_t eb = sp[b];
            const float sc = (eb == 255) ? 0.0f : __builtin_bit_cast(float, static_cast<uint32_t>(eb) << 23);
            const uint8_t by = wp[b * 16 + (lane >> 1)];
            const uint32_t nib = (lane & 1) ? ((by >> 4) & 0xFu) : (by & 0xFu);
            const float w = c_e2m1_lut[nib] * sc;
            for (int m = 0; m < n_m; ++m) {
                acc[m] = fmaf(w, z_in[static_cast<size_t>(toks[m]) * latent + b * 32 + lane], acc[m]);
            }
        }
        for (int m = 0; m < n_m; ++m) {
            const float sum = wave32_sum(acc[m]);
            if (lane == 0) {
                h_pairs[static_cast<size_t>(grp.tok_off + m0 + m) * inter + row] = d_clamped_relu2(sum, clamp_scale);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_moe_grouped_w2_mxfp4(
    uint64_t arena_addr, uint64_t descs_addr, uint64_t groups_addr,
    uint64_t tok_ids_addr, uint64_t pair_w_addr, uint64_t counts_addr,
    uint64_t h_pairs_addr, uint64_t z_out_gpu_addr,
    uint64_t orig_pair_ids_addr, uint64_t y_pairs_addr,
    int32_t latent, int32_t inter) {
    const uint8_t* __restrict__ arena = reinterpret_cast<const uint8_t*>(arena_addr);
    const GpuExpertDescDev* __restrict__ descs = reinterpret_cast<const GpuExpertDescDev*>(descs_addr);
    const GpuActiveGroup* __restrict__ groups = reinterpret_cast<const GpuActiveGroup*>(groups_addr);
    const int32_t* __restrict__ tok_ids = reinterpret_cast<const int32_t*>(tok_ids_addr);
    const float* __restrict__ pair_w = reinterpret_cast<const float*>(pair_w_addr);
    const int32_t* __restrict__ counts = reinterpret_cast<const int32_t*>(counts_addr);
    const float* __restrict__ h_pairs = reinterpret_cast<const float*>(h_pairs_addr);
    float* __restrict__ z_out_gpu = reinterpret_cast<float*>(z_out_gpu_addr);
    const int32_t* __restrict__ orig_pair_ids = reinterpret_cast<const int32_t*>(orig_pair_ids_addr);
    float* __restrict__ y_pairs = reinterpret_cast<float*>(y_pairs_addr);

    if (static_cast<int32_t>(blockIdx.y) >= counts[0]) return;
    const GpuActiveGroup grp = groups[blockIdx.y];
    const GpuExpertDescDev ed = descs[grp.expert_id];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= latent) return;

    const int nblk = inter >> 5;
    const uint8_t* wp = moe_arena_ptr(arena, ed.w2_off) + static_cast<size_t>(row) * (inter >> 1);
    const uint8_t* sp = moe_arena_ptr(arena, ed.w2_scale_off) + static_cast<size_t>(row) * nblk;

    for (int m0 = 0; m0 < grp.tok_cnt; m0 += 5) {
        const int n_m = (grp.tok_cnt - m0 < 5) ? (grp.tok_cnt - m0) : 5;
        float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nblk; ++b) {
            const uint8_t eb = sp[b];
            const float sc = (eb == 255) ? 0.0f : __builtin_bit_cast(float, static_cast<uint32_t>(eb) << 23);
            const uint8_t by = wp[b * 16 + (lane >> 1)];
            const uint32_t nib = (lane & 1) ? ((by >> 4) & 0xFu) : (by & 0xFu);
            const float w = c_e2m1_lut[nib] * sc;
            for (int m = 0; m < n_m; ++m) {
                const int pid = grp.tok_off + m0 + m;
                acc[m] = fmaf(w, h_pairs[static_cast<size_t>(pid) * inter + b * 32 + lane], acc[m]);
            }
        }
        for (int m = 0; m < n_m; ++m) {
            const float sum = wave32_sum(acc[m]);
            if (lane == 0) {
                const int pid = grp.tok_off + m0 + m;
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row] = sum;
                } else {
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row], pair_w[pid] * sum);
                }
            }
        }
    }
}

}  // extern "C"

#define DEFINE_MOE_GROUPED_KERNELS(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_moe_w1_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w2_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 2, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w2_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 2, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_wmma_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_wmma_impl<FMT, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_wmma_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_wmma_impl<FMT, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w2_wmma_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_wmma_impl<FMT, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w2_wmma_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_wmma_impl<FMT, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
}

DEFINE_MOE_GROUPED_KERNELS(s1_25, FMT_S1_25)
DEFINE_MOE_GROUPED_KERNELS(s1_5,  FMT_S1_5)
DEFINE_MOE_GROUPED_KERNELS(s2_k,  FMT_S2_K)
DEFINE_MOE_GROUPED_KERNELS(s3_k,  FMT_S3_K)
DEFINE_MOE_GROUPED_KERNELS(s4_k,  FMT_S4_K)
DEFINE_MOE_GROUPED_KERNELS(s5_k,  FMT_S5_K)
DEFINE_MOE_GROUPED_KERNELS(s6_k,  FMT_S6_K)
DEFINE_MOE_GROUPED_KERNELS(s8_k,  FMT_S8_K)
#undef DEFINE_MOE_GROUPED_KERNELS

template <int FMT, bool TWO_TERM, bool PIPE>
__device__ void moe_w32_grouped_w1_cv1_impl_ex(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = 768;
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC : 16];
    __shared__ float s_d0[NG_C];
    __shared__ float s_d1[TWO_TERM ? NG_C : 4];
    __shared__ float sH[64];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int col0 = blockIdx.x * 64;
    const int r_tile = col0 + wave * 8;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;
    const int g_inter0 = blockIdx.x;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int pid = grp.tok_off;
        const int tok = tok_ids[pid];
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
        const int8_t* x0_row = z_q0 + static_cast<size_t>(tok) * latent;
        const int8_t* x1_row = TWO_TERM ? (z_q1 + static_cast<size_t>(tok) * latent) : nullptr;
        const float* d0_row = z_d0 + static_cast<size_t>(tok) * ng_tot;
        const float* d1_row = TWO_TERM ? (z_d1 + static_cast<size_t>(tok) * ng_tot) : nullptr;

        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int k0 = 0; k0 < latent; k0 += KC) {
            const int kc = (latent - k0 < KC) ? (latent - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n16; i += 256) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            if (tid < ngc) {
                s_d0[tid] = d0_row[g0 + tid];
                if constexpr (TWO_TERM) s_d1[tid] = d1_row[g0 + tid];
            }
            sync_lds();

            if (r_tile < inter) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                auto step_s = [&](int s, const uint32_t dp[4], const uint32_t sr[8], const uint4& pl_v, const uint2& hi_v) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
                    const int32_t x0a = static_cast<int32_t>(u0.x);
                    const int32_t x0b = static_cast<int32_t>(u0.y);
                    const float d0 = s_d0[sg_loc];
                    int32_t x1a = 0, x1b = 0;
                    float d1 = 0.0f;
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                        x1a = static_cast<int32_t>(u1.x);
                        x1b = static_cast<int32_t>(u1.y);
                        d1 = s_d1[sg_loc];
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                };
                if constexpr (PIPE) {
                    int s = 0;
                    for (; s + 1 < nsbc; s += 2) {
                        uint32_t dp0[4], sr0[8], dp1[4], sr1[8];
                        uint4 pl0, pl1; uint2 hi0, hi1;
                        load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                        load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s + 1, lane, dp1, sr1, pl1, hi1);
                        step_s(s, dp0, sr0, pl0, hi0);
                        step_s(s + 1, dp1, sr1, pl1, hi1);
                    }
                    if (s < nsbc) {
                        uint32_t dp0[4], sr0[8]; uint4 pl0; uint2 hi0;
                        load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                        step_s(s, dp0, sr0, pl0, hi0);
                    }
                } else {
                    for (int s = 0; s < nsbc; ++s) {
                        uint32_t dp[4], sr[8]; uint4 pl_v; uint2 hi_v;
                        load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                        step_s(s, dp, sr, pl_v, hi_v);
                    }
                }
            }
            if (k0 + KC < latent) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) sH[wave * 8 + r] = d_clamped_relu2(sum, clamp_scale);
        }
        sync_lds();

        if (wave == 0 && col0 < inter) {
            float u0 = sH[lane];
            float u1 = sH[lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(pid) * inter + col0;
            const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0;
            wave32_quant_q8_g64<TWO_TERM>(
                u0, u1, lane,
                h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot) sync_lds();
    }
}

template <int FMT, bool TWO_TERM, bool PIPE>
__device__ void moe_w32_grouped_w2_cv1_impl_ex(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter) {
    const int n_sdot = counts[1];
    if (static_cast<int32_t>(blockIdx.y) >= n_sdot) return;

    constexpr int KC = PIPE ? (TWO_TERM ? 1024 : 4096) : (TWO_TERM ? 1024 : 2048);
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
    const int row0 = (blockIdx.x * 4 + wave) * 8;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    for (int gi = static_cast<int>(blockIdx.y); gi < n_sdot; gi += static_cast<int>(gridDim.y)) {
        const GpuActiveGroup grp = groups[sdot_grps[gi]];
        const GpuExpertDescDev ed = descs[grp.expert_id];
        const int pid = grp.tok_off;
        const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
        const int8_t* x0_row = h_q0 + static_cast<size_t>(pid) * inter;
        const int8_t* x1_row = TWO_TERM ? (h_q1 + static_cast<size_t>(pid) * inter) : nullptr;
        const float* d0_row = h_d0 + static_cast<size_t>(pid) * ng_tot;
        const float* d1_row = TWO_TERM ? (h_d1 + static_cast<size_t>(pid) * ng_tot) : nullptr;

        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        for (int k0 = 0; k0 < inter; k0 += KC) {
            const int kc = (inter - k0 < KC) ? (inter - k0) : KC;
            const int n16 = kc >> 4;
            for (int i = tid; i < n16; i += 128) {
                const int c = i << 4;
                *reinterpret_cast<uint4*>(s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<uint4*>(s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                }
            }
            const int ngc = kc >> 6;
            const int g0 = k0 >> 6;
            if (tid < ngc) {
                s_d0[tid] = d0_row[g0 + tid];
                if constexpr (TWO_TERM) s_d1[tid] = d1_row[g0 + tid];
            }
            sync_lds();

            if (row0 < latent) {
                const int sb0 = k0 >> 8;
                const int nsbc = kc >> 8;
                auto step_s = [&](int s, const uint32_t dp[4], const uint32_t sr[8], const uint4& pl_v, const uint2& hi_v) {
                    const int sg_loc = (s << 2) + g;
                    const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                    const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + xoff_base);
                    const int32_t x0a = static_cast<int32_t>(u0.x);
                    const int32_t x0b = static_cast<int32_t>(u0.y);
                    const float d0 = s_d0[sg_loc];
                    int32_t x1a = 0, x1b = 0;
                    float d1 = 0.0f;
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + xoff_base);
                        x1a = static_cast<int32_t>(u1.x);
                        x1b = static_cast<int32_t>(u1.y);
                        d1 = s_d1[sg_loc];
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                        const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                        const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                        const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                        const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                            const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                        } else {
                            acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                        }
                    }
                };
                if constexpr (PIPE) {
                    int s = 0;
                    for (; s + 1 < nsbc; s += 2) {
                        uint32_t dp0[4], sr0[8], dp1[4], sr1[8];
                        uint4 pl0, pl1; uint2 hi0, hi1;
                        load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                        load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s + 1, lane, dp1, sr1, pl1, hi1);
                        step_s(s, dp0, sr0, pl0, hi0);
                        step_s(s + 1, dp1, sr1, pl1, hi1);
                    }
                    if (s < nsbc) {
                        uint32_t dp0[4], sr0[8]; uint4 pl0; uint2 hi0;
                        load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                        step_s(s, dp0, sr0, pl0, hi0);
                    }
                } else {
                    for (int s = 0; s < nsbc; ++s) {
                        uint32_t dp[4], sr[8]; uint4 pl_v; uint2 hi_v;
                        load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                        step_s(s, dp, sr, pl_v, hi_v);
                    }
                }
            }
            if (k0 + KC < inter) sync_lds();
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r >= latent) break;
            const float sum = wave32_sum(acc[r]);
            if (lane == 0) {
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                    y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = sum;
                } else {
                    atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * sum);
                }
            }
        }
        if (gi + static_cast<int>(gridDim.y) < n_sdot) sync_lds();
    }
}

// Unified single-launch W32 MoE W1 (`blockDim=128`, 4 waves):
// `blockIdx.y < gy_b16_cap` runs `wmma_b16` over `counts[2]`;
// `blockIdx.y >= gy_b16_cap` runs 4-wave `cv1` (2x8=16 rows/wave = 64 cols/CTA) over `counts[1]`.
template <int FMT, bool TWO_TERM, bool PIPE>
__device__ void moe_w32_grouped_w1_all_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ z_q0, const int8_t* __restrict__ z_q1,
    const float* __restrict__ z_d0, const float* __restrict__ z_d1,
    int8_t* __restrict__ h_q0, int8_t* __restrict__ h_q1,
    float* __restrict__ h_d0, float* __restrict__ h_d1,
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht,
    int32_t gy_b16_cap, int32_t gy_cv1_cap) {
    constexpr int KC_C = 768;
    constexpr int NG_C = KC_C >> 6;
    union SharedAllW1 {
        union {
            struct {
                __attribute__((aligned(16))) int8_t sXq0[16 * 264];
                __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (16 * 264) : 16];
                float sXd0[16 * 4];
                float sXd1[TWO_TERM ? (16 * 4) : 4];
            } k;
            float sH[16 * 64];
        } b;
        struct {
            __attribute__((aligned(16))) int8_t s_q0[KC_C];
            __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC_C : 16];
            float s_d0[NG_C];
            float s_d1[TWO_TERM ? NG_C : 4];
            float sH[64];
        } c;
    };
    __shared__ SharedAllW1 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int by = static_cast<int32_t>(blockIdx.y);
    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int nsb = latent >> 8;
    const int ng_tot = latent >> 6;
    const int ng_inter = inter >> 6;

    if (by < gy_b16_cap) {
        const int n_tiles = counts[2];
        if (by >= n_tiles) return;
        const int l16 = lane & 15, hi = lane >> 4;
        const int qr = tid >> 4;
        const int qsub = tid & 15;
        const int r_tile = bn + wave * 16;
        const int r_t0 = (r_tile < inter) ? r_tile : (inter - 8);
        const int r_t1 = (r_tile + 8 < inter) ? (r_tile + 8) : (inter - 8);

        for (int ty = by; ty < n_tiles; ty += gy_b16_cap) {
            const MoeWmmaTile tile = wmma_tiles[ty];
            if (tile.m_tile_off < 0) continue;
            const GpuActiveGroup grp = groups[tile.grp_idx];
            const GpuExpertDescDev ed = descs[grp.expert_id];
            const int m_base = tile.m_tile_off;
            const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

            const bool v0 = (qr < n_m);
            const bool v1 = (qr + 8 < n_m);
            const int tok0 = v0 ? tok_ids[grp.tok_off + m_base + qr] : 0;
            const int tok1 = v1 ? tok_ids[grp.tok_off + m_base + qr + 8] : 0;
            const int8_t* x0_r0 = z_q0 + static_cast<size_t>(tok0) * latent;
            const int8_t* x0_r1 = z_q0 + static_cast<size_t>(tok1) * latent;
            const int8_t* x1_r0 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok0) * latent) : nullptr;
            const int8_t* x1_r1 = TWO_TERM ? (z_q1 + static_cast<size_t>(tok1) * latent) : nullptr;
            const float* d0_r0 = z_d0 + static_cast<size_t>(tok0) * ng_tot;
            const float* d0_r1 = z_d0 + static_cast<size_t>(tok1) * ng_tot;
            const float* d1_r0 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok0) * ng_tot) : nullptr;
            const float* d1_r1 = TWO_TERM ? (z_d1 + static_cast<size_t>(tok1) * ng_tot) : nullptr;

            const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w1_off);
            fv8 acc = fv8_zero();

            for (int sb = 0; sb < nsb; ++sb) {
                const uint4 a0 = v0 ? *reinterpret_cast<const uint4*>(x0_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 a1 = v1 ? *reinterpret_cast<const uint4*>(x0_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t* p0 = reinterpret_cast<uint32_t*>(sh.b.k.sXq0 + qr * 264 + qsub * 16);
                uint32_t* p1 = reinterpret_cast<uint32_t*>(sh.b.k.sXq0 + (qr + 8) * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(p0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(p0 + 2) = make_uint2(a0.z, a0.w);
                *reinterpret_cast<uint2*>(p1 + 0) = make_uint2(a1.x, a1.y);
                *reinterpret_cast<uint2*>(p1 + 2) = make_uint2(a1.z, a1.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = v0 ? *reinterpret_cast<const uint4*>(x1_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 b1 = v1 ? *reinterpret_cast<const uint4*>(x1_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                    uint32_t* q0p = reinterpret_cast<uint32_t*>(sh.b.k.sXq1 + qr * 264 + qsub * 16);
                    uint32_t* q1p = reinterpret_cast<uint32_t*>(sh.b.k.sXq1 + (qr + 8) * 264 + qsub * 16);
                    *reinterpret_cast<uint2*>(q0p + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(q0p + 2) = make_uint2(b0.z, b0.w);
                    *reinterpret_cast<uint2*>(q1p + 0) = make_uint2(b1.x, b1.y);
                    *reinterpret_cast<uint2*>(q1p + 2) = make_uint2(b1.z, b1.w);
                }
                if (qsub < 4) {
                    sh.b.k.sXd0[qr * 4 + qsub] = v0 ? d0_r0[sb * 4 + qsub] : 0.0f;
                    sh.b.k.sXd0[(qr + 8) * 4 + qsub] = v1 ? d0_r1[sb * 4 + qsub] : 0.0f;
                    if constexpr (TWO_TERM) {
                        sh.b.k.sXd1[qr * 4 + qsub] = v0 ? d1_r0[sb * 4 + qsub] : 0.0f;
                        sh.b.k.sXd1[(qr + 8) * 4 + qsub] = v1 ? d1_r1[sb * 4 + qsub] : 0.0f;
                    }
                }

                uint32_t wa[8], wh[4];
                float ws_sg[4];
                load_w32_16rows_xpose<FMT>(w_mat, r_t0, r_t1, nsb, sb, lane, l16, wa, wh, ws_sg);
                sync_lds();

#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    iv8 iacc0 = iv8_zero();
                    iv8 iacc1 = iv8_zero();
                    const int src_a = sg * 8 + (l16 >> 1);
                    const int src_h = sg * 8 + ((l16 >> 2) << 1) + hi;
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const uint32_t w_even = __shfl(wa[2 * kk], src_a, 32);
                        const uint32_t w_odd  = __shfl(wa[2 * kk + 1], src_a, 32);
                        const uint32_t pword  = hi ? w_odd : w_even;
                        const uint32_t lo16   = (pword >> (16 * (l16 & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = __shfl(wh[kk], src_h, 32);
                            const uint32_t hi8   = (hword >> (8 * (l16 & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        const iv2 b = __builtin_bit_cast(iv2, make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)));
                        const iv2 x0_a = ld_iv2(&sh.b.k.sXq0[l16 * 264 + sg * 64 + kk * 16], hi);
                        iacc0 = wmma_i8(x0_a, b, iacc0);
                        if constexpr (TWO_TERM) {
                            const iv2 x1_a = ld_iv2(&sh.b.k.sXq1[l16 * 264 + sg * 64 + kk * 16], hi);
                            iacc1 = wmma_i8(x1_a, b, iacc1);
                        }
                    }
                    const float wn = ws_sg[sg];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = 8 * hi + r;
                        acc[r] = fmaf(static_cast<float>(iacc0[r]), sh.b.k.sXd0[mr * 4 + sg] * wn, acc[r]);
                        if constexpr (TWO_TERM) {
                            acc[r] = fmaf(static_cast<float>(iacc1[r]), sh.b.k.sXd1[mr * 4 + sg] * wn, acc[r]);
                        }
                    }
                }
                sync_lds();
            }

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int mr = 8 * hi + r;
                const int cl = wave * 16 + l16;
                sh.b.sH[mr * 64 + cl] = d_clamped_relu2(acc[r], clamp_scale);
            }
            sync_lds();

            if (bn < inter) {
                for (int mr = wave; mr < n_m; mr += 4) {
                    float u0 = sh.b.sH[mr * 64 + lane];
                    float u1 = sh.b.sH[mr * 64 + lane + 32];
                    if (do_fwht) wave32_fwht64(u0, u1, lane);
                    const int pid = grp.tok_off + m_base + mr;
                    const size_t qbase = static_cast<size_t>(pid) * inter + bn;
                    const size_t dbase = static_cast<size_t>(pid) * ng_inter + (bn >> 6);
                    wave32_quant_q8_g64<TWO_TERM>(
                        u0, u1, lane,
                        h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                        h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
                }
            }
            if (ty + gy_b16_cap < n_tiles) sync_lds();
        }
    } else {
        const int n_sdot = counts[1];
        const int cv1_y = by - gy_b16_cap;
        if (cv1_y >= n_sdot) return;
        const int g = lane >> 3;
        const int u8 = lane & 7;
        const int g_inter0 = static_cast<int>(blockIdx.x);

        for (int gi = cv1_y; gi < n_sdot; gi += gy_cv1_cap) {
            const GpuActiveGroup grp = groups[sdot_grps[gi]];
            const GpuExpertDescDev ed = descs[grp.expert_id];
            const int pid = grp.tok_off;
            const int tok = tok_ids[pid];
            const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w1_off);
            const int8_t* x0_row = z_q0 + static_cast<size_t>(tok) * latent;
            const int8_t* x1_row = TWO_TERM ? (z_q1 + static_cast<size_t>(tok) * latent) : nullptr;
            const float* d0_row = z_d0 + static_cast<size_t>(tok) * ng_tot;
            const float* d1_row = TWO_TERM ? (z_d1 + static_cast<size_t>(tok) * ng_tot) : nullptr;

            for (int t2 = 0; t2 < 2; ++t2) {
                const int r_tile = bn + t2 * 32 + wave * 8;
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

                for (int k0 = 0; k0 < latent; k0 += KC_C) {
                    const int kc = (latent - k0 < KC_C) ? (latent - k0) : KC_C;
                    if (t2 == 0 || latent > KC_C) {
                        const int n16 = kc >> 4;
                        for (int i = tid; i < n16; i += 128) {
                            const int c = i << 4;
                            *reinterpret_cast<uint4*>(sh.c.s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                            if constexpr (TWO_TERM) {
                                *reinterpret_cast<uint4*>(sh.c.s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                            }
                        }
                        const int ngc = kc >> 6;
                        const int g0 = k0 >> 6;
                        if (tid < ngc) {
                            sh.c.s_d0[tid] = d0_row[g0 + tid];
                            if constexpr (TWO_TERM) sh.c.s_d1[tid] = d1_row[g0 + tid];
                        }
                        sync_lds();
                    }

                    if (r_tile < inter) {
                        const int sb0 = k0 >> 8;
                        const int nsbc = kc >> 8;
                        auto step_s = [&](int s, const uint32_t dp[4], const uint32_t sr[8], const uint4& pl_v, const uint2& hi_v) {
                            const int sg_loc = (s << 2) + g;
                            const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                            const uint2 u0 = *reinterpret_cast<const uint2*>(sh.c.s_q0 + xoff_base);
                            const int32_t x0a = static_cast<int32_t>(u0.x);
                            const int32_t x0b = static_cast<int32_t>(u0.y);
                            const float d0 = sh.c.s_d0[sg_loc];
                            int32_t x1a = 0, x1b = 0;
                            float d1 = 0.0f;
                            if constexpr (TWO_TERM) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(sh.c.s_q1 + xoff_base);
                                x1a = static_cast<int32_t>(u1.x);
                                x1b = static_cast<int32_t>(u1.y);
                                d1 = sh.c.s_d1[sg_loc];
                            }
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                                const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                                const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                                const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                                const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                                int32_t w0, w1;
                                if constexpr (FMT == FMT_S2_K) {
                                    decode_s2k_u16_i8(lo16, w0, w1);
                                } else {
                                    const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                                    const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                                    decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                                }
                                int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                                if constexpr (TWO_TERM) {
                                    int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                                    acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                                } else {
                                    acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                                }
                            }
                        };
                        if constexpr (PIPE) {
                            int s = 0;
                            for (; s + 1 < nsbc; s += 2) {
                                uint32_t dp0[4], sr0[8], dp1[4], sr1[8];
                                uint4 pl0, pl1; uint2 hi0, hi1;
                                load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                                load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s + 1, lane, dp1, sr1, pl1, hi1);
                                step_s(s, dp0, sr0, pl0, hi0);
                                step_s(s + 1, dp1, sr1, pl1, hi1);
                            }
                            if (s < nsbc) {
                                uint32_t dp0[4], sr0[8]; uint4 pl0; uint2 hi0;
                                load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                                step_s(s, dp0, sr0, pl0, hi0);
                            }
                        } else {
                            for (int s = 0; s < nsbc; ++s) {
                                uint32_t dp[4], sr[8]; uint4 pl_v; uint2 hi_v;
                                load_w32_moe_tile<FMT, false>(w_base, r_tile, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                                step_s(s, dp, sr, pl_v, hi_v);
                            }
                        }
                    }
                    if (k0 + KC_C < latent) sync_lds();
                }

#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sum = wave32_sum(acc[r]);
                    if (lane == 0) sh.c.sH[t2 * 32 + wave * 8 + r] = d_clamped_relu2(sum, clamp_scale);
                }
                if (t2 == 0 && latent > KC_C) sync_lds();
            }
            sync_lds();

            if (wave == 0 && bn < inter) {
                float u0 = sh.c.sH[lane];
                float u1 = sh.c.sH[lane + 32];
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = static_cast<size_t>(pid) * inter + bn;
                const size_t dbase = static_cast<size_t>(pid) * ng_inter + g_inter0;
                wave32_quant_q8_g64<TWO_TERM>(
                    u0, u1, lane,
                    h_q0 + qbase, h_q1 ? (h_q1 + qbase) : nullptr,
                    h_d0 + dbase, h_d1 ? (h_d1 + dbase) : nullptr);
            }
            if (gi + gy_cv1_cap < n_sdot) sync_lds();
        }
    }
}

// Unified single-launch W32 MoE W2 (`blockDim=128`, 4 waves):
// `blockIdx.y < gy_b16_cap` runs `wmma_b16` over `counts[2]`;
// `blockIdx.y >= gy_b16_cap` runs 4-wave `cv1` (2x8=16 rows/wave = 64 rows/CTA) over `counts[1]`.
template <int FMT, bool TWO_TERM, bool PIPE>
__device__ void moe_w32_grouped_w2_all_impl(
    const uint8_t* __restrict__ expert_arena,
    const GpuExpertDescDev* __restrict__ descs,
    const GpuActiveGroup* __restrict__ groups,
    const int32_t* __restrict__ sdot_grps,
    const MoeWmmaTile* __restrict__ wmma_tiles,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ h_q0, const int8_t* __restrict__ h_q1,
    const float* __restrict__ h_d0, const float* __restrict__ h_d1,
    float* __restrict__ z_out_gpu,
    const int32_t* __restrict__ orig_pair_ids,
    float* __restrict__ y_pairs,
    int32_t latent, int32_t inter,
    int32_t gy_b16_cap, int32_t gy_cv1_cap) {
    constexpr int KC_C = TWO_TERM ? 1024 : 4096;
    constexpr int NG_C = KC_C >> 6;
    union SharedAllW2 {
        struct {
            __attribute__((aligned(16))) int8_t sXq0[16 * 264];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (16 * 264) : 16];
            float sXd0[16 * 4];
            float sXd1[TWO_TERM ? (16 * 4) : 4];
        } b;
        struct {
            __attribute__((aligned(16))) int8_t s_q0[KC_C];
            __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? KC_C : 16];
            float s_d0[NG_C];
            float s_d1[TWO_TERM ? NG_C : 4];
        } c;
    };
    __shared__ SharedAllW2 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int by = static_cast<int32_t>(blockIdx.y);
    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int nsb = inter >> 8;
    const int ng_tot = inter >> 6;

    if (by < gy_b16_cap) {
        const int n_tiles = counts[2];
        if (by >= n_tiles) return;
        const int l16 = lane & 15, hi = lane >> 4;
        const int qr = tid >> 4;
        const int qsub = tid & 15;
        const int r_tile = bn + wave * 16;
        const int r_t0 = (r_tile < latent) ? r_tile : (latent - 8);
        const int r_t1 = (r_tile + 8 < latent) ? (r_tile + 8) : (latent - 8);

        for (int ty = by; ty < n_tiles; ty += gy_b16_cap) {
            const MoeWmmaTile tile = wmma_tiles[ty];
            if (tile.m_tile_off < 0) continue;
            const GpuActiveGroup grp = groups[tile.grp_idx];
            const GpuExpertDescDev ed = descs[grp.expert_id];
            const int m_base = tile.m_tile_off;
            const int n_m = (grp.tok_cnt - m_base < 16) ? (grp.tok_cnt - m_base) : 16;

            const bool v0 = (qr < n_m);
            const bool v1 = (qr + 8 < n_m);
            const int pid0 = grp.tok_off + m_base + (v0 ? qr : 0);
            const int pid1 = grp.tok_off + m_base + (v1 ? (qr + 8) : 0);
            const int8_t* x0_r0 = h_q0 + static_cast<size_t>(pid0) * inter;
            const int8_t* x0_r1 = h_q0 + static_cast<size_t>(pid1) * inter;
            const int8_t* x1_r0 = TWO_TERM ? (h_q1 + static_cast<size_t>(pid0) * inter) : nullptr;
            const int8_t* x1_r1 = TWO_TERM ? (h_q1 + static_cast<size_t>(pid1) * inter) : nullptr;
            const float* d0_r0 = h_d0 + static_cast<size_t>(pid0) * ng_tot;
            const float* d0_r1 = h_d0 + static_cast<size_t>(pid1) * ng_tot;
            const float* d1_r0 = TWO_TERM ? (h_d1 + static_cast<size_t>(pid0) * ng_tot) : nullptr;
            const float* d1_r1 = TWO_TERM ? (h_d1 + static_cast<size_t>(pid1) * ng_tot) : nullptr;

            const uint8_t* w_mat = moe_arena_ptr(expert_arena, ed.w2_off);
            fv8 acc = fv8_zero();

            for (int sb = 0; sb < nsb; ++sb) {
                const uint4 a0 = v0 ? *reinterpret_cast<const uint4*>(x0_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 a1 = v1 ? *reinterpret_cast<const uint4*>(x0_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t* p0 = reinterpret_cast<uint32_t*>(sh.b.sXq0 + qr * 264 + qsub * 16);
                uint32_t* p1 = reinterpret_cast<uint32_t*>(sh.b.sXq0 + (qr + 8) * 264 + qsub * 16);
                *reinterpret_cast<uint2*>(p0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(p0 + 2) = make_uint2(a0.z, a0.w);
                *reinterpret_cast<uint2*>(p1 + 0) = make_uint2(a1.x, a1.y);
                *reinterpret_cast<uint2*>(p1 + 2) = make_uint2(a1.z, a1.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = v0 ? *reinterpret_cast<const uint4*>(x1_r0 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 b1 = v1 ? *reinterpret_cast<const uint4*>(x1_r1 + sb * 256 + qsub * 16) : make_uint4(0u, 0u, 0u, 0u);
                    uint32_t* q0p = reinterpret_cast<uint32_t*>(sh.b.sXq1 + qr * 264 + qsub * 16);
                    uint32_t* q1p = reinterpret_cast<uint32_t*>(sh.b.sXq1 + (qr + 8) * 264 + qsub * 16);
                    *reinterpret_cast<uint2*>(q0p + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(q0p + 2) = make_uint2(b0.z, b0.w);
                    *reinterpret_cast<uint2*>(q1p + 0) = make_uint2(b1.x, b1.y);
                    *reinterpret_cast<uint2*>(q1p + 2) = make_uint2(b1.z, b1.w);
                }
                if (qsub < 4) {
                    sh.b.sXd0[qr * 4 + qsub] = v0 ? d0_r0[sb * 4 + qsub] : 0.0f;
                    sh.b.sXd0[(qr + 8) * 4 + qsub] = v1 ? d0_r1[sb * 4 + qsub] : 0.0f;
                    if constexpr (TWO_TERM) {
                        sh.b.sXd1[qr * 4 + qsub] = v0 ? d1_r0[sb * 4 + qsub] : 0.0f;
                        sh.b.sXd1[(qr + 8) * 4 + qsub] = v1 ? d1_r1[sb * 4 + qsub] : 0.0f;
                    }
                }

                uint32_t wa[8], wh[4];
                float ws_sg[4];
                load_w32_16rows_xpose<FMT>(w_mat, r_t0, r_t1, nsb, sb, lane, l16, wa, wh, ws_sg);
                sync_lds();

#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    iv8 iacc0 = iv8_zero();
                    iv8 iacc1 = iv8_zero();
                    const int src_a = sg * 8 + (l16 >> 1);
                    const int src_h = sg * 8 + ((l16 >> 2) << 1) + hi;
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const uint32_t w_even = __shfl(wa[2 * kk], src_a, 32);
                        const uint32_t w_odd  = __shfl(wa[2 * kk + 1], src_a, 32);
                        const uint32_t pword  = hi ? w_odd : w_even;
                        const uint32_t lo16   = (pword >> (16 * (l16 & 1))) & 0xFFFFu;
                        int32_t w0, w1;
                        if constexpr (FMT == FMT_S2_K) {
                            decode_s2k_u16_i8(lo16, w0, w1);
                        } else {
                            const uint32_t hword = __shfl(wh[kk], src_h, 32);
                            const uint32_t hi8   = (hword >> (8 * (l16 & 3))) & 0xFFu;
                            decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                        }
                        const iv2 b = __builtin_bit_cast(iv2, make_uint2(static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)));
                        const iv2 x0_a = ld_iv2(&sh.b.sXq0[l16 * 264 + sg * 64 + kk * 16], hi);
                        iacc0 = wmma_i8(x0_a, b, iacc0);
                        if constexpr (TWO_TERM) {
                            const iv2 x1_a = ld_iv2(&sh.b.sXq1[l16 * 264 + sg * 64 + kk * 16], hi);
                            iacc1 = wmma_i8(x1_a, b, iacc1);
                        }
                    }
                    const float wn = ws_sg[sg];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = 8 * hi + r;
                        acc[r] = fmaf(static_cast<float>(iacc0[r]), sh.b.sXd0[mr * 4 + sg] * wn, acc[r]);
                        if constexpr (TWO_TERM) {
                            acc[r] = fmaf(static_cast<float>(iacc1[r]), sh.b.sXd1[mr * 4 + sg] * wn, acc[r]);
                        }
                    }
                }
                if (sb + 1 < nsb) sync_lds();
            }

            const int n = bn + wave * 16 + l16;
            if (n < latent) {
                if (y_pairs != nullptr && orig_pair_ids != nullptr) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = 8 * hi + r;
                        if (mr < n_m) {
                            const int pid = grp.tok_off + m_base + mr;
                            y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + n] = acc[r];
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = 8 * hi + r;
                        if (mr < n_m) {
                            const int pid = grp.tok_off + m_base + mr;
                            atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + n], pair_w[pid] * acc[r]);
                        }
                    }
                }
            }
            if (ty + gy_b16_cap < n_tiles) sync_lds();
        }
    } else {
        const int n_sdot = counts[1];
        const int cv1_y = by - gy_b16_cap;
        if (cv1_y >= n_sdot) return;
        const int g = lane >> 3;
        const int u8 = lane & 7;

        for (int gi = cv1_y; gi < n_sdot; gi += gy_cv1_cap) {
            const GpuActiveGroup grp = groups[sdot_grps[gi]];
            const GpuExpertDescDev ed = descs[grp.expert_id];
            const int pid = grp.tok_off;
            const uint8_t* w_base = moe_arena_ptr(expert_arena, ed.w2_off);
            const int8_t* x0_row = h_q0 + static_cast<size_t>(pid) * inter;
            const int8_t* x1_row = TWO_TERM ? (h_q1 + static_cast<size_t>(pid) * inter) : nullptr;
            const float* d0_row = h_d0 + static_cast<size_t>(pid) * ng_tot;
            const float* d1_row = TWO_TERM ? (h_d1 + static_cast<size_t>(pid) * ng_tot) : nullptr;

            for (int t2 = 0; t2 < 2; ++t2) {
                const int row0 = bn + t2 * 32 + wave * 8;
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

                for (int k0 = 0; k0 < inter; k0 += KC_C) {
                    const int kc = (inter - k0 < KC_C) ? (inter - k0) : KC_C;
                    if (t2 == 0 || inter > KC_C) {
                        const int n16 = kc >> 4;
                        for (int i = tid; i < n16; i += 128) {
                            const int c = i << 4;
                            *reinterpret_cast<uint4*>(sh.c.s_q0 + c) = *reinterpret_cast<const uint4*>(x0_row + k0 + c);
                            if constexpr (TWO_TERM) {
                                *reinterpret_cast<uint4*>(sh.c.s_q1 + c) = *reinterpret_cast<const uint4*>(x1_row + k0 + c);
                            }
                        }
                        const int ngc = kc >> 6;
                        const int g0 = k0 >> 6;
                        if (tid < ngc) {
                            sh.c.s_d0[tid] = d0_row[g0 + tid];
                            if constexpr (TWO_TERM) sh.c.s_d1[tid] = d1_row[g0 + tid];
                        }
                        sync_lds();
                    }

                    if (row0 < latent) {
                        const int sb0 = k0 >> 8;
                        const int nsbc = kc >> 8;
                        auto step_s = [&](int s, const uint32_t dp[4], const uint32_t sr[8], const uint4& pl_v, const uint2& hi_v) {
                            const int sg_loc = (s << 2) + g;
                            const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                            const uint2 u0 = *reinterpret_cast<const uint2*>(sh.c.s_q0 + xoff_base);
                            const int32_t x0a = static_cast<int32_t>(u0.x);
                            const int32_t x0b = static_cast<int32_t>(u0.y);
                            const float d0 = sh.c.s_d0[sg_loc];
                            int32_t x1a = 0, x1b = 0;
                            float d1 = 0.0f;
                            if constexpr (TWO_TERM) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(sh.c.s_q1 + xoff_base);
                                x1a = static_cast<int32_t>(u1.x);
                                x1b = static_cast<int32_t>(u1.y);
                                d1 = sh.c.s_d1[sg_loc];
                            }
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                                const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                                const float eff = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (0.5f / 255.0f));
                                const uint32_t pword = (r < 2) ? pl_v.x : (r < 4) ? pl_v.y : (r < 6) ? pl_v.z : pl_v.w;
                                const uint32_t lo16 = (pword >> (16 * (r & 1))) & 0xFFFFu;
                                int32_t w0, w1;
                                if constexpr (FMT == FMT_S2_K) {
                                    decode_s2k_u16_i8(lo16, w0, w1);
                                } else {
                                    const uint32_t hword = (r < 4) ? hi_v.x : hi_v.y;
                                    const uint32_t hi8 = (hword >> (8 * (r & 3))) & 0xFFu;
                                    decode_s3k_u16_u8_i8(lo16, hi8, w0, w1);
                                }
                                int i0 = sdot4_i32(w0, x0a, 0); i0 = sdot4_i32(w1, x0b, i0);
                                if constexpr (TWO_TERM) {
                                    int i1 = sdot4_i32(w0, x1a, 0); i1 = sdot4_i32(w1, x1b, i1);
                                    acc[r] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[r]));
                                } else {
                                    acc[r] = fmaf(static_cast<float>(i0), eff * d0, acc[r]);
                                }
                            }
                        };
                        if constexpr (PIPE) {
                            int s = 0;
                            for (; s + 1 < nsbc; s += 2) {
                                uint32_t dp0[4], sr0[8], dp1[4], sr1[8];
                                uint4 pl0, pl1; uint2 hi0, hi1;
                                load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                                load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s + 1, lane, dp1, sr1, pl1, hi1);
                                step_s(s, dp0, sr0, pl0, hi0);
                                step_s(s + 1, dp1, sr1, pl1, hi1);
                            }
                            if (s < nsbc) {
                                uint32_t dp0[4], sr0[8]; uint4 pl0; uint2 hi0;
                                load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp0, sr0, pl0, hi0);
                                step_s(s, dp0, sr0, pl0, hi0);
                            }
                        } else {
                            for (int s = 0; s < nsbc; ++s) {
                                uint32_t dp[4], sr[8]; uint4 pl_v; uint2 hi_v;
                                load_w32_moe_tile<FMT, false>(w_base, row0, nsb, sb0 + s, lane, dp, sr, pl_v, hi_v);
                                step_s(s, dp, sr, pl_v, hi_v);
                            }
                        }
                    }
                    if (k0 + KC_C < inter) sync_lds();
                }

#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (row0 + r >= latent) break;
                    const float sum = wave32_sum(acc[r]);
                    if (lane == 0) {
                        if (y_pairs != nullptr && orig_pair_ids != nullptr) {
                            y_pairs[static_cast<size_t>(orig_pair_ids[pid]) * latent + row0 + r] = sum;
                        } else {
                            atomicAdd(&z_out_gpu[static_cast<size_t>(tok_ids[pid]) * latent + row0 + r], pair_w[pid] * sum);
                        }
                    }
                }
                if (t2 == 0 && inter > KC_C) sync_lds();
            }
            if (gi + gy_cv1_cap < n_sdot) sync_lds();
        }
    }
}

#define DEFINE_MOE_W32_KERNELS(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_moe_w1_1t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_2t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w2_1t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 8, false, true, false, 4>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w2_2t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 8, true, true, false, 4>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_1t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, false, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w1_2t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_grouped_w1_sdot4_impl<FMT, 8, true, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w2_1t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 8, false, true, true, 4>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w2_2t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_grouped_w2_sdot4_impl<FMT, 8, true, true, true, 4>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv1_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_cv1_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv1_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_cv1_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv1_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_cv1_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv1_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_cv1_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv1_pipe_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_cv1_impl_ex<FMT, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv1_pipe_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_cv1_impl_ex<FMT, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv1_pipe_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_cv1_impl_ex<FMT, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv1_pipe_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_cv1_impl_ex<FMT, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w1_wmma_b16_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_wmma_b16_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w1_wmma_b16_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_wmma_b16_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_wmma_b16_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_wmma_b16_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_wmma_b16_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_wmma_b16_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_wmma_b32_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_wmma_b32_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_wmma_b32_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_wmma_b32_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_wmma_b32_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_wmma_b32_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_wmma_b32_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_wmma_b32_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv2_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht, int32_t E) { \
    moe_w32_grouped_w1_cv2_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht, E); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_cv2_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht, int32_t E) { \
    moe_w32_grouped_w1_cv2_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht, E); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv2_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter, int32_t E) { \
    moe_w32_grouped_w2_cv2_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter, E); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_cv2_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter, int32_t E) { \
    moe_w32_grouped_w2_cv2_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter, E); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_sdot_m4_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_sdot_m4_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_w32_w1_sdot_m4_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_w32_grouped_w1_sdot_m4_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_sdot_m4_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_sdot_m4_impl<FMT, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_sdot_m4_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_w32_grouped_w2_sdot_m4_impl<FMT, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w1_all_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht, int32_t gy_b16_cap, int32_t gy_cv1_cap) { \
    moe_w32_grouped_w1_all_impl<FMT, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), reinterpret_cast<const int32_t*>(tok_ids), \
        reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        latent, inter, clamp_scale, do_fwht, gy_b16_cap, gy_cv1_cap); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w1_all_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t counts, \
    uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht, int32_t gy_b16_cap, int32_t gy_cv1_cap) { \
    moe_w32_grouped_w1_all_impl<FMT, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), reinterpret_cast<const int32_t*>(tok_ids), \
        reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        latent, inter, clamp_scale, do_fwht, gy_b16_cap, gy_cv1_cap); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_all_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, \
    int32_t latent, int32_t inter, int32_t gy_b16_cap, int32_t gy_cv1_cap) { \
    moe_w32_grouped_w2_all_impl<FMT, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), reinterpret_cast<const int32_t*>(tok_ids), \
        reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), \
        latent, inter, gy_b16_cap, gy_cv1_cap); \
} \
__global__ void __launch_bounds__(128) k_moe_w32_w2_all_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t groups, uint64_t sdot_grps, uint64_t wmma_tiles, uint64_t tok_ids, uint64_t pair_w, uint64_t counts, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t orig_pair_ids, uint64_t y_pairs, \
    int32_t latent, int32_t inter, int32_t gy_b16_cap, int32_t gy_cv1_cap) { \
    moe_w32_grouped_w2_all_impl<FMT, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const GpuActiveGroup*>(groups), reinterpret_cast<const int32_t*>(sdot_grps), \
        reinterpret_cast<const MoeWmmaTile*>(wmma_tiles), reinterpret_cast<const int32_t*>(tok_ids), \
        reinterpret_cast<const float*>(pair_w), reinterpret_cast<const int32_t*>(counts), \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<const int32_t*>(orig_pair_ids), reinterpret_cast<float*>(y_pairs), \
        latent, inter, gy_b16_cap, gy_cv1_cap); \
} \
}

DEFINE_MOE_W32_KERNELS(s2_k, FMT_S2_K)
DEFINE_MOE_W32_KERNELS(s3_k, FMT_S3_K)
#undef DEFINE_MOE_W32_KERNELS

#define DEFINE_MOE_TC1_KERNELS(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_1t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 2, false, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_2t_##TAG( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 2, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
}

DEFINE_MOE_TC1_KERNELS(s1_25, FMT_S1_25)
DEFINE_MOE_TC1_KERNELS(s1_5,  FMT_S1_5)
DEFINE_MOE_TC1_KERNELS(s2_k,  FMT_S2_K)
DEFINE_MOE_TC1_KERNELS(s3_k,  FMT_S3_K)
DEFINE_MOE_TC1_KERNELS(s4_k,  FMT_S4_K)
DEFINE_MOE_TC1_KERNELS(s5_k,  FMT_S5_K)
DEFINE_MOE_TC1_KERNELS(s6_k,  FMT_S6_K)
DEFINE_MOE_TC1_KERNELS(s8_k,  FMT_S8_K)
#undef DEFINE_MOE_TC1_KERNELS

#define DEFINE_MOE_TC1_W32_KERNELS(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_1t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_2t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_1t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_2t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_1t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 8, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_2t_##TAG##_w32( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 8, true, true, false>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_1t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, true, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), nullptr, reinterpret_cast<const float*>(zd0), nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_2t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, true, false, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        reinterpret_cast<const int8_t*>(zq0), reinterpret_cast<const int8_t*>(zq1), \
        reinterpret_cast<const float*>(zd0), reinterpret_cast<const float*>(zd1), \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_1t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, false, true, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), nullptr, reinterpret_cast<float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w1_f32_2t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, int32_t E, int32_t topk, \
    uint64_t z_rot, uint64_t zq0, uint64_t zq1, uint64_t zd0, uint64_t zd1, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, \
    uint64_t z_out_gpu, uint64_t counts, uint64_t cpu_cnt, \
    int32_t latent, int32_t inter, float clamp_scale, int32_t do_fwht) { \
    moe_tc1_w1_impl<FMT, 8, true, true, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), E, topk, \
        reinterpret_cast<const float*>(z_rot), \
        nullptr, nullptr, nullptr, nullptr, \
        reinterpret_cast<int8_t*>(hq0), reinterpret_cast<int8_t*>(hq1), \
        reinterpret_cast<float*>(hd0), reinterpret_cast<float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(cpu_cnt), \
        latent, inter, clamp_scale, do_fwht); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_1t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 8, false, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), nullptr, reinterpret_cast<const float*>(hd0), nullptr, \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
__global__ void __launch_bounds__(256) k_moe_tc1_w2_2t_##TAG##_w32_nt( \
    uint64_t arena, uint64_t descs, uint64_t topk_idx, uint64_t topk_w, int32_t E, int32_t topk, \
    uint64_t hq0, uint64_t hq1, uint64_t hd0, uint64_t hd1, uint64_t z_out_gpu, uint64_t y_pairs, int32_t latent, int32_t inter) { \
    moe_tc1_w2_impl<FMT, 8, true, true, true>( \
        reinterpret_cast<const uint8_t*>(arena), reinterpret_cast<const GpuExpertDescDev*>(descs), \
        reinterpret_cast<const int32_t*>(topk_idx), reinterpret_cast<const float*>(topk_w), E, topk, \
        reinterpret_cast<const int8_t*>(hq0), reinterpret_cast<const int8_t*>(hq1), \
        reinterpret_cast<const float*>(hd0), reinterpret_cast<const float*>(hd1), \
        reinterpret_cast<float*>(z_out_gpu), reinterpret_cast<float*>(y_pairs), latent, inter); \
} \
}

DEFINE_MOE_TC1_W32_KERNELS(s2_k, FMT_S2_K)
DEFINE_MOE_TC1_W32_KERNELS(s3_k, FMT_S3_K)
#undef DEFINE_MOE_TC1_W32_KERNELS
