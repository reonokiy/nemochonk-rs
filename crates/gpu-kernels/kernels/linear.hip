// linear.hip - RDNA4 (gfx1201) 1-term & 2-term Q8_G64 sdot4 GEMV, 8-wave INT8 WMMA GEMM, Q8_ROW, F32, BF16, F16, MXFP4
#pragma once

#include "common.hip"

template <int FMT, int MT, int RW, bool TWO_TERM>
__device__ void linear_sk_i8_sdot4_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int KC = TWO_TERM
        ? ((MT <= 2) ? 4096 : (MT <= 5) ? 2048 : 1024)
        : 4096;
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NG_C = KC >> 6;
    __shared__ __attribute__((aligned(16))) int8_t s_q0[MT * KC];
    __shared__ __attribute__((aligned(16))) int8_t s_q1[TWO_TERM ? (MT * KC) : 16];
    __shared__ float s_d0[MT * NG_C];
    __shared__ float s_d1[TWO_TERM ? (MT * NG_C) : 4];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int row0 = (blockIdx.x * 8 + wave) * RW;
    const int nsb = K >> 8;
    const int ng_tot = K >> 6;

    const uint8_t* rp[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        rp[r] = W + static_cast<size_t>(rr) * nsb * SB;
    }

    float acc[RW][MT];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0 < KC) ? (K - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < M * n16; i += 256) {
            const int m = i / n16;
            const int c = (i - m * n16) << 4;
            const size_t goff = static_cast<size_t>(m) * K + k0 + c;
            const size_t loff = static_cast<size_t>(m) * KC + c;
            *reinterpret_cast<uint4*>(s_q0 + loff) = *reinterpret_cast<const uint4*>(X_q0 + goff);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(s_q1 + loff) = *reinterpret_cast<const uint4*>(X_q1 + goff);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int i = tid; i < M * ngc; i += 256) {
            const int m = i / ngc;
            const int gg = i - m * ngc;
            s_d0[m * NG_C + gg] = X_d0[static_cast<size_t>(m) * ng_tot + g0 + gg];
            if constexpr (TWO_TERM) {
                s_d1[m * NG_C + gg] = X_d1[static_cast<size_t>(m) * ng_tot + g0 + gg];
            }
        }
        sync_lds();

        const int sb0 = k0 >> 8;
        const int nsbc = kc >> 8;
        if (row0 < N) {
            for (int s = 0; s < nsbc; ++s) {
                const int sg_loc = (s << 2) + g;
                const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);
                if constexpr (MT <= 5) {
                    int32_t x0a[MT], x0b[MT];
                    int32_t x1a[TWO_TERM ? MT : 1], x1b[TWO_TERM ? MT : 1];
                    float d0[MT];
                    float d1[TWO_TERM ? MT : 1];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + m * KC + xoff_base);
                            x0a[m] = static_cast<int32_t>(u0.x);
                            x0b[m] = static_cast<int32_t>(u0.y);
                            d0[m] = s_d0[m * NG_C + sg_loc];
                            if constexpr (TWO_TERM) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + m * KC + xoff_base);
                                x1a[m] = static_cast<int32_t>(u1.x);
                                x1b[m] = static_cast<int32_t>(u1.y);
                                d1[m] = s_d1[m * NG_C + sg_loc];
                            }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const uint8_t* blk = rp[r] + static_cast<size_t>(sb0 + s) * SB;
                        const float eff = sk_eff_i8<FMT>(blk, g);
                        int32_t w0, w1;
                        decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                int i0 = sdot4_i32(w0, x0a[m], 0);
                                i0 = sdot4_i32(w1, x0b[m], i0);
                                if constexpr (TWO_TERM) {
                                    int i1 = sdot4_i32(w0, x1a[m], 0);
                                    i1 = sdot4_i32(w1, x1b[m], i1);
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
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                const uint2 u0 = *reinterpret_cast<const uint2*>(s_q0 + m * KC + xoff_base);
                                int i0 = sdot4_i32(w0, static_cast<int32_t>(u0.x), 0);
                                i0 = sdot4_i32(w1, static_cast<int32_t>(u0.y), i0);
                                if constexpr (TWO_TERM) {
                                    const uint2 u1 = *reinterpret_cast<const uint2*>(s_q1 + m * KC + xoff_base);
                                    int i1 = sdot4_i32(w0, static_cast<int32_t>(u1.x), 0);
                                    i1 = sdot4_i32(w1, static_cast<int32_t>(u1.y), i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), eff * s_d0[m * NG_C + sg_loc],
                                                     fmaf(static_cast<float>(i1), eff * s_d1[m * NG_C + sg_loc], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), eff * s_d0[m * NG_C + sg_loc], acc[r][m]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (k0 + KC < K) sync_lds();
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r >= N) break;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float sum = wave32_sum(acc[r][m]);
                if (lane == 0) Y[static_cast<size_t>(m) * N + row0 + r] = sum;
            }
        }
    }
}

template <int FMT, int MT, bool TWO_TERM>
__device__ void linear_sk_hiocc_q8_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    __shared__ float sm[MT][8];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    constexpr int SB = sk_sb_bytes(FMT);
    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    const uint8_t* rp = W + static_cast<size_t>(row) * nsb * SB;

    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int sbi = wave; sbi < nsb; sbi += 8) {
            const uint8_t* blk = rp + static_cast<size_t>(sbi) * SB;
            const float eff = sk_eff_i8<FMT>(blk, g);
            int32_t w0, w1;
            decode_sk_8_i8<FMT>(blk, g, u8, w0, w1);
            const int xoff = (sbi << 8) + (g << 6) + (u8 << 3);
            const int sg = (sbi << 2) + g;
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const uint2 u0 = *reinterpret_cast<const uint2*>(X_q0 + static_cast<size_t>(m0 + mm) * K + xoff);
                    int i0 = sdot4_i32(w0, static_cast<int32_t>(u0.x), 0);
                    i0 = sdot4_i32(w1, static_cast<int32_t>(u0.y), i0);
                    const float d0 = X_d0[static_cast<size_t>(m0 + mm) * ng_tot + sg];
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(X_q1 + static_cast<size_t>(m0 + mm) * K + xoff);
                        int i1 = sdot4_i32(w0, static_cast<int32_t>(u1.x), 0);
                        i1 = sdot4_i32(w1, static_cast<int32_t>(u1.y), i1);
                        const float d1 = X_d1[static_cast<size_t>(m0 + mm) * ng_tot + sg];
                        acc[mm] = fmaf(static_cast<float>(i0), eff * d0, fmaf(static_cast<float>(i1), eff * d1, acc[mm]));
                    } else {
                        acc[mm] = fmaf(static_cast<float>(i0), eff * d0, acc[mm]);
                    }
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0) sm[mm][wave] = sum;
        }
        __syncthreads();
        if (threadIdx.x < MT) {
            const int mm = threadIdx.x;
            if (m0 + mm < M) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sm[mm][w];
                Y[static_cast<size_t>(m0 + mm) * N + row] = tot;
            }
        }
        __syncthreads();
    }
}

template <int MTW, int NTW, int LDW>
__device__ __forceinline__ void wmma_i8_sg_term(
    const int8_t* __restrict__ sXq_buf, const int8_t* __restrict__ sWq,
    const float* __restrict__ sXd_buf, const float (&ws_n)[NTW],
    int wm_base, const int (&brow)[NTW], int sg, int l16, int hi,
    fv8 (&acc)[MTW][NTW]) {
#pragma unroll
    for (int m = 0; m < MTW; ++m) {
        iv8 iacc[NTW];
#pragma unroll
        for (int j = 0; j < NTW; ++j) iacc[j] = iv8_zero();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const iv2 a = ld_iv2(&sXq_buf[(wm_base + m * 16 + l16) * 72 + kk * 16], hi);
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                const iv2 b = ld_iv2(&sWq[(brow[j] + l16) * LDW + sg * 64 + kk * 16], hi);
                iacc[j] = wmma_i8(a, b, iacc[j]);
            }
        }
        float xd_m[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) xd_m[r] = sXd_buf[wm_base + m * 16 + 8 * hi + r];
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
            const float wn = ws_n[j];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[m][j][r] += static_cast<float>(iacc[j][r]) * (xd_m[r] * wn);
        }
    }
}

template <int FMT, int BMT, int BN_W, int MTW, int NTW, bool TWO_TERM>
__device__ void gemm_i8_preq_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BK = 128, G = 2, ST = 2, LDW = BK + 8;
    constexpr int TPR = 256 / BMT;
    constexpr int EPT = 64 / TPR;
    constexpr int NW4 = EPT / 4;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
    __shared__ __attribute__((aligned(16))) float  sWs[BN_W * G];
    __shared__ __attribute__((aligned(16))) int8_t sXq0[BMT * 72];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (BMT * 72) : 16];
    __shared__ float sXd0[BMT];
    __shared__ float sXd1[TWO_TERM ? BMT : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;

    const int qr = tid / TPR, qsub = tid & (TPR - 1);
    int qrow = bm + qr;
    qrow = (qrow < M) ? qrow : (M - 1);
    const int8_t* x0_row = X_q0 + static_cast<size_t>(qrow) * K;
    const int8_t* x1_row = TWO_TERM ? (X_q1 + static_cast<size_t>(qrow) * K) : nullptr;
    const float*  d0_row = X_d0 + static_cast<size_t>(qrow) * ng_tot;
    const float*  d1_row = TWO_TERM ? (X_d1 + static_cast<size_t>(qrow) * ng_tot) : nullptr;

    const int drow = tid / G, sg_t = tid & (G - 1);
    int wrow = bn + drow;
    wrow = (wrow < N) ? wrow : (N - 1);
    const uint8_t* wr = W + static_cast<size_t>(wrow) * nsb * SB;

    constexpr int NW_N = BN_W / (NTW * 16);
    const int wm = wave / NW_N;
    const int wn = wave % NW_N;
    const int wm_base = wm * MTW * 16;
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;

    if constexpr (FMT == FMT_S1_25) { s125_i8_lut_init(); sync_lds(); }

    fv8 acc[MTW][NTW];
#pragma unroll
    for (int m = 0; m < MTW; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][j] = fv8_zero();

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

#pragma unroll 1
        for (int sg = 0; sg < 2; ++sg) {
            const int g_idx = (sb << 2) + (sub << 1) + sg;
            const int k0 = g_idx << 6;
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * EPT);
            uint32_t* dst1 = TWO_TERM ? reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * EPT) : nullptr;
            if constexpr (NW4 == 8) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32);
                const uint4 a1 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32 + 16);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                *reinterpret_cast<uint2*>(dst0 + 4) = make_uint2(a1.x, a1.y);
                *reinterpret_cast<uint2*>(dst0 + 6) = make_uint2(a1.z, a1.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32);
                    const uint4 b1 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32 + 16);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                    *reinterpret_cast<uint2*>(dst1 + 4) = make_uint2(b1.x, b1.y);
                    *reinterpret_cast<uint2*>(dst1 + 6) = make_uint2(b1.z, b1.w);
                }
            } else if constexpr (NW4 == 4) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 16);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 16);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                }
            } else if constexpr (NW4 == 2) {
                const uint2 a0 = *reinterpret_cast<const uint2*>(x0_row + k0 + qsub * 8);
                *reinterpret_cast<uint2*>(dst0) = a0;
                if constexpr (TWO_TERM) {
                    const uint2 b0 = *reinterpret_cast<const uint2*>(x1_row + k0 + qsub * 8);
                    *reinterpret_cast<uint2*>(dst1) = b0;
                }
            } else {
                dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                if constexpr (TWO_TERM) {
                    dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                }
            }
            if (qsub == 0) {
                sXd0[qr] = d0_row[g_idx];
                if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
            }
            sync_lds();

            float ws_n[NTW];
#pragma unroll
            for (int j = 0; j < NTW; ++j) ws_n[j] = sWs[(brow[j] + l16) * G + sg];

            wmma_i8_sg_term<MTW, NTW, LDW>(sXq0, sWq, sXd0, ws_n, wm_base, brow, sg, l16, hi, acc);
            if constexpr (TWO_TERM) {
                wmma_i8_sg_term<MTW, NTW, LDW>(sXq1, sWq, sXd1, ws_n, wm_base, brow, sg, l16, hi, acc);
            }
            sync_lds();
        }
    }

#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int n = bn + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int m = bm + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[i][j][r];
            }
}

template <int FMT, int MT>
__device__ void linear_sk_f32_fallback_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    constexpr int SB = sk_sb_bytes(FMT);
    const int nsb = K >> 8;
    const uint8_t* rp = W + static_cast<size_t>(row) * nsb * SB;

    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;

        for (int unit = lane; unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5;
            const int u   = unit & 31;
            const int g   = u >> 3;
            const int j0  = (g << 6) + ((u & 7) << 3);
            const uint8_t* blk = rp + static_cast<size_t>(sbi) * SB;
            float w[8];
            decode_sk_8<FMT>(blk, j0, w);
            const int k_off = sbi * 256 + j0;
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 x0 = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + k_off);
                    const float4 x1 = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + k_off + 4);
                    float a = fmaf(w[0], x0.x, fmaf(w[1], x0.y, fmaf(w[2], x0.z, w[3] * x0.w)));
                    a = fmaf(w[4], x1.x, fmaf(w[5], x1.y, fmaf(w[6], x1.z, fmaf(w[7], x1.w, a))));
                    acc[mm] += a;
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
        }
    }
}

#define DEFINE_SK_KERNELS(TAG, FMT) \
extern "C" { \
__global__ void __launch_bounds__(256) k_lin_f32_##TAG##_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) { \
    linear_sk_f32_fallback_impl<FMT, 4>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_f32_##TAG##_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) { \
    linear_sk_f32_fallback_impl<FMT, 8>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m1_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 1, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m1_rw4(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 1, 4, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m2_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 2, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m4_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 4, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m5_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 5, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_1t_##TAG##_m8_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 8, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m1_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 1, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m1_rw4(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 1, 4, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m2_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 2, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m4_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 4, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m5_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 5, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_2t_##TAG##_m8_rw2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_i8_sdot4_impl<FMT, 8, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_hiocc_1t_##TAG##_m1(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_hiocc_q8_impl<FMT, 1, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_hiocc_1t_##TAG##_m8(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_hiocc_q8_impl<FMT, 8, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_hiocc_2t_##TAG##_m1(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_hiocc_q8_impl<FMT, 1, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_hiocc_2t_##TAG##_m8(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_sk_hiocc_q8_impl<FMT, 8, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_1t_##TAG##_b16(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 16, 128, 1, 1, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_1t_##TAG##_b64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 64, 128, 2, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_1t_##TAG##_b128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 128, 128, 4, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_2t_##TAG##_b16(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 16, 128, 1, 1, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_2t_##TAG##_b64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 64, 128, 2, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_wmma_2t_##TAG##_b128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_i8_preq_impl<FMT, 128, 128, 4, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
} \
}

DEFINE_SK_KERNELS(s1_25, FMT_S1_25)
DEFINE_SK_KERNELS(s1_5,  FMT_S1_5)
DEFINE_SK_KERNELS(s2_k,  FMT_S2_K)
DEFINE_SK_KERNELS(s3_k,  FMT_S3_K)
DEFINE_SK_KERNELS(s4_k,  FMT_S4_K)
DEFINE_SK_KERNELS(s5_k,  FMT_S5_K)
DEFINE_SK_KERNELS(s6_k,  FMT_S6_K)
DEFINE_SK_KERNELS(s8_k,  FMT_S8_K)
#undef DEFINE_SK_KERNELS

// ---- S8_K Wave32 Coalesced Planar GEMV (RW=8) & Hi-Occupancy Tile & WMMA GEMM ----

template <int MT, int KW, bool TWO_TERM, bool NT_LOAD>
__device__ void linear_s8k_w32_sdot4_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int KC = TWO_TERM
        ? ((MT <= 2) ? 4096 : (MT <= 5) ? 2048 : 1024)
        : ((MT <= 5) ? 4096 : 2048);
    constexpr int TILE_BYTES = 2096;  // 8 * 262 B
    constexpr int NG_C = KC >> 6;
    constexpr int NTILES = 8 / KW;
    union SharedBuf {
        struct {
            __attribute__((aligned(16))) int8_t q0[MT * KC];
            __attribute__((aligned(16))) int8_t q1[TWO_TERM ? (MT * KC) : 16];
            float d0[MT * NG_C];
            float d1[TWO_TERM ? (MT * NG_C) : 4];
        } k;
        float red[KW > 1 ? (MT * 64) : 4];
    };
    __shared__ SharedBuf sh;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int tile_loc = (KW == 1) ? wave : (wave / KW);
    const int k_wave = (KW == 1) ? 0 : (wave & (KW - 1));
    const int rt = blockIdx.x * NTILES + tile_loc;
    const int row0 = rt * 8;
    const int nsb = K >> 8;
    const int ng_tot = K >> 6;

    const uint8_t* tile_base = (row0 < N) ? (W + static_cast<size_t>(rt) * nsb * TILE_BYTES) : W;

    float acc[8][MT];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0 < KC) ? (K - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < M * n16; i += 256) {
            const int m = i / n16;
            const int c = (i - m * n16) << 4;
            const size_t goff = static_cast<size_t>(m) * K + k0 + c;
            const size_t loff = static_cast<size_t>(m) * KC + c;
            *reinterpret_cast<uint4*>(sh.k.q0 + loff) = *reinterpret_cast<const uint4*>(X_q0 + goff);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(sh.k.q1 + loff) = *reinterpret_cast<const uint4*>(X_q1 + goff);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int i = tid; i < M * ngc; i += 256) {
            const int m = i / ngc;
            const int gg = i - m * ngc;
            sh.k.d0[m * NG_C + gg] = X_d0[static_cast<size_t>(m) * ng_tot + g0 + gg];
            if constexpr (TWO_TERM) {
                sh.k.d1[m * NG_C + gg] = X_d1[static_cast<size_t>(m) * ng_tot + g0 + gg];
            }
        }
        sync_lds();

        if (row0 < N) {
            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = k_wave; s < nsbc; s += KW) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb0 + s) * TILE_BYTES;
                const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
                const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
                uint32_t dp[4], sr[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);
#pragma unroll
                for (int r = 0; r < 8; ++r) sr[r] = __shfl(sc_row, r, 32);

                const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
                uint4 q01, q23, q45, q67;
                if constexpr (NT_LOAD) {
                    q01 = ld_u128_nt(qptr + 0 * 32);
                    q23 = ld_u128_nt(qptr + 1 * 32);
                    q45 = ld_u128_nt(qptr + 2 * 32);
                    q67 = ld_u128_nt(qptr + 3 * 32);
                } else {
                    q01 = qptr[0 * 32];
                    q23 = qptr[1 * 32];
                    q45 = qptr[2 * 32];
                    q67 = qptr[3 * 32];
                }

                const int sg_loc = (s << 2) + g;
                const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);

                float eff[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                    const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                    eff[r] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (1.0f / 255.0f));
                }

                const uint32_t w0s[8] = {q01.x, q01.z, q23.x, q23.z, q45.x, q45.z, q67.x, q67.z};
                const uint32_t w1s[8] = {q01.y, q01.w, q23.y, q23.w, q45.y, q45.w, q67.y, q67.w};

                if constexpr (MT <= 5) {
                    int32_t x0a[MT], x0b[MT];
                    int32_t x1a[TWO_TERM ? MT : 1], x1b[TWO_TERM ? MT : 1];
                    float d0[MT];
                    float d1[TWO_TERM ? MT : 1];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const uint2 u0 = *reinterpret_cast<const uint2*>(sh.k.q0 + m * KC + xoff_base);
                            x0a[m] = static_cast<int32_t>(u0.x);
                            x0b[m] = static_cast<int32_t>(u0.y);
                            d0[m] = sh.k.d0[m * NG_C + sg_loc];
                            if constexpr (TWO_TERM) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(sh.k.q1 + m * KC + xoff_base);
                                x1a[m] = static_cast<int32_t>(u1.x);
                                x1b[m] = static_cast<int32_t>(u1.y);
                                d1[m] = sh.k.d1[m * NG_C + sg_loc];
                            }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        const float er = eff[r];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                int i0 = sdot4_i32(w0, x0a[m], 0);
                                i0 = sdot4_i32(w1, x0b[m], i0);
                                if constexpr (TWO_TERM) {
                                    int i1 = sdot4_i32(w0, x1a[m], 0);
                                    i1 = sdot4_i32(w1, x1b[m], i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * d0[m],
                                                     fmaf(static_cast<float>(i1), er * d1[m], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * d0[m], acc[r][m]);
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        const float er = eff[r];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                const uint2 u0 = *reinterpret_cast<const uint2*>(sh.k.q0 + m * KC + xoff_base);
                                int i0 = sdot4_i32(w0, static_cast<int32_t>(u0.x), 0);
                                i0 = sdot4_i32(w1, static_cast<int32_t>(u0.y), i0);
                                if constexpr (TWO_TERM) {
                                    const uint2 u1 = *reinterpret_cast<const uint2*>(sh.k.q1 + m * KC + xoff_base);
                                    int i1 = sdot4_i32(w0, static_cast<int32_t>(u1.x), 0);
                                    i1 = sdot4_i32(w1, static_cast<int32_t>(u1.y), i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * sh.k.d0[m * NG_C + sg_loc],
                                                     fmaf(static_cast<float>(i1), er * sh.k.d1[m * NG_C + sg_loc], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * sh.k.d0[m * NG_C + sg_loc], acc[r][m]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (k0 + KC < K) sync_lds();
    }

    if constexpr (KW == 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r >= N) break;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sum = wave32_sum(acc[r][m]);
                    if (lane == 0) Y[static_cast<size_t>(m) * N + row0 + r] = sum;
                }
            }
        }
    } else {
        sync_lds();
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float sum = wave32_sum(acc[r][m]);
                if (lane == 0) sh.red[((m * NTILES + tile_loc) * 8 + r) * KW + k_wave] = sum;
            }
        }
        sync_lds();
        constexpr int TOT_OUT = MT * NTILES * 8;
        for (int idx = tid; idx < TOT_OUT; idx += 256) {
            const int m = idx / (NTILES * 8);
            const int rloc = idx - m * (NTILES * 8);
            const int out_row = blockIdx.x * (NTILES * 8) + rloc;
            if (m < M && out_row < N) {
                float tot = 0.0f;
                const int base = (m * (NTILES * 8) + rloc) * KW;
#pragma unroll
                for (int kw = 0; kw < KW; ++kw) tot += sh.red[base + kw];
                Y[static_cast<size_t>(m) * N + out_row] = tot;
            }
        }
    }
}

// High-occupancy W32 GEMV for narrow N <= 512 (8 waves share one 8-row W32 tile)
template <int MT, bool TWO_TERM, bool NT_LOAD>
__device__ void linear_s8k_w32_hiocc_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    __shared__ float sm[MT][8][8];
    const int rt = blockIdx.x;
    const int row0 = rt * 8;
    if (row0 >= N) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    constexpr int TILE_BYTES = 2096;
    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[8][MT];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) acc[r][mm] = 0.0f;

        for (int sbi = wave; sbi < nsb; sbi += 8) {
            const uint8_t* tile = tile_base + static_cast<size_t>(sbi) * TILE_BYTES;
            const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
            const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
            uint32_t dp[4], sr[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);
#pragma unroll
            for (int r = 0; r < 8; ++r) sr[r] = __shfl(sc_row, r, 32);

            const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
            uint4 q01, q23, q45, q67;
            if constexpr (NT_LOAD) {
                q01 = ld_u128_nt(qptr + 0 * 32);
                q23 = ld_u128_nt(qptr + 1 * 32);
                q45 = ld_u128_nt(qptr + 2 * 32);
                q67 = ld_u128_nt(qptr + 3 * 32);
            } else {
                q01 = qptr[0 * 32];
                q23 = qptr[1 * 32];
                q45 = qptr[2 * 32];
                q67 = qptr[3 * 32];
            }
            const uint32_t w0s[8] = {q01.x, q01.z, q23.x, q23.z, q45.x, q45.z, q67.x, q67.z};
            const uint32_t w1s[8] = {q01.y, q01.w, q23.y, q23.w, q45.y, q45.w, q67.y, q67.w};

            float eff[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                eff[r] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (1.0f / 255.0f));
            }
            const int xoff = (sbi << 8) + (g << 6) + (u8 << 3);
            const int sg = (sbi << 2) + g;
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const uint2 u0 = *reinterpret_cast<const uint2*>(X_q0 + static_cast<size_t>(m0 + mm) * K + xoff);
                    const int32_t x0a = static_cast<int32_t>(u0.x);
                    const int32_t x0b = static_cast<int32_t>(u0.y);
                    const float d0 = X_d0[static_cast<size_t>(m0 + mm) * ng_tot + sg];
                    int32_t x1a = 0, x1b = 0;
                    float d1 = 0.0f;
                    if constexpr (TWO_TERM) {
                        const uint2 u1 = *reinterpret_cast<const uint2*>(X_q1 + static_cast<size_t>(m0 + mm) * K + xoff);
                        x1a = static_cast<int32_t>(u1.x);
                        x1b = static_cast<int32_t>(u1.y);
                        d1 = X_d1[static_cast<size_t>(m0 + mm) * ng_tot + sg];
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        int i0 = sdot4_i32(w0, x0a, 0);
                        i0 = sdot4_i32(w1, x0b, i0);
                        if constexpr (TWO_TERM) {
                            int i1 = sdot4_i32(w0, x1a, 0);
                            i1 = sdot4_i32(w1, x1b, i1);
                            acc[r][mm] = fmaf(static_cast<float>(i0), eff[r] * d0, fmaf(static_cast<float>(i1), eff[r] * d1, acc[r][mm]));
                        } else {
                            acc[r][mm] = fmaf(static_cast<float>(i0), eff[r] * d0, acc[r][mm]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                const float sum = wave32_sum(acc[r][mm]);
                if (lane == 0) sm[mm][r][wave] = sum;
            }
        }
        __syncthreads();
        if (threadIdx.x < MT * 8) {
            const int mm = threadIdx.x >> 3;
            const int r = threadIdx.x & 7;
            if (m0 + mm < M && row0 + r < N) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sm[mm][r][w];
                Y[static_cast<size_t>(m0 + mm) * N + row0 + r] = tot;
            }
        }
        __syncthreads();
    }
}

// S8_K W32 WMMA Prefill GEMM: BN=64, BK=256 (8 waves each load 1 W32 tile with 4x 512B coalesced uint4)
template <int BMT, int MTW, bool TWO_TERM>
__device__ void gemm_s8k_w32_n64_k256_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BN_W = 64, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    constexpr int TPR = 256 / BMT;
    constexpr int EPT = 64 / TPR;
    constexpr int NW4 = EPT / 4;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];   // 16,896 B
    __shared__ __attribute__((aligned(16))) float  sWs[BN_W * G];     //  1,024 B
    __shared__ __attribute__((aligned(16))) int8_t sXq0[BMT * 72];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (BMT * 72) : 16];
    __shared__ float sXd0[BMT];
    __shared__ float sXd1[TWO_TERM ? BMT : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;

    const int qr = tid / TPR, qsub = tid & (TPR - 1);
    int qrow = bm + qr;
    qrow = (qrow < M) ? qrow : (M - 1);
    const int8_t* x0_row = X_q0 + static_cast<size_t>(qrow) * K;
    const int8_t* x1_row = TWO_TERM ? (X_q1 + static_cast<size_t>(qrow) * K) : nullptr;
    const float*  d0_row = X_d0 + static_cast<size_t>(qrow) * ng_tot;
    const float*  d1_row = TWO_TERM ? (X_d1 + static_cast<size_t>(qrow) * ng_tot) : nullptr;

    // 8 waves = 2 waves in M (wm=0..1) x 4 waves in N (wn=0..3, NTW=1 -> 64 N-cols)
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int wm_base = wm * MTW * 16;
    const int brow[1] = {wn * 16};

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    fv8 acc[MTW][1];
#pragma unroll
    for (int m = 0; m < MTW; ++m) acc[m][0] = fv8_zero();

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* tile = tile_base + static_cast<size_t>(sb) * TILE_BYTES;
        const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
        const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
        const uint4 q01 = qptr[0 * 32];
        const uint4 q23 = qptr[1 * 32];
        const uint4 q45 = qptr[2 * 32];
        const uint4 q67 = qptr[3 * 32];

        const int drow = wave * 8;
        const int col_off = lane * 8;
        *reinterpret_cast<uint2*>(&sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

#pragma unroll 1
        for (int sg = 0; sg < 4; ++sg) {
            const int g_idx = (sb << 2) + sg;
            const int k0 = g_idx << 6;
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * EPT);
            uint32_t* dst1 = TWO_TERM ? reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * EPT) : nullptr;
            if constexpr (NW4 == 8) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32);
                const uint4 a1 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32 + 16);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                *reinterpret_cast<uint2*>(dst0 + 4) = make_uint2(a1.x, a1.y);
                *reinterpret_cast<uint2*>(dst0 + 6) = make_uint2(a1.z, a1.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32);
                    const uint4 b1 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32 + 16);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                    *reinterpret_cast<uint2*>(dst1 + 4) = make_uint2(b1.x, b1.y);
                    *reinterpret_cast<uint2*>(dst1 + 6) = make_uint2(b1.z, b1.w);
                }
            } else if constexpr (NW4 == 4) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 16);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 16);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                }
            } else if constexpr (NW4 == 2) {
                const uint2 a0 = *reinterpret_cast<const uint2*>(x0_row + k0 + qsub * 8);
                *reinterpret_cast<uint2*>(dst0) = a0;
                if constexpr (TWO_TERM) {
                    const uint2 b0 = *reinterpret_cast<const uint2*>(x1_row + k0 + qsub * 8);
                    *reinterpret_cast<uint2*>(dst1) = b0;
                }
            } else {
                dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                if constexpr (TWO_TERM) {
                    dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                }
            }
            if (qsub == 0) {
                sXd0[qr] = d0_row[g_idx];
                if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
            }
            sync_lds();

            float ws_n[1] = {sWs[(brow[0] + l16) * G + sg]};
            wmma_i8_sg_term<MTW, 1, LDW>(sXq0, sWq, sXd0, ws_n, wm_base, brow, sg, l16, hi, acc);
            if constexpr (TWO_TERM) {
                wmma_i8_sg_term<MTW, 1, LDW>(sXq1, sWq, sXd1, ws_n, wm_base, brow, sg, l16, hi, acc);
            }
            sync_lds();
        }
    }

#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = bn + wn * 16 + acc_n(r, lane);
            const int m = bm + wm * MTW * 16 + i * 16 + acc_m(r, lane);
            if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[i][0][r];
        }
}

// S8_K W32 WMMA Prefill GEMM: BN=128, BK=128 (8 waves each load 2 W32 tiles per sb, coalesced 512B!)
template <int BMT, int MTW, int NTW, bool TWO_TERM, bool NT_LOAD = false>
__device__ void gemm_s8k_w32_n128_k128_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BN_W = 128, BK = 128, G = 2, LDW = BK + 8, TILE_BYTES = 2096;
    constexpr int TPR = 256 / BMT;
    constexpr int EPT = 64 / TPR;
    constexpr int NW4 = EPT / 4;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];   // 17,408 B
    __shared__ __attribute__((aligned(16))) float  sWs[BN_W * G];     //  1,024 B
    __shared__ __attribute__((aligned(16))) int8_t sXq0[BMT * 72];
    __shared__ __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (BMT * 72) : 16];
    __shared__ float sXd0[BMT];
    __shared__ float sXd1[TWO_TERM ? BMT : 4];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;

    const int qr = tid / TPR, qsub = tid & (TPR - 1);
    int qrow = bm + qr;
    qrow = (qrow < M) ? qrow : (M - 1);
    const int8_t* x0_row = X_q0 + static_cast<size_t>(qrow) * K;
    const int8_t* x1_row = TWO_TERM ? (X_q1 + static_cast<size_t>(qrow) * K) : nullptr;
    const float*  d0_row = X_d0 + static_cast<size_t>(qrow) * ng_tot;
    const float*  d1_row = TWO_TERM ? (X_d1 + static_cast<size_t>(qrow) * ng_tot) : nullptr;

    constexpr int NW_N = BN_W / (NTW * 16);
    const int wm = wave / NW_N;
    const int wn = wave % NW_N;
    const int wm_base = wm * MTW * 16;
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;

    fv8 acc[MTW][NTW];
#pragma unroll
    for (int m = 0; m < MTW; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][j] = fv8_zero();

    uint4 sv_q01[2], sv_q23[2], sv_q45[2], sv_q67[2];
    uint32_t sv_dp[2][4], sv_sc[2];

    for (int sb = 0; sb < nsb; ++sb) {
        // Load both W32 tiles (16 rows) coalesced 512B across all 32 lanes; lanes 0..15 hold sub=0, 16..31 hold sub=1
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            int rt = (bn >> 3) + wave * 2 + t;
            if (rt >= n_tiles_r) rt = n_tiles_r - 1;
            const uint8_t* tile = W + (static_cast<size_t>(rt) * nsb + sb) * TILE_BYTES;
            const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
            sv_sc[t] = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) sv_dp[t][k] = __shfl(d_pair, k, 32);
            const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
            if constexpr (NT_LOAD) {
                sv_q01[t] = ld_u128_nt(qptr + 0 * 32);
                sv_q23[t] = ld_u128_nt(qptr + 1 * 32);
                sv_q45[t] = ld_u128_nt(qptr + 2 * 32);
                sv_q67[t] = ld_u128_nt(qptr + 3 * 32);
            } else {
                sv_q01[t] = qptr[0 * 32];
                sv_q23[t] = qptr[1 * 32];
                sv_q45[t] = qptr[2 * 32];
                sv_q67[t] = qptr[3 * 32];
            }
        }

        for (int sub = 0; sub < 2; ++sub) {
            if (hi == sub) {
                const int c_off = l16 * 8;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int drow = (wave * 2 + t) * 8;
                    *reinterpret_cast<uint2*>(&sWq[(drow + 0) * LDW + c_off]) = make_uint2(sv_q01[t].x, sv_q01[t].y);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 1) * LDW + c_off]) = make_uint2(sv_q01[t].z, sv_q01[t].w);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 2) * LDW + c_off]) = make_uint2(sv_q23[t].x, sv_q23[t].y);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 3) * LDW + c_off]) = make_uint2(sv_q23[t].z, sv_q23[t].w);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 4) * LDW + c_off]) = make_uint2(sv_q45[t].x, sv_q45[t].y);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 5) * LDW + c_off]) = make_uint2(sv_q45[t].z, sv_q45[t].w);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 6) * LDW + c_off]) = make_uint2(sv_q67[t].x, sv_q67[t].y);
                    *reinterpret_cast<uint2*>(&sWq[(drow + 7) * LDW + c_off]) = make_uint2(sv_q67[t].z, sv_q67[t].w);
                }
            }
            if (lane < 8) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int drow = (wave * 2 + t) * 8;
                    const uint16_t d16 = static_cast<uint16_t>((sv_dp[t][lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
                    const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
                    const int g0 = sub * 2;
                    sWs[(drow + lane) * G + 0] = df * static_cast<float>((sv_sc[t] >> (8 * (g0 + 0))) & 0xFFu);
                    sWs[(drow + lane) * G + 1] = df * static_cast<float>((sv_sc[t] >> (8 * (g0 + 1))) & 0xFFu);
                }
            }

#pragma unroll 1
            for (int sg = 0; sg < 2; ++sg) {
                const int g_idx = (sb << 2) + (sub << 1) + sg;
                const int k0 = g_idx << 6;
                uint32_t* dst0 = reinterpret_cast<uint32_t*>(sXq0 + qr * 72 + qsub * EPT);
                uint32_t* dst1 = TWO_TERM ? reinterpret_cast<uint32_t*>(sXq1 + qr * 72 + qsub * EPT) : nullptr;
                if constexpr (NW4 == 8) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 32 + 16);
                    *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                    *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                    *reinterpret_cast<uint2*>(dst0 + 4) = make_uint2(a1.x, a1.y);
                    *reinterpret_cast<uint2*>(dst0 + 6) = make_uint2(a1.z, a1.w);
                    if constexpr (TWO_TERM) {
                        const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32);
                        const uint4 b1 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 32 + 16);
                        *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                        *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                        *reinterpret_cast<uint2*>(dst1 + 4) = make_uint2(b1.x, b1.y);
                        *reinterpret_cast<uint2*>(dst1 + 6) = make_uint2(b1.z, b1.w);
                    }
                } else if constexpr (NW4 == 4) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 16);
                    *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                    *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                    if constexpr (TWO_TERM) {
                        const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 16);
                        *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                        *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                    }
                } else if constexpr (NW4 == 2) {
                    const uint2 a0 = *reinterpret_cast<const uint2*>(x0_row + k0 + qsub * 8);
                    *reinterpret_cast<uint2*>(dst0) = a0;
                    if constexpr (TWO_TERM) {
                        const uint2 b0 = *reinterpret_cast<const uint2*>(x1_row + k0 + qsub * 8);
                        *reinterpret_cast<uint2*>(dst1) = b0;
                    }
                } else {
                    dst0[0] = *reinterpret_cast<const uint32_t*>(x0_row + k0 + qsub * 4);
                    if constexpr (TWO_TERM) {
                        dst1[0] = *reinterpret_cast<const uint32_t*>(x1_row + k0 + qsub * 4);
                    }
                }
                if (qsub == 0) {
                    sXd0[qr] = d0_row[g_idx];
                    if constexpr (TWO_TERM) sXd1[qr] = d1_row[g_idx];
                }
                sync_lds();

                float ws_n[NTW];
#pragma unroll
                for (int j = 0; j < NTW; ++j) ws_n[j] = sWs[(brow[j] + l16) * G + sg];
                wmma_i8_sg_term<MTW, NTW, LDW>(sXq0, sWq, sXd0, ws_n, wm_base, brow, sg, l16, hi, acc);
                if constexpr (TWO_TERM) {
                    wmma_i8_sg_term<MTW, NTW, LDW>(sXq1, sWq, sXd1, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
                sync_lds();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int n = bn + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int m = bm + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[i][j][r];
            }
}

// Pipelined 1-pass-X S8_K W32 WMMA GEMM: BN=32, BK=256 (all 4 K-groups staged once -> 2 syncs/sb + prefetched sb+1 weights).
template <int BMT, bool TWO_TERM>
__device__ void gemm_s8k_w32_n32_k256_pipe_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BN_W = 32, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    union SharedN32Pipe {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[4 * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (4 * BMT * 72) : 16];
            float sXd0[4 * BMT];
            float sXd1[TWO_TERM ? (4 * BMT) : 4];
        } k;
        float red[BMT == 16 ? (2 * 16 * 16) : 4];
    };
    __shared__ SharedN32Pipe sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;
    if (nsb <= 0) return;

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    const int wn = wave & 1;
    const int wm = (BMT == 32) ? (wave >> 1) : 0;
    const int kw = (BMT == 16) ? (wave >> 1) : 0;
    const int wm_base = wm * 16;
    const int brow[1] = {wn * 16};
    const int drow = wave * 8;
    const int col_off = lane * 8;

    fv8 acc[1][1];
    acc[0][0] = fv8_zero();

    // Prefetch sb = 0
    uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile_base + lane * 4) : 0u;
    uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile_base + 16 + lane * 4) : 0u;
    const uint4* qptr0 = reinterpret_cast<const uint4*>(tile_base + 48 + lane * 16);
    uint4 q01 = qptr0[0 * 32], q23 = qptr0[1 * 32], q45 = qptr0[2 * 32], q67 = qptr0[3 * 32];

    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sh.k.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

        // Stage all 4 K-groups (256 cols) in one pass!
        const int g_base = sb << 2;
        const size_t xk_base = static_cast<size_t>(sb) * 256;
        constexpr int TOTAL_U4 = BMT * 16;  // 256 (BMT=16) or 512 (BMT=32)
        for (int idx = tid; idx < TOTAL_U4; idx += 128) {
            const int g = (BMT == 16) ? (idx >> 6) : (idx >> 7);
            const int qr = (BMT == 16) ? ((idx >> 2) & 15) : ((idx >> 2) & 31);
            const int qsub = idx & 3;
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            const int s_off = (g * BMT + qr) * 72 + qsub * 16;
            const size_t goff = static_cast<size_t>(qrow) * K + xk_base + (g << 6) + (qsub << 4);
            const uint4 a0 = *reinterpret_cast<const uint4*>(X_q0 + goff);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + s_off);
            *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(X_q1 + goff);
                uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + s_off);
                *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
            }
        }
        if (tid < 4 * BMT) {
            const int g = (BMT == 16) ? (tid >> 4) : (tid >> 5);
            const int qr = (BMT == 16) ? (tid & 15) : (tid & 31);
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            sh.k.sXd0[g * BMT + qr] = X_d0[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            if constexpr (TWO_TERM) {
                sh.k.sXd1[g * BMT + qr] = X_d1[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            }
        }
        sync_lds();

        // Issue sb + 1 global weight prefetch while computing sb!
        uint32_t nd_pair = 0u, nsc_row = 0u;
        uint4 nq01 = {}, nq23 = {}, nq45 = {}, nq67 = {};
        if (sb + 1 < nsb) {
            const uint8_t* ntile = tile_base + static_cast<size_t>(sb + 1) * TILE_BYTES;
            nd_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(ntile + lane * 4) : 0u;
            nsc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(ntile + 16 + lane * 4) : 0u;
            const uint4* nqptr = reinterpret_cast<const uint4*>(ntile + 48 + lane * 16);
            nq01 = nqptr[0 * 32]; nq23 = nqptr[1 * 32]; nq45 = nqptr[2 * 32]; nq67 = nqptr[3 * 32];
        }

        if constexpr (BMT == 16) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sg = (sub << 1) + kw;
                const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                const int8_t* x0_sub = sh.k.sXq0 + sg * (16 * 72);
                const float* d0_sub = sh.k.sXd0 + sg * 16;
                wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
                if constexpr (TWO_TERM) {
                    const int8_t* x1_sub = sh.k.sXq1 + sg * (16 * 72);
                    const float* d1_sub = sh.k.sXd1 + sg * 16;
                    wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
                }
            }
        } else {
            if constexpr (TWO_TERM) {
#pragma unroll 1
                for (int sg = 0; sg < 4; ++sg) {
                    const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                    const int8_t* x0_sub = sh.k.sXq0 + sg * (32 * 72);
                    const float* d0_sub = sh.k.sXd0 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                    const int8_t* x1_sub = sh.k.sXq1 + sg * (32 * 72);
                    const float* d1_sub = sh.k.sXd1 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
            } else {
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                    const int8_t* x0_sub = sh.k.sXq0 + sg * (32 * 72);
                    const float* d0_sub = sh.k.sXd0 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
            }
        }
        if (sb + 1 < nsb) {
            d_pair = nd_pair; sc_row = nsc_row;
            q01 = nq01; q23 = nq23; q45 = nq45; q67 = nq67;
            sync_lds();
        }
    }

    if constexpr (BMT == 16) {
        sync_lds();
        if (kw == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = 8 * hi + r;
                const int n = l16;
                sh.red[(wn * 16 + m) * 16 + n] = acc[0][0][r];
            }
        }
        sync_lds();
        if (kw == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ml = 8 * hi + r;
                const int nl = l16;
                const int m = bm + ml;
                const int n = bn + wn * 16 + nl;
                if (m < M && n < N) {
                    Y[static_cast<size_t>(m) * N + n] = acc[0][0][r] + sh.red[(wn * 16 + ml) * 16 + nl];
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = bn + wn * 16 + acc_n(r, lane);
            const int m = bm + wm * 16 + acc_m(r, lane);
            if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[0][0][r];
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_b16n32_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    (void)q1; (void)d1;
    gemm_s8k_w32_n32_k256_pipe_impl<16, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_b16n32_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_pipe_impl<16, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_b32n32_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    (void)q1; (void)d1;
    gemm_s8k_w32_n32_k256_pipe_impl<32, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_b32n32_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_pipe_impl<32, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

// Pipelined 1-pass-X S8_K W32 WMMA GEMM: BN=64, BK=256 (__launch_bounds__(256) = 8 waves x 1 W32 tile/wave).
template <int BMT, bool TWO_TERM>
__device__ void gemm_s8k_w32_n64_k256_pipe_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BN_W = 64, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    union SharedN64Pipe {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[4 * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (4 * BMT * 72) : 16];
            float sXd0[4 * BMT];
            float sXd1[TWO_TERM ? (4 * BMT) : 4];
        } k;
        float red[BMT == 16 ? (4 * 16 * 16) : 4];
    };
    __shared__ SharedN64Pipe sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;
    if (nsb <= 0) return;

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    const int wn = wave & 3;
    const int wm = (BMT == 32) ? (wave >> 2) : 0;
    const int kw = (BMT == 16) ? (wave >> 2) : 0;
    const int wm_base = wm * 16;
    const int brow[1] = {wn * 16};
    const int drow = wave * 8;
    const int col_off = lane * 8;

    fv8 acc[1][1];
    acc[0][0] = fv8_zero();

    uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile_base + lane * 4) : 0u;
    uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile_base + 16 + lane * 4) : 0u;
    const uint4* qptr0 = reinterpret_cast<const uint4*>(tile_base + 48 + lane * 16);
    uint4 q01 = qptr0[0 * 32], q23 = qptr0[1 * 32], q45 = qptr0[2 * 32], q67 = qptr0[3 * 32];

    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sh.k.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

        const int g_base = sb << 2;
        const size_t xk_base = static_cast<size_t>(sb) * 256;
        constexpr int TOTAL_U4 = BMT * 16;
        for (int idx = tid; idx < TOTAL_U4; idx += 256) {
            const int g = (BMT == 16) ? (idx >> 6) : (idx >> 7);
            const int qr = (BMT == 16) ? ((idx >> 2) & 15) : ((idx >> 2) & 31);
            const int qsub = idx & 3;
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            const int s_off = (g * BMT + qr) * 72 + qsub * 16;
            const size_t goff = static_cast<size_t>(qrow) * K + xk_base + (g << 6) + (qsub << 4);
            const uint4 a0 = *reinterpret_cast<const uint4*>(X_q0 + goff);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + s_off);
            *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(X_q1 + goff);
                uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + s_off);
                *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
            }
        }
        if (tid < 4 * BMT) {
            const int g = (BMT == 16) ? (tid >> 4) : (tid >> 5);
            const int qr = (BMT == 16) ? (tid & 15) : (tid & 31);
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            sh.k.sXd0[g * BMT + qr] = X_d0[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            if constexpr (TWO_TERM) {
                sh.k.sXd1[g * BMT + qr] = X_d1[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            }
        }
        sync_lds();

        uint32_t nd_pair = 0u, nsc_row = 0u;
        uint4 nq01 = {}, nq23 = {}, nq45 = {}, nq67 = {};
        if (sb + 1 < nsb) {
            const uint8_t* ntile = tile_base + static_cast<size_t>(sb + 1) * TILE_BYTES;
            nd_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(ntile + lane * 4) : 0u;
            nsc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(ntile + 16 + lane * 4) : 0u;
            const uint4* nqptr = reinterpret_cast<const uint4*>(ntile + 48 + lane * 16);
            nq01 = nqptr[0 * 32]; nq23 = nqptr[1 * 32]; nq45 = nqptr[2 * 32]; nq67 = nqptr[3 * 32];
        }

        if constexpr (BMT == 16) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sg = (sub << 1) + kw;
                const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                const int8_t* x0_sub = sh.k.sXq0 + sg * (16 * 72);
                const float* d0_sub = sh.k.sXd0 + sg * 16;
                wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
                if constexpr (TWO_TERM) {
                    const int8_t* x1_sub = sh.k.sXq1 + sg * (16 * 72);
                    const float* d1_sub = sh.k.sXd1 + sg * 16;
                    wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
                }
            }
        } else {
            if constexpr (TWO_TERM) {
#pragma unroll 1
                for (int sg = 0; sg < 4; ++sg) {
                    const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                    const int8_t* x0_sub = sh.k.sXq0 + sg * (32 * 72);
                    const float* d0_sub = sh.k.sXd0 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                    const int8_t* x1_sub = sh.k.sXq1 + sg * (32 * 72);
                    const float* d1_sub = sh.k.sXd1 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
            } else {
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                    const int8_t* x0_sub = sh.k.sXq0 + sg * (32 * 72);
                    const float* d0_sub = sh.k.sXd0 + sg * 32;
                    wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
            }
        }
        if (sb + 1 < nsb) {
            d_pair = nd_pair; sc_row = nsc_row;
            q01 = nq01; q23 = nq23; q45 = nq45; q67 = nq67;
            sync_lds();
        }
    }

    if constexpr (BMT == 16) {
        sync_lds();
        if (kw == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = 8 * hi + r;
                sh.red[(wn * 16 + m) * 16 + l16] = acc[0][0][r];
            }
        }
        sync_lds();
        if (kw == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ml = 8 * hi + r;
                const int m = bm + ml;
                const int n = bn + wn * 16 + l16;
                if (m < M && n < N) {
                    Y[static_cast<size_t>(m) * N + n] = acc[0][0][r] + sh.red[(wn * 16 + ml) * 16 + l16];
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = bn + wn * 16 + acc_n(r, lane);
            const int m = bm + wm * 16 + acc_m(r, lane);
            if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[0][0][r];
        }
    }
}

// Pipelined 1-pass-X S8_K W32 WMMA (BN=64, BMT=16, BK=256, 8 waves) + clamped_relu2 + optional FWHT64 + Q8_G64.
template <bool TWO_TERM>
__device__ void gemm_s8k_w32_n64_k256_pipe_relu2_fwht_q8_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    int8_t* __restrict__ y_q0, int8_t* __restrict__ y_q1,
    float* __restrict__ y_d0, float* __restrict__ y_d1,
    float* __restrict__ y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_term_out) {
    constexpr int BMT = 16, BN_W = 64, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    union SharedN64PipeEpi {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[4 * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (4 * BMT * 72) : 16];
            float sXd0[4 * BMT];
            float sXd1[TWO_TERM ? (4 * BMT) : 4];
        } k;
        struct {
            float red[4 * 16 * 16];
            float act[16 * 64];
        } e;
    };
    __shared__ SharedN64PipeEpi sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W;
    const int bm = static_cast<int>(blockIdx.y) * BMT;
    const int mc = (M - bm < BMT) ? (M - bm) : BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;
    if (nsb <= 0 || mc <= 0) return;

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    const int wn = wave & 3;
    const int kw = wave >> 2;
    const int brow[1] = {wn * 16};
    const int drow = wave * 8;
    const int col_off = lane * 8;

    fv8 acc[1][1];
    acc[0][0] = fv8_zero();

    uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile_base + lane * 4) : 0u;
    uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile_base + 16 + lane * 4) : 0u;
    const uint4* qptr0 = reinterpret_cast<const uint4*>(tile_base + 48 + lane * 16);
    uint4 q01 = qptr0[0 * 32], q23 = qptr0[1 * 32], q45 = qptr0[2 * 32], q67 = qptr0[3 * 32];

    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sh.k.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

        const int g_base = sb << 2;
        const size_t xk_base = static_cast<size_t>(sb) * 256;
        constexpr int TOTAL_U4 = BMT * 16;
        for (int idx = tid; idx < TOTAL_U4; idx += 256) {
            const int g = idx >> 6;
            const int qr = (idx >> 2) & 15;
            const int qsub = idx & 3;
            const int qrow = bm + ((qr < mc) ? qr : (mc - 1));
            const int s_off = (g * BMT + qr) * 72 + qsub * 16;
            const size_t goff = static_cast<size_t>(qrow) * K + xk_base + (g << 6) + (qsub << 4);
            const uint4 a0 = *reinterpret_cast<const uint4*>(X_q0 + goff);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + s_off);
            *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(X_q1 + goff);
                uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + s_off);
                *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
            }
        }
        if (tid < 4 * BMT) {
            const int g = tid >> 4;
            const int qr = tid & 15;
            const int qrow = bm + ((qr < mc) ? qr : (mc - 1));
            sh.k.sXd0[g * BMT + qr] = X_d0[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            if constexpr (TWO_TERM) {
                sh.k.sXd1[g * BMT + qr] = X_d1[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            }
        }
        sync_lds();

        uint32_t nd_pair = 0u, nsc_row = 0u;
        uint4 nq01 = {}, nq23 = {}, nq45 = {}, nq67 = {};
        if (sb + 1 < nsb) {
            const uint8_t* ntile = tile_base + static_cast<size_t>(sb + 1) * TILE_BYTES;
            nd_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(ntile + lane * 4) : 0u;
            nsc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(ntile + 16 + lane * 4) : 0u;
            const uint4* nqptr = reinterpret_cast<const uint4*>(ntile + 48 + lane * 16);
            nq01 = nqptr[0 * 32]; nq23 = nqptr[1 * 32]; nq45 = nqptr[2 * 32]; nq67 = nqptr[3 * 32];
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sg = (sub << 1) + kw;
            const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
            const int8_t* x0_sub = sh.k.sXq0 + sg * (16 * 72);
            const float* d0_sub = sh.k.sXd0 + sg * 16;
            wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
            if constexpr (TWO_TERM) {
                const int8_t* x1_sub = sh.k.sXq1 + sg * (16 * 72);
                const float* d1_sub = sh.k.sXd1 + sg * 16;
                wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
            }
        }
        if (sb + 1 < nsb) {
            d_pair = nd_pair; sc_row = nsc_row;
            q01 = nq01; q23 = nq23; q45 = nq45; q67 = nq67;
            sync_lds();
        }
    }

    sync_lds();
    if (kw == 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = 8 * hi + r;
            sh.e.red[(wn * 16 + m) * 16 + l16] = acc[0][0][r];
        }
    }
    sync_lds();
    if (kw == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ml = 8 * hi + r;
            const int n = bn + wn * 16 + l16;
            if (ml < mc && n < N) {
                const float act = d_clamped_relu2(acc[0][0][r] + sh.e.red[(wn * 16 + ml) * 16 + l16], clamp_scale);
                sh.e.act[ml * 64 + wn * 16 + l16] = act;
                if (y_f32) y_f32[static_cast<size_t>(bm + ml) * N + n] = act;
            }
        }
    }
    sync_lds();
    const int ng_out = N >> 6;
    const int g_out = static_cast<int>(blockIdx.x);
    if (g_out < ng_out) {
        for (int rm = wave; rm < mc; rm += 8) {
            float u0 = sh.e.act[rm * 64 + lane];
            float u1 = sh.e.act[rm * 64 + lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(bm + rm) * N + static_cast<size_t>(g_out) * 64;
            const size_t dbase = static_cast<size_t>(bm + rm) * ng_out + g_out;
            if (two_term_out) {
                wave32_quant_q8_g64<true>(u0, u1, lane, y_q0 + qbase, y_q1 + qbase, y_d0 + dbase, y_d1 + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, y_q0 + qbase, nullptr, y_d0 + dbase, nullptr);
            }
        }
    }
}

// Pipelined 1-pass-X S8_K W32 WMMA GEMM: BN=16, BK=256 (__launch_bounds__(64) = 2 waves x 1 W32 tile/wave, K-split x2).
template <bool TWO_TERM>
__device__ void gemm_s8k_w32_n16_k256_pipe_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BMT = 16, BN_W = 16, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    union SharedN16Pipe {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[4 * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (4 * BMT * 72) : 16];
            float sXd0[4 * BMT];
            float sXd1[TWO_TERM ? (4 * BMT) : 4];
        } k;
        float red[16 * 16];
    };
    __shared__ SharedN16Pipe sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;
    if (nsb <= 0) return;

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    const int brow[1] = {0};
    const int drow = wave * 8;
    const int col_off = lane * 8;

    fv8 acc[1][1];
    acc[0][0] = fv8_zero();

    uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile_base + lane * 4) : 0u;
    uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile_base + 16 + lane * 4) : 0u;
    const uint4* qptr0 = reinterpret_cast<const uint4*>(tile_base + 48 + lane * 16);
    uint4 q01 = qptr0[0 * 32], q23 = qptr0[1 * 32], q45 = qptr0[2 * 32], q67 = qptr0[3 * 32];

    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sh.k.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

        const int g_base = sb << 2;
        const size_t xk_base = static_cast<size_t>(sb) * 256;
        constexpr int TOTAL_U4 = BMT * 16;
        for (int idx = tid; idx < TOTAL_U4; idx += 64) {
            const int g = idx >> 6;
            const int qr = (idx >> 2) & 15;
            const int qsub = idx & 3;
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            const int s_off = (g * BMT + qr) * 72 + qsub * 16;
            const size_t goff = static_cast<size_t>(qrow) * K + xk_base + (g << 6) + (qsub << 4);
            const uint4 a0 = *reinterpret_cast<const uint4*>(X_q0 + goff);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + s_off);
            *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
            *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
            if constexpr (TWO_TERM) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(X_q1 + goff);
                uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + s_off);
                *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
            }
        }
        {
            const int g = tid >> 4;
            const int qr = tid & 15;
            const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
            sh.k.sXd0[g * BMT + qr] = X_d0[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            if constexpr (TWO_TERM) {
                sh.k.sXd1[g * BMT + qr] = X_d1[static_cast<size_t>(qrow) * ng_tot + g_base + g];
            }
        }
        sync_lds();

        uint32_t nd_pair = 0u, nsc_row = 0u;
        uint4 nq01 = {}, nq23 = {}, nq45 = {}, nq67 = {};
        if (sb + 1 < nsb) {
            const uint8_t* ntile = tile_base + static_cast<size_t>(sb + 1) * TILE_BYTES;
            nd_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(ntile + lane * 4) : 0u;
            nsc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(ntile + 16 + lane * 4) : 0u;
            const uint4* nqptr = reinterpret_cast<const uint4*>(ntile + 48 + lane * 16);
            nq01 = nqptr[0 * 32]; nq23 = nqptr[1 * 32]; nq45 = nqptr[2 * 32]; nq67 = nqptr[3 * 32];
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sg = (sub << 1) + wave;
            const float ws_n[1] = {sh.k.sWs[l16 * G + sg]};
            const int8_t* x0_sub = sh.k.sXq0 + sg * (16 * 72);
            const float* d0_sub = sh.k.sXd0 + sg * 16;
            wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
            if constexpr (TWO_TERM) {
                const int8_t* x1_sub = sh.k.sXq1 + sg * (16 * 72);
                const float* d1_sub = sh.k.sXd1 + sg * 16;
                wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
            }
        }
        if (sb + 1 < nsb) {
            d_pair = nd_pair; sc_row = nsc_row;
            q01 = nq01; q23 = nq23; q45 = nq45; q67 = nq67;
            sync_lds();
        }
    }

    sync_lds();
    if (wave == 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = 8 * hi + r;
            sh.red[m * 16 + l16] = acc[0][0][r];
        }
    }
    sync_lds();
    if (wave == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ml = 8 * hi + r;
            const int m = bm + ml;
            const int n = bn + l16;
            if (m < M && n < N) {
                Y[static_cast<size_t>(m) * N + n] = acc[0][0][r] + sh.red[ml * 16 + l16];
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b16n64_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    (void)q1; (void)d1;
    gemm_s8k_w32_n64_k256_pipe_impl<16, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b16n64_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_pipe_impl<16, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b32n64_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    (void)q1; (void)d1;
    gemm_s8k_w32_n64_k256_pipe_impl<32, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b32n64_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_pipe_impl<32, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(64) k_wmma_w32_1t_s8_k_b16n16_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    (void)q1; (void)d1;
    gemm_s8k_w32_n16_k256_pipe_impl<false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(64) k_wmma_w32_2t_s8_k_b16n16_pipe(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n16_k256_pipe_impl<true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

// High-Occupancy S8_K W32 WMMA Prefill GEMM: BN=32, BK=256 (__launch_bounds__(128) = 4 waves, 1 W32 tile/wave!)
template <int BMT, bool TWO_TERM>
__device__ void gemm_s8k_w32_n32_k256_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    constexpr int BN_W = 32, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    constexpr int X_PLANES = (BMT == 16) ? 2 : 1;
    constexpr int X_SG = (BMT == 16) ? 2 : 1;
    union SharedN32 {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[X_PLANES * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (X_PLANES * BMT * 72) : 16];
            float sXd0[BMT * X_SG];
            float sXd1[TWO_TERM ? (BMT * X_SG) : 4];
        } k;
        float red[BMT == 16 ? (2 * 16 * 16) : 4];
    };
    __shared__ SharedN32 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * BMT;
    const int nsb = K >> 8, ng_tot = K >> 6;
    const int n_tiles_r = N >> 3;

    int rt = (bn >> 3) + wave;
    if (rt >= n_tiles_r) rt = n_tiles_r - 1;
    const uint8_t* tile_base = W + static_cast<size_t>(rt) * nsb * TILE_BYTES;

    const int wn = wave & 1;
    const int wm = (BMT == 32) ? (wave >> 1) : 0;
    const int kw = (BMT == 16) ? (wave >> 1) : 0;
    const int wm_base = wm * 16;
    const int brow[1] = {wn * 16};

    fv8 acc[1][1];
    acc[0][0] = fv8_zero();

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* tile = tile_base + static_cast<size_t>(sb) * TILE_BYTES;
        const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
        const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

        const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
        const uint4 q01 = qptr[0 * 32];
        const uint4 q23 = qptr[1 * 32];
        const uint4 q45 = qptr[2 * 32];
        const uint4 q67 = qptr[3 * 32];

        const int drow = wave * 8;
        const int col_off = lane * 8;
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
        *reinterpret_cast<uint2*>(&sh.k.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
        if (lane < 8) {
            const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
            const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                sh.k.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
            }
        }

        if constexpr (BMT == 16) {
            const int qr = tid >> 3;      // 0..15
            const int qsub = tid & 7;     // 0..7
            int qrow = bm + qr;
            qrow = (qrow < M) ? qrow : (M - 1);
            const int8_t* x0_row = X_q0 + static_cast<size_t>(qrow) * K;
            const int8_t* x1_row = TWO_TERM ? (X_q1 + static_cast<size_t>(qrow) * K) : nullptr;
            const float*  d0_row = X_d0 + static_cast<size_t>(qrow) * ng_tot;
            const float*  d1_row = TWO_TERM ? (X_d1 + static_cast<size_t>(qrow) * ng_tot) : nullptr;

#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int g_base = (sb << 2) + (sub << 1);
                const int k0 = g_base << 6;
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 16);
                const int s_off = ((qsub >> 2) * 16 + qr) * 72 + (qsub & 3) * 16;
                uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + s_off);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 16);
                    uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + s_off);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                }
                if (qsub < 2) {
                    sh.k.sXd0[qsub * 16 + qr] = d0_row[g_base + qsub];
                    if constexpr (TWO_TERM) sh.k.sXd1[qsub * 16 + qr] = d1_row[g_base + qsub];
                }
                sync_lds();

                const int sg = (sub << 1) + kw;
                const float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                const int8_t* x0_sub = sh.k.sXq0 + kw * (16 * 72);
                const float* d0_sub = sh.k.sXd0 + kw * 16;
                wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.k.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
                if constexpr (TWO_TERM) {
                    const int8_t* x1_sub = sh.k.sXq1 + kw * (16 * 72);
                    const float* d1_sub = sh.k.sXd1 + kw * 16;
                    wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.k.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
                }
                sync_lds();
            }
        } else {
            const int qr = tid >> 2;      // 0..31
            const int qsub = tid & 3;     // 0..3
            int qrow = bm + qr;
            qrow = (qrow < M) ? qrow : (M - 1);
            const int8_t* x0_row = X_q0 + static_cast<size_t>(qrow) * K;
            const int8_t* x1_row = TWO_TERM ? (X_q1 + static_cast<size_t>(qrow) * K) : nullptr;
            const float*  d0_row = X_d0 + static_cast<size_t>(qrow) * ng_tot;
            const float*  d1_row = TWO_TERM ? (X_d1 + static_cast<size_t>(qrow) * ng_tot) : nullptr;

#pragma unroll 1
            for (int sg = 0; sg < 4; ++sg) {
                const int g_idx = (sb << 2) + sg;
                const int k0 = g_idx << 6;
                const uint4 a0 = *reinterpret_cast<const uint4*>(x0_row + k0 + qsub * 16);
                uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.k.sXq0 + qr * 72 + qsub * 16);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(x1_row + k0 + qsub * 16);
                    uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.k.sXq1 + qr * 72 + qsub * 16);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                }
                if (qsub == 0) {
                    sh.k.sXd0[qr] = d0_row[g_idx];
                    if constexpr (TWO_TERM) sh.k.sXd1[qr] = d1_row[g_idx];
                }
                sync_lds();

                float ws_n[1] = {sh.k.sWs[(brow[0] + l16) * G + sg]};
                wmma_i8_sg_term<1, 1, LDW>(sh.k.sXq0, sh.k.sWq, sh.k.sXd0, ws_n, wm_base, brow, sg, l16, hi, acc);
                if constexpr (TWO_TERM) {
                    wmma_i8_sg_term<1, 1, LDW>(sh.k.sXq1, sh.k.sWq, sh.k.sXd1, ws_n, wm_base, brow, sg, l16, hi, acc);
                }
                sync_lds();
            }
        }
    }

    if constexpr (BMT == 16) {
        if (kw == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = 8 * hi + r;
                const int n = l16;
                sh.red[(wn * 16 + m) * 16 + n] = acc[0][0][r];
            }
        }
        sync_lds();
        if (kw == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ml = 8 * hi + r;
                const int nl = l16;
                const int m = bm + ml;
                const int n = bn + wn * 16 + nl;
                if (m < M && n < N) {
                    Y[static_cast<size_t>(m) * N + n] = acc[0][0][r] + sh.red[(wn * 16 + ml) * 16 + nl];
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = bn + wn * 16 + acc_n(r, lane);
            const int m = bm + wm * 16 + acc_m(r, lane);
            if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[0][0][r];
        }
    }
}

extern "C" {

#define DEF_S8K_W32_GEMV_ALL(SFX, MT, KW, NT_L) \
__global__ void __launch_bounds__(256) k_lin_w32_1t_s8_k_##SFX(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_s8k_w32_sdot4_impl<MT, KW, false, NT_L>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_lin_w32_2t_s8_k_##SFX(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    linear_s8k_w32_sdot4_impl<MT, KW, true, NT_L>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M); \
}

DEF_S8K_W32_GEMV_ALL(m1, 1, 1, false)
DEF_S8K_W32_GEMV_ALL(m2, 2, 1, false)
DEF_S8K_W32_GEMV_ALL(m4, 4, 1, false)
DEF_S8K_W32_GEMV_ALL(m5, 5, 1, false)
DEF_S8K_W32_GEMV_ALL(m6, 6, 1, false)
DEF_S8K_W32_GEMV_ALL(m8, 8, 1, false)
DEF_S8K_W32_GEMV_ALL(m1_nt, 1, 1, true)
DEF_S8K_W32_GEMV_ALL(m2_nt, 2, 1, true)
DEF_S8K_W32_GEMV_ALL(m4_nt, 4, 1, true)
DEF_S8K_W32_GEMV_ALL(m5_nt, 5, 1, true)
DEF_S8K_W32_GEMV_ALL(m6_nt, 6, 1, true)
DEF_S8K_W32_GEMV_ALL(m8_nt, 8, 1, true)
DEF_S8K_W32_GEMV_ALL(kw2_m1, 1, 2, false)
DEF_S8K_W32_GEMV_ALL(kw2_m2, 2, 2, false)
DEF_S8K_W32_GEMV_ALL(kw2_m4, 4, 2, false)
DEF_S8K_W32_GEMV_ALL(kw2_m6, 6, 2, false)
DEF_S8K_W32_GEMV_ALL(kw2_m8, 8, 2, false)
DEF_S8K_W32_GEMV_ALL(kw4_m1, 1, 4, false)
DEF_S8K_W32_GEMV_ALL(kw4_m2, 2, 4, false)
DEF_S8K_W32_GEMV_ALL(kw4_m4, 4, 4, false)
DEF_S8K_W32_GEMV_ALL(kw4_m6, 6, 4, false)
DEF_S8K_W32_GEMV_ALL(kw4_m8, 8, 4, false)
#undef DEF_S8K_W32_GEMV_ALL

__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m1(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<1, false, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<2, false, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m4(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<4, false, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m6(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<6, false, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m8(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<8, false, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m1(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<1, true, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m2(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<2, true, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m4(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<4, true, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m6(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<6, true, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m8(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<8, true, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m1_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<1, false, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_1t_s8_k_m8_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<8, false, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m1_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<1, true, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_lin_w32_hiocc_2t_s8_k_m8_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    linear_s8k_w32_hiocc_impl<8, true, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}

__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_b16n32(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_impl<16, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_b16n32(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_impl<16, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_b32n32(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_impl<32, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_b32n32(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n32_k256_impl<32, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}

__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b32n64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_impl<32, 1, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b32n64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_impl<32, 1, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b64n64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_impl<64, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b64n64(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n64_k256_impl<64, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b16n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<16, 1, 1, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b16n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<16, 1, 1, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b32n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<32, 2, 1, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b32n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<32, 2, 1, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b64n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<64, 2, 2, false>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b64n128(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<64, 2, 2, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b16n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<16, 1, 1, false, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b16n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<16, 1, 1, true, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b32n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<32, 2, 1, false, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b32n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<32, 2, 1, true, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_1t_s8_k_b64n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<64, 2, 2, false, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), nullptr, reinterpret_cast<const float*>(d0), nullptr, reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_wmma_w32_2t_s8_k_b64n128_nt(uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_n128_k128_impl<64, 2, 2, true, true>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

template <bool TWO_TERM>
__device__ void gemm_s8k_w32_ver_b16n64_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    __shared__ __align__(16) int8_t sXq0[16 * 264];
    __shared__ __align__(16) float  sXd0[16][4];
    __shared__ __align__(16) int8_t sXq1[TWO_TERM ? (16 * 264) : 16];
    __shared__ __align__(16) float  sXd1[TWO_TERM ? 16 : 1][4];
    __shared__ __align__(16) int8_t sWq[4][16 * 72];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    constexpr int SB_B = 262;
    constexpr int TILE_B = 8 * SB_B;
    const int max_rt = (N - 1) >> 3;
    const int rt0 = min((n0 >> 3) + wave * 2, max_rt);
    const int rt1 = min(rt0 + 1, max_rt);
    const int rloc = l16 & 7;
    const int lane_g = lane >> 3;
    const int lane_lg = lane & 7;
    const int wrow = n0 + wave * 16 + l16;
    int8_t* __restrict__ sWq_w = sWq[wave];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t xk_off = static_cast<size_t>(sb) * 256;
        for (int idx = tid; idx < 256; idx += 128) {
            const int qr = idx >> 4;
            const int qsub = idx & 15;
            const int rm = m0 + qr;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) {
                b0 = *reinterpret_cast<const uint4*>(X_q0 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
            }
            uint2* d0_s = reinterpret_cast<uint2*>(sXq0 + qr * 264 + qsub * 16);
            d0_s[0] = make_uint2(b0.x, b0.y);
            d0_s[1] = make_uint2(b0.z, b0.w);
            if constexpr (TWO_TERM) {
                uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
                if (rm < M) {
                    b1 = *reinterpret_cast<const uint4*>(X_q1 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
                }
                uint2* d1_s = reinterpret_cast<uint2*>(sXq1 + qr * 264 + qsub * 16);
                d1_s[0] = make_uint2(b1.x, b1.y);
                d1_s[1] = make_uint2(b1.z, b1.w);
            }
        }
        if (tid < 16) {
            const int rm = m0 + tid;
            if (rm < M) {
                *reinterpret_cast<float4*>(&sXd0[tid][0]) =
                    *reinterpret_cast<const float4*>(X_d0 + static_cast<size_t>(rm) * ng_tot + sb * 4);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<float4*>(&sXd1[tid][0]) =
                        *reinterpret_cast<const float4*>(X_d1 + static_cast<size_t>(rm) * ng_tot + sb * 4);
                }
            } else {
                *reinterpret_cast<float4*>(&sXd0[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<float4*>(&sXd1[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        }
        // Contiguous 512B wave-coalesced loads covering all 4 groups (g=0..3) and all 16 rows
        const uint8_t* t0 = W + (static_cast<size_t>(rt0) * nsb + sb) * TILE_B;
        const uint8_t* t1 = W + (static_cast<size_t>(rt1) * nsb + sb) * TILE_B;
        uint4 v0[4], v1[4];
#pragma unroll
        for (int rp = 0; rp < 4; ++rp) {
            v0[rp] = *reinterpret_cast<const uint4*>(t0 + 48 + rp * 512 + lane * 16);
            v1[rp] = *reinterpret_cast<const uint4*>(t1 + 48 + rp * 512 + lane * 16);
        }
        const uint8_t* row_t = (l16 < 8) ? t0 : t1;
        const float Dh = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(row_t + rloc * 2));
        const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(row_t + 16 + rloc * 4);
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float ws = Dh * (static_cast<float>((sc4 >> (8 * g)) & 0xFFu) * (1.0f / 255.0f));
#if defined(__gfx1200__) || defined(__gfx1201__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
            if (lane_g == g) {
                const int col8 = lane_lg * 8;
#pragma unroll
                for (int rp = 0; rp < 4; ++rp) {
                    *reinterpret_cast<uint2*>(sWq_w + (2 * rp + 0) * 72 + col8) = make_uint2(v0[rp].x, v0[rp].y);
                    *reinterpret_cast<uint2*>(sWq_w + (2 * rp + 1) * 72 + col8) = make_uint2(v0[rp].z, v0[rp].w);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * rp + 0) * 72 + col8) = make_uint2(v1[rp].x, v1[rp].y);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * rp + 1) * 72 + col8) = make_uint2(v1[rp].z, v1[rp].w);
                }
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif

            iv8 iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            iv8 iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const iv2 b = ld_iv2(&sWq_w[l16 * 72 + kk * 16], hi);
                const iv2 a0 = ld_iv2(&sXq0[l16 * 264 + g * 64 + kk * 16], hi);
                iacc0 = wmma_i8(a0, b, iacc0);
                if constexpr (TWO_TERM) {
                    const iv2 a1 = ld_iv2(&sXq1[l16 * 264 + g * 64 + kk * 16], hi);
                    iacc1 = wmma_i8(a1, b, iacc1);
                }
            }

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = 8 * hi + r;
                acc[r] += static_cast<float>(iacc0[r]) * (sXd0[m][g] * ws);
                if constexpr (TWO_TERM) {
                    acc[r] += static_cast<float>(iacc1[r]) * (sXd1[m][g] * ws);
                }
            }
        }
        if (sb + 1 < nsb) __syncthreads();
    }

    if (wrow < N) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rm = m0 + 8 * hi + r;
            if (rm < M) Y[static_cast<size_t>(rm) * N + wrow] = acc[r];
        }
    }
}

template <bool TWO_TERM>
__device__ void gemm_s8k_w32_ver_b32n64_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M) {
    __shared__ __align__(16) int8_t sXq0[32 * 264];
    __shared__ __align__(16) float  sXd0[32][4];
    __shared__ __align__(16) int8_t sXq1[TWO_TERM ? (32 * 264) : 16];
    __shared__ __align__(16) float  sXd1[TWO_TERM ? 32 : 1][4];
    __shared__ __align__(16) int8_t sWq[4][16 * 72];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 32;
    if (n0 >= N || m0 >= M) return;

    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    constexpr int SB_B = 262;
    constexpr int TILE_B = 8 * SB_B;
    const int max_rt = (N - 1) >> 3;
    const int rt0 = min((n0 >> 3) + wave * 2, max_rt);
    const int rt1 = min(rt0 + 1, max_rt);
    const int rloc = l16 & 7;
    const int lane_g = lane >> 3;
    const int lane_lg = lane & 7;
    const int wrow = n0 + wave * 16 + l16;
    int8_t* __restrict__ sWq_w = sWq[wave];

    float acc[2][8] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
    };

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t xk_off = static_cast<size_t>(sb) * 256;
        for (int idx = tid; idx < 512; idx += 128) {
            const int qr = idx >> 4;
            const int qsub = idx & 15;
            const int rm = m0 + qr;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) {
                b0 = *reinterpret_cast<const uint4*>(X_q0 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
            }
            uint2* d0_s = reinterpret_cast<uint2*>(sXq0 + qr * 264 + qsub * 16);
            d0_s[0] = make_uint2(b0.x, b0.y);
            d0_s[1] = make_uint2(b0.z, b0.w);
            if constexpr (TWO_TERM) {
                uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
                if (rm < M) {
                    b1 = *reinterpret_cast<const uint4*>(X_q1 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
                }
                uint2* d1_s = reinterpret_cast<uint2*>(sXq1 + qr * 264 + qsub * 16);
                d1_s[0] = make_uint2(b1.x, b1.y);
                d1_s[1] = make_uint2(b1.z, b1.w);
            }
        }
        if (tid < 32) {
            const int rm = m0 + tid;
            if (rm < M) {
                *reinterpret_cast<float4*>(&sXd0[tid][0]) =
                    *reinterpret_cast<const float4*>(X_d0 + static_cast<size_t>(rm) * ng_tot + sb * 4);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<float4*>(&sXd1[tid][0]) =
                        *reinterpret_cast<const float4*>(X_d1 + static_cast<size_t>(rm) * ng_tot + sb * 4);
                }
            } else {
                *reinterpret_cast<float4*>(&sXd0[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
                if constexpr (TWO_TERM) {
                    *reinterpret_cast<float4*>(&sXd1[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        }
        const uint8_t* t0 = W + (static_cast<size_t>(rt0) * nsb + sb) * TILE_B;
        const uint8_t* t1 = W + (static_cast<size_t>(rt1) * nsb + sb) * TILE_B;
        uint4 v0[4], v1[4];
#pragma unroll
        for (int rp = 0; rp < 4; ++rp) {
            v0[rp] = *reinterpret_cast<const uint4*>(t0 + 48 + rp * 512 + lane * 16);
            v1[rp] = *reinterpret_cast<const uint4*>(t1 + 48 + rp * 512 + lane * 16);
        }
        const uint8_t* row_t = (l16 < 8) ? t0 : t1;
        const float Dh = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(row_t + rloc * 2));
        const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(row_t + 16 + rloc * 4);
        __syncthreads();

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const float ws = Dh * (static_cast<float>((sc4 >> (8 * g)) & 0xFFu) * (1.0f / 255.0f));
#if defined(__gfx1200__) || defined(__gfx1201__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
            if (lane_g == g) {
                const int col8 = lane_lg * 8;
#pragma unroll
                for (int rp = 0; rp < 4; ++rp) {
                    *reinterpret_cast<uint2*>(sWq_w + (2 * rp + 0) * 72 + col8) = make_uint2(v0[rp].x, v0[rp].y);
                    *reinterpret_cast<uint2*>(sWq_w + (2 * rp + 1) * 72 + col8) = make_uint2(v0[rp].z, v0[rp].w);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * rp + 0) * 72 + col8) = make_uint2(v1[rp].x, v1[rp].y);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * rp + 1) * 72 + col8) = make_uint2(v1[rp].z, v1[rp].w);
                }
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int row_x = mt * 16 + l16;
                {
                    iv8 iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const iv2 b = ld_iv2(&sWq_w[l16 * 72 + kk * 16], hi);
                        const iv2 a0 = ld_iv2(&sXq0[row_x * 264 + g * 64 + kk * 16], hi);
                        iacc0 = wmma_i8(a0, b, iacc0);
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m = mt * 16 + 8 * hi + r;
                        acc[mt][r] += static_cast<float>(iacc0[r]) * (sXd0[m][g] * ws);
                    }
                }
                if constexpr (TWO_TERM) {
                    iv8 iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const iv2 b = ld_iv2(&sWq_w[l16 * 72 + kk * 16], hi);
                        const iv2 a1 = ld_iv2(&sXq1[row_x * 264 + g * 64 + kk * 16], hi);
                        iacc1 = wmma_i8(a1, b, iacc1);
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m = mt * 16 + 8 * hi + r;
                        acc[mt][r] += static_cast<float>(iacc1[r]) * (sXd1[m][g] * ws);
                    }
                }
            }
        }
        if (sb + 1 < nsb) __syncthreads();
    }

    if (wrow < N) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rm = m0 + mt * 16 + 8 * hi + r;
                if (rm < M) Y[static_cast<size_t>(rm) * N + wrow] = acc[mt][r];
            }
        }
    }
}

// Zero-sWq-LDS (shfl) or wave-private-LDS (zero s_barrier) S8_K_W32 WMMA GEMM.
// Each Wave32 owns 16 output rows (2 adjacent 8-row W32 tiles).
template <int BMT, int NW, int NSB_C, bool TWO_TERM, bool USE_LDS_WQ, bool FUSED_RELU_FWHT_Q8>
__device__ void gemm_s8k_w32_xpose_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ Y, int32_t M,
    int8_t* __restrict__ y_q0 = nullptr, int8_t* __restrict__ y_q1 = nullptr,
    float* __restrict__ y_d0 = nullptr, float* __restrict__ y_d1 = nullptr,
    float clamp_scale = 0.0f, int32_t do_fwht = 0, int32_t two_term_out = 0) {
    static_assert(BMT == 16 || BMT == 32, "BMT must be 16 or 32");
    static_assert(NW == 4 || NW == 8, "NW must be 4 or 8");
    constexpr int N_MT = BMT / 16;
    constexpr int BN_W = NW * 16;
    constexpr int TB = NW * 32;
    constexpr int KC = NSB_C * 256;
    constexpr int NG_C = NSB_C * 4;
    constexpr int LDX = KC + 8;
    constexpr int SB_B = 262;
    constexpr int TILE_B = 8 * SB_B;

    __shared__ __align__(16) int8_t sXq0[BMT * LDX];
    __shared__ __align__(16) float  sXd0[BMT][NG_C];
    __shared__ __align__(16) int8_t sXq1[TWO_TERM ? (BMT * LDX) : 16];
    __shared__ __align__(16) float  sXd1[TWO_TERM ? BMT : 1][TWO_TERM ? NG_C : 1];
    __shared__ __align__(16) int8_t sWq[USE_LDS_WQ ? NW : 1][USE_LDS_WQ ? (16 * 72) : 16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int pair_r = lane >> 3;
    const int u8_l = lane & 7;
    const int n0 = static_cast<int>(blockIdx.x) * BN_W;
    const int m0 = FUSED_RELU_FWHT_Q8 ? 0 : (static_cast<int>(blockIdx.y) * BMT);
    if (n0 >= N || m0 >= M) return;

    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    const int max_rt = (N - 1) >> 3;
    const int rt0 = min((n0 >> 3) + wave * 2, max_rt);
    const int rt1 = min(rt0 + 1, max_rt);
    const int rloc = l16 & 7;
    const int wrow = n0 + wave * 16 + l16;
    int8_t* __restrict__ sWq_w = USE_LDS_WQ ? sWq[wave] : nullptr;

    float acc[N_MT][8];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[mt][r] = 0.0f;
    }

    const int target_pair = (l16 & 7) >> 1;
    const int target_odd = l16 & 1;
    const int in_t1 = (l16 >> 3) & 1;

    for (int sb0 = 0; sb0 < nsb; sb0 += NSB_C) {
        const int nsbc = min(NSB_C, nsb - sb0);
        const int kc = nsbc * 256;
        const int n16 = kc >> 4;
        const int ng_l = nsbc * 4;
        const size_t xk_off = static_cast<size_t>(sb0) * 256;
        const int total_u4 = BMT * n16;
        for (int idx = tid; idx < total_u4; idx += TB) {
            const int qr = idx / n16;
            const int qsub = idx - qr * n16;
            const int rm = m0 + qr;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) {
                b0 = *reinterpret_cast<const uint4*>(X_q0 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
            }
            uint2* d0_s = reinterpret_cast<uint2*>(sXq0 + qr * LDX + qsub * 16);
            d0_s[0] = make_uint2(b0.x, b0.y);
            d0_s[1] = make_uint2(b0.z, b0.w);
            if constexpr (TWO_TERM) {
                uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
                if (rm < M) {
                    b1 = *reinterpret_cast<const uint4*>(X_q1 + static_cast<size_t>(rm) * K + xk_off + qsub * 16);
                }
                uint2* d1_s = reinterpret_cast<uint2*>(sXq1 + qr * LDX + qsub * 16);
                d1_s[0] = make_uint2(b1.x, b1.y);
                d1_s[1] = make_uint2(b1.z, b1.w);
            }
        }
        const int total_d = BMT * ng_l;
        for (int idx = tid; idx < total_d; idx += TB) {
            const int qr = idx / ng_l;
            const int gg = idx - qr * ng_l;
            const int rm = m0 + qr;
            sXd0[qr][gg] = (rm < M) ? X_d0[static_cast<size_t>(rm) * ng_tot + sb0 * 4 + gg] : 0.0f;
            if constexpr (TWO_TERM) {
                sXd1[qr][gg] = (rm < M) ? X_d1[static_cast<size_t>(rm) * ng_tot + sb0 * 4 + gg] : 0.0f;
            }
        }
        __syncthreads();

        for (int s = 0; s < nsbc; ++s) {
            const int sb = sb0 + s;
            const uint8_t* t0 = W + (static_cast<size_t>(rt0) * nsb + sb) * TILE_B;
            const uint8_t* t1 = W + (static_cast<size_t>(rt1) * nsb + sb) * TILE_B;
            const uint8_t* row_t = (l16 < 8) ? t0 : t1;
            const float Dh = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(row_t + rloc * 2));
            const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(row_t + 16 + rloc * 4);

#pragma unroll 1
            for (int sg = 0; sg < 4; ++sg) {
                const int g_loc = s * 4 + sg;
                const float ws = Dh * (static_cast<float>((sc4 >> (8 * sg)) & 0xFFu) * (1.0f / 255.0f));
                const uint4 q0 = *reinterpret_cast<const uint4*>(t0 + 48 + pair_r * 512 + sg * 128 + u8_l * 16);
                const uint4 q1 = *reinterpret_cast<const uint4*>(t1 + 48 + pair_r * 512 + sg * 128 + u8_l * 16);

                if constexpr (USE_LDS_WQ) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
                    const int col8 = u8_l * 8;
                    *reinterpret_cast<uint2*>(sWq_w + (2 * pair_r + 0) * 72 + col8) = make_uint2(q0.x, q0.y);
                    *reinterpret_cast<uint2*>(sWq_w + (2 * pair_r + 1) * 72 + col8) = make_uint2(q0.z, q0.w);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * pair_r + 0) * 72 + col8) = make_uint2(q1.x, q1.y);
                    *reinterpret_cast<uint2*>(sWq_w + (8 + 2 * pair_r + 1) * 72 + col8) = make_uint2(q1.z, q1.w);
#if defined(__gfx1200__) || defined(__gfx1201__)
                    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
                    iv8 iacc0[N_MT];
#pragma unroll
                    for (int mt = 0; mt < N_MT; ++mt) iacc0[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const iv2 b = ld_iv2(&sWq_w[l16 * 72 + kk * 16], hi);
#pragma unroll
                        for (int mt = 0; mt < N_MT; ++mt) {
                            const iv2 a0 = ld_iv2(&sXq0[(mt * 16 + l16) * LDX + g_loc * 64 + kk * 16], hi);
                            iacc0[mt] = wmma_i8(a0, b, iacc0[mt]);
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int m = mt * 16 + 8 * hi + r;
                            acc[mt][r] += static_cast<float>(iacc0[mt][r]) * (sXd0[m][g_loc] * ws);
                        }
                    }
                    if constexpr (TWO_TERM) {
                        iv8 iacc1[N_MT];
#pragma unroll
                        for (int mt = 0; mt < N_MT; ++mt) iacc1[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const iv2 b = ld_iv2(&sWq_w[l16 * 72 + kk * 16], hi);
#pragma unroll
                            for (int mt = 0; mt < N_MT; ++mt) {
                                const iv2 a1 = ld_iv2(&sXq1[(mt * 16 + l16) * LDX + g_loc * 64 + kk * 16], hi);
                                iacc1[mt] = wmma_i8(a1, b, iacc1[mt]);
                            }
                        }
#pragma unroll
                        for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int m = mt * 16 + 8 * hi + r;
                                acc[mt][r] += static_cast<float>(iacc1[mt][r]) * (sXd1[m][g_loc] * ws);
                            }
                        }
                    }
                } else {
                    iv8 iacc0[N_MT];
                    iv8 iacc1[N_MT];
#pragma unroll
                    for (int mt = 0; mt < N_MT; ++mt) {
                        iacc0[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
                        iacc1[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
                    }
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int src_lane = (target_pair << 3) | ((kk << 1) | hi);
                        const int b0x = __shfl(static_cast<int>(q0.x), src_lane, 32);
                        const int b0y = __shfl(static_cast<int>(q0.y), src_lane, 32);
                        const int b0z = __shfl(static_cast<int>(q0.z), src_lane, 32);
                        const int b0w = __shfl(static_cast<int>(q0.w), src_lane, 32);
                        const int b1x = __shfl(static_cast<int>(q1.x), src_lane, 32);
                        const int b1y = __shfl(static_cast<int>(q1.y), src_lane, 32);
                        const int b1z = __shfl(static_cast<int>(q1.z), src_lane, 32);
                        const int b1w = __shfl(static_cast<int>(q1.w), src_lane, 32);
                        const int t0x = target_odd ? b0z : b0x;
                        const int t0y = target_odd ? b0w : b0y;
                        const int t1x = target_odd ? b1z : b1x;
                        const int t1y = target_odd ? b1w : b1y;
                        const iv2 b = {in_t1 ? t1x : t0x, in_t1 ? t1y : t0y};
#pragma unroll
                        for (int mt = 0; mt < N_MT; ++mt) {
                            const int rx = mt * 16 + l16;
                            const iv2 a0 = ld_iv2(&sXq0[rx * LDX + g_loc * 64 + kk * 16], hi);
                            iacc0[mt] = wmma_i8(a0, b, iacc0[mt]);
                            if constexpr (TWO_TERM) {
                                const iv2 a1 = ld_iv2(&sXq1[rx * LDX + g_loc * 64 + kk * 16], hi);
                                iacc1[mt] = wmma_i8(a1, b, iacc1[mt]);
                            }
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int m = mt * 16 + 8 * hi + r;
                            acc[mt][r] += static_cast<float>(iacc0[mt][r]) * (sXd0[m][g_loc] * ws);
                            if constexpr (TWO_TERM) {
                                acc[mt][r] += static_cast<float>(iacc1[mt][r]) * (sXd1[m][g_loc] * ws);
                            }
                        }
                    }
                }
            }
        }
        if (sb0 + NSB_C < nsb) __syncthreads();
    }

    if constexpr (FUSED_RELU_FWHT_Q8) {
        __syncthreads();
        float* sAct = reinterpret_cast<float*>(sXq0);
        if (wrow < N) {
#pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rm = mt * 16 + 8 * hi + r;
                    if (rm < M) {
                        const float act = d_clamped_relu2(acc[mt][r], clamp_scale);
                        sAct[rm * 64 + wave * 16 + l16] = act;
                        if (Y) Y[static_cast<size_t>(rm) * N + wrow] = act;
                    }
                }
            }
        }
        __syncthreads();
        const int ng_out = N >> 6;
        const int g_out = static_cast<int>(blockIdx.x);
        if (g_out < ng_out) {
            for (int rm = wave; rm < M; rm += NW) {
                float u0 = sAct[rm * 64 + lane];
                float u1 = sAct[rm * 64 + lane + 32];
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = static_cast<size_t>(rm) * N + static_cast<size_t>(g_out) * 64;
                const size_t dbase = static_cast<size_t>(rm) * ng_out + g_out;
                if (two_term_out) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, y_q0 + qbase, y_q1 + qbase, y_d0 + dbase, y_d1 + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, y_q0 + qbase, nullptr, y_d0 + dbase, nullptr);
                }
            }
        }
    } else {
        if (wrow < N) {
#pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rm = m0 + mt * 16 + 8 * hi + r;
                    if (rm < M) Y[static_cast<size_t>(rm) * N + wrow] = acc[mt][r];
                }
            }
        }
    }
}

extern "C" {

#define DEF_S8K_XPOSE(NAME, BMT, NW, NSB_C, USE_LDS) \
__global__ void __launch_bounds__((NW) * 32) k_wmma_w32_1t_s8_k_xpose_##NAME( \
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    (void)q1; (void)d1; \
    gemm_s8k_w32_xpose_impl<BMT, NW, NSB_C, false, USE_LDS, false>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(q0), nullptr, \
        reinterpret_cast<const float*>(d0), nullptr, \
        reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__((NW) * 32) k_wmma_w32_2t_s8_k_xpose_##NAME( \
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) { \
    gemm_s8k_w32_xpose_impl<BMT, NW, NSB_C, true, USE_LDS, false>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1), \
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1), \
        reinterpret_cast<float*>(Y), M); \
}

DEF_S8K_XPOSE(b16n64_kc512_shfl, 16, 4, 2, false)
DEF_S8K_XPOSE(b16n64_kc512_lds, 16, 4, 2, true)
DEF_S8K_XPOSE(b16n64_kc1024_shfl, 16, 4, 4, false)
DEF_S8K_XPOSE(b16n128_kc512_shfl, 16, 8, 2, false)
DEF_S8K_XPOSE(b32n64_kc512_shfl, 32, 4, 2, false)
DEF_S8K_XPOSE(b32n64_kc512_lds, 32, 4, 2, true)
DEF_S8K_XPOSE(b32n128_kc512_lds, 32, 8, 2, true)
#undef DEF_S8K_XPOSE

__global__ void __launch_bounds__(128) k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b16(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    (void)xq1; (void)xd1;
    gemm_s8k_w32_xpose_impl<16, 4, 2, false, true, true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), nullptr,
        reinterpret_cast<const float*>(xd0), nullptr,
        reinterpret_cast<float*>(y_f32), M,
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        clamp_scale, do_fwht, two_out);
}

__global__ void __launch_bounds__(128) k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b16(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    gemm_s8k_w32_xpose_impl<16, 4, 2, true, true, true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1),
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1),
        reinterpret_cast<float*>(y_f32), M,
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        clamp_scale, do_fwht, two_out);
}

__global__ void __launch_bounds__(128) k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b32(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    (void)xq1; (void)xd1;
    gemm_s8k_w32_xpose_impl<32, 4, 2, false, true, true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), nullptr,
        reinterpret_cast<const float*>(xd0), nullptr,
        reinterpret_cast<float*>(y_f32), M,
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        clamp_scale, do_fwht, two_out);
}

__global__ void __launch_bounds__(128) k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b32(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    gemm_s8k_w32_xpose_impl<32, 4, 2, true, true, true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1),
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1),
        reinterpret_cast<float*>(y_f32), M,
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        clamp_scale, do_fwht, two_out);
}

__global__ void __launch_bounds__(256) k_lin_w32_1t_s8_k_xpose_relu2_fwht_q8_b16_pipe(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    (void)xq1; (void)xd1;
    gemm_s8k_w32_n64_k256_pipe_relu2_fwht_q8_impl<false>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), nullptr,
        reinterpret_cast<const float*>(xd0), nullptr,
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out);
}

__global__ void __launch_bounds__(256) k_lin_w32_2t_s8_k_xpose_relu2_fwht_q8_b16_pipe(
    uint64_t W, int32_t N, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1,
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) {
    gemm_s8k_w32_n64_k256_pipe_relu2_fwht_q8_impl<true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1),
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1),
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1),
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1),
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out);
}

}  // extern "C"

extern "C" {

__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_ver_b16n64(
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_ver_b16n64_impl<false>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(q0), nullptr,
        reinterpret_cast<const float*>(d0), nullptr,
        reinterpret_cast<float*>(Y), M);
}

__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_ver_b16n64(
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_ver_b16n64_impl<true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1),
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1),
        reinterpret_cast<float*>(Y), M);
}

__global__ void __launch_bounds__(128) k_wmma_w32_1t_s8_k_ver_b32n64(
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_ver_b32n64_impl<false>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(q0), nullptr,
        reinterpret_cast<const float*>(d0), nullptr,
        reinterpret_cast<float*>(Y), M);
}

__global__ void __launch_bounds__(128) k_wmma_w32_2t_s8_k_ver_b32n64(
    uint64_t W, int32_t N, int32_t K, uint64_t q0, uint64_t q1, uint64_t d0, uint64_t d1, uint64_t Y, int32_t M) {
    gemm_s8k_w32_ver_b32n64_impl<true>(
        reinterpret_cast<const uint8_t*>(W), N, K,
        reinterpret_cast<const int8_t*>(q0), reinterpret_cast<const int8_t*>(q1),
        reinterpret_cast<const float*>(d0), reinterpret_cast<const float*>(d1),
        reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

// ---- Q8_ROW / F32 / BF16 / F16 / MXFP4 Linear Kernels ----
template <int MT>
__device__ void linear_q8row_f32_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float scale = reinterpret_cast<const float*>(W)[row];
    const int8_t* q = reinterpret_cast<const int8_t*>(W + static_cast<size_t>(N) * 4) + static_cast<size_t>(row) * K;
    const int k4 = K >> 2;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const uint32_t qw = ld_u32(reinterpret_cast<const uint8_t*>(q + i * 4));
            const float w0 = static_cast<float>(static_cast<int8_t>(qw & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xFFu));
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                    acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mm]))));
                }
            }
        }
        for (int k = (k4 << 2) + lane; k < K; k += 32) {
            const float w = static_cast<float>(q[k]);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum * scale;
        }
    }
}

template <int MT>
__device__ void linear_f32_f32_impl(
    const float* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float* wp = W + static_cast<size_t>(row) * K;
    const int k4 = K >> 2;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 w = *reinterpret_cast<const float4*>(wp + i * 4);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 x = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                    acc[mm] = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc[mm]))));
                }
            }
        }
        for (int k = (k4 << 2) + lane; k < K; k += 32) {
            const float w = wp[k];
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
        }
    }
}

template <int MT>
__device__ void linear_f32_hiocc_impl(
    const float* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    __shared__ float sm[MT][8];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* wp = W + static_cast<size_t>(row) * K;
    const int k4 = K >> 2;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int i = threadIdx.x; i < k4; i += 256) {
            const float4 w = *reinterpret_cast<const float4*>(wp + i * 4);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 x = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                    acc[mm] = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc[mm]))));
                }
            }
        }
        for (int k = (k4 << 2) + threadIdx.x; k < K; k += 256) {
            const float w = wp[k];
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0) sm[mm][wave] = sum;
        }
        __syncthreads();
        if (threadIdx.x < MT) {
            const int mm = threadIdx.x;
            if (m0 + mm < M) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sm[mm][w];
                Y[static_cast<size_t>(m0 + mm) * N + row] = tot;
            }
        }
        __syncthreads();
    }
}

template <int MT>
__device__ void linear_bf16_f32_impl(
    const uint16_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const uint16_t* wp = W + static_cast<size_t>(row) * K;
    const int k4 = K >> 2;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const uint2 b = ld_u64(reinterpret_cast<const uint8_t*>(wp + i * 4));
            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu));
            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(b.x >> 16));
            const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu));
            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(b.y >> 16));
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 x = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                    acc[mm] = fmaf(w0, x.x, fmaf(w1, x.y, fmaf(w2, x.z, fmaf(w3, x.w, acc[mm]))));
                }
            }
        }
        for (int k = (k4 << 2) + lane; k < K; k += 32) {
            const float w = bf16_bits_to_f32(wp[k]);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
        }
    }
}

template <int MT>
__device__ void linear_f16_f32_impl(
    const uint16_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const uint16_t* wp = W + static_cast<size_t>(row) * K;
    const int k4 = K >> 2;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const uint2 b = ld_u64(reinterpret_cast<const uint8_t*>(wp + i * 4));
            const float w0 = fp16_bits_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu));
            const float w1 = fp16_bits_to_f32(static_cast<uint16_t>(b.x >> 16));
            const float w2 = fp16_bits_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu));
            const float w3 = fp16_bits_to_f32(static_cast<uint16_t>(b.y >> 16));
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const float4 x = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                    acc[mm] = fmaf(w0, x.x, fmaf(w1, x.y, fmaf(w2, x.z, fmaf(w3, x.w, acc[mm]))));
                }
            }
        }
        for (int k = (k4 << 2) + lane; k < K; k += 32) {
            const float w = fp16_bits_to_f32(wp[k]);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
        }
    }
}

template <int MT>
__device__ void linear_mxfp4_f32_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const int nblk = K >> 5;
    const uint8_t* wp = W + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* sp = (S ? S : (W + static_cast<size_t>(N) * (K >> 1))) + static_cast<size_t>(row) * nblk;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t eb = sp[b];
            const float sc = (eb == 255) ? 0.0f : __builtin_bit_cast(float, static_cast<uint32_t>(eb) << 23);
            const uint8_t by = wp[b * 16 + (lane >> 1)];
            const uint32_t nib = (lane & 1) ? ((by >> 4) & 0xFu) : (by & 0xFu);
            const float w = c_e2m1_lut[nib] * sc;
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + b * 32 + lane], acc[mm]);
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            const float sum = wave32_sum(acc[mm]);
            if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_linear_q8row_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_q8row_f32_impl<4>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_q8row_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_q8row_f32_impl<8>(reinterpret_cast<const uint8_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f32_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f32_f32_impl<4>(reinterpret_cast<const float*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f32_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f32_f32_impl<8>(reinterpret_cast<const float*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f32_hiocc_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f32_hiocc_impl<4>(reinterpret_cast<const float*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f32_hiocc_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f32_hiocc_impl<8>(reinterpret_cast<const float*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_bf16_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_bf16_f32_impl<4>(reinterpret_cast<const uint16_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_bf16_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_bf16_f32_impl<8>(reinterpret_cast<const uint16_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f16_m4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f16_f32_impl<4>(reinterpret_cast<const uint16_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_f16_m8(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_f16_f32_impl<8>(reinterpret_cast<const uint16_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_mxfp4_m4(uint64_t W, uint64_t S, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_mxfp4_f32_impl<4>(reinterpret_cast<const uint8_t*>(W), reinterpret_cast<const uint8_t*>(S), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_mxfp4_m8(uint64_t W, uint64_t S, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_mxfp4_f32_impl<8>(reinterpret_cast<const uint8_t*>(W), reinterpret_cast<const uint8_t*>(S), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

// ---- Exact 2-Term BF16 (bf16x2: lo << 16 | hi, 4B/elem) GEMV & WMMA ----
template <int MT, bool HIOCC>
__device__ void linear_bf16x2_gemv_impl(
    const uint32_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if constexpr (HIOCC) {
        constexpr int KC = (MT <= 2) ? 3072 : (MT <= 4) ? 1536 : 1024;
        __shared__ __attribute__((aligned(16))) float sX[MT * KC];
        __shared__ float s_red[4][2][MT];

        const int r_loc = wave >> 1;
        const int k_wave = wave & 1;
        const int row = static_cast<int>(blockIdx.x) * 4 + r_loc;
        const bool row_ok = (row < N);
        const uint32_t* wp = row_ok ? (W + static_cast<size_t>(row) * K) : W;
        const bool x_vec = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((K & 3) == 0);
        const bool w_vec = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) && ((K & 3) == 0);

        float acc[MT];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += KC) {
            const int kc = (K - k0 < KC) ? (K - k0) : KC;
            const int kc4 = kc >> 2;
            if (x_vec) {
                for (int i = tid; i < M * kc4; i += 256) {
                    const int mm = i / kc4;
                    const int c = (i - mm * kc4) << 2;
                    *reinterpret_cast<float4*>(&sX[mm * KC + c]) =
                        *reinterpret_cast<const float4*>(X + static_cast<size_t>(mm) * K + k0 + c);
                }
            } else {
                for (int i = tid; i < M * kc; i += 256) {
                    const int mm = i / kc;
                    const int c = i - mm * kc;
                    sX[mm * KC + c] = X[static_cast<size_t>(mm) * K + k0 + c];
                }
            }
            sync_lds();

            if (row_ok) {
                const uint32_t* wk = wp + k0;
                const int lane64 = (k_wave << 5) + lane;
                if (w_vec) {
                    for (int i = lane64; i < kc4; i += 64) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(wk + i * 4);
                        const float w0 = __builtin_bit_cast(float, wv.x << 16) + __builtin_bit_cast(float, wv.x & 0xFFFF0000u);
                        const float w1 = __builtin_bit_cast(float, wv.y << 16) + __builtin_bit_cast(float, wv.y & 0xFFFF0000u);
                        const float w2 = __builtin_bit_cast(float, wv.z << 16) + __builtin_bit_cast(float, wv.z & 0xFFFF0000u);
                        const float w3 = __builtin_bit_cast(float, wv.w << 16) + __builtin_bit_cast(float, wv.w & 0xFFFF0000u);
#pragma unroll
                        for (int mm = 0; mm < MT; ++mm) {
                            if (mm < M) {
                                const float4 xv = *reinterpret_cast<const float4*>(&sX[mm * KC + i * 4]);
                                acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mm]))));
                            }
                        }
                    }
                    for (int c = (kc4 << 2) + lane64; c < kc; c += 64) {
                        const uint32_t wu = wk[c];
                        const float w = __builtin_bit_cast(float, wu << 16) + __builtin_bit_cast(float, wu & 0xFFFF0000u);
#pragma unroll
                        for (int mm = 0; mm < MT; ++mm) {
                            if (mm < M) acc[mm] = fmaf(w, sX[mm * KC + c], acc[mm]);
                        }
                    }
                } else {
                    for (int c = lane64; c < kc; c += 64) {
                        const uint32_t wu = wk[c];
                        const float w = __builtin_bit_cast(float, wu << 16) + __builtin_bit_cast(float, wu & 0xFFFF0000u);
#pragma unroll
                        for (int mm = 0; mm < MT; ++mm) {
                            if (mm < M) acc[mm] = fmaf(w, sX[mm * KC + c], acc[mm]);
                        }
                    }
                }
            }
            if (k0 + KC < K) sync_lds();
        }

        if (row_ok) {
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                const float sum = wave32_sum(acc[mm]);
                if (lane == 0) s_red[r_loc][k_wave][mm] = sum;
            }
        }
        sync_lds();
        if (k_wave == 0 && lane < M && row_ok) {
            Y[static_cast<size_t>(lane) * N + row] = s_red[r_loc][0][lane] + s_red[r_loc][1][lane];
        }
    } else {
        const int row = static_cast<int>(blockIdx.x) * 8 + wave;
        const bool row_ok = (row < N);
        const uint32_t* wp = row_ok ? (W + static_cast<size_t>(row) * K) : W;
        const int k4 = K >> 2;
        for (int m0 = 0; m0 < M; m0 += MT) {
            float acc[MT];
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
            if (row_ok) {
                for (int i = lane; i < k4; i += 32) {
                    const uint4 wv = ld_u128(reinterpret_cast<const uint8_t*>(wp + i * 4));
                    const float w0 = __builtin_bit_cast(float, wv.x << 16) + __builtin_bit_cast(float, wv.x & 0xFFFF0000u);
                    const float w1 = __builtin_bit_cast(float, wv.y << 16) + __builtin_bit_cast(float, wv.y & 0xFFFF0000u);
                    const float w2 = __builtin_bit_cast(float, wv.z << 16) + __builtin_bit_cast(float, wv.z & 0xFFFF0000u);
                    const float w3 = __builtin_bit_cast(float, wv.w << 16) + __builtin_bit_cast(float, wv.w & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < MT; ++mm) {
                        if (m0 + mm < M) {
                            const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + mm) * K + i * 4);
                            acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mm]))));
                        }
                    }
                }
                for (int k = (k4 << 2) + lane; k < K; k += 32) {
                    const uint32_t wu = wp[k];
                    const float w = __builtin_bit_cast(float, wu << 16) + __builtin_bit_cast(float, wu & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < MT; ++mm) {
                        if (m0 + mm < M) acc[mm] = fmaf(w, X[static_cast<size_t>(m0 + mm) * K + k], acc[mm]);
                    }
                }
#pragma unroll
                for (int mm = 0; mm < MT; ++mm) {
                    const float sum = wave32_sum(acc[mm]);
                    if (lane == 0 && m0 + mm < M) Y[static_cast<size_t>(m0 + mm) * N + row] = sum;
                }
            }
        }
    }
}

// Deterministic high-occupancy FP32-activation BF16x2 LDS GEMM for M=9..32, N<=1024 (zero atomicAdd, exact FP32 X).
template <int BN_W, int KW, int KC>
__device__ void linear_bf16x2_lds_b16_impl(
    const uint32_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    static_assert(BN_W * KW == 8, "requires 8 waves (256 threads)");
    static_assert(KC == 256 || KC == 512, "supports KC=256 or KC=512");
    constexpr int EPT = KC / (KW * 32);
    static_assert(EPT == 2 || EPT == 4 || EPT == 8, "EPT must be 2, 4, or 8");
    union SharedBfLds {
        __attribute__((aligned(16))) float sX[16 * KC];
        float red[BN_W][KW][16];
    };
    __shared__ SharedBfLds sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r_loc = wave / KW;
    const int k_wave = wave - r_loc * KW;
    const int row = static_cast<int>(blockIdx.x) * BN_W + r_loc;
    const int bm = static_cast<int>(blockIdx.y) * 16;
    const int mc = (M - bm < 16) ? (M - bm) : 16;
    if (mc <= 0) return;

    const bool row_ok = (row < N);
    const uint32_t* wp = row_ok ? (W + static_cast<size_t>(row) * K) : W;
    const bool x_vec = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((K & 3) == 0);
    const bool w_vec = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) && ((K & 3) == 0);

    float acc[16];
#pragma unroll
    for (int mm = 0; mm < 16; ++mm) acc[mm] = 0.0f;

    const int lane_g = (k_wave << 5) + lane;
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0 < KC) ? (K - k0) : KC;
        if (x_vec && ((kc & 3) == 0)) {
            const int kc4 = kc >> 2;
            for (int i = tid; i < mc * kc4; i += 256) {
                const int mm = i / kc4;
                const int c = (i - mm * kc4) << 2;
                *reinterpret_cast<float4*>(&sh.sX[mm * KC + c]) =
                    *reinterpret_cast<const float4*>(X + static_cast<size_t>(bm + mm) * K + k0 + c);
            }
        } else {
            for (int i = tid; i < mc * kc; i += 256) {
                const int mm = i / kc;
                const int c = i - mm * kc;
                sh.sX[mm * KC + c] = X[static_cast<size_t>(bm + mm) * K + k0 + c];
            }
        }
        sync_lds();

        if (row_ok) {
            const uint32_t* wk = wp + k0;
            if (w_vec && kc == KC) {
                if constexpr (EPT == 2) {
                    const int c = lane_g << 1;
                    const uint2 wv = *reinterpret_cast<const uint2*>(wk + c);
                    const float w0 = __builtin_bit_cast(float, wv.x << 16) + __builtin_bit_cast(float, wv.x & 0xFFFF0000u);
                    const float w1 = __builtin_bit_cast(float, wv.y << 16) + __builtin_bit_cast(float, wv.y & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < 16; ++mm) {
                        if (mm < mc) {
                            const float2 xv = *reinterpret_cast<const float2*>(&sh.sX[mm * KC + c]);
                            acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[mm]));
                        }
                    }
                } else if constexpr (EPT == 4) {
                    const int c = lane_g << 2;
                    const uint4 wv = *reinterpret_cast<const uint4*>(wk + c);
                    const float w0 = __builtin_bit_cast(float, wv.x << 16) + __builtin_bit_cast(float, wv.x & 0xFFFF0000u);
                    const float w1 = __builtin_bit_cast(float, wv.y << 16) + __builtin_bit_cast(float, wv.y & 0xFFFF0000u);
                    const float w2 = __builtin_bit_cast(float, wv.z << 16) + __builtin_bit_cast(float, wv.z & 0xFFFF0000u);
                    const float w3 = __builtin_bit_cast(float, wv.w << 16) + __builtin_bit_cast(float, wv.w & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < 16; ++mm) {
                        if (mm < mc) {
                            const float4 xv = *reinterpret_cast<const float4*>(&sh.sX[mm * KC + c]);
                            acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mm]))));
                        }
                    }
                } else {
                    const int c0 = lane_g << 2;
                    const int c1 = c0 + 256;
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(wk + c0);
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(wk + c1);
                    const float w0 = __builtin_bit_cast(float, wv0.x << 16) + __builtin_bit_cast(float, wv0.x & 0xFFFF0000u);
                    const float w1 = __builtin_bit_cast(float, wv0.y << 16) + __builtin_bit_cast(float, wv0.y & 0xFFFF0000u);
                    const float w2 = __builtin_bit_cast(float, wv0.z << 16) + __builtin_bit_cast(float, wv0.z & 0xFFFF0000u);
                    const float w3 = __builtin_bit_cast(float, wv0.w << 16) + __builtin_bit_cast(float, wv0.w & 0xFFFF0000u);
                    const float w4 = __builtin_bit_cast(float, wv1.x << 16) + __builtin_bit_cast(float, wv1.x & 0xFFFF0000u);
                    const float w5 = __builtin_bit_cast(float, wv1.y << 16) + __builtin_bit_cast(float, wv1.y & 0xFFFF0000u);
                    const float w6 = __builtin_bit_cast(float, wv1.z << 16) + __builtin_bit_cast(float, wv1.z & 0xFFFF0000u);
                    const float w7 = __builtin_bit_cast(float, wv1.w << 16) + __builtin_bit_cast(float, wv1.w & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < 16; ++mm) {
                        if (mm < mc) {
                            const float4 xv0 = *reinterpret_cast<const float4*>(&sh.sX[mm * KC + c0]);
                            const float4 xv1 = *reinterpret_cast<const float4*>(&sh.sX[mm * KC + c1]);
                            acc[mm] = fmaf(w0, xv0.x, fmaf(w1, xv0.y, fmaf(w2, xv0.z, fmaf(w3, xv0.w, acc[mm]))));
                            acc[mm] = fmaf(w4, xv1.x, fmaf(w5, xv1.y, fmaf(w6, xv1.z, fmaf(w7, xv1.w, acc[mm]))));
                        }
                    }
                }
            } else {
                for (int col = lane_g; col < kc; col += KW * 32) {
                    const uint32_t wu = wk[col];
                    const float w = __builtin_bit_cast(float, wu << 16) + __builtin_bit_cast(float, wu & 0xFFFF0000u);
#pragma unroll
                    for (int mm = 0; mm < 16; ++mm) {
                        if (mm < mc) acc[mm] = fmaf(w, sh.sX[mm * KC + col], acc[mm]);
                    }
                }
            }
        }
        sync_lds();
    }

    if (row_ok) {
#pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
            if (mm < mc) {
                const float sum = wave32_sum(acc[mm]);
                if (lane == 0) sh.red[r_loc][k_wave][mm] = sum;
            }
        }
    }
    sync_lds();
    if (row_ok && k_wave == 0 && lane < mc) {
        float tot = 0.0f;
#pragma unroll
        for (int kw = 0; kw < KW; ++kw) tot += sh.red[r_loc][kw][lane];
        Y[static_cast<size_t>(bm + lane) * N + row] = tot;
    }
}

template <int BN_W, int KW, bool SPLIT_K = false>
__device__ void gemm_bf16x2_m16_impl(
    const uint32_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    constexpr int BK = 64, LD = 72;
    constexpr int NW_N = BN_W / 16;
    union SharedM16 {
        struct {
            __attribute__((aligned(16))) uint16_t sX_hi[16 * LD];
            __attribute__((aligned(16))) uint16_t sX_lo[16 * LD];
            __attribute__((aligned(16))) uint16_t sW_hi[BN_W * LD];
            __attribute__((aligned(16))) uint16_t sW_lo[BN_W * LD];
        } k;
        float out[KW > 1 ? KW : 1][NW_N][16][16];
    };
    __shared__ SharedM16 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * BN_W, bm = blockIdx.y * 16;
    const int wn = (KW == 1) ? wave : (wave % NW_N);
    const int kw = (KW == 1) ? 0 : (wave / NW_N);
    const int KS = SPLIT_K ? static_cast<int>(gridDim.z) : 1;
    const int ks = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int total_bk = (K + BK - 1) / BK;
    const int bk0 = SPLIT_K ? ((ks * total_bk) / KS) : 0;
    const int bk1 = SPLIT_K ? (((ks + 1) * total_bk) / KS) : total_bk;
    fv8 acc = fv8_zero();

    for (int bk = bk0; bk < bk1; ++bk) {
        const int k0 = bk * BK;
        const int kc = (K - k0 < BK) ? (K - k0) : BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int elem4 = it * 128 + tid;
            const int r = elem4 >> 4;
            const int c = (elem4 & 15) << 2;
            uint2 xhi = make_uint2(0u, 0u), xlo = make_uint2(0u, 0u);
            if (bm + r < M && c + 3 < kc) {
                const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(bm + r) * K + k0 + c);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                f32_to_bf16x2_u16(xv.x, h0, l0);
                f32_to_bf16x2_u16(xv.y, h1, l1);
                f32_to_bf16x2_u16(xv.z, h2, l2);
                f32_to_bf16x2_u16(xv.w, h3, l3);
                xhi = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                 static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                xlo = make_uint2(static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
                                 static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
            }
            *reinterpret_cast<uint2*>(&sh.k.sX_hi[r * LD + c]) = xhi;
            *reinterpret_cast<uint2*>(&sh.k.sX_lo[r * LD + c]) = xlo;
        }
        constexpr int W_IT = BN_W / 8;
#pragma unroll
        for (int it = 0; it < W_IT; ++it) {
            const int elem4 = it * 128 + tid;
            const int r = elem4 >> 4;
            const int c = (elem4 & 15) << 2;
            uint2 whi = make_uint2(0u, 0u), wlo = make_uint2(0u, 0u);
            if (bn + r < N && c + 3 < kc) {
                const uint4 wv = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(bn + r) * K + k0 + c);
                whi = make_uint2((wv.x & 0xFFFFu) | (wv.y << 16), (wv.z & 0xFFFFu) | (wv.w << 16));
                wlo = make_uint2((wv.x >> 16) | (wv.y & 0xFFFF0000u), (wv.z >> 16) | (wv.w & 0xFFFF0000u));
            }
            *reinterpret_cast<uint2*>(&sh.k.sW_hi[r * LD + c]) = whi;
            *reinterpret_cast<uint2*>(&sh.k.sW_lo[r * LD + c]) = wlo;
        }
        sync_lds();

        const int n_sg = kc >> 4;
        for (int sg = kw; sg < n_sg; sg += KW) {
            const int k_off = sg * 16;
            const s16x8 ah = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sX_hi[l16 * LD + k_off + hi * 8]));
            const s16x8 al = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sX_lo[l16 * LD + k_off + hi * 8]));
            const s16x8 bh = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sW_hi[(wn * 16 + l16) * LD + k_off + hi * 8]));
            const s16x8 bl = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sW_lo[(wn * 16 + l16) * LD + k_off + hi * 8]));
            acc = wmma_bf16(ah, bh, acc);
            acc = wmma_bf16(ah, bl, acc);
            acc = wmma_bf16(al, bh, acc);
        }
        sync_lds();
    }

    if constexpr (KW == 1) {
        if constexpr (SPLIT_K) {
            if (KS == 1) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m = bm + 8 * hi + r;
                    const int n = bn + wn * 16 + l16;
                    if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[r];
                }
            } else if (bk0 < bk1) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m = bm + 8 * hi + r;
                    const int n = bn + wn * 16 + l16;
                    if (m < M && n < N) atomicAdd(&Y[static_cast<size_t>(m) * N + n], acc[r]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = bm + 8 * hi + r;
                const int n = bn + wn * 16 + l16;
                if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[r];
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) sh.out[kw][wn][8 * hi + r][l16] = acc[r];
        sync_lds();
        for (int idx = tid; idx < 16 * BN_W; idx += 128) {
            const int ml = idx / BN_W;
            const int nl = idx - ml * BN_W;
            const int m = bm + ml;
            const int n = bn + nl;
            if (m < M && n < N) {
                const int w_n = nl >> 4;
                const int c_n = nl & 15;
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < KW; ++k) s += sh.out[k][w_n][ml][c_n];
                if constexpr (SPLIT_K) {
                    if (KS == 1) Y[static_cast<size_t>(m) * N + n] = s;
                    else if (bk0 < bk1) atomicAdd(&Y[static_cast<size_t>(m) * N + n], s);
                } else {
                    Y[static_cast<size_t>(m) * N + n] = s;
                }
            }
        }
    }
}

__device__ void gemm_bf16x2_b32n64_k64_impl(
    const uint32_t* __restrict__ W, int32_t N, int32_t K,
    const float* __restrict__ X, float* __restrict__ Y, int32_t M) {
    constexpr int BK = 64, LD = 72;
    __shared__ __attribute__((aligned(16))) uint16_t sX_hi[32 * LD];
    __shared__ __attribute__((aligned(16))) uint16_t sX_lo[32 * LD];
    __shared__ __attribute__((aligned(16))) uint16_t sW_hi[64 * LD];
    __shared__ __attribute__((aligned(16))) uint16_t sW_lo[64 * LD];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * 64, bm = blockIdx.y * 32;
    const int wm = wave >> 2;
    const int wn = wave & 3;
    fv8 acc = fv8_zero();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kc = (K - k0 < BK) ? (K - k0) : BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int elem4 = it * 256 + tid;
            const int r = elem4 >> 4;
            const int c = (elem4 & 15) << 2;
            uint2 xhi = make_uint2(0u, 0u), xlo = make_uint2(0u, 0u);
            if (bm + r < M && c + 3 < kc) {
                const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(bm + r) * K + k0 + c);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                f32_to_bf16x2_u16(xv.x, h0, l0);
                f32_to_bf16x2_u16(xv.y, h1, l1);
                f32_to_bf16x2_u16(xv.z, h2, l2);
                f32_to_bf16x2_u16(xv.w, h3, l3);
                xhi = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                 static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                xlo = make_uint2(static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
                                 static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
            }
            *reinterpret_cast<uint2*>(&sX_hi[r * LD + c]) = xhi;
            *reinterpret_cast<uint2*>(&sX_lo[r * LD + c]) = xlo;
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int elem4 = it * 256 + tid;
            const int r = elem4 >> 4;
            const int c = (elem4 & 15) << 2;
            uint2 whi = make_uint2(0u, 0u), wlo = make_uint2(0u, 0u);
            if (bn + r < N && c + 3 < kc) {
                const uint4 wv = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(bn + r) * K + k0 + c);
                whi = make_uint2((wv.x & 0xFFFFu) | (wv.y << 16), (wv.z & 0xFFFFu) | (wv.w << 16));
                wlo = make_uint2((wv.x >> 16) | (wv.y & 0xFFFF0000u), (wv.z >> 16) | (wv.w & 0xFFFF0000u));
            }
            *reinterpret_cast<uint2*>(&sW_hi[r * LD + c]) = whi;
            *reinterpret_cast<uint2*>(&sW_lo[r * LD + c]) = wlo;
        }
        sync_lds();

        const int n_sg = kc >> 4;
        for (int sg = 0; sg < n_sg; ++sg) {
            const int k_off = sg * 16;
            const s16x8 ah = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sX_hi[(wm * 16 + l16) * LD + k_off + hi * 8]));
            const s16x8 al = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sX_lo[(wm * 16 + l16) * LD + k_off + hi * 8]));
            const s16x8 bh = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sW_hi[(wn * 16 + l16) * LD + k_off + hi * 8]));
            const s16x8 bl = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sW_lo[(wn * 16 + l16) * LD + k_off + hi * 8]));
            acc = wmma_bf16(ah, bh, acc);
            acc = wmma_bf16(ah, bl, acc);
            acc = wmma_bf16(al, bh, acc);
        }
        sync_lds();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = bm + wm * 16 + 8 * hi + r;
        const int n = bn + wn * 16 + l16;
        if (m < M && n < N) Y[static_cast<size_t>(m) * N + n] = acc[r];
    }
}

extern "C" {

#define DEF_BF16X2_GEMV(MT) \
__global__ void __launch_bounds__(256) k_linear_bf16x2_gemv_m##MT(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) { \
    linear_bf16x2_gemv_impl<MT, false>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M); \
} \
__global__ void __launch_bounds__(256) k_linear_bf16x2_hiocc_m##MT(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) { \
    linear_bf16x2_gemv_impl<MT, true>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M); \
}
DEF_BF16X2_GEMV(1)
DEF_BF16X2_GEMV(2)
DEF_BF16X2_GEMV(4)
DEF_BF16X2_GEMV(6)
DEF_BF16X2_GEMV(8)
#undef DEF_BF16X2_GEMV

__global__ void __launch_bounds__(128) k_linear_bf16x2_wmma_b16n64(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    gemm_bf16x2_m16_impl<64, 1, false>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_linear_bf16x2_wmma_b16n32(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    gemm_bf16x2_m16_impl<32, 2, false>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(128) k_linear_bf16x2_wmma_b16n32_splitk(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    gemm_bf16x2_m16_impl<32, 2, true>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_bf16x2_lds_b16n4_k512(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_bf16x2_lds_b16_impl<4, 2, 512>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_bf16x2_lds_b16n4_k256(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    linear_bf16x2_lds_b16_impl<4, 2, 256>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
__global__ void __launch_bounds__(256) k_linear_bf16x2_wmma_b32n64(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    gemm_bf16x2_b32n64_k64_impl(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}

}  // extern "C"

// Fused single-launch MoE `pro_gate`:
// CTAs `blockIdx.x < latent/64` run pipelined S8_K_W32 down_proj (b16n64_pipe / b32n64_pipe) + optional FWHT64 -> d_z_rot.
// CTAs `blockIdx.x >= latent/64` run deterministic FP32-activation LDS BF16x2 gate (b16n4_k512 / k256) -> d_gate_logits.
template <int BMT, bool TWO_TERM>
__device__ void moe_pro_down_fwht_and_gate_w32_impl(
    const uint8_t* __restrict__ W_down, int32_t latent, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    float* __restrict__ z_rot, int32_t do_fwht,
    const uint32_t* __restrict__ W_gate, int32_t E,
    const float* __restrict__ X_f32, float* __restrict__ gate_logits,
    int32_t M) {
    constexpr int BN_W = 64, BK = 256, G = 4, LDW = BK + 8, TILE_BYTES = 2096;
    constexpr int KC_G = (BMT == 16) ? 512 : 256;
    constexpr int EPT_G = KC_G / 64;
    union SharedProGate {
        struct {
            __attribute__((aligned(16))) int8_t sWq[BN_W * LDW];
            __attribute__((aligned(16))) float sWs[BN_W * G];
            __attribute__((aligned(16))) int8_t sXq0[4 * BMT * 72];
            __attribute__((aligned(16))) int8_t sXq1[TWO_TERM ? (4 * BMT * 72) : 16];
            float sXd0[4 * BMT];
            float sXd1[TWO_TERM ? (4 * BMT) : 4];
        } d;
        struct {
            float red[BMT == 16 ? (4 * 16 * 16) : 4];
            float act[BMT * 64];
        } e;
        union {
            __attribute__((aligned(16))) float sX[16 * KC_G];
            float red[4][2][16];
        } g;
    };
    __shared__ SharedProGate sh;

    const int n_down_blks = latent >> 6;
    const int bx = static_cast<int32_t>(blockIdx.x);
    const int bm = static_cast<int32_t>(blockIdx.y) * BMT;
    const int mc_blk = (M - bm < BMT) ? (M - bm) : BMT;
    if (mc_blk <= 0) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;

    if (bx < n_down_blks) {
        const int l16 = lane & 15, hi = lane >> 4;
        const int bn = bx * BN_W;
        const int nsb = K >> 8, ng_tot = K >> 6;
        const int n_tiles_r = latent >> 3;
        if (nsb <= 0) return;

        int rt = (bn >> 3) + wave;
        if (rt >= n_tiles_r) rt = n_tiles_r - 1;
        const uint8_t* tile_base = W_down + static_cast<size_t>(rt) * nsb * TILE_BYTES;

        const int wn = wave & 3;
        const int wm = (BMT == 32) ? (wave >> 2) : 0;
        const int kw = (BMT == 16) ? (wave >> 2) : 0;
        const int wm_base = wm * 16;
        const int brow[1] = {wn * 16};
        const int drow = wave * 8;
        const int col_off = lane * 8;

        fv8 acc[1][1];
        acc[0][0] = fv8_zero();

        uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile_base + lane * 4) : 0u;
        uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile_base + 16 + lane * 4) : 0u;
        const uint4* qptr0 = reinterpret_cast<const uint4*>(tile_base + 48 + lane * 16);
        uint4 q01 = qptr0[0 * 32], q23 = qptr0[1 * 32], q45 = qptr0[2 * 32], q67 = qptr0[3 * 32];

        for (int sb = 0; sb < nsb; ++sb) {
            uint32_t dp[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);

            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 0) * LDW + col_off]) = make_uint2(q01.x, q01.y);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 1) * LDW + col_off]) = make_uint2(q01.z, q01.w);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 2) * LDW + col_off]) = make_uint2(q23.x, q23.y);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 3) * LDW + col_off]) = make_uint2(q23.z, q23.w);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 4) * LDW + col_off]) = make_uint2(q45.x, q45.y);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 5) * LDW + col_off]) = make_uint2(q45.z, q45.w);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 6) * LDW + col_off]) = make_uint2(q67.x, q67.y);
            *reinterpret_cast<uint2*>(&sh.d.sWq[(drow + 7) * LDW + col_off]) = make_uint2(q67.z, q67.w);
            if (lane < 8) {
                const uint16_t d16 = static_cast<uint16_t>((dp[lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu);
                const float df = fp16_bits_to_f32(d16) * (1.0f / 255.0f);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sh.d.sWs[(drow + lane) * G + g] = df * static_cast<float>((sc_row >> (8 * g)) & 0xFFu);
                }
            }

            const int g_base = sb << 2;
            const size_t xk_base = static_cast<size_t>(sb) * 256;
            constexpr int TOTAL_U4 = BMT * 16;
            for (int idx = tid; idx < TOTAL_U4; idx += 256) {
                const int g = (BMT == 16) ? (idx >> 6) : (idx >> 7);
                const int qr = (BMT == 16) ? ((idx >> 2) & 15) : ((idx >> 2) & 31);
                const int qsub = idx & 3;
                const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
                const int s_off = (g * BMT + qr) * 72 + qsub * 16;
                const size_t goff = static_cast<size_t>(qrow) * K + xk_base + (g << 6) + (qsub << 4);
                const uint4 a0 = *reinterpret_cast<const uint4*>(X_q0 + goff);
                uint32_t* dst0 = reinterpret_cast<uint32_t*>(sh.d.sXq0 + s_off);
                *reinterpret_cast<uint2*>(dst0 + 0) = make_uint2(a0.x, a0.y);
                *reinterpret_cast<uint2*>(dst0 + 2) = make_uint2(a0.z, a0.w);
                if constexpr (TWO_TERM) {
                    const uint4 b0 = *reinterpret_cast<const uint4*>(X_q1 + goff);
                    uint32_t* dst1 = reinterpret_cast<uint32_t*>(sh.d.sXq1 + s_off);
                    *reinterpret_cast<uint2*>(dst1 + 0) = make_uint2(b0.x, b0.y);
                    *reinterpret_cast<uint2*>(dst1 + 2) = make_uint2(b0.z, b0.w);
                }
            }
            if (tid < 4 * BMT) {
                const int g = (BMT == 16) ? (tid >> 4) : (tid >> 5);
                const int qr = (BMT == 16) ? (tid & 15) : (tid & 31);
                const int qrow = (bm + qr < M) ? (bm + qr) : (M - 1);
                sh.d.sXd0[g * BMT + qr] = X_d0[static_cast<size_t>(qrow) * ng_tot + g_base + g];
                if constexpr (TWO_TERM) {
                    sh.d.sXd1[g * BMT + qr] = X_d1[static_cast<size_t>(qrow) * ng_tot + g_base + g];
                }
            }
            sync_lds();

            uint32_t nd_pair = 0u, nsc_row = 0u;
            uint4 nq01 = {}, nq23 = {}, nq45 = {}, nq67 = {};
            if (sb + 1 < nsb) {
                const uint8_t* ntile = tile_base + static_cast<size_t>(sb + 1) * TILE_BYTES;
                nd_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(ntile + lane * 4) : 0u;
                nsc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(ntile + 16 + lane * 4) : 0u;
                const uint4* nqptr = reinterpret_cast<const uint4*>(ntile + 48 + lane * 16);
                nq01 = nqptr[0 * 32]; nq23 = nqptr[1 * 32]; nq45 = nqptr[2 * 32]; nq67 = nqptr[3 * 32];
            }

            if constexpr (BMT == 16) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sg = (sub << 1) + kw;
                    const float ws_n[1] = {sh.d.sWs[(brow[0] + l16) * G + sg]};
                    const int8_t* x0_sub = sh.d.sXq0 + sg * (16 * 72);
                    const float* d0_sub = sh.d.sXd0 + sg * 16;
                    wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.d.sWq, d0_sub, ws_n, 0, brow, sg, l16, hi, acc);
                    if constexpr (TWO_TERM) {
                        const int8_t* x1_sub = sh.d.sXq1 + sg * (16 * 72);
                        const float* d1_sub = sh.d.sXd1 + sg * 16;
                        wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.d.sWq, d1_sub, ws_n, 0, brow, sg, l16, hi, acc);
                    }
                }
            } else {
                if constexpr (TWO_TERM) {
#pragma unroll 1
                    for (int sg = 0; sg < 4; ++sg) {
                        const float ws_n[1] = {sh.d.sWs[(brow[0] + l16) * G + sg]};
                        const int8_t* x0_sub = sh.d.sXq0 + sg * (32 * 72);
                        const float* d0_sub = sh.d.sXd0 + sg * 32;
                        wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.d.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                        const int8_t* x1_sub = sh.d.sXq1 + sg * (32 * 72);
                        const float* d1_sub = sh.d.sXd1 + sg * 32;
                        wmma_i8_sg_term<1, 1, LDW>(x1_sub, sh.d.sWq, d1_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                    }
                } else {
#pragma unroll
                    for (int sg = 0; sg < 4; ++sg) {
                        const float ws_n[1] = {sh.d.sWs[(brow[0] + l16) * G + sg]};
                        const int8_t* x0_sub = sh.d.sXq0 + sg * (32 * 72);
                        const float* d0_sub = sh.d.sXd0 + sg * 32;
                        wmma_i8_sg_term<1, 1, LDW>(x0_sub, sh.d.sWq, d0_sub, ws_n, wm_base, brow, sg, l16, hi, acc);
                    }
                }
            }
            if (sb + 1 < nsb) {
                d_pair = nd_pair; sc_row = nsc_row;
                q01 = nq01; q23 = nq23; q45 = nq45; q67 = nq67;
                sync_lds();
            }
        }

        sync_lds();
        if constexpr (BMT == 16) {
            if (kw == 1) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ml = 8 * hi + r;
                    sh.e.red[(wn * 16 + ml) * 16 + l16] = acc[0][0][r];
                }
            }
            sync_lds();
            if (kw == 0) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ml = 8 * hi + r;
                    if (ml < mc_blk) {
                        sh.e.act[ml * 64 + wn * 16 + l16] = acc[0][0][r] + sh.e.red[(wn * 16 + ml) * 16 + l16];
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ml = wm * 16 + acc_m(r, lane);
                const int nl = wn * 16 + acc_n(r, lane);
                if (ml < mc_blk) sh.e.act[ml * 64 + nl] = acc[0][0][r];
            }
        }
        sync_lds();
        for (int rm = wave; rm < mc_blk; rm += 8) {
            float u0 = sh.e.act[rm * 64 + lane];
            float u1 = sh.e.act[rm * 64 + lane + 32];
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t ob = static_cast<size_t>(bm + rm) * latent + bn;
            z_rot[ob + lane] = u0;
            z_rot[ob + lane + 32] = u1;
        }
    } else {
        const int gbx = bx - n_down_blks;
        const int r_loc = wave >> 1;
        const int k_wave = wave & 1;
        const int row = gbx * 4 + r_loc;
        const bool row_ok = (row < E);
        const uint32_t* wp = row_ok ? (W_gate + static_cast<size_t>(row) * K) : W_gate;
        const bool x_vec = ((reinterpret_cast<uintptr_t>(X_f32) & 15u) == 0u) && ((K & 3) == 0);
        const bool w_vec = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) && ((K & 3) == 0);
        const int lane_g = (k_wave << 5) + lane;
        constexpr int N_SUB = BMT / 16;

        for (int sub_m = 0; sub_m < N_SUB; ++sub_m) {
            const int bm_s = bm + sub_m * 16;
            const int mc = (M - bm_s < 16) ? (M - bm_s) : 16;
            if (mc <= 0) break;

            float acc[16];
#pragma unroll
            for (int mm = 0; mm < 16; ++mm) acc[mm] = 0.0f;

            for (int k0 = 0; k0 < K; k0 += KC_G) {
                const int kc = (K - k0 < KC_G) ? (K - k0) : KC_G;
                if (x_vec && ((kc & 3) == 0)) {
                    const int kc4 = kc >> 2;
                    for (int i = tid; i < mc * kc4; i += 256) {
                        const int mm = i / kc4;
                        const int c = (i - mm * kc4) << 2;
                        *reinterpret_cast<float4*>(&sh.g.sX[mm * KC_G + c]) =
                            *reinterpret_cast<const float4*>(X_f32 + static_cast<size_t>(bm_s + mm) * K + k0 + c);
                    }
                } else {
                    for (int i = tid; i < mc * kc; i += 256) {
                        const int mm = i / kc;
                        const int c = i - mm * kc;
                        sh.g.sX[mm * KC_G + c] = X_f32[static_cast<size_t>(bm_s + mm) * K + k0 + c];
                    }
                }
                sync_lds();

                if (row_ok) {
                    const uint32_t* wk = wp + k0;
                    if (w_vec && kc == KC_G) {
                        if constexpr (EPT_G == 4) {
                            const int c = lane_g << 2;
                            const uint4 wv = *reinterpret_cast<const uint4*>(wk + c);
                            const float w0 = __builtin_bit_cast(float, wv.x << 16) + __builtin_bit_cast(float, wv.x & 0xFFFF0000u);
                            const float w1 = __builtin_bit_cast(float, wv.y << 16) + __builtin_bit_cast(float, wv.y & 0xFFFF0000u);
                            const float w2 = __builtin_bit_cast(float, wv.z << 16) + __builtin_bit_cast(float, wv.z & 0xFFFF0000u);
                            const float w3 = __builtin_bit_cast(float, wv.w << 16) + __builtin_bit_cast(float, wv.w & 0xFFFF0000u);
#pragma unroll
                            for (int mm = 0; mm < 16; ++mm) {
                                if (mm < mc) {
                                    const float4 xv = *reinterpret_cast<const float4*>(&sh.g.sX[mm * KC_G + c]);
                                    acc[mm] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mm]))));
                                }
                            }
                        } else {
                            const int c0 = lane_g << 2;
                            const int c1 = c0 + 256;
                            const uint4 wv0 = *reinterpret_cast<const uint4*>(wk + c0);
                            const uint4 wv1 = *reinterpret_cast<const uint4*>(wk + c1);
                            const float w0 = __builtin_bit_cast(float, wv0.x << 16) + __builtin_bit_cast(float, wv0.x & 0xFFFF0000u);
                            const float w1 = __builtin_bit_cast(float, wv0.y << 16) + __builtin_bit_cast(float, wv0.y & 0xFFFF0000u);
                            const float w2 = __builtin_bit_cast(float, wv0.z << 16) + __builtin_bit_cast(float, wv0.z & 0xFFFF0000u);
                            const float w3 = __builtin_bit_cast(float, wv0.w << 16) + __builtin_bit_cast(float, wv0.w & 0xFFFF0000u);
                            const float w4 = __builtin_bit_cast(float, wv1.x << 16) + __builtin_bit_cast(float, wv1.x & 0xFFFF0000u);
                            const float w5 = __builtin_bit_cast(float, wv1.y << 16) + __builtin_bit_cast(float, wv1.y & 0xFFFF0000u);
                            const float w6 = __builtin_bit_cast(float, wv1.z << 16) + __builtin_bit_cast(float, wv1.z & 0xFFFF0000u);
                            const float w7 = __builtin_bit_cast(float, wv1.w << 16) + __builtin_bit_cast(float, wv1.w & 0xFFFF0000u);
#pragma unroll
                            for (int mm = 0; mm < 16; ++mm) {
                                if (mm < mc) {
                                    const float4 xv0 = *reinterpret_cast<const float4*>(&sh.g.sX[mm * KC_G + c0]);
                                    const float4 xv1 = *reinterpret_cast<const float4*>(&sh.g.sX[mm * KC_G + c1]);
                                    acc[mm] = fmaf(w0, xv0.x, fmaf(w1, xv0.y, fmaf(w2, xv0.z, fmaf(w3, xv0.w, acc[mm]))));
                                    acc[mm] = fmaf(w4, xv1.x, fmaf(w5, xv1.y, fmaf(w6, xv1.z, fmaf(w7, xv1.w, acc[mm]))));
                                }
                            }
                        }
                    } else {
                        for (int col = lane_g; col < kc; col += 64) {
                            const uint32_t wu = wk[col];
                            const float w = __builtin_bit_cast(float, wu << 16) + __builtin_bit_cast(float, wu & 0xFFFF0000u);
#pragma unroll
                            for (int mm = 0; mm < 16; ++mm) {
                                if (mm < mc) acc[mm] = fmaf(w, sh.g.sX[mm * KC_G + col], acc[mm]);
                            }
                        }
                    }
                }
                sync_lds();
            }

            if (row_ok) {
#pragma unroll
                for (int mm = 0; mm < 16; ++mm) {
                    if (mm < mc) {
                        const float sum = wave32_sum(acc[mm]);
                        if (lane == 0) sh.g.red[r_loc][k_wave][mm] = sum;
                    }
                }
            }
            sync_lds();
            if (row_ok && k_wave == 0 && lane < mc) {
                gate_logits[static_cast<size_t>(bm_s + lane) * E + row] =
                    sh.g.red[r_loc][0][lane] + sh.g.red[r_loc][1][lane];
            }
            if (sub_m + 1 < N_SUB) sync_lds();
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_moe_pro_down_fwht_and_gate_w32_1t_b16(
    uint64_t w_down, int32_t latent, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t z_rot, int32_t do_fwht,
    uint64_t w_gate, int32_t E, uint64_t x_f32, uint64_t gate_logits, int32_t M) {
    (void)xq1; (void)xd1;
    moe_pro_down_fwht_and_gate_w32_impl<16, false>(
        reinterpret_cast<const uint8_t*>(w_down), latent, K,
        reinterpret_cast<const int8_t*>(xq0), nullptr,
        reinterpret_cast<const float*>(xd0), nullptr,
        reinterpret_cast<float*>(z_rot), do_fwht,
        reinterpret_cast<const uint32_t*>(w_gate), E,
        reinterpret_cast<const float*>(x_f32), reinterpret_cast<float*>(gate_logits), M);
}
__global__ void __launch_bounds__(256) k_moe_pro_down_fwht_and_gate_w32_2t_b16(
    uint64_t w_down, int32_t latent, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t z_rot, int32_t do_fwht,
    uint64_t w_gate, int32_t E, uint64_t x_f32, uint64_t gate_logits, int32_t M) {
    moe_pro_down_fwht_and_gate_w32_impl<16, true>(
        reinterpret_cast<const uint8_t*>(w_down), latent, K,
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1),
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1),
        reinterpret_cast<float*>(z_rot), do_fwht,
        reinterpret_cast<const uint32_t*>(w_gate), E,
        reinterpret_cast<const float*>(x_f32), reinterpret_cast<float*>(gate_logits), M);
}
__global__ void __launch_bounds__(256) k_moe_pro_down_fwht_and_gate_w32_1t_b32(
    uint64_t w_down, int32_t latent, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t z_rot, int32_t do_fwht,
    uint64_t w_gate, int32_t E, uint64_t x_f32, uint64_t gate_logits, int32_t M) {
    (void)xq1; (void)xd1;
    moe_pro_down_fwht_and_gate_w32_impl<32, false>(
        reinterpret_cast<const uint8_t*>(w_down), latent, K,
        reinterpret_cast<const int8_t*>(xq0), nullptr,
        reinterpret_cast<const float*>(xd0), nullptr,
        reinterpret_cast<float*>(z_rot), do_fwht,
        reinterpret_cast<const uint32_t*>(w_gate), E,
        reinterpret_cast<const float*>(x_f32), reinterpret_cast<float*>(gate_logits), M);
}
__global__ void __launch_bounds__(256) k_moe_pro_down_fwht_and_gate_w32_2t_b32(
    uint64_t w_down, int32_t latent, int32_t K,
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1,
    uint64_t z_rot, int32_t do_fwht,
    uint64_t w_gate, int32_t E, uint64_t x_f32, uint64_t gate_logits, int32_t M) {
    moe_pro_down_fwht_and_gate_w32_impl<32, true>(
        reinterpret_cast<const uint8_t*>(w_down), latent, K,
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1),
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1),
        reinterpret_cast<float*>(z_rot), do_fwht,
        reinterpret_cast<const uint32_t*>(w_gate), E,
        reinterpret_cast<const float*>(x_f32), reinterpret_cast<float*>(gate_logits), M);
}
__global__ void __launch_bounds__(128) k_linear_bf16x2_wmma_b16n16_kw4(uint64_t W, int32_t N, int32_t K, uint64_t X, uint64_t Y, int32_t M) {
    gemm_bf16x2_m16_impl<16, 4, false>(reinterpret_cast<const uint32_t*>(W), N, K, reinterpret_cast<const float*>(X), reinterpret_cast<float*>(Y), M);
}
// Deterministic 8-wave BK=128 BF16x2 WMMA (BMT=16, BNW=16, KW=8 -> 0 atomics, fixed reduction order)
__global__ void __launch_bounds__(256) k_linear_bf16x2_wmma_b16n16_kw8(uint64_t W_addr, int32_t N, int32_t K, uint64_t X_addr, uint64_t Y_addr, int32_t M) {
    const uint32_t* __restrict__ W = reinterpret_cast<const uint32_t*>(W_addr);
    const float* __restrict__ X = reinterpret_cast<const float*>(X_addr);
    float* __restrict__ Y = reinterpret_cast<float*>(Y_addr);
    constexpr int BK = 128, LD = 136;
    union SharedB16N16K8 {
        struct {
            __attribute__((aligned(16))) uint16_t sX_hi[16 * LD];
            __attribute__((aligned(16))) uint16_t sX_lo[16 * LD];
            __attribute__((aligned(16))) uint16_t sW_hi[16 * LD];
            __attribute__((aligned(16))) uint16_t sW_lo[16 * LD];
        } k;
        float out[8][16][16];
    };
    __shared__ SharedB16N16K8 sh;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bn = blockIdx.x * 16, bm = blockIdx.y * 16;
    fv8 acc = fv8_zero();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kc = (K - k0 < BK) ? (K - k0) : BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int elem4 = it * 256 + tid;
            const int r = elem4 >> 5;
            const int c = (elem4 & 31) << 2;
            uint2 xhi = make_uint2(0u, 0u), xlo = make_uint2(0u, 0u);
            if (bm + r < M && c + 3 < kc) {
                const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(bm + r) * K + k0 + c);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                f32_to_bf16x2_u16(xv.x, h0, l0);
                f32_to_bf16x2_u16(xv.y, h1, l1);
                f32_to_bf16x2_u16(xv.z, h2, l2);
                f32_to_bf16x2_u16(xv.w, h3, l3);
                xhi = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                 static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                xlo = make_uint2(static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
                                 static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
            }
            *reinterpret_cast<uint2*>(&sh.k.sX_hi[r * LD + c]) = xhi;
            *reinterpret_cast<uint2*>(&sh.k.sX_lo[r * LD + c]) = xlo;

            uint2 whi = make_uint2(0u, 0u), wlo = make_uint2(0u, 0u);
            if (bn + r < N && c + 3 < kc) {
                const uint4 wv = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(bn + r) * K + k0 + c);
                whi = make_uint2((wv.x & 0xFFFFu) | (wv.y << 16), (wv.z & 0xFFFFu) | (wv.w << 16));
                wlo = make_uint2((wv.x >> 16) | (wv.y & 0xFFFF0000u), (wv.z >> 16) | (wv.w & 0xFFFF0000u));
            }
            *reinterpret_cast<uint2*>(&sh.k.sW_hi[r * LD + c]) = whi;
            *reinterpret_cast<uint2*>(&sh.k.sW_lo[r * LD + c]) = wlo;
        }
        sync_lds();

        if ((wave << 4) < kc) {
            const int k_off = wave * 16;
            const s16x8 ah = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sX_hi[l16 * LD + k_off + hi * 8]));
            const s16x8 al = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sX_lo[l16 * LD + k_off + hi * 8]));
            const s16x8 bh = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sW_hi[l16 * LD + k_off + hi * 8]));
            const s16x8 bl = __builtin_bit_cast(s16x8, *reinterpret_cast<const uint4*>(&sh.k.sW_lo[l16 * LD + k_off + hi * 8]));
            acc = wmma_bf16(ah, bh, acc);
            acc = wmma_bf16(ah, bl, acc);
            acc = wmma_bf16(al, bh, acc);
        }
        sync_lds();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) sh.out[wave][8 * hi + r][l16] = acc[r];
    sync_lds();
    const int ml = tid >> 4;
    const int nl = tid & 15;
    const int m = bm + ml;
    const int n = bn + nl;
    if (m < M && n < N) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += sh.out[k][ml][nl];
        Y[static_cast<size_t>(m) * N + n] = s;
    }
}

}  // extern "C"

// Fused S8_K_W32 GEMV (M <= 8, N >= 4096, KW=1 or KW=2: 64 rows/CTA) -> clamped ReLU^2 -> optional FWHT64 -> Q8_G64 quant
template <int MT, bool TWO_TERM_IN, int KW = 1>
__device__ void linear_s8k_w32_preq_relu2_fwht_q8_impl(
    const uint8_t* __restrict__ W, int32_t N, int32_t K,
    const int8_t* __restrict__ X_q0, const int8_t* __restrict__ X_q1,
    const float* __restrict__ X_d0, const float* __restrict__ X_d1,
    int8_t* __restrict__ y_q0, int8_t* __restrict__ y_q1,
    float* __restrict__ y_d0, float* __restrict__ y_d1,
    float* __restrict__ y_f32_opt,
    int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_term_out) {
    constexpr int KC = (KW > 1)
        ? 2048
        : (TWO_TERM_IN ? ((MT <= 2) ? 4096 : (MT <= 5) ? 2048 : 1024) : ((MT <= 5) ? 4096 : 2048));
    constexpr int TB = 256 * KW;
    constexpr int TILE_BYTES = 2096;
    constexpr int NG_C = KC >> 6;
    union SharedBuf {
        struct {
            __attribute__((aligned(16))) int8_t q0[MT * KC];
            __attribute__((aligned(16))) int8_t q1[TWO_TERM_IN ? (MT * KC) : 16];
            float d0[MT * NG_C];
            float d1[TWO_TERM_IN ? (MT * NG_C) : 4];
        } k;
        float act[(KW > 1 ? 2 : 1) * MT * 64];
    };
    __shared__ SharedBuf sh;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int u8 = lane & 7;
    const int tile_loc = (KW == 1) ? wave : (wave >> 1);
    const int k_wave = (KW == 1) ? 0 : (wave & 1);
    const int rt = blockIdx.x * 8 + tile_loc;
    const int row0 = rt * 8;
    const int nsb = K >> 8;
    const int ng_tot = K >> 6;
    const int ng_out = N >> 6;

    const uint8_t* tile_base = (row0 < N) ? (W + static_cast<size_t>(rt) * nsb * TILE_BYTES) : W;

    float acc[8][MT];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0 < KC) ? (K - k0) : KC;
        const int n16 = kc >> 4;
        for (int i = tid; i < M * n16; i += TB) {
            const int m = i / n16;
            const int c = (i - m * n16) << 4;
            const size_t goff = static_cast<size_t>(m) * K + k0 + c;
            const size_t loff = static_cast<size_t>(m) * KC + c;
            *reinterpret_cast<uint4*>(sh.k.q0 + loff) = *reinterpret_cast<const uint4*>(X_q0 + goff);
            if constexpr (TWO_TERM_IN) {
                *reinterpret_cast<uint4*>(sh.k.q1 + loff) = *reinterpret_cast<const uint4*>(X_q1 + goff);
            }
        }
        const int ngc = kc >> 6;
        const int g0 = k0 >> 6;
        for (int i = tid; i < M * ngc; i += TB) {
            const int m = i / ngc;
            const int gg = i - m * ngc;
            sh.k.d0[m * NG_C + gg] = X_d0[static_cast<size_t>(m) * ng_tot + g0 + gg];
            if constexpr (TWO_TERM_IN) {
                sh.k.d1[m * NG_C + gg] = X_d1[static_cast<size_t>(m) * ng_tot + g0 + gg];
            }
        }
        sync_lds();

        if (row0 < N) {
            const int sb0 = k0 >> 8;
            const int nsbc = kc >> 8;
            for (int s = k_wave; s < nsbc; s += KW) {
                const uint8_t* tile = tile_base + static_cast<size_t>(sb0 + s) * TILE_BYTES;
                const uint32_t d_pair = (lane < 4) ? *reinterpret_cast<const uint32_t*>(tile + lane * 4) : 0u;
                const uint32_t sc_row = (lane < 8) ? *reinterpret_cast<const uint32_t*>(tile + 16 + lane * 4) : 0u;
                uint32_t dp[4], sr[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) dp[k] = __shfl(d_pair, k, 32);
#pragma unroll
                for (int r = 0; r < 8; ++r) sr[r] = __shfl(sc_row, r, 32);

                const uint4* qptr = reinterpret_cast<const uint4*>(tile + 48 + lane * 16);
                const uint4 q01 = qptr[0 * 32];
                const uint4 q23 = qptr[1 * 32];
                const uint4 q45 = qptr[2 * 32];
                const uint4 q67 = qptr[3 * 32];

                const int sg_loc = (s << 2) + g;
                const int xoff_base = (s << 8) + (g << 6) + (u8 << 3);

                float eff[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint16_t d16 = static_cast<uint16_t>((dp[r >> 1] >> (16 * (r & 1))) & 0xFFFFu);
                    const uint8_t sc_g = static_cast<uint8_t>((sr[r] >> (8 * g)) & 0xFFu);
                    eff[r] = fp16_bits_to_f32(d16) * (static_cast<float>(sc_g) * (1.0f / 255.0f));
                }

                const uint32_t w0s[8] = {q01.x, q01.z, q23.x, q23.z, q45.x, q45.z, q67.x, q67.z};
                const uint32_t w1s[8] = {q01.y, q01.w, q23.y, q23.w, q45.y, q45.w, q67.y, q67.w};

                if constexpr (MT <= 5) {
                    int32_t x0a[MT], x0b[MT];
                    int32_t x1a[TWO_TERM_IN ? MT : 1], x1b[TWO_TERM_IN ? MT : 1];
                    float d0[MT];
                    float d1[TWO_TERM_IN ? MT : 1];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const uint2 u0 = *reinterpret_cast<const uint2*>(sh.k.q0 + m * KC + xoff_base);
                            x0a[m] = static_cast<int32_t>(u0.x);
                            x0b[m] = static_cast<int32_t>(u0.y);
                            d0[m] = sh.k.d0[m * NG_C + sg_loc];
                            if constexpr (TWO_TERM_IN) {
                                const uint2 u1 = *reinterpret_cast<const uint2*>(sh.k.q1 + m * KC + xoff_base);
                                x1a[m] = static_cast<int32_t>(u1.x);
                                x1b[m] = static_cast<int32_t>(u1.y);
                                d1[m] = sh.k.d1[m * NG_C + sg_loc];
                            }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        const float er = eff[r];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                int i0 = sdot4_i32(w0, x0a[m], 0);
                                i0 = sdot4_i32(w1, x0b[m], i0);
                                if constexpr (TWO_TERM_IN) {
                                    int i1 = sdot4_i32(w0, x1a[m], 0);
                                    i1 = sdot4_i32(w1, x1b[m], i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * d0[m],
                                                     fmaf(static_cast<float>(i1), er * d1[m], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * d0[m], acc[r][m]);
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t w0 = static_cast<int32_t>(w0s[r]);
                        const int32_t w1 = static_cast<int32_t>(w1s[r]);
                        const float er = eff[r];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                const uint2 u0 = *reinterpret_cast<const uint2*>(sh.k.q0 + m * KC + xoff_base);
                                int i0 = sdot4_i32(w0, static_cast<int32_t>(u0.x), 0);
                                i0 = sdot4_i32(w1, static_cast<int32_t>(u0.y), i0);
                                if constexpr (TWO_TERM_IN) {
                                    const uint2 u1 = *reinterpret_cast<const uint2*>(sh.k.q1 + m * KC + xoff_base);
                                    int i1 = sdot4_i32(w0, static_cast<int32_t>(u1.x), 0);
                                    i1 = sdot4_i32(w1, static_cast<int32_t>(u1.y), i1);
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * sh.k.d0[m * NG_C + sg_loc],
                                                     fmaf(static_cast<float>(i1), er * sh.k.d1[m * NG_C + sg_loc], acc[r][m]));
                                } else {
                                    acc[r][m] = fmaf(static_cast<float>(i0), er * sh.k.d0[m * NG_C + sg_loc], acc[r][m]);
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
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M && row0 + r < N) {
                    const float sum = wave32_sum(acc[r][m]);
                    if (lane == 0) {
                        const float act = d_clamped_relu2(sum, clamp_scale);
                        sh.act[m * 64 + tile_loc * 8 + r] = act;
                        if (y_f32_opt) y_f32_opt[static_cast<size_t>(m) * N + row0 + r] = act;
                    }
                }
            }
        }
    } else {
        const int stride_m = MT * 64;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M && row0 + r < N) {
                    const float sum = wave32_sum(acc[r][m]);
                    if (lane == 0) sh.act[k_wave * stride_m + m * 64 + tile_loc * 8 + r] = sum;
                }
            }
        }
        sync_lds();
        if (k_wave == 0 && lane == 0 && row0 < N) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (row0 + r >= N) break;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int off = m * 64 + tile_loc * 8 + r;
                        const float act = d_clamped_relu2(sh.act[off] + sh.act[stride_m + off], clamp_scale);
                        sh.act[off] = act;
                        if (y_f32_opt) y_f32_opt[static_cast<size_t>(m) * N + row0 + r] = act;
                    }
                }
            }
        }
    }
    sync_lds();

    const int g_out = static_cast<int>(blockIdx.x);
    if (wave < M && g_out < ng_out) {
        const int m = wave;
        float u0 = sh.act[m * 64 + lane];
        float u1 = sh.act[m * 64 + lane + 32];
        if (do_fwht) wave32_fwht64(u0, u1, lane);
        const size_t qbase = static_cast<size_t>(m) * N + static_cast<size_t>(g_out) * 64;
        const size_t dbase = static_cast<size_t>(m) * ng_out + g_out;
        if (two_term_out) {
            wave32_quant_q8_g64<true>(u0, u1, lane, y_q0 + qbase, y_q1 + qbase, y_d0 + dbase, y_d1 + dbase);
        } else {
            wave32_quant_q8_g64<false>(u0, u1, lane, y_q0 + qbase, nullptr, y_d0 + dbase, nullptr);
        }
    }
}

extern "C" {

#define DEF_S8K_W32_RELU_FWHT_Q8(MT) \
__global__ void __launch_bounds__(256) k_lin_w32_1t_s8_k_relu2_fwht_q8_m##MT( \
    uint64_t W, int32_t N, int32_t K, \
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1, \
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1, \
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) { \
    linear_s8k_w32_preq_relu2_fwht_q8_impl<MT, false, 1>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(xq0), nullptr, \
        reinterpret_cast<const float*>(xd0), nullptr, \
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1), \
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1), \
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out); \
} \
__global__ void __launch_bounds__(256) k_lin_w32_2t_s8_k_relu2_fwht_q8_m##MT( \
    uint64_t W, int32_t N, int32_t K, \
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1, \
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1, \
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) { \
    linear_s8k_w32_preq_relu2_fwht_q8_impl<MT, true, 1>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1), \
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1), \
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1), \
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1), \
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out); \
} \
__global__ void __launch_bounds__(512) k_lin_w32_1t_s8_k_relu2_fwht_q8_kw2_m##MT( \
    uint64_t W, int32_t N, int32_t K, \
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1, \
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1, \
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) { \
    linear_s8k_w32_preq_relu2_fwht_q8_impl<MT, false, 2>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(xq0), nullptr, \
        reinterpret_cast<const float*>(xd0), nullptr, \
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1), \
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1), \
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out); \
} \
__global__ void __launch_bounds__(512) k_lin_w32_2t_s8_k_relu2_fwht_q8_kw2_m##MT( \
    uint64_t W, int32_t N, int32_t K, \
    uint64_t xq0, uint64_t xq1, uint64_t xd0, uint64_t xd1, \
    uint64_t yq0, uint64_t yq1, uint64_t yd0, uint64_t yd1, \
    uint64_t y_f32, int32_t M, float clamp_scale, int32_t do_fwht, int32_t two_out) { \
    linear_s8k_w32_preq_relu2_fwht_q8_impl<MT, true, 2>( \
        reinterpret_cast<const uint8_t*>(W), N, K, \
        reinterpret_cast<const int8_t*>(xq0), reinterpret_cast<const int8_t*>(xq1), \
        reinterpret_cast<const float*>(xd0), reinterpret_cast<const float*>(xd1), \
        reinterpret_cast<int8_t*>(yq0), reinterpret_cast<int8_t*>(yq1), \
        reinterpret_cast<float*>(yd0), reinterpret_cast<float*>(yd1), \
        reinterpret_cast<float*>(y_f32), M, clamp_scale, do_fwht, two_out); \
}
DEF_S8K_W32_RELU_FWHT_Q8(1)
DEF_S8K_W32_RELU_FWHT_Q8(2)
DEF_S8K_W32_RELU_FWHT_Q8(4)
DEF_S8K_W32_RELU_FWHT_Q8(6)
DEF_S8K_W32_RELU_FWHT_Q8(8)
#undef DEF_S8K_W32_RELU_FWHT_Q8

}  // extern "C"
