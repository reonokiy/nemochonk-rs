// norms_wide.hip - Wide Residual, Norms, FWHT64, Clamped ReLU2, and Fused Q8_G64 Quantizers
#pragma once

#include "common.hip"

extern "C" {

__global__ void __launch_bounds__(256) k_init_streams(
    uint64_t emb_addr, uint64_t streams_addr, int32_t T, int32_t S, int32_t D) {
    const float* __restrict__ emb = reinterpret_cast<const float*>(emb_addr);
    float* __restrict__ streams = reinterpret_cast<float*>(streams_addr);
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const float v = emb[static_cast<size_t>(t) * D + d];
    for (int s = 0; s < S; ++s) {
        streams[(static_cast<size_t>(t) * S + s) * D + d] = v;
    }
}

__global__ void __launch_bounds__(256) k_init_streams_f4(
    uint64_t emb_addr, uint64_t streams_addr, int32_t T, int32_t S, int32_t D4) {
    const float4* __restrict__ emb = reinterpret_cast<const float4*>(emb_addr);
    float4* __restrict__ streams = reinterpret_cast<float4*>(streams_addr);
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d4 >= D4) return;
    const float4 v = emb[static_cast<size_t>(t) * D4 + d4];
    for (int s = 0; s < S; ++s) {
        streams[(static_cast<size_t>(t) * S + s) * D4 + d4] = v;
    }
}

__global__ void __launch_bounds__(256) k_wide_read_rmsnorm(
    uint64_t streams_addr, uint64_t r_logit_addr, uint64_t norm_w_addr,
    uint64_t out_addr, int32_t T, int32_t S, int32_t D, float eps) {
    __shared__ float sm[8];
    const float* __restrict__ streams = reinterpret_cast<const float*>(streams_addr);
    const float* __restrict__ r_logit = reinterpret_cast<const float*>(r_logit_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    float rw[8];
    for (int s = 0; s < S; ++s) rw[s] = d_sigmoid(r_logit[s]);

    const float* sp = streams + static_cast<size_t>(t) * S * D;
    float* op = out + static_cast<size_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) acc = fmaf(rw[s], sp[static_cast<size_t>(s) * D + d], acc);
        op[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += 256) {
        op[d] = op[d] * inv * norm_w[d];
    }
}

__global__ void __launch_bounds__(256) k_wide_read_rmsnorm_q8(
    uint64_t streams_addr, uint64_t r_logit_addr, uint64_t norm_w_addr,
    uint64_t out_f32_addr, uint64_t q0_addr, uint64_t q1_addr,
    uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t S, int32_t D, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ float sm[8];
    const float* __restrict__ streams = reinterpret_cast<const float*>(streams_addr);
    const float* __restrict__ r_logit = reinterpret_cast<const float*>(r_logit_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;

    float rw[8];
    for (int s = 0; s < S; ++s) rw[s] = d_sigmoid(r_logit[s]);
    const float* sp = streams + static_cast<size_t>(t) * S * D;

    if (ng <= 64) {
        float x0[8], x1[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float a0 = 0.0f, a1 = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const size_t soff = static_cast<size_t>(s) * D;
                    a0 = fmaf(rw[s], sp[soff + d0], a0);
                    a1 = fmaf(rw[s], sp[soff + d1], a1);
                }
                x0[k] = a0;
                x1[k] = a1;
                ss = fmaf(a0, a0, fmaf(a1, a1, ss));
            }
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = x0[k] * inv * norm_w[d0];
                float u1 = x1[k] * inv * norm_w[d1];
                if (out_f32) {
                    const size_t ob = static_cast<size_t>(t) * D;
                    out_f32[ob + d0] = u0;
                    out_f32[ob + d1] = u1;
                }
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(t) * ng + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    } else {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) acc = fmaf(rw[s], sp[static_cast<size_t>(s) * D + d], acc);
            if (out_f32) out_f32[static_cast<size_t>(t) * D + d] = acc;
            ss = fmaf(acc, acc, ss);
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float u0, u1;
            if (out_f32) {
                const size_t ob = static_cast<size_t>(t) * D;
                u0 = out_f32[ob + d0] * inv * norm_w[d0];
                u1 = out_f32[ob + d1] * inv * norm_w[d1];
                out_f32[ob + d0] = u0;
                out_f32[ob + d1] = u1;
            } else {
                float a0 = 0.0f, a1 = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const size_t soff = static_cast<size_t>(s) * D;
                    a0 = fmaf(rw[s], sp[soff + d0], a0);
                    a1 = fmaf(rw[s], sp[soff + d1], a1);
                }
                u0 = a0 * inv * norm_w[d0];
                u1 = a1 * inv * norm_w[d1];
            }
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * ng + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_wide_write(
    uint64_t src_streams_addr, uint64_t dst_streams_addr,
    uint64_t u_a_addr, uint64_t u_b_addr,
    uint64_t write_logit_addr, uint64_t ret_logit_addr,
    int32_t T, int32_t S, int32_t D, float max_forget) {
    const float* __restrict__ src_streams = reinterpret_cast<const float*>(src_streams_addr);
    float* __restrict__ dst_streams = reinterpret_cast<float*>(dst_streams_addr);
    const float* __restrict__ u_a = reinterpret_cast<const float*>(u_a_addr);
    const float* __restrict__ u_b = reinterpret_cast<const float*>(u_b_addr);
    const float* __restrict__ write_logit = reinterpret_cast<const float*>(write_logit_addr);
    const float* __restrict__ ret_logit = reinterpret_cast<const float*>(ret_logit_addr);

    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const size_t idx = static_cast<size_t>(t) * D + d;
    const float u = u_a[idx] + (u_b ? u_b[idx] : 0.0f);
    for (int s = 0; s < S; ++s) {
        const float alpha = 2.0f * d_sigmoid(write_logit[s]);
        const float gamma = 1.0f - max_forget * d_sigmoid(-ret_logit[s]);
        const size_t off = (static_cast<size_t>(t) * S + s) * D + d;
        dst_streams[off] = fmaf(gamma, src_streams[off], alpha * u);
    }
}

__global__ void __launch_bounds__(256) k_wide_write_f4(
    uint64_t src_streams_addr, uint64_t dst_streams_addr,
    uint64_t u_a_addr, uint64_t u_b_addr,
    uint64_t write_logit_addr, uint64_t ret_logit_addr,
    int32_t T, int32_t S, int32_t D4, float max_forget) {
    const float4* __restrict__ src_streams = reinterpret_cast<const float4*>(src_streams_addr);
    float4* __restrict__ dst_streams = reinterpret_cast<float4*>(dst_streams_addr);
    const float4* __restrict__ u_a = reinterpret_cast<const float4*>(u_a_addr);
    const float4* __restrict__ u_b = reinterpret_cast<const float4*>(u_b_addr);
    const float* __restrict__ write_logit = reinterpret_cast<const float*>(write_logit_addr);
    const float* __restrict__ ret_logit = reinterpret_cast<const float*>(ret_logit_addr);

    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d4 >= D4) return;
    const size_t idx = static_cast<size_t>(t) * D4 + d4;
    float4 u = u_a[idx];
    if (u_b) {
        const float4 b = u_b[idx];
        u.x += b.x; u.y += b.y; u.z += b.z; u.w += b.w;
    }
    for (int s = 0; s < S; ++s) {
        const float alpha = 2.0f * d_sigmoid(write_logit[s]);
        const float gamma = 1.0f - max_forget * d_sigmoid(-ret_logit[s]);
        const size_t off = (static_cast<size_t>(t) * S + s) * D4 + d4;
        const float4 sv = src_streams[off];
        float4 dv;
        dv.x = fmaf(gamma, sv.x, alpha * u.x);
        dv.y = fmaf(gamma, sv.y, alpha * u.y);
        dv.z = fmaf(gamma, sv.z, alpha * u.z);
        dv.w = fmaf(gamma, sv.w, alpha * u.w);
        dst_streams[off] = dv;
    }
}

__global__ void __launch_bounds__(256) k_rmsnorm_f32(
    uint64_t x_addr, uint64_t weight_addr, uint64_t out_addr,
    int32_t T, int32_t D, float eps) {
    __shared__ float sm[8];
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xp = x + static_cast<size_t>(t) * D;
    float* op = out + static_cast<size_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = xp[d];
        ss = fmaf(v, v, ss);
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += 256) op[d] = xp[d] * inv * weight[d];
}

__global__ void __launch_bounds__(256) k_rmsnorm_q8(
    uint64_t x_addr, uint64_t weight_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t D, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ float sm[8];
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;
    const float* xp = x + static_cast<size_t>(t) * D;

    if (ng <= 64) {
        float x0[8], x1[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const float v0 = xp[d0];
                const float v1 = xp[d1];
                x0[k] = v0;
                x1[k] = v1;
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = x0[k] * inv * weight[d0];
                float u1 = x1[k] * inv * weight[d1];
                if (out_f32) {
                    const size_t ob = static_cast<size_t>(t) * D;
                    out_f32[ob + d0] = u0;
                    out_f32[ob + d1] = u1;
                }
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(t) * ng + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    } else {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += 256) {
            const float v = xp[d];
            ss = fmaf(v, v, ss);
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float u0 = xp[d0] * inv * weight[d0];
            float u1 = xp[d1] * inv * weight[d1];
            if (out_f32) {
                const size_t ob = static_cast<size_t>(t) * D;
                out_f32[ob + d0] = u0;
                out_f32[ob + d1] = u1;
            }
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * ng + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_add_rmsnorm_f32(
    uint64_t a_addr, uint64_t b_addr, uint64_t weight_addr,
    uint64_t sum_out_addr, uint64_t norm_out_addr,
    int32_t T, int32_t D, float eps) {
    __shared__ float sm[8];
    const float* __restrict__ a = reinterpret_cast<const float*>(a_addr);
    const float* __restrict__ b = reinterpret_cast<const float*>(b_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    float* __restrict__ sum_out = reinterpret_cast<float*>(sum_out_addr);
    float* __restrict__ norm_out = reinterpret_cast<float*>(norm_out_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const size_t base = static_cast<size_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = a[base + d] + b[base + d];
        sum_out[base + d] = v;
        ss = fmaf(v, v, ss);
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += 256) norm_out[base + d] = sum_out[base + d] * inv * weight[d];
}

__global__ void __launch_bounds__(256) k_add_rmsnorm_q8(
    uint64_t a_addr, uint64_t b_addr, uint64_t weight_addr,
    uint64_t sum_out_addr, uint64_t norm_out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t D, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ float sm[8];
    const float* __restrict__ a = reinterpret_cast<const float*>(a_addr);
    const float* __restrict__ b = reinterpret_cast<const float*>(b_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    float* __restrict__ sum_out = reinterpret_cast<float*>(sum_out_addr);
    float* __restrict__ norm_out_f32 = reinterpret_cast<float*>(norm_out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;
    const size_t base = static_cast<size_t>(t) * D;

    if (ng <= 64) {
        float x0[8], x1[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const float v0 = a[base + d0] + b[base + d0];
                const float v1 = a[base + d1] + b[base + d1];
                sum_out[base + d0] = v0;
                sum_out[base + d1] = v1;
                x0[k] = v0;
                x1[k] = v1;
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = x0[k] * inv * weight[d0];
                float u1 = x1[k] * inv * weight[d1];
                if (norm_out_f32) {
                    norm_out_f32[base + d0] = u0;
                    norm_out_f32[base + d1] = u1;
                }
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = base + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(t) * ng + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    } else {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += 256) {
            const float v = a[base + d] + b[base + d];
            sum_out[base + d] = v;
            ss = fmaf(v, v, ss);
        }
        const float ws = wave32_sum(ss);
        if (lane == 0) sm[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float u0 = sum_out[base + d0] * inv * weight[d0];
            float u1 = sum_out[base + d1] * inv * weight[d1];
            if (norm_out_f32) {
                norm_out_f32[base + d0] = u0;
                norm_out_f32[base + d1] = u1;
            }
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = base + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * ng + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_mtp_concat_rmsnorm(
    uint64_t emb_addr, uint64_t h_prev_addr,
    uint64_t w_e_addr, uint64_t w_h_addr,
    uint64_t out_cat_addr, int32_t T, int32_t D, float eps) {
    __shared__ float sm[8];
    const float* __restrict__ emb = reinterpret_cast<const float*>(emb_addr);
    const float* __restrict__ h_prev = reinterpret_cast<const float*>(h_prev_addr);
    const float* __restrict__ w_e = reinterpret_cast<const float*>(w_e_addr);
    const float* __restrict__ w_h = reinterpret_cast<const float*>(w_h_addr);
    float* __restrict__ out_cat = reinterpret_cast<float*>(out_cat_addr);

    const int t = blockIdx.x;
    const int part = blockIdx.y;
    if (t >= T || part >= 2) return;
    const float* xp = (part == 0 ? emb : h_prev) + static_cast<size_t>(t) * D;
    const float* wp = (part == 0 ? w_e : w_h);
    float* op = out_cat + static_cast<size_t>(t) * (2 * D) + static_cast<size_t>(part) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = xp[d];
        ss = fmaf(v, v, ss);
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += 256) op[d] = xp[d] * inv * wp[d];
}

__global__ void __launch_bounds__(256) k_mtp_concat_rmsnorm_q8(
    uint64_t emb_addr, uint64_t h_prev_addr,
    uint64_t w_e_addr, uint64_t w_h_addr,
    uint64_t out_cat_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t D, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ float sm[8];
    const float* __restrict__ emb = reinterpret_cast<const float*>(emb_addr);
    const float* __restrict__ h_prev = reinterpret_cast<const float*>(h_prev_addr);
    const float* __restrict__ w_e = reinterpret_cast<const float*>(w_e_addr);
    const float* __restrict__ w_h = reinterpret_cast<const float*>(w_h_addr);
    float* __restrict__ out_cat_f32 = reinterpret_cast<float*>(out_cat_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int t = blockIdx.x;
    const int part = blockIdx.y;
    if (t >= T || part >= 2) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;
    const int ng2 = 2 * ng;
    const float* xp = (part == 0 ? emb : h_prev) + static_cast<size_t>(t) * D;
    const float* wp = (part == 0 ? w_e : w_h);

    float x0[8], x1[8];
    float ss = 0.0f;
    if (ng <= 64) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const float v0 = xp[d0];
                const float v1 = xp[d1];
                x0[k] = v0;
                x1[k] = v1;
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += 256) {
            const float v = xp[d];
            ss = fmaf(v, v, ss);
        }
    }
    const float ws = wave32_sum(ss);
    if (lane == 0) sm[wave] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    const size_t row_off = static_cast<size_t>(t) * (2 * D) + static_cast<size_t>(part) * D;
    const size_t d_row_off = static_cast<size_t>(t) * ng2 + static_cast<size_t>(part) * ng;
    if (ng <= 64) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = x0[k] * inv * wp[d0];
                float u1 = x1[k] * inv * wp[d1];
                if (out_cat_f32) {
                    out_cat_f32[row_off + d0] = u0;
                    out_cat_f32[row_off + d1] = u1;
                }
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = row_off + static_cast<size_t>(g) * 64;
                const size_t dbase = d_row_off + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    } else {
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float u0 = xp[d0] * inv * wp[d0];
            float u1 = xp[d1] * inv * wp[d1];
            if (out_cat_f32) {
                out_cat_f32[row_off + d0] = u0;
                out_cat_f32[row_off + d1] = u1;
            }
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = row_off + static_cast<size_t>(g) * 64;
            const size_t dbase = d_row_off + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_layernorm_f32(
    uint64_t x_addr, uint64_t weight_addr, uint64_t bias_addr,
    uint64_t out_addr, int32_t T, int32_t D, int32_t x_stride, float eps) {
    __shared__ float sm_sum[8], sm_sq[8];
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    const float* __restrict__ bias = reinterpret_cast<const float*>(bias_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xp = x + static_cast<size_t>(t) * x_stride;
    float* op = out + static_cast<size_t>(t) * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = xp[d];
        s1 += v;
        s2 = fmaf(v, v, s2);
    }
    const float w1 = wave32_sum(s1);
    const float w2 = wave32_sum(s2);
    if ((threadIdx.x & 31) == 0) {
        sm_sum[threadIdx.x >> 5] = w1;
        sm_sq[threadIdx.x >> 5] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int w = 0; w < 8; ++w) { t1 += sm_sum[w]; t2 += sm_sq[w]; }
        const float mean = t1 / static_cast<float>(D);
        const float var = fmaxf(0.0f, t2 / static_cast<float>(D) - mean * mean);
        sm_sum[0] = mean;
        sm_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = sm_sum[0];
    const float inv = sm_sq[0];
    for (int d = threadIdx.x; d < D; d += 256) {
        op[d] = (xp[d] - mean) * inv * weight[d] + bias[d];
    }
}

__global__ void __launch_bounds__(256) k_layernorm_fwht_q8(
    uint64_t x_addr, uint64_t weight_addr, uint64_t bias_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t D, int32_t x_stride, float eps, int32_t do_fwht, int32_t two_term) {
    __shared__ float sm_sum[8];
    __shared__ float sm_sq[8];
    const float* __restrict__ x = reinterpret_cast<const float*>(x_addr);
    const float* __restrict__ weight = reinterpret_cast<const float*>(weight_addr);
    const float* __restrict__ bias = reinterpret_cast<const float*>(bias_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;
    const float* xp = x + static_cast<size_t>(t) * x_stride;

    if (ng <= 64) {
        float x0[8], x1[8];
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const float v0 = xp[d0];
                const float v1 = xp[d1];
                x0[k] = v0;
                x1[k] = v1;
                s1 += v0 + v1;
                s2 = fmaf(v0, v0, fmaf(v1, v1, s2));
            }
        }
        const float w1 = wave32_sum(s1);
        const float w2 = wave32_sum(s2);
        if (lane == 0) {
            sm_sum[wave] = w1;
            sm_sq[wave] = w2;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float t1 = 0.0f, t2 = 0.0f;
            for (int w = 0; w < 8; ++w) { t1 += sm_sum[w]; t2 += sm_sq[w]; }
            const float mean = t1 / static_cast<float>(D);
            const float var = fmaxf(0.0f, t2 / static_cast<float>(D) - mean * mean);
            sm_sum[0] = mean;
            sm_sq[0] = rsqrtf(var + eps);
        }
        __syncthreads();
        const float mean = sm_sum[0];
        const float inv = sm_sq[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                float u0 = (x0[k] - mean) * inv * weight[d0] + bias[d0];
                float u1 = (x1[k] - mean) * inv * weight[d1] + bias[d1];
                if (out_f32) {
                    const size_t fbase = static_cast<size_t>(t) * D;
                    out_f32[fbase + d0] = u0;
                    out_f32[fbase + d1] = u1;
                }
                if (do_fwht) wave32_fwht64(u0, u1, lane);
                const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(t) * ng + g;
                if (two_term) {
                    wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
    } else {
        float s1 = 0.0f, s2 = 0.0f;
        for (int d = threadIdx.x; d < D; d += 256) {
            const float v = xp[d];
            s1 += v;
            s2 = fmaf(v, v, s2);
        }
        const float w1 = wave32_sum(s1);
        const float w2 = wave32_sum(s2);
        if (lane == 0) {
            sm_sum[wave] = w1;
            sm_sq[wave] = w2;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float t1 = 0.0f, t2 = 0.0f;
            for (int w = 0; w < 8; ++w) { t1 += sm_sum[w]; t2 += sm_sq[w]; }
            const float mean = t1 / static_cast<float>(D);
            const float var = fmaxf(0.0f, t2 / static_cast<float>(D) - mean * mean);
            sm_sum[0] = mean;
            sm_sq[0] = rsqrtf(var + eps);
        }
        __syncthreads();
        const float mean = sm_sum[0];
        const float inv = sm_sq[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            float u0 = (xp[d0] - mean) * inv * weight[d0] + bias[d0];
            float u1 = (xp[d1] - mean) * inv * weight[d1] + bias[d1];
            if (out_f32) {
                const size_t fbase = static_cast<size_t>(t) * D;
                out_f32[fbase + d0] = u0;
                out_f32[fbase + d1] = u1;
            }
            if (do_fwht) wave32_fwht64(u0, u1, lane);
            const size_t qbase = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * ng + g;
            if (two_term) {
                wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            } else {
                wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_add3_f32(
    uint64_t out_addr, uint64_t a_addr, uint64_t b_addr, uint64_t c_addr, uint64_t n) {
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const float* __restrict__ a = reinterpret_cast<const float*>(a_addr);
    const float* __restrict__ b = reinterpret_cast<const float*>(b_addr);
    const float* __restrict__ c = reinterpret_cast<const float*>(c_addr);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i] + c[i];
}

__global__ void __launch_bounds__(256) k_add_f32(
    uint64_t dst_addr, uint64_t src_addr, uint64_t n) {
    float* __restrict__ dst = reinterpret_cast<float*>(dst_addr);
    const float* __restrict__ src = reinterpret_cast<const float*>(src_addr);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256) k_clamped_relu2_f32(
    uint64_t in_addr, uint64_t out_addr, uint64_t n, float clamp_scale) {
    const float* __restrict__ in = reinterpret_cast<const float*>(in_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_clamped_relu2(in[i], clamp_scale);
}

__global__ void __launch_bounds__(256) k_clamped_relu2_fwht_q8(
    uint64_t in_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t T, int32_t D, float clamp_scale, int32_t do_fwht, int32_t two_term) {
    const float* __restrict__ in = reinterpret_cast<const float*>(in_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + wave;
    const int t = blockIdx.y;
    const int ng = D >> 6;
    if (t >= T || g >= ng) return;

    const size_t base = static_cast<size_t>(t) * D + static_cast<size_t>(g) * 64;
    float u0 = d_clamped_relu2(in[base + lane], clamp_scale);
    float u1 = d_clamped_relu2(in[base + lane + 32], clamp_scale);
    if (out_f32) {
        out_f32[base + lane] = u0;
        out_f32[base + lane + 32] = u1;
    }
    if (do_fwht) wave32_fwht64(u0, u1, lane);
    const size_t dbase = static_cast<size_t>(t) * ng + g;
    if (two_term) {
        wave32_quant_q8_g64<true>(u0, u1, lane, q0_out + base, q1_out + base, d0_out + dbase, d1_out + dbase);
    } else {
        wave32_quant_q8_g64<false>(u0, u1, lane, q0_out + base, nullptr, d0_out + dbase, nullptr);
    }
}

__global__ void __launch_bounds__(32) k_fwht64_f32(
    uint64_t in_addr, uint64_t out_addr, int32_t M, int32_t K) {
    const float* __restrict__ in = reinterpret_cast<const float*>(in_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 64;
    float v0 = in[base + lane];
    float v1 = in[base + lane + 32];
    wave32_fwht64(v0, v1, lane);
    out[base + lane] = v0;
    out[base + lane + 32] = v1;
}

}  // extern "C"

template <bool DO_FWHT>
__device__ __forceinline__ void quant_x_q8_g64_impl(
    const float* __restrict__ X,
    int8_t* __restrict__ q0_out, int8_t* __restrict__ q1_out,
    float* __restrict__ d0_out, float* __restrict__ d1_out,
    int32_t M, int32_t K, int32_t two_term) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    const int ng = K >> 6;
    if (m >= M || g >= ng) return;
    const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 64;
    const size_t dbase = static_cast<size_t>(m) * ng + g;
    float x0 = X[base + lane];
    float x1 = X[base + lane + 32];
    if constexpr (DO_FWHT) wave32_fwht64(x0, x1, lane);
    if (two_term) {
        wave32_quant_q8_g64<true>(x0, x1, lane, q0_out + base, q1_out + base, d0_out + dbase, d1_out + dbase);
    } else {
        wave32_quant_q8_g64<false>(x0, x1, lane, q0_out + base, nullptr, d0_out + dbase, nullptr);
    }
}

extern "C" {

__global__ void __launch_bounds__(256) k_quant_x_q8_g64(
    uint64_t x_addr, uint64_t q0_addr, uint64_t q1_addr,
    uint64_t d0_addr, uint64_t d1_addr,
    int32_t M, int32_t K, int32_t two_term) {
    quant_x_q8_g64_impl<false>(
        reinterpret_cast<const float*>(x_addr),
        reinterpret_cast<int8_t*>(q0_addr), reinterpret_cast<int8_t*>(q1_addr),
        reinterpret_cast<float*>(d0_addr), reinterpret_cast<float*>(d1_addr),
        M, K, two_term);
}

__global__ void __launch_bounds__(256) k_fwht64_quant_q8_g64(
    uint64_t x_addr, uint64_t q0_addr, uint64_t q1_addr,
    uint64_t d0_addr, uint64_t d1_addr,
    int32_t M, int32_t K, int32_t two_term) {
    quant_x_q8_g64_impl<true>(
        reinterpret_cast<const float*>(x_addr),
        reinterpret_cast<int8_t*>(q0_addr), reinterpret_cast<int8_t*>(q1_addr),
        reinterpret_cast<float*>(d0_addr), reinterpret_cast<float*>(d1_addr),
        M, K, two_term);
}

// Specialized low-VGPR 16-wave kernel for S==3, D==3072 (3 groups of 64 per wave, 16*3*64=3072).
__global__ void __launch_bounds__(512) k_wide_write_rmsnorm_q8_s3_d3072(
    uint64_t src_streams_addr, uint64_t dst_streams_addr,
    uint64_t u_a_addr, uint64_t u_b_addr,
    uint64_t write_logit_addr, uint64_t ret_logit_addr, float max_forget,
    uint64_t r_logit_addr, uint64_t norm_w_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t do_fwht, int32_t two_term,
    uint64_t sc_r_logit_addr, uint64_t sc_norm_w_addr, uint64_t sc_out_f32_addr,
    uint64_t sc_q0_addr, uint64_t sc_q1_addr, uint64_t sc_d0_addr, uint64_t sc_d1_addr,
    int32_t do_fwht_sc, int32_t two_term_sc,
    int32_t T, float eps) {
    __shared__ float sm_m[16];
    __shared__ float sm_sc[16];

    const int t = blockIdx.x;
    if (t >= T) return;

    const float* __restrict__ src_streams = reinterpret_cast<const float*>(src_streams_addr);
    float* __restrict__ dst_streams = reinterpret_cast<float*>(dst_streams_addr);
    const float* __restrict__ u_a = reinterpret_cast<const float*>(u_a_addr);
    const float* __restrict__ u_b = reinterpret_cast<const float*>(u_b_addr);
    const float* __restrict__ write_logit = reinterpret_cast<const float*>(write_logit_addr);
    const float* __restrict__ ret_logit = reinterpret_cast<const float*>(ret_logit_addr);
    const float* __restrict__ r_logit = reinterpret_cast<const float*>(r_logit_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);
    const float* __restrict__ sc_r_logit = reinterpret_cast<const float*>(sc_r_logit_addr);
    const float* __restrict__ sc_norm_w = reinterpret_cast<const float*>(sc_norm_w_addr);
    float* __restrict__ sc_out_f32 = reinterpret_cast<float*>(sc_out_f32_addr);
    int8_t* __restrict__ sc_q0 = reinterpret_cast<int8_t*>(sc_q0_addr);
    int8_t* __restrict__ sc_q1 = reinterpret_cast<int8_t*>(sc_q1_addr);
    float* __restrict__ sc_d0 = reinterpret_cast<float*>(sc_d0_addr);
    float* __restrict__ sc_d1 = reinterpret_cast<float*>(sc_d1_addr);

    constexpr int D = 3072;
    constexpr int NG = 48;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool has_main = (r_logit != nullptr && norm_w != nullptr);
    const bool has_sc = (sc_r_logit != nullptr && sc_norm_w != nullptr);

    const float alpha0 = 2.0f * d_sigmoid(write_logit[0]);
    const float alpha1 = 2.0f * d_sigmoid(write_logit[1]);
    const float alpha2 = 2.0f * d_sigmoid(write_logit[2]);
    const float gamma0 = 1.0f - max_forget * d_sigmoid(-ret_logit[0]);
    const float gamma1 = 1.0f - max_forget * d_sigmoid(-ret_logit[1]);
    const float gamma2 = 1.0f - max_forget * d_sigmoid(-ret_logit[2]);
    const float rw_m0 = has_main ? d_sigmoid(r_logit[0]) : 0.0f;
    const float rw_m1 = has_main ? d_sigmoid(r_logit[1]) : 0.0f;
    const float rw_m2 = has_main ? d_sigmoid(r_logit[2]) : 0.0f;
    const float rw_sc0 = has_sc ? d_sigmoid(sc_r_logit[0]) : 0.0f;
    const float rw_sc1 = has_sc ? d_sigmoid(sc_r_logit[1]) : 0.0f;
    const float rw_sc2 = has_sc ? d_sigmoid(sc_r_logit[2]) : 0.0f;

    const size_t t_base = static_cast<size_t>(t) * D;
    const float* sp = src_streams + static_cast<size_t>(t) * (3 * D);
    float* dp = dst_streams + static_cast<size_t>(t) * (3 * D);

    float x0[3], x1[3], s0_r[3], s1_r[3];
    float ss_m = 0.0f, ss_sc = 0.0f;
    if (do_fwht == 0 && do_fwht_sc == 0) {
        // Coalesced float2 path (d = g * 64 + 2 * lane) with packed uint16_t int8x2 Q8 stores.
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int g = wave + k * 16;
            const int d = g * 64 + 2 * lane;
            const float2 ua = *reinterpret_cast<const float2*>(u_a + t_base + d);
            const float2 ub = u_b ? *reinterpret_cast<const float2*>(u_b + t_base + d) : make_float2(0.0f, 0.0f);
            const float u0 = ua.x + ub.x;
            const float u1 = ua.y + ub.y;
            const float2 s0v = *reinterpret_cast<const float2*>(sp + d);
            const float2 s1v = *reinterpret_cast<const float2*>(sp + D + d);
            const float2 s2v = *reinterpret_cast<const float2*>(sp + 2 * D + d);
            const float n00 = fmaf(gamma0, s0v.x, alpha0 * u0);
            const float n01 = fmaf(gamma0, s0v.y, alpha0 * u1);
            const float n10 = fmaf(gamma1, s1v.x, alpha1 * u0);
            const float n11 = fmaf(gamma1, s1v.y, alpha1 * u1);
            const float n20 = fmaf(gamma2, s2v.x, alpha2 * u0);
            const float n21 = fmaf(gamma2, s2v.y, alpha2 * u1);
            *reinterpret_cast<float2*>(dp + d) = make_float2(n00, n01);
            *reinterpret_cast<float2*>(dp + D + d) = make_float2(n10, n11);
            *reinterpret_cast<float2*>(dp + 2 * D + d) = make_float2(n20, n21);
            const float am0 = has_main ? fmaf(rw_m2, n20, fmaf(rw_m1, n10, rw_m0 * n00)) : 0.0f;
            const float am1 = has_main ? fmaf(rw_m2, n21, fmaf(rw_m1, n11, rw_m0 * n01)) : 0.0f;
            const float as0 = has_sc ? fmaf(rw_sc2, n20, fmaf(rw_sc1, n10, rw_sc0 * n00)) : 0.0f;
            const float as1 = has_sc ? fmaf(rw_sc2, n21, fmaf(rw_sc1, n11, rw_sc0 * n01)) : 0.0f;
            x0[k] = am0; x1[k] = am1;
            s0_r[k] = as0; s1_r[k] = as1;
            ss_m = fmaf(am0, am0, fmaf(am1, am1, ss_m));
            ss_sc = fmaf(as0, as0, fmaf(as1, as1, ss_sc));
        }
        const float wsm = wave32_sum(ss_m);
        const float wssc = has_sc ? wave32_sum(ss_sc) : 0.0f;
        if (lane == 0) {
            sm_m[wave] = wsm;
            if (has_sc) sm_sc[wave] = wssc;
        }
        __syncthreads();
        if (wave == 0) {
            if (has_main) {
                const float tot_m = wave32_sum(lane < 16 ? sm_m[lane] : 0.0f);
                if (lane == 0) sm_m[0] = rsqrtf(tot_m * (1.0f / static_cast<float>(D)) + eps);
            }
            if (has_sc) {
                const float tot_sc = wave32_sum(lane < 16 ? sm_sc[lane] : 0.0f);
                if (lane == 0) sm_sc[0] = rsqrtf(tot_sc * (1.0f / static_cast<float>(D)) + eps);
            }
        }
        __syncthreads();
        const float inv_m = sm_m[0];
        const float inv_sc = sm_sc[0];
        auto quant_p2 = [&](bool two_t, float u0, float u1, int8_t* q0d, int8_t* q1d, float* d0d, float* d1d) {
            const float am0 = wave32_max(fmaxf(fabsf(u0), fabsf(u1)));
            const float d0 = am0 * (1.0f / 127.0f);
            const float inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            const int q0a = clamp_i8(u0 * inv0);
            const int q0b = clamp_i8(u1 * inv0);
            const uint16_t p0 = static_cast<uint16_t>(static_cast<uint8_t>(q0a)) |
                                (static_cast<uint16_t>(static_cast<uint8_t>(q0b)) << 8);
            *reinterpret_cast<uint16_t*>(q0d + 2 * lane) = p0;
            if (lane == 0) *d0d = d0;
            if (two_t) {
                const float r0 = u0 - d0 * static_cast<float>(q0a);
                const float r1 = u1 - d0 * static_cast<float>(q0b);
                const float am1 = wave32_max(fmaxf(fabsf(r0), fabsf(r1)));
                const float d1 = am1 * (1.0f / 127.0f);
                const float inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                const int q1a = clamp_i8(r0 * inv1);
                const int q1b = clamp_i8(r1 * inv1);
                const uint16_t p1 = static_cast<uint16_t>(static_cast<uint8_t>(q1a)) |
                                    (static_cast<uint16_t>(static_cast<uint8_t>(q1b)) << 8);
                *reinterpret_cast<uint16_t*>(q1d + 2 * lane) = p1;
                if (lane == 0) *d1d = d1;
            }
        };
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int g = wave + k * 16;
            const int d = g * 64 + 2 * lane;
            const size_t qbase = t_base + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * NG + g;
            if (has_main) {
                const float2 nw = *reinterpret_cast<const float2*>(norm_w + d);
                const float m0 = x0[k] * inv_m * nw.x;
                const float m1 = x1[k] * inv_m * nw.y;
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + t_base + d) = make_float2(m0, m1);
                if (q0_out) quant_p2(two_term != 0, m0, m1, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
            }
            if (has_sc) {
                const float2 nw = *reinterpret_cast<const float2*>(sc_norm_w + d);
                const float c0 = s0_r[k] * inv_sc * nw.x;
                const float c1 = s1_r[k] * inv_sc * nw.y;
                if (sc_out_f32) *reinterpret_cast<float2*>(sc_out_f32 + t_base + d) = make_float2(c0, c1);
                if (sc_q0) quant_p2(two_term_sc != 0, c0, c1, sc_q0 + qbase, sc_q1 + qbase, sc_d0 + dbase, sc_d1 + dbase);
            }
        }
        return;
    }

#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int g = wave + k * 16;
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        const float u0 = u_a[t_base + d0] + (u_b ? u_b[t_base + d0] : 0.0f);
        const float u1 = u_a[t_base + d1] + (u_b ? u_b[t_base + d1] : 0.0f);
        const float n00 = fmaf(gamma0, sp[d0], alpha0 * u0);
        const float n01 = fmaf(gamma0, sp[d1], alpha0 * u1);
        const float n10 = fmaf(gamma1, sp[D + d0], alpha1 * u0);
        const float n11 = fmaf(gamma1, sp[D + d1], alpha1 * u1);
        const float n20 = fmaf(gamma2, sp[2 * D + d0], alpha2 * u0);
        const float n21 = fmaf(gamma2, sp[2 * D + d1], alpha2 * u1);
        dp[d0] = n00; dp[d1] = n01;
        dp[D + d0] = n10; dp[D + d1] = n11;
        dp[2 * D + d0] = n20; dp[2 * D + d1] = n21;
        const float am0 = has_main ? fmaf(rw_m2, n20, fmaf(rw_m1, n10, rw_m0 * n00)) : 0.0f;
        const float am1 = has_main ? fmaf(rw_m2, n21, fmaf(rw_m1, n11, rw_m0 * n01)) : 0.0f;
        const float as0 = has_sc ? fmaf(rw_sc2, n20, fmaf(rw_sc1, n10, rw_sc0 * n00)) : 0.0f;
        const float as1 = has_sc ? fmaf(rw_sc2, n21, fmaf(rw_sc1, n11, rw_sc0 * n01)) : 0.0f;
        x0[k] = am0; x1[k] = am1;
        s0_r[k] = as0; s1_r[k] = as1;
        ss_m = fmaf(am0, am0, fmaf(am1, am1, ss_m));
        ss_sc = fmaf(as0, as0, fmaf(as1, as1, ss_sc));
    }
    const float wsm = wave32_sum(ss_m);
    const float wssc = has_sc ? wave32_sum(ss_sc) : 0.0f;
    if (lane == 0) {
        sm_m[wave] = wsm;
        if (has_sc) sm_sc[wave] = wssc;
    }
    __syncthreads();
    if (wave == 0) {
        if (has_main) {
            const float tot_m = wave32_sum(lane < 16 ? sm_m[lane] : 0.0f);
            if (lane == 0) sm_m[0] = rsqrtf(tot_m * (1.0f / static_cast<float>(D)) + eps);
        }
        if (has_sc) {
            const float tot_sc = wave32_sum(lane < 16 ? sm_sc[lane] : 0.0f);
            if (lane == 0) sm_sc[0] = rsqrtf(tot_sc * (1.0f / static_cast<float>(D)) + eps);
        }
    }
    __syncthreads();
    const float inv_m = sm_m[0];
    const float inv_sc = sm_sc[0];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int g = wave + k * 16;
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        const size_t qbase = t_base + static_cast<size_t>(g) * 64;
        const size_t dbase = static_cast<size_t>(t) * NG + g;
        if (has_main) {
            float m0 = x0[k] * inv_m * norm_w[d0];
            float m1 = x1[k] * inv_m * norm_w[d1];
            if (out_f32) {
                out_f32[t_base + d0] = m0;
                out_f32[t_base + d1] = m1;
            }
            if (q0_out) {
                if (do_fwht) wave32_fwht64(m0, m1, lane);
                if (two_term) {
                    wave32_quant_q8_g64<true>(m0, m1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                } else {
                    wave32_quant_q8_g64<false>(m0, m1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                }
            }
        }
        if (has_sc) {
            float c0 = s0_r[k] * inv_sc * sc_norm_w[d0];
            float c1 = s1_r[k] * inv_sc * sc_norm_w[d1];
            if (sc_out_f32) {
                sc_out_f32[t_base + d0] = c0;
                sc_out_f32[t_base + d1] = c1;
            }
            if (sc_q0) {
                if (do_fwht_sc) wave32_fwht64(c0, c1, lane);
                if (two_term_sc) {
                    wave32_quant_q8_g64<true>(c0, c1, lane, sc_q0 + qbase, sc_q1 + qbase, sc_d0 + dbase, sc_d1 + dbase);
                } else {
                    wave32_quant_q8_g64<false>(c0, c1, lane, sc_q0 + qbase, nullptr, sc_d0 + dbase, nullptr);
                }
            }
        }
    }
}

// Fuses wide_write + next block's wide_read_rmsnorm_q8 (+ optional side-channel early MoE rmsnorm/q8) in 1 launch (any T >= 1, S <= 16 fast register path)
__global__ void __launch_bounds__(256) k_wide_write_rmsnorm_q8(
    uint64_t src_streams_addr, uint64_t dst_streams_addr,
    uint64_t u_a_addr, uint64_t u_b_addr,
    uint64_t write_logit_addr, uint64_t ret_logit_addr, float max_forget,
    uint64_t r_logit_addr, uint64_t norm_w_addr, uint64_t out_f32_addr,
    uint64_t q0_addr, uint64_t q1_addr, uint64_t d0_addr, uint64_t d1_addr,
    int32_t do_fwht, int32_t two_term,
    uint64_t sc_r_logit_addr, uint64_t sc_norm_w_addr, uint64_t sc_out_f32_addr,
    uint64_t sc_q0_addr, uint64_t sc_q1_addr, uint64_t sc_d0_addr, uint64_t sc_d1_addr,
    int32_t do_fwht_sc, int32_t two_term_sc,
    int32_t T, int32_t S, int32_t D, float eps) {
    __shared__ float sm_m[8];
    __shared__ float sm_sc[8];

    const float* __restrict__ src_streams = reinterpret_cast<const float*>(src_streams_addr);
    float* __restrict__ dst_streams = reinterpret_cast<float*>(dst_streams_addr);
    const float* __restrict__ u_a = reinterpret_cast<const float*>(u_a_addr);
    const float* __restrict__ u_b = reinterpret_cast<const float*>(u_b_addr);
    const float* __restrict__ write_logit = reinterpret_cast<const float*>(write_logit_addr);
    const float* __restrict__ ret_logit = reinterpret_cast<const float*>(ret_logit_addr);
    const float* __restrict__ r_logit = reinterpret_cast<const float*>(r_logit_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out_f32 = reinterpret_cast<float*>(out_f32_addr);
    int8_t* __restrict__ q0_out = reinterpret_cast<int8_t*>(q0_addr);
    int8_t* __restrict__ q1_out = reinterpret_cast<int8_t*>(q1_addr);
    float* __restrict__ d0_out = reinterpret_cast<float*>(d0_addr);
    float* __restrict__ d1_out = reinterpret_cast<float*>(d1_addr);
    const float* __restrict__ sc_r_logit = reinterpret_cast<const float*>(sc_r_logit_addr);
    const float* __restrict__ sc_norm_w = reinterpret_cast<const float*>(sc_norm_w_addr);
    float* __restrict__ sc_out_f32 = reinterpret_cast<float*>(sc_out_f32_addr);
    int8_t* __restrict__ sc_q0 = reinterpret_cast<int8_t*>(sc_q0_addr);
    int8_t* __restrict__ sc_q1 = reinterpret_cast<int8_t*>(sc_q1_addr);
    float* __restrict__ sc_d0 = reinterpret_cast<float*>(sc_d0_addr);
    float* __restrict__ sc_d1 = reinterpret_cast<float*>(sc_d1_addr);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = D >> 6;
    const bool has_main = (r_logit != nullptr && norm_w != nullptr);
    const bool has_sc = (sc_r_logit != nullptr && sc_norm_w != nullptr);

    float alpha[16], gamma[16], rw_m[16], rw_sc[16];
    for (int s = 0; s < S; ++s) {
        alpha[s] = 2.0f * d_sigmoid(write_logit[s]);
        gamma[s] = 1.0f - max_forget * d_sigmoid(-ret_logit[s]);
        rw_m[s] = has_main ? d_sigmoid(r_logit[s]) : 0.0f;
        rw_sc[s] = has_sc ? d_sigmoid(sc_r_logit[s]) : 0.0f;
    }

    const size_t t_base = static_cast<size_t>(t) * D;
    const float* sp = src_streams + static_cast<size_t>(t) * S * D;
    float* dp = dst_streams + static_cast<size_t>(t) * S * D;

    if (ng <= 64) {
        float x0[8], x1[8];
        float s0_r[8], s1_r[8];
        float ss_m = 0.0f, ss_sc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const float u0 = u_a[t_base + d0] + (u_b ? u_b[t_base + d0] : 0.0f);
                const float u1 = u_a[t_base + d1] + (u_b ? u_b[t_base + d1] : 0.0f);
                float am0 = 0.0f, am1 = 0.0f;
                float as0 = 0.0f, as1 = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const size_t soff = static_cast<size_t>(s) * D;
                    const float n0 = fmaf(gamma[s], sp[soff + d0], alpha[s] * u0);
                    const float n1 = fmaf(gamma[s], sp[soff + d1], alpha[s] * u1);
                    dp[soff + d0] = n0;
                    dp[soff + d1] = n1;
                    if (has_main) {
                        am0 = fmaf(rw_m[s], n0, am0);
                        am1 = fmaf(rw_m[s], n1, am1);
                    }
                    if (has_sc) {
                        as0 = fmaf(rw_sc[s], n0, as0);
                        as1 = fmaf(rw_sc[s], n1, as1);
                    }
                }
                x0[k] = am0;
                x1[k] = am1;
                s0_r[k] = as0;
                s1_r[k] = as1;
                ss_m = fmaf(am0, am0, fmaf(am1, am1, ss_m));
                ss_sc = fmaf(as0, as0, fmaf(as1, as1, ss_sc));
            }
        }
        const float wsm = wave32_sum(ss_m);
        const float wssc = has_sc ? wave32_sum(ss_sc) : 0.0f;
        if (lane == 0) {
            sm_m[wave] = wsm;
            if (has_sc) sm_sc[wave] = wssc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (has_main) {
                float tm = 0.0f;
                for (int w = 0; w < 8; ++w) tm += sm_m[w];
                sm_m[0] = rsqrtf(tm / static_cast<float>(D) + eps);
            }
            if (has_sc) {
                float ts = 0.0f;
                for (int w = 0; w < 8; ++w) ts += sm_sc[w];
                sm_sc[0] = rsqrtf(ts / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_m = sm_m[0];
        const float inv_sc = sm_sc[0];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int g = wave + k * 8;
            if (g < ng) {
                const int d0 = g * 64 + lane;
                const int d1 = d0 + 32;
                const size_t qbase = t_base + static_cast<size_t>(g) * 64;
                const size_t dbase = static_cast<size_t>(t) * ng + g;
                if (has_main) {
                    float m0 = x0[k] * inv_m * norm_w[d0];
                    float m1 = x1[k] * inv_m * norm_w[d1];
                    if (out_f32) {
                        out_f32[t_base + d0] = m0;
                        out_f32[t_base + d1] = m1;
                    }
                    if (q0_out) {
                        if (do_fwht) wave32_fwht64(m0, m1, lane);
                        if (two_term) {
                            wave32_quant_q8_g64<true>(m0, m1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                        } else {
                            wave32_quant_q8_g64<false>(m0, m1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                        }
                    }
                }
                if (has_sc) {
                    float c0 = s0_r[k] * inv_sc * sc_norm_w[d0];
                    float c1 = s1_r[k] * inv_sc * sc_norm_w[d1];
                    if (sc_out_f32) {
                        sc_out_f32[t_base + d0] = c0;
                        sc_out_f32[t_base + d1] = c1;
                    }
                    if (sc_q0) {
                        if (do_fwht_sc) wave32_fwht64(c0, c1, lane);
                        if (two_term_sc) {
                            wave32_quant_q8_g64<true>(c0, c1, lane, sc_q0 + qbase, sc_q1 + qbase, sc_d0 + dbase, sc_d1 + dbase);
                        } else {
                            wave32_quant_q8_g64<false>(c0, c1, lane, sc_q0 + qbase, nullptr, sc_d0 + dbase, nullptr);
                        }
                    }
                }
            }
        }
    } else {
        float ss_m = 0.0f, ss_sc = 0.0f;
        for (int d = threadIdx.x; d < D; d += 256) {
            const float uv = u_a[t_base + d] + (u_b ? u_b[t_base + d] : 0.0f);
            float am = 0.0f, as = 0.0f;
            for (int s = 0; s < S; ++s) {
                const size_t soff = static_cast<size_t>(s) * D;
                const float nv = fmaf(gamma[s], sp[soff + d], alpha[s] * uv);
                dp[soff + d] = nv;
                if (has_main) am = fmaf(rw_m[s], nv, am);
                if (has_sc) as = fmaf(rw_sc[s], nv, as);
            }
            if (out_f32 && has_main) out_f32[t_base + d] = am;
            if (sc_out_f32 && has_sc) sc_out_f32[t_base + d] = as;
            ss_m = fmaf(am, am, ss_m);
            ss_sc = fmaf(as, as, ss_sc);
        }
        const float wsm = wave32_sum(ss_m);
        const float wssc = has_sc ? wave32_sum(ss_sc) : 0.0f;
        if (lane == 0) {
            sm_m[wave] = wsm;
            if (has_sc) sm_sc[wave] = wssc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (has_main) {
                float tm = 0.0f;
                for (int w = 0; w < 8; ++w) tm += sm_m[w];
                sm_m[0] = rsqrtf(tm / static_cast<float>(D) + eps);
            }
            if (has_sc) {
                float ts = 0.0f;
                for (int w = 0; w < 8; ++w) ts += sm_sc[w];
                sm_sc[0] = rsqrtf(ts / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_m = sm_m[0];
        const float inv_sc = sm_sc[0];
        for (int g = wave; g < ng; g += 8) {
            const int d0 = g * 64 + lane;
            const int d1 = d0 + 32;
            const size_t qbase = t_base + static_cast<size_t>(g) * 64;
            const size_t dbase = static_cast<size_t>(t) * ng + g;
            if (has_main) {
                float m0, m1;
                if (out_f32) {
                    m0 = out_f32[t_base + d0] * inv_m * norm_w[d0];
                    m1 = out_f32[t_base + d1] * inv_m * norm_w[d1];
                    out_f32[t_base + d0] = m0;
                    out_f32[t_base + d1] = m1;
                } else {
                    float a0 = 0.0f, a1 = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        const size_t soff = static_cast<size_t>(s) * D;
                        a0 = fmaf(rw_m[s], dp[soff + d0], a0);
                        a1 = fmaf(rw_m[s], dp[soff + d1], a1);
                    }
                    m0 = a0 * inv_m * norm_w[d0];
                    m1 = a1 * inv_m * norm_w[d1];
                }
                if (q0_out) {
                    if (do_fwht) wave32_fwht64(m0, m1, lane);
                    if (two_term) {
                        wave32_quant_q8_g64<true>(m0, m1, lane, q0_out + qbase, q1_out + qbase, d0_out + dbase, d1_out + dbase);
                    } else {
                        wave32_quant_q8_g64<false>(m0, m1, lane, q0_out + qbase, nullptr, d0_out + dbase, nullptr);
                    }
                }
            }
            if (has_sc) {
                float c0, c1;
                if (sc_out_f32) {
                    c0 = sc_out_f32[t_base + d0] * inv_sc * sc_norm_w[d0];
                    c1 = sc_out_f32[t_base + d1] * inv_sc * sc_norm_w[d1];
                    sc_out_f32[t_base + d0] = c0;
                    sc_out_f32[t_base + d1] = c1;
                } else {
                    float a0 = 0.0f, a1 = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        const size_t soff = static_cast<size_t>(s) * D;
                        a0 = fmaf(rw_sc[s], dp[soff + d0], a0);
                        a1 = fmaf(rw_sc[s], dp[soff + d1], a1);
                    }
                    c0 = a0 * inv_sc * sc_norm_w[d0];
                    c1 = a1 * inv_sc * sc_norm_w[d1];
                }
                if (sc_q0) {
                    if (do_fwht_sc) wave32_fwht64(c0, c1, lane);
                    if (two_term_sc) {
                        wave32_quant_q8_g64<true>(c0, c1, lane, sc_q0 + qbase, sc_q1 + qbase, sc_d0 + dbase, sc_d1 + dbase);
                    } else {
                        wave32_quant_q8_g64<false>(c0, c1, lane, sc_q0 + qbase, nullptr, sc_d0 + dbase, nullptr);
                    }
                }
            }
        }
    }
}

}  // extern "C"
