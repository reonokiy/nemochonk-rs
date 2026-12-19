// gdp.hip - Fused Gated DeltaNet / GDP (M) Kernels with MTP Checkpoint Slots
#pragma once

#include "common.hip"

template <int DK, int KHH, int R_WAVE, bool FUSED_GATED>
__device__ __forceinline__ void gdp_recurrent_scan_core(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_logit,
    const float* __restrict__ beta_logit,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    float* __restrict__ state_S,
    float* __restrict__ o_out,
    const float* __restrict__ og,
    const float* __restrict__ norm_w,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride, int32_t og_stride,
    int32_t has_lb, float lb, float eps,
    float* __restrict__ ck_S, uint64_t ck_slot_stride, int32_t ck_slots) {
    __shared__ float s_tmp[FUSED_GATED ? 64 : 4];
    __shared__ float s_wsum[FUSED_GATED ? 16 : 4];
    __shared__ float s_inv;

    constexpr int NCI = (DK + 31) >> 5;
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r0 = FUSED_GATED ? (wave * R_WAVE) : (blockIdx.x * (4 * R_WAVE) + wave * R_WAVE);
    if (h >= H_v) return;
    if (!FUSED_GATED && r0 >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    float* Sh = state_S + static_cast<size_t>(h) * D_v * DK;
    float s_reg[R_WAVE][NCI];
#pragma unroll
    for (int ri = 0; ri < R_WAVE; ++ri) {
        const int r = r0 + ri;
#pragma unroll
        for (int ci = 0; ci < NCI; ++ci) {
            const int c = lane + ci * 32;
            s_reg[ri][ci] = (r < D_v && c < DK) ? Sh[static_cast<size_t>(r) * DK + c] : 0.0f;
        }
    }

    for (int t = 0; t < T; ++t) {
        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);

#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri)
#pragma unroll
            for (int ci = 0; ci < NCI; ++ci) s_reg[ri][ci] *= eg;

        const float* kt = k + (static_cast<size_t>(t) * H_qk + h_qk) * KHH * DK;
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * KHH * D_v;
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * KHH;

#pragma unroll
        for (int p = 0; p < KHH; ++p) {
            const float bp = d_sigmoid(blt[p]);
            float kv[NCI];
#pragma unroll
            for (int ci = 0; ci < NCI; ++ci) kv[ci] = kt[static_cast<size_t>(p) * DK + lane + ci * 32];
#pragma unroll
            for (int ri = 0; ri < R_WAVE; ++ri) {
                if (r0 + ri < D_v) {
                    float dot = 0.0f;
#pragma unroll
                    for (int ci = 0; ci < NCI; ++ci) dot = fmaf(s_reg[ri][ci], kv[ci], dot);
                    const float delta = bp * (vt[static_cast<size_t>(p) * D_v + r0 + ri] - wave32_sum(dot));
#pragma unroll
                    for (int ci = 0; ci < NCI; ++ci) s_reg[ri][ci] = fmaf(delta, kv[ci], s_reg[ri][ci]);
                }
            }
        }

        const float* qt = q + (static_cast<size_t>(t) * H_qk + h_qk) * DK;
        float qv[NCI];
#pragma unroll
        for (int ci = 0; ci < NCI; ++ci) qv[ci] = qt[lane + ci * 32];

        float wave_ss = 0.0f;
        const size_t og_base = FUSED_GATED ? (static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * D_v) : 0;
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const int r = r0 + ri;
            if (r < D_v) {
                float dot = 0.0f;
#pragma unroll
                for (int ci = 0; ci < NCI; ++ci) dot = fmaf(s_reg[ri][ci], qv[ci], dot);
                const float ov = wave32_sum(dot);
                if (lane == 0) {
                    if constexpr (FUSED_GATED) {
                        const float gated = ov * d_silu(og[og_base + r]);
                        s_tmp[r] = gated;
                        wave_ss = fmaf(gated, gated, wave_ss);
                    } else {
                        o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r] = ov;
                    }
                }
            }
        }
        if constexpr (FUSED_GATED) {
            if (lane == 0) s_wsum[wave] = wave_ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                constexpr int NW_S = 64 / R_WAVE;
#pragma unroll
                for (int w = 0; w < NW_S; ++w) tot += s_wsum[w];
                s_inv = rsqrtf(tot / static_cast<float>(D_v) + eps);
            }
            __syncthreads();
            if (tid < D_v) {
                o_out[(static_cast<size_t>(t) * H_v + h) * D_v + tid] =
                    s_tmp[tid] * s_inv * norm_w[static_cast<size_t>(h) * D_v + tid];
            }
            if (t + 1 < T) __syncthreads();
        }
        if (ck_S && t < ck_slots) {
            float* ck_Sh = ck_S + static_cast<size_t>(t) * ck_slot_stride + static_cast<size_t>(h) * D_v * DK;
#pragma unroll
            for (int ri = 0; ri < R_WAVE; ++ri) {
                const int r = r0 + ri;
                if (r < D_v) {
#pragma unroll
                    for (int ci = 0; ci < NCI; ++ci) ck_Sh[static_cast<size_t>(r) * DK + lane + ci * 32] = s_reg[ri][ci];
                }
            }
        }
    }

#pragma unroll
    for (int ri = 0; ri < R_WAVE; ++ri) {
        const int r = r0 + ri;
        if (r < D_v) {
#pragma unroll
            for (int ci = 0; ci < NCI; ++ci) Sh[static_cast<size_t>(r) * DK + lane + ci * 32] = s_reg[ri][ci];
        }
    }
}

template <int DK, int KHH>
__device__ void gdp_recurrent_scan_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_logit,
    const float* __restrict__ beta_logit,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    float* __restrict__ state_S,
    float* __restrict__ o_out,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride,
    int32_t has_lb, float lb,
    float* __restrict__ ck_S, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_core<DK, KHH, 2, false>(
        q, k, v, decay_logit, beta_logit, dt_bias, A_log, state_S, o_out, nullptr, nullptr,
        T, H_qk, H_v, D_v, logit_stride, 0, has_lb, lb, 0.0f, ck_S, ck_slot_stride, ck_slots);
}

extern "C" {

__global__ void __launch_bounds__(256) k_gdp_conv_silu_update_all(
    uint64_t src_q_addr, uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t state_q_addr, uint64_t state_k_addr, uint64_t state_v_addr,
    uint64_t w_q_addr, uint64_t w_k_addr, uint64_t w_v_addr,
    uint64_t out_q_addr, uint64_t out_k_addr, uint64_t out_v_addr,
    int32_t T, int32_t C_q, int32_t C_k, int32_t C_v,
    uint64_t ck_q_addr, uint64_t ck_k_addr, uint64_t ck_v_addr,
    uint64_t ck_slot_stride, int32_t ck_slots) {
    const float* __restrict__ src_q = reinterpret_cast<const float*>(src_q_addr);
    const float* __restrict__ src_k = reinterpret_cast<const float*>(src_k_addr);
    const float* __restrict__ src_v = reinterpret_cast<const float*>(src_v_addr);
    float* __restrict__ state_q = reinterpret_cast<float*>(state_q_addr);
    float* __restrict__ state_k = reinterpret_cast<float*>(state_k_addr);
    float* __restrict__ state_v = reinterpret_cast<float*>(state_v_addr);
    const float* __restrict__ w_q = reinterpret_cast<const float*>(w_q_addr);
    const float* __restrict__ w_k = reinterpret_cast<const float*>(w_k_addr);
    const float* __restrict__ w_v = reinterpret_cast<const float*>(w_v_addr);
    float* __restrict__ out_q = reinterpret_cast<float*>(out_q_addr);
    float* __restrict__ out_k = reinterpret_cast<float*>(out_k_addr);
    float* __restrict__ out_v = reinterpret_cast<float*>(out_v_addr);
    float* __restrict__ ck_q = reinterpret_cast<float*>(ck_q_addr);
    float* __restrict__ ck_k = reinterpret_cast<float*>(ck_k_addr);
    float* __restrict__ ck_v = reinterpret_cast<float*>(ck_v_addr);

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int C_tot = C_q + C_k + C_v;
    if (idx >= C_tot) return;

    const float* src;
    float* dst;
    float* cs;
    float* ck_cs;
    const float* cw;
    int C, c;
    if (idx < C_q) {
        c = idx; C = C_q; src = src_q + c; dst = out_q + c; cs = state_q + c;
        ck_cs = ck_q ? (ck_q + c) : nullptr; cw = w_q + c * 4;
    } else if (idx < C_q + C_k) {
        c = idx - C_q; C = C_k; src = src_k + c; dst = out_k + c; cs = state_k + c;
        ck_cs = ck_k ? (ck_k + c) : nullptr; cw = w_k + c * 4;
    } else {
        c = idx - C_q - C_k; C = C_v; src = src_v + c; dst = out_v + c; cs = state_v + c;
        ck_cs = ck_v ? (ck_v + c) : nullptr; cw = w_v + c * 4;
    }

    const float4 w = *reinterpret_cast<const float4*>(cw);
    float s0 = cs[0 * C];
    float s1 = cs[1 * C];
    float s2 = cs[2 * C];
    for (int t = 0; t < T; ++t) {
        const float x = src[static_cast<size_t>(t) * src_stride];
        const float acc = fmaf(w.w, x, fmaf(w.z, s2, fmaf(w.y, s1, w.x * s0)));
        dst[static_cast<size_t>(t) * C] = d_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (ck_cs && t < ck_slots) {
            float* ckp = ck_cs + static_cast<size_t>(t) * ck_slot_stride;
            ckp[0 * C] = s0;
            ckp[1 * C] = s1;
            ckp[2 * C] = s2;
        }
    }
    cs[0 * C] = s0;
    cs[1 * C] = s1;
    cs[2 * C] = s2;
}

__global__ void __launch_bounds__(32) k_gdp_l2_norm_qk(
    uint64_t q_addr, uint64_t k_addr, int32_t n_q_rows, int32_t n_k_rows,
    int32_t D, float q_scale, float eps) {
    float* __restrict__ q = reinterpret_cast<float*>(q_addr);
    float* __restrict__ k = reinterpret_cast<float*>(k_addr);
    const int r = blockIdx.x;
    if (r >= n_q_rows + n_k_rows) return;
    const int lane = threadIdx.x & 31;
    float* rp = (r < n_q_rows) ? (q + static_cast<size_t>(r) * D) : (k + static_cast<size_t>(r - n_q_rows) * D);
    const float sc = (r < n_q_rows) ? q_scale : 1.0f;
    float ss = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = rp[d];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(wave32_sum(ss) + eps) * sc;
    for (int d = lane; d < D; d += 32) rp[d] *= inv;
}

// Fused conv1d(k=4) + SiLU + state/checkpoint update + per-head L2 norm on q, k (supports arbitrary k_hh & tree DAG)
}  // extern "C"

template <bool TREE, bool REPLAY = false>
__device__ void gdp_conv_silu_l2norm_impl(
    uint64_t src_q_addr, uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t state_q_addr, uint64_t state_k_addr, uint64_t state_v_addr,
    uint64_t w_q_addr, uint64_t w_k_addr, uint64_t w_v_addr,
    uint64_t out_q_addr, uint64_t out_k_addr, uint64_t out_v_addr,
    int32_t T_arg, int32_t H_qk, int32_t K_hh, int32_t D_k, int32_t C_v,
    float q_scale, float eps,
    uint64_t ck_q_addr, uint64_t ck_k_addr, uint64_t ck_v_addr,
    uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi = 0ULL,
    uint64_t d_ctrl_addr = 0ULL,
    uint64_t snap_q_addr = 0ULL, uint64_t snap_k_addr = 0ULL, uint64_t snap_v_addr = 0ULL) {
    __shared__ float s_sum[4];
    __shared__ __attribute__((aligned(16))) float s_w[1024]; // 256 channels * 4 taps coalesced weight staging
    __shared__ float s_ov[256];
    const DevStepCtrl* ctrl = (REPLAY || d_ctrl_addr)
        ? reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr)
        : nullptr;
    int32_t T = T_arg;
    if constexpr (REPLAY) {
        if (!ctrl) return;
        T = ctrl->n_keep;
        if (T <= 0) return;
        if (T > 16) T = 16;
    }
    const float* __restrict__ src_q = reinterpret_cast<const float*>(src_q_addr);
    const float* __restrict__ src_k = reinterpret_cast<const float*>(src_k_addr);
    const float* __restrict__ src_v = reinterpret_cast<const float*>(src_v_addr);
    float* __restrict__ state_q = reinterpret_cast<float*>(state_q_addr);
    float* __restrict__ state_k = reinterpret_cast<float*>(state_k_addr);
    float* __restrict__ state_v = reinterpret_cast<float*>(state_v_addr);
    const float* __restrict__ snap_q = snap_q_addr ? reinterpret_cast<const float*>(snap_q_addr) : state_q;
    const float* __restrict__ snap_k = snap_k_addr ? reinterpret_cast<const float*>(snap_k_addr) : state_k;
    const float* __restrict__ snap_v = snap_v_addr ? reinterpret_cast<const float*>(snap_v_addr) : state_v;
    const float* __restrict__ w_q = reinterpret_cast<const float*>(w_q_addr);
    const float* __restrict__ w_k = reinterpret_cast<const float*>(w_k_addr);
    const float* __restrict__ w_v = reinterpret_cast<const float*>(w_v_addr);
    float* __restrict__ out_q = reinterpret_cast<float*>(out_q_addr);
    float* __restrict__ out_k = reinterpret_cast<float*>(out_k_addr);
    float* __restrict__ out_v = reinterpret_cast<float*>(out_v_addr);
    float* __restrict__ ck_q = reinterpret_cast<float*>(ck_q_addr);
    float* __restrict__ ck_k = reinterpret_cast<float*>(ck_k_addr);
    float* __restrict__ ck_v = reinterpret_cast<float*>(ck_v_addr);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int b = blockIdx.x;
    const int khh = (K_hh > 0) ? K_hh : 1;
    const int n_k_slices = H_qk * khh;
    const int n_qk_blk = H_qk + n_k_slices;

    if (b >= n_qk_blk) {
        const int c0 = (b - n_qk_blk) * 128;
        const int rem = C_v - c0;
        const int nv = (rem < 128) ? rem : 128;
        if (nv <= 0) return;
        for (int i = tid; i < nv * 4; i += 128) s_w[i] = w_v[static_cast<size_t>(c0) * 4 + i];
        __syncthreads();
        const int c = c0 + tid;
        if (tid >= nv) return;
        const float4 w = *reinterpret_cast<const float4*>(&s_w[tid * 4]);
        const float* sv_src = REPLAY ? snap_v : state_v;
        float s0 = sv_src[0 * C_v + c];
        float s1 = sv_src[1 * C_v + c];
        float s2 = sv_src[2 * C_v + c];
        if constexpr (REPLAY) {
            for (int step = 0; step < T; ++step) {
                const int src_t = static_cast<int>(ctrl->compact_offs[step]);
                const float x = src_v[static_cast<size_t>(src_t) * src_stride + c];
                const float acc = fmaf(w.w, x, fmaf(w.z, s2, fmaf(w.y, s1, w.x * s0)));
                out_v[static_cast<size_t>(step) * C_v + c] = d_silu(acc);
                s0 = s1; s1 = s2; s2 = x;
            }
        } else if constexpr (!TREE) {
            int t = 0;
            for (; t + 3 < T; t += 4) {
                const float x0 = src_v[static_cast<size_t>(t + 0) * src_stride + c];
                const float x1 = src_v[static_cast<size_t>(t + 1) * src_stride + c];
                const float x2 = src_v[static_cast<size_t>(t + 2) * src_stride + c];
                const float x3 = src_v[static_cast<size_t>(t + 3) * src_stride + c];
                const float xs[4] = {x0, x1, x2, x3};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tt = t + u;
                    const float x = xs[u];
                    const float acc = fmaf(w.w, x, fmaf(w.z, s2, fmaf(w.y, s1, w.x * s0)));
                    out_v[static_cast<size_t>(tt) * C_v + c] = d_silu(acc);
                    s0 = s1; s1 = s2; s2 = x;
                    if (ck_v && tt < ck_slots) {
                        float* ckp = ck_v + static_cast<size_t>(tt) * ck_slot_stride + c;
                        ckp[0 * C_v] = s0; ckp[1 * C_v] = s1; ckp[2 * C_v] = s2;
                    }
                }
            }
            for (; t < T; ++t) {
                const float x = src_v[static_cast<size_t>(t) * src_stride + c];
                const float acc = fmaf(w.w, x, fmaf(w.z, s2, fmaf(w.y, s1, w.x * s0)));
                out_v[static_cast<size_t>(t) * C_v + c] = d_silu(acc);
                s0 = s1; s1 = s2; s2 = x;
                if (ck_v && t < ck_slots) {
                    float* ckp = ck_v + static_cast<size_t>(t) * ck_slot_stride + c;
                    ckp[0 * C_v] = s0; ckp[1 * C_v] = s1; ckp[2 * C_v] = s2;
                }
            }
        } else {
            const float init0 = s0, init1 = s1, init2 = s2;
            float h0[16], h1[16], h2[16];
            for (int t = 0; t < T; ++t) {
                const int p = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, t);
                const float ps0 = (p < 0) ? init0 : h0[p];
                const float ps1 = (p < 0) ? init1 : h1[p];
                const float ps2 = (p < 0) ? init2 : h2[p];
                const float x = src_v[static_cast<size_t>(t) * src_stride + c];
                const float acc = fmaf(w.w, x, fmaf(w.z, ps2, fmaf(w.y, ps1, w.x * ps0)));
                out_v[static_cast<size_t>(t) * C_v + c] = d_silu(acc);
                s0 = ps1; s1 = ps2; s2 = x;
                h0[t] = s0; h1[t] = s1; h2[t] = s2;
                if (ck_v && t < ck_slots) {
                    float* ckp = ck_v + static_cast<size_t>(t) * ck_slot_stride + c;
                    ckp[0 * C_v] = s0; ckp[1 * C_v] = s1; ckp[2 * C_v] = s2;
                }
            }
        }
        state_v[0 * C_v + c] = s0;
        state_v[1 * C_v + c] = s1;
        state_v[2 * C_v + c] = s2;
        return;
    }

    const bool is_q = (b < H_qk);
    const int slice_idx = is_q ? b : (b - H_qk);
    const int C = is_q ? (H_qk * D_k) : (n_k_slices * D_k);
    const float* src = is_q ? src_q : src_k;
    float* dst = is_q ? out_q : out_k;
    float* cs = is_q ? state_q : state_k;
    const float* cs_init = REPLAY ? (is_q ? snap_q : snap_k) : cs;
    float* ck_cs = is_q ? ck_q : ck_k;
    const float* cw = is_q ? w_q : w_k;
    const float sc_out = is_q ? q_scale : 1.0f;

    const float* cw_slice = cw + static_cast<size_t>(slice_idx) * D_k * 4;
    for (int i = tid; i < D_k * 4; i += 128) s_w[i] = cw_slice[i];
    __syncthreads();

    constexpr int MAX_J = 2; // supports D_k <= 256 (128 threads x 2)
    float s0[MAX_J], s1[MAX_J], s2[MAX_J], ov[MAX_J];
    float4 w4[MAX_J];
    const int n_j = (D_k + 127) >> 7;
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int dh = j * 128 + tid;
        if (j < n_j && dh < D_k) {
            const int c = slice_idx * D_k + dh;
            w4[j] = *reinterpret_cast<const float4*>(&s_w[dh * 4]);
            s0[j] = cs_init[0 * C + c];
            s1[j] = cs_init[1 * C + c];
            s2[j] = cs_init[2 * C + c];
        } else {
            w4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s0[j] = s1[j] = s2[j] = 0.0f;
        }
    }

    auto emit_qk_step = [&](int t, const float xin[MAX_J],
                            const float ps0[MAX_J], const float ps1[MAX_J], const float ps2[MAX_J],
                            float ns0[MAX_J], float ns1[MAX_J], float ns2[MAX_J]) {
#pragma unroll
        for (int j = 0; j < MAX_J; ++j) {
            const int dh = j * 128 + tid;
            if (j < n_j && dh < D_k) {
                const int c = slice_idx * D_k + dh;
                const float x = xin[j];
                const float acc = fmaf(w4[j].w, x, fmaf(w4[j].z, ps2[j], fmaf(w4[j].y, ps1[j], w4[j].x * ps0[j])));
                const float v_silu = d_silu(acc);
                ov[j] = v_silu;
                s_ov[dh] = v_silu;
                const float t0 = ps1[j];
                const float t1 = ps2[j];
                const float t2 = x;
                ns0[j] = t0;
                ns1[j] = t1;
                ns2[j] = t2;
                if (!REPLAY && ck_cs && t < ck_slots) {
                    float* ckp = ck_cs + static_cast<size_t>(t) * ck_slot_stride + c;
                    ckp[0 * C] = t0; ckp[1 * C] = t1; ckp[2 * C] = t2;
                }
            }
        }
        __syncthreads();
        if (tid < 32) {
            float ss = 0.0f;
            for (int d = lane; d < D_k; d += 32) {
                const float v = s_ov[d];
                ss = fmaf(v, v, ss);
            }
            const float inv_val = rsqrtf(wave32_sum(ss) + eps) * sc_out;
            if (lane == 0) s_sum[0] = inv_val;
        }
        __syncthreads();
        const float inv = s_sum[0];
#pragma unroll
        for (int j = 0; j < MAX_J; ++j) {
            const int dh = j * 128 + tid;
            if (j < n_j && dh < D_k) {
                const int c = slice_idx * D_k + dh;
                dst[static_cast<size_t>(t) * C + c] = ov[j] * inv;
            }
        }
        if (t + 1 < T) __syncthreads();
    };

    if constexpr (REPLAY) {
        for (int step = 0; step < T; ++step) {
            const int src_t = static_cast<int>(ctrl->compact_offs[step]);
            float xin[MAX_J], ns0[MAX_J], ns1[MAX_J], ns2[MAX_J];
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                const int dh = j * 128 + tid;
                xin[j] = (j < n_j && dh < D_k) ? src[static_cast<size_t>(src_t) * src_stride + slice_idx * D_k + dh] : 0.0f;
            }
            emit_qk_step(step, xin, s0, s1, s2, ns0, ns1, ns2);
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                s0[j] = ns0[j]; s1[j] = ns1[j]; s2[j] = ns2[j];
            }
        }
    } else if constexpr (!TREE) {
        int t = 0;
        for (; t + 3 < T; t += 4) {
            float xb[4][MAX_J];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int j = 0; j < MAX_J; ++j) {
                    const int dh = j * 128 + tid;
                    xb[u][j] = (j < n_j && dh < D_k)
                                   ? src[static_cast<size_t>(t + u) * src_stride + slice_idx * D_k + dh]
                                   : 0.0f;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float ns0[MAX_J], ns1[MAX_J], ns2[MAX_J];
                emit_qk_step(t + u, xb[u], s0, s1, s2, ns0, ns1, ns2);
#pragma unroll
                for (int j = 0; j < MAX_J; ++j) {
                    s0[j] = ns0[j]; s1[j] = ns1[j]; s2[j] = ns2[j];
                }
            }
        }
        for (; t < T; ++t) {
            float xin[MAX_J], ns0[MAX_J], ns1[MAX_J], ns2[MAX_J];
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                const int dh = j * 128 + tid;
                xin[j] = (j < n_j && dh < D_k) ? src[static_cast<size_t>(t) * src_stride + slice_idx * D_k + dh] : 0.0f;
            }
            emit_qk_step(t, xin, s0, s1, s2, ns0, ns1, ns2);
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                s0[j] = ns0[j]; s1[j] = ns1[j]; s2[j] = ns2[j];
            }
        }
    } else {
        float init0[MAX_J], init1[MAX_J], init2[MAX_J];
        float hs0[16][MAX_J], hs1[16][MAX_J], hs2[16][MAX_J];
#pragma unroll
        for (int j = 0; j < MAX_J; ++j) {
            init0[j] = s0[j]; init1[j] = s1[j]; init2[j] = s2[j];
        }
        for (int t = 0; t < T; ++t) {
            const int p = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, t);
            float ps0[MAX_J], ps1[MAX_J], ps2[MAX_J], xin[MAX_J];
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                ps0[j] = (p < 0) ? init0[j] : hs0[p][j];
                ps1[j] = (p < 0) ? init1[j] : hs1[p][j];
                ps2[j] = (p < 0) ? init2[j] : hs2[p][j];
                const int dh = j * 128 + tid;
                xin[j] = (j < n_j && dh < D_k) ? src[static_cast<size_t>(t) * src_stride + slice_idx * D_k + dh] : 0.0f;
            }
            emit_qk_step(t, xin, ps0, ps1, ps2, s0, s1, s2);
#pragma unroll
            for (int j = 0; j < MAX_J; ++j) {
                hs0[t][j] = s0[j]; hs1[t][j] = s1[j]; hs2[t][j] = s2[j];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int dh = j * 128 + tid;
        if (j < n_j && dh < D_k) {
            const int c = slice_idx * D_k + dh;
            cs[0 * C + c] = s0[j];
            cs[1 * C + c] = s1[j];
            cs[2 * C + c] = s2[j];
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128) k_gdp_conv_silu_l2norm(
    uint64_t src_q_addr, uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t state_q_addr, uint64_t state_k_addr, uint64_t state_v_addr,
    uint64_t w_q_addr, uint64_t w_k_addr, uint64_t w_v_addr,
    uint64_t out_q_addr, uint64_t out_k_addr, uint64_t out_v_addr,
    int32_t T, int32_t H_qk, int32_t K_hh, int32_t D_k, int32_t C_v,
    float q_scale, float eps,
    uint64_t ck_q_addr, uint64_t ck_k_addr, uint64_t ck_v_addr,
    uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_conv_silu_l2norm_impl<false, false>(
        src_q_addr, src_k_addr, src_v_addr, src_stride,
        state_q_addr, state_k_addr, state_v_addr,
        w_q_addr, w_k_addr, w_v_addr,
        out_q_addr, out_k_addr, out_v_addr,
        T, H_qk, K_hh, D_k, C_v, q_scale, eps,
        ck_q_addr, ck_k_addr, ck_v_addr, ck_slot_stride, ck_slots, 0ULL);
}

__global__ void __launch_bounds__(128) k_gdp_conv_silu_l2norm_tree(
    uint64_t src_q_addr, uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t state_q_addr, uint64_t state_k_addr, uint64_t state_v_addr,
    uint64_t w_q_addr, uint64_t w_k_addr, uint64_t w_v_addr,
    uint64_t out_q_addr, uint64_t out_k_addr, uint64_t out_v_addr,
    int32_t T, int32_t H_qk, int32_t K_hh, int32_t D_k, int32_t C_v,
    float q_scale, float eps,
    uint64_t ck_q_addr, uint64_t ck_k_addr, uint64_t ck_v_addr,
    uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_conv_silu_l2norm_impl<true, false>(
        src_q_addr, src_k_addr, src_v_addr, src_stride,
        state_q_addr, state_k_addr, state_v_addr,
        w_q_addr, w_k_addr, w_v_addr,
        out_q_addr, out_k_addr, out_v_addr,
        T, H_qk, K_hh, D_k, C_v, q_scale, eps,
        ck_q_addr, ck_k_addr, ck_v_addr, ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

__global__ void __launch_bounds__(128) k_gdp_conv_silu_l2norm_replay_tree(
    uint64_t src_q_addr, uint64_t src_k_addr, uint64_t src_v_addr, int32_t src_stride,
    uint64_t snap_q_addr, uint64_t snap_k_addr, uint64_t snap_v_addr,
    uint64_t state_q_addr, uint64_t state_k_addr, uint64_t state_v_addr,
    uint64_t w_q_addr, uint64_t w_k_addr, uint64_t w_v_addr,
    uint64_t out_q_addr, uint64_t out_k_addr, uint64_t out_v_addr,
    int32_t H_qk, int32_t K_hh, int32_t D_k, int32_t C_v,
    float q_scale, float eps, uint64_t d_ctrl_addr) {
    gdp_conv_silu_l2norm_impl<false, true>(
        src_q_addr, src_k_addr, src_v_addr, src_stride,
        state_q_addr, state_k_addr, state_v_addr,
        w_q_addr, w_k_addr, w_v_addr,
        out_q_addr, out_k_addr, out_v_addr,
        0, H_qk, K_hh, D_k, C_v, q_scale, eps,
        0ULL, 0ULL, 0ULL, 0ULL, 0,
        0ULL, 0ULL, d_ctrl_addr,
        snap_q_addr, snap_k_addr, snap_v_addr);
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_dk128_k3_rw1(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride,
    int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_core<128, 3, 1, false>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        nullptr, nullptr,
        T, H_qk, H_v, D_v, logit_stride, 0, has_lb, lb, 0.0f,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots);
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_dk128_k3(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride,
    int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_impl<128, 3>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        T, H_qk, H_v, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots);
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_dk64_k3(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride,
    int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_impl<64, 3>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        T, H_qk, H_v, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots);
}

__global__ void __launch_bounds__(512) k_gdp_recurrent_scan_dk128_k3_gated(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride, int32_t og_stride,
    int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_core<128, 3, 4, true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        T, H_qk, H_v, D_v, logit_stride, og_stride, has_lb, lb, eps,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots);
}

__global__ void __launch_bounds__(512) k_gdp_recurrent_scan_dk64_k3_gated(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v, int32_t logit_stride, int32_t og_stride,
    int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    gdp_recurrent_scan_core<64, 3, 4, true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        T, H_qk, H_v, D_v, logit_stride, og_stride, has_lb, lb, eps,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots);
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_generic(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t K_hh, int32_t D_k, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots) {
    const float* __restrict__ q = reinterpret_cast<const float*>(q_addr);
    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    const float* __restrict__ v = reinterpret_cast<const float*>(v_addr);
    const float* __restrict__ decay_logit = reinterpret_cast<const float*>(decay_logit_addr);
    const float* __restrict__ beta_logit = reinterpret_cast<const float*>(beta_logit_addr);
    const float* __restrict__ dt_bias = reinterpret_cast<const float*>(dt_bias_addr);
    const float* __restrict__ A_log = reinterpret_cast<const float*>(A_log_addr);
    float* __restrict__ state_S = reinterpret_cast<float*>(state_S_addr);
    float* __restrict__ o_out = reinterpret_cast<float*>(o_out_addr);
    float* __restrict__ ck_S = reinterpret_cast<float*>(ck_S_addr);

    const int h = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 + wave * 2;
    if (h >= H_v || r0 >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const int n_ci = (D_k + 31) >> 5;
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    float* Sh = state_S + static_cast<size_t>(h) * D_v * D_k;
    float s_reg[2][4];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int r = r0 + ri;
        for (int ci = 0; ci < n_ci; ++ci) {
            const int c = lane + ci * 32;
            s_reg[ri][ci] = (r < D_v && c < D_k) ? Sh[static_cast<size_t>(r) * D_k + c] : 0.0f;
        }
    }

    const bool r1_valid = (r0 + 1 < D_v);
    for (int t = 0; t < T; ++t) {
        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);

        for (int ri = 0; ri < 2; ++ri)
            for (int ci = 0; ci < n_ci; ++ci) s_reg[ri][ci] *= eg;

        const float* kt = k + (static_cast<size_t>(t) * H_qk + h_qk) * K_hh * D_k;
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * K_hh * D_v;
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * K_hh;

        for (int p = 0; p < K_hh; ++p) {
            const float bp = d_sigmoid(blt[p]);
            float kv[4];
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                kv[ci] = (c < D_k) ? kt[static_cast<size_t>(p) * D_k + c] : 0.0f;
            }
            {
                float dot = 0.0f;
                for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[0][ci], kv[ci], dot);
                const float delta = bp * (vt[static_cast<size_t>(p) * D_v + r0] - wave32_sum(dot));
                for (int ci = 0; ci < n_ci; ++ci) s_reg[0][ci] = fmaf(delta, kv[ci], s_reg[0][ci]);
            }
            if (r1_valid) {
                float dot = 0.0f;
                for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[1][ci], kv[ci], dot);
                const float delta = bp * (vt[static_cast<size_t>(p) * D_v + r0 + 1] - wave32_sum(dot));
                for (int ci = 0; ci < n_ci; ++ci) s_reg[1][ci] = fmaf(delta, kv[ci], s_reg[1][ci]);
            }
        }

        const float* qt = q + (static_cast<size_t>(t) * H_qk + h_qk) * D_k;
        float qv[4];
        for (int ci = 0; ci < n_ci; ++ci) {
            const int c = lane + ci * 32;
            qv[ci] = (c < D_k) ? qt[c] : 0.0f;
        }
        {
            float dot = 0.0f;
            for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[0][ci], qv[ci], dot);
            const float ov = wave32_sum(dot);
            if (lane == 0) o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r0] = ov;
        }
        if (r1_valid) {
            float dot = 0.0f;
            for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[1][ci], qv[ci], dot);
            const float ov = wave32_sum(dot);
            if (lane == 0) o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r0 + 1] = ov;
        }
        if (ck_S && t < ck_slots) {
            float* ck_Sh = ck_S + static_cast<size_t>(t) * ck_slot_stride + static_cast<size_t>(h) * D_v * D_k;
            for (int ri = 0; ri < 2; ++ri) {
                const int r = r0 + ri;
                if (r < D_v) {
                    for (int ci = 0; ci < n_ci; ++ci) {
                        const int c = lane + ci * 32;
                        if (c < D_k) ck_Sh[static_cast<size_t>(r) * D_k + c] = s_reg[ri][ci];
                    }
                }
            }
        }
    }

    for (int ri = 0; ri < 2; ++ri) {
        const int r = r0 + ri;
        if (r < D_v) {
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                if (c < D_k) Sh[static_cast<size_t>(r) * D_k + c] = s_reg[ri][ci];
            }
        }
    }
}

__global__ void __launch_bounds__(64) k_gdp_rmsnorm_gated(
    uint64_t o_addr, uint64_t og_addr, uint64_t norm_w_addr, uint64_t out_addr,
    int32_t T, int32_t H_v, int32_t D_v, int32_t og_stride, float eps) {
    __shared__ float sm[2];
    const float* __restrict__ o = reinterpret_cast<const float*>(o_addr);
    const float* __restrict__ og = reinterpret_cast<const float*>(og_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);
    float* __restrict__ out = reinterpret_cast<float*>(out_addr);

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_v || t >= T) return;
    const size_t base = (static_cast<size_t>(t) * H_v + h) * D_v;
    const size_t og_base = static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * D_v;
    float ss = 0.0f;
    float tmp = 0.0f;
    if (threadIdx.x < D_v) {
        tmp = o[base + threadIdx.x] * d_silu(og[og_base + threadIdx.x]);
        ss = tmp * tmp;
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float tot = sm[0] + (D_v > 32 ? sm[1] : 0.0f);
        sm[0] = rsqrtf(tot / static_cast<float>(D_v) + eps);
    }
    __syncthreads();
    if (threadIdx.x < D_v) {
        out[base + threadIdx.x] = tmp * sm[0] * norm_w[static_cast<size_t>(h) * D_v + threadIdx.x];
    }
}

}  // extern "C"

template <int DK_FIXED, int KHH_FIXED, int R_WAVE, bool FUSED_GATED = false>
__device__ __forceinline__ void gdp_recurrent_scan_tree_core(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_logit,
    const float* __restrict__ beta_logit,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    float* __restrict__ state_S,
    float* __restrict__ o_out,
    float* __restrict__ branch_S,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t K_hh_dyn, int32_t D_k_dyn, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb,
    float* __restrict__ ck_S, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr,
    const float* __restrict__ og = nullptr, const float* __restrict__ norm_w = nullptr,
    int32_t og_stride = 0, float eps = 1e-6f) {
    __shared__ float s_unused_dummy;
    (void)s_unused_dummy;
    (void)norm_w;
    (void)eps;

    const int D_k = (DK_FIXED > 0) ? DK_FIXED : D_k_dyn;
    const int K_hh = (KHH_FIXED > 0) ? KHH_FIXED : K_hh_dyn;
    const int n_ci = (DK_FIXED > 0) ? ((DK_FIXED + 31) >> 5) : ((D_k + 31) >> 5);
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * (4 * R_WAVE) + wave * R_WAVE;
    if (h >= H_v || r0 >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    const size_t s_mat_elems = static_cast<size_t>(D_v) * D_k;
    float* Sh = state_S + static_cast<size_t>(h) * s_mat_elems;

    uint32_t save_mask = 0u;
    for (int j = 0; j < T; ++j) {
        const int pj = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, j);
        if (pj >= 0 && pj != j - 1) save_mask |= (1u << pj);
    }

    float s_reg[R_WAVE][4];
    auto load_s = [&](const float* __restrict__ src_h) {
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const int r = r0 + ri;
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                s_reg[ri][ci] = (r < D_v && c < D_k) ? src_h[static_cast<size_t>(r) * D_k + c] : 0.0f;
            }
        }
    };
    auto store_s = [&](float* __restrict__ dst_h) {
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const int r = r0 + ri;
            if (r < D_v) {
                for (int ci = 0; ci < n_ci; ++ci) {
                    const int c = lane + ci * 32;
                    if (c < D_k) dst_h[static_cast<size_t>(r) * D_k + c] = s_reg[ri][ci];
                }
            }
        }
    };

    load_s(Sh);

    for (int t = 0; t < T; ++t) {
        const int p = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, t);
        if (t > 0 && p != t - 1) {
            if (p < 0) {
                load_s(Sh);
            } else {
                load_s(branch_S + (static_cast<size_t>(p) * H_v + h) * s_mat_elems);
            }
        }

        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);

#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri)
            for (int ci = 0; ci < n_ci; ++ci) s_reg[ri][ci] *= eg;

        const float* kt = k + (static_cast<size_t>(t) * H_qk + h_qk) * K_hh * D_k;
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * K_hh * D_v;
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * K_hh;

        for (int ph = 0; ph < K_hh; ++ph) {
            const float bp = d_sigmoid(blt[ph]);
            float kv[4];
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                kv[ci] = (c < D_k) ? kt[static_cast<size_t>(ph) * D_k + c] : 0.0f;
            }
#pragma unroll
            for (int ri = 0; ri < R_WAVE; ++ri) {
                const int r = r0 + ri;
                if (r < D_v) {
                    float dot = 0.0f;
                    for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[ri][ci], kv[ci], dot);
                    const float delta = bp * (vt[static_cast<size_t>(ph) * D_v + r] - wave32_sum(dot));
                    for (int ci = 0; ci < n_ci; ++ci) s_reg[ri][ci] = fmaf(delta, kv[ci], s_reg[ri][ci]);
                }
            }
        }

        const float* qt = q + (static_cast<size_t>(t) * H_qk + h_qk) * D_k;
        float qv[4];
        for (int ci = 0; ci < n_ci; ++ci) {
            const int c = lane + ci * 32;
            qv[ci] = (c < D_k) ? qt[c] : 0.0f;
        }
        const size_t og_base = FUSED_GATED ? (static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * D_v) : 0;
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const int r = r0 + ri;
            if (r < D_v) {
                float dot = 0.0f;
                for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[ri][ci], qv[ci], dot);
                const float ov = wave32_sum(dot);
                if (lane == 0) {
                    if constexpr (FUSED_GATED) {
                        o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r] = ov * d_silu(og[og_base + r]);
                    } else {
                        o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r] = ov;
                    }
                }
            }
        }

        if (ck_S && t < ck_slots) {
            store_s(ck_S + static_cast<size_t>(t) * ck_slot_stride + static_cast<size_t>(h) * s_mat_elems);
        }
        if (branch_S && ((save_mask >> t) & 1u)) {
            store_s(branch_S + (static_cast<size_t>(t) * H_v + h) * s_mat_elems);
        }
    }

    store_s(Sh);
}

extern "C" {

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_tree_dk128_k3(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr, uint64_t branch_S_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t K_hh, int32_t D_k, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_tree_core<128, 3, 1>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        T, H_qk, H_v, K_hh, D_k, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_tree_generic(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr, uint64_t branch_S_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t K_hh, int32_t D_k, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_tree_core<0, 0, 2>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        T, H_qk, H_v, K_hh, D_k, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

}  // extern "C"

template <int DK_FIXED, int KHH_FIXED, int R_WAVE>
__device__ __forceinline__ void gdp_recurrent_scan_replay_core(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_logit,
    const float* __restrict__ beta_logit,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ snap_S,
    float* __restrict__ state_S,
    float* __restrict__ o_out,
    int32_t H_qk, int32_t H_v, int32_t K_hh_dyn, int32_t D_k_dyn, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb,
    const DevStepCtrl* ctrl) {
    if (!ctrl) return;
    int T = ctrl->n_keep;
    if (T <= 0) return;
    if (T > 16) T = 16;

    const int D_k = (DK_FIXED > 0) ? DK_FIXED : D_k_dyn;
    const int K_hh = (KHH_FIXED > 0) ? KHH_FIXED : K_hh_dyn;
    const int n_ci = (DK_FIXED > 0) ? ((DK_FIXED + 31) >> 5) : ((D_k + 31) >> 5);
    const int h = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * (4 * R_WAVE) + wave * R_WAVE;
    if (h >= H_v || r0 >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    const size_t s_mat_elems = static_cast<size_t>(D_v) * D_k;
    const float* Sh_src = (snap_S ? snap_S : state_S) + static_cast<size_t>(h) * s_mat_elems;
    float* Sh_dst = state_S + static_cast<size_t>(h) * s_mat_elems;

    float s_reg[R_WAVE][4];
#pragma unroll
    for (int ri = 0; ri < R_WAVE; ++ri) {
        const int r = r0 + ri;
        for (int ci = 0; ci < n_ci; ++ci) {
            const int c = lane + ci * 32;
            s_reg[ri][ci] = (r < D_v && c < D_k) ? Sh_src[static_cast<size_t>(r) * D_k + c] : 0.0f;
        }
    }

    for (int step = 0; step < T; ++step) {
        const int src_t = static_cast<int>(ctrl->compact_offs[step]);
        const float dl = decay_logit[static_cast<size_t>(src_t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);

#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri)
            for (int ci = 0; ci < n_ci; ++ci) s_reg[ri][ci] *= eg;

        const float* kt = k + (static_cast<size_t>(step) * H_qk + h_qk) * K_hh * D_k;
        const float* vt = v + (static_cast<size_t>(step) * H_v + h) * K_hh * D_v;
        const float* blt = beta_logit + static_cast<size_t>(src_t) * logit_stride + h * K_hh;

        for (int ph = 0; ph < K_hh; ++ph) {
            const float bp = d_sigmoid(blt[ph]);
            float kv[4];
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                kv[ci] = (c < D_k) ? kt[static_cast<size_t>(ph) * D_k + c] : 0.0f;
            }
#pragma unroll
            for (int ri = 0; ri < R_WAVE; ++ri) {
                const int r = r0 + ri;
                if (r < D_v) {
                    float dot = 0.0f;
                    for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[ri][ci], kv[ci], dot);
                    const float delta = bp * (vt[static_cast<size_t>(ph) * D_v + r] - wave32_sum(dot));
                    for (int ci = 0; ci < n_ci; ++ci) s_reg[ri][ci] = fmaf(delta, kv[ci], s_reg[ri][ci]);
                }
            }
        }

        if (o_out) {
            const float* qt = q + (static_cast<size_t>(step) * H_qk + h_qk) * D_k;
            float qv[4];
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                qv[ci] = (c < D_k) ? qt[c] : 0.0f;
            }
#pragma unroll
            for (int ri = 0; ri < R_WAVE; ++ri) {
                const int r = r0 + ri;
                if (r < D_v) {
                    float dot = 0.0f;
                    for (int ci = 0; ci < n_ci; ++ci) dot = fmaf(s_reg[ri][ci], qv[ci], dot);
                    const float ov = wave32_sum(dot);
                    if (lane == 0) o_out[(static_cast<size_t>(step) * H_v + h) * D_v + r] = ov;
                }
            }
        }
    }

#pragma unroll
    for (int ri = 0; ri < R_WAVE; ++ri) {
        const int r = r0 + ri;
        if (r < D_v) {
            for (int ci = 0; ci < n_ci; ++ci) {
                const int c = lane + ci * 32;
                if (c < D_k) Sh_dst[static_cast<size_t>(r) * D_k + c] = s_reg[ri][ci];
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_replay_tree_dk128_k3(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t snap_S_addr, uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t H_qk, int32_t H_v, int32_t K_hh, int32_t D_k, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_replay_core<128, 3, 1>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<const float*>(snap_S_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        H_qk, H_v, K_hh, D_k, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr));
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_replay_tree_generic(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t snap_S_addr, uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t H_qk, int32_t H_v, int32_t K_hh, int32_t D_k, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_replay_core<0, 0, 2>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<const float*>(snap_S_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_out_addr),
        H_qk, H_v, K_hh, D_k, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr));
}

__global__ void __launch_bounds__(64) k_gdp_rmsnorm_inplace(
    uint64_t o_addr, uint64_t norm_w_addr, int32_t T, int32_t H_v, int32_t D_v, float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= H_v) return;
    float* __restrict__ o = reinterpret_cast<float*>(o_addr) + (static_cast<size_t>(t) * H_v + h) * D_v;
    const float* __restrict__ nw = reinterpret_cast<const float*>(norm_w_addr) + static_cast<size_t>(h) * D_v;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float xv = (tid < D_v) ? o[tid] : 0.0f;
    const float wss = wave32_sum(xv * xv);
    __shared__ float s_ss[2];
    if (lane == 0) s_ss[wave] = wss;
    __syncthreads();
    const float inv = rsqrtf((s_ss[0] + s_ss[1]) / static_cast<float>(D_v) + eps);
    if (tid < D_v) o[tid] = xv * inv * nw[tid];
}

__global__ void __launch_bounds__(64) k_gdp_rmsnorm_gated_inplace(
    uint64_t o_addr, uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_v, int32_t D_v, int32_t og_stride, float eps) {
    __shared__ float sm[2];
    float* __restrict__ o = reinterpret_cast<float*>(o_addr);
    const float* __restrict__ og = reinterpret_cast<const float*>(og_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_v || t >= T) return;
    const size_t base = (static_cast<size_t>(t) * H_v + h) * D_v;
    const size_t og_base = static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * D_v;
    float ss = 0.0f;
    float tmp = 0.0f;
    if (threadIdx.x < D_v) {
        tmp = o[base + threadIdx.x] * d_silu(og[og_base + threadIdx.x]);
        ss = tmp * tmp;
    }
    const float ws = wave32_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float tot = sm[0] + (D_v > 32 ? sm[1] : 0.0f);
        sm[0] = rsqrtf(tot / static_cast<float>(D_v) + eps);
    }
    __syncthreads();
    if (threadIdx.x < D_v) {
        o[base + threadIdx.x] = tmp * sm[0] * norm_w[static_cast<size_t>(h) * D_v + threadIdx.x];
    }
}

// Fast R_WAVE=1 float4-vectorized scan (grid=(16, H_v, 1), block=128, 0 barriers, 0 scratch).
// Requires 16B-aligned q/k/state_S and D_k==128, K_hh==3, D_v<=64, ck_S==0.
__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_dk128_k3_rw1_f4(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_out_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v,
    int32_t logit_stride, int32_t has_lb, float lb) {
    const float* __restrict__ q = reinterpret_cast<const float*>(q_addr);
    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    const float* __restrict__ v = reinterpret_cast<const float*>(v_addr);
    const float* __restrict__ decay_logit = reinterpret_cast<const float*>(decay_logit_addr);
    const float* __restrict__ beta_logit = reinterpret_cast<const float*>(beta_logit_addr);
    const float* __restrict__ dt_bias = reinterpret_cast<const float*>(dt_bias_addr);
    const float* __restrict__ A_log = reinterpret_cast<const float*>(A_log_addr);
    float* __restrict__ state_S = reinterpret_cast<float*>(state_S_addr);
    float* __restrict__ o_out = reinterpret_cast<float*>(o_out_addr);

    const int h = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + wave;
    if (h >= H_v || r >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];
    float4* Sh_f4 = reinterpret_cast<float4*>(state_S + static_cast<size_t>(h) * D_v * 128 + static_cast<size_t>(r) * 128);
    float4 sr = Sh_f4[lane];

    for (int t = 0; t < T; ++t) {
        const float4* kt_f4 = reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * H_qk + h_qk) * 384);
        const float4* qt_f4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * H_qk + h_qk) * 128);
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * (3 * D_v) + r;
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * 3;
        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;

        const float4 k0 = kt_f4[lane];
        const float4 k1 = kt_f4[32 + lane];
        const float4 k2 = kt_f4[64 + lane];
        const float4 qv = qt_f4[lane];
        const float v0 = vt[0];
        const float v1 = vt[D_v];
        const float v2 = vt[2 * D_v];
        const float b0 = d_sigmoid(blt[0]);
        const float b1 = d_sigmoid(blt[1]);
        const float b2 = d_sigmoid(blt[2]);

        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);
        sr.x *= eg; sr.y *= eg; sr.z *= eg; sr.w *= eg;

        {
            const float dot = fmaf(sr.x, k0.x, fmaf(sr.y, k0.y, fmaf(sr.z, k0.z, sr.w * k0.w)));
            const float delta = b0 * (v0 - wave32_sum(dot));
            sr.x = fmaf(delta, k0.x, sr.x);
            sr.y = fmaf(delta, k0.y, sr.y);
            sr.z = fmaf(delta, k0.z, sr.z);
            sr.w = fmaf(delta, k0.w, sr.w);
        }
        {
            const float dot = fmaf(sr.x, k1.x, fmaf(sr.y, k1.y, fmaf(sr.z, k1.z, sr.w * k1.w)));
            const float delta = b1 * (v1 - wave32_sum(dot));
            sr.x = fmaf(delta, k1.x, sr.x);
            sr.y = fmaf(delta, k1.y, sr.y);
            sr.z = fmaf(delta, k1.z, sr.z);
            sr.w = fmaf(delta, k1.w, sr.w);
        }
        {
            const float dot = fmaf(sr.x, k2.x, fmaf(sr.y, k2.y, fmaf(sr.z, k2.z, sr.w * k2.w)));
            const float delta = b2 * (v2 - wave32_sum(dot));
            sr.x = fmaf(delta, k2.x, sr.x);
            sr.y = fmaf(delta, k2.y, sr.y);
            sr.z = fmaf(delta, k2.z, sr.z);
            sr.w = fmaf(delta, k2.w, sr.w);
        }
        const float qdot = fmaf(sr.x, qv.x, fmaf(sr.y, qv.y, fmaf(sr.z, qv.z, sr.w * qv.w)));
        const float ov = wave32_sum(qdot);
        if (lane == 0) {
            o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r] = ov;
        }
    }
    Sh_f4[lane] = sr;
}

__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_tree_dk128_k3_gated(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr, uint64_t branch_S_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v,
    int32_t logit_stride, int32_t og_stride, int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_tree_core<128, 3, 1, true>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        T, H_qk, H_v, 3, 128, D_v, logit_stride, has_lb, lb,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr,
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        og_stride, eps);
}

}  // extern "C"

// Single-CTA/head fused tree Gated DeltaNet scan + RMSNorm(DV) * silu(og) epilogue.
// Supports D_k=128, DV in {64, 128}, K_hh=3, T<=16. Saves launch + global o_raw round-trip per decode step.
template <int DV, int NW_CTA, int R_WAVE>
__device__ __forceinline__ void gdp_recurrent_scan_gated_tree_dk128_k3_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_logit,
    const float* __restrict__ beta_logit,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A_log,
    float* __restrict__ state_S,
    float* __restrict__ o_norm_out,
    float* __restrict__ branch_S,
    const float* __restrict__ og,
    const float* __restrict__ norm_w,
    int32_t T, int32_t H_qk, int32_t H_v,
    int32_t logit_stride, int32_t og_stride,
    int32_t has_lb, float lb, float eps,
    float* __restrict__ ck_S, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    static_assert(NW_CTA * R_WAVE == DV, "must cover all DV rows");
    __shared__ float s_tmp[DV];
    __shared__ float s_wsum[NW_CTA];
    __shared__ float s_inv;

    const int h = blockIdx.y;
    if (h >= H_v) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r0 = wave * R_WAVE;
    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    constexpr size_t S_MAT_ELEMS = static_cast<size_t>(DV) * 128u;
    float* Sh = state_S + static_cast<size_t>(h) * S_MAT_ELEMS;

    uint32_t save_mask = 0u;
    for (int j = 0; j < T; ++j) {
        const int pj = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, j);
        if (pj >= 0 && pj != j - 1) save_mask |= (1u << pj);
    }

    float4 s_reg[R_WAVE];
    auto load_s = [&](const float* __restrict__ src_h) {
        const float4* src4 = reinterpret_cast<const float4*>(src_h + static_cast<size_t>(r0) * 128);
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) s_reg[ri] = src4[ri * 32 + lane];
    };
    auto store_s = [&](float* __restrict__ dst_h) {
        float4* dst4 = reinterpret_cast<float4*>(dst_h + static_cast<size_t>(r0) * 128);
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) dst4[ri * 32 + lane] = s_reg[ri];
    };

    load_s(Sh);

    for (int t = 0; t < T; ++t) {
        const int p = tree_parent_at(d_ctrl_addr, tree_parent_packed, tree_parent_hi, t);
        if (t > 0 && p != t - 1) {
            if (p < 0) {
                load_s(Sh);
            } else {
                load_s(branch_S + (static_cast<size_t>(p) * H_v + h) * S_MAT_ELEMS);
            }
        }

        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);

        const float4* kt4 = reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * H_qk + h_qk) * 384);
        const float4* qt4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * H_qk + h_qk) * 128);
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * (3 * DV) + r0;
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * 3;
        const float4 k0 = kt4[lane];
        const float4 k1 = kt4[32 + lane];
        const float4 k2 = kt4[64 + lane];
        const float4 qv = qt4[lane];
        const float b0 = d_sigmoid(blt[0]);
        const float b1 = d_sigmoid(blt[1]);
        const float b2 = d_sigmoid(blt[2]);

#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            s_reg[ri].x *= eg;
            s_reg[ri].y *= eg;
            s_reg[ri].z *= eg;
            s_reg[ri].w *= eg;
        }
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const float dot = fmaf(s_reg[ri].x, k0.x, fmaf(s_reg[ri].y, k0.y, fmaf(s_reg[ri].z, k0.z, s_reg[ri].w * k0.w)));
            const float delta = b0 * (vt[ri] - wave32_sum(dot));
            s_reg[ri].x = fmaf(delta, k0.x, s_reg[ri].x);
            s_reg[ri].y = fmaf(delta, k0.y, s_reg[ri].y);
            s_reg[ri].z = fmaf(delta, k0.z, s_reg[ri].z);
            s_reg[ri].w = fmaf(delta, k0.w, s_reg[ri].w);
        }
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const float dot = fmaf(s_reg[ri].x, k1.x, fmaf(s_reg[ri].y, k1.y, fmaf(s_reg[ri].z, k1.z, s_reg[ri].w * k1.w)));
            const float delta = b1 * (vt[DV + ri] - wave32_sum(dot));
            s_reg[ri].x = fmaf(delta, k1.x, s_reg[ri].x);
            s_reg[ri].y = fmaf(delta, k1.y, s_reg[ri].y);
            s_reg[ri].z = fmaf(delta, k1.z, s_reg[ri].z);
            s_reg[ri].w = fmaf(delta, k1.w, s_reg[ri].w);
        }
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const float dot = fmaf(s_reg[ri].x, k2.x, fmaf(s_reg[ri].y, k2.y, fmaf(s_reg[ri].z, k2.z, s_reg[ri].w * k2.w)));
            const float delta = b2 * (vt[2 * DV + ri] - wave32_sum(dot));
            s_reg[ri].x = fmaf(delta, k2.x, s_reg[ri].x);
            s_reg[ri].y = fmaf(delta, k2.y, s_reg[ri].y);
            s_reg[ri].z = fmaf(delta, k2.z, s_reg[ri].z);
            s_reg[ri].w = fmaf(delta, k2.w, s_reg[ri].w);
        }

        const float* ogt = og + static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * DV + r0;
        float wave_ss = 0.0f;
#pragma unroll
        for (int ri = 0; ri < R_WAVE; ++ri) {
            const float qdot = fmaf(s_reg[ri].x, qv.x, fmaf(s_reg[ri].y, qv.y, fmaf(s_reg[ri].z, qv.z, s_reg[ri].w * qv.w)));
            const float ov = wave32_sum(qdot);
            if (lane == 0) {
                const float gval = ov * d_silu(ogt[ri]);
                s_tmp[r0 + ri] = gval;
                wave_ss = fmaf(gval, gval, wave_ss);
            }
        }
        if (lane == 0) s_wsum[wave] = wave_ss;
        __syncthreads();
        if (wave == 0) {
            const float v_ws = (lane < NW_CTA) ? s_wsum[lane] : 0.0f;
            const float tot = wave32_sum(v_ws);
            if (lane == 0) s_inv = rsqrtf(tot * (1.0f / static_cast<float>(DV)) + eps);
        }
        __syncthreads();
        if (tid < DV) {
            o_norm_out[(static_cast<size_t>(t) * H_v + h) * DV + tid] =
                s_tmp[tid] * s_inv * norm_w[static_cast<size_t>(h) * DV + tid];
        }

        if (ck_S && t < ck_slots) {
            store_s(ck_S + static_cast<size_t>(t) * ck_slot_stride + static_cast<size_t>(h) * S_MAT_ELEMS);
        }
        if (branch_S && ((save_mask >> t) & 1u)) {
            store_s(branch_S + (static_cast<size_t>(t) * H_v + h) * S_MAT_ELEMS);
        }
        if (t + 1 < T) __syncthreads();
    }

    store_s(Sh);
}

extern "C" __global__ void __launch_bounds__(1024) k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w32(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr, uint64_t branch_S_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v,
    int32_t logit_stride, int32_t og_stride, int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_gated_tree_dk128_k3_impl<128, 32, 4>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        T, H_qk, H_v, logit_stride, og_stride, has_lb, lb, eps,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

extern "C" __global__ void __launch_bounds__(512) k_gdp_recurrent_scan_gated_tree_dk128_dv128_k3_w16(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr, uint64_t branch_S_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v,
    int32_t logit_stride, int32_t og_stride, int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_gated_tree_dk128_k3_impl<128, 16, 8>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        T, H_qk, H_v, logit_stride, og_stride, has_lb, lb, eps,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

extern "C" __global__ void __launch_bounds__(512) k_gdp_recurrent_scan_gated_tree_dk128_dv64_k3_w16(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr, uint64_t branch_S_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v,
    int32_t logit_stride, int32_t og_stride, int32_t has_lb, float lb, float eps,
    uint64_t ck_S_addr, uint64_t ck_slot_stride, int32_t ck_slots,
    uint64_t tree_parent_packed, uint64_t tree_parent_hi, uint64_t d_ctrl_addr) {
    gdp_recurrent_scan_gated_tree_dk128_k3_impl<64, 16, 4>(
        reinterpret_cast<const float*>(q_addr),
        reinterpret_cast<const float*>(k_addr),
        reinterpret_cast<const float*>(v_addr),
        reinterpret_cast<const float*>(decay_logit_addr),
        reinterpret_cast<const float*>(beta_logit_addr),
        reinterpret_cast<const float*>(dt_bias_addr),
        reinterpret_cast<const float*>(A_log_addr),
        reinterpret_cast<float*>(state_S_addr),
        reinterpret_cast<float*>(o_norm_out_addr),
        reinterpret_cast<float*>(branch_S_addr),
        reinterpret_cast<const float*>(og_addr),
        reinterpret_cast<const float*>(norm_w_addr),
        T, H_qk, H_v, logit_stride, og_stride, has_lb, lb, eps,
        reinterpret_cast<float*>(ck_S_addr), ck_slot_stride, ck_slots,
        tree_parent_packed, tree_parent_hi, d_ctrl_addr);
}

// ---- 2-Phase Parallel Chunkwise WY Gated DeltaNet Scan (D_k=128, D_v=64, K_hh=3, B_c=16, M_c=48) ----
static constexpr int WY_BC = 16;
static constexpr int WY_MC = 48;
static constexpr int WY_CH_FLOATS = 12352;
static constexpr int WY_OFF_W = 0;
static constexpr int WY_OFF_U = 48 * 128;
static constexpr int WY_OFF_QEFF = WY_OFF_U + 48 * 64;
static constexpr int WY_OFF_OINT = WY_OFF_QEFF + 16 * 128;
static constexpr int WY_OFF_GEND = WY_OFF_OINT + 16 * 64;

// Phase 1: grid=(nc, H_v, 1), block=256 (8 wave32s). Solves (I + L) T = diag(beta) per chunk.
extern "C" __global__ void __launch_bounds__(256) k_gdp_chunk_wy_p1_dk128_dv64_k3(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t scratch_addr,
    int32_t T, int32_t chunk_off, int32_t nc,
    int32_t H_qk, int32_t H_v, int32_t logit_stride,
    int32_t has_lb, float lb) {
    const int ci = blockIdx.x;
    const int h = blockIdx.y;
    if (ci >= nc || h >= H_v) return;

    const int t0 = (chunk_off + ci) * WY_BC;
    const int bc = (T - t0 < WY_BC) ? (T - t0) : WY_BC;
    if (bc <= 0) return;
    const int mc = bc * 3;

    const float* __restrict__ q = reinterpret_cast<const float*>(q_addr);
    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    const float* __restrict__ v = reinterpret_cast<const float*>(v_addr);
    const float* __restrict__ decay_logit = reinterpret_cast<const float*>(decay_logit_addr);
    const float* __restrict__ beta_logit = reinterpret_cast<const float*>(beta_logit_addr);
    const float* __restrict__ dt_bias = reinterpret_cast<const float*>(dt_bias_addr);
    const float* __restrict__ A_log = reinterpret_cast<const float*>(A_log_addr);

    float* __restrict__ ch = reinterpret_cast<float*>(scratch_addr) +
        (static_cast<size_t>(ci) * H_v + h) * WY_CH_FLOATS;
    float* __restrict__ W_out = ch + WY_OFF_W;
    float* __restrict__ U_out = ch + WY_OFF_U;
    float* __restrict__ Q_eff_out = ch + WY_OFF_QEFF;
    float* __restrict__ o_intra_out = ch + WY_OFF_OINT;
    float* __restrict__ g_end_out = ch + WY_OFF_GEND;

    __shared__ __attribute__((aligned(16))) float s_k[WY_MC][128];
    __shared__ __attribute__((aligned(16))) float s_q[WY_BC][128];
    __shared__ float s_L[WY_MC][WY_MC];
    __shared__ float s_T[WY_MC][WY_MC];
    __shared__ float s_gcum[WY_BC];
    __shared__ float s_egcum[WY_BC];
    __shared__ float s_beta[WY_MC];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h_qk = h / (H_v / H_qk);

    if (tid == 0) {
        const float neg_exp_a = -__expf(A_log[h]);
        const float dtb = dt_bias[h];
        float acc_g = 0.0f;
        for (int tau = 0; tau < bc; ++tau) {
            const float dl = decay_logit[static_cast<size_t>(t0 + tau) * logit_stride + h] + dtb;
            float g = neg_exp_a * d_softplus(dl);
            if (has_lb) g = fmaxf(g, lb);
            acc_g += g;
            s_gcum[tau] = acc_g;
            s_egcum[tau] = __expf(acc_g);
        }
        const float g_tot = s_gcum[bc - 1];
        for (int tau = 0; tau < bc; ++tau) {
            const float ge = __expf(g_tot - s_gcum[tau]);
            g_end_out[tau * 3 + 0] = ge;
            g_end_out[tau * 3 + 1] = ge;
            g_end_out[tau * 3 + 2] = ge;
        }
        for (int n = mc; n < WY_MC; ++n) g_end_out[n] = 0.0f;
        g_end_out[WY_MC] = __expf(g_tot);
    }
    if (tid < mc) {
        const int tau = tid / 3;
        const int ph = tid - tau * 3;
        s_beta[tid] = d_sigmoid(beta_logit[static_cast<size_t>(t0 + tau) * logit_stride + h * 3 + ph]);
    }

    const int tot_k4 = mc * 32;
    for (int i = tid; i < tot_k4; i += 256) {
        const int m = i >> 5;
        const int c4 = i & 31;
        const int tau = m / 3;
        const int ph = m - tau * 3;
        const float4 kv = *reinterpret_cast<const float4*>(
            k + ((static_cast<size_t>(t0 + tau) * H_qk + h_qk) * 3 + ph) * 128 + c4 * 4);
        *reinterpret_cast<float4*>(&s_k[m][c4 * 4]) = kv;
    }
    const int tot_q4 = bc * 32;
    for (int i = tid; i < tot_q4; i += 256) {
        const int tau = i >> 5;
        const int c4 = i & 31;
        const float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(t0 + tau) * H_qk + h_qk) * 128 + c4 * 4);
        *reinterpret_cast<float4*>(&s_q[tau][c4 * 4]) = qv;
    }
    __syncthreads();

    for (int m = wave; m < mc; m += 8) {
        const float4 km = *reinterpret_cast<const float4*>(&s_k[m][lane * 4]);
        const int tau_m = m / 3;
        const float bm = s_beta[m];
        const float gm = s_gcum[tau_m];
        for (int n = 0; n < m; ++n) {
            const float4 kn = *reinterpret_cast<const float4*>(&s_k[n][lane * 4]);
            const float dot = fmaf(km.x, kn.x, fmaf(km.y, kn.y, fmaf(km.z, kn.z, km.w * kn.w)));
            const float sdot = wave32_sum(dot);
            if (lane == 0) {
                const float ed = __expf(gm - s_gcum[n / 3]);
                s_L[m][n] = bm * ed * sdot;
            }
        }
    }
    __syncthreads();

    if (tid < mc) {
        const int n = tid;
        for (int m = 0; m < n; ++m) s_T[m][n] = 0.0f;
        s_T[n][n] = s_beta[n];
        for (int m = n + 1; m < mc; ++m) {
            float acc = 0.0f;
            for (int j = n; j < m; ++j) {
                acc = fmaf(s_L[m][j], s_T[j][n], acc);
            }
            s_T[m][n] = -acc;
        }
    }
    __syncthreads();

    for (int i = tid; i < mc * 32; i += 256) {
        const int m = i >> 5;
        const int c4 = i & 31;
        const int c0 = c4 * 4;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        for (int n = 0; n <= m; ++n) {
            const float tv = s_T[m][n] * s_egcum[n / 3];
            const float4 kn = *reinterpret_cast<const float4*>(&s_k[n][c0]);
            w0 = fmaf(tv, kn.x, w0);
            w1 = fmaf(tv, kn.y, w1);
            w2 = fmaf(tv, kn.z, w2);
            w3 = fmaf(tv, kn.w, w3);
        }
        *reinterpret_cast<float4*>(W_out + static_cast<size_t>(m) * 128 + c0) = make_float4(w0, w1, w2, w3);
    }

    for (int i = tid; i < mc * 16; i += 256) {
        const int m = i >> 4;
        const int c4 = i & 15;
        const int c0 = c4 * 4;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int n = 0; n <= m; ++n) {
            const float tv = s_T[m][n];
            const int tn = n / 3;
            const int pn = n - tn * 3;
            const float4 vn = *reinterpret_cast<const float4*>(
                v + ((static_cast<size_t>(t0 + tn) * H_v + h) * 3 + pn) * 64 + c0);
            u0 = fmaf(tv, vn.x, u0);
            u1 = fmaf(tv, vn.y, u1);
            u2 = fmaf(tv, vn.z, u2);
            u3 = fmaf(tv, vn.w, u3);
        }
        *reinterpret_cast<float4*>(U_out + static_cast<size_t>(m) * 64 + c0) = make_float4(u0, u1, u2, u3);
    }
    __threadfence_block();
    __syncthreads();

    for (int tau = wave; tau < bc; tau += 8) {
        const float4 qt = *reinterpret_cast<const float4*>(&s_q[tau][lane * 4]);
        const float gt = s_gcum[tau];
        const int n_lim = tau * 3 + 3;
        for (int n = 0; n < n_lim; ++n) {
            const float4 kn = *reinterpret_cast<const float4*>(&s_k[n][lane * 4]);
            const float dot = fmaf(qt.x, kn.x, fmaf(qt.y, kn.y, fmaf(qt.z, kn.z, qt.w * kn.w)));
            const float sdot = wave32_sum(dot);
            if (lane == 0) {
                s_L[tau][n] = __expf(gt - s_gcum[n / 3]) * sdot;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < bc * 32; i += 256) {
        const int tau = i >> 5;
        const int c4 = i & 31;
        const int c0 = c4 * 4;
        const float4 qv = *reinterpret_cast<const float4*>(&s_q[tau][c0]);
        const float eg = s_egcum[tau];
        float q0 = qv.x * eg, q1 = qv.y * eg, q2 = qv.z * eg, q3 = qv.w * eg;
        const int n_lim = tau * 3 + 3;
        for (int n = 0; n < n_lim; ++n) {
            const float a = s_L[tau][n];
            const float4 wn = *reinterpret_cast<const float4*>(W_out + static_cast<size_t>(n) * 128 + c0);
            q0 = fmaf(-a, wn.x, q0);
            q1 = fmaf(-a, wn.y, q1);
            q2 = fmaf(-a, wn.z, q2);
            q3 = fmaf(-a, wn.w, q3);
        }
        *reinterpret_cast<float4*>(Q_eff_out + static_cast<size_t>(tau) * 128 + c0) = make_float4(q0, q1, q2, q3);
    }
    for (int i = tid; i < bc * 16; i += 256) {
        const int tau = i >> 4;
        const int c4 = i & 15;
        const int c0 = c4 * 4;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        const int n_lim = tau * 3 + 3;
        for (int n = 0; n < n_lim; ++n) {
            const float a = s_L[tau][n];
            const float4 un = *reinterpret_cast<const float4*>(U_out + static_cast<size_t>(n) * 64 + c0);
            o0 = fmaf(a, un.x, o0);
            o1 = fmaf(a, un.y, o1);
            o2 = fmaf(a, un.z, o2);
            o3 = fmaf(a, un.w, o3);
        }
        *reinterpret_cast<float4*>(o_intra_out + static_cast<size_t>(tau) * 64 + c0) = make_float4(o0, o1, o2, o3);
    }
}

// Phase 2: grid=(1, H_v, 1), block=512 (16 wave32s x 4 rows = all 64 D_v rows in 1 CTA/head).
extern "C" __global__ void __launch_bounds__(512) k_gdp_chunk_wy_p2_dk128_dv64_k3(
    uint64_t k_addr, uint64_t state_S_addr, uint64_t o_norm_out_addr,
    uint64_t og_addr, uint64_t norm_w_addr, uint64_t scratch_addr,
    int32_t T, int32_t chunk_off, int32_t nc,
    int32_t H_qk, int32_t H_v, int32_t og_stride, float eps) {
    const int h = blockIdx.y;
    if (h >= H_v) return;

    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    float* __restrict__ state_S = reinterpret_cast<float*>(state_S_addr);
    float* __restrict__ o_norm_out = reinterpret_cast<float*>(o_norm_out_addr);
    const float* __restrict__ og = reinterpret_cast<const float*>(og_addr);
    const float* __restrict__ norm_w = reinterpret_cast<const float*>(norm_w_addr);

    __shared__ float s_o[WY_BC][64];
    __shared__ float s_wsum[WY_BC][16];
    __shared__ float s_inv[WY_BC];
    __shared__ float s_gend[WY_MC + 1];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r0 = wave * 4;
    const int h_qk = h / (H_v / H_qk);

    constexpr size_t S_MAT_ELEMS = 64u * 128u;
    float4* Sh4 = reinterpret_cast<float4*>(state_S + static_cast<size_t>(h) * S_MAT_ELEMS + static_cast<size_t>(r0) * 128);
    float4 s_reg[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) s_reg[ri] = Sh4[ri * 32 + lane];

    const float* nw_h = norm_w + static_cast<size_t>(h) * 64;

    for (int ci = 0; ci < nc; ++ci) {
        const int t0 = (chunk_off + ci) * WY_BC;
        const int bc = (T - t0 < WY_BC) ? (T - t0) : WY_BC;
        if (bc <= 0) break;
        const int mc = bc * 3;

        const float* __restrict__ ch = reinterpret_cast<const float*>(scratch_addr) +
            (static_cast<size_t>(ci) * H_v + h) * WY_CH_FLOATS;
        const float* __restrict__ W_c = ch + WY_OFF_W;
        const float* __restrict__ U_c = ch + WY_OFF_U;
        const float* __restrict__ Q_eff = ch + WY_OFF_QEFF;
        const float* __restrict__ o_intra = ch + WY_OFF_OINT;
        const float* __restrict__ g_end = ch + WY_OFF_GEND;

        if (tid < WY_MC + 1) s_gend[tid] = g_end[tid];

        for (int tau = 0; tau < bc; ++tau) {
            const float4 qv = *reinterpret_cast<const float4*>(Q_eff + static_cast<size_t>(tau) * 128 + lane * 4);
            const float* ogt = og + static_cast<size_t>(t0 + tau) * og_stride + static_cast<size_t>(h) * 64 + r0;
            const float* oint = o_intra + static_cast<size_t>(tau) * 64 + r0;
            float wave_ss = 0.0f;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const float dot = fmaf(s_reg[ri].x, qv.x, fmaf(s_reg[ri].y, qv.y, fmaf(s_reg[ri].z, qv.z, s_reg[ri].w * qv.w)));
                const float ov = wave32_sum(dot);
                if (lane == 0) {
                    const float gval = (oint[ri] + ov) * d_silu(ogt[ri]);
                    s_o[tau][r0 + ri] = gval;
                    wave_ss = fmaf(gval, gval, wave_ss);
                }
            }
            if (lane == 0) s_wsum[tau][wave] = wave_ss;
        }
        __syncthreads();

        if (wave < bc) {
            const float ws = (lane < 16) ? s_wsum[wave][lane] : 0.0f;
            const float tot = wave32_sum(ws);
            if (lane == 0) s_inv[wave] = rsqrtf(tot * (1.0f / 64.0f) + eps);
        }
        __syncthreads();

        for (int tau = wave; tau < bc; tau += 16) {
            const float inv = s_inv[tau];
            float* dst = o_norm_out + (static_cast<size_t>(t0 + tau) * H_v + h) * 64;
            const int d0 = lane;
            const int d1 = lane + 32;
            dst[d0] = s_o[tau][d0] * inv * nw_h[d0];
            dst[d1] = s_o[tau][d1] * inv * nw_h[d1];
        }

        const float eg_tot = s_gend[WY_MC];
        float4 acc_s[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) acc_s[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int n = 0; n < mc; ++n) {
            const int tn = n / 3;
            const int pn = n - tn * 3;
            const float4 wn = *reinterpret_cast<const float4*>(W_c + static_cast<size_t>(n) * 128 + lane * 4);
            const float4 kn_raw = *reinterpret_cast<const float4*>(
                k + ((static_cast<size_t>(t0 + tn) * H_qk + h_qk) * 3 + pn) * 128 + lane * 4);
            const float ge = s_gend[n];
            const float4 kt = make_float4(kn_raw.x * ge, kn_raw.y * ge, kn_raw.z * ge, kn_raw.w * ge);
            const float* un = U_c + static_cast<size_t>(n) * 64 + r0;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const float dot = fmaf(s_reg[ri].x, wn.x, fmaf(s_reg[ri].y, wn.y, fmaf(s_reg[ri].z, wn.z, s_reg[ri].w * wn.w)));
                const float delta = un[ri] - wave32_sum(dot);
                acc_s[ri].x = fmaf(delta, kt.x, acc_s[ri].x);
                acc_s[ri].y = fmaf(delta, kt.y, acc_s[ri].y);
                acc_s[ri].z = fmaf(delta, kt.z, acc_s[ri].z);
                acc_s[ri].w = fmaf(delta, kt.w, acc_s[ri].w);
            }
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            s_reg[ri].x = fmaf(eg_tot, s_reg[ri].x, acc_s[ri].x);
            s_reg[ri].y = fmaf(eg_tot, s_reg[ri].y, acc_s[ri].y);
            s_reg[ri].z = fmaf(eg_tot, s_reg[ri].z, acc_s[ri].z);
            s_reg[ri].w = fmaf(eg_tot, s_reg[ri].w, acc_s[ri].w);
        }
        if (ci + 1 < nc) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) Sh4[ri * 32 + lane] = s_reg[ri];
}

// ---- Batched All-Layer GDP Replay (collapses 2 * n_gdp_layers launches -> 2 launches) ----
extern "C" __global__ void __launch_bounds__(128) k_replay_gdp_conv_all_layers_tree(
    uint64_t descs_addr, int32_t n_layers,
    uint64_t scratch_qkv_addr, uint64_t scratch_layer_stride_elems,
    uint64_t d_ctrl_addr) {
    const int layer = blockIdx.z;
    if (layer >= n_layers) return;
    const GdpReplayLayerDesc d = reinterpret_cast<const GdpReplayLayerDesc*>(descs_addr)[layer];
    const int n_k_slices = d.h_qk * d.k_hh;
    const int c_q = d.h_qk * d.d_k;
    const int c_k = n_k_slices * d.d_k;
    const int n_v_blocks = (d.h_v * d.k_hh * d.d_v + 127) >> 7;
    if (static_cast<int>(blockIdx.x) >= d.h_qk + n_k_slices + n_v_blocks) return;
    const uint64_t out_q = scratch_qkv_addr + static_cast<uint64_t>(layer) * scratch_layer_stride_elems * 4ULL;
    const uint64_t out_k = out_q + static_cast<uint64_t>(16 * c_q) * 4ULL;
    const uint64_t out_v = out_k + static_cast<uint64_t>(16 * c_k) * 4ULL;
    gdp_conv_silu_l2norm_impl<false, true>(
        d.src_q_addr, d.src_k_addr, d.src_v_addr, d.src_stride,
        d.state_q_addr, d.state_k_addr, d.state_v_addr,
        d.w_q_addr, d.w_k_addr, d.w_v_addr,
        out_q, out_k, out_v,
        0, d.h_qk, d.k_hh, d.d_k, d.h_v * d.k_hh * d.d_v, d.q_scale, d.eps,
        0ULL, 0ULL, 0ULL, 0ULL, 0,
        0ULL, 0ULL, d_ctrl_addr,
        d.snap_q_addr, d.snap_k_addr, d.snap_v_addr);
}

extern "C" __global__ void __launch_bounds__(128) k_replay_gdp_scan_all_layers_tree(
    uint64_t descs_addr, int32_t n_layers,
    uint64_t scratch_qkv_addr, uint64_t scratch_layer_stride_elems,
    uint64_t d_ctrl_addr) {
    const int layer = blockIdx.z;
    if (layer >= n_layers) return;
    const GdpReplayLayerDesc d = reinterpret_cast<const GdpReplayLayerDesc*>(descs_addr)[layer];
    if (static_cast<int>(blockIdx.y) >= d.h_v) return;
    const int c_q = d.h_qk * d.d_k;
    const int c_k = d.h_qk * d.k_hh * d.d_k;
    const uint64_t out_q = scratch_qkv_addr + static_cast<uint64_t>(layer) * scratch_layer_stride_elems * 4ULL;
    const uint64_t out_k = out_q + static_cast<uint64_t>(16 * c_q) * 4ULL;
    const uint64_t out_v = out_k + static_cast<uint64_t>(16 * c_k) * 4ULL;
    if (d.d_k == 128 && d.k_hh == 3) {
        gdp_recurrent_scan_replay_core<128, 3, 1>(
            reinterpret_cast<const float*>(out_q),
            reinterpret_cast<const float*>(out_k),
            reinterpret_cast<const float*>(out_v),
            reinterpret_cast<const float*>(d.decay_logit_addr),
            reinterpret_cast<const float*>(d.beta_logit_addr),
            reinterpret_cast<const float*>(d.dt_bias_addr),
            reinterpret_cast<const float*>(d.a_log_addr),
            reinterpret_cast<const float*>(d.snap_s_addr),
            reinterpret_cast<float*>(d.state_s_addr),
            nullptr,
            d.h_qk, d.h_v, 3, 128, d.d_v, d.logit_stride, d.has_lb, d.lb,
            reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr));
    } else {
        gdp_recurrent_scan_replay_core<0, 0, 1>(
            reinterpret_cast<const float*>(out_q),
            reinterpret_cast<const float*>(out_k),
            reinterpret_cast<const float*>(out_v),
            reinterpret_cast<const float*>(d.decay_logit_addr),
            reinterpret_cast<const float*>(d.beta_logit_addr),
            reinterpret_cast<const float*>(d.dt_bias_addr),
            reinterpret_cast<const float*>(d.a_log_addr),
            reinterpret_cast<const float*>(d.snap_s_addr),
            reinterpret_cast<float*>(d.state_s_addr),
            nullptr,
            d.h_qk, d.h_v, d.k_hh, d.d_k, d.d_v, d.logit_stride, d.has_lb, d.lb,
            reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr));
    }
}

extern "C" {

// Fast R_WAVE=1 fused SiLU-gate scan (grid=(16, H_v, 1), block=128, 0 barriers) paired with k_gdp_rmsnorm_inplace.
__global__ void __launch_bounds__(128) k_gdp_recurrent_scan_dk128_k3_rw1_silu_gate(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr, uint64_t og_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t D_v,
    int32_t logit_stride, int32_t og_stride, int32_t has_lb, float lb) {
    const float* __restrict__ q = reinterpret_cast<const float*>(q_addr);
    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    const float* __restrict__ v = reinterpret_cast<const float*>(v_addr);
    const float* __restrict__ decay_logit = reinterpret_cast<const float*>(decay_logit_addr);
    const float* __restrict__ beta_logit = reinterpret_cast<const float*>(beta_logit_addr);
    const float* __restrict__ dt_bias = reinterpret_cast<const float*>(dt_bias_addr);
    const float* __restrict__ A_log = reinterpret_cast<const float*>(A_log_addr);
    float* __restrict__ state_S = reinterpret_cast<float*>(state_S_addr);
    float* __restrict__ o_out = reinterpret_cast<float*>(o_norm_out_addr);
    const float* __restrict__ og = reinterpret_cast<const float*>(og_addr);

    const int h = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + wave;
    if (h >= H_v || r >= D_v) return;

    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];
    float* Sh = state_S + static_cast<size_t>(h) * D_v * 128;
    float s0 = Sh[static_cast<size_t>(r) * 128 + lane];
    float s1 = Sh[static_cast<size_t>(r) * 128 + lane + 32];
    float s2 = Sh[static_cast<size_t>(r) * 128 + lane + 64];
    float s3 = Sh[static_cast<size_t>(r) * 128 + lane + 96];

    for (int t = 0; t < T; ++t) {
        const float dl = decay_logit[static_cast<size_t>(t) * logit_stride + h] + dtb;
        float g = neg_exp_a * d_softplus(dl);
        if (has_lb) g = fmaxf(g, lb);
        const float eg = __expf(g);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;

        const float* kt = k + (static_cast<size_t>(t) * H_qk + h_qk) * 384;
        const float* vt = v + (static_cast<size_t>(t) * H_v + h) * (3 * D_v);
        const float* blt = beta_logit + static_cast<size_t>(t) * logit_stride + h * 3;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float bp = d_sigmoid(blt[p]);
            const float k0 = kt[p * 128 + lane];
            const float k1 = kt[p * 128 + lane + 32];
            const float k2 = kt[p * 128 + lane + 64];
            const float k3 = kt[p * 128 + lane + 96];
            const float dot = fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3)));
            const float delta = bp * (vt[p * D_v + r] - wave32_sum(dot));
            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);
        }
        const float* qt = q + (static_cast<size_t>(t) * H_qk + h_qk) * 128;
        const float dot = fmaf(s0, qt[lane], fmaf(s1, qt[lane + 32], fmaf(s2, qt[lane + 64], s3 * qt[lane + 96])));
        const float ov = wave32_sum(dot);
        if (lane == 0) {
            o_out[(static_cast<size_t>(t) * H_v + h) * D_v + r] =
                ov * d_silu(og[static_cast<size_t>(t) * og_stride + static_cast<size_t>(h) * D_v + r]);
        }
    }
    Sh[static_cast<size_t>(r) * 128 + lane] = s0;
    Sh[static_cast<size_t>(r) * 128 + lane + 32] = s1;
    Sh[static_cast<size_t>(r) * 128 + lane + 64] = s2;
    Sh[static_cast<size_t>(r) * 128 + lane + 96] = s3;
}

// High-occupancy Chunkwise WY Gated DeltaNet scan (B_t=4 -> M=12, D_k=128, D_v=64, K_hh=3).
// Grid: (8, H_v, 1) -> 128 CTAs on H_v=16 (100% of 64 CUs!), Block: 256 = 8 Wave32s (1 row/wave).
__global__ void __launch_bounds__(256) k_gdp_chunk_wy_dk128_k3_gated(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t decay_logit_addr, uint64_t beta_logit_addr,
    uint64_t dt_bias_addr, uint64_t A_log_addr,
    uint64_t state_S_addr, uint64_t o_norm_out_addr,
    uint64_t og_addr, uint64_t norm_w_addr,
    int32_t T, int32_t H_qk, int32_t H_v, int32_t logit_stride, int32_t og_stride,
    int32_t has_lb, float lb, float eps) {
    (void)norm_w_addr;
    (void)eps;
    const float* __restrict__ q = reinterpret_cast<const float*>(q_addr);
    const float* __restrict__ k = reinterpret_cast<const float*>(k_addr);
    const float* __restrict__ v = reinterpret_cast<const float*>(v_addr);
    const float* __restrict__ decay_logit = reinterpret_cast<const float*>(decay_logit_addr);
    const float* __restrict__ beta_logit = reinterpret_cast<const float*>(beta_logit_addr);
    const float* __restrict__ dt_bias = reinterpret_cast<const float*>(dt_bias_addr);
    const float* __restrict__ A_log = reinterpret_cast<const float*>(A_log_addr);
    float* __restrict__ state_S = reinterpret_cast<float*>(state_S_addr);
    float* __restrict__ o_out = reinterpret_cast<float*>(o_norm_out_addr);
    const float* __restrict__ og = reinterpret_cast<const float*>(og_addr);

    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int KHH = 3;
    constexpr int BT = 4;
    constexpr int MU = BT * KHH;  // 12

    __shared__ __align__(16) float sK[MU][DK];
    __shared__ __align__(16) float sQ[BT][DK];
    __shared__ float sV[MU][8];
    __shared__ float sOg[BT][8];
    __shared__ float sSK[MU][8];
    __shared__ float sSQ[BT][8];
    __shared__ float sU[MU][8];
    __shared__ float sKK[MU][MU];
    __shared__ float sKQ[BT][MU];
    __shared__ float sG_exp[BT];
    __shared__ float sG_rel[BT][BT];
    __shared__ float sBeta[MU];

    const int h = blockIdx.y;
    const int r0 = blockIdx.x * 8;
    if (h >= H_v || r0 >= DV) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = r0 + wave;
    const int h_qk = h / (H_v / H_qk);
    const float neg_exp_a = -__expf(A_log[h]);
    const float dtb = dt_bias[h];

    float* Sh = state_S + static_cast<size_t>(h) * DV * DK;
    float s0 = Sh[static_cast<size_t>(r) * DK + lane];
    float s1 = Sh[static_cast<size_t>(r) * DK + lane + 32];
    float s2 = Sh[static_cast<size_t>(r) * DK + lane + 64];
    float s3 = Sh[static_cast<size_t>(r) * DK + lane + 96];

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int bc = (T - t0 < BT) ? (T - t0) : BT;
        const int M = bc * KHH;

        // 1. Load K, Q, V, Og, Beta, and cumulative decay tables into LDS
        for (int i = tid; i < MU * DK; i += 256) {
            const int m = i >> 7;
            const int c = i & 127;
            const int tau = m / KHH;
            const int ph = m - tau * KHH;
            sK[m][c] = (tau < bc) ? k[(static_cast<size_t>(t0 + tau) * H_qk + h_qk) * KHH * DK + ph * DK + c] : 0.0f;
        }
        for (int i = tid; i < BT * DK; i += 256) {
            const int tau = i >> 7;
            const int c = i & 127;
            sQ[tau][c] = (tau < bc) ? q[(static_cast<size_t>(t0 + tau) * H_qk + h_qk) * DK + c] : 0.0f;
        }
        if (tid < MU * 8) {
            const int m = tid >> 3;
            const int ri = tid & 7;
            const int tau = m / KHH;
            const int ph = m - tau * KHH;
            sV[m][ri] = (tau < bc) ? v[(static_cast<size_t>(t0 + tau) * H_v + h) * KHH * DV + ph * DV + r0 + ri] : 0.0f;
        }
        if (tid < BT * 8) {
            const int tau = tid >> 3;
            const int ri = tid & 7;
            sOg[tau][ri] = (tau < bc) ? og[static_cast<size_t>(t0 + tau) * og_stride + static_cast<size_t>(h) * DV + r0 + ri] : 0.0f;
        }
        if (tid < MU) {
            const int tau = tid / KHH;
            const int ph = tid - tau * KHH;
            sBeta[tid] = (tau < bc) ? d_sigmoid(beta_logit[static_cast<size_t>(t0 + tau) * logit_stride + h * KHH + ph]) : 0.0f;
        }
        if (tid == 0) {
            float g_cum[BT] = {0.f, 0.f, 0.f, 0.f};
            float acc_g = 0.0f;
            for (int tau = 0; tau < BT; ++tau) {
                if (tau < bc) {
                    const float dl = decay_logit[static_cast<size_t>(t0 + tau) * logit_stride + h] + dtb;
                    float g = neg_exp_a * d_softplus(dl);
                    if (has_lb) g = fmaxf(g, lb);
                    acc_g += g;
                    g_cum[tau] = acc_g;
                    sG_exp[tau] = __expf(acc_g);
                } else {
                    g_cum[tau] = acc_g;
                    sG_exp[tau] = 0.0f;
                }
            }
#pragma unroll
            for (int a = 0; a < BT; ++a) {
#pragma unroll
                for (int b = 0; b <= a; ++b) {
                    sG_rel[a][b] = (a < bc) ? __expf(g_cum[a] - g_cum[b]) : 0.0f;
                }
            }
        }
        __syncthreads();

        // 2. Cooperative SK[12][8], SQ[4][8], KK[12][12] (66 pairs), KQ[4][12] (30 pairs)
#pragma unroll
        for (int m = 0; m < MU; ++m) {
            if (m < M) {
                const float d = fmaf(s0, sK[m][lane], fmaf(s1, sK[m][lane + 32], fmaf(s2, sK[m][lane + 64], s3 * sK[m][lane + 96])));
                const float tot = wave32_sum(d);
                if (lane == 0) sSK[m][wave] = tot;
            }
        }
#pragma unroll
        for (int tau = 0; tau < BT; ++tau) {
            if (tau < bc) {
                const float d = fmaf(s0, sQ[tau][lane], fmaf(s1, sQ[tau][lane + 32], fmaf(s2, sQ[tau][lane + 64], s3 * sQ[tau][lane + 96])));
                const float tot = wave32_sum(d);
                if (lane == 0) sSQ[tau][wave] = tot;
            }
        }
        static constexpr uint8_t KK_M[66] = {
            1, 2,2, 3,3,3, 4,4,4,4, 5,5,5,5,5, 6,6,6,6,6,6, 7,7,7,7,7,7,7,
            8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9,9, 10,10,10,10,10,10,10,10,10,10,
            11,11,11,11,11,11,11,11,11,11,11
        };
        static constexpr uint8_t KK_N[66] = {
            0, 0,1, 0,1,2, 0,1,2,3, 0,1,2,3,4, 0,1,2,3,4,5, 0,1,2,3,4,5,6,
            0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7,8, 0,1,2,3,4,5,6,7,8,9,
            0,1,2,3,4,5,6,7,8,9,10
        };
        for (int p = wave; p < 66; p += 8) {
            const int m = KK_M[p];
            const int n = KK_N[p];
            if (m < M) {
                const float d = fmaf(sK[m][lane], sK[n][lane],
                                fmaf(sK[m][lane + 32], sK[n][lane + 32],
                                fmaf(sK[m][lane + 64], sK[n][lane + 64],
                                     sK[m][lane + 96] * sK[n][lane + 96])));
                const float dot = wave32_sum(d);
                if (lane == 0) sKK[m][n] = sG_rel[m / KHH][n / KHH] * dot;
            }
        }
        static constexpr uint8_t KQ_T[30] = {
            0,0,0, 1,1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,3,3,3,3
        };
        static constexpr uint8_t KQ_N[30] = {
            0,1,2, 0,1,2,3,4,5, 0,1,2,3,4,5,6,7,8, 0,1,2,3,4,5,6,7,8,9,10,11
        };
        for (int p = wave; p < 30; p += 8) {
            const int tau = KQ_T[p];
            const int n = KQ_N[p];
            if (tau < bc) {
                const float d = fmaf(sQ[tau][lane], sK[n][lane],
                                fmaf(sQ[tau][lane + 32], sK[n][lane + 32],
                                fmaf(sQ[tau][lane + 64], sK[n][lane + 64],
                                     sQ[tau][lane + 96] * sK[n][lane + 96])));
                const float dot = wave32_sum(d);
                if (lane == 0) sKQ[tau][n] = sG_rel[tau][n / KHH] * dot;
            }
        }
        __syncthreads();

        // 3. Fully unrolled register triangular solve for all 8 rows in parallel (lane 0 of each wave)
        if (lane == 0) {
            float u[MU];
#pragma unroll
            for (int m = 0; m < MU; ++m) {
                float acc = sG_exp[m / KHH] * sSK[m][wave];
#pragma unroll
                for (int n = 0; n < m; ++n) {
                    acc = fmaf(sKK[m][n], u[n], acc);
                }
                u[m] = (m < M) ? (sBeta[m] * (sV[m][wave] - acc)) : 0.0f;
            }
#pragma unroll
            for (int tau = 0; tau < BT; ++tau) {
                if (tau < bc) {
                    float ov = sG_exp[tau] * sSQ[tau][wave];
#pragma unroll
                    for (int n = 0; n < tau * KHH + KHH; ++n) {
                        ov = fmaf(sKQ[tau][n], u[n], ov);
                    }
                    o_out[(static_cast<size_t>(t0 + tau) * H_v + h) * DV + r] = ov * d_silu(sOg[tau][wave]);
                }
            }
            const int last_tau = bc - 1;
#pragma unroll
            for (int m = 0; m < MU; ++m) {
                sU[m][wave] = (m < M) ? (sG_rel[last_tau][m / KHH] * u[m]) : 0.0f;
            }
        }
        __syncthreads();

        // 4. Parallel rank-M update of persistent S[r, 0..127] across all 8 waves
        const float eg_tot = sG_exp[bc - 1];
        s0 *= eg_tot; s1 *= eg_tot; s2 *= eg_tot; s3 *= eg_tot;
#pragma unroll
        for (int m = 0; m < MU; ++m) {
            const float us = sU[m][wave];
            s0 = fmaf(us, sK[m][lane], s0);
            s1 = fmaf(us, sK[m][lane + 32], s1);
            s2 = fmaf(us, sK[m][lane + 64], s2);
            s3 = fmaf(us, sK[m][lane + 96], s3);
        }
        if (t0 + BT < T) __syncthreads();
    }

    Sh[static_cast<size_t>(r) * DK + lane] = s0;
    Sh[static_cast<size_t>(r) * DK + lane + 32] = s1;
    Sh[static_cast<size_t>(r) * DK + lane + 64] = s2;
    Sh[static_cast<size_t>(r) * DK + lane + 96] = s3;
}

}  // extern "C"
