// common.hip - RDNA4 (gfx1201) primitives, S_K / FP8 / MXFP4 decoders, and ABI structs
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using half_t = _Float16;
typedef float fv8 __attribute__((ext_vector_type(8)));
typedef int iv2 __attribute__((ext_vector_type(2)));
typedef int iv8 __attribute__((ext_vector_type(8)));
typedef _Float16 fp16x8 __attribute__((ext_vector_type(8)));
typedef short s16x8 __attribute__((ext_vector_type(8)));
typedef unsigned int uv4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ld_u128_nt(const void* p) {
    return __builtin_bit_cast(uint4, __builtin_nontemporal_load(reinterpret_cast<const uv4_t*>(p)));
}

__device__ __forceinline__ uint2 ld_u64_nt(const void* p) {
    const uint64_t v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
    return make_uint2(static_cast<uint32_t>(v & 0xFFFFFFFFu), static_cast<uint32_t>(v >> 32));
}

__device__ __forceinline__ uint32_t ld_u32_nt(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
}

constexpr int FMT_S1_25 = 0;
constexpr int FMT_S1_5  = 1;
constexpr int FMT_S2_K  = 2;
constexpr int FMT_S3_K  = 3;
constexpr int FMT_S4_K  = 4;
constexpr int FMT_S5_K  = 5;
constexpr int FMT_S6_K  = 6;
constexpr int FMT_S8_K  = 8;
constexpr int FMT_MXFP4 = 39;
constexpr int FMT_Q8ROW = 100;
constexpr int FMT_F32   = 101;
constexpr int FMT_BF16  = 102;
constexpr int FMT_F16   = 103;

constexpr int PAGE_SHIFT = 12;
constexpr int PAGE_SIZE  = 4096;
constexpr int PAGE_MASK  = 4095;

__device__ constexpr int sk_sb_bytes(int f) noexcept {
    return f == FMT_S1_25 ? 48
         : f == FMT_S1_5  ? 58
         : f == FMT_S2_K  ? 70
         : f == FMT_S3_K  ? 102
         : f == FMT_S4_K  ? 134
         : f == FMT_S5_K  ? 166
         : f == FMT_S6_K  ? 198
         : f == FMT_S8_K  ? 262
                          : 0;
}

struct GpuExpertDescDev {
    uint64_t w1_off;
    uint64_t w2_off;
    uint64_t w1_scale_off;
    uint64_t w2_scale_off;
    uint8_t  code;
    uint8_t  resident;
    uint8_t  layout_flags;  // 0 = native .strata, 1 = W32 coalesced 8-row planar tile
    uint8_t  pad;
};

struct GpuActiveGroup {
    int32_t expert_id;
    int32_t tok_off;
    int32_t tok_cnt;
};

struct MoeWmmaTile {
    int32_t grp_idx;
    int32_t m_tile_off;
};

struct LogitCand {
    float   val;
    int32_t idx;
};

struct DevStepCtrl {
    int32_t  target_pos;
    int32_t  mtp_pos;
    uint64_t db_base_seq;
    uint32_t db_ring_mask;
    uint32_t db_slot_floats;
    int32_t  n_keep;
    int32_t  next_root_tok;
    int8_t   tree_parents[16];
    uint16_t tree_anc_mask[16];
    uint8_t  compact_offs[16];
};
static_assert(sizeof(DevStepCtrl) == 96, "DevStepCtrl size mismatch");

struct GdpReplayLayerDesc {
    uint64_t src_q_addr;
    uint64_t src_k_addr;
    uint64_t src_v_addr;
    uint64_t snap_q_addr;
    uint64_t snap_k_addr;
    uint64_t snap_v_addr;
    uint64_t state_q_addr;
    uint64_t state_k_addr;
    uint64_t state_v_addr;
    uint64_t w_q_addr;
    uint64_t w_k_addr;
    uint64_t w_v_addr;
    uint64_t decay_logit_addr;
    uint64_t beta_logit_addr;
    uint64_t dt_bias_addr;
    uint64_t a_log_addr;
    uint64_t snap_s_addr;
    uint64_t state_s_addr;
    int32_t  src_stride;
    int32_t  logit_stride;
    int32_t  h_qk;
    int32_t  h_v;
    int32_t  k_hh;
    int32_t  d_k;
    int32_t  d_v;
    int32_t  has_lb;
    float    q_scale;
    float    eps;
    float    lb;
    int32_t  pad;
};
static_assert(sizeof(GdpReplayLayerDesc) == 192, "GdpReplayLayerDesc size mismatch");

struct AttnCompactLayerDesc {
    uint64_t k_q_pages_addr;
    uint64_t k_s_pages_addr;
    uint64_t v_q_pages_addr;
    uint64_t v_s_pages_addr;
    uint64_t ik_q_pages_addr;
    uint64_t ik_s_pages_addr;
    int32_t  kv_dim;
    int32_t  idx_k_dim;
    int32_t  use_mtp_pos;
    int32_t  pad;
};
static_assert(sizeof(AttnCompactLayerDesc) == 64, "AttnCompactLayerDesc size mismatch");

__device__ __forceinline__ int32_t ctrl_eff_pos(
    uint64_t d_ctrl_addr, int32_t use_mtp_pos, int32_t fallback_pos) {
    if (!d_ctrl_addr) return fallback_pos;
    const DevStepCtrl* ctrl = reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr);
    return use_mtp_pos ? ctrl->mtp_pos : ctrl->target_pos;
}

__device__ __forceinline__ int tree_parent_at(
    uint64_t d_ctrl_addr, uint64_t tp_lo, uint64_t tp_hi, int t) {
    if (d_ctrl_addr) {
        return static_cast<int>(reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr)->tree_parents[t]);
    }
    return (t < 8)
        ? static_cast<int>(static_cast<int8_t>((tp_lo >> (t * 8)) & 0xFFu))
        : static_cast<int>(static_cast<int8_t>((tp_hi >> ((t - 8) * 8)) & 0xFFu));
}

__device__ __forceinline__ uint32_t tree_anc_mask_at(
    uint64_t d_ctrl_addr,
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3,
    int t) {
    if (d_ctrl_addr) {
        return static_cast<uint32_t>(
            reinterpret_cast<const DevStepCtrl*>(d_ctrl_addr)->tree_anc_mask[t]);
    }
    const uint64_t w = (t < 4) ? m0 : ((t < 8) ? m1 : ((t < 12) ? m2 : m3));
    return static_cast<uint32_t>((w >> ((t & 3) * 16)) & 0xFFFFu);
}

// ---- Wave32 & RDNA4 Primitives ----
__device__ __forceinline__ float wave32_sum(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1151__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
#endif
}

__device__ __forceinline__ float wave32_max(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1151__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true)));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
#endif
}

__device__ __forceinline__ void sync_lds() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int sdot4_i32(int a, int b, int c) {
#if __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int s = c;
    s += static_cast<int>(static_cast<int8_t>(a & 0xFF)) * static_cast<int>(static_cast<int8_t>(b & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
    return s;
#endif
}

__device__ __forceinline__ iv8 iv8_zero() { return iv8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ fv8 fv8_zero() { return fv8{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ __forceinline__ iv2 ld_iv2(const int8_t* p, int hi) {
    const uint2 a = *reinterpret_cast<const uint2*>(p + hi * 8);
    return __builtin_bit_cast(iv2, a);
}

__device__ __forceinline__ iv8 wmma_i8(iv2 a, iv2 b, iv8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ fv8 wmma_f16(fp16x8 a, fp16x8 b, fv8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ fv8 wmma_bf16(s16x8 a, s16x8 b, fv8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ int acc_m(int r, int lane) { return 8 * (lane >> 4) + r; }
__device__ __forceinline__ int acc_n(int /*r*/, int lane) { return lane & 15; }

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint2 ld_u64(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ uint4 ld_u128(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t b) {
    return static_cast<float>(__builtin_bit_cast(half_t, b));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_u16(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16);
}

__device__ __forceinline__ void f32_to_bf16x2_u16(float v, uint16_t& hi, uint16_t& lo) {
    hi = f32_to_bf16_rne_u16(v);
    const float hi_f = bf16_bits_to_f32(hi);
    const float rem = isfinite(v) ? (v - hi_f) : 0.0f;
    lo = f32_to_bf16_rne_u16(rem);
}

__device__ __forceinline__ int clamp_i8(float x) {
    const int v = __float2int_rn(x);
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

__device__ __forceinline__ uint32_t pack4_i8(int a, int b, int c, int d) {
    return (static_cast<uint32_t>(a) & 0xFFu) |
           ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(c) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(d) & 0xFFu) << 24);
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-fminf(x, 88.0f))))
                       : (__expf(fmaxf(x, -88.0f)) / (1.0f + __expf(fmaxf(x, -88.0f))));
}

__device__ __forceinline__ float d_silu(float x) {
    return x * d_sigmoid(x);
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale) {
    const float t = clamp_scale * tanhf(x / clamp_scale);
    const float r = fmaxf(0.0f, t);
    return r * r;
}

// ---- Constant Tables ----
__device__ __constant__ int8_t c_s125_cb[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

__device__ __constant__ float c_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __constant__ float c_e4m3_lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, NAN,
};

__device__ __forceinline__ uint8_t f32_to_e4m3fn_rne(float x) {
    const uint32_t u0 = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (u0 >> 24) & 0x80u;
    const float ax = fabsf(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const float thresh = 0.5f * (c_e4m3_lut[mid] + c_e4m3_lut[mid + 1]);
        if (ax < thresh || (ax == thresh && (mid & 1) == 0)) hi = mid;
        else lo = mid + 1;
    }
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(lo));
}

__device__ __forceinline__ float ceil_pow2_pos_f32(float x) {
    x = fmaxf(x, 1e-30f);
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFu) == 0u) return x;
    return __builtin_bit_cast(float, (u & 0x7F800000u) + 0x00800000u);
}

// ---- LDS S1.25 LUT & S_K Unpackers ----
__device__ __forceinline__ uint32_t* s125_i8_lut() {
    __shared__ uint32_t lut[32];
    return lut;
}
__device__ __forceinline__ void s125_i8_lut_init() {
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        s125_i8_lut()[i] = pack4_i8(c_s125_cb[i][0], c_s125_cb[i][1], c_s125_cb[i][2], c_s125_cb[i][3]);
    }
}

__device__ __forceinline__ int s15_trit(uint32_t b, int d) {
    if (b >= 243u) return 0;
    const uint32_t m = d == 0 ? 65536u : d == 1 ? 21846u : d == 2 ? 7282u : d == 3 ? 2428u : 810u;
    const uint32_t x = (b * m) >> 16;
    const uint32_t x3 = (x * 21846u) >> 16;
    return static_cast<int>(x - 3u * x3) - 1;
}

__device__ __forceinline__ uint32_t s125_index(const uint8_t* pl, int n) {
    const int G = n >> 3, j = n & 7;
    const int bit = 5 * j;
    const uint8_t* p = pl + G * 5 + (bit >> 3);
    const uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    return (v >> (bit & 7)) & 31u;
}

__device__ __forceinline__ float s125_fine(const uint8_t* pl, int g) {
    const uint32_t fb = pl[40 + (g >> 1)];
    return 0.5f + static_cast<float>((fb >> ((g & 1) * 4)) & 15u) * (1.0f / 15.0f);
}

template <int FMT>
__device__ __forceinline__ float sk_eff(const uint8_t* blk, int g) {
    const float D = fp16_bits_to_f32(ld_u16(blk));
    float eff = D * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f));
    if constexpr (FMT == FMT_S1_25) eff *= s125_fine(blk + 6, g);
    return eff;
}

template <int FMT>
__device__ __forceinline__ float sk_eff_i8(const uint8_t* blk, int g) {
    const float eff = sk_eff<FMT>(blk, g);
    if constexpr (FMT >= FMT_S2_K && FMT <= FMT_S6_K) return 0.5f * eff;
    else return eff;
}

template <int FMT>
__device__ __forceinline__ void decode_sk_8_i8(const uint8_t* blk, int g, int u8, int32_t& w0, int32_t& w1) {
    const uint8_t* pl = blk + 6;
    const int j0 = (g << 6) + (u8 << 3);
    if constexpr (FMT == FMT_S8_K) {
        const uint2 v = ld_u64(pl + j0);
        w0 = static_cast<int32_t>(v.x);
        w1 = static_cast<int32_t>(v.y);
    } else if constexpr (FMT == FMT_S2_K) {
        const uint32_t raw = ld_u16(pl + (j0 >> 2));
        w0 = static_cast<int32_t>(pack4_i8(static_cast<int>((raw & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 2) & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 4) & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 6) & 3u) << 1) - 3));
        w1 = static_cast<int32_t>(pack4_i8(static_cast<int>(((raw >> 8) & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 10) & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 12) & 3u) << 1) - 3,
                                           static_cast<int>(((raw >> 14) & 3u) << 1) - 3));
    } else if constexpr (FMT == FMT_S3_K) {
        const uint32_t lo = ld_u16(pl + (j0 >> 2));
        const uint32_t hi = pl[64 + (j0 >> 3)];
        int v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int q = static_cast<int>(((lo >> (2 * t)) & 3u) | (((hi >> t) & 1u) << 2));
            v[t] = (q << 1) - 7;
        }
        w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
        w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
    } else if constexpr (FMT == FMT_S4_K) {
        const uint32_t raw = ld_u32(pl + (j0 >> 1));
        int v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = static_cast<int>(((raw >> (4 * t)) & 15u) << 1) - 15;
        w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
        w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
    } else if constexpr (FMT == FMT_S5_K) {
        const uint32_t lo = ld_u32(pl + (j0 >> 1));
        const uint32_t hi = pl[128 + (j0 >> 3)];
        int v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int q = static_cast<int>(((lo >> (4 * t)) & 15u) | (((hi >> t) & 1u) << 4));
            v[t] = (q << 1) - 31;
        }
        w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
        w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
    } else if constexpr (FMT == FMT_S6_K) {
        const uint32_t lo = ld_u32(pl + (j0 >> 1));
        const uint32_t hi = ld_u16(pl + 128 + (j0 >> 2));
        int v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int q = static_cast<int>(((lo >> (4 * t)) & 15u) | (((hi >> (2 * t)) & 3u) << 4));
            v[t] = (q << 1) - 63;
        }
        w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
        w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
    } else if constexpr (FMT == FMT_S1_25) {
        const uint32_t i0 = s125_index(pl, j0 >> 2);
        const uint32_t i1 = s125_index(pl, (j0 + 4) >> 2);
        w0 = static_cast<int32_t>(pack4_i8(c_s125_cb[i0][0], c_s125_cb[i0][1], c_s125_cb[i0][2], c_s125_cb[i0][3]));
        w1 = static_cast<int32_t>(pack4_i8(c_s125_cb[i1][0], c_s125_cb[i1][1], c_s125_cb[i1][2], c_s125_cb[i1][3]));
    } else {
        int v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = s15_trit(pl[(j0 + t) / 5], (j0 + t) % 5);
        w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
        w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
    }
}

__device__ __forceinline__ void decode_s2k_u16_i8(uint32_t raw, int32_t& w0, int32_t& w1) {
    w0 = static_cast<int32_t>(pack4_i8(static_cast<int>((raw & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 2) & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 4) & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 6) & 3u) << 1) - 3));
    w1 = static_cast<int32_t>(pack4_i8(static_cast<int>(((raw >> 8) & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 10) & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 12) & 3u) << 1) - 3,
                                       static_cast<int>(((raw >> 14) & 3u) << 1) - 3));
}

__device__ __forceinline__ void decode_s3k_u16_u8_i8(uint32_t lo, uint32_t hi, int32_t& w0, int32_t& w1) {
    int v[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int q = static_cast<int>(((lo >> (2 * t)) & 3u) | (((hi >> t) & 1u) << 2));
        v[t] = (q << 1) - 7;
    }
    w0 = static_cast<int32_t>(pack4_i8(v[0], v[1], v[2], v[3]));
    w1 = static_cast<int32_t>(pack4_i8(v[4], v[5], v[6], v[7]));
}

template <int FMT>
__device__ __forceinline__ void decode_sk_8(const uint8_t* blk, int j0, float (&w)[8]) {
    const int g = j0 >> 6;
    const float eff = sk_eff_i8<FMT>(blk, g);
    int32_t w0, w1;
    decode_sk_8_i8<FMT>(blk, g, (j0 >> 3) & 7, w0, w1);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        w[t]     = static_cast<float>(static_cast<int8_t>((static_cast<uint32_t>(w0) >> (8 * t)) & 0xFFu)) * eff;
        w[t + 4] = static_cast<float>(static_cast<int8_t>((static_cast<uint32_t>(w1) >> (8 * t)) & 0xFFu)) * eff;
    }
}

// ---- RawSub Prefetch Structs & Int8 Unpackers for RDNA4 INT8 WMMA ----
template <int FMT>
struct RawSub {
    static constexpr int NLO = (FMT == FMT_S8_K) ? 16 : (FMT == FMT_S4_K || FMT == FMT_S5_K || FMT == FMT_S6_K) ? 8 : 4;
    static constexpr int NHI = (FMT == FMT_S6_K) ? 4 : (FMT == FMT_S3_K || FMT == FMT_S5_K) ? 2 : 1;
    uint32_t lo[NLO];
    uint32_t hi[NHI];
    uint16_t D;
    uint8_t sc;
    uint8_t fine;
};

__device__ __forceinline__ uint32_t byte_at4(const uint32_t* w, int idx) {
    return (w[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu;
}

template <int FMT>
__device__ __forceinline__ void load_raw(const uint8_t* blk, int dg, RawSub<FMT>& r) {
    r.D = ld_u16(blk);
    r.sc = blk[2 + dg];
    const uint8_t* pl = blk + 6;
    if constexpr (FMT == FMT_S1_25) {
        const uint8_t* p = pl + dg * 10;
        r.lo[0] = ld_u32(p);
        r.lo[1] = ld_u32(p + 4);
        r.lo[2] = ld_u16(p + 8);
        r.lo[3] = 0;
        r.hi[0] = 0;
        r.fine = (pl[40 + (dg >> 1)] >> ((dg & 1) * 4)) & 15u;
    } else if constexpr (FMT == FMT_S1_5) {
        const int t0 = dg * 64;
        const uint8_t* p = pl + (t0 / 5);
        r.lo[0] = ld_u32(p);
        r.lo[1] = ld_u32(p + 4);
        r.lo[2] = ld_u32(p + 8);
        r.lo[3] = ld_u16(p + 12);
        r.hi[0] = static_cast<uint32_t>(t0);
        r.fine = 0;
    } else if constexpr (FMT == FMT_S2_K) {
        const uint4 v = ld_u128(pl + dg * 16);
        r.lo[0] = v.x; r.lo[1] = v.y; r.lo[2] = v.z; r.lo[3] = v.w;
        r.hi[0] = 0; r.fine = 0;
    } else if constexpr (FMT == FMT_S3_K) {
        const uint4 v = ld_u128(pl + dg * 16);
        r.lo[0] = v.x; r.lo[1] = v.y; r.lo[2] = v.z; r.lo[3] = v.w;
        const uint2 h = ld_u64(pl + 64 + dg * 8);
        r.hi[0] = h.x; r.hi[1] = h.y;
        r.fine = 0;
    } else if constexpr (FMT == FMT_S4_K) {
        const uint4 v0 = ld_u128(pl + dg * 32);
        const uint4 v1 = ld_u128(pl + dg * 32 + 16);
        r.lo[0] = v0.x; r.lo[1] = v0.y; r.lo[2] = v0.z; r.lo[3] = v0.w;
        r.lo[4] = v1.x; r.lo[5] = v1.y; r.lo[6] = v1.z; r.lo[7] = v1.w;
        r.hi[0] = 0; r.fine = 0;
    } else if constexpr (FMT == FMT_S5_K) {
        const uint4 v0 = ld_u128(pl + dg * 32);
        const uint4 v1 = ld_u128(pl + dg * 32 + 16);
        r.lo[0] = v0.x; r.lo[1] = v0.y; r.lo[2] = v0.z; r.lo[3] = v0.w;
        r.lo[4] = v1.x; r.lo[5] = v1.y; r.lo[6] = v1.z; r.lo[7] = v1.w;
        const uint2 h = ld_u64(pl + 128 + dg * 8);
        r.hi[0] = h.x; r.hi[1] = h.y;
        r.fine = 0;
    } else if constexpr (FMT == FMT_S6_K) {
        const uint4 v0 = ld_u128(pl + dg * 32);
        const uint4 v1 = ld_u128(pl + dg * 32 + 16);
        r.lo[0] = v0.x; r.lo[1] = v0.y; r.lo[2] = v0.z; r.lo[3] = v0.w;
        r.lo[4] = v1.x; r.lo[5] = v1.y; r.lo[6] = v1.z; r.lo[7] = v1.w;
        const uint4 h = ld_u128(pl + 128 + dg * 16);
        r.hi[0] = h.x; r.hi[1] = h.y; r.hi[2] = h.z; r.hi[3] = h.w;
        r.fine = 0;
    } else {
        for (int i = 0; i < 4; ++i) {
            const uint4 v = ld_u128(pl + dg * 64 + i * 16);
            r.lo[4 * i + 0] = v.x; r.lo[4 * i + 1] = v.y; r.lo[4 * i + 2] = v.z; r.lo[4 * i + 3] = v.w;
        }
        r.hi[0] = 0; r.fine = 0;
    }
}

template <int FMT>
__device__ __forceinline__ float raw_eff_i8(const RawSub<FMT>& r) {
    float eff = fp16_bits_to_f32(r.D) * (static_cast<float>(r.sc) * (1.0f / 255.0f));
    if constexpr (FMT == FMT_S1_25) eff *= (0.5f + static_cast<float>(r.fine) * (1.0f / 15.0f));
    else if constexpr (FMT >= FMT_S2_K && FMT <= FMT_S6_K) eff *= 0.5f;
    return eff;
}

template <int FMT, int U8>
__device__ __forceinline__ void raw_q8(const RawSub<FMT>& r, uint32_t (&q)[8]) {
    if constexpr (FMT == FMT_S2_K || FMT == FMT_S3_K) {
        const uint32_t w = (r.lo[U8 >> 1] >> (16 * (U8 & 1))) & 0xFFFFu;
        uint32_t hb = 0;
        if constexpr (FMT == FMT_S3_K) hb = (r.hi[U8 >> 2] >> (8 * (U8 & 3))) & 0xFFu;
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = ((w >> (2 * k)) & 3u) | (FMT == FMT_S3_K ? (((hb >> k) & 1u) << 2) : 0u);
    } else if constexpr (FMT == FMT_S4_K || FMT == FMT_S5_K || FMT == FMT_S6_K) {
        const uint32_t w = r.lo[U8];
        uint32_t hb = 0, h16 = 0;
        if constexpr (FMT == FMT_S5_K) hb = (r.hi[U8 >> 2] >> (8 * (U8 & 3))) & 0xFFu;
        if constexpr (FMT == FMT_S6_K) h16 = (r.hi[U8 >> 1] >> (16 * (U8 & 1))) & 0xFFFFu;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (w >> (4 * k)) & 15u;
            if constexpr (FMT == FMT_S5_K) v |= ((hb >> k) & 1u) << 4;
            if constexpr (FMT == FMT_S6_K) v |= ((h16 >> (2 * k)) & 3u) << 4;
            q[k] = v;
        }
    }
}

template <int FMT, int U8>
__device__ __forceinline__ void dequant_unit_i8(const RawSub<FMT>& r, int8_t* dst) {
    if constexpr (FMT == FMT_S8_K) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(r.lo[2 * U8], r.lo[2 * U8 + 1]);
    } else if constexpr (FMT == FMT_S1_25) {
        constexpr int p = 10 * U8, wi = p >> 5, sh = p & 31;
        uint32_t bits;
        if constexpr (sh + 10 <= 32) bits = (r.lo[wi] >> sh) & 0x3FFu;
        else bits = ((r.lo[wi] >> sh) | (r.lo[wi + 1] << (32 - sh))) & 0x3FFu;
        const uint32_t* lut = s125_i8_lut();
        *reinterpret_cast<uint2*>(dst) = make_uint2(lut[bits & 31u], lut[bits >> 5]);
    } else if constexpr (FMT == FMT_S1_5) {
        const uint32_t t0 = r.hi[0], byte0 = t0 / 5u;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ti0 = t0 + 8 * U8 + k;
            const uint32_t ti1 = ti0 + 4;
            const int v0 = s15_trit(byte_at4(r.lo, static_cast<int>(ti0 / 5u - byte0)), static_cast<int>(ti0 % 5u));
            const int v1 = s15_trit(byte_at4(r.lo, static_cast<int>(ti1 / 5u - byte0)), static_cast<int>(ti1 % 5u));
            w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0))) << (8 * k);
            w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1))) << (8 * k);
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    } else {
        constexpr int BIAS = (FMT == FMT_S2_K) ? 3 : (FMT == FMT_S3_K) ? 7 : (FMT == FMT_S4_K) ? 15 : (FMT == FMT_S5_K) ? 31 : 63;
        uint32_t q[8];
        raw_q8<FMT, U8>(r, q);
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int a = static_cast<int>(q[k] << 1) - BIAS;
            const int b = static_cast<int>(q[4 + k] << 1) - BIAS;
            w0 |= (static_cast<uint32_t>(a) & 0xFFu) << (8 * k);
            w1 |= (static_cast<uint32_t>(b) & 0xFFu) << (8 * k);
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    }
}

template <int FMT>
__device__ __forceinline__ void dequant_sub_i8(const RawSub<FMT>& r, int8_t* dst) {
    if constexpr (FMT == FMT_S8_K) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        d4[0] = make_uint4(r.lo[0], r.lo[1], r.lo[2], r.lo[3]);
        d4[1] = make_uint4(r.lo[4], r.lo[5], r.lo[6], r.lo[7]);
        d4[2] = make_uint4(r.lo[8], r.lo[9], r.lo[10], r.lo[11]);
        d4[3] = make_uint4(r.lo[12], r.lo[13], r.lo[14], r.lo[15]);
    } else {
        dequant_unit_i8<FMT, 0>(r, dst + 0);
        dequant_unit_i8<FMT, 1>(r, dst + 8);
        dequant_unit_i8<FMT, 2>(r, dst + 16);
        dequant_unit_i8<FMT, 3>(r, dst + 24);
        dequant_unit_i8<FMT, 4>(r, dst + 32);
        dequant_unit_i8<FMT, 5>(r, dst + 40);
        dequant_unit_i8<FMT, 6>(r, dst + 48);
        dequant_unit_i8<FMT, 7>(r, dst + 56);
    }
}

// ---- Shared In-Wave FWHT64 & Q8_G64 Quantization Helpers ----
__device__ __forceinline__ void wave32_fwht64(float& u0, float& u1, int lane) {
#pragma unroll
    for (int len = 1; len <= 16; len <<= 1) {
        const float p0 = __shfl_xor(u0, len, 32);
        const float p1 = __shfl_xor(u1, len, 32);
        if ((lane & len) == 0) {
            u0 = u0 + p0;
            u1 = u1 + p1;
        } else {
            u0 = p0 - u0;
            u1 = p1 - u1;
        }
    }
    const float a = (u0 + u1) * 0.125f;
    const float b = (u0 - u1) * 0.125f;
    u0 = a;
    u1 = b;
}

template <bool TWO_TERM>
__device__ __forceinline__ void wave32_quant_q8_g64(
    float u0, float u1, int lane,
    int8_t* __restrict__ q0_dst, int8_t* __restrict__ q1_dst,
    float* __restrict__ d0_dst, float* __restrict__ d1_dst) {
    const float am0 = wave32_max(fmaxf(fabsf(u0), fabsf(u1)));
    const float d0 = am0 * (1.0f / 127.0f);
    const float inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
    const int q0a = clamp_i8(u0 * inv0);
    const int q0b = clamp_i8(u1 * inv0);
    q0_dst[lane]      = static_cast<int8_t>(q0a);
    q0_dst[lane + 32] = static_cast<int8_t>(q0b);
    if (lane == 0) *d0_dst = d0;

    if constexpr (TWO_TERM) {
        const float r0 = u0 - d0 * static_cast<float>(q0a);
        const float r1 = u1 - d0 * static_cast<float>(q0b);
        const float am1 = wave32_max(fmaxf(fabsf(r0), fabsf(r1)));
        const float d1 = am1 * (1.0f / 127.0f);
        const float inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        q1_dst[lane]      = static_cast<int8_t>(clamp_i8(r0 * inv1));
        q1_dst[lane + 32] = static_cast<int8_t>(clamp_i8(r1 * inv1));
        if (lane == 0) *d1_dst = d1;
    }
}
