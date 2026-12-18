/*
 * Native Pascal (sm_60 / Tesla P100) CUDA kernels for ComfyUI.
 *
 * Kernels:
 *   1. p100_flash_attn_fp16            - Native __hfma2 fused FlashAttention (D=64 BR=64/128, D=128)
 *   2. p100_add_bias_fp16              - Vectorized 128-bit __hadd2 row-bias addition
 *   3. p100_fused_geglu_fp16           - Fused Bias + Split + exact GELU + Mul in 1 HBM2 pass
 *   4. p100_layernorm_fp16             - Vectorized 128-bit FP16 LayerNorm (FP32 stats)
 *   5. p100_groupnorm_silu_fp16        - Fused GroupNorm (+ optional SiLU) for NCHW
 *   6. p100_dequant_int8_convrot_fht256 - Single-pass Radix-4 Fast Regular Hadamard INT8 dequant (12-22x)
 *   7. p100_rmsnorm_fp16               - Vectorized 128-bit FP16 RMSNorm (q/k D=128 & hidden, 9-16x)
 *   8. p100_fused_situ                 - Fused MOSS-Image soft-capped SiTU activation (FP16/FP32, 7-9x)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
__device__ __forceinline__ half2 hfma2_s(half2 a, half2 b, half2 c) {
#if __CUDA_ARCH__ >= 530
    return __hfma2(a, b, c);
#else
    float2 fa = __half22float2(a), fb = __half22float2(b), fc = __half22float2(c);
    return __floats2half2_rn(fa.x * fb.x + fc.x, fa.y * fb.y + fc.y);
#endif
}

__device__ __forceinline__ half2 hadd2_s(half2 a, half2 b) {
#if __CUDA_ARCH__ >= 530
    return __hadd2(a, b);
#else
    float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
#endif
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// ============================================================================
// 1A. FlashAttention sm_60 __hfma2 for D = 64, BR = 64, BC = 64 (128 threads, 2 blocks/SM)
// ============================================================================
__global__ __launch_bounds__(128, 2)
void flash_attn_d64_br64_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int B, int H, int Sq, int Sk,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float scale)
{
    constexpr int BR = 64, BC = 64, D = 64, PAD = 8;

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh % H;

    const int tid = threadIdx.x;
    const int tx  = tid & 7;   // 0..7  (8 cols)
    const int ty  = tid >> 3;  // 0..15 (4 rows)
    const int q_base = q_block * BR;

    const half* Q_bh = Q + b * q_sb + h * q_sh;
    const half* K_bh = K + b * k_sb + h * k_sh;
    const half* V_bh = V + b * v_sb + h * v_sh;
    half*       O_bh = O + b * o_sb + h * o_sh;

    __shared__ __align__(16) half sQ[D][BR + PAD];
    __shared__ __align__(16) half sKP[D][BC + PAD];
    __shared__ __align__(16) half sV[BC][D + PAD];

    const half2 hscale2 = __float2half2_rn(scale);
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 128;
        int row = idx >> 3;
        int col = (idx & 7) << 3;
        int gq = q_base + row;
        float4 tmp = (gq < Sq)
            ? *reinterpret_cast<const float4*>(Q_bh + (int64_t)gq * q_ss + col)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        half2* h2 = reinterpret_cast<half2*>(&tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 sc = __hmul2(h2[j], hscale2);
            sQ[col + j * 2 + 0][row] = __low2half(sc);
            sQ[col + j * 2 + 1][row] = __high2half(sc);
        }
    }

    float m_row[4], l_row[4], o_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) o_acc[r][c] = 0.0f;
    }

    const int r_base = ty * 4, c_base = tx * 8;
    const int num_tiles = (Sk + BC - 1) / BC;
    const half2 hzero = __float2half2_rn(0.0f);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int k_base = tile * BC;

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128;
            int row = idx >> 3;
            int col = (idx & 7) << 3;
            int gk = k_base + row;
            float4 kv, vv;
            if (gk < Sk) {
                kv = *reinterpret_cast<const float4*>(K_bh + (int64_t)gk * k_ss + col);
                vv = *reinterpret_cast<const float4*>(V_bh + (int64_t)gk * v_ss + col);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            *reinterpret_cast<float4*>(&sV[row][col]) = vv;
            const half* kh = reinterpret_cast<const half*>(&kv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sKP[col + j][row] = kh[j];
        }
        __syncthreads();

        half2 acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = hzero;

        #pragma unroll
        for (int d = 0; d < D; ++d) {
            float2 qf = *reinterpret_cast<const float2*>(&sQ[d][r_base]);
            const half* qh = reinterpret_cast<const half*>(&qf);
            float4 kf = *reinterpret_cast<const float4*>(&sKP[d][c_base]);
            const half2* k2 = reinterpret_cast<const half2*>(&kf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 q2 = __half2half2(qh[r]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = hfma2_s(q2, k2[c], acc[r][c]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s_f[8], rmax = -1e30f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 f2 = __half22float2(acc[r][c]);
                float v0 = (k_base + c_base + c * 2 + 0 < Sk) ? f2.x : -1e30f;
                float v1 = (k_base + c_base + c * 2 + 1 < Sk) ? f2.y : -1e30f;
                s_f[c * 2 + 0] = v0;
                s_f[c * 2 + 1] = v1;
                rmax = fmaxf(rmax, fmaxf(v0, v1));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));

            float m_old = m_row[r], m_new = fmaxf(m_old, rmax);
            float alpha = __expf(m_old - m_new);
            m_row[r] = m_new;
            l_row[r] *= alpha;
            #pragma unroll
            for (int c = 0; c < 8; ++c) o_acc[r][c] *= alpha;

            float rsum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float p = (k_base + c_base + c < Sk) ? __expf(s_f[c] - m_new) : 0.0f;
                rsum += p;
                sKP[c_base + c][r_base + r] = __float2half_rn(p);
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            l_row[r] += rsum;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = hzero;

        #pragma unroll
        for (int k = 0; k < BC; ++k) {
            float2 pf = *reinterpret_cast<const float2*>(&sKP[k][r_base]);
            const half* ph = reinterpret_cast<const half*>(&pf);
            float4 vf = *reinterpret_cast<const float4*>(&sV[k][c_base]);
            const half2* v2 = reinterpret_cast<const half2*>(&vf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 p2 = __half2half2(ph[r]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = hfma2_s(p2, v2[c], acc[r][c]);
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 f2 = __half22float2(acc[r][c]);
                o_acc[r][c * 2 + 0] += f2.x;
                o_acc[r][c * 2 + 1] += f2.y;
            }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gq = q_base + r_base + r;
        if (gq < Sq) {
            float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            float4 out_vec;
            half2* oh2 = reinterpret_cast<half2*>(&out_vec);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                oh2[c] = __floats2half2_rn(o_acc[r][c * 2 + 0] * inv_l,
                                           o_acc[r][c * 2 + 1] * inv_l);
            }
            *reinterpret_cast<float4*>(O_bh + (int64_t)gq * o_ss + c_base) = out_vec;
        }
    }
}

// ============================================================================
// 1B. FlashAttention sm_60 __hfma2 for D = 64, BR = 128, BC = 64 (256 threads)
//     1.22x faster on SDXL L1 (B=2, H=10, Sq=3952) due to 2x fewer K/V global loads
// ============================================================================
__global__ __launch_bounds__(256, 1)
void flash_attn_d64_br128_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int B, int H, int Sq, int Sk,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float scale)
{
    constexpr int BR = 128, BC = 64, D = 64, PAD = 8;

    const int q_block = blockIdx.x, bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;
    const int q_base = q_block * BR;

    const half* Q_bh = Q + b * q_sb + h * q_sh;
    const half* K_bh = K + b * k_sb + h * k_sh;
    const half* V_bh = V + b * v_sb + h * v_sh;
    half*       O_bh = O + b * o_sb + h * o_sh;

    __shared__ __align__(16) half sQ[D][BR + PAD];
    __shared__ __align__(16) half sKP[BC][BR + PAD];
    __shared__ __align__(16) half sV[BC][D + PAD];

    const half2 hscale2 = __float2half2_rn(scale);
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 256;
        int row = idx >> 3;
        int col = (idx & 7) << 3;
        int gq = q_base + row;
        float4 tmp = (gq < Sq)
            ? *reinterpret_cast<const float4*>(Q_bh + (int64_t)gq * q_ss + col)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        half2* h2 = reinterpret_cast<half2*>(&tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 sc = __hmul2(h2[j], hscale2);
            sQ[col + j * 2 + 0][row] = __low2half(sc);
            sQ[col + j * 2 + 1][row] = __high2half(sc);
        }
    }

    float m_row[4], l_row[4], o_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_row[r] = -1e30f; l_row[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) o_acc[r][c] = 0.0f;
    }

    const int r_base = ty * 4, c_base = tx * 8;
    const int num_tiles = (Sk + BC - 1) / BC;
    const half2 hzero = __float2half2_rn(0.0f);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int k_base = tile * BC;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256;
            int row = idx >> 3;
            int col = (idx & 7) << 3;
            int gk = k_base + row;
            float4 kv, vv;
            if (gk < Sk) {
                kv = *reinterpret_cast<const float4*>(K_bh + (int64_t)gk * k_ss + col);
                vv = *reinterpret_cast<const float4*>(V_bh + (int64_t)gk * v_ss + col);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            *reinterpret_cast<float4*>(&sV[row][col]) = vv;
            const half* kh = reinterpret_cast<const half*>(&kv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sKP[col + j][row] = kh[j];
        }
        __syncthreads();

        half2 acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = hzero;

        #pragma unroll
        for (int d = 0; d < D; ++d) {
            float2 qf = *reinterpret_cast<const float2*>(&sQ[d][r_base]);
            const half* qh = reinterpret_cast<const half*>(&qf);
            float4 kf = *reinterpret_cast<const float4*>(&sKP[d][c_base]);
            const half2* k2 = reinterpret_cast<const half2*>(&kf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 q2 = __half2half2(qh[r]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = hfma2_s(q2, k2[c], acc[r][c]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s_f[8], rmax = -1e30f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 f2 = __half22float2(acc[r][c]);
                float v0 = (k_base + c_base + c * 2 + 0 < Sk) ? f2.x : -1e30f;
                float v1 = (k_base + c_base + c * 2 + 1 < Sk) ? f2.y : -1e30f;
                s_f[c * 2 + 0] = v0; s_f[c * 2 + 1] = v1;
                rmax = fmaxf(rmax, fmaxf(v0, v1));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));

            float m_old = m_row[r], m_new = fmaxf(m_old, rmax);
            float alpha = __expf(m_old - m_new);
            m_row[r] = m_new;
            l_row[r] *= alpha;
            #pragma unroll
            for (int c = 0; c < 8; ++c) o_acc[r][c] *= alpha;

            float rsum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float p = (k_base + c_base + c < Sk) ? __expf(s_f[c] - m_new) : 0.0f;
                rsum += p;
                sKP[c_base + c][r_base + r] = __float2half_rn(p);
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            l_row[r] += rsum;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = hzero;

        #pragma unroll
        for (int k = 0; k < BC; ++k) {
            float2 pf = *reinterpret_cast<const float2*>(&sKP[k][r_base]);
            const half* ph = reinterpret_cast<const half*>(&pf);
            float4 vf = *reinterpret_cast<const float4*>(&sV[k][c_base]);
            const half2* v2 = reinterpret_cast<const half2*>(&vf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 p2 = __half2half2(ph[r]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = hfma2_s(p2, v2[c], acc[r][c]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 f2 = __half22float2(acc[r][c]);
                o_acc[r][c * 2 + 0] += f2.x;
                o_acc[r][c * 2 + 1] += f2.y;
            }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gq = q_base + r_base + r;
        if (gq < Sq) {
            float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            float4 out_vec; half2* oh2 = reinterpret_cast<half2*>(&out_vec);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                oh2[c] = __floats2half2_rn(o_acc[r][c * 2 + 0] * inv_l, o_acc[r][c * 2 + 1] * inv_l);
            *reinterpret_cast<float4*>(O_bh + (int64_t)gq * o_ss + c_base) = out_vec;
        }
    }
}

// ============================================================================
// 1C. FlashAttention sm_60 __hfma2 for D = 128, BR = 64, BC = 64 (256 threads)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void flash_attn_d128_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int B, int H, int Sq, int Sk,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float scale)
{
    constexpr int BR = 64, BC = 64, D = 128, PAD = 8;

    const int q_block = blockIdx.x, bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int q_base = q_block * BR;

    const half* Q_bh = Q + b * q_sb + h * q_sh;
    const half* K_bh = K + b * k_sb + h * k_sh;
    const half* V_bh = V + b * v_sb + h * v_sh;
    half*       O_bh = O + b * o_sb + h * o_sh;

    __shared__ __align__(16) half sQ[D][BR + PAD];
    __shared__ __align__(16) union {
        half sK[D][BC + PAD];
        struct {
            half sP[BC][BR + PAD];
            half sV[BC][D + PAD];
        } pv;
    } smem;

    const half2 hscale2 = __float2half2_rn(scale);
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 256;
        int row = idx >> 4;
        int col = (idx & 15) << 3;
        int gq = q_base + row;
        float4 tmp = (gq < Sq)
            ? *reinterpret_cast<const float4*>(Q_bh + (int64_t)gq * q_ss + col)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        half2* h2 = reinterpret_cast<half2*>(&tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 sc = __hmul2(h2[j], hscale2);
            sQ[col + j * 2 + 0][row] = __low2half(sc);
            sQ[col + j * 2 + 1][row] = __high2half(sc);
        }
    }

    float m_row[4], l_row[4], o_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_row[r] = -1e30f; l_row[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) o_acc[r][c] = 0.0f;
    }

    const int r_base = ty * 4, k_c_base = tx * 4, d_c_base = tx * 8;
    const int num_tiles = (Sk + BC - 1) / BC;
    const half2 hzero = __float2half2_rn(0.0f);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int k_base = tile * BC;

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 256;
            int row = idx >> 4;
            int col = (idx & 15) << 3;
            int gk = k_base + row;
            float4 kv = (gk < Sk)
                ? *reinterpret_cast<const float4*>(K_bh + (int64_t)gk * k_ss + col)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const half* kh = reinterpret_cast<const half*>(&kv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.sK[col + j][row] = kh[j];
        }
        __syncthreads();

        half2 qk[4][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) { qk[r][0] = hzero; qk[r][1] = hzero; }

        #pragma unroll 4
        for (int d = 0; d < D; ++d) {
            float2 qf = *reinterpret_cast<const float2*>(&sQ[d][r_base]);
            const half* qh = reinterpret_cast<const half*>(&qf);
            float2 kf = *reinterpret_cast<const float2*>(&smem.sK[d][k_c_base]);
            const half2* k2 = reinterpret_cast<const half2*>(&kf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 q2 = __half2half2(qh[r]);
                qk[r][0] = hfma2_s(q2, k2[0], qk[r][0]);
                qk[r][1] = hfma2_s(q2, k2[1], qk[r][1]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s_f[4];
            float2 f0 = __half22float2(qk[r][0]);
            float2 f1 = __half22float2(qk[r][1]);
            s_f[0] = (k_base + k_c_base + 0 < Sk) ? f0.x : -1e30f;
            s_f[1] = (k_base + k_c_base + 1 < Sk) ? f0.y : -1e30f;
            s_f[2] = (k_base + k_c_base + 2 < Sk) ? f1.x : -1e30f;
            s_f[3] = (k_base + k_c_base + 3 < Sk) ? f1.y : -1e30f;

            float rmax = fmaxf(fmaxf(s_f[0], s_f[1]), fmaxf(s_f[2], s_f[3]));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));

            float m_old = m_row[r], m_new = fmaxf(m_old, rmax);
            float alpha = __expf(m_old - m_new);
            m_row[r] = m_new;
            l_row[r] *= alpha;
            #pragma unroll
            for (int c = 0; c < 8; ++c) o_acc[r][c] *= alpha;

            float rsum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p = (k_base + k_c_base + c < Sk) ? __expf(s_f[c] - m_new) : 0.0f;
                rsum += p;
                smem.pv.sP[k_c_base + c][r_base + r] = __float2half_rn(p);
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 8);
            l_row[r] += rsum;
        }

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 256;
            int row = idx >> 4;
            int col = (idx & 15) << 3;
            int gk = k_base + row;
            float4 vv = (gk < Sk)
                ? *reinterpret_cast<const float4*>(V_bh + (int64_t)gk * v_ss + col)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&smem.pv.sV[row][col]) = vv;
        }
        __syncthreads();

        half2 pv[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) pv[r][c] = hzero;

        #pragma unroll 4
        for (int k = 0; k < BC; ++k) {
            float2 pf = *reinterpret_cast<const float2*>(&smem.pv.sP[k][r_base]);
            const half* ph = reinterpret_cast<const half*>(&pf);
            float4 vf = *reinterpret_cast<const float4*>(&smem.pv.sV[k][d_c_base]);
            const half2* v2 = reinterpret_cast<const half2*>(&vf);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                half2 p2 = __half2half2(ph[r]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) pv[r][c] = hfma2_s(p2, v2[c], pv[r][c]);
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 f2 = __half22float2(pv[r][c]);
                o_acc[r][c * 2 + 0] += f2.x;
                o_acc[r][c * 2 + 1] += f2.y;
            }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gq = q_base + r_base + r;
        if (gq < Sq) {
            float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            float4 out_vec; half2* oh2 = reinterpret_cast<half2*>(&out_vec);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                oh2[c] = __floats2half2_rn(o_acc[r][c * 2 + 0] * inv_l, o_acc[r][c * 2 + 1] * inv_l);
            *reinterpret_cast<float4*>(O_bh + (int64_t)gq * o_ss + d_c_base) = out_vec;
        }
    }
}

// ============================================================================
// 2. Vectorized 128-bit FP16 row-bias add: Y[M, N] += bias[N]
// ============================================================================
__global__ void add_bias_fp16_vec8_kernel(
    half* __restrict__ Y, const half* __restrict__ bias, int M, int N)
{
    const int n8 = N >> 3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * n8;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    float4* Y4 = reinterpret_cast<float4*>(Y);
    const float4* B4 = reinterpret_cast<const float4*>(bias);

    for (; idx < total; idx += stride) {
        int col = (int)(idx % n8);
        float4 yv = Y4[idx];
        float4 bv = __ldg(B4 + col);
        half2* yh = reinterpret_cast<half2*>(&yv);
        const half2* bh = reinterpret_cast<const half2*>(&bv);
        yh[0] = hadd2_s(yh[0], bh[0]);
        yh[1] = hadd2_s(yh[1], bh[1]);
        yh[2] = hadd2_s(yh[2], bh[2]);
        yh[3] = hadd2_s(yh[3], bh[3]);
        Y4[idx] = yv;
    }
}

// ============================================================================
// 3. Fused Bias + Split + Exact GELU + Mul (FP32 internal precision)
// ============================================================================
__global__ void fused_geglu_fp16_vec8_kernel(
    const half* __restrict__ X, const half* __restrict__ bias, half* __restrict__ O, int M, int D)
{
    const int d8 = D >> 3;
    const int two_d8 = d8 << 1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * d8;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    const float4* X4 = reinterpret_cast<const float4*>(X);
    const float4* B4 = reinterpret_cast<const float4*>(bias);
    float4* O4 = reinterpret_cast<float4*>(O);

    for (; idx < total; idx += stride) {
        int m = (int)(idx / d8);
        int c = (int)(idx - (int64_t)m * d8);
        int64_t base = (int64_t)m * two_d8 + c;

        float4 xv = X4[base];
        float4 gv = X4[base + d8];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* gh = reinterpret_cast<const half2*>(&gv);

        float4 bx, bg;
        const half2* bxh = nullptr;
        const half2* bgh = nullptr;
        if (B4 != nullptr) {
            bx = __ldg(B4 + c);
            bg = __ldg(B4 + c + d8);
            bxh = reinterpret_cast<const half2*>(&bx);
            bgh = reinterpret_cast<const half2*>(&bg);
        }

        float4 ov;
        half2* oh = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 gf = __half22float2(gh[j]);
            if (bxh != nullptr) {
                float2 bxf = __half22float2(bxh[j]);
                float2 bgf = __half22float2(bgh[j]);
                xf.x += bxf.x; xf.y += bxf.y;
                gf.x += bgf.x; gf.y += bgf.y;
            }
            oh[j] = __floats2half2_rn(xf.x * exact_gelu(gf.x),
                                       xf.y * exact_gelu(gf.y));
        }
        O4[idx] = ov;
    }
}

// ============================================================================
// 4. Vectorized 128-bit FP16 LayerNorm (FP32 stats)
// ============================================================================
__global__ void layernorm_fp16_vec8_kernel(
    const half* __restrict__ X, const half* __restrict__ W, const half* __restrict__ B,
    half* __restrict__ O, int M, int N, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int n8 = N >> 3;

    const float4* X4 = reinterpret_cast<const float4*>(X + (int64_t)row * N);
    const float4* W4 = reinterpret_cast<const float4*>(W);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4*       O4 = reinterpret_cast<float4*>(O + (int64_t)row * N);

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        float4 v = X4[i];
        const half2* h = reinterpret_cast<const half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum += f.x + f.y;
            sum2 += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum  += __shfl_xor_sync(0xffffffffu, sum, off);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    }
    __shared__ float s_sum[8], s_sum2[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_sum[warp] = sum; s_sum2[warp] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.f, ts2 = 0.f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) { ts += s_sum[w]; ts2 += s_sum2[w]; }
        float mean = ts / (float)N;
        float var = fmaxf(0.0f, ts2 / (float)N - mean * mean);
        s_sum[0] = mean;
        s_sum2[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0], inv_std = s_sum2[0];

    for (int i = tid; i < n8; i += blockDim.x) {
        float4 xv = X4[i];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float4 wv = W4 ? __ldg(W4 + i) : make_float4(0,0,0,0);
        float4 bv = B4 ? __ldg(B4 + i) : make_float4(0,0,0,0);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* bh = reinterpret_cast<const half2*>(&bv);
        float4 ov; half2* oh = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float y0 = (xf.x - mean) * inv_std;
            float y1 = (xf.y - mean) * inv_std;
            if (W4) { float2 wf = __half22float2(wh[j]); y0 *= wf.x; y1 *= wf.y; }
            if (B4) { float2 bf = __half22float2(bh[j]); y0 += bf.x; y1 += bf.y; }
            oh[j] = __floats2half2_rn(y0, y1);
        }
        O4[i] = ov;
    }
}

// ============================================================================
// 5. Fused GroupNorm (+ optional SiLU) FP16 with float4 / float2 / half2 paths
// ============================================================================
__global__ void groupnorm_silu_fp16_kernel(
    const half* __restrict__ X, const half* __restrict__ W, const half* __restrict__ B_bias,
    half* __restrict__ O, int N, int C, int HW, int G, float eps, int do_silu)
{
    const int bg = blockIdx.x;
    const int b = bg / G;
    const int g = bg % G;
    const int Cg = C / G;
    const int c0 = g * Cg;
    const int tid = threadIdx.x;
    const int64_t group_elems = (int64_t)Cg * HW;

    const half* X_bg = X + ((int64_t)b * C + c0) * HW;
    half*       O_bg = O + ((int64_t)b * C + c0) * HW;

    const bool align16 = ((HW & 7) == 0) && ((((uintptr_t)X_bg) & 15) == 0) && ((((uintptr_t)O_bg) & 15) == 0);
    const bool align8  = ((HW & 3) == 0) && ((((uintptr_t)X_bg) & 7) == 0)  && ((((uintptr_t)O_bg) & 7) == 0);
    const bool align4  = ((HW & 1) == 0) && ((((uintptr_t)X_bg) & 3) == 0)  && ((((uintptr_t)O_bg) & 3) == 0);

    float sum = 0.0f, sum2 = 0.0f;
    if (align16) {
        const float4* X4 = reinterpret_cast<const float4*>(X_bg);
        int64_t total8 = group_elems >> 3;
        for (int64_t i = tid; i < total8; i += blockDim.x) {
            float4 v = X4[i];
            const half2* h = reinterpret_cast<const half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h[j]);
                sum += f.x + f.y;
                sum2 += f.x * f.x + f.y * f.y;
            }
        }
    } else if (align8) {
        const float2* X2 = reinterpret_cast<const float2*>(X_bg);
        int64_t total4 = group_elems >> 2;
        for (int64_t i = tid; i < total4; i += blockDim.x) {
            float2 v = X2[i];
            const half2* h = reinterpret_cast<const half2*>(&v);
            float2 f0 = __half22float2(h[0]);
            float2 f1 = __half22float2(h[1]);
            sum  += f0.x + f0.y + f1.x + f1.y;
            sum2 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    } else if (align4) {
        const half2* Xh = reinterpret_cast<const half2*>(X_bg);
        int64_t total2 = group_elems >> 1;
        for (int64_t i = tid; i < total2; i += blockDim.x) {
            float2 f = __half22float2(Xh[i]);
            sum += f.x + f.y;
            sum2 += f.x * f.x + f.y * f.y;
        }
    } else {
        for (int64_t i = tid; i < group_elems; i += blockDim.x) {
            float f = __half2float(X_bg[i]);
            sum += f;
            sum2 += f * f;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum  += __shfl_xor_sync(0xffffffffu, sum, off);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    }
    __shared__ float s_sum[8], s_sum2[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_sum[warp] = sum; s_sum2[warp] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.f, ts2 = 0.f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) { ts += s_sum[w]; ts2 += s_sum2[w]; }
        float mean = ts / (float)group_elems;
        float var = fmaxf(0.0f, ts2 / (float)group_elems - mean * mean);
        s_sum[0] = mean;
        s_sum2[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0], inv_std = s_sum2[0];

    for (int lc = 0; lc < Cg; ++lc) {
        float w_val = W ? __half2float(__ldg(W + c0 + lc)) : 1.0f;
        float b_val = B_bias ? __half2float(__ldg(B_bias + c0 + lc)) : 0.0f;
        float a = w_val * inv_std;
        float shift = b_val - mean * a;
        const half* xc = X_bg + (int64_t)lc * HW;
        half*       oc = O_bg + (int64_t)lc * HW;

        if (align16) {
            const float4* X4 = reinterpret_cast<const float4*>(xc);
            float4*       O4 = reinterpret_cast<float4*>(oc);
            int hw8 = HW >> 3;
            for (int i = tid; i < hw8; i += blockDim.x) {
                float4 xv = X4[i];
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float4 ov; half2* oh = reinterpret_cast<half2*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float y0 = xf.x * a + shift;
                    float y1 = xf.y * a + shift;
                    if (do_silu) {
                        y0 = y0 / (1.0f + __expf(-y0));
                        y1 = y1 / (1.0f + __expf(-y1));
                    }
                    oh[j] = __floats2half2_rn(y0, y1);
                }
                O4[i] = ov;
            }
        } else if (align8) {
            const float2* X2 = reinterpret_cast<const float2*>(xc);
            float2*       O2 = reinterpret_cast<float2*>(oc);
            int hw4 = HW >> 2;
            for (int i = tid; i < hw4; i += blockDim.x) {
                float2 xv = X2[i];
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 ov; half2* oh = reinterpret_cast<half2*>(&ov);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float2 xf = __half22float2(xh[j]);
                    float y0 = xf.x * a + shift;
                    float y1 = xf.y * a + shift;
                    if (do_silu) {
                        y0 = y0 / (1.0f + __expf(-y0));
                        y1 = y1 / (1.0f + __expf(-y1));
                    }
                    oh[j] = __floats2half2_rn(y0, y1);
                }
                O2[i] = ov;
            }
        } else if (align4) {
            const half2* Xh = reinterpret_cast<const half2*>(xc);
            half2*       Oh = reinterpret_cast<half2*>(oc);
            int hw2 = HW >> 1;
            for (int i = tid; i < hw2; i += blockDim.x) {
                float2 xf = __half22float2(Xh[i]);
                float y0 = xf.x * a + shift;
                float y1 = xf.y * a + shift;
                if (do_silu) {
                    y0 = y0 / (1.0f + __expf(-y0));
                    y1 = y1 / (1.0f + __expf(-y1));
                }
                Oh[i] = __floats2half2_rn(y0, y1);
            }
        } else {
            for (int i = tid; i < HW; i += blockDim.x) {
                float y = __half2float(xc[i]) * a + shift;
                if (do_silu) y = y / (1.0f + __expf(-y));
                oc[i] = __float2half_rn(y);
            }
        }
    }
}

// ============================================================================
// C-ABI entrypoints
// ============================================================================
EXPORT int p100_flash_attn_fp16(
    const void* Q, const void* K, const void* V, void* O,
    int B, int H, int Sq, int Sk, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    float scale, void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (D == 64) {
        if (Sq >= 3072 && Sq <= 6144 && (B * H) <= 24) {
            dim3 grid((Sq + 127) / 128, B * H, 1);
            flash_attn_d64_br128_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const half*>(Q), reinterpret_cast<const half*>(K),
                reinterpret_cast<const half*>(V), reinterpret_cast<half*>(O),
                B, H, Sq, Sk, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss,
                v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, scale);
        } else {
            dim3 grid((Sq + 63) / 64, B * H, 1);
            flash_attn_d64_br64_kernel<<<grid, 128, 0, stream>>>(
                reinterpret_cast<const half*>(Q), reinterpret_cast<const half*>(K),
                reinterpret_cast<const half*>(V), reinterpret_cast<half*>(O),
                B, H, Sq, Sk, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss,
                v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, scale);
        }
    } else if (D == 128) {
        dim3 grid((Sq + 63) / 64, B * H, 1);
        flash_attn_d128_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const half*>(Q), reinterpret_cast<const half*>(K),
            reinterpret_cast<const half*>(V), reinterpret_cast<half*>(O),
            B, H, Sq, Sk, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss,
            v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, scale);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

EXPORT int p100_add_bias_fp16(void* Y, const void* bias, int M, int N, void* stream_ptr)
{
    if ((N & 7) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t total = (int64_t)M * (N >> 3);
    int blocks = (int)min((total + 255) / 256, (int64_t)4096);
    if (blocks <= 0) return 0;
    add_bias_fp16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<half*>(Y), reinterpret_cast<const half*>(bias), M, N);
    return (int)cudaGetLastError();
}

EXPORT int p100_fused_geglu_fp16(
    const void* X, const void* bias, void* O, int M, int D, void* stream_ptr)
{
    if ((D & 7) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t total = (int64_t)M * (D >> 3);
    int blocks = (int)min((total + 255) / 256, (int64_t)4096);
    if (blocks <= 0) return 0;
    fused_geglu_fp16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const half*>(X), reinterpret_cast<const half*>(bias),
        reinterpret_cast<half*>(O), M, D);
    return (int)cudaGetLastError();
}

EXPORT int p100_layernorm_fp16(
    const void* X, const void* W, const void* B, void* O, int M, int N, float eps, void* stream_ptr)
{
    if ((N & 7) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (N >= 1024) ? 256 : 128;
    layernorm_fp16_vec8_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const half*>(X), reinterpret_cast<const half*>(W),
        reinterpret_cast<const half*>(B), reinterpret_cast<half*>(O), M, N, eps);
    return (int)cudaGetLastError();
}

EXPORT int p100_groupnorm_silu_fp16(
    const void* X, const void* W, const void* B, void* O,
    int N, int C, int HW, int G, float eps, int do_silu, void* stream_ptr)
{
    if (C % G != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    groupnorm_silu_fp16_kernel<<<N * G, 256, 0, stream>>>(
        reinterpret_cast<const half*>(X), reinterpret_cast<const half*>(W),
        reinterpret_cast<const half*>(B), reinterpret_cast<half*>(O),
        N, C, HW, G, eps, do_silu);
    return (int)cudaGetLastError();
}

// ============================================================================
// 6. Radix-4 Fast Regular Hadamard INT8-ConvRot Dequantizer (group_size = 256)
//    Deadlock-free for arbitrary N: all threads execute barriers; loads/stores
//    are predicated on g_idx < total_groups.
// ============================================================================
__device__ __forceinline__ void h4_butterfly(float& a, float& b, float& c, float& d) {
    float s = a + b + c + d;
    float y0 = s - 2.0f * d;
    float y1 = s - 2.0f * c;
    float y2 = s - 2.0f * b;
    float y3 = s - 2.0f * a;
    a = y0; b = y1; c = y2; d = y3;
}

template <bool OUT_FP16>
__global__ void dequant_int8_convrot_fht256_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ scale,
    void* __restrict__ Out,
    int N, int K, int per_channel_scale)
{
    constexpr int GROUPS_PER_BLOCK = 4;
    const int groups_per_row = K >> 8;
    const int total_groups = N * groups_per_row;

    const int local_g = threadIdx.x >> 6; // 0..3
    const int lane    = threadIdx.x & 63; // 0..63
    const int g_idx   = blockIdx.x * GROUPS_PER_BLOCK + local_g;
    const bool active = (g_idx < total_groups);

    __shared__ float smem[GROUPS_PER_BLOCK][256];
    float* s = smem[local_g];

    const int64_t base_elem = (int64_t)g_idx * 256;
    if (active) {
        const int row = g_idx / groups_per_row;
        const float sc = (per_channel_scale ? __ldg(scale + row) : __ldg(scale)) * 0.0625f;
        const int32_t packed = *reinterpret_cast<const int32_t*>(Q + base_elem + lane * 4);
        float a = (float)(int8_t)(packed & 0xFF) * sc;
        float b = (float)(int8_t)((packed >> 8) & 0xFF) * sc;
        float c = (float)(int8_t)((packed >> 16) & 0xFF) * sc;
        float d = (float)(int8_t)((packed >> 24) & 0xFF) * sc;
        h4_butterfly(a, b, c, d);
        s[lane * 4 + 0] = a;
        s[lane * 4 + 1] = b;
        s[lane * 4 + 2] = c;
        s[lane * 4 + 3] = d;
    } else {
        s[lane * 4 + 0] = 0.0f;
        s[lane * 4 + 1] = 0.0f;
        s[lane * 4 + 2] = 0.0f;
        s[lane * 4 + 3] = 0.0f;
    }
    __syncthreads();

    {
        int blk = lane >> 2, off = lane & 3, idx = blk * 16 + off;
        float v0 = s[idx], v1 = s[idx + 4], v2 = s[idx + 8], v3 = s[idx + 12];
        h4_butterfly(v0, v1, v2, v3);
        s[idx] = v0; s[idx + 4] = v1; s[idx + 8] = v2; s[idx + 12] = v3;
    }
    __syncthreads();

    {
        int blk = lane >> 4, off = lane & 15, idx = blk * 64 + off;
        float v0 = s[idx], v1 = s[idx + 16], v2 = s[idx + 32], v3 = s[idx + 48];
        h4_butterfly(v0, v1, v2, v3);
        s[idx] = v0; s[idx + 16] = v1; s[idx + 32] = v2; s[idx + 48] = v3;
    }
    __syncthreads();

    {
        float v0 = s[lane], v1 = s[lane + 64], v2 = s[lane + 128], v3 = s[lane + 192];
        h4_butterfly(v0, v1, v2, v3);
        s[lane] = v0; s[lane + 64] = v1; s[lane + 128] = v2; s[lane + 192] = v3;
    }
    __syncthreads();

    if (active) {
        int off4 = lane * 4;
        if constexpr (OUT_FP16) {
            half* out16 = reinterpret_cast<half*>(Out) + base_elem + off4;
            float2 pack;
            half2* h2 = reinterpret_cast<half2*>(&pack);
            h2[0] = __floats2half2_rn(s[off4 + 0], s[off4 + 1]);
            h2[1] = __floats2half2_rn(s[off4 + 2], s[off4 + 3]);
            *reinterpret_cast<float2*>(out16) = pack;
        } else {
            float* out32 = reinterpret_cast<float*>(Out) + base_elem + off4;
            *reinterpret_cast<float4*>(out32) = make_float4(s[off4 + 0], s[off4 + 1], s[off4 + 2], s[off4 + 3]);
        }
    }
}

// ============================================================================
// 7. Vectorized 128-bit FP16 RMSNorm (warp-per-row for D<=512, block-per-row for N>512)
// ============================================================================
__global__ void rmsnorm_fp16_small_kernel(
    const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ O,
    int M, int N, float eps)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= M) return;
    const int lane = threadIdx.x & 31;
    const int n8 = N >> 3;

    const float4* X4 = reinterpret_cast<const float4*>(X + (int64_t)warp_id * N);
    const float4* W4 = reinterpret_cast<const float4*>(W);
    float4*       O4 = reinterpret_cast<float4*>(O + (int64_t)warp_id * N);

    float sum2 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        float4 v = X4[i];
        const half2* h = reinterpret_cast<const half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum2 += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    float inv_rms = rsqrtf(sum2 / (float)N + eps);

    for (int i = lane; i < n8; i += 32) {
        float4 xv = X4[i];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float4 wv = W4 ? __ldg(W4 + i) : make_float4(0, 0, 0, 0);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float4 ov; half2* oh = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float y0 = xf.x * inv_rms, y1 = xf.y * inv_rms;
            if (W4) { float2 wf = __half22float2(wh[j]); y0 *= wf.x; y1 *= wf.y; }
            oh[j] = __floats2half2_rn(y0, y1);
        }
        O4[i] = ov;
    }
}

__global__ void rmsnorm_fp16_large_kernel(
    const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ O,
    int M, int N, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int n8 = N >> 3;

    const float4* X4 = reinterpret_cast<const float4*>(X + (int64_t)row * N);
    const float4* W4 = reinterpret_cast<const float4*>(W);
    float4*       O4 = reinterpret_cast<float4*>(O + (int64_t)row * N);

    float sum2 = 0.0f;
    for (int i = tid; i < n8; i += blockDim.x) {
        float4 v = X4[i];
        const half2* h = reinterpret_cast<const half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum2 += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    __shared__ float s_sum2[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) s_sum2[warp] = sum2;
    __syncthreads();
    if (tid == 0) {
        float ts2 = 0.f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) ts2 += s_sum2[w];
        s_sum2[0] = rsqrtf(ts2 / (float)N + eps);
    }
    __syncthreads();
    float inv_rms = s_sum2[0];

    for (int i = tid; i < n8; i += blockDim.x) {
        float4 xv = X4[i];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float4 wv = W4 ? __ldg(W4 + i) : make_float4(0, 0, 0, 0);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float4 ov; half2* oh = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float y0 = xf.x * inv_rms, y1 = xf.y * inv_rms;
            if (W4) { float2 wf = __half22float2(wh[j]); y0 *= wf.x; y1 *= wf.y; }
            oh[j] = __floats2half2_rn(y0, y1);
        }
        O4[i] = ov;
    }
}

// ============================================================================
// 8. Fused MOSS-Image SiTU activation (FP16 & FP32)
// ============================================================================
__device__ __forceinline__ float situ_scalar(float h, float g) {
    float sig = 1.0f / (1.0f + __expf(-g));
    return (4.0f * tanhf(g * 0.25f) * sig) * (25.0f * tanhf(h * 0.04f));
}

__global__ void fused_situ_fp16_vec8_kernel(const half* __restrict__ X, half* __restrict__ O, int M, int D) {
    const int d8 = D >> 3;
    const int two_d8 = d8 << 1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * d8;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    const float4* X4 = reinterpret_cast<const float4*>(X);
    float4* O4 = reinterpret_cast<float4*>(O);
    for (; idx < total; idx += stride) {
        int m = (int)(idx / d8);
        int c = (int)(idx - (int64_t)m * d8);
        int64_t base = (int64_t)m * two_d8 + c;
        float4 hv = X4[base], gv = X4[base + d8];
        const half2* hh = reinterpret_cast<const half2*>(&hv);
        const half2* gh = reinterpret_cast<const half2*>(&gv);
        float4 ov; half2* oh = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __half22float2(hh[j]), gf = __half22float2(gh[j]);
            oh[j] = __floats2half2_rn(situ_scalar(hf.x, gf.x), situ_scalar(hf.y, gf.y));
        }
        O4[idx] = ov;
    }
}

__global__ void fused_situ_fp32_vec4_kernel(const float* __restrict__ X, float* __restrict__ O, int M, int D) {
    const int d4 = D >> 2;
    const int two_d4 = d4 << 1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * d4;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    const float4* X4 = reinterpret_cast<const float4*>(X);
    float4* O4 = reinterpret_cast<float4*>(O);
    for (; idx < total; idx += stride) {
        int m = (int)(idx / d4);
        int c = (int)(idx - (int64_t)m * d4);
        int64_t base = (int64_t)m * two_d4 + c;
        float4 hv = X4[base], gv = X4[base + d4];
        O4[idx] = make_float4(
            situ_scalar(hv.x, gv.x), situ_scalar(hv.y, gv.y),
            situ_scalar(hv.z, gv.z), situ_scalar(hv.w, gv.w));
    }
}

EXPORT int p100_dequant_int8_convrot_fht256(
    const void* Q, const void* scale, void* Out,
    int N, int K, int per_channel_scale, int out_is_fp16, void* stream_ptr)
{
    if ((K & 255) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_groups = N * (K >> 8);
    int blocks = (total_groups + 3) >> 2;
    if (blocks <= 0) return 0;
    if (out_is_fp16) {
        dequant_int8_convrot_fht256_kernel<true><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(Q), reinterpret_cast<const float*>(scale), Out, N, K, per_channel_scale);
    } else {
        dequant_int8_convrot_fht256_kernel<false><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(Q), reinterpret_cast<const float*>(scale), Out, N, K, per_channel_scale);
    }
    return (int)cudaGetLastError();
}

EXPORT int p100_rmsnorm_fp16(const void* X, const void* W, void* O, int M, int N, float eps, void* stream_ptr) {
    if ((N & 7) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (N <= 512) {
        int blocks = (M + 7) >> 3;
        if (blocks <= 0) return 0;
        rmsnorm_fp16_small_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const half*>(X), reinterpret_cast<const half*>(W),
            reinterpret_cast<half*>(O), M, N, eps);
    } else {
        int threads = (N >= 1024) ? 256 : 128;
        rmsnorm_fp16_large_kernel<<<M, threads, 0, stream>>>(
            reinterpret_cast<const half*>(X), reinterpret_cast<const half*>(W),
            reinterpret_cast<half*>(O), M, N, eps);
    }
    return (int)cudaGetLastError();
}

EXPORT int p100_fused_situ(const void* X, void* O, int M, int D, int is_fp16, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_fp16) {
        if ((D & 7) != 0) return -1;
        int64_t total = (int64_t)M * (D >> 3);
        int blocks = (int)min((total + 255) / 256, (int64_t)4096);
        if (blocks <= 0) return 0;
        fused_situ_fp16_vec8_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const half*>(X), reinterpret_cast<half*>(O), M, D);
    } else {
        if ((D & 3) != 0) return -1;
        int64_t total = (int64_t)M * (D >> 2);
        int blocks = (int)min((total + 255) / 256, (int64_t)4096);
        if (blocks <= 0) return 0;
        fused_situ_fp32_vec4_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), reinterpret_cast<float*>(O), M, D);
    }
    return (int)cudaGetLastError();
}
