// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused MLP-to-next-Attention EXL3 transition megakernel for Muse-Glimmer
// (H = 6656 = 52 * 128). Combines:
//   1. post_had128(down_raw) * svh_down -> BF16 rounding (optional; skipped when down_raw == nullptr)
//   2. centered post_ffn_norm: (1 + w_post_ffn), eps = eps_post -> residual += normed (optional)
//   3. centered next input_layernorm: (1 + w_next_in), eps = eps_pre (optional; skipped when q_in == nullptr)
//   4. quad pre_had128: (x_in * suh_{q,k,v,g}) -> FP16 {q_in, k_in, v_in, g_in}
//
// One CTA (512 threads = 16 warps) processes one token row with dynamic shared
// memory sized to H * sizeof(__nv_bfloat16) (13,312 B at H = 6656).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg_dn_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ void mg_dn_fwht128_warp(float v[4]) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (lane & mask) ? (other - v[i]) : (v[i] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
    }
}

__device__ __forceinline__ void mg_dn_pre_had128_store(
    const float xn[4],
    const half* __restrict__ suh,
    half* __restrict__ out,
    int col,
    size_t off)
{
    const uint2 s = *reinterpret_cast<const uint2*>(suh + col);
    const half* sh = reinterpret_cast<const half*>(&s);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = xn[i] * __half2float(sh[i]);
    }
    mg_dn_fwht128_warp(v);
    half h[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i] = __float2half(v[i]);
    }
    *reinterpret_cast<uint2*>(out + off) = *reinterpret_cast<const uint2*>(h);
}

extern "C" __global__ __launch_bounds__(512, 2)
void exl3_down_sandwich_qkvg_pre_had128_megakernel(
    const half* __restrict__ down_raw,            // nullable (layer 0 entry)
    const half* __restrict__ svh_down,            // nullable when down_raw == nullptr
    const __nv_bfloat16* __restrict__ w_post_ffn, // nullable when down_raw == nullptr
    __nv_bfloat16* __restrict__ residual,         // [M, H] in/out
    const __nv_bfloat16* __restrict__ w_next_in,  // nullable (final layer exit)
    const half* __restrict__ suh_q,
    const half* __restrict__ suh_k,
    const half* __restrict__ suh_v,
    const half* __restrict__ suh_g,
    half* __restrict__ q_in,                      // nullable (final layer exit)
    half* __restrict__ k_in,
    half* __restrict__ v_in,
    half* __restrict__ g_in,
    int M, int H,
    float eps_post, float eps_pre)
{
    const int m = blockIdx.x;
    if (m >= M || H <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblks = (H + 127) >> 7;
    const size_t row_off = static_cast<size_t>(m) * H;

    extern __shared__ __nv_bfloat16 sm_buf[];
    __shared__ float sm_red[16];

    float ss2 = 0.0f;
    if (down_raw != nullptr) {
        // Pass 1: post_had128(down_raw) * svh_down -> sm_buf + sum-of-squares (eps_post).
        float ss1 = 0.0f;
        for (int blk = warp; blk < nblks; blk += 16) {
            const int blk_start = blk << 7;
            if (blk_start + 128 <= H && (row_off & 3) == 0) {
                const int col = blk_start + (lane << 2);
                const size_t off = row_off + col;
                const uint2 r = *reinterpret_cast<const uint2*>(down_raw + off);
                const uint2 s = *reinterpret_cast<const uint2*>(svh_down + col);
                const half* rh = reinterpret_cast<const half*>(&r);
                const half* sh = reinterpret_cast<const half*>(&s);
                float v[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __half2float(rh[i]);
                mg_dn_fwht128_warp(v);
                __nv_bfloat16 ob[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float bf = __bfloat162float(__float2bfloat16(v[i] * __half2float(sh[i])));
                    ob[i] = __float2bfloat16(bf);
                    ss1 += bf * bf;
                }
                *reinterpret_cast<uint2*>(sm_buf + col) = *reinterpret_cast<const uint2*>(ob);
            } else {
                for (int k = lane; k < 128; k += 32) {
                    const int col = blk_start + k;
                    if (col < H) {
                        const float bf = __bfloat162float(__float2bfloat16(
                            __half2float(down_raw[row_off + col]) * __half2float(svh_down[col])));
                        sm_buf[col] = __float2bfloat16(bf);
                        ss1 += bf * bf;
                    }
                }
            }
        }
        ss1 = mg_dn_warp_sum(ss1);
        if (lane == 0) sm_red[warp] = ss1;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 16) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int k = 8; k > 0; k >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, k);
            }
            if (lane == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps_post);
        }
        __syncthreads();
        const float inv1 = sm_red[0];

        // Pass 2: residual += post_ffn_norm(sm_buf) -> DRAM + sm_buf, sum-of-squares (eps_pre).
        for (int blk = warp; blk < nblks; blk += 16) {
            const int blk_start = blk << 7;
            if (blk_start + 128 <= H && (row_off & 3) == 0) {
                const int col = blk_start + (lane << 2);
                const size_t off = row_off + col;
                const uint2 or_ = *reinterpret_cast<const uint2*>(sm_buf + col);
                const uint2 wr = *reinterpret_cast<const uint2*>(w_post_ffn + col);
                const uint2 rr = *reinterpret_cast<const uint2*>(residual + off);
                const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&or_);
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
                __nv_bfloat16 nres[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float normed = __bfloat162float(__float2bfloat16(
                        __bfloat162float(ob[i]) * inv1 * (1.0f + __bfloat162float(wb[i]))));
                    const float rv = __bfloat162float(__float2bfloat16(__bfloat162float(rb[i]) + normed));
                    nres[i] = __float2bfloat16(rv);
                    ss2 += rv * rv;
                }
                *reinterpret_cast<uint2*>(residual + off) = *reinterpret_cast<const uint2*>(nres);
                if (q_in != nullptr) {
                    *reinterpret_cast<uint2*>(sm_buf + col) = *reinterpret_cast<const uint2*>(nres);
                }
            } else {
                for (int k = lane; k < 128; k += 32) {
                    const int col = blk_start + k;
                    if (col < H) {
                        const float normed = __bfloat162float(__float2bfloat16(
                            __bfloat162float(sm_buf[col]) * inv1 *
                            (1.0f + __bfloat162float(w_post_ffn[col]))));
                        const float rv = __bfloat162float(__float2bfloat16(
                            __bfloat162float(residual[row_off + col]) + normed));
                        residual[row_off + col] = __float2bfloat16(rv);
                        if (q_in != nullptr) sm_buf[col] = __float2bfloat16(rv);
                        ss2 += rv * rv;
                    }
                }
            }
        }
        if (q_in == nullptr) return;
    } else {
        if (q_in == nullptr) return;
        // Layer-0 entry: load residual into sm_buf and accumulate sum-of-squares (eps_pre).
        for (int blk = warp; blk < nblks; blk += 16) {
            const int blk_start = blk << 7;
            if (blk_start + 128 <= H && (row_off & 3) == 0) {
                const int col = blk_start + (lane << 2);
                const uint2 rr = *reinterpret_cast<const uint2*>(residual + row_off + col);
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float rv = __bfloat162float(rb[i]);
                    ss2 += rv * rv;
                }
                *reinterpret_cast<uint2*>(sm_buf + col) = rr;
            } else {
                for (int k = lane; k < 128; k += 32) {
                    const int col = blk_start + k;
                    if (col < H) {
                        const __nv_bfloat16 r = residual[row_off + col];
                        const float rv = __bfloat162float(r);
                        sm_buf[col] = r;
                        ss2 += rv * rv;
                    }
                }
            }
        }
    }

    ss2 = mg_dn_warp_sum(ss2);
    if (lane == 0) sm_red[warp] = ss2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? sm_red[lane] : 0.0f;
        #pragma unroll
        for (int k = 8; k > 0; k >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, k);
        }
        if (lane == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps_pre);
    }
    __syncthreads();
    const float inv2 = sm_red[0];

    // Pass 3: next input_layernorm(sm_buf) -> quad pre_had128 (suh_q, suh_k, suh_v, suh_g).
    for (int blk = warp; blk < nblks; blk += 16) {
        const int blk_start = blk << 7;
        if (blk_start + 128 <= H && (row_off & 3) == 0) {
            const int col = blk_start + (lane << 2);
            const size_t off = row_off + col;
            const uint2 rr = *reinterpret_cast<const uint2*>(sm_buf + col);
            const uint2 wr = *reinterpret_cast<const uint2*>(w_next_in + col);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
            float xn[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xn[i] = __bfloat162float(__float2bfloat16(
                    __bfloat162float(rb[i]) * inv2 * (1.0f + __bfloat162float(wb[i]))));
            }
            mg_dn_pre_had128_store(xn, suh_q, q_in, col, off);
            mg_dn_pre_had128_store(xn, suh_k, k_in, col, off);
            mg_dn_pre_had128_store(xn, suh_v, v_in, col, off);
            mg_dn_pre_had128_store(xn, suh_g, g_in, col, off);
        } else {
            for (int k = lane; k < 128; k += 32) {
                const int col = blk_start + k;
                if (col < H) {
                    const float xn = __bfloat162float(__float2bfloat16(
                        __bfloat162float(sm_buf[col]) * inv2 *
                        (1.0f + __bfloat162float(w_next_in[col]))));
                    q_in[row_off + col] = __float2half(xn * __half2float(suh_q[col]));
                    k_in[row_off + col] = __float2half(xn * __half2float(suh_k[col]));
                    v_in[row_off + col] = __float2half(xn * __half2float(suh_v[col]));
                    g_in[row_off + col] = __float2half(xn * __half2float(suh_g[col]));
                }
            }
        }
    }
}

__device__ __forceinline__ void mg_dn_pre_had128_store_vec(
    const float xn[4],
    const half* __restrict__ suh,
    half* __restrict__ out,
    int col,
    size_t off)
{
    const uint2 s = *reinterpret_cast<const uint2*>(suh + col);
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&s.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&s.y));
    float v[4] = {xn[0] * f01.x, xn[1] * f01.y, xn[2] * f23.x, xn[3] * f23.y};
    mg_dn_fwht128_warp(v);
    const half2 h01 = __floats2half2_rn(v[0], v[1]);
    const half2 h23 = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out + off) = u;
}

// Register-resident 26-warp (832-thread) specialization for H = 6656 = 52 * 128
// when M <= 128 (one CTA per SM). Each warp holds 2 exact 128-element blocks in
// registers, eliminating the 13 KB shared-memory round-trip and balancing the
// block loop to 2 iterations with zero idle warps.
extern "C" __global__ __launch_bounds__(832, 1)
void exl3_down_sandwich_qkvg_reg26(
    const half* __restrict__ down_raw,
    const half* __restrict__ svh_down,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_next_in,
    const half* __restrict__ suh_q,
    const half* __restrict__ suh_k,
    const half* __restrict__ suh_v,
    const half* __restrict__ suh_g,
    half* __restrict__ q_in,
    half* __restrict__ k_in,
    half* __restrict__ v_in,
    half* __restrict__ g_in,
    int M, int H,
    float eps_post, float eps_pre)
{
    const int m = blockIdx.x;
    if (m >= M || H != 6656) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row_off = static_cast<size_t>(m) * 6656;

    __shared__ float sm_red[26];
    const int cols[2] = {(warp << 7) + (lane << 2), ((warp + 26) << 7) + (lane << 2)};

    float reg[2][4];
    float ss2 = 0.0f;

    if (down_raw != nullptr) {
        float ss1 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int col = cols[b];
            const uint2 r = __ldcs(reinterpret_cast<const uint2*>(down_raw + row_off + col));
            const uint2 s = *reinterpret_cast<const uint2*>(svh_down + col);
            const float2 r01 = __half22float2(*reinterpret_cast<const half2*>(&r.x));
            const float2 r23 = __half22float2(*reinterpret_cast<const half2*>(&r.y));
            const float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&s.x));
            const float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&s.y));
            float v[4] = {r01.x, r01.y, r23.x, r23.y};
            mg_dn_fwht128_warp(v);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(v[0] * s01.x, v[1] * s01.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(v[2] * s23.x, v[3] * s23.y);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            reg[b][0] = f01.x;
            reg[b][1] = f01.y;
            reg[b][2] = f23.x;
            reg[b][3] = f23.y;
            ss1 += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
        ss1 = mg_dn_warp_sum(ss1);
        if (lane == 0) sm_red[warp] = ss1;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 26) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, k);
            }
            if (lane == 0) sm_red[0] = rsqrtf(v / 6656.0f + eps_post);
        }
        __syncthreads();
        const float inv1 = sm_red[0];

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int col = cols[b];
            const size_t off = row_off + col;
            const uint2 wr = *reinterpret_cast<const uint2*>(w_post_ffn + col);
            const uint2 rr = *reinterpret_cast<const uint2*>(residual + off);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.x));
            const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.y));
            const __nv_bfloat162 n01 = __floats2bfloat162_rn(
                reg[b][0] * inv1 * (1.0f + w01.x), reg[b][1] * inv1 * (1.0f + w01.y));
            const __nv_bfloat162 n23 = __floats2bfloat162_rn(
                reg[b][2] * inv1 * (1.0f + w23.x), reg[b][3] * inv1 * (1.0f + w23.y));
            const float2 nf01 = __bfloat1622float2(n01);
            const float2 nf23 = __bfloat1622float2(n23);
            const __nv_bfloat162 res01 = __floats2bfloat162_rn(r01.x + nf01.x, r01.y + nf01.y);
            const __nv_bfloat162 res23 = __floats2bfloat162_rn(r23.x + nf23.x, r23.y + nf23.y);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&res01);
            u.y = *reinterpret_cast<const uint32_t*>(&res23);
            *reinterpret_cast<uint2*>(residual + off) = u;
            const float2 rf01 = __bfloat1622float2(res01);
            const float2 rf23 = __bfloat1622float2(res23);
            reg[b][0] = rf01.x;
            reg[b][1] = rf01.y;
            reg[b][2] = rf23.x;
            reg[b][3] = rf23.y;
            ss2 += rf01.x * rf01.x + rf01.y * rf01.y + rf23.x * rf23.x + rf23.y * rf23.y;
        }
        if (q_in == nullptr) return;
    } else {
        if (q_in == nullptr) return;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int col = cols[b];
            const uint2 rr = *reinterpret_cast<const uint2*>(residual + row_off + col);
            const float2 rf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.x));
            const float2 rf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.y));
            reg[b][0] = rf01.x;
            reg[b][1] = rf01.y;
            reg[b][2] = rf23.x;
            reg[b][3] = rf23.y;
            ss2 += rf01.x * rf01.x + rf01.y * rf01.y + rf23.x * rf23.x + rf23.y * rf23.y;
        }
    }

    ss2 = mg_dn_warp_sum(ss2);
    if (lane == 0) sm_red[warp] = ss2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 26) ? sm_red[lane] : 0.0f;
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, k);
        }
        if (lane == 0) sm_red[0] = rsqrtf(v / 6656.0f + eps_pre);
    }
    __syncthreads();
    const float inv2 = sm_red[0];

    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int col = cols[b];
        const size_t off = row_off + col;
        const uint2 wr = *reinterpret_cast<const uint2*>(w_next_in + col);
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        const __nv_bfloat162 x01 = __floats2bfloat162_rn(
            reg[b][0] * inv2 * (1.0f + w01.x), reg[b][1] * inv2 * (1.0f + w01.y));
        const __nv_bfloat162 x23 = __floats2bfloat162_rn(
            reg[b][2] * inv2 * (1.0f + w23.x), reg[b][3] * inv2 * (1.0f + w23.y));
        const float2 xf01 = __bfloat1622float2(x01);
        const float2 xf23 = __bfloat1622float2(x23);
        const float xn[4] = {xf01.x, xf01.y, xf23.x, xf23.y};
        mg_dn_pre_had128_store_vec(xn, suh_q, q_in, col, off);
        mg_dn_pre_had128_store_vec(xn, suh_k, k_in, col, off);
        mg_dn_pre_had128_store_vec(xn, suh_v, v_in, col, off);
        mg_dn_pre_had128_store_vec(xn, suh_g, g_in, col, off);
    }
}
