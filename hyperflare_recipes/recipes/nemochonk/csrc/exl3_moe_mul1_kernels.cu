// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Native EXL3 MUL1 ungated clamped_relu2 routed MoE kernels for SM120 / SM121.
//
// Executes routed experts directly from checkpoint int16 trellis tiles and fp16
// suh/svh Hadamard scales without materializing dense BF16/FP8 expert weights.
// For HALF_BITS == 6 (3.0 bpw), uses warp-resident ld.global.cs.nc.v2.u32 tile
// pair loads (192 B/warp), register-shuffle + funnel-shift extraction, SWAR
// byte-sum + __hfma2 decoding, software-pipelined kt prefetch, FP16 activation
// staging, and a branch-guarded tanhf epilogue. Supports contiguous expert-ID
// partitioning [first_expert, first_expert + E_local) across TP ranks with zero
// cross-rank Hadamard splitting.
//
// Invariants:
// - All __syncthreads() calls are CTA-uniform.
// - Zero dynamic allocations and zero host synchronizations (CUDA-graph safe).
// - K1, N1, K2, N2 are positive multiples of 128 (EXL3 H128 block size).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kExl3Mul1Multiplier = 0x83DCD12Du;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr int kThreads = 128;
constexpr int kKStripTiles = 64;

__device__ __forceinline__ uint2 ld_cs_nc_u32x2(const uint2* ptr) {
    uint2 val;
    asm volatile("ld.global.cs.nc.v2.u32 {%0, %1}, [%2];" : "=r"(val.x), "=r"(val.y) : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ld_cs_nc_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cs.nc.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t swar_bsum(uint32_t p) {
    uint32_t t = (p & 0x00FF00FFu) + ((p >> 8) & 0x00FF00FFu);
    return (t & 0xFFFFu) + (t >> 16);
}

__device__ __forceinline__ float decode_mul1_f32(uint32_t state) {
    uint32_t bsum = swar_bsum(state * kExl3Mul1Multiplier);
    __half acc_h = __ushort_as_half(static_cast<unsigned short>(bsum + 0x6400u));
    return __half2float(__hfma(acc_h, __ushort_as_half(0x1EEEu), __ushort_as_half(0xC931u)));
}

__device__ __forceinline__ float2 decode_mul1_pair_f32(uint32_t s0, uint32_t s1) {
    uint32_t b0 = swar_bsum(s0 * kExl3Mul1Multiplier);
    uint32_t b1 = swar_bsum(s1 * kExl3Mul1Multiplier);
    __half2 acc = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(b0 + 0x6400u)),
        __ushort_as_half(static_cast<unsigned short>(b1 + 0x6400u))
    );
    __half2 k_inv = __half2half2(__ushort_as_half(0x1EEEu));
    __half2 k_bias = __half2half2(__ushort_as_half(0xC931u));
    return __half22float2(__hfma2(acc, k_inv, k_bias));
}

// Fetch word `idx` (0..47) packed across lanes 0..23 as uint2 (lane l holds words 2*l, 2*l+1).
__device__ __forceinline__ uint32_t get_word48(uint2 pair, int idx) {
    int src_lane = idx >> 1;
    uint32_t lo = __shfl_sync(0xFFFFFFFFu, pair.x, src_lane);
    uint32_t hi = __shfl_sync(0xFFFFFFFFu, pair.y, src_lane);
    return (idx & 1) ? hi : lo;
}

__device__ __forceinline__ void accumulate_pair_hb6_v2(
    uint2 my_pair,
    int w0_0, int w1_0, int w2_0,
    int w0_1, int w1_1, int w2_1,
    int bit_shift0,
    float x0, float x1, float x2, float x3,
    float& acc0_lo, float& acc0_hi,
    float& acc1_lo, float& acc1_hi
) {
    // Tile 0 (words 0..23)
    {
        uint32_t rw0 = get_word48(my_pair, w0_0);
        uint32_t rw1 = get_word48(my_pair, w1_0);
        uint32_t rw2 = get_word48(my_pair, w2_0);
        uint32_t hi = __funnelshift_l(rw1, rw0, bit_shift0);
        uint32_t lo = __funnelshift_l(rw2, rw1, bit_shift0);
        float2 d01 = decode_mul1_pair_f32((hi >> 16) & 0xFFFFu, (hi >> 13) & 0xFFFFu);
        float2 d23 = decode_mul1_pair_f32((hi >> 10) & 0xFFFFu, (hi >> 7) & 0xFFFFu);
        acc0_lo = fmaf(x0, d01.x, acc0_lo);
        acc0_lo = fmaf(x1, d01.y, acc0_lo);
        acc0_lo = fmaf(x2, d23.x, acc0_lo);
        acc0_lo = fmaf(x3, d23.y, acc0_lo);
        float2 d45 = decode_mul1_pair_f32((hi >> 4) & 0xFFFFu, (hi >> 1) & 0xFFFFu);
        float2 d67 = decode_mul1_pair_f32(__funnelshift_r(lo, hi, 30) & 0xFFFFu, __funnelshift_r(lo, hi, 27) & 0xFFFFu);
        acc0_hi = fmaf(x0, d45.x, acc0_hi);
        acc0_hi = fmaf(x1, d45.y, acc0_hi);
        acc0_hi = fmaf(x2, d67.x, acc0_hi);
        acc0_hi = fmaf(x3, d67.y, acc0_hi);
    }
    // Tile 1 (words 24..47)
    {
        uint32_t rw0 = get_word48(my_pair, w0_1);
        uint32_t rw1 = get_word48(my_pair, w1_1);
        uint32_t rw2 = get_word48(my_pair, w2_1);
        uint32_t hi = __funnelshift_l(rw1, rw0, bit_shift0);
        uint32_t lo = __funnelshift_l(rw2, rw1, bit_shift0);
        float2 d01 = decode_mul1_pair_f32((hi >> 16) & 0xFFFFu, (hi >> 13) & 0xFFFFu);
        float2 d23 = decode_mul1_pair_f32((hi >> 10) & 0xFFFFu, (hi >> 7) & 0xFFFFu);
        acc1_lo = fmaf(x0, d01.x, acc1_lo);
        acc1_lo = fmaf(x1, d01.y, acc1_lo);
        acc1_lo = fmaf(x2, d23.x, acc1_lo);
        acc1_lo = fmaf(x3, d23.y, acc1_lo);
        float2 d45 = decode_mul1_pair_f32((hi >> 4) & 0xFFFFu, (hi >> 1) & 0xFFFFu);
        float2 d67 = decode_mul1_pair_f32(__funnelshift_r(lo, hi, 30) & 0xFFFFu, __funnelshift_r(lo, hi, 27) & 0xFFFFu);
        acc1_hi = fmaf(x0, d45.x, acc1_hi);
        acc1_hi = fmaf(x1, d45.y, acc1_hi);
        acc1_hi = fmaf(x2, d67.x, acc1_hi);
        acc1_hi = fmaf(x3, d67.y, acc1_hi);
    }
}

__device__ __forceinline__ float block_h128(float val, float* smem_128, int tid) {
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float partner = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
        val = ((tid & stride) == 0) ? (val + partner) : (partner - val);
    }
    smem_128[tid] = val;
    __syncthreads();
    {
        float partner = smem_128[tid ^ 32];
        val = ((tid & 32) == 0) ? (val + partner) : (partner - val);
    }
    __syncthreads();
    smem_128[tid] = val;
    __syncthreads();
    {
        float partner = smem_128[tid ^ 64];
        val = ((tid & 64) == 0) ? (val + partner) : (partner - val);
    }
    __syncthreads();
    return val * kInvSqrt128;
}

template <int HALF_BITS>
__device__ __forceinline__ uint32_t extract_mul1_state(
    const uint32_t* __restrict__ tile_u32,
    int idx
) {
    constexpr int kWidth = 4 * HALF_BITS;
    int end_bit;
    if constexpr ((HALF_BITS & 1) == 0) {
        constexpr int kBits = HALF_BITS >> 1;
        end_bit = (idx + 257) * kBits;
    } else {
        constexpr int kKa = HALF_BITS >> 1;
        int pair = idx >> 1;
        end_bit = (((idx & 1) == 0) ? (pair * HALF_BITS + kKa) : ((pair + 1) * HALF_BITS))
                  + 128 * HALF_BITS;
    }
    int start_bit = end_bit - 16;
    int first_word = (start_bit >> 5) % kWidth;
    int last_word = ((end_bit - 1) >> 5) % kWidth;
    int shift = (((end_bit - 1) >> 5) << 5) + 32 - end_bit;
    uint64_t merged = (static_cast<uint64_t>(tile_u32[first_word]) << 32)
                      | static_cast<uint64_t>(tile_u32[last_word]);
    return static_cast<uint32_t>((merged >> shift) & 0xFFFFu);
}

__global__ void exl3_moe_pre_h128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ w1_suh,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ num_valid_tokens,
    __half* __restrict__ xh1,
    int token_offset,
    int top_k,
    int K1,
    int first_expert,
    int num_local_experts
) {
    int local_route = blockIdx.x;
    int k128_idx = blockIdx.y;
    int tid = threadIdx.x;

    int local_t = local_route / top_k;
    int token_idx = token_offset + local_t;
    if (num_valid_tokens != nullptr && token_idx >= num_valid_tokens[0]) {
        return;
    }
    int global_route = token_offset * top_k + local_route;
    int32_t eid = topk_ids[global_route];
    int32_t local_e = eid - first_expert;
    if (eid < 0 || local_e < 0 || local_e >= num_local_experts) {
        return;
    }

    __shared__ float smem_h[128];
    int col = k128_idx * 128 + tid;
    float x_val = __bfloat162float(x[static_cast<int64_t>(token_idx) * K1 + col]);
    float s_val = __half2float(w1_suh[static_cast<int64_t>(local_e) * K1 + col]);
    float h_val = block_h128(x_val * s_val, smem_h, tid);
    xh1[static_cast<int64_t>(local_route) * K1 + col] = __float2half(h_val);
}

template <int HALF_BITS>
__global__ void exl3_moe_fc1_fused_kernel(
    const __half* __restrict__ xh1,
    const uint32_t* __restrict__ w1_trellis_u32,
    const __half* __restrict__ w1_svh,
    const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ num_valid_tokens,
    __half* __restrict__ inter_h,
    int token_offset,
    int top_k,
    int K1,
    int N1,
    int first_expert,
    int num_local_experts,
    float clamp_scale,
    float inv_clamp_scale
) {
    constexpr int kWidth = 4 * HALF_BITS;
    int local_route = blockIdx.x;
    int n128_idx = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int local_t = local_route / top_k;
    int token_idx = token_offset + local_t;
    if (num_valid_tokens != nullptr && token_idx >= num_valid_tokens[0]) {
        return;
    }
    int global_route = token_offset * top_k + local_route;
    int32_t eid = topk_ids[global_route];
    int32_t local_e = eid - first_expert;
    if (eid < 0 || local_e < 0 || local_e >= num_local_experts) {
        return;
    }

    __shared__ __half smem_xh[kKStripTiles * 16];
    __shared__ uint32_t smem_tile[4][48];
    __shared__ float smem_out[128];

    int k_tiles = K1 >> 4;
    int n_tiles = N1 >> 4;
    int n_tile_base = (n128_idx << 3) + (warp_id << 1);
    int r = lane & 3;
    int g = lane >> 2;

    const __half* x_row = xh1 + static_cast<int64_t>(local_route) * K1;
    const uint32_t* expert_trellis =
        w1_trellis_u32 + static_cast<int64_t>(local_e) * k_tiles * n_tiles * kWidth;

    float acc0_lo = 0.0f;
    float acc0_hi = 0.0f;
    float acc1_lo = 0.0f;
    float acc1_hi = 0.0f;

    if constexpr (HALF_BITS == 6) {
        int base_bit = 24 * lane + 755;
        int w0_0 = (base_bit >> 5) % 24;
        int w1_0 = (w0_0 == 23) ? 0 : (w0_0 + 1);
        int w2_0 = (w1_0 == 23) ? 0 : (w1_0 + 1);
        int w0_1 = w0_0 + 24;
        int w1_1 = w1_0 + 24;
        int w2_1 = w2_0 + 24;
        int bit_shift0 = base_bit & 31;
        int64_t row_stride = static_cast<int64_t>(n_tiles) * 24;
        const uint32_t* t_ptr0 = expert_trellis + static_cast<int64_t>(n_tile_base) * 24;

        for (int kt_strip = 0; kt_strip < k_tiles; kt_strip += kKStripTiles) {
            int strip_tiles = min(kKStripTiles, k_tiles - kt_strip);
            int strip_half2 = strip_tiles << 3;
            const __half2* x2_src = reinterpret_cast<const __half2*>(x_row + (kt_strip << 4));
            __half2* x2_dst = reinterpret_cast<__half2*>(smem_xh);
            for (int i = tid; i < strip_half2; i += kThreads) {
                x2_dst[i] = x2_src[i];
            }
            __syncthreads();

            const uint32_t* ptr_cur = t_ptr0 + static_cast<int64_t>(kt_strip) * row_stride;
            uint2 cur_p = (lane < 24) ? ld_cs_nc_u32x2(reinterpret_cast<const uint2*>(ptr_cur) + lane) : make_uint2(0u, 0u);

            for (int s = 0; s < strip_tiles; ++s) {
                uint2 nxt_p = make_uint2(0u, 0u);
                if (s + 1 < strip_tiles) {
                    const uint32_t* ptr_nxt = ptr_cur + row_stride;
                    nxt_p = (lane < 24) ? ld_cs_nc_u32x2(reinterpret_cast<const uint2*>(ptr_nxt) + lane) : make_uint2(0u, 0u);
                }
                int x_base = s << 4;
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&smem_xh[x_base + 2 * r]));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&smem_xh[x_base + 2 * r + 8]));

                accumulate_pair_hb6_v2(
                    cur_p, w0_0, w1_0, w2_0, w0_1, w1_1, w2_1, bit_shift0,
                    x01.x, x01.y, x23.x, x23.y, acc0_lo, acc0_hi, acc1_lo, acc1_hi
                );
                cur_p = nxt_p;
                ptr_cur += row_stride;
            }
            __syncthreads();
        }
    } else {
        for (int kt_strip = 0; kt_strip < k_tiles; kt_strip += kKStripTiles) {
            int strip_tiles = min(kKStripTiles, k_tiles - kt_strip);
            int strip_elems = strip_tiles << 4;
            for (int i = tid; i < strip_elems; i += kThreads) {
                smem_xh[i] = x_row[(kt_strip << 4) + i];
            }
            __syncthreads();
            for (int s = 0; s < strip_tiles; ++s) {
                int kt = kt_strip + s;
                int x_base = s << 4;
                float x0 = __half2float(smem_xh[x_base + 2 * r]);
                float x1 = __half2float(smem_xh[x_base + 2 * r + 1]);
                float x2 = __half2float(smem_xh[x_base + 2 * r + 8]);
                float x3 = __half2float(smem_xh[x_base + 2 * r + 9]);
                {
                    const uint32_t* t_ptr =
                        expert_trellis + (static_cast<int64_t>(kt) * n_tiles + n_tile_base) * kWidth;
                    for (int w = lane; w < kWidth; w += 32) smem_tile[warp_id][w] = ld_cs_nc_u32(t_ptr + w);
                    __syncwarp();
                    int idx_base = lane << 3;
                    acc0_lo += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 0));
                    acc0_lo += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 1));
                    acc0_lo += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 2));
                    acc0_lo += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 3));
                    acc0_hi += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 4));
                    acc0_hi += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 5));
                    acc0_hi += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 6));
                    acc0_hi += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 7));
                    __syncwarp();
                }
                {
                    const uint32_t* t_ptr =
                        expert_trellis + (static_cast<int64_t>(kt) * n_tiles + (n_tile_base + 1)) * kWidth;
                    for (int w = lane; w < kWidth; w += 32) smem_tile[warp_id][w] = ld_cs_nc_u32(t_ptr + w);
                    __syncwarp();
                    int idx_base = lane << 3;
                    acc1_lo += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 0));
                    acc1_lo += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 1));
                    acc1_lo += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 2));
                    acc1_lo += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 3));
                    acc1_hi += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 4));
                    acc1_hi += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 5));
                    acc1_hi += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 6));
                    acc1_hi += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 7));
                    __syncwarp();
                }
            }
            __syncthreads();
        }
    }

    acc0_lo += __shfl_xor_sync(0xFFFFFFFFu, acc0_lo, 1);
    acc0_lo += __shfl_xor_sync(0xFFFFFFFFu, acc0_lo, 2);
    acc0_hi += __shfl_xor_sync(0xFFFFFFFFu, acc0_hi, 1);
    acc0_hi += __shfl_xor_sync(0xFFFFFFFFu, acc0_hi, 2);
    acc1_lo += __shfl_xor_sync(0xFFFFFFFFu, acc1_lo, 1);
    acc1_lo += __shfl_xor_sync(0xFFFFFFFFu, acc1_lo, 2);
    acc1_hi += __shfl_xor_sync(0xFFFFFFFFu, acc1_hi, 1);
    acc1_hi += __shfl_xor_sync(0xFFFFFFFFu, acc1_hi, 2);

    if (r == 0) {
        int out_base = warp_id * 32;
        smem_out[out_base + g] = acc0_lo;
        smem_out[out_base + g + 8] = acc0_hi;
        smem_out[out_base + 16 + g] = acc1_lo;
        smem_out[out_base + 16 + g + 8] = acc1_hi;
    }
    __syncthreads();

    float val = block_h128(smem_out[tid], smem_out, tid);
    int col = n128_idx * 128 + tid;
    val *= __half2float(w1_svh[static_cast<int64_t>(local_e) * N1 + col]);

    // Branch-guarded tanh (bit-identical for val <= 0).
    float relu = (val > 0.0f) ? (clamp_scale * tanhf(val * inv_clamp_scale)) : 0.0f;
    float act = __bfloat162float(__float2bfloat16(relu * relu));

    act *= __half2float(w2_suh[static_cast<int64_t>(local_e) * N1 + col]);
    act = block_h128(act, smem_out, tid);
    inter_h[static_cast<int64_t>(local_route) * N1 + col] = __float2half(act);
}

template <int HALF_BITS>
__global__ void exl3_moe_fc2_kernel(
    const __half* __restrict__ inter_h,
    const uint32_t* __restrict__ w2_trellis_u32,
    const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ num_valid_tokens,
    float* __restrict__ out_f32,
    int token_offset,
    int top_k,
    int K2,
    int N2,
    int first_expert,
    int num_local_experts,
    int split_k
) {
    constexpr int kWidth = 4 * HALF_BITS;
    int local_route = blockIdx.x;
    int n128_idx = blockIdx.y;
    int split_idx = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int local_t = local_route / top_k;
    int token_idx = token_offset + local_t;
    if (num_valid_tokens != nullptr && token_idx >= num_valid_tokens[0]) {
        return;
    }
    int global_route = token_offset * top_k + local_route;
    int32_t eid = topk_ids[global_route];
    int32_t local_e = eid - first_expert;
    if (eid < 0 || local_e < 0 || local_e >= num_local_experts) {
        return;
    }

    int k_tiles = K2 >> 4;
    int tiles_per_split = (k_tiles + split_k - 1) / split_k;
    int kt_begin = split_idx * tiles_per_split;
    int kt_end = min(kt_begin + tiles_per_split, k_tiles);
    if (kt_begin >= kt_end) {
        return;
    }

    __shared__ __half smem_xh[kKStripTiles * 16];
    __shared__ uint32_t smem_tile[4][48];
    __shared__ float smem_out[128];

    int n_tiles = N2 >> 4;
    int n_tile_base = (n128_idx << 3) + (warp_id << 1);
    int r = lane & 3;
    int g = lane >> 2;

    const __half* x_row = inter_h + static_cast<int64_t>(local_route) * K2;
    const uint32_t* expert_trellis =
        w2_trellis_u32 + static_cast<int64_t>(local_e) * k_tiles * n_tiles * kWidth;

    float acc0_lo = 0.0f;
    float acc0_hi = 0.0f;
    float acc1_lo = 0.0f;
    float acc1_hi = 0.0f;

    if constexpr (HALF_BITS == 6) {
        int base_bit = 24 * lane + 755;
        int w0_0 = (base_bit >> 5) % 24;
        int w1_0 = (w0_0 == 23) ? 0 : (w0_0 + 1);
        int w2_0 = (w1_0 == 23) ? 0 : (w1_0 + 1);
        int w0_1 = w0_0 + 24;
        int w1_1 = w1_0 + 24;
        int w2_1 = w2_0 + 24;
        int bit_shift0 = base_bit & 31;
        int64_t row_stride = static_cast<int64_t>(n_tiles) * 24;
        const uint32_t* t_ptr0 = expert_trellis + static_cast<int64_t>(n_tile_base) * 24;

        for (int kt_strip = kt_begin; kt_strip < kt_end; kt_strip += kKStripTiles) {
            int strip_tiles = min(kKStripTiles, kt_end - kt_strip);
            int strip_half2 = strip_tiles << 3;
            const __half2* x2_src = reinterpret_cast<const __half2*>(x_row + (kt_strip << 4));
            __half2* x2_dst = reinterpret_cast<__half2*>(smem_xh);
            for (int i = tid; i < strip_half2; i += kThreads) {
                x2_dst[i] = x2_src[i];
            }
            __syncthreads();

            const uint32_t* ptr_cur = t_ptr0 + static_cast<int64_t>(kt_strip) * row_stride;
            uint2 cur_p = (lane < 24) ? ld_cs_nc_u32x2(reinterpret_cast<const uint2*>(ptr_cur) + lane) : make_uint2(0u, 0u);

            for (int s = 0; s < strip_tiles; ++s) {
                uint2 nxt_p = make_uint2(0u, 0u);
                if (s + 1 < strip_tiles) {
                    const uint32_t* ptr_nxt = ptr_cur + row_stride;
                    nxt_p = (lane < 24) ? ld_cs_nc_u32x2(reinterpret_cast<const uint2*>(ptr_nxt) + lane) : make_uint2(0u, 0u);
                }
                int x_base = s << 4;
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&smem_xh[x_base + 2 * r]));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&smem_xh[x_base + 2 * r + 8]));

                accumulate_pair_hb6_v2(
                    cur_p, w0_0, w1_0, w2_0, w0_1, w1_1, w2_1, bit_shift0,
                    x01.x, x01.y, x23.x, x23.y, acc0_lo, acc0_hi, acc1_lo, acc1_hi
                );
                cur_p = nxt_p;
                ptr_cur += row_stride;
            }
            __syncthreads();
        }
    } else {
        for (int kt_strip = kt_begin; kt_strip < kt_end; kt_strip += kKStripTiles) {
            int strip_tiles = min(kKStripTiles, kt_end - kt_strip);
            int strip_elems = strip_tiles << 4;
            for (int i = tid; i < strip_elems; i += kThreads) smem_xh[i] = x_row[(kt_strip << 4) + i];
            __syncthreads();
            for (int s = 0; s < strip_tiles; ++s) {
                int kt = kt_strip + s;
                int x_base = s << 4;
                float x0 = __half2float(smem_xh[x_base + 2 * r]);
                float x1 = __half2float(smem_xh[x_base + 2 * r + 1]);
                float x2 = __half2float(smem_xh[x_base + 2 * r + 8]);
                float x3 = __half2float(smem_xh[x_base + 2 * r + 9]);
                {
                    const uint32_t* t_ptr =
                        expert_trellis + (static_cast<int64_t>(kt) * n_tiles + n_tile_base) * kWidth;
                    for (int w = lane; w < kWidth; w += 32) smem_tile[warp_id][w] = ld_cs_nc_u32(t_ptr + w);
                    __syncwarp();
                    int idx_base = lane << 3;
                    acc0_lo += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 0));
                    acc0_lo += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 1));
                    acc0_lo += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 2));
                    acc0_lo += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 3));
                    acc0_hi += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 4));
                    acc0_hi += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 5));
                    acc0_hi += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 6));
                    acc0_hi += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 7));
                    __syncwarp();
                }
                {
                    const uint32_t* t_ptr =
                        expert_trellis + (static_cast<int64_t>(kt) * n_tiles + (n_tile_base + 1)) * kWidth;
                    for (int w = lane; w < kWidth; w += 32) smem_tile[warp_id][w] = ld_cs_nc_u32(t_ptr + w);
                    __syncwarp();
                    int idx_base = lane << 3;
                    acc1_lo += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 0));
                    acc1_lo += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 1));
                    acc1_lo += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 2));
                    acc1_lo += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 3));
                    acc1_hi += x0 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 4));
                    acc1_hi += x1 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 5));
                    acc1_hi += x2 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 6));
                    acc1_hi += x3 * decode_mul1_f32(extract_mul1_state<HALF_BITS>(smem_tile[warp_id], idx_base + 7));
                    __syncwarp();
                }
            }
            __syncthreads();
        }
    }

    acc0_lo += __shfl_xor_sync(0xFFFFFFFFu, acc0_lo, 1);
    acc0_lo += __shfl_xor_sync(0xFFFFFFFFu, acc0_lo, 2);
    acc0_hi += __shfl_xor_sync(0xFFFFFFFFu, acc0_hi, 1);
    acc0_hi += __shfl_xor_sync(0xFFFFFFFFu, acc0_hi, 2);
    acc1_lo += __shfl_xor_sync(0xFFFFFFFFu, acc1_lo, 1);
    acc1_lo += __shfl_xor_sync(0xFFFFFFFFu, acc1_lo, 2);
    acc1_hi += __shfl_xor_sync(0xFFFFFFFFu, acc1_hi, 1);
    acc1_hi += __shfl_xor_sync(0xFFFFFFFFu, acc1_hi, 2);

    if (r == 0) {
        int out_base = warp_id * 32;
        smem_out[out_base + g] = acc0_lo;
        smem_out[out_base + g + 8] = acc0_hi;
        smem_out[out_base + 16 + g] = acc1_lo;
        smem_out[out_base + 16 + g + 8] = acc1_hi;
    }
    __syncthreads();

    float val = block_h128(smem_out[tid], smem_out, tid);
    int col = n128_idx * 128 + tid;
    float weight = topk_weights[global_route];
    float scaled = val * __half2float(w2_svh[static_cast<int64_t>(local_e) * N2 + col]) * weight;
    atomicAdd(&out_f32[static_cast<int64_t>(token_idx) * N2 + col], scaled);
}

__global__ void exl3_moe_cast_out_kernel(
    const float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t num_elements
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        out_bf16[idx] = __float2bfloat16(out_f32[idx]);
    }
}

template <int HALF_BITS>
void launch_typed_exl3_moe(
    const __nv_bfloat16* x,
    const uint32_t* w1_trellis_u32,
    const __half* w1_suh,
    const __half* w1_svh,
    const uint32_t* w2_trellis_u32,
    const __half* w2_suh,
    const __half* w2_svh,
    const int32_t* topk_ids,
    const float* topk_weights,
    const int32_t* num_valid_tokens,
    __half* scratch_xh1,
    __half* scratch_inter,
    float* scratch_out_f32,
    __nv_bfloat16* out_bf16,
    int num_tokens,
    int top_k,
    int K1,
    int N1,
    int first_expert,
    int num_local_experts,
    float clamp_scale,
    int chunk_tokens,
    cudaStream_t stream
) {
    int64_t out_elems = static_cast<int64_t>(num_tokens) * K1;
    cudaMemsetAsync(scratch_out_f32, 0, static_cast<size_t>(out_elems) * sizeof(float), stream);

    float inv_clamp_scale = 1.0f / clamp_scale;
    int k1_blocks = K1 / 128;
    int n1_blocks = N1 / 128;

    for (int t0 = 0; t0 < num_tokens; t0 += chunk_tokens) {
        int cur_tokens = (t0 + chunk_tokens <= num_tokens) ? chunk_tokens : (num_tokens - t0);
        int cur_routes = cur_tokens * top_k;
        int split_k = (N1 >= 512) ? ((cur_tokens <= 2) ? 8 : ((cur_tokens <= 4) ? 4 : ((cur_tokens <= 8) ? 2 : 1))) : 1;

        dim3 pre_grid(static_cast<unsigned int>(cur_routes), static_cast<unsigned int>(k1_blocks), 1);
        exl3_moe_pre_h128_kernel<<<pre_grid, kThreads, 0, stream>>>(
            x, w1_suh, topk_ids, num_valid_tokens, scratch_xh1,
            t0, top_k, K1, first_expert, num_local_experts
        );

        dim3 fc1_grid(static_cast<unsigned int>(cur_routes), static_cast<unsigned int>(n1_blocks), 1);
        exl3_moe_fc1_fused_kernel<HALF_BITS><<<fc1_grid, kThreads, 0, stream>>>(
            scratch_xh1, w1_trellis_u32, w1_svh, w2_suh, topk_ids, num_valid_tokens,
            scratch_inter, t0, top_k, K1, N1, first_expert, num_local_experts,
            clamp_scale, inv_clamp_scale
        );

        dim3 fc2_grid(
            static_cast<unsigned int>(cur_routes),
            static_cast<unsigned int>(k1_blocks),
            static_cast<unsigned int>(split_k)
        );
        exl3_moe_fc2_kernel<HALF_BITS><<<fc2_grid, kThreads, 0, stream>>>(
            scratch_inter, w2_trellis_u32, w2_svh, topk_ids, topk_weights, num_valid_tokens,
            scratch_out_f32, t0, top_k, N1, K1, first_expert, num_local_experts, split_k
        );
    }

    int cast_threads = 256;
    int cast_blocks = static_cast<int>((out_elems + cast_threads - 1) / cast_threads);
    exl3_moe_cast_out_kernel<<<cast_blocks, cast_threads, 0, stream>>>(
        scratch_out_f32, out_bf16, out_elems
    );
}

}  // namespace

extern "C" int nemochonk_exl3_moe_launch(
    int half_bits,
    const void* x,
    const void* w1_trellis,
    const void* w1_suh,
    const void* w1_svh,
    const void* w2_trellis,
    const void* w2_suh,
    const void* w2_svh,
    const int32_t* topk_ids,
    const float* topk_weights,
    const int32_t* num_valid_tokens,
    void* scratch_xh1,
    void* scratch_inter,
    float* scratch_out_f32,
    void* out_bf16,
    int num_tokens,
    int top_k,
    int K1,
    int N1,
    int first_expert,
    int num_local_experts,
    float clamp_scale,
    int chunk_tokens,
    cudaStream_t stream
) {
    const auto* x_p = static_cast<const __nv_bfloat16*>(x);
    const auto* w1_t = static_cast<const uint32_t*>(w1_trellis);
    const auto* w1_u = static_cast<const __half*>(w1_suh);
    const auto* w1_v = static_cast<const __half*>(w1_svh);
    const auto* w2_t = static_cast<const uint32_t*>(w2_trellis);
    const auto* w2_u = static_cast<const __half*>(w2_suh);
    const auto* w2_v = static_cast<const __half*>(w2_svh);
    auto* xh1_p = static_cast<__half*>(scratch_xh1);
    auto* inter_p = static_cast<__half*>(scratch_inter);
    auto* out_p = static_cast<__nv_bfloat16*>(out_bf16);

    switch (half_bits) {
        case 4: launch_typed_exl3_moe<4>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 5: launch_typed_exl3_moe<5>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 6: launch_typed_exl3_moe<6>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 7: launch_typed_exl3_moe<7>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 8: launch_typed_exl3_moe<8>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 10: launch_typed_exl3_moe<10>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        case 12: launch_typed_exl3_moe<12>(x_p, w1_t, w1_u, w1_v, w2_t, w2_u, w2_v, topk_ids, topk_weights, num_valid_tokens, xh1_p, inter_p, scratch_out_f32, out_p, num_tokens, top_k, K1, N1, first_expert, num_local_experts, clamp_scale, chunk_tokens, stream); return 0;
        default: return -1;
    }
}
