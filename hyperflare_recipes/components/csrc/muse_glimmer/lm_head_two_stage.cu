// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Opt-in two-stage coarse-to-fine DFlash-2 draft LM head for SM120a / SM121a.
//
// Zero-copy EXL3 MUL1 path (3.0 / 3.5 / 4.0 / 5.0 / 6.0 bpw, no BF16 weight copy):
//   Stage 0: fused per-token BF16 -> INT8 activation quant + H128(x * suh) -> FP16 + sum(x_rot)
//   Stage 1: coalesced 1-bit sign(W) x INT8(X) screening via mma.sync.aligned.m16n8k32.s8
//            with inline Hadamard-128 block-max reduction (eliminates full-vocab coarse write)
//   Stage 2: 16-warp z-score + guaranteed per-token Top-1/Top-2 Hadamard-128 union selection
//   Stage 3: split-K zero-copy EXL3 MUL1 Tensor Core refinement (mma.m16n8k16.f16) over the
//            already-resident target lm_head trellis, followed by L2 split-K reduction,
//            inline warp-FWHT128 * svh, and exact register-resident per-block Top-K extraction
//   Stage 4: direct Top-K (FP32 unary, int64 id) shortlist merge across selected blocks.
//
// BF16 fallback path (used only when lm_head is not an EXL3 trellis layer):
//   Stage 0: per-token symmetric BF16 -> INT8 activation quantization
//   Stage 1: 1-bit sign(W) x INT8(X) coarse projection
//   Stage 2: single-kernel exact 4096-bin + 16-subbin SMEM Top-M candidate selection
//   Stage 3: exact BF16 dot-product refinement on the M selected vocabulary rows
//   Stage 4: direct Top-K (FP32 unary, int64 id) shortlist extraction.
//
// Non-cooperative grids only (portable across SM counts without grid clamping),
// full-warp 0xffffffffu shuffles, unconditional CTA barriers, zero spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kTopmBins = 4096u;
constexpr uint32_t kTopmEqCap = 4096u;
constexpr uint32_t kMaxShortlistK = 64u;
constexpr uint32_t kMaxUnionBlks = 4096u;
constexpr uint32_t kNoneId = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t mg_spread1_pm1(uint32_t v) {
    // Expand 4 sign bits into 4 signed int8 bytes: bit=1 -> +1 (0x01), bit=0 -> -1 (0xFF).
    // 7-bit spacing (1<<0, 1<<7, 1<<14, 1<<21) is carry-free for all 4-bit inputs 0..15.
    const uint32_t s = ((~v & 15u) * 0x00204081u) & 0x01010101u;
    return (s * 0xFEu) | 0x01010101u;
}

__device__ __forceinline__ void mg_mma_s8_m16n8k32(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mg_mma_f16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint4 mg_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t mg_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Bit-exact zero-I2F decode of two EXL3 MUL1 trellis states to packed half2 (bsum - 510):
// bsum in [0, 1020] -> (bsum | 0x6400) is exact FP16 (1024 + bsum).
// Subtracting 1534.0h (0x65FE) yields exact FP16 (bsum - 510).
__device__ __forceinline__ uint32_t mg_mul1_pair_centered_h2(uint32_t s_lo, uint32_t s_hi) {
    const uint32_t p0 = (s_lo & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t p1 = (s_hi & 0xFFFFu) * 0x83DCD12Du;
    uint32_t b0, b1;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(b0) : "r"(p0));
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(b1) : "r"(p1));
    const uint32_t raw = (b0 | 0x6400u) | ((b1 | 0x6400u) << 16);
    const uint32_t kSub = 0x65FE65FEu;
    uint32_t out;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(kSub));
    return out;
}

template <int HALF_BITS, int J>
__device__ __forceinline__ uint32_t mg_exl3_read_state(
    const uint32_t* __restrict__ sm_warp, int lane
) {
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    const int idx = lane * 8 + J;
    int end_bit;
    if constexpr ((HALF_BITS & 1) == 1) {
        constexpr int ka = HALF_BITS / 2;
        const int pair = idx >> 1;
        end_bit = ((idx & 1) == 0 ? (pair * HALF_BITS + ka) : ((pair + 1) * HALF_BITS))
                  + 128 * HALF_BITS;
    } else {
        constexpr int bits = HALF_BITS / 2;
        end_bit = (idx + 257) * bits;
    }
    const int start_bit = end_bit - 16;
    const int lw_raw = (end_bit - 1) >> 5;
    const int fw_raw = start_bit >> 5;
    const int fw = (fw_raw >= WIDTH_U32) ? (fw_raw - WIDTH_U32) : fw_raw;
    const int lw = (lw_raw >= WIDTH_U32) ? (lw_raw - WIDTH_U32) : lw_raw;
    const int sh = (lw_raw << 5) + 32 - end_bit;
    return __funnelshift_r(sm_warp[lw], sm_warp[fw], sh);
}

__device__ __forceinline__ void mg_fwht128_warp(float v[4]) {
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

__device__ __forceinline__ bool mg_better_vk(float va, uint32_t ka, float vb, uint32_t kb) {
    return ka != kNoneId && (kb == kNoneId || va > vb || (va == vb && ka < kb));
}

}  // namespace

// ============================================================================
// 1-bit sign weight packing (BF16 fallback layout and coalesced Hadamard-128 EXL3 layout)
// ============================================================================

// Pack row-major BF16 W [V, K] into m16n8k32 1-bit sign tiles [n_rt, n_groups, 32] uint4.
// Grid: dim3(n_rt, n_groups), Block: dim3(32).
extern "C" __global__ __launch_bounds__(32)
void mg_lm_head_pack_1bit_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint4* __restrict__ head_1b,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t n_groups
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const __nv_bfloat16* row0 = (r0 < vocab) ? (w_bf16 + static_cast<uint64_t>(r0) * hidden + g * 256u) : nullptr;
    const __nv_bfloat16* row1 = (r1 < vocab) ? (w_bf16 + static_cast<uint64_t>(r1) * hidden + g * 256u) : nullptr;

    uint16_t m[8];
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t k0 = s * 32u + tig * 4u;
        const uint32_t k1 = k0 + 16u;
        uint16_t ms = 0u;
        if (row0 != nullptr) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (__bfloat162float(row0[k0 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << j);
                if (__bfloat162float(row0[k1 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (8u + j));
            }
        }
        if (row1 != nullptr) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (__bfloat162float(row1[k0 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (4u + j));
                if (__bfloat162float(row1[k1 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (12u + j));
            }
        }
        m[s] = ms;
    }
    head_1b[(static_cast<uint64_t>(rt) * n_groups + g) * 32u + lane] = make_uint4(
        static_cast<uint32_t>(m[0]) | (static_cast<uint32_t>(m[1]) << 16),
        static_cast<uint32_t>(m[2]) | (static_cast<uint32_t>(m[3]) << 16),
        static_cast<uint32_t>(m[4]) | (static_cast<uint32_t>(m[5]) << 16),
        static_cast<uint32_t>(m[6]) | (static_cast<uint32_t>(m[7]) << 16));
}

// Pack a streaming chunk of BF16 rows [n_blks_chunk * 128, K] starting at Hadamard-128 block
// blk_offset into coalesced layout [n_blks_total, n_groups, 8, 32] uint4.
// Grid: dim3(n_blks_chunk, n_groups), Block: dim3(256) (8 warps = 8 16-row tiles per block).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_pack_1bit_coalesced_kernel(
    const __nv_bfloat16* __restrict__ w_chunk_bf16,
    uint4* __restrict__ head_1b_coal,
    uint32_t blk_offset,
    uint32_t n_blks_chunk,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t n_groups
) {
    const uint32_t blk_rel = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (blk_rel >= n_blks_chunk || g >= n_groups) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t blk_abs = blk_offset + blk_rel;
    const uint32_t r0_local = blk_rel * 128u + warp * 16u + grp;
    const uint32_t r1_local = r0_local + 8u;
    const uint32_t r0_abs = blk_abs * 128u + warp * 16u + grp;
    const uint32_t r1_abs = r0_abs + 8u;

    const __nv_bfloat16* row0 = (r0_abs < vocab) ? (w_chunk_bf16 + static_cast<uint64_t>(r0_local) * hidden + g * 256u) : nullptr;
    const __nv_bfloat16* row1 = (r1_abs < vocab) ? (w_chunk_bf16 + static_cast<uint64_t>(r1_local) * hidden + g * 256u) : nullptr;

    uint16_t m[8];
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t k0 = s * 32u + tig * 4u;
        const uint32_t k1 = k0 + 16u;
        uint16_t ms = 0u;
        if (row0 != nullptr) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (__bfloat162float(row0[k0 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << j);
                if (__bfloat162float(row0[k1 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (8u + j));
            }
        }
        if (row1 != nullptr) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (__bfloat162float(row1[k0 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (4u + j));
                if (__bfloat162float(row1[k1 + j]) >= 0.0f) ms |= static_cast<uint16_t>(1u << (12u + j));
            }
        }
        m[s] = ms;
    }
    const uint64_t dst_idx = ((static_cast<uint64_t>(blk_abs) * n_groups + g) * 8u + warp) * 32u + lane;
    head_1b_coal[dst_idx] = make_uint4(
        static_cast<uint32_t>(m[0]) | (static_cast<uint32_t>(m[1]) << 16),
        static_cast<uint32_t>(m[2]) | (static_cast<uint32_t>(m[3]) << 16),
        static_cast<uint32_t>(m[4]) | (static_cast<uint32_t>(m[5]) << 16),
        static_cast<uint32_t>(m[6]) | (static_cast<uint32_t>(m[7]) << 16));
}

// ============================================================================
// Zero-copy EXL3 MUL1 two-stage draft shortlist pipeline (Stages 0..4)
// ============================================================================

// Stage 0 (EXL3): fused BF16 -> INT8 activation quant + H128(x * suh) -> FP16 + sum(x_rot).
// Grid: dim3(n_tok), Block: dim3(256).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_prep_exl3_act_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const half* __restrict__ suh,
    int8_t* __restrict__ x_i8,
    half* __restrict__ x_rot_f16,
    float* __restrict__ sum_x_rot,
    uint32_t hidden
) {
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const __nv_bfloat16* row = x_bf16 + static_cast<uint64_t>(t) * hidden;
    half* rot_out = x_rot_f16 + static_cast<uint64_t>(t) * hidden;
    int8_t* i8_out = x_i8 + static_cast<uint64_t>(t) * hidden;

    const uint32_t n_hblks = hidden >> 7;
    float local_max = 0.0f;
    float local_sum = 0.0f;
    for (uint32_t blk = warp; blk < n_hblks; blk += 8u) {
        const uint32_t col = (blk << 7) + (lane << 2);
        const uint2 xr = *reinterpret_cast<const uint2*>(row + col);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + col);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const half2* sp = reinterpret_cast<const half2*>(&sr);
        const float2 xf0 = __bfloat1622float2(xp[0]);
        const float2 xf1 = __bfloat1622float2(xp[1]);
        const float2 sf0 = __half22float2(sp[0]);
        const float2 sf1 = __half22float2(sp[1]);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(xf0.x), fabsf(xf0.y)),
                                           fmaxf(fabsf(xf1.x), fabsf(xf1.y))));
        float v[4] = {xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y};
        mg_fwht128_warp(v);
        const half2 h0 = __floats2half2_rn(v[0], v[1]);
        const half2 h1 = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(rot_out + col) = u;
        const float2 r0 = __half22float2(h0);
        const float2 r1 = __half22float2(h1);
        local_sum += (r0.x + r0.y) + (r1.x + r1.y);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, o));
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, o);
    }
    if (lane == 0u) {
        sm_max[warp] = local_max;
        sm_sum[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0u) {
        float mv = (lane < 8u) ? sm_max[lane] : 0.0f;
        float sv = (lane < 8u) ? sm_sum[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, o);
        }
        if (lane == 0u) {
            sm_max[0] = mv;
            sum_x_rot[t] = sv;
        }
    }
    __syncthreads();
    const float inv_scale = (sm_max[0] > 1e-8f) ? (127.0f / sm_max[0]) : 0.0f;

    const uint32_t h8 = hidden >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    uint2* out8 = reinterpret_cast<uint2*>(i8_out);
    for (uint32_t i = tid; i < h8; i += 256u) {
        const uint4 v = row8[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        int8_t q[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            q[k * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.x * inv_scale))));
            q[k * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.y * inv_scale))));
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>(static_cast<uint8_t>(q[0]))
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[1])) << 8)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[2])) << 16)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[3])) << 24);
        packed.y = static_cast<uint32_t>(static_cast<uint8_t>(q[4]))
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[5])) << 8)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[6])) << 16)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[7])) << 24);
        out8[i] = packed;
    }
}

// Stage 1 (EXL3, 4-warp for NTG=1,2): coalesced 1-bit screening with 2x sm.b reuse and inline
// Hadamard-128 block-max reduction. Grid: dim3(n_blks, cdiv(n_tok, NTG * 8)), Block: dim3(128).
template <int NTG>
__device__ __forceinline__ void mg_lm_head_1b_coarse_blkmax_4w_impl(
    const uint4* __restrict__ head_1b_coal,
    const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ blk_max_i32,
    uint32_t n_blks,
    uint32_t vocab,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t hidden
) {
    if (n_groups == 0u) return;
    constexpr uint32_t kTokTile = static_cast<uint32_t>(NTG * 8);
    union Smem {
        uint32_t b[2][kTokTile][65];
        int32_t wmax[4][kTokTile];
    };
    __shared__ Smem sm;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t blk = blockIdx.x;
    const uint32_t tok_base = blockIdx.y * kTokTile;
    const uint32_t tok_cnt = (tok_base < n_tok) ? min(kTokTile, n_tok - tok_base) : 0u;
    if (tok_cnt == 0u || blk >= n_blks) return;

    const uint4* wp = head_1b_coal + (static_cast<uint64_t>(blk) * n_groups * 8u + warp * 2u) * 32u + lane;
    uint4 wa0 = mg_ld_cs_u4(wp);
    uint4 wb0 = mg_ld_cs_u4(wp + 32u);

    auto load_b = [&](uint32_t buf, uint32_t g) {
        constexpr uint32_t kU4Elems = kTokTile * 16u;
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kU4Elems; i += 128u) {
            const uint32_t tk = i >> 4;
            const uint32_t u4 = i & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tok_cnt) {
                const uint64_t off = static_cast<uint64_t>(tok_base + tk) * hidden + g * 256u + u4 * 16u;
                v = *reinterpret_cast<const uint4*>(x_i8 + off);
            }
            const uint32_t wbase = u4 * 4u;
            sm.b[buf][tk][wbase + 0u] = v.x;
            sm.b[buf][tk][wbase + 1u] = v.y;
            sm.b[buf][tk][wbase + 2u] = v.z;
            sm.b[buf][tk][wbase + 3u] = v.w;
        }
    };
    load_b(0u, 0u);
    __syncthreads();

    int32_t ca[NTG][4], cb[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        ca[tg][0] = 0; ca[tg][1] = 0; ca[tg][2] = 0; ca[tg][3] = 0;
        cb[tg][0] = 0; cb[tg][1] = 0; cb[tg][2] = 0; cb[tg][3] = 0;
    }

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 wa1 = wa0, wb1 = wb0;
        if (g + 1u < n_groups) {
            load_b(nxt, g + 1u);
            wa1 = mg_ld_cs_u4(wp + (g + 1u) * 256u);
            wb1 = mg_ld_cs_u4(wp + (g + 1u) * 256u + 32u);
        }
        const uint32_t wwa[4] = {wa0.x, wa0.y, wa0.z, wa0.w};
        const uint32_t wwb[4] = {wb0.x, wb0.y, wb0.z, wb0.w};
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t wpa = wwa[s >> 1];
            const uint32_t msa = (s & 1u) ? (wpa >> 16) : wpa;
            const uint32_t ava[4] = {
                mg_spread1_pm1(msa), mg_spread1_pm1(msa >> 4),
                mg_spread1_pm1(msa >> 8), mg_spread1_pm1(msa >> 12)
            };
            const uint32_t wpb = wwb[s >> 1];
            const uint32_t msb = (s & 1u) ? (wpb >> 16) : wpb;
            const uint32_t avb[4] = {
                mg_spread1_pm1(msb), mg_spread1_pm1(msb >> 4),
                mg_spread1_pm1(msb >> 8), mg_spread1_pm1(msb >> 12)
            };
            const uint32_t b_off0 = s * 8u + tig;
            const uint32_t b_off1 = b_off0 + 4u;
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tk = static_cast<uint32_t>(tg) * 8u + grp;
                const uint32_t b0 = sm.b[cur][tk][b_off0];
                const uint32_t b1 = sm.b[cur][tk][b_off1];
                mg_mma_s8_m16n8k32(ca[tg], ava, b0, b1);
                mg_mma_s8_m16n8k32(cb[tg], avb, b0, b1);
            }
        }
        wa0 = wa1;
        wb0 = wb1;
        if (g + 1u < n_groups) __syncthreads();
    }

    const uint32_t ra0 = blk * 128u + warp * 32u + grp;
    const uint32_t ra1 = ra0 + 8u;
    const uint32_t rb0 = ra0 + 16u;
    const uint32_t rb1 = ra0 + 24u;
    __syncthreads();
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        int32_t ma = max(
            max(ra0 < vocab ? ca[tg][0] : -0x7FFFFFFF, ra1 < vocab ? ca[tg][2] : -0x7FFFFFFF),
            max(rb0 < vocab ? cb[tg][0] : -0x7FFFFFFF, rb1 < vocab ? cb[tg][2] : -0x7FFFFFFF));
        int32_t mb = max(
            max(ra0 < vocab ? ca[tg][1] : -0x7FFFFFFF, ra1 < vocab ? ca[tg][3] : -0x7FFFFFFF),
            max(rb0 < vocab ? cb[tg][1] : -0x7FFFFFFF, rb1 < vocab ? cb[tg][3] : -0x7FFFFFFF));
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
        if (grp == 0u) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            sm.wmax[warp][ta] = ma;
            sm.wmax[warp][ta + 1u] = mb;
        }
    }
    __syncthreads();
    if (warp == 0u && lane < tok_cnt) {
        int32_t best = max(max(sm.wmax[0][lane], sm.wmax[1][lane]),
                           max(sm.wmax[2][lane], sm.wmax[3][lane]));
        blk_max_i32[static_cast<uint64_t>(tok_base + lane) * n_blks + blk] = best;
    }
}

// Stage 1 (EXL3, 8-warp for NTG=4): zero-spill coalesced 1-bit screening for large batches (n_tok > 16).
// Grid: dim3(n_blks, cdiv(n_tok, 32)), Block: dim3(256).
template <int NTG>
__device__ __forceinline__ void mg_lm_head_1b_coarse_blkmax_8w_impl(
    const uint4* __restrict__ head_1b_coal,
    const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ blk_max_i32,
    uint32_t n_blks,
    uint32_t vocab,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t hidden
) {
    if (n_groups == 0u) return;
    constexpr uint32_t kTokTile = static_cast<uint32_t>(NTG * 8);
    union Smem {
        uint32_t b[2][kTokTile][65];
        int32_t wmax[8][kTokTile];
    };
    __shared__ Smem sm;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t blk = blockIdx.x;
    const uint32_t tok_base = blockIdx.y * kTokTile;
    const uint32_t tok_cnt = (tok_base < n_tok) ? min(kTokTile, n_tok - tok_base) : 0u;
    if (tok_cnt == 0u || blk >= n_blks) return;

    const uint4* wp = head_1b_coal + (static_cast<uint64_t>(blk) * n_groups * 8u + warp) * 32u + lane;
    uint4 w0 = mg_ld_cs_u4(wp);
    uint4 w1 = (1u < n_groups) ? mg_ld_cs_u4(wp + 256u) : w0;

    auto load_b = [&](uint32_t buf, uint32_t g) {
        constexpr uint32_t kU4Elems = kTokTile * 16u;
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kU4Elems; i += 256u) {
            const uint32_t tk = i >> 4;
            const uint32_t u4 = i & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tok_cnt) {
                const uint64_t off = static_cast<uint64_t>(tok_base + tk) * hidden + g * 256u + u4 * 16u;
                v = *reinterpret_cast<const uint4*>(x_i8 + off);
            }
            const uint32_t wbase = u4 * 4u;
            sm.b[buf][tk][wbase + 0u] = v.x;
            sm.b[buf][tk][wbase + 1u] = v.y;
            sm.b[buf][tk][wbase + 2u] = v.z;
            sm.b[buf][tk][wbase + 3u] = v.w;
        }
    };
    load_b(0u, 0u);
    __syncthreads();

    int32_t c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
    }

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint4 w2 = (g + 2u < n_groups) ? mg_ld_cs_u4(wp + (g + 2u) * 256u) : w1;
        if (g + 1u < n_groups) load_b(nxt, g + 1u);
        const uint32_t ww[4] = {w0.x, w0.y, w0.z, w0.w};
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t wpair = ww[s >> 1];
            const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
            const uint32_t av[4] = {
                mg_spread1_pm1(ms), mg_spread1_pm1(ms >> 4),
                mg_spread1_pm1(ms >> 8), mg_spread1_pm1(ms >> 12)
            };
            const uint32_t b_off0 = s * 8u + tig;
            const uint32_t b_off1 = b_off0 + 4u;
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tk = static_cast<uint32_t>(tg) * 8u + grp;
                mg_mma_s8_m16n8k32(c[tg], av, sm.b[cur][tk][b_off0], sm.b[cur][tk][b_off1]);
            }
        }
        w0 = w1;
        w1 = w2;
        if (g + 1u < n_groups) __syncthreads();
    }

    const uint32_t row_lo = blk * 128u + warp * 16u + grp;
    const uint32_t row_hi = row_lo + 8u;
    const bool valid_lo = row_lo < vocab;
    const bool valid_hi = row_hi < vocab;

    __syncthreads();
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        int32_t ma = max(valid_lo ? c[tg][0] : -0x7FFFFFFF, valid_hi ? c[tg][2] : -0x7FFFFFFF);
        int32_t mb = max(valid_lo ? c[tg][1] : -0x7FFFFFFF, valid_hi ? c[tg][3] : -0x7FFFFFFF);
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
        ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
        if (grp == 0u) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            sm.wmax[warp][ta] = ma;
            sm.wmax[warp][ta + 1u] = mb;
        }
    }
    __syncthreads();
    if (warp == 0u && lane < tok_cnt) {
        int32_t best = sm.wmax[0][lane];
        #pragma unroll
        for (int w = 1; w < 8; ++w) best = max(best, sm.wmax[w][lane]);
        blk_max_i32[static_cast<uint64_t>(tok_base + lane) * n_blks + blk] = best;
    }
}

extern "C" __global__ __launch_bounds__(128)
void mg_lm_head_1b_coarse_blkmax_ntg1(
    const uint4* __restrict__ head_1b_coal, const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ blk_max_i32,
    uint32_t n_blks, uint32_t vocab, uint32_t n_groups, uint32_t n_tok, uint32_t hidden
) {
    mg_lm_head_1b_coarse_blkmax_4w_impl<1>(
        head_1b_coal, x_i8, blk_max_i32, n_blks, vocab, n_groups, n_tok, hidden);
}

extern "C" __global__ __launch_bounds__(128)
void mg_lm_head_1b_coarse_blkmax_ntg2(
    const uint4* __restrict__ head_1b_coal, const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ blk_max_i32,
    uint32_t n_blks, uint32_t vocab, uint32_t n_groups, uint32_t n_tok, uint32_t hidden
) {
    mg_lm_head_1b_coarse_blkmax_4w_impl<2>(
        head_1b_coal, x_i8, blk_max_i32, n_blks, vocab, n_groups, n_tok, hidden);
}

extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_1b_coarse_blkmax_ntg4(
    const uint4* __restrict__ head_1b_coal, const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ blk_max_i32,
    uint32_t n_blks, uint32_t vocab, uint32_t n_groups, uint32_t n_tok, uint32_t hidden
) {
    mg_lm_head_1b_coarse_blkmax_8w_impl<4>(
        head_1b_coal, x_i8, blk_max_i32, n_blks, vocab, n_groups, n_tok, hidden);
}

// Stage 2 (EXL3): Select u_target unique Hadamard-128 blocks per 16-token M-tile.
// Guarantees every token's coarse Top-1 and Top-2 blocks and fills remaining slots by
// max z-score across the tile. Grid: dim3(m_blks), Block: dim3(512).
extern "C" __global__ __launch_bounds__(512)
void mg_lm_head_select_union_blocks_kernel(
    const int32_t* __restrict__ blk_max_i32,
    uint32_t* __restrict__ union_blks,
    uint32_t n_tok,
    uint32_t n_blks,
    uint32_t u_target
) {
    __shared__ uint32_t sm_best_q[kMaxUnionBlks];
    __shared__ uint32_t sm_hist[512];
    __shared__ uint32_t sm_warp_tot[16];
    __shared__ uint32_t sm_sub_hist[128];
    __shared__ uint32_t sm_sub_wt[4];
    __shared__ uint32_t s_tb, s_cum, s_rem, s_above;
    __shared__ uint32_t s_stb, s_scum, s_srem, s_sabove, s_seq;

    const uint32_t m_blk = blockIdx.x;
    const uint32_t m_base = m_blk << 4;
    const uint32_t eff_m = (m_base < n_tok) ? min(16u, n_tok - m_base) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t* out = union_blks + static_cast<uint64_t>(m_blk) * u_target;

    if (n_blks <= u_target) {
        for (uint32_t i = tid; i < u_target; i += 512u) {
            out[i] = (i < n_blks) ? i : kNoneId;
        }
        return;
    }

    for (uint32_t b = tid; b < n_blks; b += 512u) sm_best_q[b] = 0u;
    sm_hist[tid] = 0u;
    if (tid < 128u) sm_sub_hist[tid] = 0u;
    __syncthreads();

    if (warp < eff_m) {
        const int32_t* row = blk_max_i32 + static_cast<uint64_t>(m_base + warp) * n_blks;
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int32_t top1_v = -0x7FFFFFFF;
        int32_t top2_v = -0x7FFFFFFF;
        uint32_t top1_b = kNoneId;
        uint32_t top2_b = kNoneId;
        for (uint32_t b = lane; b < n_blks; b += 32u) {
            const int32_t v = row[b];
            const float fv = static_cast<float>(v);
            sum += fv;
            sum_sq += fv * fv;
            if (v > top1_v) {
                top2_v = top1_v; top2_b = top1_b;
                top1_v = v; top1_b = b;
            } else if (v > top2_v) {
                top2_v = v; top2_b = b;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, o);
        }
        int32_t g1_v = top1_v;
        uint32_t g1_b = top1_b;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, g1_v, o);
            const uint32_t ob = __shfl_xor_sync(0xFFFFFFFFu, g1_b, o);
            if (ov > g1_v || (ov == g1_v && ob < g1_b)) {
                g1_v = ov; g1_b = ob;
            }
        }
        int32_t g2_v = (top1_b == g1_b) ? top2_v : top1_v;
        uint32_t g2_b = (top1_b == g1_b) ? top2_b : top1_b;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, g2_v, o);
            const uint32_t ob = __shfl_xor_sync(0xFFFFFFFFu, g2_b, o);
            if (ov > g2_v || (ov == g2_v && ob < g2_b)) {
                g2_v = ov; g2_b = ob;
            }
        }

        const float inv_n = 1.0f / static_cast<float>(n_blks);
        const float mean = sum * inv_n;
        const float inv_std = rsqrtf(fmaxf(sum_sq * inv_n - mean * mean, 1e-4f));
        for (uint32_t b = lane; b < n_blks; b += 32u) {
            const float z = (static_cast<float>(row[b]) - mean) * inv_std;
            const int32_t qz = max(0, min(32767, __float2int_rn((z + 4.0f) * 1024.0f)));
            uint32_t q = static_cast<uint32_t>(qz);
            if (b == g1_b) {
                q = 49152u + (static_cast<uint32_t>(qz) >> 1);
            } else if (b == g2_b) {
                q = 32768u + (static_cast<uint32_t>(qz) >> 1);
            }
            atomicMax(&sm_best_q[b], q);
        }
    }
    __syncthreads();

    for (uint32_t b = tid; b < n_blks; b += 512u) {
        atomicAdd(&sm_hist[sm_best_q[b] >> 7], 1u);
    }
    __syncthreads();

    const uint32_t rev_bin = 511u - tid;
    const uint32_t my_cnt = sm_hist[rev_bin];
    uint32_t ws = my_cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, ws, o);
        if (lane >= static_cast<uint32_t>(o)) ws += v;
    }
    if (lane == 31u) sm_warp_tot[warp] = ws;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = (lane < 16u) ? sm_warp_tot[lane] : 0u;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, o);
            if (lane >= static_cast<uint32_t>(o)) wt += v;
        }
        if (lane < 16u) sm_warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t incl = (warp > 0u ? sm_warp_tot[warp - 1u] : 0u) + ws;
    const uint32_t excl = incl - my_cnt;
    if (excl < u_target && incl >= u_target) {
        s_tb = rev_bin;
        s_cum = excl;
        s_rem = u_target - excl;
        s_above = 0u;
    }
    __syncthreads();

    const uint32_t tb = s_tb;
    const uint32_t ca = s_cum;
    const uint32_t rm = s_rem;
    for (uint32_t b = tid; b < n_blks; b += 512u) {
        const uint32_t q = sm_best_q[b];
        const uint32_t hb = q >> 7;
        if (hb > tb) {
            out[atomicAdd(&s_above, 1u)] = b;
        } else if (hb == tb) {
            atomicAdd(&sm_sub_hist[q & 127u], 1u);
        }
    }
    __syncthreads();

    uint32_t srev = 0u;
    uint32_t scnt = 0u;
    uint32_t sws = 0u;
    if (tid < 128u) {
        srev = 127u - tid;
        scnt = sm_sub_hist[srev];
        sws = scnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, sws, o);
            if (lane >= static_cast<uint32_t>(o)) sws += v;
        }
        if (lane == 31u) sm_sub_wt[warp] = sws;
    }
    __syncthreads();
    if (tid < 128u) {
        const uint32_t base = (warp > 0u ? sm_sub_wt[0] : 0u)
                            + (warp > 1u ? sm_sub_wt[1] : 0u)
                            + (warp > 2u ? sm_sub_wt[2] : 0u);
        const uint32_t sincl = base + sws;
        const uint32_t sexcl = sincl - scnt;
        if (sexcl < rm && sincl >= rm) {
            s_stb = srev;
            s_scum = sexcl;
            s_srem = rm - sexcl;
            s_sabove = 0u;
            s_seq = 0u;
        }
    }
    __syncthreads();

    const uint32_t stb = s_stb;
    const uint32_t sca = s_scum;
    const uint32_t srm = s_srem;
    for (uint32_t b = tid; b < n_blks; b += 512u) {
        const uint32_t q = sm_best_q[b];
        if ((q >> 7) == tb) {
            const uint32_t lo = q & 127u;
            if (lo > stb) {
                out[ca + atomicAdd(&s_sabove, 1u)] = b;
            } else if (lo == stb) {
                const uint32_t pos = atomicAdd(&s_seq, 1u);
                if (pos < srm) out[ca + sca + pos] = b;
            }
        }
    }
}

// Stage 3a (EXL3): Split-K zero-copy EXL3 MUL1 Tensor Core GEMM over union_blks.
// Grid: dim3(u_target, split_k, m_blks) (u_idx inner for TLB/x_rot L2 locality), Block: dim3(256).
template <int HALF_BITS>
__device__ __forceinline__ void mg_lm_head_refine_exl3_stage1_impl(
    const half* __restrict__ x_rot_f16,
    const uint16_t* __restrict__ trellis,
    const uint32_t* __restrict__ union_blks,
    float* __restrict__ z_tmp,
    uint32_t n_tok,
    uint32_t hidden,
    uint32_t n_blks,
    uint32_t u_target,
    uint32_t split_k
) {
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    constexpr int V4_WORDS = WIDTH_U32 / 4;
    const uint32_t u_idx = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t m_blk = blockIdx.z;
    const uint32_t m_base = m_blk << 4;
    if (m_base >= n_tok || u_idx >= u_target || sp >= split_k) return;
    const uint32_t eff_m = min(16u, n_tok - m_base);
    const uint32_t blk = union_blks[static_cast<uint64_t>(m_blk) * u_target + u_idx];
    if (blk >= n_blks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t r = lane & 3u;
    const uint32_t k_tiles = hidden >> 4;
    const uint32_t n_tiles = n_blks << 3;

    const uint32_t kt_per = (k_tiles + split_k - 1u) / split_k;
    const uint32_t kt_begin = sp * kt_per;
    const uint32_t kt_end = min(k_tiles, kt_begin + kt_per);

    const uint32_t n_tile = (blk << 3) + warp;
    const half* x_base = x_rot_f16 + static_cast<uint64_t>(m_base) * hidden;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const uint64_t kt_stride = static_cast<uint64_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<uint64_t>(n_tile) * WIDTH_U32;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (HALF_BITS == 8) {
        const uint32_t prev_lane = (lane - 1u) & 31u;
        const uint32_t* lp = tile_ptr + static_cast<uint64_t>(kt_begin) * kt_stride + lane;
        uint32_t w_pref = (kt_begin < kt_end) ? mg_ld_cs_u32(lp) : 0u;
        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
            const uint32_t w_cur = w_pref;
            if (kt + 1u < kt_end) {
                lp += kt_stride;
                w_pref = mg_ld_cs_u32(lp);
            }
            const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
            const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);
            const uint32_t c0 = (kt << 4) + (r << 1);
            uint32_t a[4] = {0u, 0u, 0u, 0u};
            if (g < eff_m) {
                const half* xp0 = x_base + static_cast<uint64_t>(g) * hidden + c0;
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8u));
            }
            if (g + 8u < eff_m) {
                const half* xp1 = x_base + static_cast<uint64_t>(g + 8u) * hidden + c0;
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8u));
            }
            const uint32_t b_lo[2] = {
                mg_mul1_pair_centered_h2(w_lo >> 12, w_lo >> 8),
                mg_mul1_pair_centered_h2(w_lo >> 4,  w_lo),
            };
            mg_mma_f16_m16n8k16(d_lo, a, b_lo, d_lo);
            const uint32_t b_hi[2] = {
                mg_mul1_pair_centered_h2(w_cur >> 12, w_cur >> 8),
                mg_mul1_pair_centered_h2(w_cur >> 4,  w_cur),
            };
            mg_mma_f16_m16n8k16(d_hi, a, b_hi, d_hi);
        }
    } else {
        __shared__ uint32_t sm_t[8][WIDTH_U32];
        uint32_t* sm_w = sm_t[warp];
        uint4 pref = {};
        if (kt_begin < kt_end && lane < static_cast<uint32_t>(V4_WORDS)) {
            const uint32_t* p0 = tile_ptr + static_cast<uint64_t>(kt_begin) * kt_stride;
            pref = mg_ld_cs_u4(reinterpret_cast<const uint4*>(p0) + lane);
        }
        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
            if (lane < static_cast<uint32_t>(V4_WORDS)) {
                reinterpret_cast<uint4*>(sm_w)[lane] = pref;
            }
            if (kt + 1u < kt_end && lane < static_cast<uint32_t>(V4_WORDS)) {
                const uint32_t* pn = tile_ptr + static_cast<uint64_t>(kt + 1u) * kt_stride;
                pref = mg_ld_cs_u4(reinterpret_cast<const uint4*>(pn) + lane);
            }
            __syncwarp();
            const uint32_t c0 = (kt << 4) + (r << 1);
            uint32_t a[4] = {0u, 0u, 0u, 0u};
            if (g < eff_m) {
                const half* xp0 = x_base + static_cast<uint64_t>(g) * hidden + c0;
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8u));
            }
            if (g + 8u < eff_m) {
                const half* xp1 = x_base + static_cast<uint64_t>(g + 8u) * hidden + c0;
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8u));
            }
            const uint32_t b_lo[2] = {
                mg_mul1_pair_centered_h2(mg_exl3_read_state<HALF_BITS, 0>(sm_w, lane),
                                         mg_exl3_read_state<HALF_BITS, 1>(sm_w, lane)),
                mg_mul1_pair_centered_h2(mg_exl3_read_state<HALF_BITS, 2>(sm_w, lane),
                                         mg_exl3_read_state<HALF_BITS, 3>(sm_w, lane)),
            };
            mg_mma_f16_m16n8k16(d_lo, a, b_lo, d_lo);
            const uint32_t b_hi[2] = {
                mg_mul1_pair_centered_h2(mg_exl3_read_state<HALF_BITS, 4>(sm_w, lane),
                                         mg_exl3_read_state<HALF_BITS, 5>(sm_w, lane)),
                mg_mul1_pair_centered_h2(mg_exl3_read_state<HALF_BITS, 6>(sm_w, lane),
                                         mg_exl3_read_state<HALF_BITS, 7>(sm_w, lane)),
            };
            mg_mma_f16_m16n8k16(d_hi, a, b_hi, d_hi);
            __syncwarp();
        }
    }

    const uint64_t bu_base = (static_cast<uint64_t>(m_blk) * u_target + u_idx) * 16u;
    const uint32_t col_lo = (warp << 4) + (r << 1);
    const uint32_t col_hi = col_lo + 8u;
    if (g < eff_m) {
        float* dst = z_tmp + ((bu_base + g) * split_k + sp) * 128u;
        dst[col_lo + 0u] = d_lo[0];
        dst[col_lo + 1u] = d_lo[1];
        dst[col_hi + 0u] = d_hi[0];
        dst[col_hi + 1u] = d_hi[1];
    }
    if (g + 8u < eff_m) {
        float* dst = z_tmp + ((bu_base + g + 8u) * split_k + sp) * 128u;
        dst[col_lo + 0u] = d_lo[2];
        dst[col_lo + 1u] = d_lo[3];
        dst[col_hi + 0u] = d_hi[2];
        dst[col_hi + 1u] = d_hi[3];
    }
}

#define MG_DEF_EXL3_REFINE_S1(NAME, HB) \
    extern "C" __global__ __launch_bounds__(256, 4) \
    void NAME( \
        const half* __restrict__ x_rot_f16, \
        const uint16_t* __restrict__ trellis, \
        const uint32_t* __restrict__ union_blks, \
        float* __restrict__ z_tmp, \
        uint32_t n_tok, uint32_t hidden, uint32_t n_blks, uint32_t u_target, uint32_t split_k \
    ) { \
        mg_lm_head_refine_exl3_stage1_impl<HB>( \
            x_rot_f16, trellis, union_blks, z_tmp, n_tok, hidden, n_blks, u_target, split_k); \
    }

MG_DEF_EXL3_REFINE_S1(mg_lm_head_refine_exl3_stage1_k3,   6)
MG_DEF_EXL3_REFINE_S1(mg_lm_head_refine_exl3_stage1_k3p5, 7)
MG_DEF_EXL3_REFINE_S1(mg_lm_head_refine_exl3_stage1_k4,   8)
MG_DEF_EXL3_REFINE_S1(mg_lm_head_refine_exl3_stage1_k5,   10)
MG_DEF_EXL3_REFINE_S1(mg_lm_head_refine_exl3_stage1_k6,   12)

#undef MG_DEF_EXL3_REFINE_S1

// Stage 3b (EXL3): Split-K reduction + inline FWHT128 * svh + exact per-block Top-K extraction.
// Grid: dim3(u_target, m_blks), Block: dim3(256).
extern "C" __global__ __launch_bounds__(256, 4)
void mg_lm_head_refine_exl3_reduce_topk_kernel(
    const float* __restrict__ z_tmp,
    const float* __restrict__ sum_x_rot,
    const half* __restrict__ svh,
    const uint32_t* __restrict__ union_blks,
    float* __restrict__ blk_top_vals,
    uint32_t* __restrict__ blk_top_ids,
    uint32_t n_tok,
    uint32_t vocab,
    uint32_t n_blks,
    uint32_t u_target,
    uint32_t split_k,
    uint32_t top_k,
    float output_multiplier,
    float softcap
) {
    const uint32_t u_idx = blockIdx.x;
    const uint32_t m_blk = blockIdx.y;
    const uint32_t m_base = m_blk << 4;
    if (m_base >= n_tok || u_idx >= u_target) return;
    const uint32_t eff_m = min(16u, n_tok - m_base);
    const uint32_t blk = union_blks[static_cast<uint64_t>(m_blk) * u_target + u_idx];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (blk >= n_blks) {
        for (uint32_t mr = warp; mr < eff_m; mr += 8u) {
            const uint64_t base_out = (static_cast<uint64_t>(m_base + mr) * u_target + u_idx) * top_k;
            for (uint32_t k = lane; k < top_k; k += 32u) {
                blk_top_vals[base_out + k] = -INFINITY;
                blk_top_ids[base_out + k] = kNoneId;
            }
        }
        return;
    }

    const uint32_t col_local = lane << 2;
    const uint32_t col_global = (blk << 7) + col_local;
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sr.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sr.y));
    const float sf[4] = {
        s01.x * output_multiplier, s01.y * output_multiplier,
        s23.x * output_multiplier, s23.y * output_multiplier
    };

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;
    const uint64_t bu_base = (static_cast<uint64_t>(m_blk) * u_target + u_idx) * 16u;

    for (uint32_t mr = warp; mr < eff_m; mr += 8u) {
        const float* base = z_tmp + (bu_base + mr) * split_k * 128u + col_local;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t sp = 0u; sp < split_k; ++sp) {
            const float4 p = *reinterpret_cast<const float4*>(base + static_cast<uint64_t>(sp) * 128u);
            v[0] += p.x;
            v[1] += p.y;
            v[2] += p.z;
            v[3] += p.w;
        }
        const float bias = sum_x_rot[m_base + mr] * kBiasCentered;
        v[0] = v[0] * kInv + bias;
        v[1] = v[1] * kInv + bias;
        v[2] = v[2] * kInv + bias;
        v[3] = v[3] * kInv + bias;
        mg_fwht128_warp(v);

        uint32_t ids[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t row_id = col_global + static_cast<uint32_t>(i);
            if (row_id < vocab) {
                float val = v[i] * sf[i];
                if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
                v[i] = val;
                ids[i] = row_id;
            } else {
                v[i] = -INFINITY;
                ids[i] = kNoneId;
            }
        }
        const uint64_t base_out = (static_cast<uint64_t>(m_base + mr) * u_target + u_idx) * top_k;
        for (uint32_t rk = 0u; rk < top_k; ++rk) {
            float bv = v[0];
            uint32_t bk = ids[0];
            uint32_t bs = 0u;
            #pragma unroll
            for (uint32_t j = 1u; j < 4u; ++j) {
                if (mg_better_vk(v[j], ids[j], bv, bk)) {
                    bv = v[j]; bk = ids[j]; bs = j;
                }
            }
            uint32_t bl = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
                if (mg_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bl = ol;
                }
            }
            if (lane == 0u) {
                blk_top_vals[base_out + rk] = bv;
                blk_top_ids[base_out + rk] = bk;
            }
            if (lane == bl && bk != kNoneId) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (bs == j) { v[j] = -INFINITY; ids[j] = kNoneId; }
                }
            }
        }
    }
}

// Stage 4 (EXL3): Merge U * top_k per-block top-K candidates into final Top-K (FP32, int64).
// Grid: dim3(n_tok), Block: dim3(256).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_merge_blk_topk_kernel(
    const float* __restrict__ blk_top_vals,
    const uint32_t* __restrict__ blk_top_ids,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    uint32_t total_cands,
    uint32_t top_k,
    int32_t vocab_offset
) {
    __shared__ float wval[8 * kMaxShortlistK];
    __shared__ uint32_t wkey[8 * kMaxShortlistK];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* v_in = blk_top_vals + static_cast<uint64_t>(t) * total_cands;
    const uint32_t* k_in = blk_top_ids + static_cast<uint64_t>(t) * total_cands;

    if (total_cands <= 2560u) {
        float v[10];
        uint32_t k[10];
        #pragma unroll
        for (uint32_t j = 0u; j < 10u; ++j) {
            const uint32_t idx = tid + j * 256u;
            v[j] = (idx < total_cands) ? v_in[idx] : -INFINITY;
            k[j] = (idx < total_cands) ? k_in[idx] : kNoneId;
        }
        for (uint32_t r = 0u; r < top_k; ++r) {
            float bv = v[0];
            uint32_t bk = k[0];
            uint32_t bs = 0u;
            #pragma unroll
            for (uint32_t j = 1u; j < 10u; ++j) {
                if (mg_better_vk(v[j], k[j], bv, bk)) {
                    bv = v[j]; bk = k[j]; bs = j;
                }
            }
            uint32_t bl = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
                if (mg_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bl = ol;
                }
            }
            if (lane == 0u) {
                wval[warp * kMaxShortlistK + r] = bv;
                wkey[warp * kMaxShortlistK + r] = bk;
            }
            if (lane == bl && bk != kNoneId) {
                #pragma unroll
                for (uint32_t j = 0u; j < 10u; ++j) {
                    if (bs == j) { v[j] = -INFINITY; k[j] = kNoneId; }
                }
            }
        }
    } else {
        float prev_v = INFINITY;
        uint32_t prev_k = kNoneId;
        for (uint32_t r = 0u; r < top_k; ++r) {
            float bv = -INFINITY;
            uint32_t bk = kNoneId;
            for (uint32_t idx = tid; idx < total_cands; idx += 256u) {
                const float cv = v_in[idx];
                const uint32_t ck = k_in[idx];
                if (ck == kNoneId) continue;
                const bool below_prev = (prev_k == kNoneId)
                    || (cv < prev_v) || (cv == prev_v && ck > prev_k);
                if (below_prev && mg_better_vk(cv, ck, bv, bk)) {
                    bv = cv; bk = ck;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                if (mg_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok;
                }
            }
            if (lane == 0u) {
                wval[warp * kMaxShortlistK + r] = bv;
                wkey[warp * kMaxShortlistK + r] = bk;
            }
            prev_v = bv;
            prev_k = bk;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t total = 8u * top_k;
        float* ov_row = out_vals + static_cast<uint64_t>(t) * top_k;
        int64_t* oi_row = out_ids + static_cast<uint64_t>(t) * top_k;
        for (uint32_t r = 0u; r < top_k; ++r) {
            float bv = -INFINITY;
            uint32_t bk = kNoneId;
            uint32_t bpos = kNoneId;
            for (uint32_t pos = lane; pos < total; pos += 32u) {
                const uint32_t w = pos / top_k;
                const uint32_t idx = w * kMaxShortlistK + (pos - w * top_k);
                const float cv = wval[idx];
                const uint32_t ck = wkey[idx];
                if (mg_better_vk(cv, ck, bv, bk)) {
                    bv = cv; bk = ck; bpos = idx;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                if (mg_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bpos = op;
                }
            }
            if (lane == 0u) {
                ov_row[r] = bv;
                oi_row[r] = (bk == kNoneId) ? -1LL : static_cast<int64_t>(static_cast<int32_t>(bk) + vocab_offset);
                if (bpos != kNoneId) {
                    wval[bpos] = -INFINITY;
                    wkey[bpos] = kNoneId;
                }
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// BF16 fallback two-stage draft shortlist pipeline (non-EXL3 checkpoints)
// ============================================================================

// Per-token symmetric BF16 -> INT8 activation quantization.
// Grid: dim3(T), Block: dim3(256).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_quant_act_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int8_t* __restrict__ x_i8,
    uint32_t hidden
) {
    __shared__ float sm_max[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const __nv_bfloat16* row = x_bf16 + static_cast<uint64_t>(t) * hidden;
    int8_t* out = x_i8 + static_cast<uint64_t>(t) * hidden;

    float local_max = 0.0f;
    const uint32_t h8 = hidden >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (uint32_t i = tid; i < h8; i += 256u) {
        const uint4 v = row8[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, o));
    }
    if (lane == 0u) sm_max[warp] = local_max;
    __syncthreads();

    float row_max = 0.0f;
    if (warp == 0u) {
        float v = (lane < 8u) ? sm_max[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
        }
        if (lane == 0u) sm_max[0] = v;
    }
    __syncthreads();
    row_max = sm_max[0];
    const float inv_scale = (row_max > 1e-8f) ? (127.0f / row_max) : 0.0f;

    uint2* out8 = reinterpret_cast<uint2*>(out);
    for (uint32_t i = tid; i < h8; i += 256u) {
        const uint4 v = row8[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        int8_t q[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            const int32_t q0 = max(-127, min(127, __float2int_rn(f.x * inv_scale)));
            const int32_t q1 = max(-127, min(127, __float2int_rn(f.y * inv_scale)));
            q[k * 2 + 0] = static_cast<int8_t>(q0);
            q[k * 2 + 1] = static_cast<int8_t>(q1);
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>(static_cast<uint8_t>(q[0]))
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[1])) << 8)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[2])) << 16)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[3])) << 24);
        packed.y = static_cast<uint32_t>(static_cast<uint8_t>(q[4]))
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[5])) << 8)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[6])) << 16)
                 | (static_cast<uint32_t>(static_cast<uint8_t>(q[7])) << 24);
        out8[i] = packed;
    }
}

// Stage 1 (BF16 fallback): 1-bit sign(W) x INT8(X) coarse GEMM using mma.sync.aligned.m16n8k32.s8.
// Grid: dim3(cdiv(n_rt, WARPS), cdiv(n_tok, NTG * 8)), Block: dim3(WARPS * 32).
template <int NTG, int WARPS>
__device__ __forceinline__ void mg_lm_head_1b_coarse_impl(
    const uint4* __restrict__ head_1b,
    const int8_t* __restrict__ x_i8,
    int16_t* __restrict__ coarse_i16,
    uint32_t n_rt,
    uint32_t vocab,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t hidden,
    int shift
) {
    if (n_groups == 0u) return;
    constexpr uint32_t kTokTile = static_cast<uint32_t>(NTG * 8);
    union Smem {
        uint32_t b[2][kTokTile][65];
        int16_t out[kTokTile][WARPS * 16];
    };
    __shared__ Smem sm;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    const uint32_t tok_base = blockIdx.y * kTokTile;
    const uint32_t tok_cnt = (tok_base < n_tok) ? min(kTokTile, n_tok - tok_base) : 0u;
    if (tok_cnt == 0u) return;

    const bool live = rt < n_rt;
    const uint4* wp = head_1b + static_cast<uint64_t>(rt) * n_groups * 32u + lane;

    uint4 w0 = live ? mg_ld_cs_u4(wp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = (live && 1u < n_groups) ? mg_ld_cs_u4(wp + 32u) : w0;

    auto load_b = [&](uint32_t buf, uint32_t g) {
        constexpr uint32_t kU4Elems = kTokTile * 16u;
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kU4Elems; i += static_cast<uint32_t>(WARPS * 32)) {
            const uint32_t tk = i >> 4;
            const uint32_t u4 = i & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tok_cnt) {
                const uint64_t off = static_cast<uint64_t>(tok_base + tk) * hidden + g * 256u + u4 * 16u;
                v = *reinterpret_cast<const uint4*>(x_i8 + off);
            }
            const uint32_t wbase = u4 * 4u;
            sm.b[buf][tk][wbase + 0u] = v.x;
            sm.b[buf][tk][wbase + 1u] = v.y;
            sm.b[buf][tk][wbase + 2u] = v.z;
            sm.b[buf][tk][wbase + 3u] = v.w;
        }
    };

    load_b(0u, 0u);
    __syncthreads();

    int32_t c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
    }

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint4 w2 = (live && g + 2u < n_groups) ? mg_ld_cs_u4(wp + (g + 2u) * 32u) : w1;
        if (g + 1u < n_groups) {
            load_b(nxt, g + 1u);
        }
        if (live) {
            const uint32_t ww[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t wpair = ww[s >> 1];
                const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
                const uint32_t av[4] = {
                    mg_spread1_pm1(ms),
                    mg_spread1_pm1(ms >> 4),
                    mg_spread1_pm1(ms >> 8),
                    mg_spread1_pm1(ms >> 12)
                };
                const uint32_t b_off0 = s * 8u + tig;
                const uint32_t b_off1 = b_off0 + 4u;
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tk = static_cast<uint32_t>(tg) * 8u + grp;
                    const uint32_t b0 = sm.b[cur][tk][b_off0];
                    const uint32_t b1 = sm.b[cur][tk][b_off1];
                    mg_mma_s8_m16n8k32(c[tg], av, b0, b1);
                }
            }
        }
        w0 = w1;
        w1 = w2;
        if (g + 1u < n_groups) {
            __syncthreads();
        }
    }

    __syncthreads();
    if (live) {
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t tk = (i & 1) ? tb : ta;
                const uint32_t rr = warp * 16u + grp + (i >= 2 ? 8u : 0u);
                const int32_t q = max(-32768, min(32767, c[tg][i] >> shift));
                sm.out[tk][rr] = static_cast<int16_t>(q);
            }
        }
    }
    __syncthreads();

    const uint32_t row0 = blockIdx.x * static_cast<uint32_t>(WARPS) * 16u;
    constexpr uint32_t kPairs = static_cast<uint32_t>(WARPS) * 8u;
    const uint32_t total_pairs = tok_cnt * kPairs;
    const bool even_vocab = (vocab & 1u) == 0u;
    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += static_cast<uint32_t>(WARPS * 32)) {
        const uint32_t tk = idx / kPairs;
        const uint32_t p = idx - tk * kPairs;
        const uint32_t r = row0 + p * 2u;
        const uint32_t tok = tok_base + tk;
        const int16_t q0 = sm.out[tk][p * 2u];
        const int16_t q1 = sm.out[tk][p * 2u + 1u];
        if (r + 1u < vocab && even_vocab) {
            const uint32_t v32 = static_cast<uint32_t>(static_cast<uint16_t>(q0))
                               | (static_cast<uint32_t>(static_cast<uint16_t>(q1)) << 16);
            *reinterpret_cast<uint32_t*>(coarse_i16 + static_cast<uint64_t>(tok) * vocab + r) = v32;
        } else {
            if (r < vocab) coarse_i16[static_cast<uint64_t>(tok) * vocab + r] = q0;
            if (r + 1u < vocab) coarse_i16[static_cast<uint64_t>(tok) * vocab + r + 1u] = q1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_1b_coarse_ntg1(
    const uint4* __restrict__ head_1b, const int8_t* __restrict__ x_i8,
    int16_t* __restrict__ coarse_i16,
    uint32_t n_rt, uint32_t vocab,
    uint32_t n_groups, uint32_t n_tok, uint32_t hidden, int shift
) {
    mg_lm_head_1b_coarse_impl<1, 8>(
        head_1b, x_i8, coarse_i16,
        n_rt, vocab, n_groups, n_tok, hidden, shift);
}

extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_1b_coarse_ntg2(
    const uint4* __restrict__ head_1b, const int8_t* __restrict__ x_i8,
    int16_t* __restrict__ coarse_i16,
    uint32_t n_rt, uint32_t vocab,
    uint32_t n_groups, uint32_t n_tok, uint32_t hidden, int shift
) {
    mg_lm_head_1b_coarse_impl<2, 8>(
        head_1b, x_i8, coarse_i16,
        n_rt, vocab, n_groups, n_tok, hidden, shift);
}

extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_1b_coarse_ntg4(
    const uint4* __restrict__ head_1b, const int8_t* __restrict__ x_i8,
    int16_t* __restrict__ coarse_i16,
    uint32_t n_rt, uint32_t vocab,
    uint32_t n_groups, uint32_t n_tok, uint32_t hidden, int shift
) {
    mg_lm_head_1b_coarse_impl<4, 8>(
        head_1b, x_i8, coarse_i16,
        n_rt, vocab, n_groups, n_tok, hidden, shift);
}

// Stage 2 (BF16 fallback): Single-kernel full-range 1-unit exact Top-M selection over int16 coarse scores.
// Guards uint4 loads on 16-byte row alignment so non-8-aligned vocab sizes remain safe for n_tok >= 2.
// Grid: dim3(T), Block: dim3(1024).
extern "C" __global__ __launch_bounds__(1024)
void mg_lm_head_topm_exact_kernel(
    const int16_t* __restrict__ scores,
    uint32_t* __restrict__ cands,
    uint32_t vocab,
    uint32_t m_cand
) {
    __shared__ union {
        uint32_t hist[kTopmBins];
        uint32_t eq_pack[kTopmEqCap];
    } sm;
    __shared__ uint32_t warp_tot[32];
    __shared__ uint32_t sub_hist[16];
    __shared__ uint32_t s_tb, s_cum, s_rem, s_above, s_eq_cnt;
    __shared__ uint32_t s_sub_tb, s_sub_cum, s_sub_rem, s_sub_above, s_sub_eq;

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    uint32_t* out = cands + static_cast<uint64_t>(t) * m_cand;
    if (vocab <= m_cand) {
        for (uint32_t i = tid; i < m_cand; i += 1024u) {
            out[i] = (i < vocab) ? i : kNoneId;
        }
        return;
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + 1024u] = 0u;
    sm.hist[tid + 2048u] = 0u;
    sm.hist[tid + 3072u] = 0u;
    if (tid < 16u) sub_hist[tid] = 0u;
    __syncthreads();

    const int16_t* row_s = scores + static_cast<uint64_t>(t) * vocab;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_s) & 15u) == 0u;
    const uint32_t n8 = aligned16 ? (vocab >> 3) : 0u;
    const uint4* v8 = reinterpret_cast<const uint4*>(row_s);

    for (uint32_t i = tid; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b0 = ((words[k] & 0xFFFFu) ^ 0x8000u) >> 4;
            const uint32_t b1 = ((words[k] >> 16) ^ 0x8000u) >> 4;
            atomicAdd(&sm.hist[b0], 1u);
            atomicAdd(&sm.hist[b1], 1u);
        }
    }
    for (uint32_t i = (n8 << 3) + tid; i < vocab; i += 1024u) {
        const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u) >> 4;
        atomicAdd(&sm.hist[b], 1u);
    }
    __syncthreads();

    const uint32_t r = 1023u - tid;
    const uint32_t h0 = sm.hist[4u * r + 0u];
    const uint32_t h1 = sm.hist[4u * r + 1u];
    const uint32_t h2 = sm.hist[4u * r + 2u];
    const uint32_t h3 = sm.hist[4u * r + 3u];
    const uint32_t my_sum = h0 + h1 + h2 + h3;
    uint32_t ws = my_sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, ws, o);
        if (lane >= static_cast<uint32_t>(o)) ws += v;
    }
    if (lane == 31u) warp_tot[warp] = ws;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = warp_tot[lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, o);
            if (lane >= static_cast<uint32_t>(o)) wt += v;
        }
        warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t incl = (warp > 0u ? warp_tot[warp - 1u] : 0u) + ws;
    const uint32_t excl = incl - my_sum;
    if (excl < m_cand && incl >= m_cand) {
        uint32_t c = excl;
        if (c + h3 >= m_cand) {
            s_tb = 4u * r + 3u;
        } else if ((c += h3) + h2 >= m_cand) {
            s_tb = 4u * r + 2u;
        } else if ((c += h2) + h1 >= m_cand) {
            s_tb = 4u * r + 1u;
        } else {
            c += h1;
            s_tb = 4u * r + 0u;
        }
        s_cum = c;
        s_rem = m_cand - c;
        s_above = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    const uint32_t tb = s_tb;
    const uint32_t ca = s_cum;
    const uint32_t rm = s_rem;

    for (uint32_t i = tid; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
            const uint32_t u0 = (words[k] & 0xFFFFu) ^ 0x8000u;
            const uint32_t b0 = u0 >> 4;
            if (b0 > tb) {
                out[atomicAdd(&s_above, 1u)] = base;
            } else if (b0 == tb) {
                const uint32_t lo0 = u0 & 15u;
                atomicAdd(&sub_hist[lo0], 1u);
                const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
                if (sl < kTopmEqCap) sm.eq_pack[sl] = (base << 4) | lo0;
            }
            const uint32_t u1 = (words[k] >> 16) ^ 0x8000u;
            const uint32_t b1 = u1 >> 4;
            if (b1 > tb) {
                out[atomicAdd(&s_above, 1u)] = base + 1u;
            } else if (b1 == tb) {
                const uint32_t lo1 = u1 & 15u;
                atomicAdd(&sub_hist[lo1], 1u);
                const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
                if (sl < kTopmEqCap) sm.eq_pack[sl] = ((base + 1u) << 4) | lo1;
            }
        }
    }
    for (uint32_t i = (n8 << 3) + tid; i < vocab; i += 1024u) {
        const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u;
        const uint32_t b = u >> 4;
        if (b > tb) {
            out[atomicAdd(&s_above, 1u)] = i;
        } else if (b == tb) {
            const uint32_t lo = u & 15u;
            atomicAdd(&sub_hist[lo], 1u);
            const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
            if (sl < kTopmEqCap) sm.eq_pack[sl] = (i << 4) | lo;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t sc = 0u;
        uint32_t stb = 0u;
        for (int s = 15; s >= 0; --s) {
            const uint32_t cnt = sub_hist[s];
            if (sc + cnt >= rm) {
                stb = static_cast<uint32_t>(s);
                break;
            }
            sc += cnt;
        }
        s_sub_tb = stb;
        s_sub_cum = sc;
        s_sub_rem = rm - sc;
        s_sub_above = 0u;
        s_sub_eq = 0u;
    }
    __syncthreads();

    const uint32_t eq_cnt = s_eq_cnt;
    const uint32_t stb = s_sub_tb;
    const uint32_t sca = s_sub_cum;
    const uint32_t srm = s_sub_rem;
    if (eq_cnt <= kTopmEqCap) {
        for (uint32_t i = tid; i < eq_cnt; i += 1024u) {
            const uint32_t pk = sm.eq_pack[i];
            const uint32_t lo = pk & 15u;
            const uint32_t id = pk >> 4;
            if (lo > stb) {
                out[ca + atomicAdd(&s_sub_above, 1u)] = id;
            } else if (lo == stb) {
                const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                if (pos < srm) out[ca + sca + pos] = id;
            }
        }
    } else {
        for (uint32_t i = tid; i < n8; i += 1024u) {
            const uint4 p = __ldg(v8 + i);
            const uint32_t words[4] = {p.x, p.y, p.z, p.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
                const uint32_t u0 = (words[k] & 0xFFFFu) ^ 0x8000u;
                if ((u0 >> 4) == tb) {
                    const uint32_t lo0 = u0 & 15u;
                    if (lo0 > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = base;
                    else if (lo0 == stb) {
                        const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                        if (pos < srm) out[ca + sca + pos] = base;
                    }
                }
                const uint32_t u1 = (words[k] >> 16) ^ 0x8000u;
                if ((u1 >> 4) == tb) {
                    const uint32_t lo1 = u1 & 15u;
                    if (lo1 > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = base + 1u;
                    else if (lo1 == stb) {
                        const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                        if (pos < srm) out[ca + sca + pos] = base + 1u;
                    }
                }
            }
        }
        for (uint32_t i = (n8 << 3) + tid; i < vocab; i += 1024u) {
            const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u;
            if ((u >> 4) == tb) {
                const uint32_t lo = u & 15u;
                if (lo > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = i;
                else if (lo == stb) {
                    const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                    if (pos < srm) out[ca + sca + pos] = i;
                }
            }
        }
    }
}

// Stage 3 (BF16 fallback): Exact BF16 dot-product refinement on M candidate rows with X[t] pinned in SMEM.
// Grid: dim3(cdiv(m_cand, 16), T), Block: dim3(256), DynSMEM: hidden * sizeof(__nv_bfloat16).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_refine_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const uint32_t* __restrict__ cands,
    float* __restrict__ out_refined_f32,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t m_cand,
    float output_multiplier,
    float softcap
) {
    extern __shared__ __nv_bfloat16 sm_x[];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t h8 = hidden >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(t) * hidden);
    uint4* sm_x8 = reinterpret_cast<uint4*>(sm_x);
    for (uint32_t i = tid; i < h8; i += 256u) {
        sm_x8[i] = x8[i];
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t r_local = 0u; r_local < 2u; ++r_local) {
        const uint32_t m_idx = blockIdx.x * 16u + warp * 2u + r_local;
        if (m_idx >= m_cand) continue;
        const uint32_t row = cands[static_cast<uint64_t>(t) * m_cand + m_idx];
        if (row >= vocab) {
            if (lane == 0u) {
                out_refined_f32[static_cast<uint64_t>(t) * m_cand + m_idx] = -INFINITY;
            }
            continue;
        }
        const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<uint64_t>(row) * hidden);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t i = lane; i < h8; i += 32u) {
            const uint4 wv = __ldg(w8 + i);
            const uint4 xv = sm_x8[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 wf0 = __bfloat1622float2(wp[0]);
            const float2 xf0 = __bfloat1622float2(xp[0]);
            const float2 wf1 = __bfloat1622float2(wp[1]);
            const float2 xf1 = __bfloat1622float2(xp[1]);
            const float2 wf2 = __bfloat1622float2(wp[2]);
            const float2 xf2 = __bfloat1622float2(xp[2]);
            const float2 wf3 = __bfloat1622float2(wp[3]);
            const float2 xf3 = __bfloat1622float2(xp[3]);
            acc0 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc0));
            acc1 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc1));
            acc0 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc0));
            acc1 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc1));
        }
        float acc = acc0 + acc1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
        if (lane == 0u) {
            float val = acc * output_multiplier;
            if (softcap > 0.0f) {
                val = softcap * tanhf(val / softcap);
            }
            out_refined_f32[static_cast<uint64_t>(t) * m_cand + m_idx] = val;
        }
    }
}

// Stage 4 (BF16 fallback): extract Top-K (K <= 64) from M <= 1024 refined scores.
// Grid: dim3(T), Block: dim3(256).
extern "C" __global__ __launch_bounds__(256)
void mg_lm_head_topk_from_refined_kernel(
    const float* __restrict__ refined_f32,
    const uint32_t* __restrict__ cands,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    uint32_t m_cand,
    uint32_t top_k,
    int32_t vocab_offset
) {
    __shared__ float wval[8 * kMaxShortlistK];
    __shared__ uint32_t wkey[8 * kMaxShortlistK];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* v_in = refined_f32 + static_cast<uint64_t>(t) * m_cand;
    const uint32_t* k_in = cands + static_cast<uint64_t>(t) * m_cand;

    float v[4];
    uint32_t k[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t idx = tid + j * 256u;
        v[j] = (idx < m_cand) ? v_in[idx] : -INFINITY;
        k[j] = (idx < m_cand) ? k_in[idx] : kNoneId;
    }

    for (uint32_t r = 0u; r < top_k; ++r) {
        float bv = v[0];
        uint32_t bk = k[0];
        uint32_t bs = 0u;
        #pragma unroll
        for (uint32_t j = 1u; j < 4u; ++j) {
            if (mg_better_vk(v[j], k[j], bv, bk)) {
                bv = v[j]; bk = k[j]; bs = j;
            }
        }
        uint32_t bl = lane;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
            const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
            if (mg_better_vk(ov, ok, bv, bk)) {
                bv = ov; bk = ok; bl = ol;
            }
        }
        if (lane == 0u) {
            wval[warp * kMaxShortlistK + r] = bv;
            wkey[warp * kMaxShortlistK + r] = bk;
        }
        if (lane == bl && bk != kNoneId) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (bs == j) { v[j] = -INFINITY; k[j] = kNoneId; }
            }
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t total = 8u * top_k;
        float* ov_row = out_vals + static_cast<uint64_t>(t) * top_k;
        int64_t* oi_row = out_ids + static_cast<uint64_t>(t) * top_k;
        for (uint32_t r = 0u; r < top_k; ++r) {
            float bv = -INFINITY;
            uint32_t bk = kNoneId;
            uint32_t bpos = kNoneId;
            for (uint32_t pos = lane; pos < total; pos += 32u) {
                const uint32_t w = pos / top_k;
                const uint32_t idx = w * kMaxShortlistK + (pos - w * top_k);
                const float cv = wval[idx];
                const uint32_t ck = wkey[idx];
                if (mg_better_vk(cv, ck, bv, bk)) {
                    bv = cv; bk = ck; bpos = idx;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                if (mg_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bpos = op;
                }
            }
            if (lane == 0u) {
                ov_row[r] = bv;
                oi_row[r] = (bk == kNoneId) ? -1LL : static_cast<int64_t>(static_cast<int32_t>(bk) + vocab_offset);
                if (bpos != kNoneId) {
                    wval[bpos] = -INFINITY;
                    wkey[bpos] = kNoneId;
                }
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// C ABI Host Launchers
// ============================================================================

extern "C" int launch_mg_lm_head_pack_1bit(
    const void* w_bf16,
    void* head_1b,
    int vocab,
    int hidden,
    void* stream
) {
    if (!w_bf16 || !head_1b) return 1;
    if (vocab <= 0 || hidden <= 0 || (hidden & 255) != 0) return 2;
    const uint32_t n_rt = (static_cast<uint32_t>(vocab) + 15u) >> 4;
    const uint32_t n_groups = static_cast<uint32_t>(hidden) >> 8;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    mg_lm_head_pack_1bit_kernel<<<dim3(n_rt, n_groups), 32, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<uint4*>(head_1b),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(hidden),
        n_groups);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_mg_lm_head_pack_1bit_coalesced(
    const void* w_chunk_bf16,
    void* head_1b_coal,
    int blk_offset,
    int n_blks_chunk,
    int vocab,
    int hidden,
    void* stream
) {
    if (!w_chunk_bf16 || !head_1b_coal) return 1;
    if (blk_offset < 0 || n_blks_chunk <= 0 || vocab <= 0 || hidden <= 0 || (hidden & 255) != 0) return 2;
    const uint32_t n_groups = static_cast<uint32_t>(hidden) >> 8;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    mg_lm_head_pack_1bit_coalesced_kernel<<<dim3(static_cast<uint32_t>(n_blks_chunk), n_groups), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_chunk_bf16),
        reinterpret_cast<uint4*>(head_1b_coal),
        static_cast<uint32_t>(blk_offset),
        static_cast<uint32_t>(n_blks_chunk),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(hidden),
        n_groups);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_mg_lm_head_two_stage_exl3_shortlist(
    const void* x_bf16,
    const void* head_1b_coal,
    const void* trellis,
    const void* suh,
    const void* svh,
    void* x_i8,
    void* x_rot_f16,
    void* sum_x_rot,
    void* blk_max_i32,
    void* union_blks_u32,
    void* z_tmp_f32,
    void* blk_top_vals_f32,
    void* blk_top_ids_u32,
    void* out_shortlist_vals,
    void* out_shortlist_ids,
    int n_tok,
    int hidden,
    int vocab,
    int n_blks,
    int half_bits,
    int u_target,
    int split_k,
    int top_k,
    int vocab_offset,
    float output_multiplier,
    float softcap,
    void* stream
) {
    if (!x_bf16 || !head_1b_coal || !trellis || !suh || !svh
        || !x_i8 || !x_rot_f16 || !sum_x_rot || !blk_max_i32 || !union_blks_u32
        || !z_tmp_f32 || !blk_top_vals_f32 || !blk_top_ids_u32
        || !out_shortlist_vals || !out_shortlist_ids) {
        return 1;
    }
    if (n_tok <= 0 || hidden <= 0 || vocab <= 0 || n_blks <= 0) return 2;
    if ((hidden & 255) != 0 || hidden > 24576) return 2;
    if (static_cast<uint32_t>(n_blks) > kMaxUnionBlks) return 2;
    if (vocab > n_blks * 128) return 2;
    if (u_target <= 0 || u_target > n_blks) return 2;
    if (split_k <= 0 || split_k > (hidden >> 4)) return 2;
    if (top_k <= 0 || top_k > static_cast<int>(kMaxShortlistK)) return 2;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t n_groups = static_cast<uint32_t>(hidden) >> 8;
    const uint32_t m_blks = (static_cast<uint32_t>(n_tok) + 15u) >> 4;
    const uint32_t u_u32 = static_cast<uint32_t>(u_target);
    const uint32_t sk_u32 = static_cast<uint32_t>(split_k);
    const uint32_t nb_u32 = static_cast<uint32_t>(n_blks);
    const uint32_t v_u32 = static_cast<uint32_t>(vocab);
    const uint32_t h_u32 = static_cast<uint32_t>(hidden);
    const uint32_t t_u32 = static_cast<uint32_t>(n_tok);
    const uint32_t k_u32 = static_cast<uint32_t>(top_k);

    // Stage 0: fused BF16 -> INT8 quant + H128(x * suh) -> FP16 + sum(x_rot)
    mg_lm_head_prep_exl3_act_kernel<<<t_u32, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const half*>(suh),
        reinterpret_cast<int8_t*>(x_i8),
        reinterpret_cast<half*>(x_rot_f16),
        reinterpret_cast<float*>(sum_x_rot),
        h_u32);

    // Stage 1: coalesced 1-bit sign coarse screening with inline Hadamard-128 block-max reduction
    if (n_tok <= 8) {
        mg_lm_head_1b_coarse_blkmax_ntg1<<<dim3(nb_u32, 1u), 128, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b_coal),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int32_t*>(blk_max_i32),
            nb_u32, v_u32, n_groups, t_u32, h_u32);
    } else if (n_tok <= 16) {
        mg_lm_head_1b_coarse_blkmax_ntg2<<<dim3(nb_u32, 1u), 128, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b_coal),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int32_t*>(blk_max_i32),
            nb_u32, v_u32, n_groups, t_u32, h_u32);
    } else {
        const uint32_t gy = (t_u32 + 31u) >> 5;
        mg_lm_head_1b_coarse_blkmax_ntg4<<<dim3(nb_u32, gy), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b_coal),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int32_t*>(blk_max_i32),
            nb_u32, v_u32, n_groups, t_u32, h_u32);
    }

    // Stage 2: per-16-token-tile Hadamard-128 union block selection
    mg_lm_head_select_union_blocks_kernel<<<m_blks, 512, 0, st>>>(
        reinterpret_cast<const int32_t*>(blk_max_i32),
        reinterpret_cast<uint32_t*>(union_blks_u32),
        t_u32, nb_u32, u_u32);

    // Stage 3a: split-K zero-copy EXL3 MUL1 Tensor Core refinement on resident trellis
    const dim3 s3a_grid(u_u32, sk_u32, m_blks);
    const half* x_rot_p = reinterpret_cast<const half*>(x_rot_f16);
    const uint16_t* trellis_p = reinterpret_cast<const uint16_t*>(trellis);
    const uint32_t* ublks_p = reinterpret_cast<const uint32_t*>(union_blks_u32);
    float* z_tmp_p = reinterpret_cast<float*>(z_tmp_f32);
    switch (half_bits) {
        case 6:
            mg_lm_head_refine_exl3_stage1_k3<<<s3a_grid, 256, 0, st>>>(
                x_rot_p, trellis_p, ublks_p, z_tmp_p, t_u32, h_u32, nb_u32, u_u32, sk_u32);
            break;
        case 7:
            mg_lm_head_refine_exl3_stage1_k3p5<<<s3a_grid, 256, 0, st>>>(
                x_rot_p, trellis_p, ublks_p, z_tmp_p, t_u32, h_u32, nb_u32, u_u32, sk_u32);
            break;
        case 8:
            mg_lm_head_refine_exl3_stage1_k4<<<s3a_grid, 256, 0, st>>>(
                x_rot_p, trellis_p, ublks_p, z_tmp_p, t_u32, h_u32, nb_u32, u_u32, sk_u32);
            break;
        case 10:
            mg_lm_head_refine_exl3_stage1_k5<<<s3a_grid, 256, 0, st>>>(
                x_rot_p, trellis_p, ublks_p, z_tmp_p, t_u32, h_u32, nb_u32, u_u32, sk_u32);
            break;
        case 12:
            mg_lm_head_refine_exl3_stage1_k6<<<s3a_grid, 256, 0, st>>>(
                x_rot_p, trellis_p, ublks_p, z_tmp_p, t_u32, h_u32, nb_u32, u_u32, sk_u32);
            break;
        default:
            return 4;
    }

    // Stage 3b: L2 split-K reduction + inline FWHT128 * svh + exact per-block Top-K extraction
    mg_lm_head_refine_exl3_reduce_topk_kernel<<<dim3(u_u32, m_blks), 256, 0, st>>>(
        z_tmp_p,
        reinterpret_cast<const float*>(sum_x_rot),
        reinterpret_cast<const half*>(svh),
        ublks_p,
        reinterpret_cast<float*>(blk_top_vals_f32),
        reinterpret_cast<uint32_t*>(blk_top_ids_u32),
        t_u32, v_u32, nb_u32, u_u32, sk_u32, k_u32, output_multiplier, softcap);

    // Stage 4: final Top-K shortlist merge across selected blocks
    mg_lm_head_merge_blk_topk_kernel<<<t_u32, 256, 0, st>>>(
        reinterpret_cast<const float*>(blk_top_vals_f32),
        reinterpret_cast<const uint32_t*>(blk_top_ids_u32),
        reinterpret_cast<float*>(out_shortlist_vals),
        reinterpret_cast<int64_t*>(out_shortlist_ids),
        u_u32 * k_u32, k_u32, vocab_offset);

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}

extern "C" int launch_mg_lm_head_two_stage_shortlist(
    const void* x_bf16,
    const void* head_1b,
    const void* w_bf16,
    void* x_i8,
    void* coarse_i16,
    void* cands_u32,
    void* refined_f32,
    void* out_shortlist_vals,
    void* out_shortlist_ids,
    int n_tok,
    int hidden,
    int vocab,
    int m_cand,
    int top_k,
    int vocab_offset,
    float output_multiplier,
    float softcap,
    void* stream
) {
    if (!x_bf16 || !head_1b || !w_bf16 || !x_i8 || !coarse_i16 || !cands_u32 || !refined_f32 || !out_shortlist_vals || !out_shortlist_ids) return 1;
    if (n_tok <= 0 || hidden <= 0 || vocab <= 0) return 2;
    if ((hidden & 255) != 0 || hidden > 24576) return 2;
    if (m_cand <= 0 || m_cand > 1024) return 2;
    if (top_k <= 0 || top_k > static_cast<int>(kMaxShortlistK)) return 2;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t n_rt = (static_cast<uint32_t>(vocab) + 15u) >> 4;
    const uint32_t n_groups = static_cast<uint32_t>(hidden) >> 8;
    const int shift = (hidden <= 2048) ? 2 : ((hidden <= 8192) ? 4 : 6);

    // Stage 0: BF16 -> INT8 activation quant
    mg_lm_head_quant_act_kernel<<<n_tok, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<int8_t*>(x_i8),
        static_cast<uint32_t>(hidden));

    // Stage 1: 1-bit sign coarse projection
    const uint32_t gx = (n_rt + 7u) >> 3;
    if (n_tok <= 8) {
        mg_lm_head_1b_coarse_ntg1<<<dim3(gx, 1), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int16_t*>(coarse_i16),
            n_rt, static_cast<uint32_t>(vocab),
            n_groups, static_cast<uint32_t>(n_tok), static_cast<uint32_t>(hidden), shift);
    } else if (n_tok <= 16) {
        mg_lm_head_1b_coarse_ntg2<<<dim3(gx, 1), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int16_t*>(coarse_i16),
            n_rt, static_cast<uint32_t>(vocab),
            n_groups, static_cast<uint32_t>(n_tok), static_cast<uint32_t>(hidden), shift);
    } else {
        const uint32_t gy = (static_cast<uint32_t>(n_tok) + 31u) >> 5;
        mg_lm_head_1b_coarse_ntg4<<<dim3(gx, gy), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(head_1b),
            reinterpret_cast<const int8_t*>(x_i8),
            reinterpret_cast<int16_t*>(coarse_i16),
            n_rt, static_cast<uint32_t>(vocab),
            n_groups, static_cast<uint32_t>(n_tok), static_cast<uint32_t>(hidden), shift);
    }

    // Stage 2: Exact Top-M selection
    mg_lm_head_topm_exact_kernel<<<n_tok, 1024, 0, st>>>(
        reinterpret_cast<const int16_t*>(coarse_i16),
        reinterpret_cast<uint32_t*>(cands_u32),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(m_cand));

    // Stage 3: Exact BF16 refine on M candidate rows
    const size_t smem_bytes = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
    const dim3 rgrid((static_cast<uint32_t>(m_cand) + 15u) >> 4, static_cast<uint32_t>(n_tok));
    mg_lm_head_refine_bf16_kernel<<<rgrid, 256, smem_bytes, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<const uint32_t*>(cands_u32),
        reinterpret_cast<float*>(refined_f32),
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(m_cand),
        output_multiplier,
        softcap);

    // Stage 4: Direct Top-K shortlist extraction for DFlash-2 draft head
    mg_lm_head_topk_from_refined_kernel<<<n_tok, 256, 0, st>>>(
        reinterpret_cast<const float*>(refined_f32),
        reinterpret_cast<const uint32_t*>(cands_u32),
        reinterpret_cast<float*>(out_shortlist_vals),
        reinterpret_cast<int64_t*>(out_shortlist_ids),
        static_cast<uint32_t>(m_cand),
        static_cast<uint32_t>(top_k),
        vocab_offset);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : 3;
}
