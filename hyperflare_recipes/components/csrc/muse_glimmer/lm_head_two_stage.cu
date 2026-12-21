// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Opt-in two-stage coarse-to-fine LM head for SM120a / SM121a:
//   Stage 0: per-token symmetric BF16 -> INT8 activation quantization
//   Stage 1: 1-bit sign(W) x INT8(X) coarse screening via mma.sync.aligned.m16n8k32.s8
//   Stage 2: single-kernel exact 4096-bin + 16-subbin SMEM Top-M candidate selection
//   Stage 3: exact BF16 dot-product refinement on the M selected vocabulary rows,
//            either scattering softcapped BF16 logits into [T, V_stride] (target head)
//            or emitting direct Top-K (FP32 unary, int64 id) shortlists (draft head).
//
// Non-cooperative grids only (portable across SM counts without grid clamping),
// full-warp 0xffffffffu shuffles, unconditional CTA barriers, zero spills.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kTopmBins = 4096u;
constexpr uint32_t kTopmEqCap = 4096u;
constexpr uint32_t kMaxShortlistK = 64u;
constexpr uint32_t kNoneId = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t mg_spread1_pm1(uint32_t v) {
    // Expand 4 sign bits into 4 signed int8 bytes: bit=1 -> +1 (0x01), bit=0 -> -1 (0xFF).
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

__device__ __forceinline__ uint4 mg_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ bool mg_better_vk(float va, uint32_t ka, float vb, uint32_t kb) {
    return ka != kNoneId && (kb == kNoneId || va > vb || (va == vb && ka < kb));
}

}  // namespace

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

// Stage 1: 1-bit sign(W) x INT8(X) coarse GEMM using mma.sync.aligned.m16n8k32.s8.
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
    // Stride 65 words avoids all SMEM bank conflicts across grp=0..7 on lds.32.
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

// Stage 2: Single-kernel full-range 1-unit exact Top-M selection over int16 coarse scores.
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
    const uint32_t n8 = vocab >> 3;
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

// Stage 3: Exact BF16 dot-product refinement on M candidate rows with X[t] pinned in SMEM.
// Each CTA (8 warps = 256 threads) processes up to 16 candidate rows (2 per warp) for token t.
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

// Stage 4 (Draft head direct shortlist): extract Top-K (K <= 64) from M <= 1024 refined scores.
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

    // Supports up to M = 1024 (4 elements per thread across 256 threads).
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

    // Final merge across 8 * top_k candidates in warp 0 (up to 512 entries -> 16 per lane).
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
