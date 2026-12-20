// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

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
);

void exl3_moe_forward(
    const torch::Tensor& x,
    const torch::Tensor& w1_trellis,
    const torch::Tensor& w1_suh,
    const torch::Tensor& w1_svh,
    const torch::Tensor& w2_trellis,
    const torch::Tensor& w2_suh,
    const torch::Tensor& w2_svh,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const c10::optional<torch::Tensor>& num_valid_tokens,
    torch::Tensor& scratch_xh1,
    torch::Tensor& scratch_inter,
    torch::Tensor& scratch_out_f32,
    torch::Tensor& out_bf16,
    int64_t first_expert,
    double clamp_scale,
    int64_t chunk_tokens
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2,
                "x must be contiguous CUDA BF16 [T, K1]");
    TORCH_CHECK(w1_trellis.is_cuda() && w1_trellis.dtype() == torch::kInt16 && w1_trellis.is_contiguous() && w1_trellis.dim() == 4,
                "w1_trellis must be contiguous CUDA int16 [E_local, K1/16, N1/16, tile_i16]");
    TORCH_CHECK(w2_trellis.is_cuda() && w2_trellis.dtype() == torch::kInt16 && w2_trellis.is_contiguous() && w2_trellis.dim() == 4,
                "w2_trellis must be contiguous CUDA int16 [E_local, N1/16, K1/16, tile_i16]");
    TORCH_CHECK(w1_suh.is_cuda() && w1_suh.dtype() == torch::kFloat16 && w1_suh.is_contiguous(),
                "w1_suh must be contiguous CUDA fp16");
    TORCH_CHECK(w1_svh.is_cuda() && w1_svh.dtype() == torch::kFloat16 && w1_svh.is_contiguous(),
                "w1_svh must be contiguous CUDA fp16");
    TORCH_CHECK(w2_suh.is_cuda() && w2_suh.dtype() == torch::kFloat16 && w2_suh.is_contiguous(),
                "w2_suh must be contiguous CUDA fp16");
    TORCH_CHECK(w2_svh.is_cuda() && w2_svh.dtype() == torch::kFloat16 && w2_svh.is_contiguous(),
                "w2_svh must be contiguous CUDA fp16");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous() && topk_ids.dim() == 2,
                "topk_ids must be contiguous CUDA int32 [T, top_k]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous() && topk_weights.dim() == 2,
                "topk_weights must be contiguous CUDA fp32 [T, top_k]");
    TORCH_CHECK(scratch_xh1.is_cuda() && scratch_xh1.dtype() == torch::kFloat16 && scratch_xh1.is_contiguous(),
                "scratch_xh1 must be contiguous CUDA fp16");
    TORCH_CHECK(scratch_inter.is_cuda() && scratch_inter.dtype() == torch::kFloat16 && scratch_inter.is_contiguous(),
                "scratch_inter must be contiguous CUDA fp16");
    TORCH_CHECK(scratch_out_f32.is_cuda() && scratch_out_f32.dtype() == torch::kFloat32 && scratch_out_f32.is_contiguous(),
                "scratch_out_f32 must be contiguous CUDA fp32");
    TORCH_CHECK(out_bf16.is_cuda() && out_bf16.dtype() == torch::kBFloat16 && out_bf16.is_contiguous(),
                "out_bf16 must be contiguous CUDA bf16");

    int64_t num_tokens = x.size(0);
    int64_t K1 = x.size(1);
    int64_t num_local_experts = w1_trellis.size(0);
    int64_t k_tiles = w1_trellis.size(1);
    int64_t n_tiles = w1_trellis.size(2);
    int64_t tile_i16 = w1_trellis.size(3);
    int64_t N1 = n_tiles * 16;
    int64_t top_k = topk_ids.size(1);

    TORCH_CHECK(k_tiles * 16 == K1 && K1 % 128 == 0 && N1 % 128 == 0,
                "EXL3 MoE requires K1 and N1 divisible by 128");
    TORCH_CHECK(tile_i16 % 8 == 0, "EXL3 trellis tile_i16 must be divisible by 8");
    TORCH_CHECK(w2_trellis.size(0) == num_local_experts && w2_trellis.size(1) == n_tiles
                && w2_trellis.size(2) == k_tiles && w2_trellis.size(3) == tile_i16,
                "w2_trellis geometry must transpose w1_trellis with matching bitrate");
    TORCH_CHECK(chunk_tokens > 0, "chunk_tokens must be positive");
    TORCH_CHECK(scratch_xh1.numel() >= std::min(num_tokens, chunk_tokens) * top_k * K1,
                "scratch_xh1 is smaller than chunk_tokens * top_k * K1");
    TORCH_CHECK(scratch_inter.numel() >= std::min(num_tokens, chunk_tokens) * top_k * N1,
                "scratch_inter is smaller than chunk_tokens * top_k * N1");
    TORCH_CHECK(scratch_out_f32.numel() >= num_tokens * K1,
                "scratch_out_f32 is smaller than num_tokens * K1");
    TORCH_CHECK(out_bf16.sizes() == x.sizes(), "out_bf16 shape must match x");

    const int32_t* valid_ptr = nullptr;
    if (num_valid_tokens.has_value() && num_valid_tokens->defined()) {
        TORCH_CHECK(num_valid_tokens->is_cuda() && num_valid_tokens->dtype() == torch::kInt32
                    && num_valid_tokens->is_contiguous() && num_valid_tokens->numel() >= 1,
                    "num_valid_tokens must be contiguous CUDA int32 scalar");
        valid_ptr = num_valid_tokens->data_ptr<int32_t>();
    }

    int half_bits = static_cast<int>(tile_i16 / 8);
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    int rc = nemochonk_exl3_moe_launch(
        half_bits,
        x.data_ptr(),
        w1_trellis.data_ptr(),
        w1_suh.data_ptr(),
        w1_svh.data_ptr(),
        w2_trellis.data_ptr(),
        w2_suh.data_ptr(),
        w2_svh.data_ptr(),
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        valid_ptr,
        scratch_xh1.data_ptr(),
        scratch_inter.data_ptr(),
        scratch_out_f32.data_ptr<float>(),
        out_bf16.data_ptr(),
        static_cast<int>(num_tokens),
        static_cast<int>(top_k),
        static_cast<int>(K1),
        static_cast<int>(N1),
        static_cast<int>(first_expert),
        static_cast<int>(num_local_experts),
        static_cast<float>(clamp_scale),
        static_cast<int>(std::min(num_tokens, chunk_tokens)),
        stream
    );
    TORCH_CHECK(rc == 0, "Unsupported EXL3 MUL1 half_bits=", half_bits);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_moe_forward", &exl3_moe_forward, "NemoChonk EXL3 MUL1 routed MoE forward");
}
