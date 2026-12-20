# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native EXL3 MUL1 ungated clamped_relu2 routed MoE CUDA operator and weights."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path

import torch

from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

DEFAULT_EXL3_MOE_CHUNK_TOKENS = 128
_LOADED_MODULE = None


def _arch_gencode_flag(device: torch.device | int | None) -> str:
    if device is None:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
        else:
            return "-gencode=arch=compute_120a,code=sm_120a"
    else:
        major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) == (12, 0):
        return "-gencode=arch=compute_120a,code=sm_120a"
    if (major, minor) == (12, 1):
        return "-gencode=arch=compute_121a,code=sm_121a"
    if (major, minor) == (10, 3):
        return "-gencode=arch=compute_103a,code=sm_103a"
    return f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"


@cache
def _compile_cached(kernel_cache: str, arch_flag: str):
    from torch.utils.cpp_extension import load

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("nemochonk EXL3 MoE CUDA kernels must be compiled before graph capture")
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    cu_src = csrc_dir / "exl3_moe_mul1_kernels.cu"
    cpp_src = csrc_dir / "exl3_moe_mul1_ops.cpp"
    digest = hashlib.sha256()
    digest.update(cu_src.read_bytes())
    digest.update(cpp_src.read_bytes())
    digest.update(arch_flag.encode())
    digest.update((torch.__version__ + str(torch.version.cuda)).encode())
    key = digest.hexdigest()
    build = Path(kernel_cache) / "nemochonk-exl3-moe" / key[:24]
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="flare_nemochonk_exl3_moe_" + key[:16],
        sources=[str(cpp_src), str(cu_src)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            arch_flag,
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build),
        verbose=False,
    )


def prepare_exl3_moe_extension(
    kernel_cache: Path | str | None = None,
    *,
    device: torch.device | int | None = None,
):
    """Compile and cache the EXL3 MUL1 MoE CUDA extension prior to graph capture."""
    global _LOADED_MODULE
    if kernel_cache is None:
        kernel_cache = Path("/tmp/flare-nemochonk-exl3-moe-cache")
    arch_flag = _arch_gencode_flag(device)
    mod = _compile_cached(str(Path(kernel_cache).resolve()), arch_flag)
    _LOADED_MODULE = mod
    return mod


def _require_module(device: torch.device | int | None = None):
    if _LOADED_MODULE is None:
        return prepare_exl3_moe_extension(device=device)
    return _LOADED_MODULE


@torch.library.custom_op(
    "flare::nemochonk_exl3_moe_forward",
    mutates_args=("scratch_xh1", "scratch_inter", "scratch_out_f32", "out_bf16"),
)
def _nemochonk_exl3_moe_forward(
    x: torch.Tensor,
    w1_trellis: torch.Tensor,
    w1_suh: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_trellis: torch.Tensor,
    w2_suh: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    scratch_xh1: torch.Tensor,
    scratch_inter: torch.Tensor,
    scratch_out_f32: torch.Tensor,
    out_bf16: torch.Tensor,
    first_expert: int,
    clamp_scale: float,
    chunk_tokens: int,
) -> None:
    _require_module(x.device).exl3_moe_forward(
        x,
        w1_trellis,
        w1_suh,
        w1_svh,
        w2_trellis,
        w2_suh,
        w2_svh,
        topk_ids,
        topk_weights,
        num_valid_tokens,
        scratch_xh1,
        scratch_inter,
        scratch_out_f32,
        out_bf16,
        int(first_expert),
        float(clamp_scale),
        int(chunk_tokens),
    )


@_nemochonk_exl3_moe_forward.register_fake
def _nemochonk_exl3_moe_forward_fake(
    x,
    w1_trellis,
    w1_suh,
    w1_svh,
    w2_trellis,
    w2_suh,
    w2_svh,
    topk_ids,
    topk_weights,
    num_valid_tokens,
    scratch_xh1,
    scratch_inter,
    scratch_out_f32,
    out_bf16,
    first_expert,
    clamp_scale,
    chunk_tokens,
) -> None:
    del (
        x, w1_trellis, w1_suh, w1_svh, w2_trellis, w2_suh, w2_svh,
        topk_ids, topk_weights, num_valid_tokens, scratch_xh1, scratch_inter,
        scratch_out_f32, out_bf16, first_expert, clamp_scale, chunk_tokens,
    )
    return None


@weight_container(("w1_trellis", "w1_suh", "w1_svh", "w2_trellis", "w2_suh", "w2_svh"))
@dataclass(frozen=True)
class Exl3RoutedExpertsWeights:
    """Rank-local native EXL3 MUL1 routed experts for contiguous expert IDs."""

    w1_trellis: torch.Tensor
    w1_suh: torch.Tensor
    w1_svh: torch.Tensor
    w2_trellis: torch.Tensor
    w2_suh: torch.Tensor
    w2_svh: torch.Tensor
    first_expert: int
    num_global_experts: int
    bits: float
    hidden_size: int
    intermediate_size: int

    @property
    def num_local_experts(self) -> int:
        return int(self.w1_trellis.shape[0])

    @property
    def nbytes(self) -> int:
        return (
            self.w1_trellis.nbytes
            + self.w1_suh.nbytes
            + self.w1_svh.nbytes
            + self.w2_trellis.nbytes
            + self.w2_suh.nbytes
            + self.w2_svh.nbytes
        )

    def record_numeric(self) -> None:
        for t in (
            self.w1_trellis,
            self.w1_suh,
            self.w1_svh,
            self.w2_trellis,
            self.w2_suh,
            self.w2_svh,
        ):
            record_numeric_tensor(t)


@dataclass(frozen=True)
class Exl3MoEScratch:
    """Fixed-address scratch buffers shared across serialized EXL3 routed MoE layers."""

    xh1: torch.Tensor
    inter: torch.Tensor
    out_f32: torch.Tensor
    chunk_tokens: int

    @classmethod
    def allocate(
        cls,
        tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device | str,
        *,
        max_chunk_tokens: int = DEFAULT_EXL3_MOE_CHUNK_TOKENS,
    ) -> Exl3MoEScratch:
        if tokens <= 0 or top_k <= 0 or hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError("Exl3MoEScratch dimensions must be positive")
        chunk = min(int(tokens), int(max_chunk_tokens))
        return cls(
            xh1=torch.zeros((chunk * top_k, hidden_size), dtype=torch.float16, device=device),
            inter=torch.zeros((chunk * top_k, intermediate_size), dtype=torch.float16, device=device),
            out_f32=torch.zeros((tokens, hidden_size), dtype=torch.float32, device=device),
            chunk_tokens=chunk,
        )

    def rows(self, tokens: int, top_k: int) -> Exl3MoEScratch:
        if not 0 < tokens <= self.out_f32.shape[0]:
            raise ValueError("Exl3MoEScratch rows exceed allocated capacity")
        chunk = min(int(tokens), self.chunk_tokens)
        return Exl3MoEScratch(
            xh1=self.xh1[: chunk * top_k],
            inter=self.inter[: chunk * top_k],
            out_f32=self.out_f32[:tokens],
            chunk_tokens=chunk,
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.xh1, self.inter, self.out_f32)


class PreparedExl3RoutedExperts:
    """Prepared native EXL3 MUL1 ungated clamped_relu2 routed expert operator."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: Exl3RoutedExpertsWeights,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        scratch: Exl3MoEScratch,
        *,
        clamp_scale: float = 16.0,
        num_valid_tokens: torch.Tensor | None = None,
        kernel_cache: Path | str | None = None,
    ) -> None:
        if not isinstance(weights, Exl3RoutedExpertsWeights):
            raise TypeError(f"Expected Exl3RoutedExpertsWeights, got {type(weights).__name__}")
        self.source = source
        self.weights = weights
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights
        self.output = output
        self.scratch = scratch
        self.clamp_scale = float(clamp_scale)
        self.num_valid_tokens = num_valid_tokens
        if source.is_cuda:
            prepare_exl3_moe_extension(kernel_cache=kernel_cache, device=source.device)

    def __call__(
        self,
        source: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.source if source is None else source
        ids = self.topk_ids if topk_ids is None else topk_ids
        w = self.topk_weights if topk_weights is None else topk_weights
        out = self.output if output is None else output
        valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
        torch.ops.flare.nemochonk_exl3_moe_forward(
            x,
            self.weights.w1_trellis,
            self.weights.w1_suh,
            self.weights.w1_svh,
            self.weights.w2_trellis,
            self.weights.w2_suh,
            self.weights.w2_svh,
            ids,
            w,
            valid,
            self.scratch.xh1,
            self.scratch.inter,
            self.scratch.out_f32,
            out,
            self.weights.first_expert,
            self.clamp_scale,
            self.scratch.chunk_tokens,
        )
        return out


__all__ = [
    "DEFAULT_EXL3_MOE_CHUNK_TOKENS",
    "Exl3MoEScratch",
    "Exl3RoutedExpertsWeights",
    "PreparedExl3RoutedExperts",
    "prepare_exl3_moe_extension",
]
