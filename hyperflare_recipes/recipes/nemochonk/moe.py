# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Shortcut Latent MoE layers for NemoChonk 422B (EXL3 MUL1 routed + MXFP8 shared)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.recipes.mistral5.config import MoEConfig
from hyperflare_recipes.recipes.mistral5.mlp import PreparedUngatedMLP
from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch
from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from .exl3_moe import (
    DEFAULT_EXL3_MOE_CHUNK_TOKENS,
    Exl3MoEScratch,
    Exl3RoutedExpertsWeights,
    PreparedExl3RoutedExperts,
)


@triton.jit
def _logit_bias_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    valid_tokens_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    logits_stride,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Normalized sigmoid routing with logit-space load-balancing bias and valid-token masking."""
    row = tl.program_id(0).to(tl.int64)
    if HAS_VALID_TOKENS:
        valid = tl.load(valid_tokens_ptr).to(tl.int64)
        if row >= valid:
            k_idx = tl.arange(0, BLOCK_K)
            k_mask = k_idx < TOP_K
            tl.store(topk_ids_ptr + row * TOP_K + k_idx, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOP_K + k_idx, 0.0, mask=k_mask)
            return

    cols = tl.arange(0, BLOCK_E)
    mask = cols < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        keys = logits + bias
    else:
        keys = scores
    keys = tl.where(mask, keys, -float("inf"))

    weight_sum = tl.zeros((), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        best_idx = tl.argmax(keys, axis=0)
        best_score = tl.sum(tl.where(cols == best_idx, scores, 0.0), axis=0)
        tl.store(topk_ids_ptr + row * TOP_K + j, best_idx.to(tl.int32))
        tl.store(topk_weights_ptr + row * TOP_K + j, best_score)
        weight_sum += best_score
        keys = tl.where(cols == best_idx, -float("inf"), keys)

    inv_sum = tl.where(weight_sum > 0.0, ROUTED_SCALE / weight_sum, 0.0)
    for j in tl.static_range(TOP_K):
        w = tl.load(topk_weights_ptr + row * TOP_K + j)
        tl.store(topk_weights_ptr + row * TOP_K + j, w * inv_sum)


@dataclass(frozen=True)
class Exl3LatentMoEScratch:
    """Caller-owned graph scratch for serialized EXL3 Shortcut Latent MoE layers."""

    base: LatentMoEScratch
    exl3: Exl3MoEScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        moe: MoEConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        max_chunk_tokens: int = DEFAULT_EXL3_MOE_CHUNK_TOKENS,
    ) -> Exl3LatentMoEScratch:
        base = LatentMoEScratch.allocate(
            tokens,
            hidden,
            moe,
            device,
            world_size=world_size,
            allocate_w2_mx=allocate_w2_mx,
            allocate_intermediate=allocate_intermediate,
        )
        exl3 = Exl3MoEScratch.allocate(
            tokens,
            moe.num_experts_per_tok,
            moe.expert_latent_dim,
            moe.expert_hidden_dim,
            device,
            max_chunk_tokens=max_chunk_tokens,
        )
        return cls(base=base, exl3=exl3)

    def rows(self, tokens: int) -> Exl3LatentMoEScratch:
        top_k = int(self.base.routes.ids.shape[1])
        return Exl3LatentMoEScratch(
            base=self.base.rows(tokens),
            exl3=self.exl3.rows(tokens, top_k),
        )


class PreparedExl3LatentMoE:
    """Prepared NemoChonk Shortcut Latent MoE with native EXL3 MUL1 routed experts.

    Supports both logit-space (NemoChonk-422B) and score-space router load-balancing
    bias. Routed experts execute directly on contiguous rank-owned EXL3 weights
    (experts 0..255 on rank 0, 256..511 on rank 1 at TP=2) and reduce partial sums
    across ranks via the 1536-wide routed all-reduce before RMSNorm and up-projection.
    """

    def __init__(
        self,
        weights: LatentMoEWeights,
        moe: MoEConfig,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        scratch: Exl3LatentMoEScratch,
        *,
        session: PreparationSession,
        name: str,
        shared_workspace: ScratchArena | torch.Tensor | None,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded=None,
        activation_mode: str = "auto",
        runtime=None,
        coordinator=None,
        kernel_cache: Path | str | None = None,
    ) -> None:
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported MoE renorm_strategy: {moe.renorm_strategy!r}")
        if moe.router_bias_space not in ("logit", "score"):
            raise ValueError(f"Unsupported router_bias_space: {moe.router_bias_space!r}")
        if not isinstance(weights.experts, Exl3RoutedExpertsWeights):
            raise TypeError(
                f"PreparedExl3LatentMoE requires Exl3RoutedExpertsWeights, got {type(weights.experts).__name__}"
            )
        if shortcut_source.ndim != 2 or ffn_source.ndim != 2:
            raise ValueError("PreparedExl3LatentMoE sources must be 2D [tokens, dim] tensors")
        if shortcut_source.shape != ffn_source.shape or shortcut_source.dtype != torch.bfloat16:
            raise ValueError("PreparedExl3LatentMoE requires matching BF16 shortcut and FFN sources")

        self.weights = weights
        self.moe = moe
        self.device = shortcut_source.device
        self.tokens = int(shortcut_source.shape[0])
        self.hidden = int(shortcut_source.shape[1])
        self.scratch = scratch
        self.base_scratch = scratch.base
        self.num_valid_tokens = num_valid_tokens
        has_tp = runtime is not None and getattr(runtime, "world_size", 1) > 1

        if weights.router_biases is not None:
            record_numeric_tensor(weights.router_biases)
        if weights.routed_expert_norm is not None:
            record_numeric_tensor(weights.routed_expert_norm)

        self.proj_gate = UnquantizedProjection(
            shortcut_source,
            weights.gate,
            scratch.base.router_logits,
            session=session,
            name=f"{name}.gate",
        )
        if moe.router_bias_space == "score":
            self.router: PreparedRouter | None = PreparedRouter(
                scratch.base.router_logits,
                scratch.base.routes,
                session=session,
                name=f"{name}.router",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=float(moe.routed_scale),
                correction_bias=weights.router_biases,
                num_valid_tokens=num_valid_tokens,
            )
            self._logit_router_prog = None
        else:
            self.router = None
            self._dummy_bias = (
                weights.router_biases
                if weights.router_biases is not None
                else scratch.base.router_logits[0]
            )
            self._dummy_valid = (
                num_valid_tokens
                if num_valid_tokens is not None
                else scratch.base.routes.ids[0, :1]
            )
            self._logit_router_opts = dict(
                NUM_EXPERTS=moe.num_experts,
                TOP_K=moe.num_experts_per_tok,
                ROUTED_SCALE=float(moe.routed_scale),
                HAS_BIAS=(weights.router_biases is not None),
                HAS_VALID_TOKENS=(num_valid_tokens is not None),
                BLOCK_E=triton.next_power_of_2(moe.num_experts),
                BLOCK_K=triton.next_power_of_2(moe.num_experts_per_tok),
                num_warps=4,
            )
            self._logit_router_prog = prepare_triton(
                _logit_bias_sigmoid_topk_kernel,
                (
                    scratch.base.router_logits,
                    self._dummy_bias,
                    self._dummy_valid,
                    scratch.base.routes.ids,
                    scratch.base.routes.weights,
                    scratch.base.router_logits.stride(0),
                ),
                (self.tokens, 1, 1),
                **self._logit_router_opts,
            ).compiled

        self.proj_down = UnquantizedProjection(
            shortcut_source,
            weights.routed_expert_down_proj,
            scratch.base.latent,
            session=session,
            name=f"{name}.routed_down",
        )
        self.experts = PreparedExl3RoutedExperts(
            scratch.base.latent,
            weights.experts,
            scratch.base.routes.ids,
            scratch.base.routes.weights,
            scratch.base.expert_out,
            scratch.exl3,
            clamp_scale=clamp_scale,
            num_valid_tokens=num_valid_tokens,
            kernel_cache=kernel_cache,
        )
        self.routed_all_reduce = (
            PreparedAllReduce(
                scratch.base.expert_out,
                scratch.base.reduced_expert_out,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.routed_all_reduce",
            )
            if has_tp
            else None
        )
        self.routed_norm = (
            PreparedTorchRMSNorm(
                scratch.base.reduced_expert_out,
                weights.routed_expert_norm,
                scratch.base.normed_latent,
                eps=norm_eps,
                session=session,
                name=f"{name}.routed_norm",
            )
            if moe.expert_latent_rms_norm
            else None
        )
        up_source = (
            scratch.base.normed_latent
            if self.routed_norm is not None
            else scratch.base.reduced_expert_out
        )
        self.proj_up = UnquantizedProjection(
            up_source,
            weights.routed_expert_up_proj,
            scratch.base.routed_output,
            session=session,
            name=f"{name}.routed_up",
        )

        self.shared_mlp = PreparedUngatedMLP(
            ffn_source,
            weights.shared_experts.w1,
            weights.shared_experts.w2,
            scratch.base.shared.projected,
            scratch.base.shared.intermediate,
            scratch.base.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=shared_workspace,
            clamp_scale=clamp_scale,
            activation_mode=activation_mode,
            encoded=shared_encoded,
            w2_mx=scratch.base.shared.w2_mx,
        )
        self.shared_all_reduce = (
            PreparedAllReduce(
                scratch.base.shared.output,
                scratch.base.reduced_shared_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.shared_all_reduce",
            )
            if has_tp
            else None
        )

    @property
    def has_routed_collective(self) -> bool:
        return self.routed_all_reduce is not None

    def run_routed_local(
        self,
        shortcut_source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute rank-local routed MoE up to latent reduction (zero collectives)."""
        logits = self.proj_gate(shortcut_source)
        if self.router is not None:
            self.router(logits)
        else:
            assert self._logit_router_prog is not None
            launch_triton(
                _logit_bias_sigmoid_topk_kernel,
                self._logit_router_prog,
                (
                    logits,
                    self._dummy_bias,
                    self._dummy_valid,
                    self.base_scratch.routes.ids,
                    self.base_scratch.routes.weights,
                    logits.stride(0),
                ),
                (self.tokens, 1, 1),
                **self._logit_router_opts,
            )
        self.proj_down(shortcut_source)
        local = self.experts()
        if output is not None and output is not local:
            output.copy_(local)
            return output
        return local

    def finish_routed(
        self,
        local_latent: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-reduce (if TP > 1), normalize, and up-project routed latent outputs."""
        reduced = local_latent if self.routed_all_reduce is None else self.routed_all_reduce(local_latent)
        normed = reduced if self.routed_norm is None else self.routed_norm(reduced)
        return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

    def run_routed(
        self,
        shortcut_source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the complete routed branch (router -> latent down -> EXL3 experts -> norm -> up)."""
        local = self.run_routed_local(shortcut_source)
        return self.finish_routed(local, output=output)

    def run_shared(
        self,
        ffn_source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the post-mixer shared expert MLP and optional TP all-reduce."""
        if self.shared_all_reduce is None:
            return self.shared_mlp(ffn_source, encoded_bases=encoded_bases, output=output)
        local = self.shared_mlp(ffn_source, encoded_bases=encoded_bases)
        reduced = self.shared_all_reduce(local)
        if output is not None and output is not reduced:
            output.copy_(reduced)
            return output
        return reduced

    def __call__(
        self,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        *,
        shared_encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run routed and shared branches serially and return ``(routed_out, shared_out)``."""
        routed = self.run_routed(shortcut_source)
        shared = self.run_shared(ffn_source, encoded_bases=shared_encoded_bases)
        return routed, shared


__all__ = [
    "Exl3LatentMoEScratch",
    "PreparedExl3LatentMoE",
]
