# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent FP32/BF16 numerical reference for NemoChonk 422B EXL3 and Mia MTP layers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.deepseek41.exl3 import (
    Exl3DequantCache,
    dequantize_mul1_linear,
)
from hyperflare_recipes.recipes.mistral5.config import DSAConfig, GDPConfig, MoEConfig
from hyperflare_recipes.recipes.mistral5.reference import (
    clamped_relu2_ref,
    dense_ffn_ref,
    gdp_layer_ref,
    mtp_layer_ref,
    rms_norm_ref,
    sigmoid_bias_routing_ref,
    sparse_mqa_layer_ref,
)

from .config import NemoChonkConfig


def dequantize_exl3_prefix(
    raw: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    out_dtype: torch.dtype = torch.float32,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Dequantize one EXL3 MUL1 linear prefix from a raw safetensors mapping."""
    return dequantize_mul1_linear(
        raw[f"{prefix}.trellis"],
        raw[f"{prefix}.suh"],
        raw[f"{prefix}.svh"],
        mul1=raw.get(f"{prefix}.mul1"),
        name=prefix,
        out_dtype=out_dtype,
        cache=cache,
    )


def gdp_exl3_ref(
    x: torch.Tensor,
    raw_attention: Mapping[str, torch.Tensor],
    gdp: GDPConfig,
    *,
    norm_eps: float = 1e-5,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    cache: Exl3DequantCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference for one EXL3 Gated DeltaProduct block."""
    deq: dict[str, torch.Tensor] = {}
    for proj in ("wq", "wk", "wv", "wo_gate", "wo"):
        deq[f"{proj}.weight"] = dequantize_exl3_prefix(
            raw_attention, proj, out_dtype=torch.bfloat16, cache=cache
        )
    for key in (
        "w_decay.weight",
        "w_beta.weight",
        "q_conv1d.weight",
        "k_conv1d.weight",
        "v_conv1d.weight",
        "decay.A_log",
        "decay.dt_bias",
        "o_norm.weight",
    ):
        t = raw_attention[key]
        deq[key] = t.to(torch.bfloat16) if t.dtype == torch.float16 else t
    return gdp_layer_ref(
        x,
        deq,
        gdp,
        norm_eps=norm_eps,
        conv_state=conv_state,
        ssm_state=ssm_state,
    )


def sparse_mqa_exl3_ref(
    x: torch.Tensor,
    raw_attention: Mapping[str, torch.Tensor],
    config: NemoChonkConfig,
    *,
    dsa: DSAConfig | None = None,
    has_indexer: bool = True,
    topk_override: int | None = None,
    cache: Exl3DequantCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference for one EXL3 Sparse MQA + DSA indexer block."""
    deq: dict[str, torch.Tensor] = {}
    for proj in ("wq", "wk", "wv", "wo"):
        deq[f"{proj}.weight"] = dequantize_exl3_prefix(
            raw_attention, proj, out_dtype=torch.bfloat16, cache=cache
        )
    if has_indexer:
        deq["indexer.wq_b.weight"] = dequantize_exl3_prefix(
            raw_attention, "indexer.wq_b", out_dtype=torch.bfloat16, cache=cache
        )
        for key in (
            "indexer.q_input_norm.weight",
            "indexer.q_input_norm.bias",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.wk.weight",
            "indexer.weights_proj.weight",
        ):
            t = raw_attention[key]
            deq[key] = t.to(torch.bfloat16) if t.dtype == torch.float16 else t
    return sparse_mqa_layer_ref(
        x,
        deq,
        config,
        dsa=dsa,
        has_indexer=has_indexer,
        topk_override=topk_override,
        quantize_activation=False,
    )


def latent_moe_exl3_ref(
    ffn_input: torch.Tensor,
    shortcut_input: torch.Tensor,
    raw_ffn: Mapping[str, torch.Tensor],
    moe: MoEConfig,
    *,
    clamp_scale: float = 16.0,
    norm_eps: float = 1e-5,
    cache: Exl3DequantCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32/BF16 reference for one EXL3 Shortcut Latent MoE block.

    Dequantizes only active routed experts per batch so real 512-expert layers
    can be checked directly on GPU without materializing all 512 experts.
    """
    tokens = ffn_input.shape[0]
    gate_w = raw_ffn["gate.weight"].float()
    router_logits = F.linear(shortcut_input.float(), gate_w)
    topk_weights, topk_ids = sigmoid_bias_routing_ref(
        router_logits,
        raw_ffn.get("router_biases"),
        topk=moe.num_experts_per_tok,
        routed_scale=moe.routed_scale,
        bias_space=moe.router_bias_space,
    )
    down_w = dequantize_exl3_prefix(
        raw_ffn, "routed_expert_down_proj", out_dtype=torch.bfloat16, cache=cache
    )
    latent = F.linear(shortcut_input, down_w)

    routed_latent = torch.zeros(
        (tokens, moe.expert_latent_dim), dtype=torch.float32, device=ffn_input.device
    )
    active_experts = torch.unique(topk_ids).tolist()
    deq_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for eid in active_experts:
        w1_f32 = dequantize_exl3_prefix(
            raw_ffn, f"experts.{eid}.w1", out_dtype=torch.float32, cache=cache
        )
        w2_f32 = dequantize_exl3_prefix(
            raw_ffn, f"experts.{eid}.w2", out_dtype=torch.float32, cache=cache
        )
        deq_cache[eid] = (w1_f32, w2_f32)

    latent_f32 = latent.float()
    for t in range(tokens):
        x_t = latent_f32[t : t + 1]
        acc = torch.zeros((1, moe.expert_latent_dim), dtype=torch.float32, device=ffn_input.device)
        for j in range(moe.num_experts_per_tok):
            eid = int(topk_ids[t, j].item())
            w1_f32, w2_f32 = deq_cache[eid]
            h = F.linear(x_t, w1_f32)
            h = clamped_relu2_ref(h.to(ffn_input.dtype), clamp_scale=clamp_scale, round_clamped=False)
            y_e = F.linear(h.float(), w2_f32)
            acc = acc + topk_weights[t, j] * y_e
        routed_latent[t] = acc.squeeze(0)

    routed_normed = rms_norm_ref(
        routed_latent.to(ffn_input.dtype),
        raw_ffn["routed_expert_norm.weight"],
        eps=norm_eps,
    )
    up_w = dequantize_exl3_prefix(
        raw_ffn, "routed_expert_up_proj", out_dtype=torch.bfloat16, cache=cache
    )
    routed_out = F.linear(routed_normed, up_w)

    shared_w1 = dequantize_exl3_prefix(
        raw_ffn, "shared_experts.w1", out_dtype=torch.bfloat16, cache=cache
    )
    shared_w2 = dequantize_exl3_prefix(
        raw_ffn, "shared_experts.w2", out_dtype=torch.bfloat16, cache=cache
    )
    shared_out = dense_ffn_ref(
        ffn_input,
        shared_w1,
        None,
        shared_w2,
        None,
        clamp_scale=clamp_scale,
        quantize_activation=False,
    )
    return routed_out, shared_out


def mtp_mia_ref(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    mtp_weights: Mapping[str, torch.Tensor],
    config: NemoChonkConfig,
    *,
    topk_override: int | None = None,
    quantize_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent BF16+MXFP4 reference for Mia's 3-token MoE MTP drafter."""
    return mtp_layer_ref(
        inputs_embeds,
        hidden_states,
        mtp_weights,
        config,
        topk_override=topk_override,
        quantize_activation=quantize_activation,
    )


__all__ = [
    "dequantize_exl3_prefix",
    "gdp_exl3_ref",
    "latent_moe_exl3_ref",
    "mtp_mia_ref",
    "sparse_mqa_exl3_ref",
]
