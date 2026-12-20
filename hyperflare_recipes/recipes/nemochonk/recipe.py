# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs for NemoChonk Flash 422B EXL3."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    mxfp8_packed_bytes,
)

# Fixed overhead beyond resident weights, continuation rows, and KV pages (scratch, graphs, CUDA context).
_GRAPH_BYTES = 4 << 30
# Logical 64-token page bytes: 12 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_PLAIN_PAGE_BYTES = 506_880
_SPECULATIVE_PAGE_BYTES = 580_864
_VOCAB_SIZE = 262_144
_HIDDEN_SIZE = 5_632

_CHECKPOINT_REPO = "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
_CHECKPOINT_REVISION = "049e2ade35e2faf982ccf68a7064fb4fa31823e9"
# Base EXL3 3.06 bpw checkpoint (150,051 tensors, 165,515,724,490 B) + Mia lossless MTP (2,072 tensors, 6,521,661,952 B).
_STORED_BYTES = 172_037_386_442
# Base EXL3 + Mia MTP device bytes before dense MXFP8/BF16 load-time expansion.
_DEVICE_BYTES = 172_037_386_442
_DRAFT_BYTES = 6_521_661_952
# Load-time expansion from unpacking backbone dense EXL3 linears to MXFP8/BF16 (routed experts remain native EXL3).
_EXPANSION_BYTES = 8_209_051_020


def _nvfp4_draft_head_bytes(world_size: int) -> int:
    local_rows = _VOCAB_SIZE // world_size
    scale_rows = -(-local_rows // 128) * 128
    scale_cols = -(-(_HIDDEN_SIZE // 16) // 4) * 4
    return local_rows * (_HIDDEN_SIZE // 2) + scale_rows * scale_cols + 4


def _mxfp8_draft_head_bytes(world_size: int) -> int:
    local_rows = _VOCAB_SIZE // world_size
    return mxfp8_packed_bytes(local_rows, _HIDDEN_SIZE)


def _draft_head_bytes(fmt: str, world_size: int) -> int:
    if fmt == "nvfp4":
        return _nvfp4_draft_head_bytes(world_size)
    if fmt == "mxfp8":
        return _mxfp8_draft_head_bytes(world_size)
    raise ValueError(f"unsupported NemoChonk draft head quantization format: {fmt!r}")


def _rank_costs(state_row_bytes: int, page_bytes: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=_GRAPH_BYTES,
    )


def _checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_CHECKPOINT_REPO,
        revision=_CHECKPOINT_REVISION,
        architecture="MistralLarge5ForCausalLM",
        stored_bytes=_STORED_BYTES,
        device_bytes=_DEVICE_BYTES,
        draft_bytes=_DRAFT_BYTES,
        expansion_bytes=_EXPANSION_BYTES,
    )


@dataclass(frozen=True)
class MtpSidecarParameters(ParameterGroup):
    """Optional sidecar path for Mia's lossless BF16+MXFP4 MTP drafter."""

    default_group: ClassVar[str | None] = "speculation options"

    mtp_path: str | None = param(
        None,
        flag="--mtp-path",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="snapshot",
        help="optional path to a sidecar Mia model-mtp.safetensors file or directory",
        status_label=lambda v: f"MTP sidecar {v}" if v else None,
    )


@dataclass(frozen=True)
class NemoChonkParameters(RecipeParameters):
    """Preparation parameters for NemoChonk Flash 422B EXL3."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_head_help_extra=(
            "adds ~792 MiB / world_size (NVFP4) or ~1.46 GiB / world_size (MXFP8) per rank"
        ),
    )
    mtp_sidecar: MtpSidecarParameters = MtpSidecarParameters()

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        fmt = self.draft_quantization.draft_head_quantization
        if (
            fmt is not None
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.world_size is not None
        ):
            weights_bytes += _draft_head_bytes(fmt, context.world_size)
        return weights_bytes


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    if plan.world_size not in (1, 2, 4):
        raise ValueError("NemoChonk Flash 422B EXL3 preparation requires one, two, or four GPUs")
    if plan.world_size == 1 and ranks is not None:
        raise ValueError("single-rank NemoChonk preparation does not use a multi-host rendezvous")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="nemochonk",
    served_model_name="NemoChonk-Flash-422B-A24B-Preview-EXL3",
    prepare=prepare,
    usage=usage,
    # Sampling defaults verified against the Mistral 5 / NemoChonk model card
    # (temperature=1.0, top_p=1.0, min_p=0.005; no author-published parameter ranges).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        _checkpoint("nemochonk-flash"),
        _checkpoint("nemochonk-422b-exl3"),
    ),
    context=1_048_576,
    page_tokens=64,
    verification_rows=0,
    ranks=MappingProxyType(
        {
            2: _rank_costs(38_144_768, _SPECULATIVE_PAGE_BYTES),
            4: _rank_costs(19_405_568, _SPECULATIVE_PAGE_BYTES),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            2: _rank_costs(30_112_000, _PLAIN_PAGE_BYTES),
            4: _rank_costs(15_315_200, _PLAIN_PAGE_BYTES),
        }
    ),
    parameters=NemoChonkParameters(
        max_concurrency=8,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=7,
            token_capacity=64,
        ),
    ),
)

__all__ = [
    "MtpSidecarParameters",
    "NemoChonkParameters",
    "RECIPE",
    "prepare",
    "usage",
]
