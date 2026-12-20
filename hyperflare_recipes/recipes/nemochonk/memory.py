# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP2 expert ownership and explicit per-rank unified-memory accounting."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import mxfp8_packed_bytes

from .config import NemoChonkConfig
from .schema import TensorSpec, expected_tensor_specs

GIB = 1 << 30
DEFAULT_UMA_LIMIT_BYTES = 110 * GIB
_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.")
_MTP_EXPERT_RE = re.compile(r"^mtp_layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.")
Axis = Literal["n", "k", "replicated", "expert"]


def expert_partition(rank: int, world_size: int, num_experts: int = 512) -> tuple[int, int]:
    """Return the contiguous half-open expert-ID interval owned by one TP rank."""
    if type(rank) is not int or type(world_size) is not int or type(num_experts) is not int:
        raise TypeError("rank, world_size, and num_experts must be integers")
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"invalid expert partition rank={rank}, world_size={world_size}")
    if num_experts <= 0 or num_experts % world_size:
        raise ValueError(f"num_experts={num_experts} does not divide across world_size={world_size}")
    width = num_experts // world_size
    return rank * width, (rank + 1) * width


def _is_prefix(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def tensor_parallel_axis(config: NemoChonkConfig, name: str) -> Axis:
    """Return the ownership axis used by the NemoChonk TP2 weight layout.

    Backbone routed experts are partitioned by contiguous expert ID across TP
    ranks (0..255 on rank 0, 256..511 on rank 1 at TP=2). Backbone non-expert
    projections follow the Mistral 5 loader: output-row (N) projections and
    output scales are row-sharded, input-column (K) projections and input scales
    are column-sharded, and replicated tensors remain whole on each rank. EXL3
    ``mul1`` sentinels are scalar metadata and therefore replicated.

    Optional Mia MTP tensors follow the Mistral 5 MTP layout: ``mtp_linear``
    is K-sharded along ``2 * dim / tp``, Sparse MQA ``wq``/``wo`` and
    ``shared_experts`` are N/K-sharded, packed MXFP4 ``mtp_layers.*.experts``
    are intermediate-sharded along ``expert_hidden_dim / tp`` for b12x W4A8
    execution, and norms, single-KV-head ``wk``/``wv``, DSA indexer, router,
    and latent projections are replicated.
    """
    match = _EXPERT_RE.match(name)
    if match is not None:
        return "expert"
    if name.endswith(".mul1"):
        return "replicated"
    if _is_prefix(name, "output"):
        return "n"

    if name.startswith("mtp_"):
        if _is_prefix(name, "mtp_linear"):
            return "k"
        mtp_exp = _MTP_EXPERT_RE.match(name)
        if mtp_exp is not None:
            return "n" if mtp_exp.group(3) == "w1" else "k"
        if ".attention.wq." in name or ".shared_experts.w1." in name:
            return "n"
        if ".attention.wo." in name or ".shared_experts.w2." in name:
            return "k"
        return "replicated"

    for block in config.blocks:
        attn = f"{block.mixer_prefix}.attention"
        if block.is_gdp:
            for projection in (
                "wq", "wk", "wv", "wo_gate", "w_decay", "w_beta",
                "q_conv1d", "k_conv1d", "v_conv1d", "decay.A_log",
                "decay.dt_bias", "o_norm",
            ):
                if _is_prefix(name, f"{attn}.{projection}"):
                    return "n"
            if _is_prefix(name, f"{attn}.wo"):
                return "k"
        else:
            if _is_prefix(name, f"{attn}.wq"):
                return "n"
            if _is_prefix(name, f"{attn}.wo"):
                return "k"

        if not block.has_ffn:
            continue
        ffn = block.ffn_prefix
        assert ffn is not None
        if block.is_dense_ffn:
            if _is_prefix(name, f"{ffn}.ffn.ffn.w1"):
                return "n"
            if _is_prefix(name, f"{ffn}.ffn.ffn.w2"):
                return "k"
        elif block.is_moe:
            if _is_prefix(name, f"{ffn}.shared_experts.w1"):
                return "n"
            if _is_prefix(name, f"{ffn}.shared_experts.w2"):
                return "k"
    return "replicated"


def resident_tensor_bytes(config: NemoChonkConfig, name: str, spec: TensorSpec, rank: int, world_size: int) -> int:
    """Return checkpoint-storage bytes resident for one indexed tensor on one rank."""
    axis = tensor_parallel_axis(config, name)
    if axis == "expert":
        first, last = expert_partition(rank, world_size, config.moe.num_experts)
        expert = int(_EXPERT_RE.match(name).group(2))  # type: ignore[union-attr]
        return spec.nbytes if first <= expert < last else 0
    if axis == "replicated":
        return spec.nbytes
    if spec.logical_shape is not None:
        sharded_plane = (
            name.endswith(".trellis")
            or (axis == "n" and name.endswith(".svh"))
            or (axis == "k" and name.endswith(".suh"))
        )
        if not sharded_plane:
            return spec.nbytes
    if spec.nbytes % world_size:
        raise ValueError(f"{name}: resident bytes {spec.nbytes} do not divide across TP={world_size}")
    return spec.nbytes // world_size


def _is_bf16_dequant_prefix(prefix: str) -> bool:
    """Return True for EXL3 backbone linears loaded as BF16 rather than MXFP8."""
    return (
        prefix == "output"
        or prefix.endswith(".routed_expert_down_proj")
        or prefix.endswith(".routed_expert_up_proj")
    )


def execution_dense_overhead_bytes(config: NemoChonkConfig, rank: int, world_size: int) -> int:
    """Extra per-rank bytes from loading dense EXL3 linears as MXFP8/BF16 while keeping routed experts in EXL3."""
    specs = expected_tensor_specs(config, include_mtp=False)
    exl3_dense_bytes = 0
    runtime_dense_bytes = 0
    seen_prefixes: set[str] = set()
    for name, spec in specs.items():
        if spec.logical_shape is None:
            continue
        axis = tensor_parallel_axis(config, name)
        if axis == "expert":
            continue
        exl3_dense_bytes += resident_tensor_bytes(config, name, spec, rank, world_size)
        prefix = name.rsplit(".", 1)[0]
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        out_dim, in_dim = spec.logical_shape
        if axis == "n":
            local_out, local_in = out_dim // world_size, in_dim
        elif axis == "k":
            local_out, local_in = out_dim, in_dim // world_size
        else:
            local_out, local_in = out_dim, in_dim
        if _is_bf16_dequant_prefix(prefix):
            runtime_dense_bytes += local_out * local_in * 2
        else:
            runtime_dense_bytes += mxfp8_packed_bytes(local_out, local_in)
    return runtime_dense_bytes - exl3_dense_bytes


@dataclass(frozen=True)
class RankUmaBudget:
    """Resident weights plus explicitly selected state, page, and graph storage."""

    rank: int
    world_size: int
    weight_bytes: int
    expert_bytes: int
    replicated_bytes: int
    state_row_bytes: int
    page_bytes: int
    state_rows: int
    pages: int
    graph_bytes: int
    total_bytes: int
    limit_bytes: int
    include_mtp: bool = False
    mtp_weight_bytes: int = 0
    dense_mxfp8_overhead_bytes: int = 0
    execution_total_bytes: int = 0

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB

    @property
    def execution_total_gib(self) -> float:
        return (self.execution_total_bytes or self.total_bytes) / GIB

    @property
    def headroom_bytes(self) -> int:
        return self.limit_bytes - self.total_bytes

    @property
    def execution_headroom_bytes(self) -> int:
        return self.limit_bytes - (self.execution_total_bytes or self.total_bytes)

    @property
    def within_limit(self) -> bool:
        return self.total_bytes <= self.limit_bytes

    @property
    def execution_within_limit(self) -> bool:
        return (self.execution_total_bytes or self.total_bytes) <= self.limit_bytes


def rank_uma_budget(
    config: NemoChonkConfig,
    *,
    rank: int,
    world_size: int = 2,
    state_rows: int = 1,
    pages: int = 1,
    graph_bytes: int = 4 * GIB,
    limit_bytes: int = DEFAULT_UMA_LIMIT_BYTES,
    include_mtp: bool | None = None,
    speculative_tokens: int | None = None,
) -> RankUmaBudget:
    """Account for native EXL3 storage, optional Mia MTP, and runtime reservations per rank.

    Routed backbone experts stay in native 3-bit EXL3 MUL1 storage partitioned
    by contiguous expert ID across ranks (0..255 vs 256..511 at TP=2).
    ``total_bytes`` reports pure checkpoint-representation residency plus state,
    pages, and graph scratch; ``execution_total_bytes`` adds the measured
    ``dense_mxfp8_overhead_bytes`` from unpacking backbone dense EXL3 linears to
    MXFP8 (attention, dense FFNs, DSA indexer, shared experts) and BF16
    (``output`` head and latent projections) at load time.
    """
    if state_rows < 0 or pages < 0 or graph_bytes < 0 or limit_bytes <= 0:
        raise ValueError("state rows, pages, and graph bytes must be nonnegative; limit must be positive")
    use_mtp = (config.mtp is not None) if include_mtp is None else bool(include_mtp)
    if use_mtp and config.mtp is None:
        raise ValueError("include_mtp=True requires a NemoChonkConfig with an MTP declaration")
    shard = TensorParallelShard(rank, world_size)
    config.validate_shard(shard)
    first_expert, last_expert = expert_partition(rank, world_size, config.moe.num_experts)
    specs = expected_tensor_specs(config, include_mtp=use_mtp)
    weight_bytes = 0
    expert_bytes = 0
    replicated_bytes = 0
    mtp_weight_bytes = 0
    for name, spec in specs.items():
        resident = resident_tensor_bytes(config, name, spec, rank, world_size)
        weight_bytes += resident
        if name.startswith("mtp_"):
            mtp_weight_bytes += resident
        match = _EXPERT_RE.match(name)
        if match is not None:
            expert = int(match.group(2))
            if first_expert <= expert < last_expert:
                expert_bytes += resident
        elif tensor_parallel_axis(config, name) == "replicated":
            replicated_bytes += resident

    from hyperflare_recipes.recipes.mistral5.pool import continuation_layout, page_bytes

    spec_tokens = (7 if use_mtp else 0) if speculative_tokens is None else int(speculative_tokens)
    row_bytes = continuation_layout(
        config,
        shard,
        speculative_tokens=spec_tokens,
        include_mtp=use_mtp,
        mtp_trailing_pages=use_mtp,
    ).row_bytes
    logical_page_bytes = page_bytes(config, shard, include_mtp=use_mtp)
    total = weight_bytes + graph_bytes + state_rows * row_bytes + pages * logical_page_bytes
    dense_overhead = execution_dense_overhead_bytes(config, rank, world_size)
    execution_total = total + dense_overhead
    return RankUmaBudget(
        rank=rank,
        world_size=world_size,
        weight_bytes=weight_bytes,
        expert_bytes=expert_bytes,
        replicated_bytes=replicated_bytes,
        state_row_bytes=row_bytes,
        page_bytes=logical_page_bytes,
        state_rows=state_rows,
        pages=pages,
        graph_bytes=graph_bytes,
        total_bytes=total,
        limit_bytes=limit_bytes,
        include_mtp=use_mtp,
        mtp_weight_bytes=mtp_weight_bytes,
        dense_mxfp8_overhead_bytes=dense_overhead,
        execution_total_bytes=execution_total,
    )


__all__ = [
    "DEFAULT_UMA_LIMIT_BYTES",
    "GIB",
    "RankUmaBudget",
    "execution_dense_overhead_bytes",
    "expert_partition",
    "rank_uma_budget",
    "resident_tensor_bytes",
    "tensor_parallel_axis",
]
