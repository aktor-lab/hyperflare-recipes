# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU verification against the real NemoChonk Flash 422B EXL3 metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.nemochonk.checkpoint import inspect_nemochonk_checkpoint
from hyperflare_recipes.recipes.nemochonk.config import load_nemochonk_config
from hyperflare_recipes.recipes.nemochonk.memory import GIB, expert_partition, rank_uma_budget
from hyperflare_recipes.recipes.nemochonk.schema import expected_tensor_specs

SNAPSHOT = Path("/scratch/nemochonk-422b-meta")


def _snapshot() -> Path:
    if not (SNAPSHOT / "model.safetensors.index.json").is_file():
        pytest.skip(f"real NemoChonk metadata is not staged at {SNAPSHOT}")
    return SNAPSHOT


def test_real_config_and_complete_tensor_inventory() -> None:
    root = _snapshot()
    config = load_nemochonk_config(root)
    assert config.dim == 5632
    assert config.n_layers == 92
    assert config.vocab_size == 262144
    assert config.gdp.n_qk_heads == 40
    assert config.dsa.n_heads == 8
    assert config.moe.num_experts == 512
    assert config.moe.num_experts_per_tok == 10
    assert config.moe.expert_latent_dim == 1536
    assert config.moe.expert_hidden_dim == 7168
    assert config.num_gdp_blocks == 40
    assert config.num_sparse_mqa_blocks == 12
    assert config.num_moe_blocks == 36
    assert config.num_dense_ffn_blocks == 4
    assert config.mtp is None
    assert config.vision is None
    assert config.exl3.bits == pytest.approx(3.06)
    assert config.exl3.head_bits == 6

    manifest = inspect_nemochonk_checkpoint(root)
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    specs = expected_tensor_specs(config)
    assert len(specs) == len(index["weight_map"]) == 150051
    assert set(specs) == set(index["weight_map"])
    assert not manifest.complete
    assert manifest.metadata_only == (not manifest.tensors)
    if manifest.tensors:
        assert set(manifest.tensors) <= set(index["weight_map"])
        assert len(manifest.shards) == len({index["weight_map"][name] for name in manifest.tensors})


def test_tp2_geometry_and_contiguous_expert_ownership() -> None:
    config = load_nemochonk_config(_snapshot())
    assert expert_partition(0, 2) == (0, 256)
    assert expert_partition(1, 2) == (256, 512)
    owned = [set(range(*expert_partition(rank, 2))) for rank in range(2)]
    assert owned[0].isdisjoint(owned[1])
    assert owned[0] | owned[1] == set(range(512))
    for rank in range(2):
        config.validate_shard(TensorParallelShard(rank, 2))
    with pytest.raises(ValueError):
        config.validate_shard(TensorParallelShard(0, 3))
    with pytest.raises(ValueError):
        expert_partition(2, 2)


def test_explicit_per_rank_uma_budget() -> None:
    config = load_nemochonk_config(_snapshot())
    budgets = [rank_uma_budget(config, rank=rank, state_rows=8, pages=4096) for rank in range(2)]
    for budget in budgets:
        assert budget.page_bytes == 506880
        assert budget.expert_bytes > 0
        assert budget.total_bytes <= 110 * GIB
        assert budget.within_limit
    assert budgets[0].weight_bytes == budgets[1].weight_bytes
    assert budgets[0].expert_bytes == budgets[1].expert_bytes
