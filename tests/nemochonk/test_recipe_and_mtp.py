# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU verification for NemoChonk 422B EXL3 + optional Mia 6.1G MTP, TP2 sharding, UMA budgets, and recipe contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.mistral5.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.nemochonk.checkpoint import inspect_nemochonk_checkpoint
from hyperflare_recipes.recipes.nemochonk.config import load_nemochonk_config
from hyperflare_recipes.recipes.nemochonk.memory import (
    DEFAULT_UMA_LIMIT_BYTES,
    GIB,
    expert_partition,
    rank_uma_budget,
    resident_tensor_bytes,
    tensor_parallel_axis,
)
from hyperflare_recipes.recipes.nemochonk.recipe import RECIPE
from hyperflare_recipes.recipes.nemochonk.schema import (
    expected_mtp_tensor_specs,
    expected_tensor_specs,
    validate_tensor_inventory,
)
from hyperflare_recipes.recipes.nemochonk.weights import planned_nemochonk_shard_shapes

SNAPSHOT = Path("/scratch/nemochonk-422b-meta")
MTP_DIR = SNAPSHOT / "mtp"


def _require_base_and_mtp() -> tuple[Path, Path]:
    if not (SNAPSHOT / "model.safetensors.index.json").is_file():
        pytest.skip(f"real NemoChonk metadata is not staged at {SNAPSHOT}")
    if not (MTP_DIR / "model.safetensors.index.json").is_file():
        pytest.skip(f"real Mia MTP metadata is not staged at {MTP_DIR}")
    return SNAPSHOT, MTP_DIR


def test_base_plus_mia_mtp_complete_inventory_152123_keys() -> None:
    root, mtp_dir = _require_base_and_mtp()
    config = load_nemochonk_config(root, mtp_path=mtp_dir)
    assert config.mtp is not None
    assert config.mtp.n_layers == 1
    assert config.mtp.depth == 3
    assert config.mtp.is_moe is True
    assert config.mtp.shortcut_moe is False
    assert config.moe.router_bias_space == "logit"

    mtp_specs = expected_mtp_tensor_specs(config)
    assert len(mtp_specs) == 2072

    all_specs = expected_tensor_specs(config)
    assert len(all_specs) == 150051 + 2072 == 152123

    mtp_index = json.loads((mtp_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert len(mtp_index["weight_map"]) == 152123
    assert set(all_specs) == set(mtp_index["weight_map"])

    # Overlay mode: base snapshot + sidecar mtp_path validates shard 1 + full model-mtp.safetensors headers.
    overlay = inspect_nemochonk_checkpoint(root, mtp_path=mtp_dir)
    assert overlay.has_mtp is True
    assert overlay.mtp_complete is True
    assert len(overlay.weight_map) == 152123
    assert sum(1 for k in overlay.tensors if k.startswith("mtp_")) == 2072

    # Direct merged-index mode from mtp subdirectory also validates all 152,123 keys and 2,072 MTP headers.
    direct = inspect_nemochonk_checkpoint(mtp_dir)
    assert direct.has_mtp is True
    assert direct.mtp_complete is True
    assert len(direct.weight_map) == 152123

    # Forcing include_mtp=False strips MTP keys cleanly and validates base-only 150,051 keys.
    base_only = inspect_nemochonk_checkpoint(mtp_dir, include_mtp=False)
    assert base_only.has_mtp is False
    assert len(base_only.weight_map) == 150051


def test_inventory_validation_fails_closed_on_missing_or_corrupt_keys() -> None:
    root, mtp_dir = _require_base_and_mtp()
    config = load_nemochonk_config(root, mtp_path=mtp_dir)
    quant = json.loads((root / "quantization_config.json").read_text(encoding="utf-8"))
    wm = dict(json.loads((mtp_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"])

    missing_one = dict(wm)
    missing_one.pop("mtp_linear.weight")
    with pytest.raises(ValueError, match="NemoChonk tensor inventory mismatch"):
        validate_tensor_inventory(config, quant, missing_one)

    extra_one = dict(wm)
    extra_one["mtp_layers.0.unexpected.weight"] = "model-mtp.safetensors"
    with pytest.raises(ValueError, match="NemoChonk tensor inventory mismatch"):
        validate_tensor_inventory(config, quant, extra_one)


def test_tp2_sharding_geometry_backbone_and_mtp() -> None:
    root, mtp_dir = _require_base_and_mtp()
    config = load_nemochonk_config(root, mtp_path=mtp_dir)
    assert expert_partition(0, 2, 512) == (0, 256)
    assert expert_partition(1, 2, 512) == (256, 512)

    specs = expected_tensor_specs(config)
    # Backbone routed experts: strictly disjoint between ranks.
    e0_key = "layers.5.experts.0.w1.trellis"
    e255_key = "layers.5.experts.255.w1.trellis"
    e256_key = "layers.5.experts.256.w1.trellis"
    e511_key = "layers.5.experts.511.w1.trellis"
    assert resident_tensor_bytes(config, e0_key, specs[e0_key], 0, 2) == specs[e0_key].nbytes
    assert resident_tensor_bytes(config, e0_key, specs[e0_key], 1, 2) == 0
    assert resident_tensor_bytes(config, e255_key, specs[e255_key], 0, 2) == specs[e255_key].nbytes
    assert resident_tensor_bytes(config, e255_key, specs[e255_key], 1, 2) == 0
    assert resident_tensor_bytes(config, e256_key, specs[e256_key], 0, 2) == 0
    assert resident_tensor_bytes(config, e256_key, specs[e256_key], 1, 2) == specs[e256_key].nbytes
    assert resident_tensor_bytes(config, e511_key, specs[e511_key], 0, 2) == 0
    assert resident_tensor_bytes(config, e511_key, specs[e511_key], 1, 2) == specs[e511_key].nbytes

    # MTP sharded vs replicated axes.
    assert tensor_parallel_axis(config, "mtp_linear.weight") == "k"
    assert tensor_parallel_axis(config, "mtp_layers.0.attention.wq.weight") == "n"
    assert tensor_parallel_axis(config, "mtp_layers.0.attention.wo.weight") == "k"
    assert tensor_parallel_axis(config, "mtp_layers.0.attention.wk.weight") == "replicated"
    assert tensor_parallel_axis(config, "mtp_layers.0.attention.wv.weight") == "replicated"
    assert tensor_parallel_axis(config, "mtp_layers.0.attention.indexer.wq_b.weight") == "replicated"
    assert tensor_parallel_axis(config, "mtp_layers.0.shared_experts.w1.weight") == "n"
    assert tensor_parallel_axis(config, "mtp_layers.0.shared_experts.w2.weight") == "k"
    assert tensor_parallel_axis(config, "mtp_layers.0.experts.0.w1.weight") == "n"
    assert tensor_parallel_axis(config, "mtp_layers.0.experts.0.w2.weight") == "k"
    assert tensor_parallel_axis(config, "mtp_layers.0.gate.weight") == "replicated"
    assert tensor_parallel_axis(config, "mtp_norm.weight") == "replicated"

    shapes_r0 = planned_nemochonk_shard_shapes(config, TensorParallelShard(0, 2), include_mtp=True)
    shapes_r1 = planned_nemochonk_shard_shapes(config, TensorParallelShard(1, 2), include_mtp=True)
    assert shapes_r0 == shapes_r1
    assert shapes_r0["moe.experts.local_count"] == (256,)
    assert shapes_r0["moe.experts.w1_suh"] == (256, 1536)
    assert shapes_r0["moe.experts.w1_svh"] == (256, 7168)
    assert shapes_r0["mtp.linear"] == (5632, 5632)
    assert shapes_r0["mtp.experts.w1_weight"] == (512, 3584, 768)
    assert shapes_r0["mtp.experts.w2_weight"] == (512, 1536, 1792)


def test_uma_budget_base_and_plus_mtp_within_110gib_per_spark() -> None:
    root, mtp_dir = _require_base_and_mtp()
    cfg_base = load_nemochonk_config(root)
    cfg_mtp = load_nemochonk_config(root, mtp_path=mtp_dir)

    b_base_0 = rank_uma_budget(cfg_base, rank=0, world_size=2, state_rows=8, pages=4096, include_mtp=False)
    b_base_1 = rank_uma_budget(cfg_base, rank=1, world_size=2, state_rows=8, pages=4096, include_mtp=False)
    assert b_base_0 == replace_rank(b_base_1, 0)
    assert b_base_0.within_limit
    assert b_base_0.execution_within_limit
    assert b_base_0.execution_total_bytes < DEFAULT_UMA_LIMIT_BYTES
    assert b_base_0.mtp_weight_bytes == 0

    b_mtp_0 = rank_uma_budget(cfg_mtp, rank=0, world_size=2, state_rows=8, pages=4096, include_mtp=True)
    b_mtp_1 = rank_uma_budget(cfg_mtp, rank=1, world_size=2, state_rows=8, pages=4096, include_mtp=True)
    assert b_mtp_0 == replace_rank(b_mtp_1, 0)
    assert b_mtp_0.within_limit
    assert b_mtp_0.execution_within_limit
    assert b_mtp_0.execution_total_bytes < DEFAULT_UMA_LIMIT_BYTES
    assert b_mtp_0.mtp_weight_bytes > 3 * GIB
    assert b_mtp_0.page_bytes == 580864
    assert b_mtp_0.state_row_bytes == 38144768
    assert b_mtp_0.execution_total_bytes > b_base_0.execution_total_bytes


def replace_rank(budget, rank: int):
    from dataclasses import replace

    return replace(budget, rank=rank)


def test_recipe_registration_and_declared_rank_costs_match_pool() -> None:
    root, mtp_dir = _require_base_and_mtp()
    resolved = resolve("nemochonk-flash")
    assert resolved.recipe is RECIPE
    assert resolved.recipe.name == "nemochonk"
    assert resolved.checkpoint.repository == "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
    assert resolved.checkpoint.revision == "049e2ade35e2faf982ccf68a7064fb4fa31823e9"
    assert resolve("nemochonk-422b-exl3").recipe is RECIPE
    assert resolve(str(root)).recipe is RECIPE

    cfg_base = load_nemochonk_config(root)
    cfg_mtp = load_nemochonk_config(root, mtp_path=mtp_dir)
    for tp in (2, 4):
        shard = TensorParallelShard(0, tp)
        plain_costs = RECIPE.plain_ranks[tp]
        assert plain_costs.state_row_bytes == continuation_layout(cfg_base, shard).row_bytes
        assert plain_costs.page_bytes == page_bytes(cfg_base, shard)
        spec_costs = RECIPE.ranks[tp]
        assert spec_costs.state_row_bytes == continuation_layout(
            cfg_mtp, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True
        ).row_bytes
        assert spec_costs.page_bytes == page_bytes(cfg_mtp, shard, include_mtp=True)
