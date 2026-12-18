# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer-1.5-30B DFlash-2 draft geometry and target-model compatibility."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry

REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-assistant"
REVISION = "main"
# BF16 DFlash-2 draft checkpoint size (5 Qwen3 layers + 5-layer fc projector + dyn_conv2 + selector).
DRAFT_BYTES = 5_162_224_640


@dataclass(frozen=True)
class DraftConfig:
    text: dict

    @classmethod
    def load(cls, snapshot: str | Path, target) -> DraftConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, text: dict, target) -> DraftConfig:
        d = text.get("dflash_config", {})
        required = dict(
            model_type="qwen3",
            architectures=["DFlash2DraftModel"],
            hidden_size=6656,
            num_hidden_layers=5,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=19968,
            hidden_act="silu",
            torch_dtype="bfloat16",
            rms_norm_eps=1e-6,
            attention_bias=False,
            attention_dropout=0.0,
            tie_word_embeddings=False,
            rope_scaling=None,
            rope_theta=500000.0,
            sliding_window=2048,
            use_sliding_window=True,
            is_causal=False,
            layer_types=["sliding_attention"] * 5,
            block_size=16,
        )
        if any(name not in text or text[name] != value for name, value in required.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash-2 decoder geometry or arithmetic")
        options = dict(
            projector_type="dflash2",
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=256,
            selector_top_k=16,
            block_size=16,
            use_swa=True,
            swa_window_size=2048,
            causal=False,
            target_layer_ids=[1, 13, 25, 37, 49],
            mask_token_id=201818,
        )
        if any(name not in d or d[name] != value for name, value in options.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash-2 projector, selector, or context geometry")
        if (
            text["hidden_size"] != target.hidden
            or text.get("vocab_size") != target.vocabulary
            or text.get("num_target_layers") != target.layers
            or max(d["target_layer_ids"]) >= target.layers
            or any(
                d.get(name) != target.text[name]
                for name in ("output_multiplier", "final_logit_softcapping")
            )
        ):
            raise ValueError("Muse-Glimmer DFlash-2 draft does not match the target model")
        return cls(text)

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def target_layers(self) -> tuple[int, ...]:
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def block_size(self) -> int:
        return self.text["block_size"]

    @property
    def noise_token(self) -> int:
        return self.text["dflash_config"]["mask_token_id"]

    @property
    def attention(self) -> DraftAttentionGeometry:
        c = self.text
        return DraftAttentionGeometry(
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
            c["head_dim"],
            c["head_dim"],
            c["rope_theta"],
            c["sliding_window"],
        )

    def validate_shard(self, shard) -> None:
        self.attention.local(shard)
        shard.partition(self.text["hidden_size"], alignment=128)
        shard.partition(self.text["intermediate_size"], alignment=128)
