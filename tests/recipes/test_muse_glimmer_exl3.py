# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Muse-Glimmer-1.5-30B EXL3 (3.0-6.0 bpw) recipe, planning, weights, DFlash-2, and frontend."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import struct

import pytest
import torch
from safetensors.torch import save_file

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.trellis_linear import (
    EXL3_MUL1_SENTINEL,
    exl3_tile_i16,
)
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.muse_glimmer import contract as glimmer_contract
from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.muse_glimmer.config import (
    ModelConfig,
    VISION_TOWER_BF16_BYTES,
    estimate_bf16_text_bytes,
    estimate_exl3_text_bytes,
)
from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
from hyperflare_recipes.recipes.muse_glimmer.frontend import (
    FRONTEND,
    prepare_frontend,
    runtime_assets,
    template_asset,
)
from hyperflare_recipes.recipes.muse_glimmer.model import decoder_layer, norm
from hyperflare_recipes.recipes.muse_glimmer.pool import (
    ContinuationPool,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE
from hyperflare_recipes.recipes.muse_glimmer.weights import (
    LayerWeights,
    MuseGlimmerWeightLoader,
    inspect_vision_preservation,
    is_vision_tensor_name,
)

GIB = 1 << 30
_REAL_SNAPSHOT_ENV = os.environ.get("FLARE_MUSE_GLIMMER_SNAPSHOT")
REAL_SNAPSHOT = Path(_REAL_SNAPSHOT_ENV) if _REAL_SNAPSHOT_ENV else None


def _u32_to_i32(value: int) -> torch.Tensor:
    signed = struct.unpack("<i", struct.pack("<I", value & 0xFFFFFFFF))[0]
    return torch.tensor(signed, dtype=torch.int32)


def _muse_glimmer_base_config(*, exl3_bits: int | float | None = 4.0, head_bits: int = 6,
                              codebook: str = "mul1", num_layers: int = 52) -> dict:
    layer_types = [
        "full_attention" if i % 4 == 3 else "sliding_attention"
        for i in range(num_layers)
    ]
    layer_rope_theta = [0.0 if t == "full_attention" else 500000.0 for t in layer_types]
    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "eos_token_id": [200001, 200008],
            "rope_parameters": {"rope_type": "default"},
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 1408,
            "num_hidden_layers": 40,
        },
    }
    if exl3_bits is not None:
        cfg["quantization_config"] = {
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": exl3_bits,
            "head_bits": head_bits,
            "out_scales": "always",
            "codebook": codebook,
        }
    return cfg


def _muse_glimmer_draft_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 6656,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 19968,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "rope_scaling": None,
        "rope_theta": 500000.0,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 5,
        "block_size": 16,
        "vocab_size": 202048,
        "num_target_layers": 52,
        "dflash_config": {
            "projector_type": "dflash2",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "block_size": 16,
            "use_swa": True,
            "swa_window_size": 2048,
            "causal": False,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "mask_token_id": 201818,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
        },
    }


@pytest.mark.parametrize("bits", [3.0, 3.5, 4.0, 5.0, 6.0])
def test_exl3_ladder_config_and_planning_fit_sm120_and_sm121(tmp_path: Path, bits: float):
    """All 5 EXL3 ladder rungs (3.0/3.5/4.0/5.0/6.0 bpw) resolve cleanly and fit 32GB/96GB SM120 + 121GB SM121."""
    ckpt_dir = tmp_path / f"Muse-Glimmer-1.5-30B-EXL3-{bits}bpw"
    ckpt_dir.mkdir()
    raw = _muse_glimmer_base_config(exl3_bits=bits)
    (ckpt_dir / "config.json").write_text(json.dumps(raw))
    cfg = ModelConfig.from_dict(raw)
    expected_text_bytes = estimate_exl3_text_bytes(cfg, world_size=1)
    stored_with_vision = expected_text_bytes + VISION_TOWER_BF16_BYTES
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": stored_with_vision}, "weight_map": {}})
    )

    resolved = resolve(str(ckpt_dir))
    assert resolved.recipe is RECIPE
    # Text-only device bytes must NOT charge the untouched -vb 16 BF16 vision tower.
    assert resolved.checkpoint.device_bytes == expected_text_bytes
    assert resolved.checkpoint.stored_bytes == stored_with_vision

    plain_params = replace(RECIPE.parameters, max_concurrency=4, speculation=None)
    dflash_params = replace(RECIPE.parameters, max_concurrency=4)
    bf16_kv_params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        speculation=None,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="bf16"),
    )

    # 32 GB SM120 (RTX PRO 4500): all 5 rungs fit TP1 plain FP8 KV!
    gpu_32 = (planning.Gpu(0, "NVIDIA RTX PRO 4500", "GPU-0", 32 * GIB, 31 * GIB, (12, 0)),)
    plan_32 = planning.plan(resolved.recipe, resolved.checkpoint, gpu_32, selected=(0,),
                            parameters=plain_params, reserve_bytes=0)
    assert plan_32.fits, f"EXL3 {bits}bpw should fit 32GB SM120 TP1"
    assert plan_32.world_size == 1

    # 96 GB SM120 (RTX PRO 6000) & 121 GB SM121 (GB10): all 5 rungs fit TP1 plain, DFlash-2, and BF16 KV!
    for label, total_gib, cap in (("sm120-96g", 96, (12, 0)), ("sm121-121g", 121, (12, 1))):
        gpus = (planning.Gpu(0, label, "GPU-0", total_gib * GIB, (total_gib - 1) * GIB, cap),)
        for params in (plain_params, dflash_params, bf16_kv_params):
            p = planning.plan(resolved.recipe, resolved.checkpoint, gpus, selected=(0,),
                              parameters=params, reserve_bytes=0)
            assert p.fits, f"EXL3 {bits}bpw should fit {label}"
            assert p.world_size == 1


def test_tp1_tp2_tp4_sharding_and_vocabulary_alignment():
    cfg = ModelConfig.from_dict(_muse_glimmer_base_config(exl3_bits=4.0))
    assert cfg.padded_vocabulary == 202112

    expected_vocab = {
        1: [(0, 202112, 202112)],
        2: [(0, 101120, 101120), (101120, 202112, 101120)],
        4: [
            (0, 50560, 50560),
            (50560, 101120, 50560),
            (101120, 151680, 50560),
            (151680, 202112, 50560),
        ],
    }
    for world_size, expected_parts in expected_vocab.items():
        for rank in range(world_size):
            shard = TensorParallelShard(rank, world_size)
            cfg.validate_shard(shard)
            part = cfg.exl3_vocabulary_partition(shard)
            assert part == expected_parts[rank]
            assert part[0] % 128 == 0 and part[1] % 128 == 0 and part[2] % 128 == 0

    # TP8 fails closed because hidden_size=6656 is not divisible by 8*128=1024
    with pytest.raises(ValueError):
        cfg.validate_shard(TensorParallelShard(0, 8))


def test_continuation_pool_layout_matches_declared_rank_costs():
    cfg = ModelConfig.from_dict(_muse_glimmer_base_config(exl3_bits=4.0))
    cfg_draft = replace(cfg, draft=DraftConfig.from_dict(_muse_glimmer_draft_config(), cfg))

    for world_size in (1, 2, 4):
        shard = TensorParallelShard(0, world_size)
        plain_row = continuation_layout(cfg, shard, kv_dtype="fp8", dflash=False).row_bytes
        plain_page = page_bytes(cfg, shard, kv_dtype="fp8")
        assert plain_row == RECIPE.plain_ranks[world_size].state_row_bytes
        assert plain_page == RECIPE.plain_ranks[world_size].page_bytes

        dflash_row = continuation_layout(cfg_draft, shard, kv_dtype="fp8", dflash=True).row_bytes
        dflash_page = page_bytes(cfg_draft, shard, kv_dtype="fp8")
        assert dflash_row == RECIPE.ranks[world_size].state_row_bytes
        assert dflash_page == RECIPE.ranks[world_size].page_bytes

        # BF16 KV doubles both row and page bytes cleanly
        assert continuation_layout(cfg, shard, kv_dtype="bf16", dflash=False).row_bytes == plain_row * 2
        assert page_bytes(cfg, shard, kv_dtype="bf16") == plain_page * 2
        assert continuation_layout(cfg_draft, shard, kv_dtype="bf16", dflash=True).row_bytes == dflash_row * 2


def test_contract_codec_layout_for_fp8_and_bf16_kv():
    cfg = ModelConfig.from_dict(_muse_glimmer_base_config(exl3_bits=4.0, num_layers=4))
    shard = TensorParallelShard(0, 1)
    for kv_dtype in ("fp8", "bf16"):
        pool = ContinuationPool.allocate(
            cfg, shard, slots=2, pages=4, device="cpu", kv_dtype=kv_dtype, dflash=False
        )
        buffers = {"state_pool": pool.backing}
        built = glimmer_contract.prepare({}, buffers, pool, vocabulary=cfg.vocabulary, kv_dtype=kv_dtype)
        assert built["cache"]["page_tokens"] == 128
        assert built["vocabulary"] == cfg.vocabulary
        assert built["frontend"] == FRONTEND


def test_exl3_weight_loader_selection_vb16_vision_and_layer_mapping(tmp_path: Path, monkeypatch):
    """Synthetic indexed EXL3 checkpoint (3.5 bpw + -vb 16 BF16 vision) loads every layer tensor and skips vision."""
    num_layers = 4
    h, inter = 256, 512
    q_heads, kv_heads, head_dim = 4, 2, 128  # q_dim=512, kv_dim=256
    vocab = 320  # padded to 384 (3 * 128)
    bits = 3.5
    head_bits = 6
    tile_i16 = exl3_tile_i16(bits)
    head_tile_i16 = exl3_tile_i16(head_bits)

    raw = _muse_glimmer_base_config(exl3_bits=bits, head_bits=head_bits, num_layers=num_layers)
    raw["text_config"].update(
        hidden_size=h,
        intermediate_size=inter,
        num_attention_heads=q_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))

    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": torch.zeros((vocab, h), dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones((h,), dtype=torch.bfloat16),
    }

    def add_exl3(prefix: str, out_f: int, in_f: int, t_i16: int):
        tensors[f"{prefix}.trellis"] = torch.zeros((in_f // 16, out_f // 16, t_i16), dtype=torch.int16)
        tensors[f"{prefix}.suh"] = torch.ones((in_f,), dtype=torch.float16)
        tensors[f"{prefix}.svh"] = torch.ones((out_f,), dtype=torch.float16)
        tensors[f"{prefix}.mul1"] = _u32_to_i32(EXL3_MUL1_SENTINEL)

    add_exl3("lm_head", 384, h, head_tile_i16)
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}"
        add_exl3(f"{p}.self_attn.q_proj", q_heads * head_dim, h, tile_i16)
        add_exl3(f"{p}.self_attn.k_proj", kv_heads * head_dim, h, tile_i16)
        add_exl3(f"{p}.self_attn.v_proj", kv_heads * head_dim, h, tile_i16)
        add_exl3(f"{p}.self_attn.gate_proj", q_heads * head_dim, h, tile_i16)
        add_exl3(f"{p}.self_attn.o_proj", h, q_heads * head_dim, tile_i16)
        add_exl3(f"{p}.mlp.gate_proj", inter, h, tile_i16)
        add_exl3(f"{p}.mlp.up_proj", inter, h, tile_i16)
        add_exl3(f"{p}.mlp.down_proj", h, inter, tile_i16)
        for norm_name in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            tensors[f"{p}.{norm_name}"] = torch.zeros((h,), dtype=torch.bfloat16)

    # Untouched -vb 16 BF16 vision tensors (must be ignored by text loader and pass preservation check)
    tensors["model.vision_tower.encoder.layers.0.self_attn.q_proj.weight"] = torch.zeros((16, 16), dtype=torch.bfloat16)
    tensors["model.vision_adapter.proj.weight"] = torch.zeros((16, 16), dtype=torch.bfloat16)
    tensors["model.vision_projection.linear.weight"] = torch.zeros((16, 16), dtype=torch.bfloat16)

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    total_size = sum(t.nbytes for t in tensors.values())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {k: shard_name for k in tensors}})
    )
    manifest = inspect_indexed_checkpoint(tmp_path)

    # Vision preservation passes for BF16 vision, fails closed if any vision tensor is EXL3-quantized
    report = inspect_vision_preservation(tensors)
    assert report == {"vision_tensor_count": 3, "quantized_vision_count": 0}
    with pytest.raises(ValueError, match="-vb 16"):
        inspect_vision_preservation({**tensors, "model.vision_tower.fc.trellis": True})

    # Stub load_trellis_linear to return sliced CPU parts (prepare_trellis256_dense_weight requires CUDA)
    def _cpu_trellis_stub(self, prefix, *, rows=None, columns=None, pad_rows_to=None, params_dtype=None, temporary=False):
        del params_dtype, temporary
        return self.load_trellis_linear_parts(
            prefix, rows=rows, columns=columns, pad_rows_to=pad_rows_to, temporary=True
        )

    monkeypatch.setattr(MuseGlimmerWeightLoader, "load_trellis_linear", _cpu_trellis_stub)

    class _CpuSession:
        def flush(self):
            pass

    for world_size in (1, 2):
        for rank in range(world_size):
            shard = TensorParallelShard(rank, world_size)
            loader = MuseGlimmerWeightLoader(manifest, torch.device("cpu"), shard=shard)
            selected = loader._selected_names()
            assert not any(is_vision_tensor_name(n) for n in selected)
            loader._sources = {name: tensors[name] for name in selected}
            loader._session = _CpuSession()
            loader._copy = lambda dst, src, **_kw: dst.copy_(src)
            loader.load_tensor = lambda name, dtype=None, extent=None, temporary=False, _t=loader._sources: (
                _t[name][extent] if extent is not None else _t[name]
            ).to(dtype or _t[name].dtype)

            head_t, head_suh, head_svh, head_cb, _ = loader.load_head()
            assert head_cb == "mul1"
            # TP1: 384 rows; TP2: width 256 (rank 0: 256 real; rank 1: 128 real + 128 zero-padded)
            expected_head_n = 384 if world_size == 1 else 256
            assert head_t.shape == (h // 16, expected_head_n // 16, head_tile_i16)
            assert head_suh.shape == (h,)
            assert head_svh.shape == (expected_head_n,)
            if world_size == 2 and rank == 1:
                assert torch.all(head_svh[128:] == 0)

            lw = loader.load_layer(0)
            assert isinstance(lw, LayerWeights)
            assert lw.qkv is None and lw.mlp_gate_up is None
            assert lw.q_proj[0].shape == (h // 16, (q_heads * head_dim // world_size) // 16, tile_i16)
            assert lw.k_proj[0].shape == (h // 16, (kv_heads * head_dim // world_size) // 16, tile_i16)
            assert lw.output[0].shape == ((q_heads * head_dim // world_size) // 16, h // 16, tile_i16)
            assert lw.mlp_gate[0].shape == (h // 16, (inter // world_size) // 16, tile_i16)
            assert lw.mlp_down[0].shape == ((inter // world_size) // 16, h // 16, tile_i16)
            assert lw.post_attention_norm.shape == (h,)


def test_canonical_muse_glimmer_4_norm_sandwich_matches_transformers():
    """Verify Muse-Glimmer decoder_layer uses 4 centered norms (1+w), eps 1e-5/1e-8, and no residual gates."""
    raw = _muse_glimmer_base_config(exl3_bits=4.0, num_layers=4)
    raw["text_config"].update(hidden_size=128, intermediate_size=256, num_attention_heads=2, num_key_value_heads=1)
    cfg = ModelConfig.from_dict(raw)

    w = LayerWeights(
        output=None,
        input_norm=torch.full((128,), 0.1, dtype=torch.bfloat16),
        post_attention_norm=torch.full((128,), 0.2, dtype=torch.bfloat16),
        pre_feedforward_norm=torch.full((128,), 0.3, dtype=torch.bfloat16),
        post_feedforward_norm=torch.full((128,), 0.4, dtype=torch.bfloat16),
        mlp_down=None,
    )

    class _IdentityAttn(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states, None

    class _IdentityMlp(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    layer = decoder_layer(cfg, w, _IdentityAttn(), _IdentityMlp())
    assert not hasattr(layer, "post_attention_residual_gate")
    assert not hasattr(layer, "post_feedforward_residual_gate")
    assert layer.input_layernorm.eps == pytest.approx(1e-5)
    assert layer.post_attention_layernorm.eps == pytest.approx(1e-8)
    assert layer.pre_feedforward_layernorm.eps == pytest.approx(1e-5)
    assert layer.post_feedforward_layernorm.eps == pytest.approx(1e-8)

    x = torch.randn(1, 3, 128, dtype=torch.bfloat16)
    out = layer(x)
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # Weightless embed_norm vs scaled final norm
    en = norm("rms", dimension=128, eps=1e-5, with_scale=False)
    fn = norm("rms", torch.ones(128, dtype=torch.bfloat16), dimension=128, eps=1e-5)
    assert torch.allclose(en(x), fn(x), atol=1e-4)


def test_dflash2_draft_config_and_cli_options(tmp_path: Path):
    target = ModelConfig.from_dict(_muse_glimmer_base_config(exl3_bits=4.0))
    draft = DraftConfig.from_dict(_muse_glimmer_draft_config(), target)
    assert draft.block_size == 16
    assert draft.target_layers == (1, 13, 25, 37, 49)
    assert draft.noise_token == 201818
    for world_size in (1, 2, 4):
        draft.validate_shard(TensorParallelShard(0, world_size))

    bad = copy.deepcopy(_muse_glimmer_draft_config())
    bad["dflash_config"]["mask_token_id"] = 201817  # Muse-Spark mask token, not Muse-Glimmer
    with pytest.raises(ValueError, match="DFlash-2"):
        DraftConfig.from_dict(bad, target)

    # CLI flags: --no-mtp, --kv-cache-dtype bf16, --mtp-draft-tokens 15 (on both HF alias and local EXL3 dir)
    exl3_dir = tmp_path / "exl3-4bpw"
    exl3_dir.mkdir()
    (exl3_dir / "config.json").write_text(json.dumps(_muse_glimmer_base_config(exl3_bits=4.0)))
    (exl3_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 16 << 30}, "weight_map": {}})
    )
    resolved_exl3 = resolve(str(exl3_dir))
    assert resolved_exl3.recipe is RECIPE

    args_plain = parse_args(["export", str(exl3_dir), "--no-mtp", "--kv-cache-dtype", "bf16"],
                            recipes=recipes())
    params_plain = preparation.resolve_parameters(resolved_exl3, args_plain)
    assert params_plain.speculation is None
    assert params_plain.kv_cache_dtype.dtype == "bf16"

    args_dflash = parse_args(["export", "muse-glimmer-1.5-30b", "--mtp-draft-tokens", "15"],
                             recipes=recipes())
    params_dflash = preparation.resolve_parameters(resolve("muse-glimmer-1.5-30b"), args_dflash)
    assert params_dflash.speculation.draft_tokens == 15
    assert params_dflash.speculation.max_draft_tokens == 15

    # PreparationConfig accepts TP1/TP2/TP4 and rejects invalid context/world_size
    PreparationConfig(devices=(0,), context=262144)
    PreparationConfig(devices=(0, 1), context=1_048_576)
    with pytest.raises(ValueError, match="1, 2, or 4"):
        PreparationConfig(devices=(0, 1, 2))


def test_fail_closed_config_rejections():
    base = _muse_glimmer_base_config(exl3_bits=4.0)
    for mutate, match in (
        (lambda c: c["quantization_config"].update(quant_method="awq"), "native EXL3 or BF16"),
        (lambda c: c["quantization_config"].update(vision_bits=4), "-vb 16"),
        (lambda c: c["quantization_config"].update(codebook="lut_fp16"), "codebook"),
        (lambda c: c["text_config"].update(head_dim=64), "geometry"),
        (lambda c: c["text_config"].update(tie_word_embeddings=True), "arithmetic"),
        (lambda c: c["text_config"].update(attention_bias=True), "arithmetic"),
        (lambda c: c["text_config"].update(qk_scale_factor=0.0), "qk_scale_factor"),
    ):
        broken = copy.deepcopy(base)
        mutate(broken)
        with pytest.raises(ValueError, match=match):
            ModelConfig.from_dict(broken)


def test_real_muse_glimmer_1p5_30b_checkpoint_metadata_and_frontend():
    """Validate real Muse-Glimmer-1.5-30B snapshot metadata, template patch, and vision count when configured."""
    if REAL_SNAPSHOT is None or not (REAL_SNAPSHOT / "config.json").is_file():
        pytest.skip("requires FLARE_MUSE_GLIMMER_SNAPSHOT pointing to a local Muse-Glimmer-1.5-30B snapshot")

    cfg = ModelConfig.load(REAL_SNAPSHOT)
    assert not cfg.is_exl3
    assert cfg.layers == 52
    assert cfg.hidden == 6656
    assert cfg.intermediate == 19968
    assert cfg.vocabulary == 202048
    assert sum(1 for i in range(cfg.layers) if cfg.attention(i).window == 2048) == 39
    assert sum(1 for i in range(cfg.layers) if cfg.attention(i).window == -1) == 13
    assert sum(1 for i in range(cfg.layers) if cfg.attention(i).rotary_dim == 0) == 13
    assert cfg.text["qk_scale_factor"] == pytest.approx(3.87)
    assert cfg.text["output_multiplier"] == pytest.approx(0.19611613513818404)
    assert cfg.text["final_logit_softcapping"] == pytest.approx(20.0)
    index = json.loads((REAL_SNAPSHOT / "model.safetensors.index.json").read_text())
    expected_bf16_resident = (
        index["metadata"]["total_size"] - VISION_TOWER_BF16_BYTES + (cfg.padded_vocabulary - cfg.vocabulary) * cfg.hidden * 2
    )
    assert estimate_bf16_text_bytes(cfg, world_size=1) == expected_bf16_resident
    report = inspect_vision_preservation(index["weight_map"])
    assert report["vision_tensor_count"] == 809
    assert report["quantized_vision_count"] == 0

    assets = runtime_assets(REAL_SNAPSHOT)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert "{%- generation %}" not in assets["chat_template"]["text"]
    assert "{%- endgeneration %}" not in assets["chat_template"]["text"]
    assert assets["chat_template"]["text"].count("{%- mark -%}") == 2

    fe = prepare_frontend(REAL_SNAPSHOT, eos_token_ids=cfg.text["eos_token_id"])
    assert fe["eos_token_ids"] == [200001, 200008]
    with pytest.raises(ValueError, match="internal message boundary"):
        prepare_frontend(REAL_SNAPSHOT, eos_token_ids=[200007])
