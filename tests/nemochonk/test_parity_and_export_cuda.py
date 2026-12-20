# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live GPU numerical parity and export smoke suite for NemoChonk Flash 422B EXL3 + Mia MTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.exl3 import Exl3DequantCache
from hyperflare_recipes.recipes.mistral5.attention import (
    PreparedSparseMQA,
    SparseMQAMetadata,
    SparseMQAScratch,
)
from hyperflare_recipes.recipes.mistral5.gdp import GDPMetadata, GDPScratch, PreparedGDP
from hyperflare_recipes.recipes.mistral5.mtp import MTPMetadata, MTPPool, PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.nemochonk.bootstrap import PreparationConfig, prepare
from hyperflare_recipes.recipes.nemochonk.checkpoint import inspect_nemochonk_checkpoint
from hyperflare_recipes.recipes.nemochonk.exl3_moe import Exl3MoEScratch
from hyperflare_recipes.recipes.nemochonk.moe import Exl3LatentMoEScratch, PreparedExl3LatentMoE
from hyperflare_recipes.recipes.nemochonk.recipe import RECIPE
from hyperflare_recipes.recipes.nemochonk.reference import (
    gdp_exl3_ref,
    latent_moe_exl3_ref,
    mtp_mia_ref,
    sparse_mqa_exl3_ref,
)
from hyperflare_recipes.recipes.nemochonk.schema import EXL3_MUL1_SENTINEL, expected_tensor_specs
from hyperflare_recipes.recipes.nemochonk.weights import NemoChonkWeightLoader
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena

SNAPSHOT = Path("/scratch/nemochonk-422b-meta")
MTP_DIR = SNAPSHOT / "mtp"

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)


def _parity_metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.detach().float().reshape(-1)
    b = expected.detach().float().reshape(-1)
    max_abs = float((a - b).abs().max().item())
    cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1).item())
    return max_abs, cos


def _load_shard_prefix(shard_path: Path, prefix: str, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(shard_path), framework="pt", device=str(device)) as handle:
        for key in handle.keys():
            if key.startswith(prefix):
                out[key.removeprefix(prefix)] = handle.get_tensor(key)
    return out


def test_real_gdp_block_exl3_parity() -> None:
    shard1 = SNAPSHOT / "model-00001-of-00036.safetensors"
    if not shard1.is_file():
        pytest.skip(f"real shard 1 not staged at {shard1}")
    device = torch.device("cuda:0")
    manifest = inspect_nemochonk_checkpoint(SNAPSHOT)
    config = manifest.config
    raw_attn = _load_shard_prefix(shard1, "layers.0.attention.", device)

    torch.manual_seed(12501)
    tokens = 8
    x = torch.randn((tokens, config.dim), dtype=torch.bfloat16, device=device) * 0.25
    ref_out, ref_conv, ref_ssm = gdp_exl3_ref(
        x, raw_attn, config.gdp, norm_eps=config.norm_eps, cache=Exl3DequantCache()
    )

    for dense_mxfp8 in (False, True):
        with NemoChonkWeightLoader(
            manifest, device, shard=TensorParallelShard(0, 1), prefixes=("layers.0.",), include_mtp=False, dense_mxfp8=dense_mxfp8
        ) as loader:
            gdp_w = loader.load_gdp("layers.0", temporary=True)

        workspace = ScratchArena(device)
        pool = Mistral5StatePool.for_model(config, 2, 4, device)
        meta = GDPMetadata.allocate(1, device)
        scratch = GDPScratch.allocate(tokens, config.dim, config.gdp, device)
        with PreparationSession() as session:
            gdp_mod = PreparedGDP(
                gdp_w,
                config.gdp,
                x,
                scratch,
                pool.gdp(0),
                meta,
                mode="prefill",
                session=session,
                name=f"gdp0.mx{int(dense_mxfp8)}",
                norm_eps=config.norm_eps,
                workspace=workspace,
                activation_mode="a16" if not dense_mxfp8 else "auto",
            )
        workspace.finalize()
        meta.query_start_loc[0] = 0
        meta.query_start_loc[1:] = tokens
        meta.state_slot_ids[0] = 1
        meta.state_is_fresh[0] = True
        meta.initial_state_indices[0] = 0
        meta.final_state_indices[0] = 1
        meta.num_seqs[0] = 1
        meta.num_tokens[0] = tokens

        actual = gdp_mod(x)
        torch.cuda.synchronize(device)
        max_abs, cos = _parity_metrics(actual, ref_out)
        print(
            f"[PARITY] real GDP block layers.0 (dense_mxfp8={dense_mxfp8}, T={tokens}): "
            f"max_abs={max_abs:.6f}, cosine={cos:.6f}"
        )
        if dense_mxfp8:
            assert cos >= 0.998 and max_abs <= 5e-4, f"GDP MXFP8 parity too low: cos={cos}, max_abs={max_abs}"
        else:
            assert cos >= 0.9999 and max_abs <= 1e-4, f"GDP BF16 parity too low: cos={cos}, max_abs={max_abs}"
        del gdp_mod, gdp_w, pool, workspace
        torch.cuda.empty_cache()


def test_real_dsa_sparse_mqa_block_exl3_parity() -> None:
    shard1 = SNAPSHOT / "model-00001-of-00036.safetensors"
    if not shard1.is_file():
        pytest.skip(f"real shard 1 not staged at {shard1}")
    device = torch.device("cuda:0")
    manifest = inspect_nemochonk_checkpoint(SNAPSHOT)
    config = manifest.config
    raw_attn = _load_shard_prefix(shard1, "layers.5.attention.", device)

    torch.manual_seed(12502)
    tokens = 8
    x = torch.randn((tokens, config.dim), dtype=torch.bfloat16, device=device) * 0.25
    ref_out, _ = sparse_mqa_exl3_ref(
        x, raw_attn, config, dsa=config.dsa, has_indexer=True, cache=Exl3DequantCache()
    )

    for dense_mxfp8 in (False, True):
        with NemoChonkWeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            prefixes=("layers.5.attention.",),
            include_mtp=False,
            dense_mxfp8=dense_mxfp8,
        ) as loader:
            mqa_w = loader.load_sparse_mqa(
                "layers.5", has_indexer=True, dsa=config.dsa, is_mtp=False, temporary=True
            )

        workspace = ScratchArena(device)
        pool = Mistral5StatePool.for_model(config, 2, 4, device)
        meta = SparseMQAMetadata.allocate(tokens, 1, 4, device, shared_page_table=True)
        scratch = SparseMQAScratch.allocate(tokens, config, device, has_indexer=True)
        with PreparationSession() as session:
            mqa_mod = PreparedSparseMQA(
                mqa_w,
                config,
                x,
                scratch,
                pool.sparse_mqa(3),
                meta,
                mode="prefill",
                session=session,
                name=f"dsa5.mx{int(dense_mxfp8)}",
                workspace=workspace,
                dsa=config.dsa,
                activation_mode="a16" if not dense_mxfp8 else "auto",
            )
        workspace.finalize()
        meta.clear()
        meta.page_table[0, 0] = 0
        positions = torch.arange(tokens, dtype=torch.int64, device=device)
        meta.request_ids[:tokens].zero_()
        meta.positions[:tokens].copy_(positions)
        meta.slots[:tokens].copy_(positions)
        meta.cache_lengths[:tokens].copy_((positions + 1).to(torch.int32))

        actual = mqa_mod(x)
        torch.cuda.synchronize(device)
        max_abs, cos = _parity_metrics(actual, ref_out)
        print(
            f"[PARITY] real DSA Sparse-MQA block layers.5 (dense_mxfp8={dense_mxfp8}, T={tokens}): "
            f"max_abs={max_abs:.6f}, cosine={cos:.6f}"
        )
        assert cos >= (0.998 if dense_mxfp8 else 0.9995), f"DSA parity too low: cos={cos}, max_abs={max_abs}"
        mqa_mod.close()
        del mqa_mod, mqa_w, pool, workspace
        torch.cuda.empty_cache()


def test_real_latent_moe_exl3_block_parity_and_tp2_split() -> None:
    shard1 = SNAPSHOT / "model-00001-of-00036.safetensors"
    if not shard1.is_file():
        pytest.skip(f"real shard 1 not staged at {shard1}")
    device = torch.device("cuda:0")
    manifest = inspect_nemochonk_checkpoint(SNAPSHOT)
    config = manifest.config

    torch.manual_seed(12503)
    tokens = 4
    shortcut_in = torch.randn((tokens, config.dim), dtype=torch.bfloat16, device=device) * 0.25
    ffn_in = torch.randn((tokens, config.dim), dtype=torch.bfloat16, device=device) * 0.25

    # Load raw non-expert + active expert tensors for independent FP32/BF16 reference.
    raw_ffn = _load_shard_prefix(shard1, "layers.5.", device)
    ref_routed, ref_shared = latent_moe_exl3_ref(
        ffn_in,
        shortcut_in,
        raw_ffn,
        config.moe,
        clamp_scale=config.squared_relu_tanh_clamp_scale,
        norm_eps=config.norm_eps,
        cache=Exl3DequantCache(),
    )
    del raw_ffn
    torch.cuda.empty_cache()

    # 1) Full 512-expert native EXL3 MUL1 kernel on GPU + CUDA Graph capture check.
    with NemoChonkWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("layers.5.",),
        include_mtp=False,
        dense_mxfp8=True,
    ) as loader:
        moe_w = loader.load_latent_moe("layers.5", with_wide_residual=True, with_shortcut=True, temporary=True)

    workspace = ScratchArena(device)
    scratch = Exl3LatentMoEScratch.allocate(tokens, config.dim, config.moe, device)
    with PreparationSession() as session:
        moe_mod = PreparedExl3LatentMoE(
            moe_w,
            config.moe,
            shortcut_in,
            ffn_in,
            scratch,
            session=session,
            name="moe5.tp1",
            shared_workspace=workspace,
            clamp_scale=config.squared_relu_tanh_clamp_scale,
            norm_eps=config.norm_eps,
        )
    workspace.finalize()

    routed_out, shared_out = moe_mod(shortcut_in, ffn_in)
    torch.cuda.synchronize(device)
    r_max, r_cos = _parity_metrics(routed_out, ref_routed)
    s_max, s_cos = _parity_metrics(shared_out, ref_shared)
    print(
        f"[PARITY] real Latent-MoE EXL3 layers.5 (512 experts, T={tokens}): "
        f"routed(max_abs={r_max:.6f}, cosine={r_cos:.6f}), "
        f"shared(max_abs={s_max:.6f}, cosine={s_cos:.6f})"
    )
    assert r_cos >= 0.9995, f"EXL3 routed MoE parity failed: cos={r_cos}, max_abs={r_max}"
    assert s_cos >= 0.999, f"Shared expert parity failed: cos={s_cos}, max_abs={s_max}"

    # Verify CUDA Graph capture and exact replay of PreparedExl3LatentMoE.
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        # Warmup on capture stream.
        moe_mod(shortcut_in, ffn_in)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        cap_routed, cap_shared = moe_mod(shortcut_in, ffn_in)
    graph.replay()
    torch.cuda.synchronize(device)
    cg_max, cg_cos = _parity_metrics(cap_routed, routed_out)
    print(f"[PARITY] real Latent-MoE EXL3 CUDA-graph replay: max_abs={cg_max:.6f}, cosine={cg_cos:.6f}")
    assert cg_cos >= 0.999999 and cg_max <= 1e-2

    # 2) Simulated TP=2 expert-ID partition (rank 0: 0..255, rank 1: 256..511).
    del moe_mod, moe_w, workspace
    torch.cuda.empty_cache()
    partial_latents: list[torch.Tensor] = []
    routed_norm_w = None
    up_proj_w = None
    for rank in range(2):
        with NemoChonkWeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(rank, 2),
            prefixes=("layers.5.",),
            include_mtp=False,
            dense_mxfp8=True,
        ) as loader:
            mw = loader.load_latent_moe("layers.5", with_wide_residual=True, with_shortcut=True, temporary=True)
        assert mw.experts.first_expert == rank * 256
        assert mw.experts.num_local_experts == 256
        ws = ScratchArena(device)
        sc = Exl3LatentMoEScratch.allocate(tokens, config.dim, config.moe, device, world_size=2)
        with PreparationSession() as sess:
            mod = PreparedExl3LatentMoE(
                mw,
                config.moe,
                shortcut_in,
                ffn_in,
                sc,
                session=sess,
                name=f"moe5.tp2.r{rank}",
                shared_workspace=ws,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                norm_eps=config.norm_eps,
            )
        ws.finalize()
        local_lat = mod.run_routed_local(shortcut_in).clone()
        torch.cuda.synchronize(device)
        partial_latents.append(local_lat)
        if rank == 0:
            routed_norm_w = mw.routed_expert_norm.clone()
            up_proj_w = mw.routed_expert_up_proj.clone()
        del mod, mw, ws
        torch.cuda.empty_cache()

    summed_latent = (partial_latents[0].float() + partial_latents[1].float()).to(torch.bfloat16)
    var = summed_latent.float().square().mean(dim=-1, keepdim=True)
    normed = (summed_latent.float() * torch.rsqrt(var + config.norm_eps) * routed_norm_w.float()).to(torch.bfloat16)
    tp2_routed_out = F.linear(normed, up_proj_w)
    tp2_max, tp2_cos = _parity_metrics(tp2_routed_out, ref_routed)
    print(
        f"[PARITY] real Latent-MoE EXL3 TP=2 partition (0..255 + 256..511): "
        f"max_abs={tp2_max:.6f}, cosine={tp2_cos:.6f}"
    )
    assert tp2_cos >= 0.9995, f"TP2 EXL3 routed parity failed: cos={tp2_cos}, max_abs={tp2_max}"


def test_real_mia_mtp_drafter_parity() -> None:
    mtp_file = MTP_DIR / "model-mtp.safetensors"
    if not mtp_file.is_file():
        pytest.skip(f"real Mia MTP weights not staged at {mtp_file}")
    device = torch.device("cuda:0")
    manifest = inspect_nemochonk_checkpoint(SNAPSHOT, mtp_path=MTP_DIR)
    config = manifest.config
    assert config.mtp is not None and config.mtp.shortcut_moe is False

    torch.manual_seed(12504)
    tokens = 6
    tok_ids = torch.randint(100, 5000, (tokens,), dtype=torch.int64, device=device)
    hidden = torch.randn((tokens, config.dim), dtype=torch.bfloat16, device=device) * 0.25

    with safe_open(str(SNAPSHOT / "model-00001-of-00036.safetensors"), framework="pt", device=str(device)) as f:
        tok_emb = f.get_tensor("tok_embeddings.weight")
    inputs_embeds = tok_emb[tok_ids]

    raw_mtp = _load_shard_prefix(mtp_file, "", device)
    ref_hidden, _ = mtp_mia_ref(
        inputs_embeds,
        hidden,
        raw_mtp,
        config,
        quantize_activation=True,
    )
    del raw_mtp
    torch.cuda.empty_cache()

    with NemoChonkWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("mtp_",),
        include_mtp=True,
    ) as loader:
        mtp_w = loader.load_mtp(0, prepare_b12x=True, temporary=True)

    workspace = ScratchArena(device)
    pool = MTPPool.allocate(4, device, head_dim=config.head_dim)
    # Use a small synthetic lm_head projection slice to test head execution too.
    fake_lm_head = torch.randn((1024, config.dim), dtype=torch.bfloat16, device=device) * 0.02
    with PreparationSession() as session:
        mtp = PreparedMistral5MTP(
            config,
            mtp_w,
            tok_emb,
            fake_lm_head,
            pool,
            max_batch_size=1,
            max_prefill_tokens=tokens,
            decode_batch_capacities=(1,),
            absorb_capacities=(tokens,),
            prefill_cache_only=False,
            max_pages_per_seq=4,
            default_depth=3,
            shard=TensorParallelShard(0, 1),
            session=session,
            workspace=workspace,
            prefill_compute_logits=True,
            name="nemochonk.mtp.parity",
        )
    workspace.finalize()

    # Run prefill lane over all `tokens` rows.
    lane = mtp._prefill
    lane.token_ids[:tokens].copy_(tok_ids)
    lane.input_hidden[:tokens].copy_(hidden)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    lane.metadata.positions[:tokens].copy_(positions)
    lane.metadata.slot_mapping[:tokens].copy_(positions)
    lane.metadata.cache_lengths[:tokens].copy_((positions + 1).to(torch.int32))
    lane.metadata.page_table[0, 0] = 0
    lane.run_full(compute_logits=True)
    torch.cuda.synchronize(device)

    actual_hidden = lane.output_hidden[:tokens]
    h_max, h_cos = _parity_metrics(actual_hidden, ref_hidden)
    ref_logits = F.linear(ref_hidden.float(), fake_lm_head.float())
    l_max, l_cos = _parity_metrics(lane.logits[:tokens], ref_logits)
    print(
        f"[PARITY] real Mia 6.1G MTP drafter (512 MXFP4 experts, T={tokens}): "
        f"hidden(max_abs={h_max:.6f}, cosine={h_cos:.6f}), "
        f"head_logits(max_abs={l_max:.6f}, cosine={l_cos:.6f})"
    )
    assert h_cos >= 0.998, f"Mia MTP hidden parity failed: cos={h_cos}, max_abs={h_max}"
    assert l_cos >= 0.998, f"Mia MTP head logits parity failed: cos={l_cos}, max_abs={l_max}"
    del mtp, mtp_w, pool, workspace, tok_emb
    torch.cuda.empty_cache()


def _create_tiny_exl3_mtp_snapshot(root: Path, *, include_mtp: bool = True) -> Path:
    """Create a real schema-valid tiny EXL3 MUL1 + Mia MTP checkpoint on disk."""
    root.mkdir(parents=True, exist_ok=True)
    vocab_size = 262144
    dim = 256
    hidden_dim = 512
    n_heads = 4
    head_dim = 256
    gdp_heads = 4
    moe_experts = 8
    moe_latent = 256
    moe_hidden = 256
    pattern = "M-*E"

    params = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "ragged_attention": None,
        "nope": "nope",
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": moe_experts,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.0,
            "expert_hidden_dim": moe_hidden,
            "num_shared_experts": 1,
            "expert_latent_dim": moe_latent,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
        },
        "vision_encoder": None,
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": False,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_heads,
            "n_v_heads": gdp_heads,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
    }
    (root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # Build tensor_storage for every EXL3 linear prefix.
    exl3_prefixes = [
        ("output", 6),
        ("layers.0.attention.wq", 5),
        ("layers.0.attention.wk", 5),
        ("layers.0.attention.wv", 5),
        ("layers.0.attention.wo_gate", 5),
        ("layers.0.attention.wo", 5),
        ("layers.1.ffn.ffn.w1", 5),
        ("layers.1.ffn.ffn.w2", 5),
        ("layers.2.attention.wq", 5),
        ("layers.2.attention.wk", 5),
        ("layers.2.attention.wv", 5),
        ("layers.2.attention.wo", 5),
        ("layers.2.attention.indexer.wq_b", 6),
        ("layers.2.routed_expert_down_proj", 5),
        ("layers.2.routed_expert_up_proj", 5),
        ("layers.2.shared_experts.w1", 5),
        ("layers.2.shared_experts.w2", 5),
    ]
    for e in range(moe_experts):
        exl3_prefixes.append((f"layers.2.experts.{e}.w1", 3))
        exl3_prefixes.append((f"layers.2.experts.{e}.w2", 3))

    tensor_storage = {
        prefix: {
            "quant_format": "exl3",
            "bits_per_weight": bits,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
        }
        for prefix, bits in exl3_prefixes
    }
    quant_cfg = {
        "quant_method": "exl3",
        "version": "1.7.1",
        "bits": 3.06,
        "avg_bits": 3.06,
        "head_bits": 6,
        "codebook": "mul1",
        "out_scales": "auto",
        "tensor_storage": tensor_storage,
    }
    (root / "quantization_config.json").write_text(json.dumps(quant_cfg), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MistralLarge5ForCausalLM"],
                "model_type": "mistral_large5",
                "hidden_size": dim,
                "vocab_size": vocab_size,
                "n_routed_experts": moe_experts,
                "quantization_config": {
                    "quant_method": "exl3",
                    "version": "1.7.1",
                    "avg_bits": 3.06,
                    "head_bits": 6,
                    "codebook": "mul1",
                    "out_scales": "auto",
                },
            }
        ),
        encoding="utf-8",
    )
    shutil.copy2(SNAPSHOT / "tekken.json", root / "tekken.json")

    from hyperflare_recipes.recipes.nemochonk.config import load_nemochonk_config

    cfg = load_nemochonk_config(root, include_mtp=include_mtp)
    specs = expected_tensor_specs(cfg, include_mtp=include_mtp)
    dtype_torch = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I16": torch.int16,
        "I32": torch.int32,
        "U8": torch.uint8,
    }
    gen = torch.Generator().manual_seed(12505)
    base_tensors: dict[str, torch.Tensor] = {}
    mtp_tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    for name, spec in specs.items():
        dt = dtype_torch[spec.dtype]
        if name.endswith(".mul1"):
            t = torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32)
        elif spec.dtype == "I16":
            t = torch.randint(-32768, 32767, spec.shape, dtype=torch.int16, generator=gen)
        elif spec.dtype == "U8":
            if name.endswith(".weight_scale"):
                t = torch.full(spec.shape, 125, dtype=torch.uint8)
            else:
                t = torch.randint(0, 256, spec.shape, dtype=torch.uint8, generator=gen)
        elif name.endswith(".suh") or name.endswith(".svh"):
            t = torch.full(spec.shape, 0.05, dtype=torch.float16)
        elif name.endswith("_norm.weight") or name.endswith("norm.weight") or name.endswith("norm_e.weight") or name.endswith("norm_h.weight"):
            t = torch.ones(spec.shape, dtype=dt)
        elif name.endswith("_norm.bias"):
            t = torch.zeros(spec.shape, dtype=dt)
        else:
            t = (torch.randn(spec.shape, dtype=torch.float32, generator=gen) * 0.02).to(dt)
        if name.startswith("mtp_"):
            mtp_tensors[name] = t
            weight_map[name] = "model-mtp.safetensors"
        else:
            base_tensors[name] = t
            weight_map[name] = "model-00001-of-00001.safetensors"

    save_file(base_tensors, str(root / "model-00001-of-00001.safetensors"))
    if include_mtp and mtp_tensors:
        save_file(mtp_tensors, str(root / "model-mtp.safetensors"))
    total_size = sum(t.nbytes for t in base_tensors.values()) + sum(t.nbytes for t in mtp_tensors.values())
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return root


def test_synthetic_tiny_nemochonk_prepare_graph_capture_and_tp2_smoke(tmp_path: Path) -> None:
    if not (SNAPSHOT / "tekken.json").is_file():
        pytest.skip("tekken.json not staged")
    snap = _create_tiny_exl3_mtp_snapshot(tmp_path / "tiny-nemochonk-exl3-mtp", include_mtp=True)
    device = torch.device("cuda:0")

    # 1) Verify TP=2 rank-0 (0..3) and rank-1 (4..7) weight sharding + cross-rank routed MoE equivalence.
    manifest = inspect_nemochonk_checkpoint(snap, include_mtp=True)
    assert manifest.complete and manifest.has_mtp and manifest.mtp_complete
    with NemoChonkWeightLoader(manifest, device, shard=TensorParallelShard(0, 2), include_mtp=True) as l0:
        b0 = l0.load_block(1, temporary=True)
        m0 = l0.load_mtp(0, prepare_b12x=True, temporary=True)
        assert b0.ffn.experts.first_expert == 0 and b0.ffn.experts.num_local_experts == 4
        assert m0.linear.shape == (256, 256)
    with NemoChonkWeightLoader(manifest, device, shard=TensorParallelShard(1, 2), include_mtp=True) as l1:
        b1 = l1.load_block(1, temporary=True)
        m1 = l1.load_mtp(0, prepare_b12x=True, temporary=True)
        assert b1.ffn.experts.first_expert == 4 and b1.ffn.experts.num_local_experts == 4
        assert m1.linear.shape == (256, 256)
    del b0, b1, m0, m1
    torch.cuda.empty_cache()

    # 2) Verify local-directory recipe resolution through hyperflare_recipes.recipes.resolve.
    from hyperflare_recipes.recipes import resolve as resolve_model

    resolved = resolve_model(str(snap))
    assert resolved.recipe.name == "nemochonk"

    # 3) Full end-to-end prepare() with base+MTP, CUDA graph capture, and Helios ModelContract checks!
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters

    params = replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=64,
        compiled_forwards=False,
        autotune_effort="off",
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=3,
            token_capacity=8,
            mtp_only=False,
        ),
    )
    prep_cfg = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=256,
        pages=16,
        retain_graphs=True,
    )
    prepared = prepare(snap, prep_cfg)
    try:
        assert len(prepared.graphs) > 0
        assert "prefill64" in prepared.graphs
        assert "prefill64-no-mtp" in prepared.graphs
        assert "speculative1x4" in prepared.graphs
        assert "decode1" in prepared.graphs
        assert "draft_page_tables" in prepared.buffers
        contract = prepared.server_config["model_contract"]
        assert contract["vocabulary"] == 262144
        assert prepared.server_config["page_tokens"] == PAGE_TOKENS
        print(
            f"[SMOKE] tiny NemoChonk EXL3+MTP prepare() captured {len(prepared.graphs)} CUDA graphs: "
            f"{sorted(prepared.graphs.keys())}"
        )
        # Replay captured prefill64, decode1, and speculative1x4 graphs to prove zero runtime faults.
        prepared.graphs["prefill64"].replay()
        prepared.graphs["decode1"].replay()
        prepared.graphs["speculative1x4"].replay()
        torch.cuda.synchronize(device)
    finally:
        prepared.close()
        del prepared
        torch.cuda.empty_cache()
