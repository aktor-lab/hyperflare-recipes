# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120a/SM121a CUDA tests for the opt-in two-stage DFlash-2 draft shortlist LM head."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from ignition.cli import parse_args

from hyperflare_recipes.components.two_stage_lm_head import (
    DEFAULT_DRAFT_M_CAND,
    DEFAULT_EXL3_UNION_BLOCKS,
    TwoStageLmHeadWeight,
    TwoStageVocabularyProjection,
    build_two_stage_lm_head_from_bf16,
    build_two_stage_lm_head_from_exl3_parts,
    prepare_two_stage_lm_head_kernels,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.parameters import TwoStageLmHeadParameters
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE

RUN_CUDA_TESTS = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _sm120_available() -> bool:
    if not (RUN_CUDA_TESTS and torch.cuda.is_available()):
        return False
    return torch.cuda.get_device_capability(0) in ((12, 0), (12, 1))


def test_two_stage_lm_head_parameter_default_off():
    params = TwoStageLmHeadParameters()
    assert params.enabled is False
    assert RECIPE.parameters.two_stage_lm_head.enabled is False

    parsed_default = parse_args(["export", "muse-glimmer-1.5-30b-exl3"], recipes=recipes())
    assert parsed_default.two_stage_lm_head is None

    parsed_on = parse_args(["export", "muse-glimmer-1.5-30b-exl3", "--two-stage-lm-head"], recipes=recipes())
    assert parsed_on.two_stage_lm_head is True

    parsed_off = parse_args(["export", "muse-glimmer-1.5-30b-exl3", "--no-two-stage-lm-head"], recipes=recipes())
    assert parsed_off.two_stage_lm_head is False


def test_two_stage_lm_head_rejects_tp_non_dflash_and_bad_types():
    with pytest.raises(TypeError, match="boolean"):
        TwoStageLmHeadParameters(enabled="yes")  # type: ignore[arg-type]

    params_no_spec = replace(
        RECIPE.parameters,
        speculation=None,
        two_stage_lm_head=TwoStageLmHeadParameters(enabled=True),
    )
    with pytest.raises(ValueError, match="DFlash-2"):
        PreparationConfig(parameters=params_no_spec, devices=(0,))

    params_dflash = replace(
        RECIPE.parameters,
        two_stage_lm_head=TwoStageLmHeadParameters(enabled=True),
    )
    cfg = PreparationConfig(
        parameters=params_dflash,
        devices=(0,),
        draft_snapshot=Path("/tmp/fake-draft"),
    )
    assert cfg.two_stage_lm_head is True

    with pytest.raises(ValueError, match="single-GPU TP1"):
        PreparationConfig(
            parameters=params_dflash,
            devices=(0, 1),
            draft_snapshot=Path("/tmp/fake-draft"),
        )


def test_two_stage_lm_head_weight_properties_cpu():
    w = torch.zeros((256, 512), dtype=torch.bfloat16)
    h1b = torch.zeros((16, 2, 32, 4), dtype=torch.uint32)
    head = TwoStageLmHeadWeight(w_bf16=w, head_1b=h1b, vocab_size=240)
    assert head.is_exl3 is False
    assert head.shape == (256, 512)
    assert head.out_features == 256
    assert head.in_features == 512
    assert head.vocab_size == 240
    assert head.draft_m_cand == DEFAULT_DRAFT_M_CAND

    trellis = torch.zeros((32, 16, 96), dtype=torch.int16)
    suh = torch.ones((512,), dtype=torch.float16)
    svh = torch.ones((256,), dtype=torch.float16)
    h1b_coal = torch.zeros((2, 2, 8, 32, 4), dtype=torch.uint32)
    exl3_head = TwoStageLmHeadWeight(
        head_1b=h1b_coal,
        vocab_size=240,
        trellis=trellis,
        suh=suh,
        svh=svh,
        half_bits=12,
    )
    assert exl3_head.is_exl3 is True
    assert exl3_head.w_bf16 is None
    assert exl3_head.shape == (256, 512)
    assert exl3_head.out_features == 256
    assert exl3_head.in_features == 512
    assert exl3_head.vocab_size == 240
    assert exl3_head.exl3_union_blocks == DEFAULT_EXL3_UNION_BLOCKS

    with pytest.raises(ValueError, match="either w_bf16"):
        TwoStageLmHeadWeight(
            head_1b=h1b_coal,
            vocab_size=240,
            w_bf16=w,
            trellis=trellis,
            suh=suh,
            svh=svh,
            half_bits=12,
        )
    with pytest.raises(ValueError, match="half_bits"):
        TwoStageLmHeadWeight(
            head_1b=h1b_coal,
            vocab_size=240,
            trellis=trellis,
            suh=suh,
            svh=svh,
            half_bits=4,
        )


def test_prepared_vocabulary_projection_rejects_plan_override_for_two_stage():
    w = torch.zeros((256, 512), dtype=torch.bfloat16)
    h1b = torch.zeros((16, 2, 32, 4), dtype=torch.uint32)
    head = TwoStageLmHeadWeight(w_bf16=w, head_1b=h1b, vocab_size=240)
    src = torch.zeros((4, 512), dtype=torch.bfloat16)
    out = torch.zeros((4, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="plan_override"):
        PreparedVocabularyProjection(
            src,
            head,
            out,
            out,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.head",
            gather=False,
            plan_override="fake",
        )


@pytest.mark.skipif(not _sm120_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120a/SM121a")
@pytest.mark.parametrize("n_tok,vocab,hidden,m_cand,top_k,softcap", [
    (1, 2000, 512, 128, 16, 0.0),
    (3, 2003, 512, 128, 16, 0.0),
    (7, 4096, 1024, 256, 16, 0.0),
    (15, 4096, 6656, 512, 16, 0.0),
    (15, 4096, 6656, 1024, 16, 20.0),
    (37, 4096, 2048, 512, 16, 0.0),
    (60, 4096, 2048, 1024, 16, 0.0),
])
def test_two_stage_lm_head_shortlist_cuda_parity(n_tok, vocab, hidden, m_cand, top_k, softcap):
    dev = torch.device("cuda:0")
    prepare_two_stage_lm_head_kernels(dev)
    torch.manual_seed(17 + n_tok)
    v_pad = ((vocab + 127) // 128) * 128
    w = (torch.randn((v_pad, hidden), device=dev) * 0.05).to(torch.bfloat16)
    w[vocab:] = 0
    head = build_two_stage_lm_head_from_bf16(w, vocab_size=vocab, draft_m_cand=m_cand)

    targets = torch.randint(0, vocab, (n_tok,), device=dev)
    x = (
        w[targets].float() * 14.0
        + torch.randn((n_tok, hidden), device=dev) * 0.25
    ).to(torch.bfloat16).contiguous()

    mult = 0.19611613513818404 if softcap > 0.0 else 1.0
    ref_final = (x.float() @ w[:vocab].float().T) * mult
    if softcap > 0.0:
        ref_final = torch.tanh(ref_final / softcap) * softcap

    out_buf = torch.empty((n_tok, v_pad), dtype=torch.bfloat16, device=dev)
    proj = TwoStageVocabularyProjection(x, head, out_buf, session=None, name="test").functional(session=None)

    with pytest.raises(RuntimeError, match="shortlist"):
        proj(x)

    vals, ids = proj.shortlist(
        x, top_k=top_k, vocab_offset=0, output_multiplier=mult, softcap=softcap
    )
    assert vals.shape == (n_tok, top_k)
    assert ids.shape == (n_tok, top_k)
    assert torch.equal(ids[:, 0], targets), "exact greedy top-1 target must be recovered"
    ref_at_ids = ref_final.gather(1, ids)
    assert (vals - ref_at_ids).abs().max().item() < 5e-3


def _make_synthetic_exl3_head(
    vocab: int, hidden: int, half_bits: int, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create random EXL3 MUL1 (trellis, suh, svh) and exact reference dense logits matrix W [v_pad, hidden]."""
    from hyperflare_recipes.components.muse_glimmer_kernels import (
        fused_exl3_trellis_gemv_had128,
        prepare_muse_glimmer_kernels,
    )
    from hyperflare_recipes.components.trellis_linear import Hadamard128Transform

    torch.manual_seed(seed)
    v_pad = ((vocab + 127) // 128) * 128
    k_tiles = hidden // 16
    n_tiles = v_pad // 16
    trellis = torch.randint(-32768, 32768, (k_tiles, n_tiles, 8 * half_bits), dtype=torch.int16, device=device)
    suh = torch.where(torch.rand((hidden,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = (torch.where(torch.rand((v_pad,), device=device) > 0.5, 1.0, -1.0) * (0.04 + 0.02 * torch.rand((v_pad,), device=device))).to(torch.float16)

    prepare_muse_glimmer_kernels(device)
    had = Hadamard128Transform(device)
    # Materialize exact EXL3 reference matrix via the existing verified EXL3 GEMV kernel.
    w_ref = torch.empty((v_pad, hidden), dtype=torch.float32, device=device)
    chunk = 64
    eye = torch.zeros((chunk, hidden), dtype=torch.float16, device=device)
    x_rot = torch.empty((chunk, hidden), dtype=torch.float16, device=device)
    y_buf = torch.empty((chunk, v_pad), dtype=torch.bfloat16, device=device)
    col_idx = torch.arange(chunk, device=device)
    for start in range(0, hidden, chunk):
        end = min(start + chunk, hidden)
        m = end - start
        eye[:m].zero_()
        eye[:m].scatter_(1, (start + col_idx[:m]).unsqueeze(1), 1.0)
        had(eye[:m], x_rot[:m], pre_scale=suh)
        fused_exl3_trellis_gemv_had128(x_rot[:m], trellis, svh, y_buf[:m], half_bits=half_bits)
        w_ref[:, start:end].copy_(y_buf[:m].float().T)
    return trellis, suh, svh, w_ref


@pytest.mark.skipif(not _sm120_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120a/SM121a")
@pytest.mark.parametrize("half_bits", [6, 7, 8, 10, 12])
@pytest.mark.parametrize("n_tok,vocab,hidden,u_blks,top_k,softcap", [
    (1, 2000, 512, 16, 16, 0.0),
    (15, 4032, 1024, 16, 16, 0.0),
    (15, 4032, 1024, 16, 16, 20.0),
    (37, 4032, 1024, 16, 16, 0.0),
])
def test_two_stage_exl3_zerocopy_parity_all_bitrates(half_bits, n_tok, vocab, hidden, u_blks, top_k, softcap):
    dev = torch.device("cuda:0")
    prepare_two_stage_lm_head_kernels(dev)
    trellis, suh, svh, w_ref = _make_synthetic_exl3_head(
        vocab, hidden, half_bits, dev, seed=100 + half_bits * 31 + n_tok
    )
    head = build_two_stage_lm_head_from_exl3_parts(
        trellis,
        suh,
        svh,
        half_bits=half_bits,
        vocab_size=vocab,
        exl3_union_blocks=u_blks,
        allocate=torch.empty,
    )
    # Zero-copy guarantee: no duplicate BF16 weight and exact pointer sharing with resident EXL3 tensors.
    assert head.is_exl3 is True
    assert head.w_bf16 is None
    assert head.trellis is not None and head.trellis.data_ptr() == trellis.data_ptr()
    assert head.suh is not None and head.suh.data_ptr() == suh.data_ptr()
    assert head.svh is not None and head.svh.data_ptr() == svh.data_ptr()

    torch.manual_seed(55 + n_tok + half_bits)
    targets = torch.randint(0, vocab, (n_tok,), device=dev)
    w_valid = w_ref[:vocab]
    x = (
        w_valid[targets] * 14.0
        + torch.randn((n_tok, hidden), device=dev) * 0.25
    ).to(torch.bfloat16).contiguous()

    mult = 0.25 if softcap > 0.0 else 1.0
    ref_logits = (x.float() @ w_valid.T) * mult
    if softcap > 0.0:
        ref_logits = torch.tanh(ref_logits / softcap) * softcap

    v_pad = int(svh.shape[0])
    out_buf = torch.empty((n_tok, v_pad), dtype=torch.bfloat16, device=dev)
    proj = TwoStageVocabularyProjection(x, head, out_buf, session=None, name="exl3_test").functional(session=None)

    with pytest.raises(RuntimeError, match="shortlist"):
        proj(x)

    vals, ids = proj.shortlist(
        x, top_k=top_k, vocab_offset=0, output_multiplier=mult, softcap=softcap
    )
    assert vals.shape == (n_tok, top_k)
    assert ids.shape == (n_tok, top_k)
    assert (ids < vocab).all() and (ids >= 0).all()
    assert torch.equal(ids[:, 0], targets), "zero-copy EXL3 shortlist must recover exact top-1"
    ref_at_ids = ref_logits.gather(1, ids)
    max_err = (vals - ref_at_ids).abs().max().item()
    # Tight tolerance vs FP16 pre-rotated EXL3 reference (no BF16 copy).
    assert max_err < 2.5e-2, f"EXL3 half_bits={half_bits} max logit error {max_err} exceeded tolerance"


@pytest.mark.skipif(not _sm120_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120a/SM121a")
def test_two_stage_lm_head_cuda_graph_capture_and_replay():
    dev = torch.device("cuda:0")
    prepare_two_stage_lm_head_kernels(dev)
    torch.manual_seed(99)
    n_tok, vocab, v_pad, hidden = 15, 4096, 4096, 1024
    w = (torch.randn((v_pad, hidden), device=dev) * 0.05).to(torch.bfloat16)
    head = build_two_stage_lm_head_from_bf16(w, vocab_size=vocab, draft_m_cand=512)
    x_buf = torch.randn((n_tok, hidden), device=dev, dtype=torch.bfloat16)
    out_buf = torch.empty((n_tok, v_pad), dtype=torch.bfloat16, device=dev)
    proj = TwoStageVocabularyProjection(x_buf, head, out_buf, session=None, name="graph_test").functional(session=None)

    eager_vals, eager_ids = proj.shortlist(x_buf, top_k=16)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_vals, g_ids = proj.shortlist(x_buf, top_k=16)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(g_vals, eager_vals)
    assert torch.equal(g_ids, eager_ids)


@pytest.mark.skipif(not _sm120_available(), reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120a/SM121a")
def test_two_stage_exl3_zerocopy_cuda_graph_capture_and_replay():
    dev = torch.device("cuda:0")
    prepare_two_stage_lm_head_kernels(dev)
    n_tok, vocab, hidden, half_bits = 15, 4032, 1024, 12
    trellis, suh, svh, _ = _make_synthetic_exl3_head(vocab, hidden, half_bits, dev, seed=123)
    head = build_two_stage_lm_head_from_exl3_parts(
        trellis,
        suh,
        svh,
        half_bits=half_bits,
        vocab_size=vocab,
        exl3_union_blocks=16,
        allocate=torch.empty,
    )
    x_buf = torch.randn((n_tok, hidden), device=dev, dtype=torch.bfloat16)
    out_buf = torch.empty((n_tok, int(svh.shape[0])), dtype=torch.bfloat16, device=dev)
    proj = TwoStageVocabularyProjection(x_buf, head, out_buf, session=None, name="exl3_graph_test").functional(session=None)

    eager_vals, eager_ids = proj.shortlist(x_buf, top_k=16)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_vals, g_ids = proj.shortlist(x_buf, top_k=16)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(g_vals, eager_vals)
    assert torch.equal(g_ids, eager_ids)
