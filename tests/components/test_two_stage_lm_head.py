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
    TwoStageLmHeadWeight,
    TwoStageVocabularyProjection,
    build_two_stage_lm_head_from_bf16,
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
    assert head.shape == (256, 512)
    assert head.out_features == 256
    assert head.in_features == 512
    assert head.vocab_size == 240
    assert head.draft_m_cand == DEFAULT_DRAFT_M_CAND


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
