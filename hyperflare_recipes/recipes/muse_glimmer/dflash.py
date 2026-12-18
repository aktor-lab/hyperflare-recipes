# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer DFlash-2 composition and speculative preparation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.dflash2 import (
    PooledDraftAttention as DraftAttention,
    PooledDraftScratch as DraftScratch,
    PooledPreparedContext as PreparedContext,
    PooledPreparedDraft as _PreparedDraft,
)
from hyperflare_recipes.components.speculation import SpeculativeRngState

from .config import PAGE_TOKENS


class PreparedDraft(_PreparedDraft):
    def __init__(self, weights, *args, **kwargs):
        options = weights.config.draft.text["dflash_config"]
        super().__init__(
            weights,
            *args,
            embedding=weights.embedding,
            head=weights.head,
            output_multiplier=options["output_multiplier"],
            final_logit_softcapping=options["final_logit_softcapping"],
            **kwargs,
        )


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


def _target_decoder(weights, tables, scratch, metadata, pool, **kwargs):
    del tables
    from .decoder import PreparedDecoder

    kwargs["buffers"] = kwargs["buffers"].fork()
    return PreparedDecoder(weights, scratch, metadata, pool, **kwargs)


class SpeculativePreparation:
    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        completion,
        frame,
        sequence,
        session,
        workspace,
        runtime,
        vocabulary_runtime,
        context_runtime,
        embedding_runtime,
        coordinator,
        buffers,
        decoder_buffers,
        context_buffers,
    ) -> None:
        self.page_tokens = PAGE_TOKENS
        self.weights, self.tables, self.pool = weights, None, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.markov_runtime = None
        self.forwards = DraftForwards(
            partial(
                _target_decoder,
                embedding_runtime=embedding_runtime,
                buffers=decoder_buffers,
            ),
            partial(
                PreparedContext,
                runtime=context_runtime,
                coordinator=coordinator,
                buffers=context_buffers,
            ),
            partial(
                PreparedDraft,
                embedding_runtime=embedding_runtime,
                buffers=buffers,
            ),
        )
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation = torch.zeros_like(requests.generation)
        self.offset = torch.zeros_like(requests.generation)
        self.block_size = weights.config.draft.block_size
        self.logit_offset = 1
        self.draft_scratch = DraftScratch.allocate(
            weights.config.draft,
            weights.shard,
            requests.capacity * self.block_size,
            pool.backing.device,
            buffers=buffers,
        )


__all__ = [
    "DraftAttention",
    "DraftForwards",
    "DraftScratch",
    "PreparedContext",
    "PreparedDraft",
    "SpeculativePreparation",
]
