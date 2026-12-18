# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse-Glimmer dense decoder (52 layers, SwiGLU MLP, EXL3/BF16 head + softcap)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_resume import PreparedResume as _PreparedResume
from hyperflare_recipes.components.trellis_linear import TrellisStaging
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedAttention
from .model import decoder_layer, norm


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor
    mlp_gate: torch.Tensor
    mlp_up: torch.Tensor
    mlp_act: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    trellis: TrellisStaging | None = None

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        buffers=None,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        local_hidden = config.hidden // shard.world_size
        local_inter = config.intermediate // shard.world_size
        _, _, vocab_width = config.vocabulary_partition(shard)

        embedding = zeros((tokens, config.hidden))
        local_embedding = embedding if shard.world_size == 1 else zeros((tokens, local_hidden))
        normalized = zeros((tokens, config.hidden))

        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            shard,
            tokens,
            device,
            requests=samples,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
        )
        feedforward_cursor = buffers.fork()
        mlp_gate_up = feedforward_cursor.zeros((tokens, 2 * local_inter), torch.bfloat16)
        mlp_gate = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_up = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_act = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_partial = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        mlp_output = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        root_buffers.join(attention_cursor, feedforward_cursor)

        trellis = None
        if config.is_exl3:
            max_in_elems = max(tokens * max(config.hidden, local_inter), samples * config.hidden)
            max_out_elems = max(tokens * max(config.hidden, local_inter), samples * vocab_width)
            trellis = TrellisStaging.allocate(
                max_in_elems,
                max_out_elems,
                device,
                max_rows=max(tokens, samples),
                max_out_features=max(local_inter, vocab_width),
                buffers=root_buffers,
            )

        return cls(
            embedding=embedding,
            local_embedding=local_embedding,
            normalized=normalized,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_gate=mlp_gate,
            mlp_up=mlp_up,
            mlp_act=mlp_act,
            mlp_partial=mlp_partial,
            mlp_output=mlp_output,
            hidden=root_buffers.zeros((samples, config.hidden), torch.bfloat16),
            local_logits=root_buffers.zeros((samples, vocab_width), torch.bfloat16),
            logits=root_buffers.zeros((samples, config.vocabulary), torch.bfloat16),
            trellis=trellis,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            local_embedding=self.local_embedding[:tokens],
            normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=self.mlp_gate_up[:tokens],
            mlp_gate=self.mlp_gate[:tokens],
            mlp_up=self.mlp_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_partial=self.mlp_partial[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
            trellis=self.trellis,
        )


class PreparedFeedForward(torch.nn.Module):
    """Dense SwiGLU MLP supporting EXL3 separate gate/up/down and BF16 fused gate_up/down."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ) -> None:
        super().__init__()
        self.scratch = scratch
        if weights.mlp_gate_up is not None:
            self.gate_up = prepare_projection(
                scratch.normalized,
                weights.mlp_gate_up,
                scratch.mlp_gate_up,
                session=session,
                name=name + ".gate_up",
                workspace=workspace,
                staging=scratch.trellis,
            )
            self.gate_proj = self.up_proj = None
        else:
            self.gate_up = None
            self.gate_proj = prepare_projection(
                scratch.normalized,
                weights.mlp_gate,
                scratch.mlp_gate,
                session=session,
                name=name + ".gate_proj",
                workspace=workspace,
                staging=scratch.trellis,
            )
            self.up_proj = prepare_projection(
                scratch.normalized,
                weights.mlp_up,
                scratch.mlp_up,
                session=session,
                name=name + ".up_proj",
                workspace=workspace,
                staging=scratch.trellis,
            )
        self.down_proj = prepare_projection(
            scratch.mlp_act,
            weights.mlp_down,
            scratch.mlp_partial,
            session=session,
            name=name + ".down_proj",
            workspace=workspace,
            staging=scratch.trellis,
        )
        self.reduction = (
            None
            if runtime is None
            else PreparedAllReduce(
                scratch.mlp_partial,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            )
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        s = self.scratch
        s.normalized.copy_(hidden_states.reshape_as(s.normalized))
        if self.gate_up is not None:
            projected = self.gate_up(s.normalized)
            gate, up = projected.chunk(2, dim=-1)
        else:
            gate = self.gate_proj(s.normalized)
            up = self.up_proj(s.normalized)
        s.mlp_act.copy_(F.silu(gate) * up)
        out = self.down_proj(s.mlp_act)
        if self.reduction is not None:
            out = self.reduction(out)
        return out.view_as(hidden_states)


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
        scoring=None,
    ) -> None:
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        c = weights.config.text
        if weights.shard.world_size == 1:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            )
        else:
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.local_embedding,
                scratch.embedding,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            )
        self.embedding_norm = norm("rms", dimension=c["hidden_size"], eps=c["rms_norm_eps"], with_scale=False)
        self.layers = []
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedAttention(
                index,
                w,
                weights.config,
                weights.shard,
                scratch.normalized,
                scratch.attention,
                metadata,
                pool,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                trellis_staging=scratch.trellis,
                buffers=buffers,
            )
            feedforward = PreparedFeedForward(
                w,
                scratch,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
            )
            self.layers.append(decoder_layer(weights.config, w, attention, feedforward))
        self.norm = norm("rms", weights.norm, dimension=c["hidden_size"], eps=c["rms_norm_eps"])
        self.target_layers = () if weights.draft is None else weights.config.draft.target_layers
        shape = (scratch.embedding.shape[0], len(self.target_layers) * c["hidden_size"])
        self.auxiliary = (
            torch.zeros(shape, dtype=torch.bfloat16, device=scratch.embedding.device)
            if buffers is None
            else buffers.zeros(shape, torch.bfloat16)
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=weights.config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        if self.scoring is not None:
            self.scoring.parts = [
                (
                    start,
                    count,
                    SoftcappedProjection(projection, c["output_multiplier"], c["final_logit_softcapping"]),
                    reduction,
                )
                for start, count, projection, reduction in self.scoring.parts
            ]
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            weights.head,
            scratch.local_logits,
            scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            buffers=buffers,
        )
        self.output_multiplier = float(c["output_multiplier"])
        self.softcap = float(c["final_logit_softcapping"])

    def __call__(self) -> None:
        hidden = self.embedding_norm(self.embedding())
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if index in self.target_layers:
                column = self.target_layers.index(index) * hidden.shape[-1]
                self.auxiliary[:, column : column + hidden.shape[-1]].copy_(hidden)
        if self.scoring is not None:
            normed = self.norm(hidden)
            self.scoring(normed)
            self.scratch.hidden.copy_(normed[self.metadata.sample_indices])
        else:
            self.scratch.hidden.copy_(self.norm(hidden[self.metadata.sample_indices]))
        logits = self.head(self.scratch.hidden)
        logits.copy_(torch.tanh(logits * self.output_multiplier / self.softcap) * self.softcap)

    def commit(self, counts: torch.Tensor) -> None:
        for layer in self.layers:
            layer.self_attn.commit(counts)

    def scratch_tensors(self):
        trellis = () if self.scratch.trellis is None else self.scratch.trellis.scratch_tensors()
        return (
            self.head.gathered,
            self.auxiliary,
            *trellis,
            *(layer.self_attn.scratch_tensors() for layer in self.layers),
        )


class SoftcappedProjection:
    def __init__(self, projection, multiplier: float, softcap: float) -> None:
        self.projection = projection
        self.multiplier = float(multiplier)
        self.softcap = float(softcap)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        value = self.projection(source)
        value.copy_(torch.tanh(value * self.multiplier / self.softcap) * self.softcap)
        return value


class PreparedResume(_PreparedResume):
    def __init__(self, weights, *args, **kwargs) -> None:
        super().__init__(weights, *args, **kwargs)
        c = weights.config.text
        self.projection = SoftcappedProjection(
            self.projection, c["output_multiplier"], c["final_logit_softcapping"]
        )
