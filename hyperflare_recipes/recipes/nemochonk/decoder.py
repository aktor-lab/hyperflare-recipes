# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared NemoChonk Flash 422B EXL3 backbone decoder reusing Mistral 5 mixers and wide residuals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import triton
from b12x.preparation import PreparationSession

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.recipes.mistral5.attention import PreparedSparseMQA
from hyperflare_recipes.recipes.mistral5.config import FusedBlockSpec
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    _gather_rows_bf16_kernel,
    _is_mxfp8_weight,
    decoder_gdp_gated_scratch_flags,
    decoder_weights_support_fused_w2_mxfp8,
)
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMultiLayerRecords,
    PreparedGDP,
    run_gdp_multi_layer_commit,
)
from hyperflare_recipes.recipes.mistral5.mlp import PreparedUngatedMLP
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.weights import BlockWeights, LatentMoEWeights, Mistral5Weights
from hyperflare_recipes.recipes.mistral5.wide_residual import (
    PreparedWideWriteDualRead,
    _expand_embedding_kernel,
    _num_warps_for_block,
    should_emit_fused_mxfp8 as _should_emit_fused_mxfp8,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from .exl3_moe import DEFAULT_EXL3_MOE_CHUNK_TOKENS, Exl3MoEScratch
from .moe import Exl3LatentMoEScratch, PreparedExl3LatentMoE


@dataclass
class _PreparedNemoChonkBlock:
    spec: FusedBlockSpec
    mixer: PreparedGDP | PreparedSparseMQA
    gdp_layer_idx: int | None
    mixer_emit_mxfp8: bool
    mixer_write_ffn_read: PreparedWideWriteDualRead | None
    dense_ffn: PreparedUngatedMLP | None
    dense_ffn_all_reduce: PreparedAllReduce | None
    moe: PreparedExl3LatentMoE | None
    ffn_emit_mxfp8: bool
    routed_task: side_streams.Task | None
    end_write_next_read: PreparedWideWriteDualRead
    next_emit_mixer_mxfp8: bool
    next_has_shortcut: bool


class PreparedNemoChonkDecoder:
    """Prepared 52-block NemoChonk 422B EXL3 backbone decoder.

    Pairs Mistral 5's Gated DeltaProduct (40 blocks), Sparse MQA + DSA indexer
    (12 blocks), wide residual connections, and MXFP8 ungated FFNs/shared
    experts with native EXL3 MUL1 Shortcut Latent MoE (36 blocks, contiguous
    expert-ID partitioning across TP ranks, logit-space load-balancing bias).
    """

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        session: PreparationSession,
        workspace: ScratchArena,
        moe_workspace: ScratchArena | None = None,
        scratch: DecoderScratch | None = None,
        exl3_scratch: Exl3MoEScratch | None = None,
        name: str = "nemochonk",
        stream_overlap: bool = True,
        max_width: int = 1,
        checkpoint_export: bool = False,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool = True,
        gather_logits: bool = True,
        activation_mode: str = "auto",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        kernel_cache: Path | str | None = None,
        max_exl3_chunk_tokens: int = DEFAULT_EXL3_MOE_CHUNK_TOKENS,
    ) -> None:
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"PreparedNemoChonkDecoder mode must be 'prefill', 'decode', or 'verify', got {mode!r}")
        if not isinstance(workspace, ScratchArena):
            raise TypeError("PreparedNemoChonkDecoder requires workspace to be a ScratchArena")

        del moe_workspace
        config = weights.config
        self.config = config
        self.weights = weights
        self.pool = pool
        self.metadata = metadata
        self.mode = mode
        self.device = metadata.token_ids.device
        self.tokens = int(metadata.token_ids.numel())
        self.stream_overlap = bool(stream_overlap)
        self.compute_logits = bool(compute_logits)
        self.gather_logits = bool(gather_logits)
        self.gdp_records = gdp_records
        self.world_size = 1 if runtime is None else int(getattr(runtime, "world_size", 1))
        if self.world_size != weights.shard.world_size:
            raise ValueError(
                f"Decoder runtime world_size={self.world_size} disagrees with weights shard TP={weights.shard.world_size}"
            )

        allocate_w2_mx = (
            workspace is not None
            and decoder_weights_support_fused_w2_mxfp8(weights, self.device)
            and uses_quantized_dense_activation(
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        )
        logit_rows = None if metadata.logit_row_indices is None else int(metadata.logit_row_indices.numel())
        use_fused_mxfp8 = _should_emit_fused_mxfp8(
            self.tokens,
            activation_mode=activation_mode,
            session=session,
            device=self.device,
        )
        gdp_blocks = [b for b in weights.blocks if b.spec.is_gdp]
        use_mxfp8_gdp_wo = (
            use_fused_mxfp8
            and workspace is not None
            and any(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        all_gdp_wo_mxfp8 = (
            use_mxfp8_gdp_wo
            and bool(gdp_blocks)
            and all(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        self.scratch = (
            DecoderScratch.allocate(
                self.tokens,
                config,
                self.device,
                world_size=self.world_size,
                logit_rows=logit_rows,
                compute_logits=compute_logits,
                allocate_w2_mx=allocate_w2_mx,
                gather_logits=self.gather_logits,
                include_mxfp8_gdp_gated=use_mxfp8_gdp_wo,
                include_bf16_gdp_gated=not all_gdp_wo_mxfp8,
            )
            if scratch is None
            else scratch
        )
        self.exl3_scratch = (
            Exl3MoEScratch.allocate(
                self.tokens,
                config.moe.num_experts_per_tok,
                config.moe.expert_latent_dim,
                config.moe.expert_hidden_dim,
                self.device,
                max_chunk_tokens=max_exl3_chunk_tokens,
            )
            if exl3_scratch is None
            else exl3_scratch
        )
        moe_scratch = Exl3LatentMoEScratch(base=self.scratch.moe, exl3=self.exl3_scratch)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            self.scratch.embed_out,
            session=session,
            name=f"{name}.embedding",
            num_rows=metadata.gdp.num_tokens,
        )
        expand_block = triton.next_power_of_2(config.dim)
        self._expand_grid = (self.tokens, 1, 1)
        self._expand_options = dict(
            HIDDEN_SIZE=config.dim,
            NUM_STREAMS=config.wide_residual.num_residuals,
            BLOCK_SIZE=expand_block,
            num_warps=_num_warps_for_block(expand_block, self.tokens),
        )
        self._expand_compiled = prepare_triton(
            _expand_embedding_kernel,
            (
                self.scratch.embed_out,
                self.scratch.streams,
                int(self.scratch.embed_out.stride(0)),
                int(self.scratch.streams.stride(0)),
                int(self.scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        ).compiled

        self._gather_compiled = None
        if metadata.logit_row_indices is not None:
            gather_block = triton.next_power_of_2(config.dim)
            self._gather_grid = (int(metadata.logit_row_indices.numel()), 1, 1)
            self._gather_options = dict(
                src_row_stride=int(self.scratch.final_hidden.stride(0)),
                dst_row_stride=int(self.scratch.selected_hidden.stride(0)),
                SRC_ROWS=self.tokens,
                HIDDEN=config.dim,
                BLOCK=gather_block,
                num_warps=_num_warps_for_block(gather_block),
            )
            self._gather_compiled = prepare_triton(
                _gather_rows_bf16_kernel,
                (
                    self.scratch.final_hidden,
                    metadata.logit_row_indices,
                    self.scratch.selected_hidden,
                ),
                self._gather_grid,
                **self._gather_options,
            ).compiled

        def _block_mixer_emit_mxfp8(block_w: BlockWeights) -> bool:
            if not use_fused_mxfp8:
                return False
            if block_w.spec.is_sparse_mqa:
                return _is_mxfp8_weight(block_w.mixer.qkv_proj)
            return _is_mxfp8_weight(block_w.mixer.wqkv_gate)

        def _block_shortcut_read(block_w: BlockWeights) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if block_w.spec.is_moe and block_w.spec.has_shortcut_moe:
                assert isinstance(block_w.ffn, LatentMoEWeights)
                return block_w.ffn.shortcut_read_logit, block_w.ffn.shortcut_norm
            return None, None

        max_forget = config.wide_residual.max_forget
        eps = config.norm_eps
        num_blocks = len(weights.blocks)
        if num_blocks == 0:
            raise ValueError("NemoChonk weights must contain at least one decoder block")

        first_block = weights.blocks[0]
        first_sc_logit, first_sc_norm = _block_shortcut_read(first_block)
        self._first_emit_mixer_mxfp8 = _block_mixer_emit_mxfp8(first_block)
        self._first_has_shortcut = first_sc_logit is not None
        self.entry_read = PreparedWideWriteDualRead(
            self.scratch.streams,
            first_block.attention_connection.read_logit,
            first_block.attention_norm,
            max_forget=max_forget,
            eps_1=eps,
            store_normed_1=True,
            emit_mxfp8_1=self._first_emit_mixer_mxfp8,
            read_logit_2=first_sc_logit,
            norm_weight_2=first_sc_norm,
            eps_2=eps,
            store_normed_2=True,
            emit_mxfp8_2=False,
        )

        mqa_mode = "prefill" if mode == "prefill" else "decode"
        mixer_mx_rows = self.scratch.mixer_mx.as_mxfp8_rows() if use_fused_mxfp8 else None
        ffn_mx_rows = self.scratch.ffn_mx.as_mxfp8_rows() if use_fused_mxfp8 else None

        prepared_blocks: list[_PreparedNemoChonkBlock] = []
        gdp_block_indices: list[int] = []
        gdp_verify_plan = None
        gdp_counter = 0

        for idx, block_w in enumerate(weights.blocks):
            spec = block_w.spec
            block_prefix = f"{name}.block{idx}"
            mixer_emit_mxfp8 = _block_mixer_emit_mxfp8(block_w)

            if spec.is_gdp:
                gdp_layer_idx = gdp_counter
                gdp_counter += 1
                gdp_block_indices.append(spec.block_idx)
                layer_rec = None if gdp_records is None else gdp_records.layer(gdp_layer_idx)
                mixer: PreparedGDP | PreparedSparseMQA = PreparedGDP(
                    block_w.mixer,
                    config.gdp,
                    self.scratch.mixer_in,
                    self.scratch.gdp,
                    pool.gdp(spec.block_idx),
                    metadata.gdp,
                    mode=mode,
                    session=session,
                    name=f"{block_prefix}.gdp",
                    norm_eps=eps,
                    max_width=max_width,
                    checkpoint_export=checkpoint_export,
                    records=layer_rec,
                    workspace=workspace,
                    encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                    activation_mode=activation_mode,
                    runtime=runtime,
                    coordinator=coordinator,
                )
                if mode == "verify" and gdp_verify_plan is None:
                    gdp_verify_plan = mixer.recurrent_plan
            else:
                gdp_layer_idx = None
                mixer = PreparedSparseMQA(
                    block_w.mixer,
                    config,
                    self.scratch.mixer_in,
                    self.scratch.sparse_mqa,
                    pool.sparse_mqa(spec.block_idx),
                    metadata.sparse_mqa,
                    mode=mqa_mode,
                    session=session,
                    name=f"{block_prefix}.sparse_mqa",
                    workspace=workspace,
                    dsa=config.dsa,
                    encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                    activation_mode=activation_mode,
                    runtime=runtime,
                    coordinator=coordinator,
                )

            mixer_write_ffn_read: PreparedWideWriteDualRead | None = None
            dense_ffn: PreparedUngatedMLP | None = None
            dense_ffn_all_reduce: PreparedAllReduce | None = None
            moe_layer: PreparedExl3LatentMoE | None = None
            ffn_emit_mxfp8 = False
            routed_task: side_streams.Task | None = None

            if spec.has_ffn:
                assert block_w.ffn_norm is not None and block_w.ffn_connection is not None
                if spec.is_dense_ffn:
                    assert block_w.ffn is not None
                    ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.w1)
                    mixer_write_ffn_read = PreparedWideWriteDualRead(
                        self.scratch.streams,
                        block_w.ffn_connection.read_logit,
                        block_w.ffn_norm,
                        update=(
                            self.scratch.gdp.reduced_output
                            if spec.is_gdp
                            else self.scratch.sparse_mqa.reduced_output
                        ),
                        write_logit=block_w.attention_connection.write_logit,
                        retention_logit=block_w.attention_connection.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=not ffn_emit_mxfp8,
                        emit_mxfp8_1=ffn_emit_mxfp8,
                    )
                    dense_ffn = PreparedUngatedMLP(
                        self.scratch.ffn_in,
                        block_w.ffn.w1,
                        block_w.ffn.w2,
                        self.scratch.dense_ffn.projected,
                        self.scratch.dense_ffn.intermediate,
                        self.scratch.dense_ffn.output,
                        session=session,
                        name=f"{block_prefix}.dense_ffn",
                        workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        activation_mode=activation_mode,
                        encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                        w2_mx=self.scratch.dense_ffn.w2_mx,
                    )
                    if self.world_size > 1:
                        dense_ffn_all_reduce = PreparedAllReduce(
                            self.scratch.dense_ffn.output,
                            self.scratch.reduced_dense_ffn,
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{block_prefix}.dense_ffn.all_reduce",
                        )
                else:
                    assert isinstance(block_w.ffn, LatentMoEWeights)
                    ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.shared_experts.w1)
                    mixer_write_ffn_read = PreparedWideWriteDualRead(
                        self.scratch.streams,
                        block_w.ffn_connection.read_logit,
                        block_w.ffn_norm,
                        update=(
                            self.scratch.gdp.reduced_output
                            if spec.is_gdp
                            else self.scratch.sparse_mqa.reduced_output
                        ),
                        write_logit=block_w.attention_connection.write_logit,
                        retention_logit=block_w.attention_connection.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=not ffn_emit_mxfp8,
                        emit_mxfp8_1=ffn_emit_mxfp8,
                    )
                    moe_layer = PreparedExl3LatentMoE(
                        block_w.ffn,
                        config.moe,
                        self.scratch.shortcut_in,
                        self.scratch.ffn_in,
                        moe_scratch,
                        session=session,
                        name=f"{block_prefix}.moe",
                        shared_workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        norm_eps=eps,
                        num_valid_tokens=metadata.gdp.num_tokens,
                        shared_encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                        activation_mode=activation_mode,
                        runtime=runtime,
                        coordinator=coordinator,
                        kernel_cache=kernel_cache,
                    )
                    if self.stream_overlap:
                        layer_ref = moe_layer
                        if layer_ref.has_routed_collective:
                            def _run_side(inputs, outputs, _layer=layer_ref):
                                _layer.run_routed_local(inputs[0], output=outputs[0])
                        else:
                            def _run_side(inputs, outputs, _layer=layer_ref):
                                _layer.run_routed(inputs[0], output=outputs[0])
                        routed_task = side_streams.register(_run_side, "nemochonk-shortcut-moe", self.device)

            if idx + 1 < num_blocks:
                next_w = weights.blocks[idx + 1]
                next_read_logit_1 = next_w.attention_connection.read_logit
                next_norm_1 = next_w.attention_norm
                next_emit_mxfp8 = _block_mixer_emit_mxfp8(next_w)
                next_sc_logit, next_sc_norm = _block_shortcut_read(next_w)
            else:
                next_read_logit_1 = weights.readout_logit
                next_norm_1 = weights.norm
                next_emit_mxfp8 = False
                next_sc_logit, next_sc_norm = None, None

            if spec.is_moe:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.moe.routed_output
                end_extra = self.scratch.moe.reduced_shared_output
            elif spec.is_dense_ffn:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.reduced_dense_ffn
                end_extra = None
            else:
                end_conn = block_w.attention_connection
                end_update = (
                    self.scratch.gdp.reduced_output
                    if spec.is_gdp
                    else self.scratch.sparse_mqa.reduced_output
                )
                end_extra = None

            end_write_next_read = PreparedWideWriteDualRead(
                self.scratch.streams,
                next_read_logit_1,
                next_norm_1,
                update=end_update,
                extra_update=end_extra,
                write_logit=end_conn.write_logit,
                retention_logit=end_conn.retention_logit,
                max_forget=max_forget,
                eps_1=eps,
                store_normed_1=True,
                emit_mxfp8_1=next_emit_mxfp8,
                read_logit_2=next_sc_logit,
                norm_weight_2=next_sc_norm,
                eps_2=eps,
                store_normed_2=True,
                emit_mxfp8_2=False,
            )
            prepared_blocks.append(
                _PreparedNemoChonkBlock(
                    spec=spec,
                    mixer=mixer,
                    gdp_layer_idx=gdp_layer_idx,
                    mixer_emit_mxfp8=mixer_emit_mxfp8,
                    mixer_write_ffn_read=mixer_write_ffn_read,
                    dense_ffn=dense_ffn,
                    dense_ffn_all_reduce=dense_ffn_all_reduce,
                    moe=moe_layer,
                    ffn_emit_mxfp8=ffn_emit_mxfp8,
                    routed_task=routed_task,
                    end_write_next_read=end_write_next_read,
                    next_emit_mixer_mxfp8=next_emit_mxfp8,
                    next_has_shortcut=next_sc_logit is not None,
                )
            )

        self.blocks: tuple[_PreparedNemoChonkBlock, ...] = tuple(prepared_blocks)
        self.gdp_block_indices = tuple(gdp_block_indices)
        self.gdp_verify_plan = gdp_verify_plan
        if gdp_block_indices:
            self.gdp_state_base_addrs, self.gdp_state_slot_strides = pool.gdp_recurrent_address_tables(
                block_indices=gdp_block_indices,
                device=self.device,
            )
        else:
            self.gdp_state_base_addrs = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.gdp_state_slot_strides = torch.empty((0,), dtype=torch.int64, device=self.device)
        self._gdp_commit_scratch = torch.empty((1,), dtype=torch.uint8, device=self.device)

        self.lm_head: PreparedVocabularyProjection | None = None
        if compute_logits:
            assert self.scratch.local_logits is not None and self.scratch.logits is not None
            gather = self.world_size > 1 and self.gather_logits
            vocab_rt = runtime if vocabulary_runtime is None else vocabulary_runtime
            if gather and (
                vocab_rt is None or not (hasattr(vocab_rt, "max_batch_size") or hasattr(vocab_rt, "max_gather_bytes"))
            ):
                raise ValueError(
                    "PreparedNemoChonkDecoder(compute_logits=True, gather_logits=True) with world_size > 1 "
                    "requires an all-gather vocabulary_runtime"
                )
            self.lm_head = PreparedVocabularyProjection(
                self.scratch.selected_hidden,
                weights.lm_head,
                self.scratch.local_logits,
                self.scratch.logits,
                runtime=vocab_rt if gather else None,
                session=session,
                coordinator=coordinator,
                name=f"{name}.lm_head",
                gather=gather,
            )

    def commit_gdp_speculation(
        self,
        *,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        records: GDPMultiLayerRecords | None = None,
        final_state_indices: torch.Tensor | None = None,
        boundary_state_indices: torch.Tensor | None = None,
        boundary_lens: torch.Tensor | None = None,
    ) -> None:
        if self.mode != "verify" or self.gdp_verify_plan is None:
            raise RuntimeError("commit_gdp_speculation requires mode='verify'")
        rec = self.gdp_records if records is None else records
        if rec is None:
            raise ValueError("commit_gdp_speculation requires GDPMultiLayerRecords")
        run_gdp_multi_layer_commit(
            self.gdp_verify_plan,
            pool=self.pool,
            records=rec,
            source_state_indices=source_state_indices,
            accepted_lens=accepted_lens,
            num_seqs=num_seqs,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            final_state_indices=final_state_indices,
            boundary_state_indices=boundary_state_indices,
            boundary_lens=boundary_lens,
            scratch=self._gdp_commit_scratch,
        )

    def forward_embeddings(
        self,
        embeddings: torch.Tensor,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedNemoChonkDecoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if gdp_records is not None and gdp_records is not self.gdp_records:
            raise ValueError("Bound PreparedNemoChonkDecoder uses the GDPMultiLayerRecords bound at preparation")
        scratch = self.scratch
        launch_triton(
            _expand_embedding_kernel,
            self._expand_compiled,
            (
                embeddings,
                scratch.streams,
                int(embeddings.stride(0)),
                int(scratch.streams.stride(0)),
                int(scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        )

        streams = scratch.streams
        _, (mixer_in, mixer_mx), second = self.entry_read(
            streams,
            out_1=scratch.mixer_in,
            mxfp8_out_1=scratch.mixer_mx if self._first_emit_mixer_mxfp8 else None,
            out_2=scratch.shortcut_in if self._first_has_shortcut else None,
        )
        assert mixer_in is not None
        shortcut_in = None if second is None else second[0]
        last_idx = len(self.blocks) - 1

        for idx, block in enumerate(self.blocks):
            spec = block.spec
            side_outputs: list[torch.Tensor] | None = None
            side_inputs: list[torch.Tensor] | None = None

            if spec.is_moe:
                assert block.moe is not None and shortcut_in is not None
                if block.routed_task is not None:
                    side_inputs = [shortcut_in, meta.gdp.num_tokens]
                    side_outputs = [
                        scratch.moe.expert_out if block.moe.has_routed_collective else scratch.moe.routed_output
                    ]
                    block.routed_task.launch(streams, side_inputs, side_outputs)
                else:
                    routed_out = block.moe.run_routed(shortcut_in)

            if spec.is_gdp:
                assert isinstance(block.mixer, PreparedGDP)
                mixer_out = block.mixer(
                    mixer_in,
                    encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                )
            else:
                assert isinstance(block.mixer, PreparedSparseMQA)
                mixer_out = block.mixer(
                    mixer_in,
                    encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                )

            if spec.has_ffn:
                assert block.mixer_write_ffn_read is not None
                streams, (ffn_in, ffn_mx), _ = block.mixer_write_ffn_read(
                    streams,
                    mixer_out,
                    out_streams=streams,
                    out_1=None if block.ffn_emit_mxfp8 else scratch.ffn_in,
                    mxfp8_out_1=scratch.ffn_mx if block.ffn_emit_mxfp8 else None,
                )
                if block.ffn_emit_mxfp8:
                    assert ffn_mx is not None
                    ffn_source = scratch.ffn_in
                else:
                    assert ffn_in is not None
                    ffn_source = ffn_in
                if spec.is_dense_ffn:
                    assert block.dense_ffn is not None
                    local_ffn = block.dense_ffn(
                        ffn_source,
                        encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                    )
                    end_update = (
                        local_ffn if block.dense_ffn_all_reduce is None else block.dense_ffn_all_reduce(local_ffn)
                    )
                    end_extra = None
                else:
                    assert block.moe is not None
                    shared_out = block.moe.run_shared(
                        ffn_source,
                        encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                    )
                    if block.routed_task is not None:
                        assert side_inputs is not None and side_outputs is not None
                        block.routed_task.join(shared_out, side_inputs, side_outputs)
                        if block.moe.has_routed_collective:
                            routed_out = block.moe.finish_routed(side_outputs[0])
                        else:
                            routed_out = side_outputs[0]
                    end_update = routed_out
                    end_extra = shared_out
            else:
                end_update = mixer_out
                end_extra = None

            out_1_dst = scratch.final_hidden if idx == last_idx else scratch.mixer_in
            streams, (next_in, next_mx), next_second = block.end_write_next_read(
                streams,
                end_update,
                extra_update=end_extra,
                out_streams=streams,
                out_1=out_1_dst,
                mxfp8_out_1=scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None,
                out_2=scratch.shortcut_in if block.next_has_shortcut else None,
            )
            assert next_in is not None
            mixer_in = next_in
            mixer_mx = next_mx
            shortcut_in = None if next_second is None else next_second[0]

        final_hidden = mixer_in
        if self.lm_head is None:
            return None, final_hidden
        if meta.logit_row_indices is not None:
            assert self._gather_compiled is not None
            launch_triton(
                _gather_rows_bf16_kernel,
                self._gather_compiled,
                (final_hidden, meta.logit_row_indices, scratch.selected_hidden),
                self._gather_grid,
                **self._gather_options,
            )
            logits = self.lm_head(scratch.selected_hidden)
        else:
            logits = self.lm_head(final_hidden)
        return logits, final_hidden

    def close(self) -> None:
        for block in self.blocks:
            if block.routed_task is not None:
                block.routed_task.close()
            if hasattr(block.mixer, "close"):
                block.mixer.close()

    def __call__(
        self,
        token_ids: torch.Tensor | None = None,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedNemoChonkDecoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if token_ids is not None and token_ids is not meta.token_ids:
            meta.token_ids.copy_(token_ids)
        embed_out = self.embedding()
        return self.forward_embeddings(embed_out, metadata=meta, gdp_records=gdp_records)


__all__ = [
    "DecoderScratch",
    "DecoderWorkspaces",
    "Mistral5Metadata",
    "PreparedNemoChonkDecoder",
    "decoder_gdp_gated_scratch_flags",
    "decoder_weights_support_fused_w2_mxfp8",
]
