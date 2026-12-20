# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a NemoChonk Flash 422B EXL3 tensor-parallel rank before native Helios serving."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import inspect
import json
from pathlib import Path

import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from hyperflare_recipes.components.vocabulary_sampling import (
    NORM_STATS_WORDS,
    PreparedVocabularyBlockVerification,
    PreparedVocabularySoftmax,
    sampling_policy_uses_filters,
)
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    _COMPILED_KINDS,
    _Mistral5Batch,
    _Mistral5Maintenance,
    _MTPCollectives,
    _PreparedMTPPrefill,
    _PreparedSpeculativeRound,
    _PreparedTextGeneration,
    _RankCleanup,
    _ResumeWeights,
    _absorb_capacities,
    _collect_close_resources,
    _collective_runtimes,
    _decode_batch_capacities,
    _decoder_scratch_tensors,
    _prefill_collective_runtime,
    _sample_rows,
    _speculative_sampling_collectives,
    _uses_vocabulary_parallel_sampling,
)
from hyperflare_recipes.recipes.mistral5.contract import checkpoint_encoding
from hyperflare_recipes.recipes.mistral5.frontend import (
    VOCABULARY,
    frontend_contract,
    prepare as prepare_frontend_settings,
    runtime_assets,
)
from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords
from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.mistral5.speculative_state import ConvSpeculativeState
from hyperflare_recipes.recipes.mistral5.tokenizer import convert_with_config
from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation import contract as _contract, runtime_core_pb2 as _proto
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology
from ignition.preparation.capture import capture_forwards
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession
from ignition.progress import phase

from .checkpoint import inspect_nemochonk_checkpoint, validate_checkpoint_inventory
from .config import NemoChonkConfig
from .decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedNemoChonkDecoder,
    decoder_gdp_gated_scratch_flags,
    decoder_weights_support_fused_w2_mxfp8,
)
from .exl3_moe import Exl3MoEScratch, prepare_exl3_moe_extension
from .recipe import RECIPE, NemoChonkParameters
from .weights import load_nemochonk_weights


_HISTORY_REGION_SUPPORTS_REPLICATED = (
    "replicated" in inspect.signature(_contract.history_region).parameters
)


def _prepare_nemochonk_contract(
    signatures,
    buffers,
    pool: Mistral5StatePool,
    *,
    vocabulary: int = VOCABULARY,
    draft_lag: int | None = None,
    page_tokens: int = PAGE_TOKENS,
):
    """Build the version-3 Helios ModelContract for a prepared NemoChonk rank."""
    kinds = {sig.kind for sig in signatures.values()}
    inputs = {kind: _contract.text_inputs(kind) for kind in kinds if kind != "vision"}

    continuation = _contract.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=_contract.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=draft_lag,
        )
    )
    pending = _contract.state_view("request_pending_token", 8)
    graphs = _contract.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
    )

    config = getattr(pool, "config", None)
    kv_regions = []
    for name, tensor in pool.pages.items():
        kwargs = {}
        if _HISTORY_REGION_SUPPORTS_REPLICATED:
            kwargs["replicated"] = name.endswith(".index_k") or config is None or config.n_kv_heads == 1
        kv_regions.append(
            _contract.history_region(
                buffers,
                f"cache.{name}",
                tensor,
                _proto.PAGED_KEY_VALUE,
                **kwargs,
            )
        )
    regions = [
        dict(kind=_proto.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
        *kv_regions,
    ]
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    return _contract.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=_contract.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=regions,
        graphs=graphs,
        vision=None,
        frontend=frontend_contract(include_vision=False),
    )


def _nemochonk_preparation_identities(
    params: dict[str, object],
    headers: list[str],
    config: PreparationConfig,
    world_size: int,
) -> tuple[str, dict[str, object], str]:
    """Build tuning identity, compiled-forward namespace, and server config identity for NemoChonk."""
    tuning_payload: dict[str, object] = {
        "params": params,
        "headers": headers,
        "world_size": world_size,
        "contract": "nemochonk.graph-inputs.v1",
        "dense_mxfp8": config.dense_mxfp8,
        "mtp": config.mtp,
    }
    forward_namespace: dict[str, object] = {}
    if config.draft_head_quantization is not None:
        forward_namespace["draft_head_quantization"] = config.draft_head_quantization
    tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(
        json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
    ).hexdigest()
    return tuning_identity, forward_namespace, identity


def _default_parameters() -> NemoChonkParameters:
    return replace(RECIPE.parameters, max_concurrency=4)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for one NemoChonk 422B EXL3 single-rank or TP rank group."""

    parameters: NemoChonkParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    minimum_pages: int | None = None
    dense_mxfp8: bool = True

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def mtp_path(self) -> str | None:
        return self.parameters.mtp_sidecar.mtp_path

    @property
    def mtp(self) -> bool:
        return (
            self.parameters.speculation is not None
            and max(self.speculative_widths, default=1) > 1
        )

    @property
    def max_draft_tokens(self) -> int:
        if not self.mtp:
            return 0
        return max(self.speculative_widths) - 1

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.mtp:
            return ()
        return speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
        )

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // PAGE_TOKENS + int(self.mtp)) * self.max_active

    @property
    def preparation_pages(self) -> int:
        return min(self.page_capacity, 2 * self.request_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, NemoChonkParameters):
            raise TypeError("NemoChonk PreparationConfig requires NemoChonkParameters")
        if type(self.compile_decoder) is not bool or type(self.stream_overlap) is not bool:
            raise TypeError("compile_decoder and stream_overlap must be booleans")
        if self.mtp_only and (not self.mtp or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled MTP speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(
                f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {self.draft_head_quantization!r}"
            )
        if self.draft_head_quantization is not None and not self.mtp:
            raise ValueError("--draft-head-quantization requires enabled MTP speculation with positive draft depth")
        if self.mtp and max(self.speculative_widths) > 8:
            raise ValueError("NemoChonk MTP verification supports at most seven draft tokens (width <= 8)")
        if self.speculative_fixed_width is not None and (
            type(self.speculative_fixed_width) is not int
            or self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed speculative width must belong to the configured widths")
        validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in (1, 2, 4)
            or len(set(placements)) != len(self.devices)
            or (
                self.hosts is not None
                and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
            )
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("NemoChonk requires one, two, or four distinct CUDA devices")
        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError(f"NemoChonk context must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, 1048576]")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS:
            raise ValueError(f"prefill chunk size must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, context]")
        request_capacity(self.max_active)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2_147_483_647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")


class _NemoChonkSpeculativeContext:
    """Shared MTP drafter, scratch, collectives, and RNG state for NemoChonk speculative rounds."""

    def __init__(
        self,
        *,
        weights,
        pool: Mistral5StatePool,
        requests: DeviceRequestState,
        inputs: BatchInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        workspaces: DecoderWorkspaces,
        session: RecordedPreparationSession,
        blocks: int,
        max_width: int,
        max_draft_tokens: int,
        max_prefill_tokens: int,
        decode_batch_capacities: tuple[int, ...],
        absorb_capacities: tuple[int, ...],
        min_verify_tokens: int,
        max_verify_tokens: int,
        stream_overlap: bool,
        vocabulary_parallel: bool,
        runtime=None,
        prefill_runtime=None,
        vocabulary_runtime=None,
        sampling_runtime=None,
        logprob_runtime=None,
        coordinator=None,
        kernel_cache: Path | str | None = None,
    ) -> None:
        device = pool.backing.device
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.workspaces = workspaces
        self.session = session
        self.max_width = max_width
        self.stream_overlap = stream_overlap
        self.vocabulary_parallel = vocabulary_parallel
        self.runtime = runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.coordinator = coordinator
        self.kernel_cache = kernel_cache
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        mtp_view = pool.mtp()
        assert mtp_view.index_k_cache is not None
        self.mtp_pool = MTPPool.from_views(
            mtp_view.key_cache,
            mtp_view.value_cache,
            mtp_view.index_k_cache,
        )
        decode_caps = tuple(sorted(set(decode_batch_capacities)))
        absorb_caps = tuple(sorted(set(absorb_capacities)))
        max_decode_batch = decode_caps[-1]
        logits_dtype = torch.float32 if weights.config.unemb_logits_in_fp32 else torch.bfloat16
        self.mtp_collectives = (
            _MTPCollectives(
                dim_row_counts=tuple(sorted({*decode_caps, *absorb_caps, max_prefill_tokens})),
                latent_row_counts=decode_caps,
                vocab_row_counts=decode_caps,
                dim=weights.config.dim,
                latent_dim=weights.config.moe.expert_latent_dim,
                vocab_size=weights.config.vocab_size,
                local_vocab=weights.config.local_vocab_size(weights.shard),
                logits_dtype=logits_dtype,
                device=device,
                runtime=runtime,
                prefill_runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name="nemochonk.mtp",
                include_vocab_gather=not self.vocabulary_parallel,
            )
            if weights.shard.world_size > 1
            else None
        )
        assert weights.mtp is not None
        draft_lm_head = weights.lm_head if weights.mtp.draft_head is None else weights.mtp.draft_head
        self.mtp = PreparedMistral5MTP(
            weights.config,
            weights.mtp,
            weights.embedding,
            draft_lm_head,
            self.mtp_pool,
            max_batch_size=max_decode_batch,
            max_prefill_tokens=max_prefill_tokens,
            decode_batch_capacities=decode_caps,
            absorb_capacities=absorb_caps,
            prefill_cache_only=True,
            max_pages_per_seq=blocks,
            default_depth=max(1, max_draft_tokens),
            shard=weights.shard,
            session=session,
            workspace=workspaces.main,
            all_reduce=None if self.mtp_collectives is None else self.mtp_collectives.all_reduce,
            vocab_all_gather=(
                None
                if self.mtp_collectives is None or self.vocabulary_parallel
                else self.mtp_collectives.vocab_all_gather
            ),
            prefill_compute_logits=False,
            name="nemochonk.mtp",
        )
        self.conv_states_by_batch: dict[int, ConvSpeculativeState] = {}
        self._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())
        weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
        verify_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
            min_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_gdp_mx, verify_gdp_bf16 = decoder_gdp_gated_scratch_flags(
            weights,
            min_verify_tokens,
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        self.shared_verify_scratch = DecoderScratch.allocate(
            max_verify_tokens,
            weights.config,
            device,
            world_size=weights.shard.world_size,
            logit_rows=max_verify_tokens,
            compute_logits=True,
            gather_logits=not self.vocabulary_parallel,
            allocate_w2_mx=verify_w2_mx,
            allocate_intermediate=not verify_all_fused,
            include_mxfp8_gdp_gated=verify_gdp_mx,
            include_bf16_gdp_gated=verify_gdp_bf16,
        )
        self.shared_verify_exl3_scratch = Exl3MoEScratch.allocate(
            max_verify_tokens,
            weights.config.moe.num_experts_per_tok,
            weights.config.moe.expert_latent_dim,
            weights.config.moe.expert_hidden_dim,
            device,
        )

    def verify_scratch_for(self, tokens: int) -> DecoderScratch:
        return self.shared_verify_scratch.rows(tokens, logit_rows=tokens)

    def verify_exl3_scratch_for(self, tokens: int) -> Exl3MoEScratch:
        return self.shared_verify_exl3_scratch.rows(tokens, self.weights.config.moe.num_experts_per_tok)

    def conv_state_for_batch(self, batch: int, max_width: int) -> ConvSpeculativeState:
        existing = self.conv_states_by_batch.get(batch)
        if existing is not None:
            return existing
        cfg = self.weights.config
        conv_dim = cfg.gdp.conv_dim // self.weights.shard.world_size
        state = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=conv_dim,
            device=self.pool.backing.device,
            max_width=max(max_width, self.max_width),
            null_state_index=0,
            allocate_verify_inputs=False,
        )
        state.bind_conv_states(self._gdp_conv_views, index_dtype=torch.int64)
        self.conv_states_by_batch[batch] = state
        return state


class _PreparedNemoChonkSpeculativeRound(_PreparedSpeculativeRound):
    """Speculative round using PreparedNemoChonkDecoder for target verification."""

    def __init__(self, ctx: _NemoChonkSpeculativeContext, batch: int, width: int, name: str) -> None:
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.name = name
        self.vocabulary_parallel = ctx.vocabulary_parallel
        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        vocab = ctx.requests.vocab_size
        cfg = ctx.weights.config
        self.local_vocab = cfg.local_vocab_size(ctx.weights.shard) if self.vocabulary_parallel else vocab

        self.gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            batch,
            cfg.local_gdp_v_heads(ctx.weights.shard),
            width,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        self.verify_metadata = Mistral5Metadata.allocate(
            batch * width,
            batch,
            blocks,
            device,
            logit_rows=batch * width,
        )
        verify_overlap = ctx.stream_overlap and (ctx.weights.shard.world_size > 1 or batch * width >= 16)
        self.verify_decoder = PreparedNemoChonkDecoder(
            ctx.weights,
            ctx.pool,
            self.verify_metadata,
            mode="verify",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            scratch=ctx.verify_scratch_for(batch * width),
            exl3_scratch=ctx.verify_exl3_scratch_for(batch * width),
            name=f"{name}.target",
            stream_overlap=verify_overlap,
            max_width=width,
            gdp_records=self.gdp_records,
            gather_logits=not self.vocabulary_parallel,
            runtime=ctx.runtime,
            vocabulary_runtime=ctx.vocabulary_runtime,
            coordinator=ctx.coordinator,
            kernel_cache=ctx.kernel_cache,
        )
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self.validate_meta = Mistral5Metadata.allocate(batch, batch, blocks, device)
        self.validator = _Mistral5Batch(
            ctx.inputs,
            ctx.requests,
            self.validate_meta,
            mode="decode",
            shard=ctx.weights.shard,
            pages=ctx.pool.memory_capacity[1:],
        )
        val_buf = torch.zeros((1, max(8, 2 * ctx.requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=ctx.runtime,
            coordinator=ctx.coordinator,
            session=ctx.session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=ctx.session)

        drafts_example = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
        valid_example = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        seed_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        offset_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        row_args = (
            ctx.requests,
            ctx.inputs.row_slot_ids[:batch],
            ctx.inputs.row_generations[:batch],
            ctx.inputs.live_rows,
        )
        limits = ctx.inputs.query_lengths[:batch]

        self.sharded_proposal: PreparedVocabularySoftmax | None = None
        self.sharded_logprobs: PreparedVocabularyParallelLogprobs | None = None
        self._has_raw_lse = False
        if self.vocabulary_parallel:
            self.sampling_layouts = {}
            assert self.verify_decoder.scratch.local_logits is not None
            local_vocab = self.local_vocab
            start = ctx.weights.shard.rank * local_vocab
            logits_bw = self.verify_decoder.scratch.local_logits.view(batch, width, local_vocab)
            probs_example = torch.zeros((batch, width - 1, local_vocab), dtype=torch.float32, device=device)
            draft_norm_stats_example = torch.zeros(
                (batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            target_probs_example = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
            target_valid_example = torch.empty((batch, width), dtype=torch.bool, device=device)
            target_norm_stats_example = torch.empty(
                (batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            raw_lse_example = (
                torch.empty((batch, width), dtype=torch.float32, device=device)
                if ctx.completion.logprobs is not None
                else None
            )
            self._has_raw_lse = raw_lse_example is not None
            sharded_options = dict(
                start=start,
                runtime=ctx.sampling_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                token_limits=limits,
            )
            self.proposals = ()
            if width > 1:
                assert ctx.mtp._decode.logits is not None
                draft_logits_example = ctx.mtp._decode.logits[:batch, None, :].expand(batch, width - 1, -1)
                self.sharded_proposal = PreparedVocabularySoftmax(
                    draft_logits_example,
                    probs_example,
                    valid_example,
                    *row_args,
                    drafts_example,
                    seeds=seed_example,
                    offsets=offset_example,
                    tokens=drafts_example,
                    norm_stats=draft_norm_stats_example,
                    name=f"{name}.proposal",
                    **sharded_options,
                )
                self.sharded_proposal.prepare()
            row_offsets = (
                self.verify_metadata.gdp.query_start_loc[:batch]
                if getattr(ctx.requests, "grammar_delivery", None) is not None
                else None
            )
            self.target_dist = PreparedVocabularySoftmax(
                logits_bw,
                target_probs_example,
                target_valid_example,
                *row_args,
                drafts_example,
                apply_filters=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                norm_stats=target_norm_stats_example,
                raw_lse=raw_lse_example,
                logprob_requested=ctx.completion.requested if raw_lse_example is not None else None,
                row_offsets=row_offsets,
                name=f"{name}.target",
                **sharded_options,
            )
            self.target_dist.prepare()
            self.verify_op = PreparedVocabularyBlockVerification(
                probs_example,
                drafts_example,
                target_probs_example,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=target_valid_example,
                draft_norm_stats=draft_norm_stats_example,
                target_norm_stats=target_norm_stats_example,
                name=f"{name}.verification",
                **sharded_options,
            )
            self.verify_op.prepare()
            self.sharded_logprobs = PreparedVocabularyParallelLogprobs(
                logits_bw,
                ctx.completion,
                *row_args[1:],
                ctx.frame,
                vocabulary=vocab,
                offset=start,
                runtime=ctx.logprob_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                name=f"{name}.logprobs",
                raw_lse=raw_lse_example,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                *row_args[1:],
                ctx.completion,
                ctx.frame,
                ctx.sequence,
                logprobs=self.sharded_logprobs,
                rng=ctx.rng,
                token_limits=limits,
            )
            self.commit_op.prepare()
            if self.sharded_proposal is not None:
                self.sharded_proposal.functional(session=ctx.session)
            self.target_dist.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)
        else:
            self.sampling_layouts = {
                "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
                "verify": PreparedStochasticVerification.scratch_layout(batch, width, vocab),
            }
            if width > 1:
                self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(batch, 1, vocab)

            draft_logits_example = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
            probs_example = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
            sampled_example = torch.zeros((batch,), dtype=torch.int64, device=device)
            sampling_scratch = self._sampling_scratch(device)

            assert self.verify_decoder.scratch.logits is not None
            logits_bw = self.verify_decoder.scratch.logits.view(batch, width, vocab)

            self.target_dist = PreparedSpeculativeDistributions(
                logits_bw,
                *row_args,
                drafts_example,
                token_limits=limits,
                row_offsets=self.verify_metadata.gdp.query_start_loc[:batch],
                workspace=sampling_scratch["target"],
            )
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_example,
                    *row_args,
                    drafts_example,
                    prefix_offset=step,
                    seed=seed_example,
                    offset=offset_example,
                    sampled=sampled_example,
                    workspace=sampling_scratch["proposal"],
                )
                for step in range(width - 1)
            )
            self.target_dist.prepare()
            for proposal in self.proposals:
                proposal.prepare()
            self.verify_op = PreparedStochasticVerification(
                probs_example,
                drafts_example,
                self.target_dist.probabilities,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=self.target_dist.valid,
                token_limits=limits,
                workspace=sampling_scratch["verify"],
            )
            self.verify_op.prepare()
            prepare_sampling_broadcasts(
                self.proposals,
                self.verify_op,
                collectives=ctx.collectives,
                session=ctx.session,
                name=name,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                ctx.inputs.row_slot_ids[:batch],
                ctx.inputs.row_generations[:batch],
                ctx.inputs.live_rows,
                ctx.completion,
                ctx.frame,
                ctx.sequence,
                logits=logits_bw,
                rng=ctx.rng,
                token_limits=limits,
            )
            self.commit_op.prepare()
            self.target_dist.functional(session=ctx.session)
            for proposal in self.proposals:
                proposal.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)

        self.commit_task: side_streams.Task | None = None
        if ctx.stream_overlap and device.type == "cuda":
            verify_dec = self.verify_decoder
            verify_meta = self.verify_metadata
            conv_st = self.conv_state

            def _run_commit_and_rollback(
                inputs,
                _outputs,
                _dec=verify_dec,
                _meta=verify_meta,
                _conv=conv_st,
            ):
                emitted_in = inputs[0]
                _dec.commit_gdp_speculation(
                    source_state_indices=_meta.gdp.initial_state_indices,
                    accepted_lens=emitted_in,
                    num_seqs=_meta.gdp.num_seqs,
                    final_state_indices=_meta.gdp.final_state_indices,
                )
                _conv.rollback_speculative_tail(
                    _meta.gdp.initial_state_indices,
                    emitted_in,
                    _meta.gdp.num_seqs,
                    final_state_indices=_meta.gdp.final_state_indices,
                )

            self.commit_task = side_streams.register(
                _run_commit_and_rollback,
                "nemochonk-spec-state",
                device,
                low_priority=True,
            )


@torch.no_grad()
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load NemoChonk 422B EXL3 weights, tune kernels, capture graphs, and build PreparedModel."""
    snapshot = Path(snapshot).expanduser().resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device_ordinal = config.devices[rank]
    device = torch.device(f"cuda:{device_ordinal}")
    torch.cuda.set_device(device)

    prepare_exl3_moe_extension(kernel_cache=config.kernel_cache, device=device)

    manifest = inspect_nemochonk_checkpoint(
        snapshot,
        include_mtp=config.mtp,
        mtp_path=config.mtp_path,
    )
    validate_checkpoint_inventory(manifest, require_complete=True)
    model_cfg: NemoChonkConfig = manifest.config
    model_cfg.validate_shard(shard)
    if config.mtp and (model_cfg.mtp is None or not manifest.has_mtp):
        raise ValueError(
            "NemoChonk speculative serving requires Mia MTP weights; pass --no-mtp for base-only export "
            "or pass --mtp-path / merge model-mtp.safetensors into the snapshot"
        )

    cleanup = _RankCleanup(device)
    try:
        return _prepare_rank_body(
            snapshot,
            config,
            rank=rank,
            shard=shard,
            device_ordinal=device_ordinal,
            device=device,
            group=group,
            progress=progress,
            core_storage=core_storage,
            manifest=manifest,
            model_cfg=model_cfg,
            cleanup=cleanup,
        )
    except BaseException:
        cleanup.close()
        raise


def _prepare_rank_body(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    shard: TensorParallelShard,
    device_ordinal: int,
    device: torch.device,
    group,
    progress,
    core_storage,
    manifest,
    model_cfg: NemoChonkConfig,
    cleanup: _RankCleanup,
) -> PreparedModel:
    with phase(progress, f"Load NemoChonk EXL3 weights (TP{shard.world_size} rank {rank})"):
        weights = load_nemochonk_weights(
            manifest,
            device,
            shard=shard,
            include_mtp=config.mtp,
            dense_mxfp8=config.dense_mxfp8,
            prepare_b12x_mtp=config.mtp,
            draft_head_quantization=config.draft_head_quantization if config.mtp else None,
            progress=progress,
        )

    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(
            model_cfg,
            shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=config.mtp,
        )
        bytes_per_page = page_bytes(model_cfg, shard, include_mtp=config.mtp)
        snapshots = 1 if core_storage is not None else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
        slots = config.request_capacity
        state_rows = snapshots + slots
        pages = config.preparation_pages if core_storage is not None else config.page_capacity
        blocks = config.context // PAGE_TOKENS
        total_device_bytes = torch.cuda.mem_get_info(device)[1]
        max_cache_pages = minimum_across_ranks(total_device_bytes // bytes_per_page, group)
        max_state_rows = minimum_across_ranks(max(state_rows + 1, total_device_bytes // layout.row_bytes), group)
        backed_slots = state_rows + 1 if core_storage is not None else None

        pool = Mistral5StatePool.for_model(
            model_cfg,
            state_rows + 1,
            pages,
            device,
            shard=shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=config.mtp,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            maximum_rows=max_state_rows,
            backed_slots=backed_slots,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=model_cfg.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model_cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        cleanup.grammar_delivery = grammar_delivery

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        sample_rows = _sample_rows(config, slots)
        collective, prefill_collective, vocabulary_collective = _collective_runtimes(
            config,
            model_cfg,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            core_storage=core_storage,
            cleanup=cleanup,
        )
        sampling_collective, logprob_collective = _speculative_sampling_collectives(
            config,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            collective=collective,
            ipc=ipc,
            cleanup=cleanup,
        )

        tuning_identity, forward_namespace, identity = _nemochonk_preparation_identities(
            json.loads((snapshot / "params.json").read_text(encoding="utf-8")),
            [s.header_sha256 for s in manifest.shards],
            config,
            shard.world_size,
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=tuning_identity,
            forward_namespace=forward_namespace,
            workload_schema="nemochonk-exl3-tp-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        cleanup.session = session
        workspaces = DecoderWorkspaces.create(
            device,
            stream_overlap=False,
            runtime=collective,
        )
        session.register_scratch(workspaces.main)
        if config.stream_overlap:
            session.add_auxiliary_streams([side_streams.side_stream(device, "nemochonk-shortcut-moe")])

        buffers: dict[str, torch.Tensor] = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            request_pending_token=requests.pending_token,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

        spec_ctx: _NemoChonkSpeculativeContext | None = None
        if config.mtp:
            spec_ctx = _NemoChonkSpeculativeContext(
                weights=weights,
                pool=pool,
                requests=requests,
                inputs=inputs,
                completion=completion,
                frame=frame,
                sequence=sequence,
                workspaces=workspaces,
                session=session,
                blocks=blocks,
                max_width=max(config.speculative_widths),
                max_draft_tokens=config.max_draft_tokens,
                max_prefill_tokens=max(config.prefill_chunk_size, sample_rows),
                decode_batch_capacities=_decode_batch_capacities(config, slots),
                absorb_capacities=_absorb_capacities(config, slots),
                min_verify_tokens=min(b * w for b, w in config.speculative_shapes),
                max_verify_tokens=max(b * w for b, w in config.speculative_shapes),
                stream_overlap=config.stream_overlap,
                vocabulary_parallel=_uses_vocabulary_parallel_sampling(config, shard.world_size),
                runtime=collective,
                prefill_runtime=prefill_collective,
                vocabulary_runtime=vocabulary_collective,
                sampling_runtime=sampling_collective,
                logprob_runtime=logprob_collective,
                coordinator=coordinator,
                kernel_cache=config.kernel_cache,
            )
            buffers["draft_page_tables"] = spec_ctx.draft_tables

    forwards: dict[str, object] = {}
    signatures: dict[str, GraphSignature] = {}
    zero_scratch_tensors: list[torch.Tensor] = []

    def add(name: str, fn: object, kind: str, rows: int, tokens: int, fields, *, enabled: bool | None = None) -> None:
        forwards[name] = fn
        signatures[name] = GraphSignature(
            kind,
            rows,
            tokens,
            tuple(fields),
            speculation_enabled=enabled,
        )

    base_prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    base_decode_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    spec_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        "draft_page_tables",
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

    graph_modes = serving_modes(config.mtp, config.mtp_only)
    prefill_decoders: dict[int, tuple[PreparedNemoChonkDecoder, _Mistral5Batch, _PreparedTextGeneration]] = {}
    decode_decoders: dict[int, PreparedNemoChonkDecoder] = {}
    speculative_rounds: list[_PreparedNemoChonkSpeculativeRound] = []

    prefill_stream_overlap = config.stream_overlap and shard.world_size > 1
    max_prefill_cap = max(config.prefill_capacities)
    min_prefill_cap = min(config.prefill_capacities)
    weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
    prefill_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
        max_prefill_cap,
        activation_mode="auto",
        session=session,
        device=device,
    )
    prefill_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
        min_prefill_cap,
        activation_mode="auto",
        session=session,
        device=device,
    )
    prefill_gdp_mx, prefill_gdp_bf16 = decoder_gdp_gated_scratch_flags(
        weights,
        min_prefill_cap,
        max_prefill_cap,
        activation_mode="auto",
        session=session,
        device=device,
    )
    shared_prefill_scratch = DecoderScratch.allocate(
        max_prefill_cap,
        model_cfg,
        device,
        world_size=shard.world_size,
        logit_rows=1,
        compute_logits=True,
        allocate_w2_mx=prefill_w2_mx,
        allocate_intermediate=not prefill_all_fused,
        include_mxfp8_gdp_gated=prefill_gdp_mx,
        include_bf16_gdp_gated=prefill_gdp_bf16,
    )
    shared_prefill_exl3 = Exl3MoEScratch.allocate(
        max_prefill_cap,
        model_cfg.moe.num_experts_per_tok,
        model_cfg.moe.expert_latent_dim,
        model_cfg.moe.expert_hidden_dim,
        device,
    )
    zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_prefill_scratch))
    zero_scratch_tensors.extend(shared_prefill_exl3.tensors())

    for cap in reversed(config.prefill_capacities):
        prefill_runtime = _prefill_collective_runtime(cap, collective, prefill_collective)
        meta = Mistral5Metadata.allocate(
            cap,
            1,
            blocks,
            device,
            shared_page_table=True,
            logit_rows=1,
        )
        decoder = PreparedNemoChonkDecoder(
            weights,
            pool,
            meta,
            mode="prefill",
            session=session,
            workspace=workspaces.main,
            scratch=shared_prefill_scratch.rows(cap),
            exl3_scratch=shared_prefill_exl3.rows(cap, model_cfg.moe.num_experts_per_tok),
            name=f"prefill{cap}",
            stream_overlap=prefill_stream_overlap,
            runtime=prefill_runtime,
            vocabulary_runtime=vocabulary_collective,
            coordinator=coordinator,
            kernel_cache=config.kernel_cache,
        )
        cleanup.decoders.append(decoder)
        batch = _Mistral5Batch(
            inputs,
            requests,
            meta,
            mode="prefill",
            shard=shard,
            pages=pool.memory_capacity[1:],
        )
        generation = _PreparedTextGeneration(
            decoder,
            batch,
            pool,
            completion,
            frame,
            sequence,
            runtime=collective,
            vocabulary_runtime=vocabulary_collective,
            coordinator=coordinator,
            session=session,
            name=f"prefill{cap}.gen",
            grammar_delivery=grammar_delivery,
        )
        prefill_decoders[cap] = (decoder, batch, generation)

    for enabled in graph_modes:
        suffix = "-no-mtp" if config.mtp and not enabled else ""
        for cap in reversed(config.prefill_capacities):
            _, _, generation = prefill_decoders[cap]
            name = f"prefill{cap}" + suffix
            fwd: object = generation
            fields = list(base_prefill_fields)
            if enabled:
                assert spec_ctx is not None
                fwd = _PreparedMTPPrefill(generation, spec_ctx.mtp, spec_ctx.draft_tables)
                fields.append("draft_page_tables")
            add(name, fwd, "prefill", 1, cap, fields, enabled=enabled)

        if not enabled:
            for b_cap in config.batch_capacities:
                name = f"decode{b_cap}"
                meta = Mistral5Metadata.allocate(b_cap, b_cap, blocks, device, logit_rows=b_cap)
                decoder = PreparedNemoChonkDecoder(
                    weights,
                    pool,
                    meta,
                    mode="decode",
                    session=session,
                    workspace=workspaces.main,
                    name=name,
                    stream_overlap=config.stream_overlap,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    kernel_cache=config.kernel_cache,
                )
                decode_decoders[b_cap] = decoder
                cleanup.decoders.append(decoder)
                zero_scratch_tensors.extend(_decoder_scratch_tensors(decoder.scratch))
                zero_scratch_tensors.extend(decoder.exl3_scratch.tensors())
                batch = _Mistral5Batch(
                    inputs,
                    requests,
                    meta,
                    mode="decode",
                    shard=shard,
                    pages=pool.memory_capacity[1:],
                )
                generation = _PreparedTextGeneration(
                    decoder,
                    batch,
                    pool,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.gen",
                    grammar_delivery=grammar_delivery,
                )
                add(name, generation, "decode", b_cap, 1, base_decode_fields, enabled=False)

    if spec_ctx is not None:
        zero_scratch_tensors.extend(_decoder_scratch_tensors(spec_ctx.shared_verify_scratch))
        zero_scratch_tensors.extend(spec_ctx.shared_verify_exl3_scratch.tensors())
        for b_cap, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
            name = f"speculative{b_cap}x{width}"
            round_op = _PreparedNemoChonkSpeculativeRound(spec_ctx, b_cap, width, name)
            speculative_rounds.append(round_op)
            cleanup.decoders.append(round_op)
            cleanup.decoders.append(round_op.verify_decoder)
            zero_scratch_tensors.extend(
                (
                    round_op.gdp_records.delta_cache,
                    round_op.gdp_records.k_cache,
                    round_op.gdp_records.decay_cache,
                )
            )
            add(name, round_op, "speculative", b_cap, width, spec_fields, enabled=True)

    resume_weights = _ResumeWeights(shard=weights.shard, head=weights.lm_head)
    for enabled in graph_modes:
        suffix = "-no-mtp" if config.mtp and not enabled else ""
        for b_cap in config.batch_capacities:
            name = f"resume{b_cap}" + suffix
            resume_op = PreparedResume(
                resume_weights,
                requests,
                pool,
                inputs,
                completion,
                frame,
                sequence,
                rows=b_cap,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=name,
                logits_dtype=torch.float32 if model_cfg.unemb_logits_in_fp32 else torch.bfloat16,
                workspace=workspaces.main,
                grammar_delivery=grammar_delivery,
            )
            add(name, resume_op, "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
            for mode in ("init", "restore", "snapshot"):
                m_name = f"{mode}{b_cap}" + suffix
                maint_op = _Mistral5Maintenance(
                    mode,
                    requests,
                    pool,
                    commands,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=m_name,
                    capacity=b_cap,
                    admission_buffers=admission,
                    draft_tables=spec_ctx.draft_tables if (enabled and spec_ctx is not None) else None,
                )
                m_fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(
                    m_name,
                    maint_op,
                    mode,
                    b_cap,
                    1,
                    (*m_fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *commands.buffers()),
                    enabled=enabled,
                )

    torch.cuda.empty_cache()

    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    workspaces.release_preparation()

    def materialize() -> None:
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=_COMPILED_KINDS,
    )
    cleanup.graphs = graphs

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)

    converted = convert_with_config(snapshot)
    frontend_settings = prepare_frontend_settings(
        snapshot,
        language_model_only=True,
        converted=converted,
    )
    assets = runtime_assets(snapshot, tokenizer=converted[0])
    model_contract = _prepare_nemochonk_contract(
        signatures,
        buffers,
        pool,
        vocabulary=model_cfg.vocab_size,
        draft_lag=1 if config.mtp else None,
        page_tokens=PAGE_TOKENS,
    )
    server_config: dict[str, object] = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": model_contract,
    }
    if config.mtp:
        server_config.update(
            speculative_widths=tuple(sorted({width for _, width in config.speculative_shapes})),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": device_ordinal,
        "weights_bytes": weights.allocated_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "state_row_bytes": layout.row_bytes,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": workspaces.total_bytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
    }

    weight_roots: dict[str, object] = {"weights": weights}
    weight_components: dict[str, str] = {
        "weights.embedding": "embedding",
        "weights.readout_logit": "readout",
        "weights.norm": "norm",
        "weights.lm_head": "lm_head",
    }
    if weights.mtp is not None:
        weight_components["weights.mtp"] = "mtp"
    rebuild_weights = declare_weights(
        weight_roots,
        components=weight_components,
        layers=("blocks",),
    )

    zero_tensors: list[torch.Tensor] = [
        workspaces.main.tensor,
        *zero_scratch_tensors,
    ]
    if spec_ctx is not None:
        for conv_st in spec_ctx.conv_states_by_batch.values():
            zero_tensors.append(conv_st.snapshot)
        zero_tensors.extend(spec_ctx.mtp.disposable_tensors())

    decoders = tuple(
        dict.fromkeys(
            (
                *(dec for dec, _, _ in prefill_decoders.values()),
                *decode_decoders.values(),
                *(round_op.verify_decoder for round_op in speculative_rounds),
            )
        )
    )
    close_resources = _collect_close_resources(
        decoders,
        speculative_rounds,
        prefill_collective,
        sampling_collective,
        logprob_collective,
        vocabulary_collective,
        collective,
    )
    return PreparedModel(
        rebuild_weights=rebuild_weights,
        device=device_ordinal,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=close_resources,
        export_zero_ranges=(*storage_ranges(zero_tensors), *completion.zero_ranges()),
        resources=(
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            workspaces,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            prefill_collective,
            vocabulary_collective,
            sampling_collective,
            logprob_collective,
            spec_ctx,
            prefill_decoders,
            decode_decoders,
            speculative_rounds,
        ),
    )


def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare a single-GPU NemoChonk EXL3 instance."""
    if len(config.devices) != 1:
        raise ValueError("single-rank NemoChonk preparation requires one device")
    return prepare_rank(
        snapshot,
        config,
        rank=0,
        group=None,
        progress=progress,
        core_storage=core_storage,
    )


__all__ = [
    "BatchInputs",
    "PreparationConfig",
    "prepare",
    "prepare_rank",
]
