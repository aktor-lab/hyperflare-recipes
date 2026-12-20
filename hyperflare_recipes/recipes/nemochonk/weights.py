# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming EXL3 MUL1 and optional Mia BF16+MXFP4 MTP weight loader for NemoChonk 422B."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from safetensors import safe_open
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    _aligned_range,
    prepare_experts_weights,
)
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    EXL3_MUL1_SENTINEL,
    Exl3DequantCache,
    dequantize_mul1_source_slice,
    quantize_mul1_source_to_mxfp8_blocks,
)
from hyperflare_recipes.recipes.mistral5.config import DSAConfig
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5Weights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    WideResidualWeights,
    _quantize_draft_head,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .checkpoint import NemoChonkCheckpoint
from .config import NemoChonkConfig
from .exl3_moe import Exl3RoutedExpertsWeights
from .memory import expert_partition

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.moe.fused_moe import PreparedExperts


def planned_nemochonk_shard_shapes(
    config: NemoChonkConfig,
    shard: TensorParallelShard,
    *,
    include_mtp: bool = False,
) -> dict[str, tuple[int, ...]]:
    """Return expected rank-local tensor shapes for NemoChonk TP sharding validation."""
    config.validate_shard(shard)
    world = shard.world_size
    gdp = config.gdp
    dsa = config.dsa
    moe = config.moe

    gdp_heads = gdp.n_v_heads // world
    gdp_q = gdp_heads * gdp.qk_head_dim
    gdp_k = gdp_heads * gdp.num_householder * gdp.qk_head_dim
    gdp_v = gdp_heads * gdp.num_householder * gdp.v_head_dim
    gdp_o = gdp_heads * gdp.v_head_dim

    q_local = (config.n_heads // world) * config.head_dim
    kv_rep = config.n_kv_heads * config.head_dim
    dense_inter = config.hidden_dim // world
    shared_inter = moe.shared_intermediate_dim // world
    first_exp, last_exp = expert_partition(shard.rank, world, moe.num_experts)
    local_experts = last_exp - first_exp

    shapes: dict[str, tuple[int, ...]] = {
        "embedding": (config.vocab_size, config.dim),
        "lm_head": (config.vocab_size // world, config.dim),
        "norm": (config.dim,),
        "readout_logit": (config.wide_residual.num_residuals,),
        "gdp.wqkv_gate": (gdp_q + gdp_k + gdp_v + gdp_o, config.dim),
        "gdp.w_decay_beta": (gdp_heads * (1 + gdp.num_householder), config.dim),
        "gdp.wo": (config.dim, gdp_o),
        "gdp.conv1d": (gdp_q + gdp_k + gdp_v, gdp.conv_kernel_size),
        "gdp.A_log": (gdp_heads,),
        "gdp.dt_bias": (gdp_heads,),
        "gdp.o_norm": (gdp_o,),
        "sparse_mqa.qkv_proj": (q_local + 2 * kv_rep, config.dim),
        "sparse_mqa.wo": (config.dim, q_local),
        "dsa.wq_b": (dsa.n_heads * dsa.head_dim, config.dim),
        "dsa.wk_weights_proj": (dsa.head_dim + dsa.n_heads, config.dim),
        "dense_ffn.w1": (dense_inter, config.dim),
        "dense_ffn.w2": (config.dim, dense_inter),
        "moe.gate": (moe.num_experts, config.dim),
        "moe.router_biases": (moe.num_experts,),
        "moe.routed_expert_down_proj": (moe.expert_latent_dim, config.dim),
        "moe.routed_expert_norm": (moe.expert_latent_dim,),
        "moe.routed_expert_up_proj": (config.dim, moe.expert_latent_dim),
        "moe.experts.local_count": (local_experts,),
        "moe.experts.w1_suh": (local_experts, moe.expert_latent_dim),
        "moe.experts.w1_svh": (local_experts, moe.expert_hidden_dim),
        "moe.experts.w2_suh": (local_experts, moe.expert_hidden_dim),
        "moe.experts.w2_svh": (local_experts, moe.expert_latent_dim),
        "moe.shared_experts.w1": (shared_inter, config.dim),
        "moe.shared_experts.w2": (config.dim, shared_inter),
    }
    if include_mtp and config.mtp is not None:
        mtp_dsa = config.mtp.dsa if config.mtp.dsa is not None else dsa
        mtp_expert_inter = moe.expert_hidden_dim // world
        shapes.update(
            {
                "mtp.linear": (config.dim, (2 * config.dim) // world),
                "mtp.sparse_mqa.qkv_proj": (q_local + 2 * kv_rep, config.dim),
                "mtp.sparse_mqa.wo": (config.dim, q_local),
                "mtp.dsa.wq_b": (mtp_dsa.n_heads * mtp_dsa.head_dim, config.dim),
                "mtp.dsa.wk_weights_proj": (mtp_dsa.head_dim + mtp_dsa.n_heads, config.dim),
                "mtp.shared_experts.w1": (shared_inter, config.dim),
                "mtp.shared_experts.w2": (config.dim, shared_inter),
                "mtp.experts.w1_weight": (moe.num_experts, mtp_expert_inter, moe.expert_latent_dim // 2),
                "mtp.experts.w1_scale": (moe.num_experts, mtp_expert_inter, moe.expert_latent_dim // 32),
                "mtp.experts.w2_weight": (moe.num_experts, moe.expert_latent_dim, mtp_expert_inter // 2),
                "mtp.experts.w2_scale": (moe.num_experts, moe.expert_latent_dim, mtp_expert_inter // 32),
            }
        )
    return shapes


_ST_DTYPE_TO_TORCH = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
}


class _SafetensorsSliceView:
    """Lazy sliceable view over a safetensors tensor matching b12x loader source semantics."""

    def __init__(self, handle, key: str, shape: tuple[int, ...], dtype: torch.dtype, slices: tuple = ()) -> None:
        self._handle = handle
        self._key = key
        self.shape = shape
        self.dtype = dtype
        self._slices = slices

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = (item,)
        if self._slices:
            # Materialize chained slice only when nested slicing occurs.
            tensor = self.materialize()[item]
            return _MaterializedSliceView(tensor)
        new_shape: list[int] = []
        for idx, dim in enumerate(self.shape):
            if idx < len(item):
                s = item[idx]
                if isinstance(s, slice):
                    start, stop, step = s.indices(dim)
                    new_shape.append(len(range(start, stop, step)))
                elif isinstance(s, int):
                    continue
                else:
                    raise TypeError(f"unsupported slice element {type(s).__name__}")
            else:
                new_shape.append(dim)
        return _SafetensorsSliceView(self._handle, self._key, tuple(new_shape), self.dtype, slices=item)

    def materialize(self) -> torch.Tensor:
        if not self._slices:
            return self._handle.get_tensor(self._key)
        sl = self._handle.get_slice(self._key)
        return sl[self._slices]


class _MaterializedSliceView:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self.shape = tuple(int(d) for d in tensor.shape)
        self.dtype = tensor.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __getitem__(self, item):
        return _MaterializedSliceView(self._tensor[item])

    def materialize(self) -> torch.Tensor:
        return self._tensor


class _SafetensorsSliceSession:
    """Minimal slice-reading session compatible with DirectWeightLoader._copy and flush()."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._handles: list[Any] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._handles.clear()

    def open_shards(self, shard_paths, selected: set[str]) -> dict[str, _SafetensorsSliceView]:
        sources: dict[str, _SafetensorsSliceView] = {}
        for path in shard_paths:
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles.append(handle)
            for key in handle.keys():
                if key in selected:
                    sl = handle.get_slice(key)
                    dtype = _ST_DTYPE_TO_TORCH[sl.get_dtype()]
                    shape = tuple(int(d) for d in sl.get_shape())
                    sources[key] = _SafetensorsSliceView(handle, key, shape, dtype)
        return sources

    def __call__(self, destination: torch.Tensor, source: _SafetensorsSliceView | _MaterializedSliceView) -> bool:
        cpu_tensor = source.materialize()
        destination.copy_(cpu_tensor, non_blocking=False)
        return True

    def flush(self) -> None:
        return None

    def finish(self) -> None:
        return None


class NemoChonkWeightLoader(DirectWeightLoader):
    """Streaming loader for NemoChonk Flash 422B EXL3 and optional Mia BF16+MXFP4 MTP.

    Backbone routed experts stay in native 3-bit EXL3 MUL1 storage partitioned
    by contiguous expert ID across TP ranks (0..255 vs 256..511 at TP=2).
    Backbone dense EXL3 projections unpack to packed MXFP8 (attention, dense
    FFNs, DSA indexer, shared experts) or BF16 (``output`` lm_head and latent
    down/up projections). Optional Mia MTP weights load from
    ``model-mtp.safetensors`` in their native lossless BF16 + packed MXFP4
    representation.
    """

    def __init__(
        self,
        manifest: NemoChonkCheckpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        prefixes: Sequence[str] | None = None,
        include_mtp: bool = True,
        dense_mxfp8: bool = True,
        progress=None,
    ) -> None:
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.config: NemoChonkConfig = manifest.config
        self.shard = shard
        self.config.validate_shard(shard)
        self.include_mtp = bool(include_mtp and manifest.has_mtp)
        self.dense_mxfp8 = bool(dense_mxfp8)
        self._exl3_cache = Exl3DequantCache()

    def _can_use_direct_session(self, shards: set[str]) -> bool:
        if any(Path(shard).is_absolute() or shard.startswith("..") for shard in shards):
            return False
        try:
            from b12x.loader._native import load as load_native

            native = load_native()
            # Probe whether io_uring bounce executor is available on this host.
            exe = native.batch_executor(self.device.index, 1)
            del exe
            return True
        except Exception:
            return False

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("weight loader context is already open")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        selected = self._selected_names()
        shards = {self.manifest.tensors[name].shard for name in selected}
        if self._can_use_direct_session(shards):
            return super().__enter__()

        stack = ExitStack()
        try:
            self._session = stack.enter_context(_SafetensorsSliceSession(self.device))
            shard_paths = [self.manifest.snapshot / shard for shard in sorted(shards)]
            self._sources = self._session.open_shards(shard_paths, selected)
            if self._sources.keys() != selected:
                missing = sorted(selected - self._sources.keys())[:5]
                raise ValueError(f"safetensors slice loader missing expected tensors: {missing}")
            self._stack = stack
            return self
        except BaseException:
            self._sources = {}
            self._session = None
            stack.close()
            raise

    def __exit__(self, *exc) -> None:
        self._exl3_cache.clear()
        super().__exit__(*exc)

    @property
    def quantization(self) -> Mapping[str, Any]:
        return self.manifest.quantization

    def _selected_names(self) -> set[str]:
        selected: set[str] = set()
        for name in self.manifest.tensors:
            if not self.include_mtp and name.startswith("mtp_"):
                continue
            if self.prefixes is not None and not name.startswith(self.prefixes):
                continue
            selected.add(name)
        return selected

    def _has_exl3(self, prefix: str) -> bool:
        return f"{prefix}.trellis" in self._sources

    def _load_bf16_tensor(
        self,
        name: str,
        *,
        extent=None,
        temporary: bool = False,
    ) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        casted = raw if raw.dtype == torch.bfloat16 else raw.to(torch.bfloat16).contiguous()
        if temporary:
            return casted
        out = persistent_copy(casted)
        record_numeric_tensor(out)
        return out

    def _load_fp32_vector(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        vec = raw.float().contiguous()
        if temporary:
            return vec
        out = persistent_copy(vec)
        record_numeric_tensor(out)
        return out

    def load_float_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Load BF16/FP16 ``.weight`` slices and stack along rows into BF16."""
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("linear group requires matching prefixes and row_ranges")
        slices = []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            if source.ndim != 2 or source.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError(
                    f"{prefix}.weight: expected 2D float matrix, got {source.dtype} {tuple(source.shape)}"
                )
            r0, r1 = _aligned_range(row_range, source.shape[0], 1)
            c0, c1 = _aligned_range(column_range, source.shape[1], 1)
            slices.append((source[r0:r1, c0:c1], source.dtype))
        cols = slices[0][0].shape[1]
        if any(s.shape[1] != cols for s, _ in slices):
            raise ValueError("Fused linear group projections must share input width")
        total_rows = sum(s.shape[0] for s, _ in slices)
        alloc = torch.empty if temporary else persistent_empty
        out = alloc((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        offset = 0
        for s, src_dtype in slices:
            stop = offset + s.shape[0]
            if src_dtype == torch.bfloat16:
                self._copy(out[offset:stop], s)
            else:
                stage = torch.empty(s.shape, dtype=src_dtype, device=self.device)
                self._copy(stage, s, numeric=False)
                self._session.flush()
                out[offset:stop].copy_(stage.to(torch.bfloat16))
                del stage
            offset = stop
        self._session.flush()
        if not temporary:
            record_numeric_tensor(out)
        return out

    def load_float_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        return self.load_float_linear_group(
            (prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary
        )

    def load_exl3_bf16_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Dequantize an EXL3 MUL1 linear slice to BF16 (or load raw float if unquantized)."""
        if not self._has_exl3(prefix):
            return self.load_float_linear(prefix, rows=rows, columns=columns, temporary=temporary)
        return dequantize_mul1_source_slice(
            self,
            prefix,
            rows=rows,
            columns=columns,
            out_dtype=torch.bfloat16,
            temporary=temporary,
        )

    def load_exl3_bf16_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Dequantize and stack EXL3 MUL1 linear slices along rows into one BF16 matrix."""
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        parts = [
            self.load_exl3_bf16_linear(p, rows=rr, columns=column_range, temporary=True)
            for p, rr in zip(prefixes, ranges, strict=True)
        ]
        total_rows = sum(int(p.shape[0]) for p in parts)
        cols = int(parts[0].shape[1])
        alloc = torch.empty if temporary else persistent_empty
        out = alloc((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        offset = 0
        for part in parts:
            stop = offset + int(part.shape[0])
            out[offset:stop].copy_(part)
            offset = stop
            del part
        if not temporary:
            record_numeric_tensor(out)
        return out

    def load_exl3_mxfp8_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        """Dequantize EXL3 MUL1 slices and pack into one b12x ``MXFP8LinearWeight``."""
        if not self.dense_mxfp8 or not all(self._has_exl3(p) for p in prefixes):
            return self.load_exl3_bf16_linear_group(
                prefixes, row_ranges=row_ranges, column_range=column_range, temporary=temporary
            )
        from b12x.gemm.blockscaled import pack_weight

        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        val_parts: list[torch.Tensor] = []
        scale_parts: list[torch.Tensor] = []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            vals, sc, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                self,
                prefix,
                rows=row_range,
                columns=column_range,
                temporary=True,
            )
            val_parts.append(vals)
            scale_parts.append(sc)
        total_rows = sum(int(v.shape[0]) for v in val_parts)
        cols = int(val_parts[0].shape[1])
        alloc = None if temporary else persistent_empty
        make = torch.empty if alloc is None else alloc
        qweight = make((total_rows, cols), dtype=torch.float8_e4m3fn, device=self.device)
        e8m0 = make((total_rows, cols // 32), dtype=torch.uint8, device=self.device)
        offset = 0
        for vp, sp in zip(val_parts, scale_parts, strict=True):
            stop = offset + int(vp.shape[0])
            qweight[offset:stop].copy_(vp)
            e8m0[offset:stop].copy_(sp)
            offset = stop
            del vp, sp
        packed = pack_weight(
            qweight,
            e8m0,
            recipe="mxfp8",
            allocate=alloc,
            retain_scale_rows=True,
        )
        if not temporary:
            for plane in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
                if plane is not None:
                    record_numeric_tensor(plane)
        return packed

    def load_exl3_mxfp8_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        return self.load_exl3_mxfp8_linear_group(
            (prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary
        )

    def load_wide_residual(
        self,
        prefix: str,
        branch: Literal["attention", "ffn"],
        *,
        temporary: bool = False,
    ) -> WideResidualWeights:
        conn = f"{prefix}.{branch}_connection"
        return WideResidualWeights(
            read_logit=self._load_fp32_vector(f"{conn}.reader.read_logit", temporary=temporary),
            write_logit=self._load_fp32_vector(f"{conn}.writer.write_logit", temporary=temporary),
            retention_logit=self._load_fp32_vector(
                f"{conn}.writer.discount.retention_logit", temporary=temporary
            ),
        )

    def load_embeddings(self, *, temporary: bool = False) -> torch.Tensor:
        return self._load_bf16_tensor("tok_embeddings.weight", temporary=temporary)

    def load_readout(self, *, temporary: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        read_logit = self._load_fp32_vector("wide_residual_readout.read_logit", temporary=temporary)
        norm = self._load_bf16_tensor("norm.weight", temporary=temporary)
        return read_logit, norm

    def load_lm_head(self, *, temporary: bool = False) -> torch.Tensor:
        rows = self.shard.partition(self.config.vocab_size)
        return self.load_exl3_bf16_linear("output", rows=rows, temporary=temporary)

    def load_gdp(
        self,
        prefix: str,
        *,
        temporary: bool = False,
    ) -> GDPWeights:
        """Load head-sharded weights for one EXL3 Gated DeltaProduct layer."""
        gdp = self.config.gdp
        attn = f"{prefix}.attention"
        head_range = self.shard.partition(gdp.n_v_heads)
        local_heads = head_range[1] - head_range[0]

        q_range = self.shard.partition(gdp.q_dim, alignment=gdp.qk_head_dim)
        k_range = self.shard.partition(gdp.k_dim, alignment=gdp.num_householder * gdp.qk_head_dim)
        v_range = self.shard.partition(gdp.v_dim, alignment=gdp.num_householder * gdp.v_head_dim)
        o_range = self.shard.partition(gdp.output_dim, alignment=gdp.v_head_dim)
        beta_range = self.shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

        wqkv_gate = self.load_exl3_mxfp8_linear_group(
            (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
            row_ranges=(q_range, k_range, v_range, o_range),
            temporary=temporary,
        )
        w_decay_beta = self.load_float_linear_group(
            (f"{attn}.w_decay", f"{attn}.w_beta"),
            row_ranges=(head_range, beta_range),
            temporary=temporary,
        )
        wo = self.load_exl3_mxfp8_linear(f"{attn}.wo", columns=o_range, temporary=temporary)
        conv1d = self.load_float_linear_group(
            (f"{attn}.q_conv1d", f"{attn}.k_conv1d", f"{attn}.v_conv1d"),
            row_ranges=(q_range, k_range, v_range),
            temporary=temporary,
        )
        a_log = self._load_fp32_vector(f"{attn}.decay.A_log", extent=slice(*head_range), temporary=temporary)
        dt_bias = self._load_fp32_vector(f"{attn}.decay.dt_bias", extent=slice(*head_range), temporary=temporary)
        o_norm = self._load_bf16_tensor(f"{attn}.o_norm.weight", extent=slice(*o_range), temporary=temporary)
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=q_range[1] - q_range[0],
            k_dim=k_range[1] - k_range[0],
            v_dim=v_range[1] - v_range[0],
            output_dim=o_range[1] - o_range[0],
            local_heads=local_heads,
        )

    def load_dsa_indexer(
        self,
        prefix: str,
        *,
        dsa: DSAConfig,
        is_mtp: bool = False,
        temporary: bool = False,
    ) -> DSAIndexerWeights:
        """Load replicated DSA lightning indexer weights."""
        idx = f"{prefix}.attention.indexer"
        q_norm_w = self._load_bf16_tensor(f"{idx}.q_input_norm.weight", temporary=temporary)
        q_norm_b = self._load_bf16_tensor(f"{idx}.q_input_norm.bias", temporary=temporary)
        k_norm_w = self._load_bf16_tensor(f"{idx}.k_norm.weight", temporary=temporary)
        k_norm_b = self._load_bf16_tensor(f"{idx}.k_norm.bias", temporary=temporary)
        wq_b = (
            self.load_float_linear(f"{idx}.wq_b", temporary=temporary)
            if is_mtp
            else self.load_exl3_mxfp8_linear(f"{idx}.wq_b", temporary=temporary)
        )
        wk_weights_proj = self.load_float_linear_group(
            (f"{idx}.wk", f"{idx}.weights_proj"), temporary=temporary
        )
        return DSAIndexerWeights(
            q_input_norm_weight=q_norm_w,
            q_input_norm_bias=q_norm_b,
            wq_b=wq_b,
            wk_weights_proj=wk_weights_proj,
            k_norm_weight=k_norm_w,
            k_norm_bias=k_norm_b,
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )

    def load_sparse_mqa(
        self,
        prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
        is_mtp: bool = False,
        temporary: bool = False,
    ) -> SparseMQAWeights:
        """Load Sparse MQA weights (Q/O head-sharded; single KV head and DSA replicated)."""
        attn = f"{prefix}.attention"
        head_dim = self.config.head_dim
        q_range = self.shard.partition(self.config.n_heads * head_dim, alignment=head_dim)
        kv_size = self.config.n_kv_heads * head_dim
        kv_range = (0, kv_size)
        if is_mtp:
            qkv_proj: MXFP8LinearWeight | torch.Tensor = self.load_float_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"),
                row_ranges=(q_range, kv_range, kv_range),
                temporary=temporary,
            )
            wo: MXFP8LinearWeight | torch.Tensor = self.load_float_linear(
                f"{attn}.wo", columns=q_range, temporary=temporary
            )
        else:
            qkv_proj = self.load_exl3_mxfp8_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"),
                row_ranges=(q_range, kv_range, kv_range),
                temporary=temporary,
            )
            wo = self.load_exl3_mxfp8_linear(f"{attn}.wo", columns=q_range, temporary=temporary)
        indexer = (
            self.load_dsa_indexer(prefix, dsa=dsa, is_mtp=is_mtp, temporary=temporary)
            if has_indexer
            else None
        )
        q_size = q_range[1] - q_range[0]
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=q_size // head_dim,
        )

    def load_dense_ffn(
        self,
        prefix: str,
        *,
        subpath: str = "ffn.ffn",
        intermediate_size: int | None = None,
        is_mtp: bool = False,
        temporary: bool = False,
    ) -> UngatedMLPWeights:
        """Load rank-local weights for a dense FFN or shared expert."""
        inter = self.config.hidden_dim if intermediate_size is None else intermediate_size
        inter_range = self.shard.partition(inter, alignment=128 if not is_mtp else 32)
        base = f"{prefix}.{subpath}"
        if is_mtp:
            w1: MXFP8LinearWeight | torch.Tensor = self.load_float_linear(
                f"{base}.w1", rows=inter_range, temporary=temporary
            )
            w2: MXFP8LinearWeight | torch.Tensor = self.load_float_linear(
                f"{base}.w2", columns=inter_range, temporary=temporary
            )
        else:
            w1 = self.load_exl3_mxfp8_linear(f"{base}.w1", rows=inter_range, temporary=temporary)
            w2 = self.load_exl3_mxfp8_linear(f"{base}.w2", columns=inter_range, temporary=temporary)
        return UngatedMLPWeights(w1=w1, w2=w2)

    def load_exl3_routed_experts(
        self,
        prefix: str,
        *,
        expert_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> Exl3RoutedExpertsWeights:
        """Load contiguous rank-owned native EXL3 MUL1 routed experts without dequantization."""
        self._require_open()
        moe_cfg = self.config.moe
        first, last = (
            expert_partition(self.shard.rank, self.shard.world_size, moe_cfg.num_experts)
            if expert_range is None
            else expert_range
        )
        count = last - first
        if count <= 0:
            raise ValueError(f"{prefix}: empty expert_range {(first, last)}")
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim
        latent_tiles = latent // 16
        inter_tiles = inter // 16

        first_t = self._sources[f"{prefix}.experts.{first}.w1.trellis"]
        if first_t.dtype != torch.int16 or len(first_t.shape) != 3:
            raise ValueError(
                f"{prefix}.experts.{first}.w1.trellis: expected 3D int16, got {first_t.dtype} {tuple(first_t.shape)}"
            )
        tile_i16 = int(first_t.shape[2])
        if tile_i16 <= 0 or tile_i16 % 8 != 0:
            raise ValueError(f"{prefix}: invalid EXL3 tile width {tile_i16}")
        bits = (tile_i16 // 8) / 2.0

        alloc = torch.empty if temporary else persistent_empty
        w1_trellis = alloc((count, latent_tiles, inter_tiles, tile_i16), dtype=torch.int16, device=self.device)
        w1_suh = alloc((count, latent), dtype=torch.float16, device=self.device)
        w1_svh = alloc((count, inter), dtype=torch.float16, device=self.device)
        w2_trellis = alloc((count, inter_tiles, latent_tiles, tile_i16), dtype=torch.int16, device=self.device)
        w2_suh = alloc((count, inter), dtype=torch.float16, device=self.device)
        w2_svh = alloc((count, latent), dtype=torch.float16, device=self.device)

        batch_size = 32
        for start in range(0, count, batch_size):
            n = min(batch_size, count - start)
            sent_buf = torch.empty((n, 2), dtype=torch.int32, device=self.device)
            for off in range(n):
                local_idx = start + off
                eid = first + local_idx
                ep = f"{prefix}.experts.{eid}"
                self._copy(w1_trellis[local_idx], self._sources[f"{ep}.w1.trellis"], numeric=False)
                self._copy(w1_suh[local_idx], self._sources[f"{ep}.w1.suh"], numeric=False)
                self._copy(w1_svh[local_idx], self._sources[f"{ep}.w1.svh"], numeric=False)
                self._copy(w2_trellis[local_idx], self._sources[f"{ep}.w2.trellis"], numeric=False)
                self._copy(w2_suh[local_idx], self._sources[f"{ep}.w2.suh"], numeric=False)
                self._copy(w2_svh[local_idx], self._sources[f"{ep}.w2.svh"], numeric=False)
                self._copy(sent_buf[off, 0], self._sources[f"{ep}.w1.mul1"], numeric=False)
                self._copy(sent_buf[off, 1], self._sources[f"{ep}.w2.mul1"], numeric=False)
            self._session.flush()
            masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
            if not bool(torch.all(masked == EXL3_MUL1_SENTINEL).item()):
                bad = torch.nonzero(masked != EXL3_MUL1_SENTINEL, as_tuple=False)[0]
                bad_off, bad_p = int(bad[0].item()), int(bad[1].item())
                raise ValueError(
                    f"{prefix}.experts.{first + start + bad_off}.w{bad_p + 1}.mul1: "
                    f"expected MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}"
                )
            del sent_buf

        experts = Exl3RoutedExpertsWeights(
            w1_trellis=w1_trellis,
            w1_suh=w1_suh,
            w1_svh=w1_svh,
            w2_trellis=w2_trellis,
            w2_suh=w2_suh,
            w2_svh=w2_svh,
            first_expert=first,
            num_global_experts=moe_cfg.num_experts,
            bits=bits,
            hidden_size=latent,
            intermediate_size=inter,
        )
        if not temporary:
            experts.record_numeric()
        return experts

    def load_mtp_mxfp4_experts(
        self,
        prefix: str,
        *,
        prepare_b12x: bool = True,
        temporary: bool = False,
    ) -> PreparedExperts | RoutedMXFP4Weights:
        """Load Mia lossless packed MXFP4 MTP routed experts sharded along ``expert_hidden_dim / tp``."""
        self._require_open()
        moe_cfg = self.config.moe
        count = moe_cfg.num_experts
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim
        first, last = self.shard.partition(inter, alignment=128)
        local = last - first

        alloc = torch.empty if temporary else persistent_empty
        w1 = alloc((count, local, latent // 2), dtype=torch.uint8, device=self.device)
        s1 = alloc((count, local, latent // 32), dtype=torch.uint8, device=self.device)
        w2 = alloc((count, latent, local // 2), dtype=torch.uint8, device=self.device)
        s2 = alloc((count, latent, local // 32), dtype=torch.uint8, device=self.device)

        flush_stride = 64
        for idx in range(count):
            ep = f"{prefix}.experts.{idx}"
            w1_src = self._sources[f"{ep}.w1.weight"]
            s1_src = self._sources[f"{ep}.w1.weight_scale"]
            w2_src = self._sources[f"{ep}.w2.weight"]
            s2_src = self._sources[f"{ep}.w2.weight_scale"]
            if (
                w1_src.dtype != torch.uint8 or tuple(w1_src.shape) != (inter, latent // 2)
                or s1_src.dtype != torch.uint8 or tuple(s1_src.shape) != (inter, latent // 32)
                or w2_src.dtype != torch.uint8 or tuple(w2_src.shape) != (latent, inter // 2)
                or s2_src.dtype != torch.uint8 or tuple(s2_src.shape) != (latent, inter // 32)
            ):
                raise ValueError(f"{ep}: unexpected Mia MTP MXFP4 expert geometry or dtype")
            self._copy(w1[idx], w1_src[first:last], numeric=not prepare_b12x)
            self._copy(s1[idx], s1_src[first:last], numeric=not prepare_b12x)
            self._copy(w2[idx], w2_src[:, first // 2 : last // 2], numeric=not prepare_b12x)
            self._copy(s2[idx], s2_src[:, first // 32 : last // 32], numeric=not prepare_b12x)
            if (idx + 1) % flush_stride == 0:
                self._session.flush()
        self._session.flush()

        if not prepare_b12x:
            return RoutedMXFP4Weights(w1_weight=w1, w1_scale=s1, w2_weight=w2, w2_scale=s2)

        from b12x.moe import fused_moe as moe

        clamp_scale = self.config.squared_relu_tanh_clamp_scale
        activation = moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        )
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=activation,
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=latent, intermediate_size=local),
        )
        ones_cpu = torch.ones((count,), dtype=torch.float32, device=self.device)
        ones = ones_cpu if temporary else persistent_copy(ones_cpu)
        record_numeric_tensor(ones)
        packed = moe.PackedWeights(
            w13=w1,
            w2=w2,
            w13_block_scales=s1,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones,
        )
        return prepare_experts_weights(
            plan=plan,
            weights=packed,
            allocate=None if temporary else persistent_empty,
        )

    def load_latent_moe(
        self,
        prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        temporary: bool = False,
    ) -> LatentMoEWeights:
        """Load one backbone EXL3 shortcut latent MoE layer."""
        shortcut_read_logit = (
            self._load_fp32_vector(f"{prefix}.shortcut_moe_reader.read_logit", temporary=temporary)
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self._load_bf16_tensor(f"{prefix}.shortcut_moe_pre_norm.weight", temporary=temporary)
            if with_shortcut
            else None
        )
        gate = self.load_float_linear(f"{prefix}.gate", temporary=temporary)
        router_biases = (
            self.load_tensor(f"{prefix}.router_biases", temporary=temporary)
            if self.config.moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_exl3_bf16_linear(f"{prefix}.routed_expert_down_proj", temporary=temporary)
        latent_norm = self._load_bf16_tensor(f"{prefix}.routed_expert_norm.weight", temporary=temporary)
        up_proj = self.load_exl3_bf16_linear(f"{prefix}.routed_expert_up_proj", temporary=temporary)
        shared = self.load_dense_ffn(
            prefix,
            subpath="shared_experts",
            intermediate_size=self.config.moe.shared_intermediate_dim,
            is_mtp=False,
            temporary=temporary,
        )
        experts = self.load_exl3_routed_experts(prefix, temporary=temporary)
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,  # type: ignore[arg-type]
            shared_experts=shared,
        )

    def load_block(
        self,
        block_idx: int,
        *,
        temporary: bool = False,
    ) -> BlockWeights:
        """Load one complete fused NemoChonk decoder block."""
        spec = self.config.blocks[block_idx]
        mp = spec.mixer_prefix
        attention_norm = self._load_bf16_tensor(f"{mp}.attention_norm.weight", temporary=temporary)
        attention_conn = self.load_wide_residual(mp, "attention", temporary=temporary)
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self.load_gdp(mp, temporary=temporary)
        else:
            mixer = self.load_sparse_mqa(
                mp, has_indexer=spec.has_indexer, dsa=self.config.dsa, is_mtp=False, temporary=temporary
            )

        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            fp = spec.ffn_prefix
            assert fp is not None
            ffn_norm = self._load_bf16_tensor(f"{fp}.ffn_norm.weight", temporary=temporary)
            ffn_conn = self.load_wide_residual(fp, "ffn", temporary=temporary)
            if spec.is_dense_ffn:
                ffn = self.load_dense_ffn(fp, subpath="ffn.ffn", is_mtp=False, temporary=temporary)
            else:
                ffn = self.load_latent_moe(
                    fp,
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                    temporary=temporary,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_mtp(
        self,
        layer_idx: int = 0,
        *,
        prepare_b12x: bool = True,
        draft_head: object | None = None,
        temporary: bool = False,
    ) -> MTPWeights:
        """Load the 1-layer Mia lossless BF16+MXFP4 MTP drafter."""
        if self.config.mtp is None:
            raise ValueError("NemoChonk config does not declare an MTP drafter")
        mtp = self.config.mtp
        if not 0 <= layer_idx < mtp.n_layers:
            raise ValueError(f"MTP layer_idx {layer_idx} out of range [0, {mtp.n_layers})")
        norm_e = (
            self._load_bf16_tensor("mtp_norm_e.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        norm_h = (
            self._load_bf16_tensor("mtp_norm_h.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        col_range = self.shard.partition(2 * self.config.dim, alignment=32)
        linear = self.load_float_linear("mtp_linear", columns=col_range, temporary=temporary)
        norm = self._load_bf16_tensor("mtp_norm.weight", temporary=temporary)

        lp = f"mtp_layers.{layer_idx}"
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
        attention_norm = self._load_bf16_tensor(f"{lp}.attention_norm.weight", temporary=temporary)
        attention = self.load_sparse_mqa(lp, has_indexer=True, dsa=mtp_dsa, is_mtp=True, temporary=temporary)
        ffn_norm = self._load_bf16_tensor(f"{lp}.ffn_norm.weight", temporary=temporary)
        if mtp.is_moe:
            shortcut_norm = (
                self._load_bf16_tensor(f"{lp}.shortcut_moe_pre_norm.weight", temporary=temporary)
                if mtp.shortcut_moe
                else None
            )
            gate = self.load_float_linear(f"{lp}.gate", temporary=temporary)
            router_biases = (
                self.load_tensor(f"{lp}.router_biases", temporary=temporary)
                if self.config.moe.use_load_balancing_bias
                else None
            )
            down_proj = self.load_float_linear(f"{lp}.routed_expert_down_proj", temporary=temporary)
            latent_norm = self._load_bf16_tensor(f"{lp}.routed_expert_norm.weight", temporary=temporary)
            up_proj = self.load_float_linear(f"{lp}.routed_expert_up_proj", temporary=temporary)
            shared = self.load_dense_ffn(
                lp,
                subpath="shared_experts",
                intermediate_size=self.config.moe.shared_intermediate_dim,
                is_mtp=True,
                temporary=temporary,
            )
            experts = self.load_mtp_mxfp4_experts(lp, prepare_b12x=prepare_b12x, temporary=temporary)
            ffn: LatentMoEWeights | UngatedMLPWeights = LatentMoEWeights(
                shortcut_read_logit=None,
                shortcut_norm=shortcut_norm,
                gate=gate,
                router_biases=router_biases,
                routed_expert_down_proj=down_proj,
                routed_expert_norm=latent_norm,
                routed_expert_up_proj=up_proj,
                experts=experts,
                shared_experts=shared,
            )
        else:
            ffn = self.load_dense_ffn(lp, subpath="ffn.ffn", is_mtp=True, temporary=temporary)
        return MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=norm,
            attention_norm=attention_norm,
            attention=attention,
            ffn_norm=ffn_norm,
            ffn=ffn,
            draft_head=draft_head,
        )


def load_nemochonk_weights(
    manifest: NemoChonkCheckpoint,
    device: torch.device | str,
    *,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    include_mtp: bool = True,
    dense_mxfp8: bool = True,
    prepare_b12x_mtp: bool = True,
    draft_head_quantization: str | None = None,
    progress=None,
) -> Mistral5Weights:
    """Load complete rank-local NemoChonk EXL3 backbone and optional Mia MTP weights."""
    if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
        raise ValueError(
            f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {draft_head_quantization!r}"
        )
    load_mtp = bool(include_mtp and manifest.has_mtp and manifest.config.mtp is not None)
    if draft_head_quantization is not None and not load_mtp:
        raise ValueError("draft_head_quantization requires include_mtp=True and an MTP-enabled checkpoint")
    before = allocated_tensor_bytes(device)
    with NemoChonkWeightLoader(
        manifest,
        device,
        shard=shard,
        include_mtp=load_mtp,
        dense_mxfp8=dense_mxfp8,
        progress=progress,
    ) as loader:
        embedding = loader.load_embeddings()
        readout_logit, norm = loader.load_readout()
        lm_head = loader.load_lm_head()
        blocks = tuple(loader.load_block(block.block_idx) for block in manifest.config.blocks)
        mtp = (
            loader.load_mtp(
                0,
                prepare_b12x=prepare_b12x_mtp,
                draft_head=_quantize_draft_head(lm_head, draft_head_quantization),
            )
            if load_mtp
            else None
        )
    return Mistral5Weights(
        config=manifest.config,
        shard=shard,
        embedding=embedding,
        readout_logit=readout_logit,
        norm=norm,
        lm_head=lm_head,
        blocks=blocks,
        mtp=mtp,
        allocated_bytes=allocated_tensor_bytes(device) - before,
    )


__all__ = [
    "NemoChonkWeightLoader",
    "load_nemochonk_weights",
    "planned_nemochonk_shard_shapes",
]
