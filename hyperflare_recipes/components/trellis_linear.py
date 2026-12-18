# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared native EXL3 (Trellis) dense linear projections via b12x W4A16 CuTeDSL kernels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import numbers
import weakref

import torch
from b12x.gemm import trellis_linear as _b12x_trellis
from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements
from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
from b12x.preparation import Plan, PreparedCall, plan_from_handle, require_prepared

from ignition.preparation.persistent import (
    active_core_storage,
    persistent_copy,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_MCG_SENTINEL = 0xCBAC1FED
EXL3_NATIVE_CODEBOOKS: tuple[str, ...] = ("mul1", "mcg")
EXL3_DENSE_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_MCG_BITS: tuple[int, ...] = (2, 3, 4, 5, 6)
_INV_SQRT_128 = 1.0 / math.sqrt(EXL3_HADAMARD_BLOCK_SIZE)
_SUPPORTED_BLOCK_ROWS = (8, 16, 32, 48, 64)

_SESSION_C_TMPS: weakref.WeakKeyDictionary[object, dict[int, torch.Tensor]] = (
    weakref.WeakKeyDictionary()
)
_SESSION_HADAMARD: weakref.WeakKeyDictionary[object, dict[int, Hadamard128Transform]] = (
    weakref.WeakKeyDictionary()
)


def normalize_exl3_codebook(codebook: object) -> str:
    """Validate and normalize a supported native dense EXL3 codebook name."""
    if not isinstance(codebook, str):
        raise ValueError(
            f"unsupported EXL3 codebook {codebook!r}; expected one of {EXL3_NATIVE_CODEBOOKS}"
        )
    normalized = codebook.strip().lower()
    if normalized not in EXL3_NATIVE_CODEBOOKS:
        raise ValueError(
            f"unsupported EXL3 codebook {codebook!r}; expected one of {EXL3_NATIVE_CODEBOOKS}"
        )
    return normalized


def normalize_exl3_bits(
    bits: object, *, codebook: str = "mul1"
) -> int | float:
    """Validate and canonicalize an EXL3 bitrate for a native dense codebook."""
    cb = normalize_exl3_codebook(codebook)
    allowed: tuple[int | float, ...] = EXL3_DENSE_BITS if cb == "mul1" else EXL3_MCG_BITS
    if isinstance(bits, bool):
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, numbers.Real):
        value = float(bits)
        if not math.isfinite(value):
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        doubled = value * 2.0
        if not doubled.is_integer():
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(doubled)
        if value != half / 2.0:
            raise ValueError(
                f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
            )
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"unsupported EXL3 {cb} bitrate {bits!r}; expected one of {allowed}"
        )
    return canonical


def exl3_half_bits(bits: int | float, *, codebook: str = "mul1") -> int:
    """Return ``2 * bits`` as an exact integer (e.g. ``3.5 -> 7``, ``4 -> 8``)."""
    canonical = normalize_exl3_bits(bits, codebook=codebook)
    return canonical * 2 if type(canonical) is int else int(canonical * 2)


def exl3_tile_i16(bits: int | float, *, codebook: str = "mul1") -> int:
    """Return the int16 width of one 16x16 EXL3 trellis tile (``8 * half_bits``)."""
    return 8 * exl3_half_bits(bits, codebook=codebook)


def exl3_bits_from_tile_i16(
    tile_i16: int, *, codebook: str = "mul1", name: str = "EXL3 trellis"
) -> int | float:
    """Decode and validate canonical EXL3 bitrate from a tile's int16 width."""
    cb = normalize_exl3_codebook(codebook)
    if isinstance(tile_i16, bool) or not isinstance(tile_i16, int) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(
            f"{name}: invalid EXL3 tile width {tile_i16}; expected a positive multiple of 8"
        )
    half_bits = tile_i16 // 8
    raw: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    return normalize_exl3_bits(raw, codebook=cb)


def validate_exl3_sentinel(
    value: torch.Tensor | int,
    *,
    codebook: str = "mul1",
    name: str = "EXL3 linear",
) -> str:
    """Validate an EXL3 codebook sentinel tensor (``mul1`` or ``mcg``) and return its codebook."""
    cb = normalize_exl3_codebook(codebook)
    expected = EXL3_MUL1_SENTINEL if cb == "mul1" else EXL3_MCG_SENTINEL
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}.{cb}: expected scalar sentinel tensor, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise ValueError(
                f"{name}.{cb}: expected integer sentinel tensor, got {value.dtype}"
            )
        raw = int(value.reshape(()).item()) & 0xFFFFFFFF
    elif isinstance(value, numbers.Integral) and not isinstance(value, bool):
        raw = int(value) & 0xFFFFFFFF
    else:
        raise TypeError(
            f"{name}.{cb}: expected integer or scalar sentinel tensor, got {type(value).__name__}"
        )
    if raw != expected:
        raise ValueError(
            f"{name}.{cb}: unexpected sentinel 0x{raw:08X}; expected 0x{expected:08X}"
        )
    return cb


def detect_exl3_codebook(sources: Mapping[str, object], prefix: str) -> str | None:
    """Identify the EXL3 codebook marker present for ``prefix`` in checkpoint sources."""
    has_mul1 = f"{prefix}.mul1" in sources
    has_mcg = f"{prefix}.mcg" in sources
    if has_mul1 and has_mcg:
        raise ValueError(f"{prefix}: ambiguous EXL3 markers (both .mul1 and .mcg present)")
    if has_mul1:
        return "mul1"
    if has_mcg:
        return "mcg"
    return None


def is_exl3_linear_prefix(sources: Mapping[str, object], prefix: str) -> bool:
    """Return True when ``prefix`` has native EXL3 dense tensors (trellis, suh, svh)."""
    return (
        f"{prefix}.trellis" in sources
        and f"{prefix}.suh" in sources
        and f"{prefix}.svh" in sources
    )


def exl3_linear_dims(
    trellis_shape: tuple[int, ...],
    suh_shape: tuple[int, ...],
    svh_shape: tuple[int, ...],
    *,
    codebook: str = "mul1",
    name: str = "EXL3 linear",
) -> tuple[int, int, int | float]:
    """Validate EXL3 dense tensor shapes and return ``(out_features, in_features, bits)``."""
    if len(trellis_shape) != 3:
        raise ValueError(
            f"{name}: expected 3D trellis [K/16, N/16, 8*half_bits], got shape {trellis_shape}"
        )
    k_tiles, n_tiles, tile_i16 = (int(v) for v in trellis_shape)
    bits = exl3_bits_from_tile_i16(tile_i16, codebook=codebook, name=name)
    in_features = k_tiles * 16
    out_features = n_tiles * 16
    if (
        in_features <= 0
        or out_features <= 0
        or in_features % EXL3_HADAMARD_BLOCK_SIZE != 0
        or out_features % EXL3_HADAMARD_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"{name}: EXL3 dense linear requires positive 128-aligned K and N, "
            f"got K={in_features}, N={out_features}"
        )
    if tuple(suh_shape) != (in_features,):
        raise ValueError(
            f"{name}: suh shape {suh_shape} disagrees with K={in_features}"
        )
    if tuple(svh_shape) != (out_features,):
        raise ValueError(
            f"{name}: svh shape {svh_shape} disagrees with N={out_features}"
        )
    return out_features, in_features, bits


def hadamard_128_sign_matrix(
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.float16,
    persistent: bool = False,
) -> torch.Tensor:
    """Build the unscaled ``+-1`` symmetric Sylvester Hadamard matrix of order 128."""
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    dev = torch.device(device)
    mat = h.to(device=dev, dtype=dtype).contiguous()
    if persistent and dev.type == "cuda":
        mat = persistent_copy(mat)
        record_numeric_tensor(mat)
    return mat


class Hadamard128Transform:
    """Zero-allocation 128-point orthonormal Hadamard transform matching ``exllamav3_ext.had_r_128``.

    Stores exact ``+-1`` FP16 Sylvester Hadamard entries and applies ``scale / sqrt(128)``
    through cuBLAS FP32 epilogue scaling (``torch.addmm``) on CUDA, or FP32 matmul on CPU,
    so CUDA graph capture requires neither ``exllamav3_ext`` nor per-call allocations.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        scratch: torch.Tensor | None = None,
        persistent: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.h128_fp16 = hadamard_128_sign_matrix(
            self.device,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            persistent=persistent,
        )
        self.scratch = scratch

    def bind_scratch(self, scratch: torch.Tensor | None) -> None:
        """Bind or clear a caller-owned contiguous FP16 scratch buffer for pre-scaled transforms."""
        if scratch is not None:
            if scratch.device != self.device or scratch.dtype != torch.float16 or not scratch.is_contiguous():
                raise ValueError(
                    "Hadamard128Transform scratch must be a contiguous FP16 tensor on the transform device"
                )
        self.scratch = scratch

    def __call__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        pre_scale: torch.Tensor | None = None,
        post_scale: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        if src.ndim != 2 or dst.shape != src.shape or src.shape[1] % EXL3_HADAMARD_BLOCK_SIZE != 0:
            raise ValueError(
                f"had_r_128 requires matching 2D [M, D] tensors with D % 128 == 0, "
                f"got src={tuple(src.shape)} dst={tuple(dst.shape)}"
            )
        if src.device != self.device or dst.device != self.device:
            raise ValueError(
                f"had_r_128 tensors must live on {self.device}, got src={src.device} dst={dst.device}"
            )
        m, d = int(src.shape[0]), int(src.shape[1])
        alpha = float(scale) * _INV_SQRT_128

        if self.device.type != "cuda":
            x = src.float()
            if pre_scale is not None:
                x = x * pre_scale.float()
            y = (x.reshape(-1, EXL3_HADAMARD_BLOCK_SIZE) @ self.h128_fp16.float()).mul(alpha).reshape(m, d)
            if post_scale is not None:
                y = y * post_scale.float()
            dst.copy_(y.to(dst.dtype))
            return

        if src.dtype != torch.float16 or dst.dtype != torch.float16:
            raise TypeError(
                f"CUDA had_r_128 expects FP16 src and dst, got {src.dtype} and {dst.dtype}"
            )
        if pre_scale is not None:
            needed = m * d
            if self.scratch is not None and self.scratch.numel() >= needed:
                scaled = self.scratch.view(-1)[:needed].view(m, d)
            else:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Hadamard128Transform pre-scale scratch is not initialized for CUDA graph capture"
                    )
                scaled = torch.empty((m, d), dtype=torch.float16, device=self.device)
            torch.mul(src, pre_scale, out=scaled)
            lhs = scaled.view(-1, EXL3_HADAMARD_BLOCK_SIZE)
        else:
            lhs = src.view(-1, EXL3_HADAMARD_BLOCK_SIZE)

        dst_blocks = dst.view(-1, EXL3_HADAMARD_BLOCK_SIZE)
        torch.addmm(dst_blocks, lhs, self.h128_fp16, beta=0.0, alpha=alpha, out=dst_blocks)
        if post_scale is not None:
            dst.mul_(post_scale)

    had_r_128 = __call__


def prepare_trellis_dense_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    mcg: torch.Tensor | None = None,
    mul1: torch.Tensor | None = None,
    codebook: str | None = None,
    params_dtype: torch.dtype = torch.float16,
) -> PreparedTrellis256DenseWeight:
    """Wrap one native EXL3 dense weight in ``PreparedTrellis256DenseWeight`` with strict pool scoping.

    Immutable metadata tensors (``dummy_scale``, ``global_scale``) are allocated in
    persistent storage and the mutable split-K ``workspace`` is moved into
    ``CoreStorage.retained_storage()`` when a strict transient scope is active.
    """
    from hyperflare_recipes.components.weights import retained_storage_context

    device = trellis.device
    dummy_scale = persistent_zeros((4,), dtype=torch.uint8, device=device)
    prepared = _b12x_trellis.prepare_weight(
        trellis,
        suh,
        svh,
        mcg=mcg,
        mul1=mul1,
        codebook=codebook,
        params_dtype=params_dtype,
        dummy_scale=dummy_scale,
    )
    if active_core_storage() is not None and device.type == "cuda":
        global_scale = persistent_copy(prepared.global_scale)
        with retained_storage_context():
            workspace = torch.empty_like(prepared.workspace)
            workspace.copy_(prepared.workspace)
        prepared = replace(prepared, global_scale=global_scale, workspace=workspace)
    for tensor in (
        prepared.trellis,
        prepared.suh,
        prepared.svh,
        prepared.scale,
        prepared.global_scale,
        prepared.mcg,
        prepared.mul1,
    ):
        if tensor is not None:
            record_numeric_tensor(tensor)
    return prepared


def trellis_c_tmp_elements(
    max_rows: int,
    out_features: int,
    *,
    sms: int = 256,
) -> int:
    """Return the float32 element count covering every legal b12x trellis_linear block-row tile."""
    return max(
        packed_gemm_scratch_elements(
            size_n=int(out_features),
            route_slots=((int(max_rows) + br - 1) // br) * br,
            moe_block_size=br,
            sms=int(sms),
        )
        for br in _SUPPORTED_BLOCK_ROWS
    )


def _device_sm_count(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 256


def _shared_c_tmp(session, device: torch.device, min_elements: int) -> torch.Tensor:
    """Share one contiguous FP32 split-K accumulation buffer across all trellis plans in a session."""
    ordinal = 0 if device.index is None else int(device.index)
    # 8,388,608 float32 elements (32 MiB) is the exact worst-case ceiling across SM120/SM121.
    target = max(int(min_elements), 8 * 1024 * 1024)
    if session is None:
        return torch.empty(target, dtype=torch.float32, device=device)
    by_device = _SESSION_C_TMPS.get(session)
    if by_device is None:
        by_device = {}
        _SESSION_C_TMPS[session] = by_device
    buf = by_device.get(ordinal)
    if buf is None or buf.numel() < target:
        buf = torch.empty(target, dtype=torch.float32, device=device)
        by_device[ordinal] = buf
    return buf


def _shared_hadamard(session, device: torch.device) -> Hadamard128Transform:
    """Share one persistent Hadamard128Transform per device within a preparation session."""
    ordinal = 0 if device.index is None else int(device.index)
    if session is None:
        return Hadamard128Transform(device)
    by_device = _SESSION_HADAMARD.get(session)
    if by_device is None:
        by_device = {}
        _SESSION_HADAMARD[session] = by_device
    transform = by_device.get(ordinal)
    if transform is None:
        transform = Hadamard128Transform(device)
        by_device[ordinal] = transform
    return transform


@dataclass(frozen=True)
class TrellisStaging:
    """Shared caller-owned FP16 staging buffers and FP32 ``c_tmp`` for bound EXL3 projections."""

    c_tmp: torch.Tensor
    input_f16: torch.Tensor
    rotated_f16: torch.Tensor
    gemm_output: torch.Tensor
    output_f16: torch.Tensor
    hadamard_tmp: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_in_elements: int,
        max_out_elements: int,
        device: torch.device,
        *,
        max_rows: int = 4096,
        max_out_features: int = 202112,
        buffers=None,
    ) -> TrellisStaging:
        sms = _device_sm_count(device)
        c_tmp_elems = trellis_c_tmp_elements(max_rows, max_out_features, sms=sms)

        def alloc(shape, dtype):
            if buffers is None:
                return torch.empty(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        return cls(
            c_tmp=alloc((c_tmp_elems,), torch.float32),
            input_f16=alloc((max_in_elements,), torch.float16),
            rotated_f16=alloc((max_in_elements,), torch.float16),
            gemm_output=alloc((max_out_elements,), torch.float16),
            output_f16=alloc((max_out_elements,), torch.float16),
            hadamard_tmp=alloc((max_in_elements,), torch.float16),
        )

    def views(self, rows: int, in_features: int, out_features: int) -> dict[str, torch.Tensor]:
        in_elems = rows * in_features
        out_elems = rows * out_features
        if self.input_f16.numel() < in_elems or self.rotated_f16.numel() < in_elems:
            raise ValueError("TrellisStaging input buffers are too small for projection shape")
        if self.gemm_output.numel() < out_elems or self.output_f16.numel() < out_elems:
            raise ValueError("TrellisStaging output buffers are too small for projection shape")
        return {
            "input_f16": self.input_f16.view(-1)[:in_elems].view(rows, in_features),
            "rotated_f16": self.rotated_f16.view(-1)[:in_elems].view(rows, in_features),
            "gemm_output": self.gemm_output.view(-1)[:out_elems].view(rows, out_features),
            "output_f16": self.output_f16.view(-1)[:out_elems].view(rows, out_features),
        }

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.c_tmp,
            self.input_f16,
            self.rotated_f16,
            self.gemm_output,
            self.output_f16,
            self.hadamard_tmp,
        )


@torch.library.custom_op(
    "flare::trellis_linear_bf16",
    mutates_args=("output", "gemm_output", "input_f16", "rotated_f16", "output_f16"),
)
def _trellis_linear_bf16(
    source: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    input_f16: torch.Tensor,
    rotated_f16: torch.Tensor,
    output_f16: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    state.run(
        source,
        output=output,
        gemm_output=gemm_output,
        input_f16=input_f16,
        rotated_f16=rotated_f16,
        output_f16=output_f16,
    )


@_trellis_linear_bf16.register_fake
def _fake_trellis_linear_bf16(
    source, output, gemm_output, input_f16, rotated_f16, output_f16, handle
):
    pass


@torch.library.custom_op(
    "flare::trellis_linear_fp16",
    mutates_args=("output", "gemm_output", "rotated_f16"),
)
def _trellis_linear_fp16(
    source: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    rotated_f16: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    state.run(
        source,
        output=output,
        gemm_output=gemm_output,
        rotated_f16=rotated_f16,
    )


@_trellis_linear_fp16.register_fake
def _fake_trellis_linear_fp16(source, output, gemm_output, rotated_f16, handle):
    pass


class PreparedTrellisProjection:
    """Prepared native EXL3 dense linear projection backed by ``b12x.gemm.trellis_linear``."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: PreparedTrellis256DenseWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace=None,
        staging: TrellisStaging | None = None,
        plan_override=None,
    ) -> None:
        del workspace
        if not isinstance(weight, PreparedTrellis256DenseWeight):
            raise TypeError(
                f"{name}: PreparedTrellisProjection requires PreparedTrellis256DenseWeight"
            )
        if weight.params_dtype != torch.float16:
            raise ValueError(
                f"{name}: PreparedTrellisProjection requires FP16 compute weights (params_dtype=torch.float16)"
            )
        if (
            source.ndim != 2
            or source.dtype not in (torch.bfloat16, torch.float16)
            or source.shape[1] != weight.in_features
            or output.shape != (source.shape[0], weight.out_features)
            or output.dtype != source.dtype
            or output.device != source.device
            or not source.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"{name}: EXL3 dense projection requires contiguous matching BF16/FP16 "
                f"[{source.shape[0]}, {weight.in_features}] -> [{source.shape[0]}, {weight.out_features}] tensors"
            )
        self.weight = weight
        self.output: torch.Tensor | None = output
        self.output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self.rows = int(source.shape[0])
        self.in_features = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.dtype = source.dtype
        self.device = source.device
        self.staging = staging
        self._bound_views: dict[str, torch.Tensor] | None = None

        sms = _device_sm_count(source.device)
        needed_c_tmp = trellis_c_tmp_elements(self.rows, self.out_features, sms=sms)
        if staging is not None:
            if staging.c_tmp.numel() < needed_c_tmp:
                raise ValueError(f"{name}: TrellisStaging.c_tmp is too small for launch")
            self.c_tmp = staging.c_tmp
            self.hadamard = Hadamard128Transform(source.device, scratch=staging.hadamard_tmp)
            self._bound_views = staging.views(self.rows, self.in_features, self.out_features)
        else:
            self.c_tmp = _shared_c_tmp(session, source.device, needed_c_tmp)
            self.hadamard = _shared_hadamard(session, source.device)
            if self.hadamard.scratch is None or self.hadamard.scratch.numel() < self.rows * self.in_features:
                self.hadamard.bind_scratch(
                    torch.empty((self.rows * self.in_features,), dtype=torch.float16, device=source.device)
                )

            def _bind_local_staging() -> None:
                if self.output is not None and self._bound_views is None:
                    self._bound_views = self._allocate_views(self.device)

            register_finalizer(session, _bind_local_staging)

        is_bf16 = source.dtype == torch.bfloat16
        query = _b12x_trellis.query_from_weight(
            weight,
            max_rows=self.rows,
            input_dtype=source.dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=self.hadamard,
            gemm_output_provided=True,
            input_f16_provided=is_bf16,
            rotated_f16_provided=True,
            rotated_compute_provided=False,
            gemm_output_f16_provided=False,
            output_f16_provided=is_bf16,
        )
        override = None
        if plan_override is not None:
            from collections.abc import Mapping as _Mapping

            if not isinstance(plan_override, _Mapping):
                raise TypeError("a trellis projection plan override must be a mapping")
            override = _b12x_trellis._tuning.TUNING.decode_config(dict(plan_override))
        self.plan: Plan = _b12x_trellis.plan(
            query,
            weight=weight,
            override=override,
            c_tmp=self.c_tmp,
            hadamard_128=self.hadamard,
        )

        def _prepare_call(state):
            def _run():
                views = self._bound_views or self._allocate_views(source.device)
                dest = self.output
                if dest is None:
                    dest = torch.empty((self.rows, self.out_features), dtype=self.dtype, device=source.device)
                return state.run(source, output=dest, **views)

            return PreparedCall(run=_run, owners=(weight, self.c_tmp))

        def _benchmark_call(state):
            def _make_inputs():
                x = torch.randn((self.rows, self.in_features), dtype=self.dtype, device=source.device)
                out = torch.empty((self.rows, self.out_features), dtype=self.dtype, device=source.device)
                views = self._allocate_views(source.device)
                return x, out, views

            x, out, views = benchmark_resource(session, ("trellis_linear", name), _make_inputs)
            return PreparedCall(
                run=lambda: state.run(x, output=out, **views),
                output=out,
                owners=(weight, self.c_tmp, x, out, *views.values()),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )

    def _allocate_views(self, device: torch.device) -> dict[str, torch.Tensor]:
        views = {
            "gemm_output": torch.empty((self.rows, self.out_features), dtype=torch.float16, device=device),
            "rotated_f16": torch.empty((self.rows, self.in_features), dtype=torch.float16, device=device),
        }
        if self.dtype == torch.bfloat16:
            views["input_f16"] = torch.empty((self.rows, self.in_features), dtype=torch.float16, device=device)
            views["output_f16"] = torch.empty((self.rows, self.out_features), dtype=torch.float16, device=device)
        return views

    def functional(self, *, session, release_weight: bool = False) -> PreparedTrellisProjection:
        """Allocate projection outputs and FP16 staging inside each traced forward."""
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self._bound_views = None
        if release_weight:
            register_finalizer(session, lambda: setattr(self, "weight", None))
        return self

    def allocate(self, device: torch.device) -> torch.Tensor:
        shape, stride, dtype = self.output_layout
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)

    def run_into(self, source: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        views = self._bound_views
        if views is None:
            views = self._allocate_views(source.device)
        if self.dtype == torch.bfloat16:
            _trellis_linear_bf16(
                source,
                output,
                views["gemm_output"],
                views["input_f16"],
                views["rotated_f16"],
                views["output_f16"],
                self.plan.handle,
            )
        else:
            _trellis_linear_fp16(
                source,
                output,
                views["gemm_output"],
                views["rotated_f16"],
                self.plan.handle,
            )
        return output

    def __call__(
        self, source: torch.Tensor, output: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.output is None:
            shape, stride, dtype = self.output_layout
            if output is None:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            elif (
                tuple(output.shape) != shape
                or output.stride() != stride
                or output.dtype != dtype
                or output.device != source.device
            ):
                raise ValueError(
                    "trellis projection output must preserve prepared shape, strides, dtype, and device"
                )
            return self.run_into(source, output)
        if output is not None and output is not self.output:
            raise ValueError("bound trellis projection output cannot be overridden")
        return self.run_into(source, self.output)


class WidenedTrellisProjection:
    """Project BF16 rows through a native EXL3 weight and widen the result to FP32."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: PreparedTrellis256DenseWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace=None,
        staging: TrellisStaging | None = None,
        rounded: torch.Tensor | None = None,
        plan_override=None,
    ) -> None:
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened trellis projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened trellis projection requires BF16 kernel output storage")
        self.output: torch.Tensor | None = output
        self.dtype = output.dtype
        self.projection = PreparedTrellisProjection(
            source,
            weight,
            rounded,
            session=session,
            name=name,
            workspace=workspace,
            staging=staging,
            plan_override=plan_override,
        )

    def functional(self, *, session) -> WidenedTrellisProjection:
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        projected = self.projection(source)
        return projected.float() if self.output is None else self.output.copy_(projected)
