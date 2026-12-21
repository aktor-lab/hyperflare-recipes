# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in two-stage coarse-to-fine DFlash-2 draft LM head shortlist (SM120a / SM121a).

When the checkpoint LM head is an EXL3 MUL1 trellis layer (3.0 / 3.5 / 4.0 / 5.0 / 6.0 bpw),
Stage-2 refinement reads directly from the already-resident target EXL3 ``(trellis, suh, svh)``
tensors with zero duplicate BF16 weight allocation. Only the coalesced 1-bit sign screening
table (``~160 MiB`` for 202,048 x 6,656) is materialized via streaming Hadamard-128 block
dequantization during weight load. Inside captured speculative CUDA graphs, DFlash-2 draft
shortlist extraction runs fused activation quant + pre-Hadamard128, coalesced 1-bit sign
screening with inline Hadamard-128 block-max reduction, per-16-token-tile Hadamard-128 union
selection, split-K zero-copy EXL3 Tensor Core refinement + warp-FWHT128 * svh + per-block Top-K,
and final Top-K shortlist merge.

When the checkpoint LM head is not EXL3 (e.g. BF16 checkpoints), the exact BF16 row-refinement
path is preserved as fallback. Full-vocabulary calls on ``TwoStageVocabularyProjection`` raise
``RuntimeError`` so target logits always use the exact checkpoint LM head.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
import torch.nn.functional as F

from ignition.preparation.persistent import (
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

_CSRC_DIR = Path(__file__).parent / "csrc" / "muse_glimmer"
_KERNEL_FILE = "lm_head_two_stage.cu"
_SUPPORTED_ARCHES = {(12, 0): "sm_120a", (12, 1): "sm_121a"}
_SUPPORTED_EXL3_HALF_BITS = (6, 7, 8, 10, 12)
_LOADED_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}
_DEFAULT_KERNEL_CACHE: str | None = None
_MAX_TWO_STAGE_ROWS = 128
DEFAULT_DRAFT_M_CAND = 1024
DEFAULT_EXL3_UNION_BLOCKS = 128


@cache
def _source_digest() -> str:
    return hashlib.sha256((_CSRC_DIR / _KERNEL_FILE).read_bytes()).hexdigest()


def _arch_flag(device: torch.device) -> str:
    if device.type != "cuda":
        raise ValueError(f"two-stage LM head requires a CUDA device, got {device}")
    major, minor = torch.cuda.get_device_capability(device)
    arch = _SUPPORTED_ARCHES.get((major, minor))
    if arch is None:
        raise ValueError(
            f"two-stage LM head targets SM120a/SM121a only; got SM{major}{minor}"
        )
    return arch


@cache
def _compile_cached(cache_root: str, arch: str, digest: str) -> str:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "two-stage LM head CUDA kernels must be compiled before CUDA graph capture"
        )
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required to build libmg_lm_head_two_stage.so")
    build_dir = Path(cache_root) / "muse-glimmer-two-stage-lm-head" / f"{arch}-{digest[:16]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libmg_lm_head_two_stage.so"
    if not so_path.is_file():
        tmp_path = build_dir / "libmg_lm_head_two_stage.so.tmp"
        extra_includes: list[str] = []
        nvcc_inc = Path(nvcc).resolve().parent.parent / "include"
        if (nvcc_inc / "cccl").is_dir():
            extra_includes.extend(["-I", str(nvcc_inc / "cccl")])
        if not ((nvcc_inc / "nv" / "target").is_file() or (nvcc_inc / "cccl" / "nv" / "target").is_file()):
            try:
                import flashinfer

                fi_cccl = Path(flashinfer.__file__).resolve().parent / "data" / "cccl" / "libcudacxx" / "include"
                if (fi_cccl / "nv" / "target").is_file():
                    extra_includes.extend(["-I", str(fi_cccl)])
            except Exception:
                pass
        host_cc = shutil.which("g++-15") or shutil.which("g++-14")
        ccbin_args = ["-ccbin", host_cc] if host_cc is not None else ["-allow-unsupported-compiler"]
        cmd = [
            nvcc,
            "-O3",
            "--shared",
            *ccbin_args,
            "-Xcompiler",
            "-fPIC",
            f"-gencode=arch=compute_{arch[3:]},code={arch}",
            *extra_includes,
            "-I",
            str(_CSRC_DIR),
            str(_CSRC_DIR / _KERNEL_FILE),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        tmp_path.replace(so_path)
    return str(so_path)


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_mg_lm_head_pack_1bit.argtypes = [
        ctypes.c_void_p,  # w_bf16
        ctypes.c_void_p,  # head_1b
        ctypes.c_int,     # vocab
        ctypes.c_int,     # hidden
        ctypes.c_void_p,  # stream
    ]
    lib.launch_mg_lm_head_pack_1bit.restype = ctypes.c_int

    lib.launch_mg_lm_head_pack_1bit_coalesced.argtypes = [
        ctypes.c_void_p,  # w_chunk_bf16
        ctypes.c_void_p,  # head_1b_coal
        ctypes.c_int,     # blk_offset
        ctypes.c_int,     # n_blks_chunk
        ctypes.c_int,     # vocab
        ctypes.c_int,     # hidden
        ctypes.c_void_p,  # stream
    ]
    lib.launch_mg_lm_head_pack_1bit_coalesced.restype = ctypes.c_int

    lib.launch_mg_lm_head_two_stage_exl3_shortlist.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # head_1b_coal
        ctypes.c_void_p,  # trellis
        ctypes.c_void_p,  # suh
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # x_i8
        ctypes.c_void_p,  # x_rot_f16
        ctypes.c_void_p,  # sum_x_rot
        ctypes.c_void_p,  # blk_max_i32
        ctypes.c_void_p,  # union_blks_u32
        ctypes.c_void_p,  # z_tmp_f32
        ctypes.c_void_p,  # blk_top_vals_f32
        ctypes.c_void_p,  # blk_top_ids_u32
        ctypes.c_void_p,  # out_shortlist_vals
        ctypes.c_void_p,  # out_shortlist_ids
        ctypes.c_int,     # n_tok
        ctypes.c_int,     # hidden
        ctypes.c_int,     # vocab
        ctypes.c_int,     # n_blks
        ctypes.c_int,     # half_bits
        ctypes.c_int,     # u_target
        ctypes.c_int,     # split_k
        ctypes.c_int,     # top_k
        ctypes.c_int,     # vocab_offset
        ctypes.c_float,   # output_multiplier
        ctypes.c_float,   # softcap
        ctypes.c_void_p,  # stream
    ]
    lib.launch_mg_lm_head_two_stage_exl3_shortlist.restype = ctypes.c_int

    lib.launch_mg_lm_head_two_stage_shortlist.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # head_1b
        ctypes.c_void_p,  # w_bf16
        ctypes.c_void_p,  # x_i8
        ctypes.c_void_p,  # coarse_i16
        ctypes.c_void_p,  # cands_u32
        ctypes.c_void_p,  # refined_f32
        ctypes.c_void_p,  # out_shortlist_vals
        ctypes.c_void_p,  # out_shortlist_ids
        ctypes.c_int,     # n_tok
        ctypes.c_int,     # hidden
        ctypes.c_int,     # vocab
        ctypes.c_int,     # m_cand
        ctypes.c_int,     # top_k
        ctypes.c_int,     # vocab_offset
        ctypes.c_float,   # output_multiplier
        ctypes.c_float,   # softcap
        ctypes.c_void_p,  # stream
    ]
    lib.launch_mg_lm_head_two_stage_shortlist.restype = ctypes.c_int
    return lib


def prepare_two_stage_lm_head_kernels(
    device: torch.device | int | str,
    *,
    kernel_cache: Path | str | None = None,
) -> ctypes.CDLL:
    """Compile and load ``libmg_lm_head_two_stage.so`` ahead of CUDA graph capture."""
    global _DEFAULT_KERNEL_CACHE
    dev = torch.device(device)
    arch = _arch_flag(dev)
    if kernel_cache is not None:
        cache_root = str(Path(kernel_cache).resolve())
        _DEFAULT_KERNEL_CACHE = cache_root
    elif _DEFAULT_KERNEL_CACHE is not None:
        cache_root = _DEFAULT_KERNEL_CACHE
    else:
        cache_root = str(Path(tempfile.gettempdir()) / "hyperflare-kernel-cache")
    key = (cache_root, arch)
    lib = _LOADED_LIBS.get(key)
    if lib is None:
        so_path = _compile_cached(cache_root, arch, _source_digest())
        lib = _configure_signatures(ctypes.CDLL(so_path))
        _LOADED_LIBS[key] = lib
    return lib


def pack_head_1bit(
    w_bf16: torch.Tensor,
    *,
    vocab_size: int | None = None,
    kernel_cache: Path | str | None = None,
    allocate=persistent_empty,
) -> torch.Tensor:
    """Pack row-major BF16 ``[V_stride, K]`` head weights into m16n8k32 1-bit sign tiles."""
    if w_bf16.ndim != 2 or w_bf16.dtype != torch.bfloat16 or not w_bf16.is_contiguous() or not w_bf16.is_cuda:
        raise ValueError("pack_head_1bit requires a contiguous CUDA BF16 2D weight matrix")
    v_stride, hidden = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    vocab = v_stride if vocab_size is None else int(vocab_size)
    if not 0 < vocab <= v_stride or hidden <= 0 or (hidden & 255) != 0:
        raise ValueError(
            f"pack_head_1bit requires 0 < vocab <= rows and 256-aligned hidden; got vocab={vocab}, shape={(v_stride, hidden)}"
        )
    lib = prepare_two_stage_lm_head_kernels(w_bf16.device, kernel_cache=kernel_cache)
    n_rt = (vocab + 15) // 16
    n_groups = hidden // 256
    head_1b = allocate((n_rt, n_groups, 32, 4), dtype=torch.uint32, device=w_bf16.device)
    stream = torch.cuda.current_stream(w_bf16.device).cuda_stream
    rc = lib.launch_mg_lm_head_pack_1bit(
        w_bf16.data_ptr(),
        head_1b.data_ptr(),
        vocab,
        hidden,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mg_lm_head_pack_1bit failed with status {rc}")
    return head_1b


def _exl3_mul1_unpack_tables(
    half_bits: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact EXL3 MUL1 bit-extraction indices and 65536-entry value LUT."""
    if half_bits not in _SUPPORTED_EXL3_HALF_BITS:
        raise ValueError(
            f"unsupported EXL3 MUL1 half_bits={half_bits}; expected one of {_SUPPORTED_EXL3_HALF_BITS}"
        )
    width_u32 = 4 * half_bits
    idx_map = torch.empty((16, 16), dtype=torch.long, device=device)
    for lane in range(32):
        r = lane & 3
        n_lo = 2 * (lane >> 3) + ((lane >> 2) & 1)
        ks = (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)
        for j in range(4):
            idx_map[ks[j], n_lo] = lane * 8 + j
            idx_map[ks[j], n_lo + 8] = lane * 8 + j + 4
    flat_idx = idx_map.reshape(-1)
    if (half_bits & 1) == 1:
        ka = half_bits // 2
        pair = flat_idx >> 1
        end_bit = torch.where(
            (flat_idx & 1) == 0,
            pair * half_bits + ka,
            (pair + 1) * half_bits,
        ) + 128 * half_bits
    else:
        bits = half_bits // 2
        end_bit = (flat_idx + 257) * bits
    start_bit = end_bit - 16
    lw_raw = (end_bit - 1) >> 5
    fw_raw = start_bit >> 5
    fw = torch.where(fw_raw >= width_u32, fw_raw - width_u32, fw_raw)
    lw = torch.where(lw_raw >= width_u32, lw_raw - width_u32, lw_raw)
    sh = (lw_raw << 5) + 32 - end_bit

    states = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    ).float()
    lut = bsum * 0.00676727294921875 - 3.453125
    return fw, lw, sh, lut


@weight_container(("w_bf16", "head_1b", "trellis", "suh", "svh"))
@dataclass(frozen=True)
class TwoStageLmHeadWeight:
    """Prepared two-stage draft shortlist LM head (zero-copy EXL3 or BF16 fallback)."""

    head_1b: torch.Tensor
    vocab_size: int
    w_bf16: torch.Tensor | None = None
    trellis: torch.Tensor | None = None
    suh: torch.Tensor | None = None
    svh: torch.Tensor | None = None
    half_bits: int = 0
    draft_m_cand: int = DEFAULT_DRAFT_M_CAND
    exl3_union_blocks: int = DEFAULT_EXL3_UNION_BLOCKS

    def __post_init__(self) -> None:
        has_bf16 = self.w_bf16 is not None
        has_exl3 = self.trellis is not None or self.suh is not None or self.svh is not None
        if has_bf16 == has_exl3:
            raise ValueError(
                "TwoStageLmHeadWeight must hold either w_bf16 (BF16 fallback) or (trellis, suh, svh) (zero-copy EXL3)"
            )
        if has_exl3:
            if self.trellis is None or self.suh is None or self.svh is None:
                raise ValueError("zero-copy EXL3 TwoStageLmHeadWeight requires trellis, suh, and svh")
            if self.half_bits not in _SUPPORTED_EXL3_HALF_BITS:
                raise ValueError(
                    f"zero-copy EXL3 TwoStageLmHeadWeight requires half_bits in {_SUPPORTED_EXL3_HALF_BITS}, got {self.half_bits}"
                )
            if self.exl3_union_blocks <= 0:
                raise ValueError("exl3_union_blocks must be positive")

    @property
    def is_exl3(self) -> bool:
        return self.trellis is not None

    @property
    def out_features(self) -> int:
        if self.trellis is not None:
            return int(self.svh.shape[0])
        assert self.w_bf16 is not None
        return int(self.w_bf16.shape[0])

    @property
    def in_features(self) -> int:
        if self.trellis is not None:
            return int(self.suh.shape[0])
        assert self.w_bf16 is not None
        return int(self.w_bf16.shape[1])

    @property
    def device(self) -> torch.device:
        if self.trellis is not None:
            return self.trellis.device
        assert self.w_bf16 is not None
        return self.w_bf16.device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)


@torch.no_grad()
def build_two_stage_lm_head_from_bf16(
    w_bf16: torch.Tensor,
    *,
    vocab_size: int,
    draft_m_cand: int = DEFAULT_DRAFT_M_CAND,
    kernel_cache: Path | str | None = None,
) -> TwoStageLmHeadWeight:
    """Wrap a persistent BF16 LM head matrix with its packed 1-bit coarse screening table."""
    head_1b = pack_head_1bit(
        w_bf16,
        vocab_size=vocab_size,
        kernel_cache=kernel_cache,
        allocate=persistent_empty,
    )
    record_numeric_tensor(w_bf16)
    record_numeric_tensor(head_1b)
    return TwoStageLmHeadWeight(
        head_1b=head_1b,
        vocab_size=int(vocab_size),
        w_bf16=w_bf16,
        draft_m_cand=int(draft_m_cand),
    )


@torch.no_grad()
def build_two_stage_lm_head_from_exl3_parts(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    half_bits: int,
    vocab_size: int,
    exl3_union_blocks: int = DEFAULT_EXL3_UNION_BLOCKS,
    kernel_cache: Path | str | None = None,
    allocate=persistent_empty,
) -> TwoStageLmHeadWeight:
    """Build a zero-copy EXL3 two-stage draft head holding only the coalesced 1-bit sign table.

    Streams small Hadamard-128 block chunks directly from ``(trellis, suh, svh)`` into the
    packed 1-bit screening table without ever allocating a full BF16 copy of ``lm_head``.
    Stage-2 refinement reads the resident ``(trellis, suh, svh)`` tensors directly.
    """
    if half_bits not in _SUPPORTED_EXL3_HALF_BITS:
        raise ValueError(
            f"EXL3 two-stage LM head requires half_bits in {_SUPPORTED_EXL3_HALF_BITS}, got {half_bits}"
        )
    if trellis.ndim != 3 or not trellis.is_cuda or not trellis.is_contiguous():
        raise ValueError("EXL3 two-stage LM head requires a contiguous CUDA 3D trellis [K/16, N/16, 8*half_bits]")
    if suh.dtype != torch.float16 or svh.dtype != torch.float16 or not suh.is_contiguous() or not svh.is_contiguous():
        raise ValueError("EXL3 two-stage LM head requires contiguous FP16 suh and svh vectors")

    device = trellis.device
    k_tiles, n_tiles, tile_i16 = int(trellis.shape[0]), int(trellis.shape[1]), int(trellis.shape[2])
    if tile_i16 != 8 * half_bits:
        raise ValueError(
            f"EXL3 trellis tile width {tile_i16} disagrees with half_bits={half_bits} (expected {8 * half_bits})"
        )
    hidden = k_tiles * 16
    v_stride = n_tiles * 16
    if (
        not 0 < vocab_size <= v_stride
        or hidden <= 0
        or (hidden & 255) != 0
        or (v_stride & 127) != 0
    ):
        raise ValueError(
            f"EXL3 two-stage LM head requires 0 < vocab <= {v_stride}, 256-aligned hidden, and 128-aligned v_stride; "
            f"got vocab={vocab_size}, hidden={hidden}, v_stride={v_stride}"
        )
    if tuple(suh.shape) != (hidden,) or tuple(svh.shape) != (v_stride,):
        raise ValueError(
            f"EXL3 suh/svh shapes {(tuple(suh.shape), tuple(svh.shape))} disagree with (K={hidden}, N={v_stride})"
        )

    lib = prepare_two_stage_lm_head_kernels(device, kernel_cache=kernel_cache)
    n_blks = v_stride // 128
    n_groups = hidden // 256
    head_1b = allocate((n_blks, n_groups, 8, 32, 4), dtype=torch.uint32, device=device)

    # Exact orthonormal Sylvester H128 matrix for block-local dequantization:
    # W[b, k_b] = diag(svh_b) @ H128 @ T[k_b, b]^T @ H128 @ diag(suh_{k_b}).
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h128 = (h / math.sqrt(128.0)).contiguous()
    del h

    fw, lw, sh, lut = _exl3_mul1_unpack_tables(half_bits, device)
    width_u32 = 4 * half_bits
    t_u32 = trellis.view(torch.int32).view(k_tiles, n_tiles, width_u32)
    k_hblks = hidden // 128
    suh_f = suh.float().view(k_hblks, 128)
    svh_f = svh.float().view(n_blks, 128)

    # Stream 4 Hadamard-128 blocks (512 rows = ~6.5 MiB temp BF16) at a time to bound export peak VRAM.
    blk_chunk = 4
    stream = torch.cuda.current_stream(device).cuda_stream
    for b0 in range(0, n_blks, blk_chunk):
        b1 = min(b0 + blk_chunk, n_blks)
        nb = b1 - b0
        sub = t_u32[:, b0 * 8 : b1 * 8, :].to(torch.int64) & 0xFFFFFFFF
        st16 = ((((sub[:, :, fw] << 32) | sub[:, :, lw]) >> (sh[None, None, :] & 31)) & 0xFFFF).to(torch.long)
        t_mat = (
            lut[st16]
            .view(k_tiles, nb, 8, 16, 16)
            .permute(1, 2, 4, 0, 3)
            .contiguous()
            .view(nb, 128, k_hblks, 128)
        )
        tmp = (torch.matmul(t_mat, h128) * suh_f[None, None, :, :]).view(nb, 128, hidden)
        w_chunk = (torch.matmul(h128[None, :, :], tmp) * svh_f[b0:b1, :, None]).view(nb * 128, hidden).to(torch.bfloat16).contiguous()
        rc = lib.launch_mg_lm_head_pack_1bit_coalesced(
            w_chunk.data_ptr(),
            head_1b.data_ptr(),
            b0,
            nb,
            int(vocab_size),
            hidden,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"launch_mg_lm_head_pack_1bit_coalesced failed with status {rc}")
        del sub, st16, t_mat, tmp, w_chunk

    del h128, fw, lw, sh, lut, t_u32, suh_f, svh_f
    _clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(_clear_ws):
        _clear_ws()
    torch.cuda.empty_cache()
    record_numeric_tensor(head_1b)
    return TwoStageLmHeadWeight(
        head_1b=head_1b,
        vocab_size=int(vocab_size),
        w_bf16=None,
        trellis=trellis,
        suh=suh,
        svh=svh,
        half_bits=int(half_bits),
        exl3_union_blocks=int(exl3_union_blocks),
    )


def _exl3_split_k(n_tok: int, hidden: int, u_eff: int) -> int:
    """Choose deterministic split-K filling SM120a/SM121a SMs while bounding z_tmp <= 8 MiB."""
    m_blks = (n_tok + 15) // 16
    k_tiles = hidden // 16
    if m_blks <= 1:
        sk = 4 if u_eff >= 64 else 8
    elif m_blks <= 3:
        sk = 2
    else:
        sk = 1
    return max(1, min(sk, max(1, k_tiles // 4)))


@torch.library.custom_op("flare::mg_lm_head_two_stage_exl3_shortlist", mutates_args=())
def _op_mg_lm_head_two_stage_exl3_shortlist(
    x_bf16: torch.Tensor,
    head_1b_coal: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    vocab_size: int,
    half_bits: int,
    union_blocks: int,
    top_k: int,
    vocab_offset: int,
    output_multiplier: float,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tok = int(x_bf16.shape[0])
    hidden = int(x_bf16.shape[1])
    n_blks = int(svh.shape[0]) // 128
    u_eff = min(int(union_blocks), n_blks)
    m_blks = (n_tok + 15) // 16
    split_k = _exl3_split_k(n_tok, hidden, u_eff)
    device = x_bf16.device
    lib = prepare_two_stage_lm_head_kernels(device)
    x_in = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()

    x_i8 = torch.empty((n_tok, hidden), dtype=torch.int8, device=device)
    x_rot_f16 = torch.empty((n_tok, hidden), dtype=torch.float16, device=device)
    sum_x_rot = torch.empty((n_tok,), dtype=torch.float32, device=device)
    blk_max_i32 = torch.empty((n_tok, n_blks), dtype=torch.int32, device=device)
    union_blks_u32 = torch.empty((m_blks, u_eff), dtype=torch.uint32, device=device)
    z_tmp_f32 = torch.empty((m_blks, u_eff, 16, split_k, 128), dtype=torch.float32, device=device)
    blk_top_vals_f32 = torch.empty((n_tok, u_eff * top_k), dtype=torch.float32, device=device)
    blk_top_ids_u32 = torch.empty((n_tok, u_eff * top_k), dtype=torch.uint32, device=device)
    out_vals = torch.empty((n_tok, top_k), dtype=torch.float32, device=device)
    out_ids = torch.empty((n_tok, top_k), dtype=torch.int64, device=device)

    stream = torch.cuda.current_stream(device).cuda_stream
    rc = lib.launch_mg_lm_head_two_stage_exl3_shortlist(
        x_in.data_ptr(),
        head_1b_coal.data_ptr(),
        trellis.data_ptr(),
        suh.data_ptr(),
        svh.data_ptr(),
        x_i8.data_ptr(),
        x_rot_f16.data_ptr(),
        sum_x_rot.data_ptr(),
        blk_max_i32.data_ptr(),
        union_blks_u32.data_ptr(),
        z_tmp_f32.data_ptr(),
        blk_top_vals_f32.data_ptr(),
        blk_top_ids_u32.data_ptr(),
        out_vals.data_ptr(),
        out_ids.data_ptr(),
        n_tok,
        hidden,
        vocab_size,
        n_blks,
        half_bits,
        u_eff,
        split_k,
        top_k,
        vocab_offset,
        float(output_multiplier),
        float(softcap),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mg_lm_head_two_stage_exl3_shortlist failed with status {rc}")
    return out_vals, out_ids


@_op_mg_lm_head_two_stage_exl3_shortlist.register_fake
def _fake_mg_lm_head_two_stage_exl3_shortlist(
    x_bf16,
    head_1b_coal,
    trellis,
    suh,
    svh,
    vocab_size,
    half_bits,
    union_blocks,
    top_k,
    vocab_offset,
    output_multiplier,
    softcap,
):
    del head_1b_coal, trellis, suh, svh, vocab_size, half_bits, union_blocks, vocab_offset, output_multiplier, softcap
    return (
        torch.empty((x_bf16.shape[0], top_k), dtype=torch.float32, device=x_bf16.device),
        torch.empty((x_bf16.shape[0], top_k), dtype=torch.int64, device=x_bf16.device),
    )


@torch.library.custom_op("flare::mg_lm_head_two_stage_shortlist", mutates_args=())
def _op_mg_lm_head_two_stage_shortlist(
    x_bf16: torch.Tensor,
    head_1b: torch.Tensor,
    w_bf16: torch.Tensor,
    vocab_size: int,
    m_cand: int,
    top_k: int,
    vocab_offset: int,
    output_multiplier: float,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tok = int(x_bf16.shape[0])
    hidden = int(x_bf16.shape[1])
    device = x_bf16.device
    lib = prepare_two_stage_lm_head_kernels(device)
    x_in = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    x_i8 = torch.empty((n_tok, hidden), dtype=torch.int8, device=device)
    coarse_i16 = torch.empty((n_tok, vocab_size), dtype=torch.int16, device=device)
    cands_u32 = torch.empty((n_tok, m_cand), dtype=torch.uint32, device=device)
    refined_f32 = torch.empty((n_tok, m_cand), dtype=torch.float32, device=device)
    out_vals = torch.empty((n_tok, top_k), dtype=torch.float32, device=device)
    out_ids = torch.empty((n_tok, top_k), dtype=torch.int64, device=device)
    stream = torch.cuda.current_stream(device).cuda_stream
    rc = lib.launch_mg_lm_head_two_stage_shortlist(
        x_in.data_ptr(),
        head_1b.data_ptr(),
        w_bf16.data_ptr(),
        x_i8.data_ptr(),
        coarse_i16.data_ptr(),
        cands_u32.data_ptr(),
        refined_f32.data_ptr(),
        out_vals.data_ptr(),
        out_ids.data_ptr(),
        n_tok,
        hidden,
        vocab_size,
        m_cand,
        top_k,
        vocab_offset,
        float(output_multiplier),
        float(softcap),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mg_lm_head_two_stage_shortlist failed with status {rc}")
    return out_vals, out_ids


@_op_mg_lm_head_two_stage_shortlist.register_fake
def _fake_mg_lm_head_two_stage_shortlist(
    x_bf16, head_1b, w_bf16, vocab_size, m_cand, top_k, vocab_offset, output_multiplier, softcap
):
    del head_1b, w_bf16, vocab_size, m_cand, vocab_offset, output_multiplier, softcap
    return (
        torch.empty((x_bf16.shape[0], top_k), dtype=torch.float32, device=x_bf16.device),
        torch.empty((x_bf16.shape[0], top_k), dtype=torch.int64, device=x_bf16.device),
    )


class TwoStageVocabularyProjection:
    """Shortlist-only projection backend for ``PreparedVocabularyProjection`` in DFlash-2 drafting."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: TwoStageLmHeadWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
    ) -> None:
        del session, name
        if not isinstance(weight, TwoStageLmHeadWeight):
            raise TypeError("TwoStageVocabularyProjection requires a TwoStageLmHeadWeight")
        if source.dtype != torch.bfloat16 or source.shape[1] != weight.in_features:
            raise ValueError("TwoStageVocabularyProjection requires BF16 [rows, hidden] inputs")
        if output.shape != (source.shape[0], weight.out_features):
            raise ValueError("TwoStageVocabularyProjection output shape must match [rows, out_features]")
        if output.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("TwoStageVocabularyProjection supports BF16 or FP32 outputs")
        self.weight = weight
        self.output = output
        self.dtype = output.dtype
        prepare_two_stage_lm_head_kernels(weight.device)

    def functional(self, *, session):
        del session
        self.output = None
        return self

    def shortlist(
        self,
        source: torch.Tensor,
        *,
        top_k: int,
        vocab_offset: int = 0,
        output_multiplier: float = 1.0,
        softcap: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 2-stage coarse screen + exact EXL3 (or BF16 fallback) refine and emit Top-K (FP32, int64)."""
        n_tok = int(source.shape[0])
        if self.weight.is_exl3:
            assert self.weight.trellis is not None and self.weight.suh is not None and self.weight.svh is not None
            if n_tok <= _MAX_TWO_STAGE_ROWS:
                return _op_mg_lm_head_two_stage_exl3_shortlist(
                    source,
                    self.weight.head_1b,
                    self.weight.trellis,
                    self.weight.suh,
                    self.weight.svh,
                    self.weight.vocab_size,
                    self.weight.half_bits,
                    self.weight.exl3_union_blocks,
                    int(top_k),
                    int(vocab_offset),
                    float(output_multiplier),
                    float(softcap),
                )
            vals_chunks = []
            ids_chunks = []
            for start in range(0, n_tok, _MAX_TWO_STAGE_ROWS):
                v_c, i_c = _op_mg_lm_head_two_stage_exl3_shortlist(
                    source[start : start + _MAX_TWO_STAGE_ROWS],
                    self.weight.head_1b,
                    self.weight.trellis,
                    self.weight.suh,
                    self.weight.svh,
                    self.weight.vocab_size,
                    self.weight.half_bits,
                    self.weight.exl3_union_blocks,
                    int(top_k),
                    int(vocab_offset),
                    float(output_multiplier),
                    float(softcap),
                )
                vals_chunks.append(v_c)
                ids_chunks.append(i_c)
            return torch.cat(vals_chunks, dim=0), torch.cat(ids_chunks, dim=0)

        assert self.weight.w_bf16 is not None
        if n_tok <= _MAX_TWO_STAGE_ROWS:
            return _op_mg_lm_head_two_stage_shortlist(
                source,
                self.weight.head_1b,
                self.weight.w_bf16,
                self.weight.vocab_size,
                self.weight.draft_m_cand,
                int(top_k),
                int(vocab_offset),
                float(output_multiplier),
                float(softcap),
            )
        logits = F.linear(source, self.weight.w_bf16[: self.weight.vocab_size]).float() * float(output_multiplier)
        if softcap > 0.0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        vals, ids = logits.topk(int(top_k), dim=-1, sorted=True)
        return vals, ids + int(vocab_offset)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        del source
        raise RuntimeError(
            "TwoStageVocabularyProjection is restricted to DFlash-2 shortlist extraction; "
            "full-vocabulary target logits must use the exact checkpoint LM head"
        )
