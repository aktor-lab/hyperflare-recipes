# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in two-stage coarse-to-fine DFlash-2 draft LM head shortlist (SM120a / SM121a).

At preparation time, the checkpoint LM head is materialized once into exact row-major
BF16 weights plus a packed 1-bit sign table (`168 MiB` for 202,048 x 6,656). The target
LM head remains untouched so full-vocabulary logprobs, stochastic sampling, and grammar
masks remain exact. Inside captured speculative CUDA graphs (zero steady-state
allocations), DFlash-2 draft shortlist extraction screens the vocabulary via INT8 Tensor
Core `m16n8k32` dot products against `sign(W)`, selects the exact Top-M candidates
(`M=1024`), refines only those M rows with exact FP32-accumulated BF16 dot products,
and emits the Top-K `(unary_scores, token_ids)` shortlist directly.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
import torch.nn.functional as F

from ignition.preparation.persistent import (
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

_CSRC_DIR = Path(__file__).parent / "csrc" / "muse_glimmer"
_KERNEL_FILE = "lm_head_two_stage.cu"
_SUPPORTED_ARCHES = {(12, 0): "sm_120a", (12, 1): "sm_121a"}
_LOADED_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}
_DEFAULT_KERNEL_CACHE: str | None = None
_MAX_TWO_STAGE_ROWS = 128
DEFAULT_DRAFT_M_CAND = 1024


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


@weight_container(("w_bf16", "head_1b"))
@dataclass(frozen=True)
class TwoStageLmHeadWeight:
    """Prepared two-stage draft shortlist LM head holding exact BF16 and 1-bit sign weights."""

    w_bf16: torch.Tensor
    head_1b: torch.Tensor
    vocab_size: int
    draft_m_cand: int = DEFAULT_DRAFT_M_CAND

    @property
    def out_features(self) -> int:
        return int(self.w_bf16.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.w_bf16.shape[1])

    @property
    def device(self) -> torch.device:
        return self.w_bf16.device

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.w_bf16.shape[0]), int(self.w_bf16.shape[1]))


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
        w_bf16=w_bf16,
        head_1b=head_1b,
        vocab_size=int(vocab_size),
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
    draft_m_cand: int = DEFAULT_DRAFT_M_CAND,
    kernel_cache: Path | str | None = None,
) -> TwoStageLmHeadWeight:
    """Dequantize EXL3 MUL1 ``lm_head`` parts once into exact persistent BF16 + 1-bit sign weights."""
    from hyperflare_recipes.components.muse_glimmer_kernels import (
        fused_exl3_trellis_gemv_had128,
        prepare_muse_glimmer_kernels,
    )
    from hyperflare_recipes.components.trellis_linear import Hadamard128Transform

    device = trellis.device
    k_tiles, n_tiles = int(trellis.shape[0]), int(trellis.shape[1])
    hidden = k_tiles * 16
    v_stride = n_tiles * 16
    if not 0 < vocab_size <= v_stride or (hidden & 255) != 0:
        raise ValueError(
            f"EXL3 two-stage LM head requires 0 < vocab <= {v_stride} and 256-aligned hidden; got vocab={vocab_size}, hidden={hidden}"
        )
    prepare_muse_glimmer_kernels(device, kernel_cache=kernel_cache)
    prepare_two_stage_lm_head_kernels(device, kernel_cache=kernel_cache)
    had = Hadamard128Transform(device)

    w_bf16 = persistent_zeros((v_stride, hidden), dtype=torch.bfloat16, device=device)
    chunk = 64
    eye_chunk = torch.zeros((chunk, hidden), dtype=torch.float16, device=device)
    x_rot = torch.empty((chunk, hidden), dtype=torch.float16, device=device)
    y_buf = torch.empty((chunk, v_stride), dtype=torch.bfloat16, device=device)
    col_idx = torch.arange(chunk, device=device)
    for start in range(0, hidden, chunk):
        end = min(start + chunk, hidden)
        m = end - start
        eye_chunk[:m].zero_()
        eye_chunk[:m].scatter_(1, (start + col_idx[:m]).unsqueeze(1), 1.0)
        had(eye_chunk[:m], x_rot[:m], pre_scale=suh)
        fused_exl3_trellis_gemv_had128(
            x_rot[:m],
            trellis,
            svh,
            y_buf[:m],
            half_bits=half_bits,
            kernel_cache=kernel_cache,
        )
        w_bf16[:vocab_size, start:end].copy_(y_buf[:m, :vocab_size].T)
    del eye_chunk, x_rot, y_buf, col_idx
    return build_two_stage_lm_head_from_bf16(
        w_bf16,
        vocab_size=vocab_size,
        draft_m_cand=draft_m_cand,
        kernel_cache=kernel_cache,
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
        """Run 2-stage coarse screen + exact BF16 refine and emit direct Top-K (FP32, int64)."""
        n_tok = int(source.shape[0])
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
