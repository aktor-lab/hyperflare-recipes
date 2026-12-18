# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for reusable dense EXL3 trellis_linear utilities, Hadamard128, and b12x SM120/SM121 tuning."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest
import torch
from safetensors.torch import save_file

from b12x.gemm.trellis_linear._tuning import TUNING, TrellisQuery
from b12x.preparation import DeviceIdentity
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS

from hyperflare_recipes.components.trellis_linear import (
    EXL3_DENSE_BITS,
    EXL3_MCG_SENTINEL,
    EXL3_MUL1_SENTINEL,
    Hadamard128Transform,
    detect_exl3_codebook,
    exl3_bits_from_tile_i16,
    exl3_half_bits,
    exl3_linear_dims,
    exl3_tile_i16,
    normalize_exl3_bits,
    trellis_c_tmp_elements,
    validate_exl3_sentinel,
)
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    dequantize_mul1_linear,
    dequantize_mul1_tiles,
    hadamard_128_matrix,
)


def _u32_to_i32_tensor(value: int) -> torch.Tensor:
    signed = struct.unpack("<i", struct.pack("<I", value & 0xFFFFFFFF))[0]
    return torch.tensor(signed, dtype=torch.int32)


def test_prepared_trellis_weight_registered_in_container_fields():
    key = "b12x.moe._shared.kernels.w4a16.prepare.PreparedTrellis256DenseWeight"
    assert key in CONTAINER_FIELDS
    assert set(CONTAINER_FIELDS[key]) >= {"trellis", "suh", "svh", "scale", "global_scale", "mcg", "mul1"}
    assert "workspace" not in CONTAINER_FIELDS[key]


@pytest.mark.parametrize("bits,expected_hb", [(3, 6), (3.5, 7), (4.0, 8), (5, 10), (6.0, 12)])
def test_exl3_bitrate_normalization_and_tile_width(bits, expected_hb):
    canonical = normalize_exl3_bits(bits, codebook="mul1")
    assert exl3_half_bits(canonical, codebook="mul1") == expected_hb
    tile_i16 = exl3_tile_i16(canonical, codebook="mul1")
    assert tile_i16 == 8 * expected_hb
    assert exl3_bits_from_tile_i16(tile_i16, codebook="mul1") == canonical


def test_exl3_bitrate_and_sentinel_reject_invalid_values():
    for bad in (True, 3.7, 0, -4, float("nan"), "4"):
        with pytest.raises(ValueError):
            normalize_exl3_bits(bad, codebook="mul1")
    with pytest.raises(ValueError):
        normalize_exl3_bits(3.5, codebook="mcg")

    assert validate_exl3_sentinel(_u32_to_i32_tensor(EXL3_MUL1_SENTINEL), codebook="mul1") == "mul1"
    assert validate_exl3_sentinel(_u32_to_i32_tensor(EXL3_MCG_SENTINEL), codebook="mcg") == "mcg"
    with pytest.raises(ValueError, match="unexpected sentinel"):
        validate_exl3_sentinel(_u32_to_i32_tensor(EXL3_MCG_SENTINEL), codebook="mul1")
    with pytest.raises(ValueError, match="scalar sentinel"):
        validate_exl3_sentinel(torch.zeros((2,), dtype=torch.int32), codebook="mul1")


@pytest.mark.parametrize("bits", [3, 3.5, 4, 5, 6])
def test_hadamard128_transform_matches_exact_exl3_dequantize_linear(bits):
    """Verify Hadamard128Transform matches ((x * suh) @ H128 @ Q @ H128) * svh == x @ W_dequant.T."""
    gen = torch.Generator().manual_seed(1234 + int(bits * 10))
    m, k, n = 5, 256, 384
    tile_i16 = exl3_tile_i16(bits, codebook="mul1")
    trellis = torch.randint(-32768, 32768, (k // 16, n // 16, tile_i16), dtype=torch.int16, generator=gen)
    suh = torch.where(torch.rand(k, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = (torch.randn(n, generator=gen) * 0.25).to(torch.float16)
    x = (torch.randn(m, k, generator=gen) * 0.5).to(torch.float16)

    # Reference dense dequantization using deepseek41/exl3.py
    w_nk = dequantize_mul1_linear(trellis, suh, svh, out_dtype=torch.float32)
    ref_y = x.float() @ w_nk.T

    # Runtime-equivalent 3-stage pipeline: had_r_128(suh) -> GEMM(Q) -> had_r_128(svh)
    had = Hadamard128Transform("cpu", persistent=False)
    h_ref = hadamard_128_matrix("cpu")
    assert torch.allclose((had.h128_fp16 / (128.0 ** 0.5)), h_ref, atol=1e-6)

    rot_x = torch.empty_like(x)
    had(x, rot_x, suh, None, 1.0)
    q_kn = dequantize_mul1_tiles(trellis)
    gemm_out = (rot_x.float() @ q_kn).to(torch.float16)
    out = torch.empty((m, n), dtype=torch.float16)
    had(gemm_out, out, None, svh, 1.0)

    # Tolerance reflects two FP16 intermediate roundings (rot_x and gemm_out).
    assert torch.allclose(out.float(), ref_y, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "device_id",
    [
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=188, product_name="RTX PRO 6000"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 0), sm_count=82, product_name="RTX PRO 4500"),
        DeviceIdentity(vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="NVIDIA GB10"),
    ],
    ids=["sm120-188sm", "sm120-82sm", "sm121-48sm"],
)
@pytest.mark.parametrize("codebook,bits", [
    ("mul1", 3),
    ("mul1", 3.5),
    ("mul1", 4),
    ("mul1", 5),
    ("mul1", 6),
    ("mcg", 4),
])
@pytest.mark.parametrize(
    "rows,in_f,out_f",
    [
        (1, 6656, 4096),      # decode q_proj / gate_proj TP1
        (1, 6656, 256),       # decode k_proj / v_proj TP1
        (1, 6656, 128),       # decode k_proj / v_proj TP2/TP4
        (16, 6656, 19968),    # verify mlp.gate_proj / up_proj TP1
        (128, 19968, 6656),   # prefill mlp.down_proj TP1
        (4096, 6656, 19968),  # max prefill chunk mlp.gate_proj TP1
        (1, 6656, 202112),    # decode lm_head TP1 (padded 202048 -> 202112)
        (16, 6656, 101120),   # verify lm_head TP2
        (64, 6656, 50560),    # scored_prefill lm_head TP4
    ],
)
def test_b12x_trellis_tuning_covers_muse_glimmer_shapes_on_sm120_and_sm121(
    device_id, codebook, bits, rows, in_f, out_f
):
    query = TrellisQuery(
        max_rows=rows,
        in_features=in_f,
        out_features=out_f,
        input_dtype="bfloat16",
        compute_dtype="float16",
        output_dtype="bfloat16",
        codebook=codebook,
        bits=bits,
        output_mode="provided",
        c_tmp_mode="provided",
        transform_mode="supplied",
        gemm_output_provided=True,
        input_f16_provided=True,
        rotated_f16_provided=True,
        output_f16_provided=True,
    )
    TUNING.validate_query(query, device_id)
    cfg = TUNING.default_config(query, device_id)
    TUNING.validate_config(query, cfg, device_id)
    c_tmp_elems = trellis_c_tmp_elements(rows, out_f, sms=device_id.sm_count)
    assert 0 < c_tmp_elems <= 8 * 1024 * 1024


def test_direct_weight_loader_trellis_slicing_and_zero_padding_parity(tmp_path: Path):
    """Verify DirectWeightLoader.load_trellis_linear_parts exact 128-aligned row/col slicing and TP padding."""
    gen = torch.Generator().manual_seed(99)
    k, n = 256, 384  # 2x128 input, 3x128 output
    bits = 3.5
    tile_i16 = exl3_tile_i16(bits, codebook="mul1")
    trellis = torch.randint(-32768, 32768, (k // 16, n // 16, tile_i16), dtype=torch.int16, generator=gen)
    suh = torch.where(torch.rand(k, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = (torch.randn(n, generator=gen) * 0.2).to(torch.float16)
    mul1 = _u32_to_i32_tensor(EXL3_MUL1_SENTINEL)

    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "proj.trellis": trellis,
        "proj.suh": suh,
        "proj.svh": svh,
        "proj.mul1": mul1,
    }
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Test"]}))
    total_size = sum(t.nbytes for t in tensors.values())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {k_name: shard_name for k_name in tensors}})
    )
    manifest = inspect_indexed_checkpoint(tmp_path)

    full_w = dequantize_mul1_linear(trellis, suh, svh, out_dtype=torch.float32)

    class _CpuSession:
        def flush(self):
            pass

    loader = DirectWeightLoader(manifest, torch.device("cpu"))
    loader._sources = tensors
    loader._session = _CpuSession()
    loader._copy = lambda dst, src, **_kw: dst.copy_(src)

    assert detect_exl3_codebook(loader._sources, "proj") == "mul1"
    assert exl3_linear_dims(trellis.shape, suh.shape, svh.shape) == (n, k, 3.5)

    # Row slice [128, 384) padded to 384 (256 real + 128 zero-padded rows)
    t_row, suh_row, svh_row, cb_row, _ = loader.load_trellis_linear_parts(
        "proj", rows=(128, 384), pad_rows_to=384, temporary=True
    )
    assert cb_row == "mul1"
    assert t_row.shape == (16, 24, tile_i16)
    assert svh_row.shape == (384,)
    assert torch.all(svh_row[256:] == 0)
    w_row = dequantize_mul1_linear(t_row, suh_row, svh_row, out_dtype=torch.float32)
    assert torch.allclose(w_row[:256], full_w[128:384], atol=1e-5)
    assert torch.all(w_row[256:] == 0)

    # Column slice [128, 256)
    t_col, suh_col, svh_col, _, _ = loader.load_trellis_linear_parts(
        "proj", columns=(128, 256), temporary=True
    )
    w_col = dequantize_mul1_linear(t_col, suh_col, svh_col, out_dtype=torch.float32)
    assert torch.allclose(w_col, full_w[:, 128:256], atol=1e-5)

    # Unaligned slices must fail closed
    with pytest.raises(ValueError, match="align to 128"):
        loader.load_trellis_linear_parts("proj", rows=(64, 256), temporary=True)
    with pytest.raises(ValueError, match="align to 128"):
        loader.load_trellis_linear_parts("proj", columns=(0, 192), temporary=True)
    with pytest.raises(ValueError, match="pad_rows_to"):
        loader.load_trellis_linear_parts("proj", rows=(0, 256), pad_rows_to=320, temporary=True)
