# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk Flash 422B EXL3 recipe for the Mistral 5 text and optional Mia MTP architecture."""

from .checkpoint import NemoChonkCheckpoint, inspect_nemochonk_checkpoint, validate_checkpoint_inventory
from .config import Exl3Config, NemoChonkConfig, load_nemochonk_config
from .memory import (
    DEFAULT_UMA_LIMIT_BYTES,
    GIB,
    RankUmaBudget,
    execution_dense_overhead_bytes,
    expert_partition,
    rank_uma_budget,
    resident_tensor_bytes,
    tensor_parallel_axis,
)
from .recipe import RECIPE, MtpSidecarParameters, NemoChonkParameters
from .schema import (
    EXL3_MUL1_SENTINEL,
    TensorSpec,
    expected_mtp_tensor_specs,
    expected_tensor_specs,
    validate_tensor_inventory,
)

__all__ = [
    "DEFAULT_UMA_LIMIT_BYTES",
    "EXL3_MUL1_SENTINEL",
    "Exl3Config",
    "GIB",
    "MtpSidecarParameters",
    "NemoChonkCheckpoint",
    "NemoChonkConfig",
    "NemoChonkParameters",
    "RECIPE",
    "RankUmaBudget",
    "TensorSpec",
    "execution_dense_overhead_bytes",
    "expected_mtp_tensor_specs",
    "expected_tensor_specs",
    "expert_partition",
    "inspect_nemochonk_checkpoint",
    "load_nemochonk_config",
    "rank_uma_budget",
    "resident_tensor_bytes",
    "tensor_parallel_axis",
    "validate_checkpoint_inventory",
    "validate_tensor_inventory",
]
