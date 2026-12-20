# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing for the NemoChonk Flash 422B EXL3 text and optional MTP checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping

from hyperflare_recipes.recipes.mistral5.config import Mistral5Config


@dataclass(frozen=True)
class Exl3Config:
    """EXL3 quantization declaration stored beside the Mistral 5 parameters."""

    version: str
    bits: float
    head_bits: int
    codebook: str
    out_scales: str
    tensor_storage: Mapping[str, Any]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Exl3Config:
        if raw.get("quant_method") != "exl3":
            raise ValueError(f"NemoChonk checkpoint requires quant_method='exl3', got {raw.get('quant_method')!r}")
        version = raw.get("version")
        if not isinstance(version, str) or not version:
            raise ValueError("NemoChonk EXL3 config requires a nonempty version")
        bits = raw.get("bits", raw.get("avg_bits"))
        if isinstance(bits, bool) or not isinstance(bits, (int, float)) or not math.isfinite(float(bits)) or float(bits) <= 0:
            raise ValueError(f"NemoChonk EXL3 bits must be a positive finite number, got {bits!r}")
        head_bits = raw.get("head_bits")
        if type(head_bits) is not int or head_bits <= 0:
            raise ValueError(f"NemoChonk EXL3 head_bits must be a positive integer, got {head_bits!r}")
        codebook = raw.get("codebook")
        if codebook != "mul1":
            raise ValueError(f"NemoChonk EXL3 requires codebook='mul1', got {codebook!r}")
        out_scales = raw.get("out_scales")
        if out_scales not in (None, "auto", "always", "never"):
            raise ValueError(f"Unsupported NemoChonk EXL3 out_scales setting: {out_scales!r}")
        storage = raw.get("tensor_storage")
        if not isinstance(storage, Mapping):
            raise ValueError("NemoChonk EXL3 config requires a tensor_storage mapping")
        return cls(
            version=version,
            bits=float(bits),
            head_bits=head_bits,
            codebook=codebook,
            out_scales=out_scales,
            tensor_storage=storage,
        )


@dataclass(frozen=True)
class NemoChonkConfig(Mistral5Config):
    """Mistral 5 text geometry plus the EXL3 storage declaration and optional MTP config.

    The base 422B EXL3 checkpoint holds only text backbone tensors. When Mia's
    lossless BF16+MXFP4 3-token MoE MTP drafter (``model-mtp.safetensors``) is
    indexed in the snapshot or supplied as a sidecar directory/file, ``mtp`` is
    populated with ``shortcut_moe=False`` (matching the 2,072-tensor drafter
    which omits ``mtp_layers.0.shortcut_moe_pre_norm.weight``). Vision remains
    disabled because the EXL3 checkpoint omits Pixtral vision tensors.
    """

    exl3: Exl3Config


def _find_quantization_path(root: Path) -> Path:
    candidate = root / "quantization_config.json"
    if candidate.is_file():
        return candidate
    parent_candidate = root.parent / "quantization_config.json"
    if parent_candidate.is_file():
        return parent_candidate
    raise FileNotFoundError(f"missing quantization_config.json in {root}")


def _index_has_mtp_keys(root: Path) -> tuple[bool, bool]:
    """Return ``(has_mtp, has_shortcut_norm)`` from ``model.safetensors.index.json``."""
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        has_mtp_file = (root / "model-mtp.safetensors").is_file()
        return has_mtp_file, False
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping):
        return False, False
    has_mtp = any(isinstance(k, str) and k.startswith("mtp_") for k in weight_map)
    has_shortcut = "mtp_layers.0.shortcut_moe_pre_norm.weight" in weight_map
    return has_mtp, has_shortcut


def load_nemochonk_config(
    snapshot: str | Path,
    *,
    include_mtp: bool | None = None,
    mtp_path: str | Path | None = None,
) -> NemoChonkConfig:
    """Parse ``params.json`` and ``quantization_config.json`` without loading tensors.

    When ``include_mtp`` is ``None``, MTP is enabled if ``mtp_path`` is given or
    if ``model.safetensors.index.json`` in ``snapshot`` indexes ``mtp_*`` keys.
    Pass ``include_mtp=False`` to force a base-only configuration or
    ``include_mtp=True`` to require the ``mtp`` section from ``params.json``.
    """
    root = Path(snapshot)
    if not root.is_dir():
        root = root.parent
    raw = json.loads((root / "params.json").read_text(encoding="utf-8"))
    quant_path = _find_quantization_path(root)
    quant_raw = json.loads(quant_path.read_text(encoding="utf-8"))
    exl3 = Exl3Config.from_dict(quant_raw)

    config_path = root / "config.json"
    if config_path.is_file():
        config_raw = json.loads(config_path.read_text(encoding="utf-8"))
        if config_raw.get("model_type") != "mistral_large5":
            raise ValueError(
                f"NemoChonk config.json requires model_type='mistral_large5', got {config_raw.get('model_type')!r}"
            )
        for key, param_key in (("hidden_size", "dim"), ("vocab_size", "vocab_size"), ("n_routed_experts", None)):
            if key in config_raw:
                expected = raw["moe"]["num_experts"] if param_key is None else raw[param_key]
                if config_raw[key] != expected:
                    raise ValueError(
                        f"config.json {key}={config_raw[key]!r} disagrees with params.json value {expected!r}"
                    )
        config_quant = config_raw.get("quantization_config")
        if config_quant is not None:
            if config_quant.get("quant_method") != "exl3" or config_quant.get("codebook") != "mul1":
                raise ValueError("config.json and quantization_config.json declare different quantization formats")
            if config_quant.get("head_bits") != exl3.head_bits:
                raise ValueError("config.json and quantization_config.json declare different EXL3 head bitrates")

    index_has_mtp, index_has_shortcut = _index_has_mtp_keys(root)
    if mtp_path is not None:
        mtp_root = Path(mtp_path)
        if mtp_root.is_dir():
            sidecar_has_mtp, sidecar_has_shortcut = _index_has_mtp_keys(mtp_root)
            index_has_mtp = index_has_mtp or sidecar_has_mtp or (mtp_root / "model-mtp.safetensors").is_file()
            index_has_shortcut = index_has_shortcut or sidecar_has_shortcut
        else:
            index_has_mtp = True

    enable_mtp = index_has_mtp if include_mtp is None else bool(include_mtp)
    base_raw = dict(raw)
    if enable_mtp:
        mtp_raw = raw.get("mtp")
        if not isinstance(mtp_raw, Mapping):
            raise ValueError(f"{root}: MTP enabled but params.json lacks an 'mtp' declaration")
        mtp_copy = dict(mtp_raw)
        if "shortcut_moe" not in mtp_copy:
            mtp_copy["shortcut_moe"] = bool(index_has_shortcut)
        base_raw["mtp"] = mtp_copy
    else:
        base_raw["mtp"] = None
    base_raw["vision_encoder"] = None
    base_raw.pop("quantization", None)
    base = Mistral5Config.from_dict(base_raw)
    values = {field.name: getattr(base, field.name) for field in fields(Mistral5Config)}
    return NemoChonkConfig(**values, exl3=exl3)


__all__ = ["Exl3Config", "NemoChonkConfig", "load_nemochonk_config"]
