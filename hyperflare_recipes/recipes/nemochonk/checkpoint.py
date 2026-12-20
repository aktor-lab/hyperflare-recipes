# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Indexed checkpoint inspection for NemoChonk Flash 422B EXL3 and optional Mia MTP snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from ignition.preparation.checkpoint import IndexedCheckpoint, _parse_json, _read_header

from .config import NemoChonkConfig, _find_quantization_path, load_nemochonk_config
from .schema import validate_tensor_inventory


@dataclass(frozen=True)
class NemoChonkCheckpoint(IndexedCheckpoint):
    """Checkpoint index and any locally available safetensors shard headers."""

    config: NemoChonkConfig
    quantization: Mapping[str, Any]
    weight_map: Mapping[str, str]
    index_filename: str
    complete: bool
    has_mtp: bool = False
    mtp_complete: bool = False

    @property
    def index_path(self) -> Path:
        return self.snapshot / self.index_filename

    @property
    def metadata_only(self) -> bool:
        return not self.tensors


def _resolve_shard_path(
    root: Path,
    shard_name: str,
    extra_roots: tuple[Path, ...],
    *,
    remote=None,
) -> Path | None:
    if remote is not None and shard_name in remote.files:
        return root / shard_name
    direct = root / shard_name
    if direct.is_file():
        return direct
    for alt in extra_roots:
        candidate = alt / shard_name if alt.is_dir() else (alt if alt.name == shard_name else None)
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def inspect_nemochonk_checkpoint(
    snapshot: str | Path,
    *,
    include_mtp: bool | None = None,
    mtp_path: str | Path | None = None,
) -> NemoChonkCheckpoint:
    """Inspect real metadata and every locally available or remote-proxied shard without CUDA.

    Supports both base-only snapshots (150,051 tensors) and base+MTP snapshots
    (152,123 tensors, either merged into one directory or overlaid with an
    explicit ``mtp_path`` pointing to the Mia ``model-mtp.safetensors`` file or
    directory). A metadata-only or partial-shard snapshot is valid for planning
    and single-block weight parity; full model loading requires all referenced
    shards to exist locally or via Ignition's active remote checkpoint owner.
    """
    from ignition.preparation.checkpoint_source import source_for

    root = Path(snapshot).expanduser().absolute()
    remote = source_for(root)
    extra_roots: list[Path] = []
    if mtp_path is not None:
        extra_roots.append(Path(mtp_path).expanduser().absolute())
    elif (root.parent / "quantization_config.json").is_file() and not (root / "quantization_config.json").is_file():
        # Supporting direct inspection of a metadata subdirectory such as .../mtp/.
        extra_roots.append(root.parent)

    config = load_nemochonk_config(root, include_mtp=include_mtp, mtp_path=mtp_path)
    index_filename = "model.safetensors.index.json"
    index_path = root / index_filename
    if not index_path.is_file():
        raise ValueError(f"{root}: missing {index_filename}")
    index = _parse_json(index_path.read_bytes(), index_filename)
    raw_weight_map = index.get("weight_map")
    if not isinstance(raw_weight_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw_weight_map.items()
    ):
        raise ValueError(f"{index_path}: weight_map must map tensor names to shard names")
    weight_map: dict[str, str] = dict(raw_weight_map)

    # Overlay sidecar MTP index or safetensors file when mtp_path is given explicitly.
    if mtp_path is not None and config.mtp is not None:
        mtp_target = Path(mtp_path).expanduser().absolute()
        if mtp_target.is_dir():
            sidecar_idx = mtp_target / "model.safetensors.index.json"
            if sidecar_idx.is_file():
                sidecar_map = _parse_json(sidecar_idx.read_bytes(), sidecar_idx.name).get("weight_map", {})
                for k, v in sidecar_map.items():
                    if k.startswith("mtp_"):
                        weight_map[k] = v
            else:
                mtp_file = mtp_target / "model-mtp.safetensors"
                if not mtp_file.is_file():
                    raise ValueError(f"{mtp_target}: missing model-mtp.safetensors or index")
                _, entries = _read_header(mtp_file, mtp_file.name)
                for k in entries:
                    weight_map[k] = mtp_file.name
        else:
            if not mtp_target.is_file():
                raise ValueError(f"{mtp_target}: MTP safetensors file does not exist")
            _, entries = _read_header(mtp_target, mtp_target.name)
            for k in entries:
                weight_map[k] = mtp_target.name

    has_mtp = config.mtp is not None
    if not has_mtp:
        weight_map = {k: v for k, v in weight_map.items() if not k.startswith("mtp_")}

    quant_path = _find_quantization_path(root)
    quantization = _parse_json(quant_path.read_bytes(), quant_path.name)
    validate_tensor_inventory(config, quantization, weight_map, include_mtp=has_mtp)

    shard_names = sorted(set(weight_map.values()))
    tensors = {}
    shards = []
    extra_tuple = tuple(extra_roots)
    for shard_name in shard_names:
        shard_path = _resolve_shard_path(root, shard_name, extra_tuple, remote=remote)
        if shard_path is None:
            continue
        # Store relative-or-absolute shard filename so weight loaders resolve it cleanly.
        try:
            rel_name = str(shard_path.relative_to(root))
        except ValueError:
            rel_name = str(shard_path)
        record, entries = _read_header(shard_path, rel_name)
        for name in entries:
            if not has_mtp and name.startswith("mtp_"):
                continue
            if name in tensors:
                raise ValueError(f"duplicate tensor across shards: {name}")
            if weight_map.get(name) != shard_name:
                raise ValueError(f"index/shard mismatch for {name}: found in {shard_name}")
        filtered_entries = (
            entries if has_mtp else {k: v for k, v in entries.items() if not k.startswith("mtp_")}
        )
        tensors.update(filtered_entries)
        shards.append(record)

    unknown = sorted(tensors.keys() - weight_map.keys())
    if unknown:
        raise ValueError(f"shard headers contain unindexed tensors: {unknown[:3]}")
    complete = len(shards) == len(shard_names) and tensors.keys() == weight_map.keys()
    mtp_keys = {k for k in weight_map if k.startswith("mtp_")}
    mtp_complete = bool(mtp_keys) and mtp_keys.issubset(tensors.keys())
    validate_tensor_inventory(config, quantization, weight_map, tensors, include_mtp=has_mtp)
    if complete and mtp_path is None:
        declared = index.get("metadata", {}).get("total_size")
        payload = sum(tensor.nbytes for tensor in tensors.values())
        if declared is not None and declared != payload:
            raise ValueError(f"{index_filename}: total_size {declared} does not equal payload bytes {payload}")
    return NemoChonkCheckpoint(
        snapshot=root,
        tensors=MappingProxyType(tensors),
        shards=tuple(shards),
        config=config,
        quantization=quantization,
        weight_map=MappingProxyType(weight_map),
        index_filename=index_filename,
        complete=complete,
        has_mtp=has_mtp,
        mtp_complete=mtp_complete,
    )


def validate_checkpoint_inventory(manifest: NemoChonkCheckpoint, *, require_complete: bool = False) -> dict[str, int]:
    """Revalidate a manifest and optionally require all indexed shard headers."""
    if require_complete and not manifest.complete:
        raise ValueError(f"{manifest.snapshot}: complete safetensors shards are required")
    return validate_tensor_inventory(
        manifest.config,
        manifest.quantization,
        manifest.weight_map,
        manifest.tensors,
        include_mtp=manifest.has_mtp,
    )


__all__ = ["NemoChonkCheckpoint", "inspect_nemochonk_checkpoint", "validate_checkpoint_inventory"]
