# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete tensor schema for the NemoChonk Flash 422B EXL3 backbone and optional Mia MTP drafter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from .config import NemoChonkConfig

EXL3_MUL1_SENTINEL = 0x83DCD12D
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I16": 2, "I32": 4, "U8": 1}


@dataclass(frozen=True)
class TensorSpec:
    """Expected storage dtype and shape, with logical geometry for EXL3 linears."""

    dtype: str
    shape: tuple[int, ...]
    logical_shape: tuple[int, int] | None = None
    bits: float | None = None

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _DTYPE_BYTES[self.dtype]


def _put(specs: dict[str, TensorSpec], name: str, dtype: str, shape: tuple[int, ...], **kwargs) -> None:
    if name in specs:
        raise ValueError(f"duplicate expected tensor {name}")
    specs[name] = TensorSpec(dtype, tuple(shape), **kwargs)


def _exl3_bits(storage: Mapping[str, Any], prefix: str) -> float:
    entry = storage.get(prefix)
    if not isinstance(entry, Mapping) or entry.get("quant_format") != "exl3":
        raise ValueError(f"{prefix}: missing EXL3 tensor_storage declaration")
    bits = entry.get("bits_per_weight")
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        raise ValueError(f"{prefix}: invalid EXL3 bits_per_weight {bits!r}")
    value = float(bits)
    if not math.isfinite(value) or not 0 < value <= 8 or not float(value * 2).is_integer():
        raise ValueError(f"{prefix}: unsupported EXL3 bits_per_weight {bits!r}")
    multiplier = entry.get("mul1_multiplier")
    if multiplier != EXL3_MUL1_SENTINEL:
        raise ValueError(
            f"{prefix}: expected MUL1 multiplier {EXL3_MUL1_SENTINEL:#x}, got {multiplier!r}"
        )
    return value


def _add_exl3(
    specs: dict[str, TensorSpec],
    storage: Mapping[str, Any],
    prefix: str,
    out_dim: int,
    in_dim: int,
) -> None:
    if out_dim % 128 or in_dim % 128:
        raise ValueError(f"{prefix}: EXL3 logical shape {(out_dim, in_dim)} is not divisible by 128")
    bits = _exl3_bits(storage, prefix)
    tile_i16 = 16 * int(bits) if float(bits).is_integer() else 8 * int(bits * 2)
    logical_shape = (out_dim, in_dim)
    _put(specs, f"{prefix}.suh", "F16", (in_dim,), logical_shape=logical_shape, bits=bits)
    _put(specs, f"{prefix}.svh", "F16", (out_dim,), logical_shape=logical_shape, bits=bits)
    _put(specs, f"{prefix}.mul1", "I32", (), logical_shape=logical_shape, bits=bits)
    _put(
        specs,
        f"{prefix}.trellis",
        "I16",
        (in_dim // 16, out_dim // 16, tile_i16),
        logical_shape=logical_shape,
        bits=bits,
    )


def _add_dense(specs: dict[str, TensorSpec], name: str, dtype: str, shape: tuple[int, ...]) -> None:
    _put(specs, name, dtype, shape)


def _add_wide_residual(specs: dict[str, TensorSpec], prefix: str, residuals: int) -> None:
    _add_dense(specs, f"{prefix}.reader.read_logit", "BF16", (residuals,))
    _add_dense(specs, f"{prefix}.writer.write_logit", "BF16", (residuals,))
    _add_dense(specs, f"{prefix}.writer.discount.retention_logit", "BF16", (residuals,))


def expected_mtp_tensor_specs(config: NemoChonkConfig) -> dict[str, TensorSpec]:
    """Return expected name, dtype, and shape of every Mia BF16+MXFP4 MTP tensor."""
    if config.mtp is None:
        return {}
    specs: dict[str, TensorSpec] = {}
    mtp = config.mtp
    dim = config.dim
    moe = config.moe
    mtp_dsa = mtp.dsa if mtp.dsa is not None else config.dsa

    _add_dense(specs, "mtp_norm.weight", "BF16", (dim,))
    if mtp.norm_strategy == "megatron":
        _add_dense(specs, "mtp_norm_e.weight", "BF16", (dim,))
        _add_dense(specs, "mtp_norm_h.weight", "BF16", (dim,))
    _add_dense(specs, "mtp_linear.weight", "BF16", (dim, 2 * dim))

    q_dim = config.n_heads * config.head_dim
    kv_dim = config.n_kv_heads * config.head_dim
    for layer_idx in range(mtp.n_layers):
        lp = f"mtp_layers.{layer_idx}"
        _add_dense(specs, f"{lp}.attention_norm.weight", "BF16", (dim,))
        attn = f"{lp}.attention"
        _add_dense(specs, f"{attn}.wq.weight", "BF16", (q_dim, dim))
        _add_dense(specs, f"{attn}.wk.weight", "BF16", (kv_dim, dim))
        _add_dense(specs, f"{attn}.wv.weight", "BF16", (kv_dim, dim))
        _add_dense(specs, f"{attn}.wo.weight", "BF16", (dim, q_dim))

        idx = f"{attn}.indexer"
        _add_dense(specs, f"{idx}.q_input_norm.weight", "BF16", (dim,))
        _add_dense(specs, f"{idx}.q_input_norm.bias", "BF16", (dim,))
        _add_dense(specs, f"{idx}.k_norm.weight", "BF16", (mtp_dsa.head_dim,))
        _add_dense(specs, f"{idx}.k_norm.bias", "BF16", (mtp_dsa.head_dim,))
        _add_dense(specs, f"{idx}.wk.weight", "BF16", (mtp_dsa.head_dim, dim))
        _add_dense(specs, f"{idx}.weights_proj.weight", "BF16", (mtp_dsa.n_heads, dim))
        _add_dense(specs, f"{idx}.wq_b.weight", "BF16", (mtp_dsa.n_heads * mtp_dsa.head_dim, dim))

        _add_dense(specs, f"{lp}.ffn_norm.weight", "BF16", (dim,))
        if mtp.is_moe:
            if mtp.shortcut_moe:
                _add_dense(specs, f"{lp}.shortcut_moe_pre_norm.weight", "BF16", (dim,))
            _add_dense(specs, f"{lp}.gate.weight", "BF16", (moe.num_experts, dim))
            if moe.use_load_balancing_bias:
                _add_dense(specs, f"{lp}.router_biases", "F32", (moe.num_experts,))
            _add_dense(specs, f"{lp}.routed_expert_down_proj.weight", "BF16", (moe.expert_latent_dim, dim))
            if moe.expert_latent_rms_norm:
                _add_dense(specs, f"{lp}.routed_expert_norm.weight", "BF16", (moe.expert_latent_dim,))
            _add_dense(specs, f"{lp}.routed_expert_up_proj.weight", "BF16", (dim, moe.expert_latent_dim))
            _add_dense(specs, f"{lp}.shared_experts.w1.weight", "BF16", (moe.shared_intermediate_dim, dim))
            _add_dense(specs, f"{lp}.shared_experts.w2.weight", "BF16", (dim, moe.shared_intermediate_dim))
            for expert in range(moe.num_experts):
                ep = f"{lp}.experts.{expert}"
                _add_dense(specs, f"{ep}.w1.weight", "U8", (moe.expert_hidden_dim, moe.expert_latent_dim // 2))
                _add_dense(specs, f"{ep}.w1.weight_scale", "U8", (moe.expert_hidden_dim, moe.expert_latent_dim // 32))
                _add_dense(specs, f"{ep}.w2.weight", "U8", (moe.expert_latent_dim, moe.expert_hidden_dim // 2))
                _add_dense(specs, f"{ep}.w2.weight_scale", "U8", (moe.expert_latent_dim, moe.expert_hidden_dim // 32))
        else:
            _add_dense(specs, f"{lp}.ffn.ffn.w1.weight", "BF16", (config.hidden_dim, dim))
            _add_dense(specs, f"{lp}.ffn.ffn.w2.weight", "BF16", (dim, config.hidden_dim))
    return specs


def expected_tensor_specs(
    config: NemoChonkConfig,
    quantization: Mapping[str, Any] | None = None,
    *,
    include_mtp: bool | None = None,
) -> dict[str, TensorSpec]:
    """Return the expected name, dtype, and storage shape of every checkpoint tensor."""
    quant = config.exl3.tensor_storage if quantization is None else quantization
    storage = quant.get("tensor_storage", quant)
    if not isinstance(storage, Mapping):
        raise ValueError("EXL3 quantization requires a tensor_storage mapping")
    specs: dict[str, TensorSpec] = {}
    dim = config.dim
    residuals = config.wide_residual.num_residuals
    _add_dense(specs, "tok_embeddings.weight", "BF16", (config.vocab_size, dim))
    _add_dense(specs, "wide_residual_readout.read_logit", "BF16", (residuals,))
    _add_dense(specs, "norm.weight", "BF16", (dim,))
    _add_exl3(specs, storage, "output", config.vocab_size, dim)

    gdp = config.gdp
    dsa = config.dsa
    moe = config.moe
    for block in config.blocks:
        mp = block.mixer_prefix
        _add_dense(specs, f"{mp}.attention_norm.weight", "BF16", (dim,))
        _add_wide_residual(specs, f"{mp}.attention_connection", residuals)
        attn = f"{mp}.attention"
        if block.is_gdp:
            _add_exl3(specs, storage, f"{attn}.wq", gdp.q_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wk", gdp.k_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wv", gdp.v_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wo_gate", gdp.output_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wo", dim, gdp.output_dim)
            _add_dense(specs, f"{attn}.w_decay.weight", "F16", (gdp.decay_dim, dim))
            _add_dense(specs, f"{attn}.w_beta.weight", "F16", (gdp.beta_dim, dim))
            _add_dense(specs, f"{attn}.q_conv1d.weight", "BF16", (gdp.q_dim, gdp.conv_kernel_size))
            _add_dense(specs, f"{attn}.k_conv1d.weight", "BF16", (gdp.k_dim, gdp.conv_kernel_size))
            _add_dense(specs, f"{attn}.v_conv1d.weight", "BF16", (gdp.v_dim, gdp.conv_kernel_size))
            _add_dense(specs, f"{attn}.decay.A_log", "BF16", (gdp.n_v_heads,))
            _add_dense(specs, f"{attn}.decay.dt_bias", "BF16", (gdp.n_v_heads,))
            _add_dense(specs, f"{attn}.o_norm.weight", "BF16", (gdp.output_dim,))
        else:
            q_dim = config.n_heads * config.head_dim
            kv_dim = config.n_kv_heads * config.head_dim
            _add_exl3(specs, storage, f"{attn}.wq", q_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wk", kv_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wv", kv_dim, dim)
            _add_exl3(specs, storage, f"{attn}.wo", dim, q_dim)
            if block.has_indexer:
                idx = f"{attn}.indexer"
                _add_dense(specs, f"{idx}.q_input_norm.weight", "F16", (dim,))
                _add_dense(specs, f"{idx}.q_input_norm.bias", "F16", (dim,))
                _add_dense(specs, f"{idx}.k_norm.weight", "F16", (dsa.head_dim,))
                _add_dense(specs, f"{idx}.k_norm.bias", "F16", (dsa.head_dim,))
                _add_dense(specs, f"{idx}.wk.weight", "F16", (dsa.head_dim, dim))
                _add_dense(specs, f"{idx}.weights_proj.weight", "F16", (dsa.n_heads, dim))
                _add_exl3(specs, storage, f"{idx}.wq_b", dsa.n_heads * dsa.head_dim, dim)

        if not block.has_ffn:
            continue
        fp = block.ffn_prefix
        assert fp is not None
        _add_dense(specs, f"{fp}.ffn_norm.weight", "BF16", (dim,))
        _add_wide_residual(specs, f"{fp}.ffn_connection", residuals)
        if block.is_dense_ffn:
            _add_exl3(specs, storage, f"{fp}.ffn.ffn.w1", config.hidden_dim, dim)
            _add_exl3(specs, storage, f"{fp}.ffn.ffn.w2", dim, config.hidden_dim)
            continue

        if block.has_shortcut_moe:
            _add_dense(specs, f"{fp}.shortcut_moe_reader.read_logit", "BF16", (residuals,))
            _add_dense(specs, f"{fp}.shortcut_moe_pre_norm.weight", "BF16", (dim,))
        _add_dense(specs, f"{fp}.gate.weight", "F16", (moe.num_experts, dim))
        if moe.use_load_balancing_bias:
            _add_dense(specs, f"{fp}.router_biases", "F32", (moe.num_experts,))
        _add_exl3(specs, storage, f"{fp}.routed_expert_down_proj", moe.expert_latent_dim, dim)
        if moe.expert_latent_rms_norm:
            _add_dense(specs, f"{fp}.routed_expert_norm.weight", "BF16", (moe.expert_latent_dim,))
        _add_exl3(specs, storage, f"{fp}.routed_expert_up_proj", dim, moe.expert_latent_dim)
        _add_exl3(specs, storage, f"{fp}.shared_experts.w1", moe.shared_intermediate_dim, dim)
        _add_exl3(specs, storage, f"{fp}.shared_experts.w2", dim, moe.shared_intermediate_dim)
        for expert in range(moe.num_experts):
            ep = f"{fp}.experts.{expert}"
            _add_exl3(specs, storage, f"{ep}.w1", moe.expert_hidden_dim, moe.expert_latent_dim)
            _add_exl3(specs, storage, f"{ep}.w2", moe.expert_latent_dim, moe.expert_hidden_dim)

    add_mtp = (config.mtp is not None) if include_mtp is None else bool(include_mtp)
    if add_mtp:
        for name, spec in expected_mtp_tensor_specs(config).items():
            if name in specs:
                raise ValueError(f"duplicate expected tensor {name}")
            specs[name] = spec
    return specs


def validate_tensor_inventory(
    config: NemoChonkConfig,
    quantization: Mapping[str, Any],
    weight_map: Mapping[str, str],
    tensors: Mapping[str, Any] | None = None,
    *,
    include_mtp: bool | None = None,
) -> dict[str, int]:
    """Fail closed on missing, extra, or mismatched real checkpoint tensors."""
    add_mtp = (config.mtp is not None) if include_mtp is None else bool(include_mtp)
    expected = expected_tensor_specs(config, quantization, include_mtp=add_mtp)
    actual_names = {
        name for name in weight_map if add_mtp or not name.startswith("mtp_")
    }
    missing = sorted(actual_names - expected.keys())
    extra = sorted(expected.keys() - actual_names)
    if missing or extra:
        raise ValueError(
            f"NemoChonk tensor inventory mismatch: unexpected={len(missing)} ({missing[:3]}), "
            f"missing={len(extra)} ({extra[:3]})"
        )

    storage = quantization.get("tensor_storage", quantization)
    stored = {
        name: metadata
        for entry in storage.values()
        if isinstance(entry, Mapping)
        for name, metadata in entry.get("stored_tensors", {}).items()
    }
    unknown_stored = sorted(stored.keys() - expected.keys())
    if unknown_stored:
        raise ValueError(f"quantization_config.json contains unknown tensors: {unknown_stored[:3]}")
    mismatches: list[str] = []
    dtype_map = {
        "bfloat16": "BF16",
        "float16": "F16",
        "float32": "F32",
        "int16": "I16",
        "int32": "I32",
        "uint8": "U8",
    }
    for name, metadata in stored.items():
        spec = expected[name]
        shape = tuple(metadata.get("shape", ()))
        dtype = metadata.get("torch_dtype", metadata.get("dtype"))
        dtype_name = dtype_map.get(dtype, dtype)
        if shape != spec.shape or dtype_name != spec.dtype:
            mismatches.append(f"{name}: expected {spec.dtype} {spec.shape}, got {dtype_name} {shape}")
    if tensors:
        for name, metadata in tensors.items():
            if name not in expected:
                continue
            spec = expected[name]
            if metadata.dtype != spec.dtype or tuple(metadata.shape) != spec.shape:
                mismatches.append(
                    f"{name}: expected {spec.dtype} {spec.shape}, got {metadata.dtype} {tuple(metadata.shape)}"
                )
    if mismatches:
        raise ValueError("NemoChonk tensor dtype/shape mismatch: " + "; ".join(mismatches[:5]))
    mtp_count = sum(1 for name in expected if name.startswith("mtp_"))
    return {
        "total": len(expected),
        "backbone": len(expected) - mtp_count,
        "mtp": mtp_count,
        "quantization_metadata": len(stored),
        "index_only": len(expected) - len(stored),
        "headers": len(tensors or ()),
        "exl3_planes": sum(spec.logical_shape is not None for spec in expected.values()),
    }


__all__ = [
    "EXL3_MUL1_SENTINEL",
    "TensorSpec",
    "expected_mtp_tensor_specs",
    "expected_tensor_specs",
    "validate_tensor_inventory",
]
