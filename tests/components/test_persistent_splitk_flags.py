# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for per-call persistent split-K flag ownership and gating."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import bf16_gemv, blockscaled, wo_projection

from hyperflare_recipes.components import (
    attention_output,
    dspark,
    expert_overlap,
    linear,
    projection_overlap,
    sm103_projection,
)
from hyperflare_recipes.fixtures import blockscaled_gemm as bs_fixtures
from hyperflare_recipes.recipes.glm53 import mla as glm53_mla
from hyperflare_recipes.recipes.kimi3 import decoder as kimi3_decoder
from hyperflare_recipes.recipes.qwen38 import qsa_sharded
from ignition.preparation import persistent as persistent_mod


class _FakePlan:
    def __init__(self, handle: int, state, *, component_id: str = "gemm.blockscaled", scratch_nbytes: int = 0):
        self.handle = handle
        self.prepared = state
        self._prepared = state
        self.component_id = component_id
        self._scratch_nbytes = scratch_nbytes

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=self._scratch_nbytes)


def _cuda_device_stub():
    return SimpleNamespace(type="cuda", index=0)


def test_pack_and_ensure_persistent_flags_are_idempotent_and_preserve_order():
    t0 = torch.zeros(32, dtype=torch.uint32)
    t2 = torch.zeros(64, dtype=torch.uint32)
    packed, indices = linear.pack_persistent_flags((t0, None, t2, None))
    assert packed == [t0, t2]
    assert indices == [0, -1, 1, -1]

    empty_packed, empty_indices = linear.pack_persistent_flags((None, None))
    assert empty_packed == []
    assert empty_indices == [-1, -1]

    calls = [0]

    class _Proj:
        def __init__(self):
            self.plan = SimpleNamespace(prepared=object())
            self.persistent_flags = None

        def _finalize_persistent_flags(self):
            calls[0] += 1
            self.persistent_flags = t0

    proj = _Proj()
    assert linear.ensure_persistent_flags(proj) is t0
    assert linear.ensure_persistent_flags(proj) is t0
    assert calls[0] == 1

    # Unprepared plan does not attempt premature finalization.
    unprepared = _Proj()
    unprepared.plan = SimpleNamespace(prepared=None, _prepared=None)
    assert linear.ensure_persistent_flags(unprepared) is None
    assert calls[0] == 1


def test_wo_projection_finalize_allocates_distinct_persistent_zeros_and_forwards_flags(monkeypatch):
    allocated = []

    def fake_persistent_zeros(shape, dtype, device):
        tensor = torch.zeros(shape, dtype=dtype)
        allocated.append((tuple(shape), dtype, device, tensor))
        return tensor

    monkeypatch.setattr(persistent_mod, "persistent_zeros", fake_persistent_zeros)
    monkeypatch.setattr(
        wo_projection,
        "allocate_persistent_flags",
        lambda plan, *, device=None: (
            torch.zeros(32, dtype=torch.uint32),
            torch.zeros(48, dtype=torch.uint32),
        ),
        raising=False,
    )

    shared_plan = _FakePlan(77, SimpleNamespace())
    dev = _cuda_device_stub()

    def make_instance(*, inv_rope: bool = False, fused_inv_rope: bool = False, prequantized: bool = False):
        op = object.__new__(attention_output.PreparedGroupedOutputProjection)
        op.plan = shared_plan
        op.device = dev
        op.prequantized = prequantized
        op.inv_rope = inv_rope
        op._fused_inv_rope = fused_inv_rope
        op.micro_chunks = 1
        op.micro_rows = 4
        op.weights = SimpleNamespace(groups=2, group_width=64)
        op.output = torch.empty((4, 32), dtype=torch.bfloat16)
        op.scratch = torch.empty(16, dtype=torch.uint8)
        op.positions = torch.arange(4, dtype=torch.int64)
        op.cos_sin_cache = torch.zeros((8, 64), dtype=torch.float32)
        op.woa_persistent_flags = None
        op.wob_persistent_flags = None
        op._persistent_flags_finalized = False
        return op

    op_a = make_instance()
    op_b = make_instance(inv_rope=True, fused_inv_rope=True)
    op_preq = make_instance(prequantized=True)

    op_a._finalize_persistent_flags()
    op_a._finalize_persistent_flags()  # idempotent
    op_b._finalize_persistent_flags()
    op_preq._finalize_persistent_flags()

    assert len(allocated) == 4
    assert op_a.woa_persistent_flags is not None and op_a.wob_persistent_flags is not None
    assert op_b.woa_persistent_flags is not None and op_b.wob_persistent_flags is not None
    assert op_a.woa_persistent_flags is not op_b.woa_persistent_flags
    assert op_a.wob_persistent_flags is not op_b.wob_persistent_flags
    assert op_a.woa_persistent_flags.data_ptr() != op_b.woa_persistent_flags.data_ptr()
    assert op_preq.woa_persistent_flags is None and op_preq.wob_persistent_flags is None

    plain_calls = []
    inv_calls = []
    monkeypatch.setattr(wo_projection, "run_out", lambda *a, **kw: plain_calls.append(kw))
    monkeypatch.setattr(wo_projection, "run_inv_rope_out", lambda *a, **kw: inv_calls.append(kw))

    src = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    op_a(src)
    op_b(src)
    assert plain_calls[0]["woa_flags"] is op_a.woa_persistent_flags
    assert plain_calls[0]["wob_flags"] is op_a.wob_persistent_flags
    assert inv_calls[0]["woa_flags"] is op_b.woa_persistent_flags
    assert inv_calls[0]["wob_flags"] is op_b.wob_persistent_flags

    # Micro-chunked WO forwards the same per-instance flags to every sequential chunk.
    op_a.micro_chunks = 2
    op_a.micro_rows = 2
    plain_calls.clear()
    op_a(src)
    assert len(plain_calls) == 2
    assert all(
        c["woa_flags"] is op_a.woa_persistent_flags and c["wob_flags"] is op_a.wob_persistent_flags
        for c in plain_calls
    )


def test_wo_projection_omits_flag_kwargs_when_api_absent(monkeypatch):
    seen = []
    # 5-arg signature with no woa_flags/wob_flags matches origin/main FlashInfer.
    legacy_wo = SimpleNamespace(
        run_out=lambda source, w, *, out, scratch, plan: seen.append((source.shape, plan.handle)),
    )
    monkeypatch.setattr(attention_output, "wo_projection", legacy_wo)

    op = object.__new__(attention_output.PreparedGroupedOutputProjection)
    op.plan = _FakePlan(78, SimpleNamespace())
    op.device = _cuda_device_stub()
    op.prequantized = False
    op.inv_rope = False
    op._fused_inv_rope = False
    op.micro_chunks = 1
    op.weights = SimpleNamespace(groups=2, group_width=64)
    op.output = torch.empty((2, 32), dtype=torch.bfloat16)
    op.scratch = torch.empty(16, dtype=torch.uint8)
    op.woa_persistent_flags = None
    op.wob_persistent_flags = None
    op._persistent_flags_finalized = False

    op._finalize_persistent_flags()
    assert op.woa_persistent_flags is None
    assert op.wob_persistent_flags is None

    op(torch.zeros((2, 2, 64), dtype=torch.bfloat16))
    assert seen == [((2, 2, 64), 78)]


def test_quantized_projection_persistent_flags_gating_and_forwarding(monkeypatch):
    from b12x.preparation import types as prep_types

    allocated = []

    def fake_persistent_zeros(shape, dtype, device):
        tensor = torch.zeros(shape, dtype=dtype)
        allocated.append((tuple(shape), dtype, device, tensor))
        return tensor

    monkeypatch.setattr(persistent_mod, "persistent_zeros", fake_persistent_zeros)
    monkeypatch.setattr(prep_types, "require_prepared", lambda plan, cid, dev=None: plan.prepared)

    mm_calls = []
    monkeypatch.setattr(
        linear,
        "blockscaled",
        SimpleNamespace(
            allocate_persistent_flags=lambda plan, *, device=None: None,
            mm=lambda *a, **kw: mm_calls.append(kw),
        ),
    )

    state = SimpleNamespace(persistent_flags_bytes=128)
    shared_plan = _FakePlan(91, state)
    dev = _cuda_device_stub()

    def make_qproj():
        proj = object.__new__(linear.QuantizedProjection)
        proj.plan = shared_plan
        proj.sm103 = False
        proj.encoded = None
        proj.encoded_layout = None
        proj._device = dev
        proj.persistent_flags = None
        proj._persistent_flags_finalized = False
        proj.weight = SimpleNamespace()
        proj.bias = None
        proj.workspace = torch.empty(64, dtype=torch.uint8)
        proj.output = torch.empty((4, 32), dtype=torch.bfloat16)
        proj.output_layout = ((4, 32), (32, 1), torch.bfloat16)
        proj.workspace_nbytes = 64
        proj.activation_scale = None
        proj.dense_mode = "any"
        return proj

    p1, p2 = make_qproj(), make_qproj()
    p1._finalize_persistent_flags()
    p1._finalize_persistent_flags()
    p2._finalize_persistent_flags()
    assert len(allocated) == 2
    assert p1.persistent_flags is not None and p2.persistent_flags is not None
    assert p1.persistent_flags.shape == (32,)
    assert p1.persistent_flags.dtype == torch.uint32
    assert p1.persistent_flags is not p2.persistent_flags

    src = torch.zeros((4, 64), dtype=torch.bfloat16)
    p1.run_into(src, p1.output, p1.workspace)
    p2.run_into(src, p2.output, p2.workspace)
    assert mm_calls[0]["flags"] is p1.persistent_flags
    assert mm_calls[1]["flags"] is p2.persistent_flags

    # Misaligned persistent_flags_bytes raises explicitly.
    bad = make_qproj()
    bad.plan = _FakePlan(92, SimpleNamespace(persistent_flags_bytes=6))
    with pytest.raises(ValueError, match="multiple of 4"):
        bad._finalize_persistent_flags()

    # Absent API on origin/main FlashInfer skips allocation and omits flags kwarg.
    legacy_calls = []
    monkeypatch.setattr(
        linear,
        "blockscaled",
        SimpleNamespace(
            mm=lambda source, weight, *, out, plan, workspace: legacy_calls.append(plan.handle),
        ),
    )
    legacy = make_qproj()
    legacy._finalize_persistent_flags()
    assert legacy.persistent_flags is None
    legacy.run_into(src, legacy.output, legacy.workspace)
    assert legacy_calls == [91]


def test_blockscaled_fixture_candidate_flags_and_benchmark_call(monkeypatch):
    monkeypatch.setattr(
        bs_fixtures,
        "blockscaled",
        SimpleNamespace(allocate_persistent_flags=lambda plan, *, device=None: None),
    )
    state_zero = SimpleNamespace(persistent_flags_bytes=0)
    assert bs_fixtures.candidate_flags(state_zero, torch.device("cpu")) is None

    state_bad = SimpleNamespace(persistent_flags_bytes=10)
    with pytest.raises(ValueError, match="multiple of 4"):
        bs_fixtures.candidate_flags(state_bad, torch.device("cpu"))

    run_calls = []

    class _FakeState:
        required_workspace = 0
        persistent_flags_bytes = 128

        def run(self, src, values, scales, gain, *, out, workspace=None, activation_scale=None, flags=None):
            run_calls.append(flags)
            return out

    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    output = torch.empty((4, 32), dtype=torch.bfloat16)
    operands = SimpleNamespace(source=source, output=output, produce=lambda: None)
    prepared = bs_fixtures.benchmark_call(
        _FakeState(),
        inputs=lambda: operands,
        values=torch.zeros((32, 64), dtype=torch.uint8),
        scales=torch.zeros((32, 2), dtype=torch.uint8),
        gain=None,
        bias=None,
        weight=SimpleNamespace(),
        selected_workspace=lambda nbytes: torch.empty(nbytes, dtype=torch.uint8),
    )
    prepared.run()
    assert len(run_calls) == 1
    assert isinstance(run_calls[0], torch.Tensor)
    assert run_calls[0].shape == (32,) and run_calls[0].dtype == torch.uint32
    assert any(owner is run_calls[0] for owner in prepared.owners)

    # Absent API on origin/main FlashInfer omits flags kwarg cleanly.
    monkeypatch.setattr(bs_fixtures, "blockscaled", SimpleNamespace())
    legacy_runs = []

    class _LegacyState:
        required_workspace = 0
        persistent_flags_bytes = 128

        def run(self, src, values, scales, gain, *, out, workspace=None, activation_scale=None):
            legacy_runs.append(out.shape)
            return out

    prepared_legacy = bs_fixtures.benchmark_call(
        _LegacyState(),
        inputs=lambda: operands,
        values=torch.zeros((32, 64), dtype=torch.uint8),
        scales=torch.zeros((32, 2), dtype=torch.uint8),
        gain=None,
        bias=None,
        weight=SimpleNamespace(),
        selected_workspace=lambda nbytes: torch.empty(nbytes, dtype=torch.uint8),
    )
    prepared_legacy.run()
    assert legacy_runs == [(4, 32)]


def test_sm103_projection_wrappers_dispatch_flagged_ops(monkeypatch):
    # packed_out_workspace routes to blockscaled_bf16_out_workspace_flags when flags present & supported.
    flagged_calls = []
    unflagged_calls = []
    monkeypatch.setattr(sm103_projection, "owns", lambda handle: False)
    monkeypatch.setattr(blockscaled, "allocate_persistent_flags", lambda plan, *, device=None: None, raising=False)
    monkeypatch.setattr(blockscaled, "out_workspace", lambda *a: unflagged_calls.append(a))
    monkeypatch.setattr(
        torch.ops.b12x,
        "blockscaled_bf16_out_workspace_flags",
        lambda *a: flagged_calls.append(a),
        raising=False,
    )

    t = torch.zeros((2, 16), dtype=torch.bfloat16)
    ws = torch.zeros(32, dtype=torch.uint8)
    flags = torch.zeros(32, dtype=torch.uint32)
    sm103_projection.packed_out_workspace(t, t, t, None, None, t, ws, "none", None, 11, "any", flags=flags)
    assert len(flagged_calls) == 1 and flagged_calls[0][7] is flags
    assert unflagged_calls == []

    sm103_projection.packed_out_workspace(t, t, t, None, None, t, ws, "none", None, 11, "any", flags=None)
    assert len(unflagged_calls) == 1

    # bf16_out prefers workspace+flags op when workspace is non-empty, flags-only op otherwise.
    monkeypatch.setattr(
        sm103_projection,
        "plan_from_handle",
        lambda handle: SimpleNamespace(component_id="gemm.bf16_gemv"),
    )
    bf16_ws_flags = []
    bf16_flags_only = []
    bf16_plain = []
    monkeypatch.setattr(bf16_gemv, "mm", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_workspace_flags",
        lambda *a: bf16_ws_flags.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_flags",
        lambda *a: bf16_flags_only.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out",
        lambda *a: bf16_plain.append(a),
        raising=False,
    )

    sm103_projection.bf16_out(t, t, t, 22, flags=flags, workspace=ws)
    assert len(bf16_ws_flags) == 1 and bf16_ws_flags[0][3] is ws and bf16_ws_flags[0][4] is flags

    sm103_projection.bf16_out(t, t, t, 22, flags=flags, workspace=torch.empty(0, dtype=torch.uint8))
    assert len(bf16_flags_only) == 1 and bf16_flags_only[0][3] is flags

    sm103_projection.bf16_out(t, t, t, 22)
    assert len(bf16_plain) == 1


def test_register_tc_gemv_rope_passes_caller_flags_and_omits_when_unsupported(monkeypatch):
    captured = []
    monkeypatch.setattr(
        projection_overlap,
        "blockscaled",
        SimpleNamespace(
            allocate_persistent_flags=lambda plan, *, device=None: None,
            prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64, flags=None: (
                captured.append((plan.handle, head_dim, rope_dim, flags)) or SimpleNamespace(tc_flags=flags)
            ),
        ),
    )

    plan = _FakePlan(301, SimpleNamespace(persistent_flags_bytes=128, device=_cuda_device_stub()))
    caller_flags = torch.zeros(32, dtype=torch.uint32)
    try:
        assert projection_overlap.register_tc_gemv_rope(plan, head_dim=512, rope_dim=64, flags=caller_flags)
        assert captured[-1] == (301, 512, 64, caller_flags)
    finally:
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((301, 512, 64), None)

    legacy_captured = []
    monkeypatch.setattr(
        projection_overlap,
        "blockscaled",
        SimpleNamespace(
            prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64: (
                legacy_captured.append((plan.handle, head_dim, rope_dim)) or SimpleNamespace()
            ),
        ),
    )
    try:
        assert projection_overlap.register_tc_gemv_rope(plan, head_dim=512, rope_dim=64, flags=caller_flags)
        assert legacy_captured == [(301, 512, 64)]
    finally:
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((301, 512, 64), None)


def test_overlap_wrappers_route_to_flagged_ops_when_flags_present(monkeypatch):
    # 1. ParallelProjections
    par_calls = []
    monkeypatch.setattr(linear, "_parallel_mx_projections_flags", lambda *a: par_calls.append(a))
    pp = object.__new__(linear.ParallelProjections)
    pp.values = [torch.zeros((4, 4), dtype=torch.uint8)] * 2
    pp.scales = [torch.zeros((4, 1), dtype=torch.uint8)] * 2
    pp.plans = [1, 2]
    pp.stream_handle = 0
    pp.output_layouts = [((2, 4), (4, 1), torch.bfloat16)] * 2
    pp.workspace_sizes = [32, 32]
    f0 = torch.zeros(32, dtype=torch.uint32)
    pp.flag_tensors = [f0]
    pp.flag_indices = [0, -1]
    pp.outputs = None
    pp.workspaces = None
    pp(torch.zeros((2, 4), dtype=torch.bfloat16))
    assert len(par_calls) == 1
    assert par_calls[0][5] == [f0]
    assert par_calls[0][6] == [0, -1]

    # 2. ConcurrentSharedExpert
    exp_starts, exp_joins = [], []
    monkeypatch.setattr(expert_overlap, "_start_shared_expert_flags", lambda *a: exp_starts.append(a))
    monkeypatch.setattr(expert_overlap, "_join_shared_expert_flags", lambda *a: exp_joins.append(a))
    exp = object.__new__(expert_overlap.ConcurrentSharedExpert)
    exp.outputs = None
    exp.output_layouts = (((2, 8), (8, 1), torch.bfloat16), ((2, 4), (4, 1), torch.bfloat16),
                          ((2, 4), (4, 1), torch.bfloat16))
    exp.workspace_nbytes = 32
    exp.encoded_layouts = []
    exp.encoding_offsets = [0, 0, 0]
    exp.quantizers = [0, 0]
    exp.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    exp.scales = [None, None]
    exp.gains = [None, None]
    exp.activation_scales = [None, None]
    exp.scale_kinds = [0, 0]
    exp.plans = [10, 11, 12]
    exp.activation = "swiglu"
    exp.limit = float("inf")
    exp.round_silu = True
    exp.stream_handle = 0
    exp.launch_order = 0
    exp.flag_tensors = [f0]
    exp.flag_indices = [0, -1]
    src = torch.zeros((2, 4), dtype=torch.bfloat16)
    pending = exp.start(src)
    exp.finish(pending, src)
    assert len(exp_starts) == 1 and exp_starts[0][8] == [f0] and exp_starts[0][9] == [0, -1]
    assert len(exp_joins) == 1 and exp_joins[0][9] == [f0] and exp_joins[0][10] == [0, -1]

    # 3. GLM53 QueryChain
    q_starts, q_joins = [], []
    monkeypatch.setattr(glm53_mla, "_start_query_chain_flags", lambda *a: q_starts.append(a))
    monkeypatch.setattr(glm53_mla, "_join_query_chain_flags", lambda *a: q_joins.append(a))
    qc = object.__new__(glm53_mla.QueryChain)
    qc.source = None
    qc.workspace_nbytes = 32
    qc.encoded_layouts = ()
    qc.persistent_flags = f0
    qc.handle = 55
    qc.stream_handle = 0
    qc.absorb = SimpleNamespace(output=None)
    qc.gather = None
    qc.gather_on_main = False
    qc.projection = SimpleNamespace()
    q_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    abs_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    pending_qc = qc.start(src, q_buf, abs_buf, abs_buf)
    qc.finish(pending_qc, src)
    assert len(q_starts) == 1 and q_starts[0][6] is f0
    assert len(q_joins) == 1 and q_joins[0][7] is f0

    # 4. Kimi3 PreparedMLP
    k_starts, k_joins = [], []
    monkeypatch.setattr(kimi3_decoder, "_start_shared_expert_flags", lambda *a: k_starts.append(a))
    monkeypatch.setattr(kimi3_decoder, "_join_shared_expert_flags", lambda *a: k_joins.append(a))
    kmlp = object.__new__(kimi3_decoder.PreparedMLP)
    kmlp.intermediate_width = 4
    kmlp.workspace_nbytes = 32
    kmlp.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    kmlp.scales = [None, None]
    kmlp.gate_up = SimpleNamespace(plan=SimpleNamespace(handle=1))
    kmlp.down = SimpleNamespace(plan=SimpleNamespace(handle=2))
    kmlp.stream_handle = 0
    kmlp.flag_tensors = [f0]
    kmlp.flag_indices = [0, -1]
    pending_k = kmlp.start(src)
    kmlp.finish(pending_k, src)
    assert len(k_starts) == 1 and k_starts[0][5] == [f0] and k_starts[0][6] == [0, -1]
    assert len(k_joins) == 1 and k_joins[0][4] == [f0]

    # 5. Every flagged overlap custom op declares a mutable flags operand in its Torch schema.
    flagged_ops = (
        ("parallel_mx_projections_flags", "flags"),
        ("mxfp8_projection_rope_flags", "flags"),
        ("start_projection_chain_flags", "flags"),
        ("join_projection_chain_flags", "flags"),
        ("start_attention_query_rope_flags", "q_flags"),
        ("join_attention_query_rope_flags", "q_flags"),
        ("start_attention_aux_indexed_flags", "flags"),
        ("join_attention_aux_indexed_flags", "flags"),
        ("start_shared_expert_flags", "flags"),
        ("join_shared_expert_flags", "flags"),
        ("start_dspark_context_flags", "flags"),
        ("join_dspark_context_flags", "flags"),
        ("start_dspark_main_proj_flags", "flags"),
        ("join_dspark_main_proj_flags", "flags"),
        ("start_glm_query_chain_flags", "flags"),
        ("join_glm_query_chain_flags", "flags"),
        ("kimi3_start_shared_expert_flags", "flags"),
        ("kimi3_join_shared_expert_flags", "flags"),
        ("qsa_group_select_async_flags", "proj_flags"),
        ("qsa_attend_joined_flags", "proj_flags"),
    )
    assert dspark._start_dspark_context_flags is not None
    assert qsa_sharded._qsa_group_select_async_flags_op is not None
    for op_name, arg_name in flagged_ops:
        overload = getattr(torch.ops.flare, op_name).default
        matching = [arg for arg in overload._schema.arguments if arg.name == arg_name]
        assert len(matching) == 1, f"{op_name} missing {arg_name} argument"
        assert matching[0].alias_info is not None and matching[0].alias_info.is_write, (
            f"{op_name}.{arg_name} must be declared in mutates_args"
        )
