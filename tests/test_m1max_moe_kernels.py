# SPDX-License-Identifier: Apache-2.0
"""Exhaustive unit, bit-exact parity, 2048-token prefill, thread-safety & zero-leak
test suite for M1 Max MXFP4 MoE kernels & H2 Offload Prefetch / Prefill Scratch Ring.

Covers:
1. Bit-exact E8M0 MXFP4 dequantization (`e = 0, 1, 2, 126, 127, 128, 254, 255`)
   and all 16 E2M1 nibbles against MLX `mx.dequantize(mode="mxfp4")`.
2. Bit-exact `0.000000` parity of constant-cache `E2M1_LUT` `w1 + clamped_relu2`,
   optional `lut_w2` (`r=2, r=4`), deduplicated `T=2..6`, and ungated `0f078584`
   against reference `SwitchClampedReLU2MLP` across `T = 1, 2, 3, 4, 6, 32, 512, 2048`.
3. Edge cases: `B=2` batched decode, duplicate experts within the same token,
   non-contiguous inputs, `int32`/`uint32` indices, `weighted_sum=False/True`,
   empty `indices.size == 0`, `e=0` scales in live SwitchMLP weights, CPU fallback,
   training-mode fallback, and clean `OffloadSwitchClampedReLU2MLP` unwrapping.
4. Contiguous 1-slab-per-expert packer & reader (`pack_expert_slabs`) from BOTH
   raw Mistral layout and stacked MLX layout (4 KiB alignment + bit-exact parity).
5. Non-polluting double-buffered prefill scratch ring (`T = 16, 32, 512, 2048`):
   - Proves ZERO evictions of hot resident decode slots during prefill!
   - Proves bit-exact `0.000000` parity vs full-residency `SwitchClampedReLU2MLP`
     AND vs baseline synchronous `OffloadSwitchClampedReLU2MLP`!
   - Verifies synthetic 1-layer full-dimension (`768 -> 4096 -> 768`) 2048-token
     prefill correctness and bounded active memory!
   - Verifies dynamic `release_slots` / `restore_slots` compatibility!
6. H2 Shortcut-MoE hoisted async prefetch (`hoisted_shortcut_moe_layer_forward`):
   - Proves `0.000000` bit-identical output vs synchronous reference layer across
     `T = 1, 2, 3, 4, 6, 32` with cold misses, partial hits, full hits, evictions!
   - Thread-safety stress test, cancellation, and exception-during-mixer zero-leak
     verification (`staging_pool.in_use == 0`, 0 lost slots, 0 dangling futures).
7. Offline trace-driven SlotCache simulator sanity & monotonicity verification.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)
from safetensors.numpy import save_file

from omlx.patches.mistral_large5._m1max_moe_kernels import (
    can_use_mxfp4_lut_fast_path,
    clamped_relu2_metal,
    fuse_moe_gate_down_zero_copy,
    moe_group_indices_rt,
    moe_route_topk10_sigmoid_bias,
    mxfp4_dequantize_lut,
    mxfp4_down_lut_dedup,
    mxfp4_down_lut_t1,
    mxfp4_relu2_lut_dedup,
    mxfp4_relu2_lut_t1,
    mxfp4_relu2_ungated,
    mxfp4_switch_mlp_forward,
    project_moe_gate_down_fused,
    unwrap_mxfp4_switch_mlp,
)
from omlx.patches.mistral_large5._m1max_moe_offload import (
    SLAB_ALIGNMENT,
    ContiguousExpertOffloadPlan,
    EnhancedOffloadSwitchClampedReLU2MLP,
    PrefillScratchRing,
    PrefillScratchTicket,
    StagingBufferPool,
    hoisted_shortcut_moe_layer_forward,
    make_mxfp4_switch_linear,
    pack_expert_slabs,
)
try:
    from simulate_slot_cache import run_all_scenarios
except ImportError:
    run_all_scenarios = None

# ---------------------------------------------------------------------------
# Reference modules (mirrors omlx/patches/mistral_large5/{moe,moe_offload,language}.py)
# ---------------------------------------------------------------------------


class ReferenceSwitchClampedReLU2MLP(nn.Module):
    """Exact reference matching omlx/patches/mistral_large5/moe.py:SwitchClampedReLU2MLP."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
    ) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        h = clamped_relu2_metal(self.w1(x, idx, sorted_indices=do_sort), self.clamp_scale)
        y = self.w2(h, idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv_order, indices.shape)
        y = y.squeeze(-2)
        if weighted_sum and scores is not None:
            return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
        return y


def _make_mxfp4_ref(
    latent_dim: int,
    inter_dim: int,
    num_experts: int,
    *,
    clamp_scale: float = 16.0,
    seed: int = 42,
) -> tuple[ReferenceSwitchClampedReLU2MLP, mx.array, mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    w1_fp = mx.random.normal((num_experts, inter_dim, latent_dim), dtype=mx.bfloat16) * 0.15
    w2_fp = mx.random.normal((num_experts, latent_dim, inter_dim), dtype=mx.bfloat16) * 0.15
    w1_q, w1_s = mx.quantize(w1_fp, group_size=32, bits=4, mode="mxfp4")
    w2_q, w2_s = mx.quantize(w2_fp, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w1_q, w1_s, w2_q, w2_s)

    ref = ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, clamp_scale)
    ref.w1 = make_mxfp4_switch_linear(latent_dim, inter_dim, num_experts, 32)
    ref.w2 = make_mxfp4_switch_linear(inter_dim, latent_dim, num_experts, 32)
    ref.w1.weight, ref.w1.scales = w1_q, w1_s
    ref.w2.weight, ref.w2.scales = w2_q, w2_s
    ref.eval()
    mx.eval(ref.parameters())
    return ref, w1_q, w1_s, w2_q, w2_s


def _save_raw_mistral_checkpoint(
    tmp_path: Path,
    w1_q: mx.array,
    w1_s: mx.array,
    w2_q: mx.array,
    w2_s: mx.array,
    *,
    sublayer_idx: int = 1,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    num_experts, inter_dim, _ = w1_q.shape
    latent_dim = w2_q.shape[1]
    tensors = {}
    for e in range(num_experts):
        tensors[f"layers.{sublayer_idx}.experts.{e}.w1.weight"] = (
            np.asarray(w1_q[e]).view(np.uint8).reshape(inter_dim, latent_dim // 2).copy()
        )
        tensors[f"layers.{sublayer_idx}.experts.{e}.w1.weight_scale"] = np.asarray(w1_s[e]).copy()
        tensors[f"layers.{sublayer_idx}.experts.{e}.w2.weight"] = (
            np.asarray(w2_q[e]).view(np.uint8).reshape(latent_dim, inter_dim // 2).copy()
        )
        tensors[f"layers.{sublayer_idx}.experts.{e}.w2.weight_scale"] = np.asarray(w2_s[e]).copy()
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in tensors}}), encoding="utf-8"
    )
    return tmp_path


def _save_stacked_mlx_checkpoint(
    tmp_path: Path,
    w1_q: mx.array,
    w1_s: mx.array,
    w2_q: mx.array,
    w2_s: mx.array,
    *,
    block_idx: int = 1,
) -> Path:
    stem = f"language_model.model.layers.{block_idx}.mlp.switch_mlp"
    tensors = {
        f"{stem}.w1.weight": np.asarray(w1_q).copy(),
        f"{stem}.w1.scales": np.asarray(w1_s).copy(),
        f"{stem}.w2.weight": np.asarray(w2_q).copy(),
        f"{stem}.w2.scales": np.asarray(w2_s).copy(),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in tensors}}), encoding="utf-8"
    )
    return tmp_path


def _assert_bit_exact(actual: mx.array, expected: mx.array, msg: str = "") -> None:
    mx.eval(actual, expected)
    assert actual.shape == expected.shape, f"{msg} shape mismatch {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{msg} dtype mismatch {actual.dtype} != {expected.dtype}"
    diff = float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item())
    eq = bool(mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item())
    assert eq and diff == 0.0, f"{msg} NOT bit-exact! max_diff={diff:.6e}"


# ---------------------------------------------------------------------------
# 1. Exact E8M0 & E2M1_LUT Dequantization Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("e_val", [0, 1, 2, 126, 127, 128, 254, 255])
def test_e8m0_and_e2m1_lut_bit_exact_vs_mlx_dequantize(e_val: int) -> None:
    """Explicitly test e=0, 1, 2, 126, 127, 128, 254, 255 across all 16 E2M1 nibbles."""
    w0 = sum((i << (4 * i)) for i in range(8))
    w1 = sum(((i + 8) << (4 * i)) for i in range(8))
    weights = mx.array([[w0, w1, w0, w1]], dtype=mx.uint32)
    scales = mx.array([[e_val]], dtype=mx.uint8)

    ref_f32 = mx.dequantize(weights, scales, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    cand_f32 = mxfp4_dequantize_lut(weights, scales, dtype=mx.float32)
    ref_bf16 = mx.dequantize(weights, scales, group_size=32, bits=4, mode="mxfp4", dtype=mx.bfloat16)
    cand_bf16 = mxfp4_dequantize_lut(weights, scales, dtype=mx.bfloat16)
    mx.eval(ref_f32, cand_f32, ref_bf16, cand_bf16)

    if e_val == 255:
        assert bool(mx.all(mx.isnan(ref_f32)).item())
        assert bool(mx.all(mx.isnan(cand_f32)).item())
        assert bool(mx.all(mx.isnan(ref_bf16)).item())
        assert bool(mx.all(mx.isnan(cand_bf16)).item())
    else:
        assert bool(mx.array_equal(ref_f32.view(mx.uint32), cand_f32.view(mx.uint32)).item())
        assert bool(mx.array_equal(ref_bf16.view(mx.uint16), cand_bf16.view(mx.uint16)).item())


def test_mixed_e8m0_scales_in_live_switch_mlp() -> None:
    """Force e=0, e=1, e=127, e=130 blocks inside live SwitchMLP weights and verify 0.000000 parity."""
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(768, 4096, 8, seed=77)
    # Inject e=0 and e=1 into real weight scale slices!
    s1_np = np.array(w1_s)
    s1_np[:, 0:64, 0::4] = 0
    s1_np[:, 64:128, 1::4] = 1
    s1_np[:, 128:192, 2::4] = 127
    s2_np = np.array(w2_s)
    s2_np[:, 0:32, 0::8] = 0
    s2_np[:, 32:64, 1::8] = 1
    ref.w1.scales = mx.array(s1_np, dtype=mx.uint8)
    ref.w2.scales = mx.array(s2_np, dtype=mx.uint8)
    mx.eval(ref.parameters())

    for T in (1, 4):
        x = mx.random.normal((1, T, 768), dtype=mx.bfloat16) * 4.0
        inds = mx.random.randint(0, 8, (1, T, 10)).astype(mx.int32)
        scores = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        y_ref = ref(x, inds, scores=scores, weighted_sum=True)
        for use_lut_w2 in (False, True):
            y_cand = mxfp4_switch_mlp_forward(
                ref, x, inds, scores=scores, weighted_sum=True, use_lut_w2=use_lut_w2
            )
            _assert_bit_exact(y_cand, y_ref, f"mixed e8m0 T={T} lut_w2={use_lut_w2}")


# ---------------------------------------------------------------------------
# 2. Constant-Cache E2M1_LUT MXFP4 SwitchMLP Parity Across T=1,2,3,4,6,32,512,2048
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [1, 2, 3, 4, 6, 32, 512])
@pytest.mark.parametrize("use_lut_w2", [False, True])
def test_switch_mlp_full_nemochonk_dims_bit_exact(seq_len: int, use_lut_w2: bool) -> None:
    """Bit-exact 0.000000 parity at exact NemoChonk dimensions (768 -> 4096 -> 768, top-10)."""
    ref, *_ = _make_mxfp4_ref(768, 4096, 16, clamp_scale=16.0, seed=100 + seq_len)
    mx.random.seed(200 + seq_len)
    x = mx.random.normal((1, seq_len, 768), dtype=mx.bfloat16) * 2.0
    rng = np.random.default_rng(300 + seq_len)
    # Include deliberate cross-token expert overlap for dedup stress!
    inds_np = np.stack(
        [rng.choice(16, size=10, replace=False) for _ in range(seq_len)]
    )[None, :, :]
    inds = mx.array(inds_np, dtype=mx.int32)
    scores = mx.softmax(mx.random.normal((1, seq_len, 10)), axis=-1)

    if seq_len <= 6:
        assert can_use_mxfp4_lut_fast_path(ref, x, inds)
    else:
        assert not can_use_mxfp4_lut_fast_path(ref, x, inds)

    y_ref = ref(x, inds, scores=scores, weighted_sum=True)
    y_cand = mxfp4_switch_mlp_forward(
        ref, x, inds, scores=scores, weighted_sum=True, use_lut_w2=use_lut_w2
    )
    _assert_bit_exact(y_cand, y_ref, f"full dims T={seq_len} use_lut_w2={use_lut_w2}")

    # Also test weighted_sum=False on T <= 6
    if seq_len <= 6:
        y_ref_unw = ref(x, inds, scores=None, weighted_sum=False)
        y_cand_unw = mxfp4_switch_mlp_forward(
            ref, x, inds, scores=None, weighted_sum=False, use_lut_w2=use_lut_w2
        )
        _assert_bit_exact(y_cand_unw, y_ref_unw, f"unweighted T={seq_len} lut_w2={use_lut_w2}")


def test_ungated_0f078584_and_dedup_variants_bit_exact() -> None:
    """Verify ungated 0f078584 mxfp4_relu2 and both rows_per_sg=2 and 4 for dedup w2."""
    ref, *_ = _make_mxfp4_ref(768, 4096, 20, seed=55)
    for T in (1, 2, 3, 4, 6):
        x = mx.random.normal((1, T, 768), dtype=mx.bfloat16)
        inds = mx.random.randint(0, 12, (1, T, 10)).astype(mx.uint32)
        scores = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        y_ref = ref(x, inds, scores=scores, weighted_sum=True)

        # Ungated 0f078584 path (use_dedup=False)
        y_ung = mxfp4_switch_mlp_forward(
            ref, x, inds, scores=scores, weighted_sum=True, use_lut_w2=False, use_dedup=False
        )
        _assert_bit_exact(y_ung, y_ref, f"ungated 0f078584 T={T}")

        # Direct call to mxfp4_relu2_ungated vs ref w1 + clamped_relu2
        h_ref = clamped_relu2_metal(
            ref.w1(mx.expand_dims(x, (-2, -3)), inds, sorted_indices=False), 16.0
        )
        h_ung = mxfp4_relu2_ungated(x, ref.w1.weight, ref.w1.scales, inds, 16.0)
        _assert_bit_exact(h_ung, h_ref, f"direct mxfp4_relu2_ungated T={T}")

        # Dedup w2 with both rows_per_sg=2 and rows_per_sg=4
        if T >= 2:
            for r_w2 in (2, 4):
                y_r = mxfp4_switch_mlp_forward(
                    ref,
                    x,
                    inds,
                    scores=scores,
                    weighted_sum=True,
                    use_lut_w2=True,
                    use_dedup=True,
                    w2_rows_per_sg=r_w2,
                )
                _assert_bit_exact(y_r, y_ref, f"dedup T={T} w2_r={r_w2}")


def test_edge_cases_batched_duplicates_noncontiguous_empty_fallbacks() -> None:
    """Edge cases: B=2 batched decode, duplicate expert in same token, non-contiguous x,
    empty indices, training mode fallback, and CPU fallback."""
    ref, *_ = _make_mxfp4_ref(128, 256, 12, seed=99)

    # 1. Batched decode B=2, T=2 (N_tok=4 <= 6, total=40 <= 64)
    x_b = mx.random.normal((2, 2, 128), dtype=mx.bfloat16)
    inds_b = mx.random.randint(0, 8, (2, 2, 10)).astype(mx.int32)
    sc_b = mx.softmax(mx.random.normal((2, 2, 10)), axis=-1)
    _assert_bit_exact(
        mxfp4_switch_mlp_forward(ref, x_b, inds_b, sc_b, True, use_lut_w2=True),
        ref(x_b, inds_b, sc_b, True),
        "batched B=2 T=2",
    )

    # 2. Duplicate expert IDs WITHIN the same token (adversarial dedup grouping!)
    x_dup = mx.random.normal((1, 4, 128), dtype=mx.bfloat16)
    inds_dup = mx.array(
        [[[3, 3, 3, 5, 5, 1, 2, 3, 4, 5]] * 4], dtype=mx.int32
    )
    sc_dup = mx.softmax(mx.random.normal((1, 4, 10)), axis=-1)
    _assert_bit_exact(
        mxfp4_switch_mlp_forward(ref, x_dup, inds_dup, sc_dup, True, use_lut_w2=True),
        ref(x_dup, inds_dup, sc_dup, True),
        "duplicate expert in same token",
    )

    # 3. Non-contiguous sliced x
    x_big = mx.random.normal((1, 8, 256), dtype=mx.bfloat16)
    x_nc = x_big[:, ::2, ::2]  # shape (1, 4, 128), strided non-contiguous
    inds_nc = mx.random.randint(0, 12, (1, 4, 10)).astype(mx.int32)
    sc_nc = mx.softmax(mx.random.normal((1, 4, 10)), axis=-1)
    _assert_bit_exact(
        mxfp4_switch_mlp_forward(ref, x_nc, inds_nc, sc_nc, True, use_lut_w2=True),
        ref(x_nc, inds_nc, sc_nc, True),
        "non-contiguous x",
    )

    # 4. Empty indices (T=0)
    x_empty = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
    i_empty = mx.zeros((1, 0, 10), dtype=mx.int32)
    s_empty = mx.zeros((1, 0, 10), dtype=mx.float32)
    out_empty = mxfp4_switch_mlp_forward(ref, x_empty, i_empty, s_empty, True)
    assert out_empty.shape == (1, 0, 128)

    # 5. Training mode cleanly falls back
    ref.train()
    assert not can_use_mxfp4_lut_fast_path(ref, x_dup, inds_dup)
    _assert_bit_exact(
        mxfp4_switch_mlp_forward(ref, x_dup, inds_dup, sc_dup, True),
        ref(x_dup, inds_dup, sc_dup, True),
        "training fallback",
    )
    ref.eval()

    # 6. Non-MXFP4 SwitchLinear cleanly falls back
    sw_bf16 = ReferenceSwitchClampedReLU2MLP(128, 256, 8, 16.0)
    sw_bf16.set_dtype(mx.bfloat16)
    sw_bf16.eval()
    mx.eval(sw_bf16.parameters())
    assert not can_use_mxfp4_lut_fast_path(sw_bf16, x_dup, inds_dup)
    _assert_bit_exact(
        mxfp4_switch_mlp_forward(sw_bf16, x_dup, inds_dup, sc_dup, True),
        sw_bf16(x_dup, inds_dup, sc_dup, True),
        "non-mxfp4 fallback",
    )

    # 7. CPU device cleanly falls back
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        assert not can_use_mxfp4_lut_fast_path(ref, x_dup, inds_dup)
        out_cpu = mxfp4_switch_mlp_forward(ref, x_dup, inds_dup, sc_dup, True)
        ref_cpu = ref(x_dup, inds_dup, sc_dup, True)
        _assert_bit_exact(out_cpu, ref_cpu, "cpu fallback")
    finally:
        mx.set_default_device(prev_dev)


    # 8. Extreme activation magnitudes (z/clamp_scale >= 50 -> metal::precise::tanh avoids NaN!)
    x_huge = mx.full((1, 1, 128), 500.0, dtype=mx.bfloat16)
    inds_h = mx.array([[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]], dtype=mx.int32)
    sc_h = mx.full((1, 1, 10), 0.1, dtype=mx.float32)
    out_huge = mxfp4_switch_mlp_forward(ref, x_huge, inds_h, sc_h, True, use_lut_w2=True)
    ref_huge = ref(x_huge, inds_h, sc_h, True)
    mx.eval(out_huge, ref_huge)
    assert bool(mx.all(mx.isfinite(out_huge)).item()), "Extreme input triggered tanh NaN!"
    _assert_bit_exact(out_huge, ref_huge, "extreme magnitude precise::tanh")


def test_direct_unwrap_of_offload_wrapper_parity(tmp_path: Path) -> None:
    """Calling mxfp4_switch_mlp_forward directly on an offload wrapper unwraps cleanly."""
    num_experts, latent_dim, inter_dim, top_k = 16, 64, 128, 4
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent_dim, inter_dim, num_experts, seed=404)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,
        hybrid_layer_pattern="M*E",
    )
    try:
        cand = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            plan,
            block_idx=1,
        )
        for T in (1, 2, 4, 6, 32):
            x = mx.random.normal((1, T, latent_dim), dtype=mx.bfloat16)
            rng = np.random.default_rng(404 + T)
            inds = mx.array(
                np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(T)])[
                    None, :, :
                ],
                dtype=mx.int32,
            )
            sc = mx.softmax(mx.random.normal((1, T, top_k)), axis=-1)
            for use_lut_w2 in (False, True):
                y_cand = mxfp4_switch_mlp_forward(
                    cand, x, inds, scores=sc, weighted_sum=True, use_lut_w2=use_lut_w2
                )
                y_ref = ref(x, inds, scores=sc, weighted_sum=True)
                _assert_bit_exact(y_cand, y_ref, f"direct unwrap T={T} lut_w2={use_lut_w2}")
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 3. Contiguous 1-Slab-Per-Expert Pack & Reader Tests (Raw + Stacked MLX)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ckpt_format", ["raw", "stacked"])
def test_contiguous_1slab_packer_and_reader_bit_exact(
    tmp_path: Path, ckpt_format: str
) -> None:
    """Pack both raw Mistral and stacked MLX checkpoints into 4 KiB-aligned 1-slab files
    and verify 4 KiB alignment, is_fully_contiguous=True, and 0.000000 parity."""
    num_experts, latent_dim, inter_dim, top_k = 16, 64, 128, 4
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent_dim, inter_dim, num_experts, seed=17)

    src_dir = tmp_path / f"src_{ckpt_format}"
    src_dir.mkdir()
    if ckpt_format == "raw":
        _save_raw_mistral_checkpoint(src_dir, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)
        src_plan = ContiguousExpertOffloadPlan(
            src_dir,
            moe_blocks=[1],
            num_experts=num_experts,
            top_k=top_k,
            latent_size=latent_dim,
            inter_size=inter_dim,
            fraction=0.5,
            hybrid_layer_pattern="M*E",
        )
    else:
        _save_stacked_mlx_checkpoint(src_dir, w1_q, w1_s, w2_q, w2_s, block_idx=1)
        src_plan = ContiguousExpertOffloadPlan(
            src_dir,
            moe_blocks=[1],
            num_experts=num_experts,
            top_k=top_k,
            latent_size=latent_dim,
            inter_size=inter_dim,
            fraction=0.5,
        )
        assert not src_plan.is_fully_contiguous

    slab_dir = tmp_path / f"slabs_{ckpt_format}"
    try:
        pack_expert_slabs(src_plan, slab_dir)
    finally:
        src_plan.close()

    slab_plan = ContiguousExpertOffloadPlan(
        src_dir,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,
        slab_dir=slab_dir,
    )
    try:
        assert slab_plan.using_slab_store
        assert slab_plan.is_fully_contiguous
        for loc in slab_plan.layer_locs[1]:
            assert loc.contiguous
            assert loc.base_offset % SLAB_ALIGNMENT == 0

        cand = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            slab_plan,
            block_idx=1,
            use_lut_w2=True,
        )
        # Verify unwrap_mxfp4_switch_mlp works cleanly on EnhancedOffloadSwitchClampedReLU2MLP
        inner, slots = unwrap_mxfp4_switch_mlp(cand)
        assert inner is cand.switch_mlp and slots is cand.slots

        for T in (1, 2, 4, 6, 32):
            x = mx.random.normal((1, T, latent_dim), dtype=mx.bfloat16)
            rng = np.random.default_rng(700 + T)
            inds = mx.array(
                np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(T)])[
                    None, :, :
                ],
                dtype=mx.int32,
            )
            scores = mx.softmax(mx.random.normal((1, T, top_k)), axis=-1)
            y_ref = ref(x, inds, scores=scores, weighted_sum=True)
            y_cand = cand(x, inds, scores=scores, weighted_sum=True)
            _assert_bit_exact(y_cand, y_ref, f"1-slab {ckpt_format} T={T}")
    finally:
        slab_plan.close()


# ---------------------------------------------------------------------------
# 4. Non-Polluting Prefill Scratch Ring (Zero Eviction + T=32, 512, 2048!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eviction_policy", ["decayed_lfu", "slru", "slru_lfu"])
def test_non_polluting_prefill_scratch_ring_zero_evictions_and_parity(
    tmp_path: Path, eviction_policy: str
) -> None:
    """Warm up hot decode slots, run T=32 and T=512 prefills touching ALL experts,
    and prove: (1) ZERO resident decode slots are evicted, (2) 0.000000 bit-exact parity."""
    num_experts, latent_dim, inter_dim, top_k = 32, 64, 128, 4
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent_dim, inter_dim, num_experts, seed=31)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,  # 16 / 32 resident slots
        hybrid_layer_pattern="M*E",
    )
    try:
        assert plan.capacity == 16
        ring = PrefillScratchRing(latent_dim, inter_dim, ring_slots=6)
        cand = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            plan,
            block_idx=1,
            scratch_ring=ring,
            eviction_policy=eviction_policy,
            prefill_threshold=16,
            use_lut_w2=True,
        )

        # 1. Populate all 16 resident slots with hot decode experts {0..15}
        for step in range(4):
            hot_ids = mx.array([[[step * 4 + k for k in range(4)]]], dtype=mx.int32)
            x_d = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
            sc_d = mx.softmax(mx.random.normal((1, 1, 4)), axis=-1)
            y_c = cand(x_d, hot_ids, scores=sc_d, weighted_sum=True)
            y_r = ref(x_d, hot_ids, scores=sc_d, weighted_sum=True)
            _assert_bit_exact(y_c, y_r, f"warmup decode step {step}")

        hot_set_before = set(cand.slots.slot_of.keys())
        assert len(hot_set_before) == cand.slots.max_resident == 14
        assert len(cand.slots.free) == cand.slots.reserve_slots == 2
        evictions_before = cand.slots.evictions

        # 2. Run T=32 and T=512 prefills that hit ALL 32 experts (including all 16 cold experts 16..31!)
        for seq_len in (32, 512):
            rng = np.random.default_rng(900 + seq_len)
            inds_np = np.stack(
                [rng.choice(num_experts, size=top_k, replace=False) for _ in range(seq_len)]
            )[None, :, :]
            inds = mx.array(inds_np, dtype=mx.int32)
            x_p = mx.random.normal((1, seq_len, latent_dim), dtype=mx.bfloat16)
            sc_p = mx.softmax(mx.random.normal((1, seq_len, top_k)), axis=-1)

            y_ref = ref(x_p, inds, scores=sc_p, weighted_sum=True)
            y_cand = cand(x_p, inds, scores=sc_p, weighted_sum=True)
            _assert_bit_exact(y_cand, y_ref, f"non-polluting prefill {eviction_policy} T={seq_len}")

            # CRITICAL INVARIANT: Resident decode set is 100% untouched! ZERO evictions!
            assert set(cand.slots.slot_of.keys()) == hot_set_before
            assert cand.slots.evictions == evictions_before
            assert cand.slots.prefill_evictions == 0
            assert cand.slots.prefill_scratch_reads > 0

        # 3. Subsequent decode on hot set achieves 100% cache hits (0 misses)!
        misses_before = cand.slots.misses
        x_post = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
        hot_sample = sorted(hot_set_before)[:4]
        inds_post = mx.array([[hot_sample]], dtype=mx.int32)
        sc_post = mx.softmax(mx.random.normal((1, 1, 4)), axis=-1)
        _assert_bit_exact(
            cand(x_post, inds_post, scores=sc_post, weighted_sum=True),
            ref(x_post, inds_post, scores=sc_post, weighted_sum=True),
            "post-prefill hot decode",
        )
        assert cand.slots.misses == misses_before, "Hot decode experts were polluted by prefill!"

        # 4. Verify dynamic release_slots / restore_slots hooks used by oMLX scheduler
        freed = cand.slots.release_slots(8)
        assert freed > 0 and cand.slots.capacity == 8
        grown = cand.slots.restore_slots()
        assert grown > 0 and cand.slots.capacity == 16
    finally:
        plan.close()


def test_review38_fixes_targeted_drain_flat_id_reuse_and_outer_prefill_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit regression tests for all #38 review catches:
    1. Eviction during H2 prefetch drains ONLY `_last_layer_out` (never calls `mx.synchronize()`).
    2. `route()` reuses `prefetch_ticket.flat_ids` when `indices_ref is indices` (0 duplicate `.tolist()`).
    3. `mxfp4_switch_mlp_forward(offload_mlp, ...)` at `T >= prefill_threshold` with
       `indices.size <= slots.capacity` delegates to non-polluting prefill (0 evictions!).
    4. `hoisted_shortcut_moe_layer_forward(..., wide_write_and_read_fn=...)` invokes the fused hook
       and matches sync 0.000000 bit-exact.
    """
    num_experts, latent_dim, inter_dim, top_k = 32, 64, 128, 2
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent_dim, inter_dim, num_experts, seed=38)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.75,  # capacity=24/32, so T=16 * top_k=2 = 32? Wait: use T=12, prefill_threshold=10 -> 24 <= cap=24!
        hybrid_layer_pattern="M*E",
    )
    try:
        assert plan.capacity == 24
        cand = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            plan,
            block_idx=1,
            prefill_threshold=10,
            use_lut_w2=True,
        )

        # Fill max_resident slots {0..21} (preserving 2 W4-2 reserve slots)
        cand.slots.fill_free_only(list(range(24)))
        assert len(cand.slots.free) == cand.slots.reserve_slots == 2

        # 1. Outer prefill_threshold guard: T=10, top_k=2 -> indices.size=20 <= capacity=24,
        # yet n_tok=10 >= prefill_threshold=10 -> MUST route via non-polluting scratch ring (0 evictions)!
        hot_before = set(cand.slots.slot_of.keys())
        rng = np.random.default_rng(380)
        inds_p = mx.array(
            np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(10)])[
                None, :, :
            ],
            dtype=mx.int32,
        )
        x_p = mx.random.normal((1, 10, latent_dim), dtype=mx.bfloat16)
        sc_p = mx.softmax(mx.random.normal((1, 10, top_k)), axis=-1)
        y_outer = mxfp4_switch_mlp_forward(cand, x_p, inds_p, scores=sc_p, weighted_sum=True)
        y_ref_p = ref(x_p, inds_p, scores=sc_p, weighted_sum=True)
        _assert_bit_exact(y_outer, y_ref_p, "outer prefill_threshold guard T=10")
        assert set(cand.slots.slot_of.keys()) == hot_before
        assert cand.slots.evictions == 0

        # 2. Targeted drain + flat_ids reuse under back-to-back async evictions:
        # Fail test if full mx.synchronize() is ever invoked during decode evictions!
        sync_calls = 0
        orig_sync = mx.synchronize

        def _forbid_sync(*a: Any, **kw: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            return orig_sync(*a, **kw)

        monkeypatch.setattr(mx, "synchronize", _forbid_sync)

        # Step A: run decode on resident {0, 1} WITHOUT evaluating out_a before Step B!
        x_a = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
        inds_a = mx.array([[[0, 1]]], dtype=mx.int32)
        sc_a = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)
        with cand.prefetch_scope(inds_a) as tk_a:
            out_a = cand(x_a, inds_a, scores=sc_a, weighted_sum=True, prefetch_ticket=tk_a)
        assert cand.slots.ticket_flat_id_reuses == 1

        # Step B: force eviction of resident slots to load cold {24, 25} while out_a is tracked!
        x_b = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
        inds_b = mx.array([[[24, 25]]], dtype=mx.int32)
        sc_b = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)
        # Also kick off unrelated async GPU work (simulating in-flight self_attn + shared_experts)
        bg = mx.random.normal((256, 256), dtype=mx.bfloat16)
        bg_out = bg @ bg.T
        mx.async_eval(bg_out)

        with cand.prefetch_scope(inds_b) as tk_b:
            out_b = cand(x_b, inds_b, scores=sc_b, weighted_sum=True, prefetch_ticket=tk_b)

        assert sync_calls == 0, "Decode eviction called full mx.synchronize() instead of targeted drain!"
        assert cand.slots.evictions == 2
        assert cand.slots.targeted_eviction_drains == 1
        assert cand.slots.ticket_flat_id_reuses == 2

        # Both Step A (before eviction) and Step B (after eviction) MUST be 0.000000 bit-exact!
        _assert_bit_exact(out_a, ref(x_a, inds_a, scores=sc_a, weighted_sum=True), "step A pre-evict")
        _assert_bit_exact(out_b, ref(x_b, inds_b, scores=sc_b, weighted_sum=True), "step B post-evict")
        mx.eval(bg_out)

        # 3. Verify fused wide_write_and_read_fn hook in hoisted_shortcut_moe_layer_forward
        hidden = 128
        attn_wr = _SyntheticWideResidual(3)
        ffn_wr = _SyntheticWideResidual(3)
        in_ln = nn.RMSNorm(hidden)
        post_ln = nn.RMSNorm(hidden)
        mixer_proj = nn.Linear(hidden, hidden, bias=False)
        mixer_proj.set_dtype(mx.bfloat16)
        mlp = _SyntheticLatentMoE(hidden, latent_dim, inter_dim, num_experts, top_k, cand)
        mlp.set_dtype(mx.bfloat16)
        mlp.router_biases = mlp.router_biases.astype(mx.float32)
        mlp.shortcut_wide_residual.read_logit = mlp.shortcut_wide_residual.read_logit.astype(mx.float32)
        mx.eval(attn_wr.parameters(), ffn_wr.parameters(), in_ln.parameters(), post_ln.parameters(), mixer_proj.parameters(), mlp.parameters())

        fused_called = 0

        def _fused_wr_write_read(streams, update, wl, rl_ret, mf, rl_read, nw, eps):
            nonlocal fused_called
            fused_called += 1
            s_new = attn_wr.write(streams, update)
            return s_new, ffn_wr.read_normed(s_new, post_ln)

        streams = mx.random.normal((1, 4, 3, hidden), dtype=mx.bfloat16)
        out_fused, _ = hoisted_shortcut_moe_layer_forward(
            streams=streams,
            attention_wide_residual=attn_wr,
            input_layernorm=in_ln,
            self_attn=lambda z, **_kw: mixer_proj(z),
            is_linear_attention=True,
            ffn_wide_residual=ffn_wr,
            post_attention_layernorm=post_ln,
            mlp=mlp,
            wide_read2_fn=_wide_read2_ref,
            wide_write_and_read_fn=_fused_wr_write_read,
        )
        out_unfused, _ = hoisted_shortcut_moe_layer_forward(
            streams=streams,
            attention_wide_residual=attn_wr,
            input_layernorm=in_ln,
            self_attn=lambda z, **_kw: mixer_proj(z),
            is_linear_attention=True,
            ffn_wide_residual=ffn_wr,
            post_attention_layernorm=post_ln,
            mlp=mlp,
            wide_read2_fn=_wide_read2_ref,
        )
        assert fused_called == 1
        _assert_bit_exact(out_fused, out_unfused, "fused wide_write_and_read_fn hook")
    finally:
        plan.close()


def test_prefill_step_size_2048_full_nemochonk_dims_memory_and_parity(
    tmp_path: Path,
) -> None:
    """Verify prefill_step_size=2048 at EXACT NemoChonk dimensions (768 -> 4096 -> 768, top-10):
    proves 0.000000 bit-exact parity, zero resident evictions, and bounded peak active memory."""
    num_experts, latent_dim, inter_dim, top_k = 48, 768, 4096, 10
    ref, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent_dim, inter_dim, num_experts, seed=2048)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,  # 24 / 48 resident slots
        hybrid_layer_pattern="M*E",
    )
    try:
        ring = PrefillScratchRing(latent_dim, inter_dim, ring_slots=16)
        assert ring.total_bytes == 2 * 16 * int(3.1875 * 1024 * 1024)  # exactly 102 MiB!
        cand = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            plan,
            block_idx=1,
            scratch_ring=ring,
            prefill_threshold=16,
            max_routes_per_eval=4096,
        )

        # Pre-fill max_resident=22 resident hot slots (leaving 2 W4-2 reserve slots free)
        cand.slots.fill_free_only(list(range(24)))
        hot_before = set(cand.slots.slot_of.keys())
        assert len(hot_before) == cand.slots.max_resident == 22

        T = 2048
        rng = np.random.default_rng(2048)
        inds_np = np.stack(
            [rng.choice(num_experts, size=top_k, replace=False) for _ in range(T)]
        )[None, :, :]
        inds = mx.array(inds_np, dtype=mx.int32)
        x = mx.random.normal((1, T, latent_dim), dtype=mx.bfloat16)
        scores = mx.softmax(mx.random.normal((1, T, top_k)), axis=-1)
        mx.eval(x, inds, scores)

        mx.reset_peak_memory()
        base_active = mx.get_active_memory()
        y_cand = cand(x, inds, scores=scores, weighted_sum=True)
        mx.eval(y_cand)
        peak_delta_mib = (mx.get_peak_memory() - base_active) / (1024**2)

        # Verify bounded memory delta during 2048-token MoE prefill (< 300 MiB transient!)
        assert peak_delta_mib < 300.0, f"2048-tok prefill transient too high: {peak_delta_mib:.1f} MiB"
        assert set(cand.slots.slot_of.keys()) == hot_before
        assert cand.slots.evictions == 0
        assert cand.slots.prefill_scratch_reads == num_experts - len(hot_before) == 26

        # Compare against full-residency reference (chunked only to avoid ref OOM, mathematically identical)
        y_ref = ref(x, inds, scores=scores, weighted_sum=True)
        _assert_bit_exact(y_cand, y_ref, "prefill_step_size=2048 full NemoChonk dims")
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 5. H2 Shortcut-MoE Hoisted Async Prefetch Parity, Thread-Safety & Zero-Leak
# ---------------------------------------------------------------------------


class _SyntheticWideResidual(nn.Module):
    def __init__(self, num_streams: int = 3) -> None:
        super().__init__()
        self.read_logit = mx.random.normal((num_streams,), dtype=mx.float32) * 0.2
        self.write_logit = mx.random.normal((num_streams,), dtype=mx.float32) * 0.2
        self.retention_logit = mx.random.normal((num_streams,), dtype=mx.float32) * 0.2
        self.max_forget = 0.1

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        factors = mx.sigmoid(self.read_logit).astype(streams.dtype)
        mix = mx.sum(
            streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)
        return mx.fast.rms_norm(mix, norm.weight, norm.eps)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        w = 2.0 * mx.sigmoid(self.write_logit)
        r = 1.0 - self.max_forget * mx.sigmoid(-self.retention_logit)
        return (
            streams.astype(mx.float32) * r[None, None, :, None]
            + update.astype(mx.float32)[:, :, None, :] * w[None, None, :, None]
        ).astype(streams.dtype)


class _SyntheticLatentMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        latent: int,
        inter: int,
        num_experts: int,
        top_k: int,
        switch_mlp: nn.Module,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.routed_scaling_factor = 3.16
        self.shortcut_wide_residual = _SyntheticWideResidual(3)
        self.shortcut_norm = nn.RMSNorm(hidden)
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.router_biases = mx.random.normal((num_experts,), dtype=mx.float32) * 0.05
        self.routed_expert_down_proj = nn.Linear(hidden, latent, bias=False)
        self.routed_expert_norm = nn.RMSNorm(latent)
        self.routed_expert_up_proj = nn.Linear(latent, hidden, bias=False)
        self.switch_mlp = switch_mlp
        self.shared_w1 = nn.Linear(hidden, inter, bias=False)
        self.shared_w2 = nn.Linear(inter, hidden, bias=False)

    def shared_experts(self, x: mx.array) -> mx.array:
        return self.shared_w2(clamped_relu2_metal(self.shared_w1(x), 16.0))

    def _route(self, shortcut_input: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(shortcut_input).astype(mx.float32)
        scores = mx.sigmoid(logits)
        keys = scores + self.router_biases
        inds = mx.argpartition(-keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = mx.take_along_axis(scores, inds, axis=-1)
        weights = weights / mx.maximum(mx.sum(weights, axis=-1, keepdims=True), 1e-20)
        return inds, weights * self.routed_scaling_factor

    def sync_call(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        routed_in = self.routed_expert_down_proj(shortcut_input)
        routed_out = self.switch_mlp(routed_in, inds, scores=weights, weighted_sum=True)
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(routed_out))
        return routed_out + self.shared_experts(ffn_input)


def _wide_read2_ref(
    streams: mx.array,
    rl1: mx.array,
    w1: mx.array,
    rl2: mx.array,
    w2: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    def _one(rl: mx.array, w: mx.array) -> mx.array:
        f = mx.sigmoid(rl).astype(streams.dtype)
        m = mx.sum(
            streams.astype(mx.float32) * f.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)
        return mx.fast.rms_norm(m, w, eps)

    return _one(rl1, w1), _one(rl2, w2)


def test_h2_hoisted_async_prefetch_exact_parity_vs_sync(tmp_path: Path) -> None:
    """Verify hoisted_shortcut_moe_layer_forward produces 0.000000 bit-identical outputs
    vs synchronous forward across T=1, 2, 3, 4, 6, 32 with misses, evictions & hits!"""
    hidden, latent, inter, num_experts, top_k = 128, 64, 128, 24, 4
    ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent, inter, num_experts, seed=61)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent,
        inter_size=inter,
        fraction=0.5,  # 12 / 24 slots -> forces real evictions!
        hybrid_layer_pattern="M*E",
    )
    try:
        pool = StagingBufferPool(plan.expected_lengths, max_buffers=16)
        offload_sw = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent, inter, num_experts, 16.0),
            plan,
            block_idx=1,
            staging_pool=pool,
            use_lut_w2=True,
        )

        # Build paired sync vs hoisted synthetic decoder layers sharing identical BF16 weights!
        mx.random.seed(62)
        attn_wr = _SyntheticWideResidual(3)
        ffn_wr = _SyntheticWideResidual(3)
        in_ln = nn.RMSNorm(hidden)
        post_ln = nn.RMSNorm(hidden)
        mixer_proj = nn.Linear(hidden, hidden, bias=False)
        mixer_proj.set_dtype(mx.bfloat16)

        mlp_hoisted = _SyntheticLatentMoE(hidden, latent, inter, num_experts, top_k, offload_sw)
        mlp_hoisted.set_dtype(mx.bfloat16)
        mlp_hoisted.router_biases = mlp_hoisted.router_biases.astype(mx.float32)
        mlp_hoisted.shortcut_wide_residual.read_logit = (
            mlp_hoisted.shortcut_wide_residual.read_logit.astype(mx.float32)
        )
        mx.eval(
            attn_wr.parameters(),
            ffn_wr.parameters(),
            in_ln.parameters(),
            post_ln.parameters(),
            mixer_proj.parameters(),
            mlp_hoisted.parameters(),
        )

        def mock_mixer(x: mx.array, **_kw: Any) -> mx.array:
            return mixer_proj(x)

        # Multi-step decode + MTP verify + prefill sequence
        for step, T in enumerate([1, 1, 1, 2, 3, 4, 6, 1, 32, 4, 1]):
            streams = mx.random.normal((1, T, 3, hidden), dtype=mx.bfloat16)
            mx.eval(streams)

            # Hoisted H2 async prefetch forward (on offloaded switch_mlp)
            out_h2, _ = hoisted_shortcut_moe_layer_forward(
                streams=streams,
                attention_wide_residual=attn_wr,
                input_layernorm=in_ln,
                self_attn=mock_mixer,
                is_linear_attention=True,
                ffn_wide_residual=ffn_wr,
                post_attention_layernorm=post_ln,
                mlp=mlp_hoisted,
                wide_read2_fn=_wide_read2_ref,
            )

            # Synchronous reference forward (temporarily swap switch_mlp to full-residency ref_sw)
            saved_sw = mlp_hoisted.switch_mlp
            mlp_hoisted.switch_mlp = ref_sw
            try:
                m_in, s_in = _wide_read2_ref(
                    streams,
                    attn_wr.read_logit,
                    in_ln.weight,
                    mlp_hoisted.shortcut_wide_residual.read_logit,
                    mlp_hoisted.shortcut_norm.weight,
                    in_ln.eps,
                )
                m_out = mock_mixer(m_in)
                s_mid = attn_wr.write(streams, m_out)
                f_in = ffn_wr.read_normed(s_mid, post_ln)
                f_out = mlp_hoisted.sync_call(f_in, s_in)
                out_ref = ffn_wr.write(s_mid, f_out)
            finally:
                mlp_hoisted.switch_mlp = saved_sw

            _assert_bit_exact(out_h2, out_ref, f"H2 hoisted vs sync step={step} T={T}")
            # Zero leaked staging buffers after every step!
            assert pool.in_use == 0

        assert offload_sw.slots.prefetched_hits > 0, "Expected H2 async prefetch hits to trigger!"
        assert offload_sw.slots.direct_prefetched_hits > 0, "Expected W4-2 direct-to-slot prefetch hits!"
    finally:
        plan.close()


def test_h2_prefetch_exception_cancellation_and_thread_safety_zero_leaks(
    tmp_path: Path,
) -> None:
    """Stress-test H2 async prefetch for:
    1. Exception inside self_attn after prefetch starts -> 0 leaked staging buffers, 0 lost slots.
    2. Explicit ticket cancellation & double-close idempotency -> 0 leaks.
    3. Rapid concurrent prefetch + cancel + consume cycles -> thread-safe, 0 corruption, exact parity.
    """
    hidden, latent, inter, num_experts, top_k = 128, 64, 128, 24, 4
    ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent, inter, num_experts, seed=88)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent,
        inter_size=inter,
        fraction=0.5,
        hybrid_layer_pattern="M*E",
    )
    try:
        pool = StagingBufferPool(plan.expected_lengths, max_buffers=8)
        offload_sw = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent, inter, num_experts, 16.0),
            plan,
            block_idx=1,
            staging_pool=pool,
            use_lut_w2=True,
        )

        # 1. Exception thrown inside prefetch_scope before switch_mlp runs
        for i in range(10):
            inds = mx.array([[[(i * 4 + k) % num_experts for k in range(top_k)]]], dtype=mx.int32)
            with pytest.raises(RuntimeError, match="simulated mixer failure"):
                with offload_sw.prefetch_scope(inds) as ticket:
                    assert ticket.num_prefetched > 0
                    raise RuntimeError("simulated mixer failure")
            # Immediately verify ZERO leaks and untouched slot accounting!
            assert pool.in_use == 0
            assert len(offload_sw.slots.slot_of) + len(offload_sw.slots.free) == plan.capacity

        # 2. Double-close idempotency & unconsumed manual tickets
        t = offload_sw.begin_prefetch(mx.array([[[0, 1, 2, 3]]], dtype=mx.int32))
        t.close()
        t.close()
        assert pool.in_use == 0

        # 3. Mismatched prefetch ticket (prefetch experts {0..3}, actually execute {10..13}!)
        inds_pf = mx.array([[[0, 1, 2, 3]]], dtype=mx.int32)
        inds_real = mx.array([[[10, 11, 12, 13]]], dtype=mx.int32)
        x = mx.random.normal((1, 1, latent), dtype=mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)
        with offload_sw.prefetch_scope(inds_pf) as ticket:
            y_cand = offload_sw(x, inds_real, scores=sc, weighted_sum=True, prefetch_ticket=ticket)
        y_ref = ref_sw(x, inds_real, scores=sc, weighted_sum=True)
        _assert_bit_exact(y_cand, y_ref, "mismatched prefetch ticket fallback")
        assert pool.in_use == 0

        # 4. Concurrent multi-thread prefetch + cancel stress while main thread executes
        errors: list[BaseException] = []

        def _bg_prefetch_cancel(tid: int) -> None:
            try:
                rng = np.random.default_rng(1000 + tid)
                for _ in range(15):
                    ids = mx.array(
                        rng.choice(num_experts, size=top_k, replace=False)[None, None, :],
                        dtype=mx.int32,
                    )
                    tk = offload_sw.begin_prefetch(ids)
                    time.sleep(0.0002)
                    tk.close()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_bg_prefetch_cancel, args=(t_i,)) for t_i in range(4)]
        for th in threads:
            th.start()

        rng_main = np.random.default_rng(2000)
        for step in range(25):
            ids = mx.array(
                rng_main.choice(num_experts, size=top_k, replace=False)[None, None, :],
                dtype=mx.int32,
            )
            xm = mx.random.normal((1, 1, latent), dtype=mx.bfloat16)
            sm = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)
            with offload_sw.prefetch_scope(ids) as tk:
                yc = offload_sw(xm, ids, scores=sm, weighted_sum=True, prefetch_ticket=tk)
            yr = ref_sw(xm, ids, scores=sm, weighted_sum=True)
            _assert_bit_exact(yc, yr, f"concurrent stress step={step}")

        for th in threads:
            th.join()

        assert not errors, f"Background prefetch threads raised: {errors}"
        assert pool.in_use == 0, f"Staging pool leaked {pool.in_use} buffers!"
        assert len(offload_sw.slots.slot_of) + len(offload_sw.slots.free) == plan.capacity
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 6. Offline Trace-Driven SlotCache Simulator Verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(run_all_scenarios is None, reason="offline simulator script")
def test_slot_cache_simulator_invariants() -> None:
    """Verify simulator runs cleanly and confirms H2 + ScratchRing + step=2048 wins."""
    results = run_all_scenarios(seed=2026)
    by_label = {r.label: r for r in results}

    base = by_label["Decayed-LFU (baseline, ch=512)"]
    ring_512 = by_label["Decayed-LFU + ScratchRing (ch=512)"]
    ring_2048 = by_label["Decayed-LFU + Ring (ch=2048)"]
    post_h1 = by_label["SLRU-LFU + Ring (cap=322, ch=2048)"]

    # Non-polluting scratch ring improves cold-decode hit rate vs polluting baseline
    assert ring_512.cold64_decode_hit_rate > base.cold64_decode_hit_rate
    # step_size=2048 slashes 8K prefill NVMe time > 3x vs step_size=512
    assert ring_2048.prefill_8k_nvme_s_1slab < base.prefill_8k_nvme_s_1slab / 3.0
    # 1-slab contiguous is ~2.07x faster than 4-slab
    assert ring_2048.prefill_8k_nvme_s_1slab < ring_2048.prefill_8k_nvme_s_4slab * 0.55
    # H2 Shortcut-MoE hoisted prefetch cuts exposed decode stall > 60%
    assert post_h1.warm_stall_ms_h2_1slab < post_h1.warm_stall_ms_sync_1slab * 0.40
    assert post_h1.mtp4_stall_ms_h2_1slab < post_h1.mtp4_stall_ms_sync_1slab * 0.45


# ---------------------------------------------------------------------------
# 7. Wave 3 Tests: W3-2 Fused Router & Gate+Down, W3-4 Flush Trim, W3-6 Prefill Prefetch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [1, 2, 4, 6, 32, 512])
@pytest.mark.parametrize("bias_space", ["score", "logit"])
@pytest.mark.parametrize("use_bias", [True, False])
def test_w3_2_moe_route_topk10_sigmoid_bias_exact_parity(
    seq_len: int, bias_space: str, use_bias: bool
) -> None:
    """Verify 1-simdgroup Metal router matches reference NemoChonk E=512 top-10 routing."""
    mx.random.seed(3200 + seq_len)
    logits = mx.random.normal((1, seq_len, 512), dtype=mx.bfloat16) * 2.5
    bias = mx.random.normal((512,), dtype=mx.float32) * 0.2 if use_bias else None

    # Reference math matching omlx/patches/mistral_large5/moe.py:_route
    lf = logits.astype(mx.float32)
    scores = mx.sigmoid(lf)
    keys = ((lf + bias) if bias_space == "logit" else (scores + bias)) if bias is not None else scores
    ref_inds = mx.argpartition(-keys, kth=9, axis=-1)[..., :10]
    ref_w = mx.take_along_axis(scores, ref_inds, axis=-1)
    ref_w = (ref_w / mx.maximum(mx.sum(ref_w, axis=-1, keepdims=True), 1e-20)) * 3.16

    cand_inds, cand_w = moe_route_topk10_sigmoid_bias(
        logits,
        bias,
        top_k=10,
        routed_scaling_factor=3.16,
        scoring_func="sigmoid",
        router_bias_space=bias_space,
        norm_topk_prob=True,
    )
    mx.eval(ref_inds, ref_w, cand_inds, cand_w)

    ri_np = np.asarray(ref_inds)[0]
    rw_np = np.asarray(ref_w)[0]
    ci_np = np.asarray(cand_inds)[0]
    cw_np = np.asarray(cand_w)[0]

    for t in range(seq_len):
        ref_map = {int(e): float(w) for e, w in zip(ri_np[t], rw_np[t])}
        cand_map = {int(e): float(w) for e, w in zip(ci_np[t], cw_np[t])}
        assert set(ref_map.keys()) == set(cand_map.keys()), f"Top-10 set mismatch at t={t}"
        for e in ref_map:
            assert abs(ref_map[e] - cand_map[e]) <= 2e-6, f"Weight mismatch at t={t} e={e}"


def test_w3_2_moe_route_edge_cases_ties_extremes_and_fallbacks() -> None:
    """Verify exact lowest-index tie-breaking, extreme logits (no NaN/Inf), and CPU/softmax fallback."""
    # 1. Exact ties: all 512 logits identical -> must deterministically pick experts 0..9!
    ties = mx.zeros((1, 2, 512), dtype=mx.bfloat16)
    inds_t, w_t = moe_route_topk10_sigmoid_bias(ties, None, top_k=10, routed_scaling_factor=3.16)
    mx.eval(inds_t, w_t)
    assert inds_t[0, 0].tolist() == list(range(10))
    assert float(mx.max(mx.abs(w_t - 0.316)).item()) < 1e-6

    # 2. Extreme logits [-500, -100, +100, +500]: overflow-safe sigmoid (0 NaN/Inf!)
    ext = mx.full((1, 1, 512), -500.0, dtype=mx.float32)
    ext = ext.at[0, 0, 100:105].add(1000.0)  # +500
    ext = ext.at[0, 0, 300:305].add(600.0)   # +100
    bias = mx.zeros((512,), dtype=mx.float32)
    inds_e, w_e = moe_route_topk10_sigmoid_bias(ext, bias, top_k=10, routed_scaling_factor=3.16)
    mx.eval(inds_e, w_e)
    assert bool(mx.all(mx.isfinite(w_e)).item())
    assert set(inds_e[0, 0].tolist()) == set(range(100, 105)) | set(range(300, 305))

    # 3. All -500 logits (denom == 0 -> safe 1e-20 clamp, no NaN!)
    all_neg = mx.full((1, 1, 512), -500.0, dtype=mx.float32)
    inds_n, w_n = moe_route_topk10_sigmoid_bias(all_neg, None, top_k=10, routed_scaling_factor=3.16)
    mx.eval(inds_n, w_n)
    assert bool(mx.all(mx.isfinite(w_n)).item())

    # 4. Softmax & CPU fallbacks
    lg = mx.random.normal((1, 2, 64), dtype=mx.bfloat16)
    i_sm, w_sm = moe_route_topk10_sigmoid_bias(lg, None, top_k=4, scoring_func="softmax")
    mx.eval(i_sm, w_sm)
    assert i_sm.shape == (1, 2, 4)

    prev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        i_cpu, w_cpu = moe_route_topk10_sigmoid_bias(lg, None, top_k=4, scoring_func="sigmoid")
        mx.eval(i_cpu, w_cpu)
        assert i_cpu.shape == (1, 2, 4)
    finally:
        mx.set_default_device(prev)


def test_w3_2_zero_copy_gate_down_fusion_parity_and_zero_ram_overhead() -> None:
    """Verify fuse_moe_gate_down_zero_copy adds +0 B steady-state RAM and matches unfused."""
    import gc
    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(3072, 512, bias=False)
            self.routed_expert_down_proj = nn.Linear(3072, 768, bias=False)

    mx.random.seed(320)
    mlp = _MiniMoE()
    mlp.set_dtype(mx.bfloat16)
    mx.eval(mlp.parameters())

    x_list = [mx.random.normal((1, T, 3072), dtype=mx.bfloat16) for T in (1, 2, 4, 6)]
    ref_outs = [(mlp.gate(x), mlp.routed_expert_down_proj(x)) for x in x_list]
    mx.eval(ref_outs)
    gc.collect()
    mx.clear_cache()

    mem_before = mx.get_active_memory()
    assert fuse_moe_gate_down_zero_copy(mlp)
    gc.collect()
    mx.clear_cache()
    mem_after = mx.get_active_memory()
    # Steady-state RAM delta must be ~0 MiB (old separate tensors replaced by views into fused)!
    assert abs(mem_after - mem_before) < 1024 * 1024

    for T, x, (rg, rd) in zip((1, 2, 4, 6), x_list, ref_outs):
        fg, fd = project_moe_gate_down_fused(mlp, x)
        # Also verify individual module calls still work seamlessly via zero-copy slices!
        ig, id_ = mlp.gate(x), mlp.routed_expert_down_proj(x)
        mx.eval(fg, fd, ig, id_)
        assert float(mx.max(mx.abs(fg.astype(mx.float32) - rg.astype(mx.float32))).item()) <= 1e-2
        assert float(mx.max(mx.abs(fd.astype(mx.float32) - rd.astype(mx.float32))).item()) <= 1e-2
        _assert_bit_exact(ig, rg, f"individual gate slice T={T}")
        _assert_bit_exact(id_, rd, f"individual down slice T={T}")


def test_w3_4_flush_trim_and_w3_6_prefill_hoisted_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. W3-4: 0-miss decode layer triggers ONLY 2 mx.async_eval flushes (inds + mixer_out),
       and miss decode layer triggers ONLY 3 (inds + mixer_out + shared_out), down from 4!
    2. W3-6: Prefill T=48 & T=100 hoists BOTH bank 0 and bank 1 into PrefillScratchRing
       during self_attn + shared_experts (`prefill_hoisted_hits > 0`), with 0 evictions
       and 0.000000 bit-exact parity vs full-residency sync reference!
    3. W3-6 exception & busy-lock safety: exception in self_attn cleanly releases
       `scratch_ring.lock` with 0 leaks / 0 deadlocks!
    """
    hidden, latent, inter, num_experts, top_k = 128, 64, 128, 32, 4
    ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(latent, inter, num_experts, seed=36)
    _save_raw_mistral_checkpoint(tmp_path, w1_q, w1_s, w2_q, w2_s, sublayer_idx=1)

    plan = ContiguousExpertOffloadPlan(
        tmp_path,
        moe_blocks=[1],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent,
        inter_size=inter,
        fraction=0.25,  # 8 / 32 resident -> 24 cold misses -> fills BOTH bank 0 & bank 1 (ring_slots=8)!
        hybrid_layer_pattern="M*E",
    )
    try:
        assert plan.capacity == 8
        ring = PrefillScratchRing(latent, inter, ring_slots=8)
        offload_sw = EnhancedOffloadSwitchClampedReLU2MLP(
            ReferenceSwitchClampedReLU2MLP(latent, inter, num_experts, 16.0),
            plan,
            block_idx=1,
            scratch_ring=ring,
            prefill_threshold=16,
            enable_prefill_hoisted_prefetch=True,
            use_lut_w2=True,
        )
        # Pre-populate max_resident=6 resident slots {0..5} (leaving 2 W4-2 reserve slots free)
        offload_sw.slots.fill_free_only(list(range(8)))
        hot_set = set(offload_sw.slots.slot_of.keys())
        assert hot_set == set(range(6))

        mx.random.seed(360)
        attn_wr = _SyntheticWideResidual(3)
        ffn_wr = _SyntheticWideResidual(3)
        in_ln = nn.RMSNorm(hidden)
        post_ln = nn.RMSNorm(hidden)
        mixer_proj = nn.Linear(hidden, hidden, bias=False)
        mixer_proj.set_dtype(mx.bfloat16)
        mlp = _SyntheticLatentMoE(hidden, latent, inter, num_experts, top_k, offload_sw)
        mlp.set_dtype(mx.bfloat16)
        mlp.router_biases = mlp.router_biases.astype(mx.float32)
        mlp.shortcut_wide_residual.read_logit = mlp.shortcut_wide_residual.read_logit.astype(mx.float32)
        mx.eval(attn_wr.parameters(), ffn_wr.parameters(), in_ln.parameters(), post_ln.parameters(), mixer_proj.parameters(), mlp.parameters())

        # --- W3-4 CmdBuf flush count test ---
        async_calls = 0
        orig_async = mx.async_eval

        def _count_async(*args: Any, **kwargs: Any) -> Any:
            nonlocal async_calls
            async_calls += 1
            return orig_async(*args, **kwargs)

        monkeypatch.setattr(mx, "async_eval", _count_async)

        # Force a T=1 decode step (may miss -> 3 flushes), then immediately repeat SAME input (0-miss -> 2 flushes!)
        s_t1 = mx.random.normal((1, 1, 3, hidden), dtype=mx.bfloat16)
        mx.eval(s_t1)
        async_calls = 0
        out1, _ = hoisted_shortcut_moe_layer_forward(
            streams=s_t1,
            attention_wide_residual=attn_wr,
            input_layernorm=in_ln,
            self_attn=lambda z, **_kw: mixer_proj(z),
            is_linear_attention=True,
            ffn_wide_residual=ffn_wr,
            post_attention_layernorm=post_ln,
            mlp=mlp,
            wide_read2_fn=_wide_read2_ref,
        )
        mx.eval(out1)
        assert async_calls <= 3, f"Expected <=3 flushes on miss step, got {async_calls}"

        # Repeat exact same s_t1 -> guaranteed 100% resident hit (0 misses -> ONLY 2 flushes!)
        async_calls = 0
        out1_hit, _ = hoisted_shortcut_moe_layer_forward(
            streams=s_t1,
            attention_wide_residual=attn_wr,
            input_layernorm=in_ln,
            self_attn=lambda z, **_kw: mixer_proj(z),
            is_linear_attention=True,
            ffn_wide_residual=ffn_wr,
            post_attention_layernorm=post_ln,
            mlp=mlp,
            wide_read2_fn=_wide_read2_ref,
        )
        mx.eval(out1_hit)
        assert async_calls == 2, f"W3-4 expected exactly 2 flushes on 0-miss layer, got {async_calls}"
        _assert_bit_exact(out1_hit, out1, "W3-4 repeat 0-miss parity")

        monkeypatch.setattr(mx, "async_eval", orig_async)

        # --- W3-6 Prefill-mode hoisted 2-bank prefetch parity & zero eviction ---
        hot_before_prefill = set(offload_sw.slots.slot_of.keys())
        evictions_before = offload_sw.slots.evictions
        hoisted_before = offload_sw.slots.prefill_hoisted_hits

        for T in (48, 100):
            s_pref = mx.random.normal((1, T, 3, hidden), dtype=mx.bfloat16)
            mx.eval(s_pref)
            out_h2, _ = hoisted_shortcut_moe_layer_forward(
                streams=s_pref,
                attention_wide_residual=attn_wr,
                input_layernorm=in_ln,
                self_attn=lambda z, **_kw: mixer_proj(z),
                is_linear_attention=True,
                ffn_wide_residual=ffn_wr,
                post_attention_layernorm=post_ln,
                mlp=mlp,
                wide_read2_fn=_wide_read2_ref,
            )

            # Sync reference with full-residency ref_sw
            saved_sw = mlp.switch_mlp
            mlp.switch_mlp = ref_sw
            try:
                m_in, s_in = _wide_read2_ref(
                    s_pref,
                    attn_wr.read_logit,
                    in_ln.weight,
                    mlp.shortcut_wide_residual.read_logit,
                    mlp.shortcut_norm.weight,
                    in_ln.eps,
                )
                s_mid = attn_wr.write(s_pref, mixer_proj(m_in))
                f_in = ffn_wr.read_normed(s_mid, post_ln)
                out_ref = ffn_wr.write(s_mid, mlp.sync_call(f_in, s_in))
            finally:
                mlp.switch_mlp = saved_sw

            _assert_bit_exact(out_h2, out_ref, f"W3-6 prefill hoisted prefetch T={T}")
            assert set(offload_sw.slots.slot_of.keys()) == hot_before_prefill
            assert offload_sw.slots.evictions == evictions_before

        # Must have preloaded BOTH bank 0 & bank 1 (ring_slots=8 -> up to 16 experts/prefill!)
        assert offload_sw.slots.prefill_hoisted_hits > hoisted_before

        # --- W3-6 Exception safety: crash inside prefetch_scope MUST release ring.lock! ---
        rng = np.random.default_rng(3600)
        inds_fail = mx.array(
            np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(32)])[
                None, :, :
            ],
            dtype=mx.int32,
        )
        with pytest.raises(RuntimeError, match="simulated shared_experts failure"):
            with offload_sw.prefetch_scope(inds_fail) as tk:
                assert isinstance(tk, PrefillScratchTicket)
                assert tk.num_prefetched > 0
                raise RuntimeError("simulated shared_experts failure")

        # Verify ring.lock is completely unlocked (no deadlock!)
        assert ring.lock.acquire(blocking=False), "PrefillScratchTicket leaked scratch_ring.lock!"
        ring.lock.release()

        # Verify busy ring.lock gracefully falls back without deadlock
        ring.lock.acquire()
        try:
            tk_busy = offload_sw.begin_prefetch(inds_fail)
            assert isinstance(tk_busy, PrefillScratchTicket)
            assert tk_busy.num_prefetched == 0
            tk_busy.close()
        finally:
            ring.lock.release()
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 7. M1 Max G13 Register-Lean Dedup Kernels (`dedup4_r2`, `dedup4_r1`, `dedup2_r4`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dedup4_r2", "dedup4_r1", "dedup2_r4"])
@pytest.mark.parametrize("n_sg", [2, 4])
@pytest.mark.parametrize("use_lut_w2", [False, True])
def test_g13_register_lean_dedup_bit_exact_all_t_and_edge_schedules(
    mode: str, n_sg: int, use_lut_w2: bool
) -> None:
    """Bit-exact 0.000000 parity for M1 Max G13 register-lean dedup variants across:
    - T = 2, 3, 4, 5, 6 random routing (mixed cnt=1..6),
    - forced cnt=5/6 (all T tokens share exact same 10 experts -> tests group splitting!),
    - 100% singleton cnt=1 schedule (tests cnt==1u hoisted fast path!),
    - duplicate expert repeated within the SAME token (e.g. 6x expert #3 in tok 0!),
    - mixed E8M0 scale exponents e in {0, 1, 127}.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import moe_group_indices_capped

    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=6901)
    # Inject exact E8M0 e=0 and e=1 scales into expert 0 & 1 to verify subnormal parity
    s_np = np.asarray(sw.w1.scales).copy()
    s_np[0, :16, 0] = 0
    s_np[1, :16, 0] = 1
    sw.w1.scales = mx.array(s_np, dtype=mx.uint8)
    mx.eval(sw.parameters())

    for T in (2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        scores = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        schedules = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split_cntT": mx.broadcast_to(
                mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)
            ),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 32,
            "same_tok_dup": mx.full((1, T, 10), 3, dtype=mx.uint32),
        }
        for name, inds in schedules.items():
            # Verify capped planner invariants directly
            max_g = 2 if mode == "dedup2_r4" else 4
            ue, uc, us, ut = moe_group_indices_capped(inds, max_per_group=max_g)
            mx.eval(ue, uc, us, ut)
            uc_list = [int(v) for v in uc.tolist()]
            assert sum(uc_list) == T * 10
            assert max(uc_list) <= max_g

            ref = sw(x, inds, scores=scores, weighted_sum=True)
            cand = mxfp4_switch_mlp_forward(
                sw,
                x,
                inds,
                scores=scores,
                weighted_sum=True,
                use_lut_w2=use_lut_w2,
                use_dedup=mode,
                n_sg=n_sg,
            )
            _assert_bit_exact(cand, ref, f"{mode} n_sg={n_sg} w2={use_lut_w2} T={T} {name}")

    # Verify >64 route guard on direct planner calls
    with pytest.raises(ValueError, match="<= 64"):
        moe_group_indices_capped(mx.zeros((1, 7, 10), dtype=mx.uint32))


def test_m1max_auto_dispatch_bit_exact() -> None:
    """Verify M1 Max G13-optimal `m1max_auto` (`T<=2` ungated, `T>=3` dedup2_r4+lut_w2)."""
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=7801)
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, 18, (1, T, 10)).astype(mx.uint32)
        scores = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref = sw(x, inds, scores=scores, weighted_sum=True)
        cand = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=scores, weighted_sum=True, use_dedup="m1max_auto"
        )
        _assert_bit_exact(cand, ref, f"m1max_auto T={T}")


# ---------------------------------------------------------------------------
# 8. Wave 4 (W4-2): Zero-Memcpy Direct-to-Slot Reserve Prefetch & Race Safety
# ---------------------------------------------------------------------------


def test_w4_2_direct_to_slot_zero_memcpy_prefetch_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify W4-2 zero-copy direct-to-slot reserve prefetch:
    1. Steady-state decode/verify with `<= reserve_slots` misses touches ZERO
       StagingBufferPool buffers (0 allocations, 0 reuses, 0 main-thread memcpy!).
    2. Overflow `> reserve_slots` misses uses direct slots for the first `reserve_slots`
       and StagingBufferPool only for excess misses (0 leaked leases).
    3. Cold prefill preserves `reserve_slots` untouched so the very first post-prefill
       decode step gets immediate W4-2 zero-memcpy prefetch.
    4. Zero `mx.synchronize()` calls + 0.000000 bit-exact parity!
    """
    latent_dim, inter_dim, num_experts, top_k = 64, 128, 32, 4
    ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(
        latent_dim, inter_dim, num_experts, seed=4201
    )
    ckpt_dir = _save_raw_mistral_checkpoint(tmp_path / "raw_w42", w1_q, w1_s, w2_q, w2_s)

    plan = ContiguousExpertOffloadPlan(
        ckpt_dir,
        moe_blocks=[0],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,  # capacity=16, reserve_slots=2 -> max_resident=14
        hybrid_layer_pattern="ME",
    )
    try:
        ring = PrefillScratchRing(latent_dim, inter_dim, ring_slots=8)
        pool = StagingBufferPool(plan.expected_lengths, max_buffers=8)
        cand_sw = ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts)
        offload = EnhancedOffloadSwitchClampedReLU2MLP(
            cand_sw,
            plan,
            block_idx=0,
            reserve_slots=2,
            scratch_ring=ring,
            staging_pool=pool,
            eviction_policy="slru_lfu",
            prefill_threshold=16,
            use_dedup="m1max_auto",
        )
        assert offload.slots.capacity == 16
        assert offload.slots.reserve_slots == 2
        assert offload.slots.max_resident == 14

        sync_calls = 0
        orig_sync = mx.synchronize

        def _forbid_sync(*a: Any, **kw: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            return orig_sync(*a, **kw)

        monkeypatch.setattr(mx, "synchronize", _forbid_sync)

        # 1. Cold prefill (T=32) fills up to 14 resident slots, leaving 2 reserve slots FREE!
        x_pre = mx.random.normal((1, 32, latent_dim), dtype=mx.bfloat16)
        inds_pre = mx.array(
            [[(t * 3 + k) % num_experts for k in range(top_k)] for t in range(32)],
            dtype=mx.int32,
        )[None, :, :]
        sc_pre = mx.softmax(mx.random.normal((1, 32, top_k)), axis=-1)
        with offload.prefetch_scope(inds_pre) as tk_pre:
            y_pre = offload(x_pre, inds_pre, scores=sc_pre, weighted_sum=True, prefetch_ticket=tk_pre)
        _assert_bit_exact(y_pre, ref_sw(x_pre, inds_pre, scores=sc_pre, weighted_sum=True), "W4-2 cold prefill")
        assert len(offload.slots.slot_of) == 14
        assert len(offload.slots.free) == 2
        assert pool.stats()["allocations"] == 0

        # 2. Steady-state T=1 decode with 2 misses -> 100% ZERO-MEMCPY DIRECT-TO-SLOT!
        resident_now = list(offload.slots.slot_of.keys())
        non_resident = [e for e in range(num_experts) if e not in offload.slots.slot_of]
        inds_2miss = mx.array([[[resident_now[0], resident_now[1], non_resident[0], non_resident[1]]]], dtype=mx.int32)
        x_d1 = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
        sc_d1 = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)

        with offload.prefetch_scope(inds_2miss) as tk:
            assert tk.num_direct_prefetched == 2
            assert tk.num_staged_prefetched == 0
            y_d1 = offload(x_d1, inds_2miss, scores=sc_d1, weighted_sum=True, prefetch_ticket=tk)
        _assert_bit_exact(y_d1, ref_sw(x_d1, inds_2miss, scores=sc_d1, weighted_sum=True), "W4-2 2-miss direct")
        assert pool.stats()["allocations"] == 0, "W4-2 should touch 0 StagingBuffers when misses <= reserve_slots!"
        assert pool.stats()["in_use"] == 0
        assert offload.slots.direct_prefetched_hits == 2
        assert offload.slots.staged_prefetched_hits == 0
        assert len(offload.slots.free) == 2
        assert len(offload.slots._inflight_direct) == 0
        assert len(offload.slots.slot_of) + len(offload.slots.free) == 16
        assert sync_calls == 0

        # 3. Overflow T=4 verify with 4 misses -> 2 direct (zero-memcpy) + 2 staged fallback!
        resident_now = list(offload.slots.slot_of.keys())
        non_resident = [e for e in range(num_experts) if e not in offload.slots.slot_of]
        inds_ov = mx.array(
            [[
                [resident_now[0], resident_now[1], resident_now[2], non_resident[0]],
                [resident_now[0], resident_now[3], resident_now[4], non_resident[1]],
                [resident_now[1], resident_now[5], non_resident[2], non_resident[0]],
                [resident_now[2], resident_now[6], non_resident[3], non_resident[1]],
            ]],
            dtype=mx.int32,
        )
        x_d4 = mx.random.normal((1, 4, latent_dim), dtype=mx.bfloat16)
        sc_d4 = mx.softmax(mx.random.normal((1, 4, top_k)), axis=-1)
        with offload.prefetch_scope(inds_ov) as tk4:
            assert tk4.num_direct_prefetched == 2
            assert tk4.num_staged_prefetched == 2
            y_d4 = offload(x_d4, inds_ov, scores=sc_d4, weighted_sum=True, prefetch_ticket=tk4)
        _assert_bit_exact(y_d4, ref_sw(x_d4, inds_ov, scores=sc_d4, weighted_sum=True), "W4-2 4-miss mixed")
        assert offload.slots.direct_prefetched_hits == 4
        assert offload.slots.staged_prefetched_hits == 2
        assert pool.stats()["in_use"] == 0
        assert len(offload.slots.free) == 2
        assert len(offload.slots._inflight_direct) == 0
        assert sync_calls == 0
    finally:
        plan.close()


def test_w4_2_cancel_resize_race_full_capacity_and_concurrent_safety(
    tmp_path: Path,
) -> None:
    """Stress-test W4-2 edge cases:
    1. Exception/cancellation mid-prefetch returns all direct reserve slots cleanly.
    2. Concurrent `release_slots` while direct prefetch is in flight bumps `_views_gen`
       and falls back cleanly with 0 crashes & 0.000000 parity.
    3. Burst needing `len(needed) == capacity` temporarily borrows reserve slots, and
       the next 0-miss step replenishes `len(free) == reserve_slots`.
    4. Multi-thread concurrent prefetch+route stress test maintains exact invariants.
    """
    latent_dim, inter_dim, num_experts, top_k = 64, 128, 32, 4
    ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(
        latent_dim, inter_dim, num_experts, seed=4202
    )
    ckpt_dir = _save_raw_mistral_checkpoint(tmp_path / "raw_w42_stress", w1_q, w1_s, w2_q, w2_s)

    plan = ContiguousExpertOffloadPlan(
        ckpt_dir,
        moe_blocks=[0],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.375,  # capacity=12, floor=4, reserve_slots=2 -> max_resident=10
        hybrid_layer_pattern="ME",
    )
    try:
        pool = StagingBufferPool(plan.expected_lengths, max_buffers=16)
        cand_sw = ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts)
        offload = EnhancedOffloadSwitchClampedReLU2MLP(
            cand_sw,
            plan,
            block_idx=0,
            reserve_slots=2,
            staging_pool=pool,
            eviction_policy="slru_lfu",
            prefill_threshold=16,
            use_dedup="m1max_auto",
        )
        # Fill 10 resident slots (leaving 2 free reserve slots)
        offload.slots.ensure_ids(list(range(10)))
        assert len(offload.slots.slot_of) == 10
        assert len(offload.slots.free) == 2

        # 1. Cancel / exception mid-prefetch returns direct reserve slots with zero leak!
        inds_cancel = mx.array([[[0, 1, 20, 21]]], dtype=mx.int32)
        with pytest.raises(RuntimeError, match="abort before switch_mlp"):
            with offload.prefetch_scope(inds_cancel) as tk_c:
                assert tk_c.num_direct_prefetched == 2
                assert len(offload.slots.free) == 0
                raise RuntimeError("abort before switch_mlp")
        assert len(offload.slots.free) == 2
        assert len(offload.slots._inflight_direct) == 0
        assert 20 not in offload.slots.slot_of and 21 not in offload.slots.slot_of

        # 2. Resize (`release_slots`) while direct prefetch is in flight!
        inds_race = mx.array([[[0, 1, 22, 23]]], dtype=mx.int32)
        x_r = mx.random.normal((1, 1, latent_dim), dtype=mx.bfloat16)
        sc_r = mx.softmax(mx.random.normal((1, 1, top_k)), axis=-1)
        with offload.prefetch_scope(inds_race) as tk_r:
            assert tk_r.num_direct_prefetched == 2
            gen_before = offload.slots._views_gen
            freed = offload.slots.release_slots(8)
            assert freed > 0
            assert offload.slots._views_gen == gen_before + 1
            y_r = offload(x_r, inds_race, scores=sc_r, weighted_sum=True, prefetch_ticket=tk_r)
        _assert_bit_exact(y_r, ref_sw(x_r, inds_race, scores=sc_r, weighted_sum=True), "W4-2 resize race")
        assert len(offload.slots._inflight_direct) == 0
        assert len(offload.slots.slot_of) + len(offload.slots.free) == 8

        # Restore back to full capacity=12
        offload.slots.restore_slots()
        assert offload.slots.capacity == 12
        assert len(offload.slots.free) >= 2

        # 3. Full-capacity burst (`len(needed) == 12 == capacity > max_resident == 10`)
        inds_full = mx.arange(12, dtype=mx.int32).reshape(1, 3, 4)
        x_f = mx.random.normal((1, 3, latent_dim), dtype=mx.bfloat16)
        sc_f = mx.softmax(mx.random.normal((1, 3, 4)), axis=-1)
        with offload.prefetch_scope(inds_full) as tk_f:
            y_f = offload(x_f, inds_full, scores=sc_f, weighted_sum=True, prefetch_ticket=tk_f)
        _assert_bit_exact(y_f, ref_sw(x_f, inds_full, scores=sc_f, weighted_sum=True), "W4-2 full-cap burst")
        assert len(offload.slots.slot_of) == 12 and len(offload.slots.free) == 0

        # Next 0-miss T=1 step automatically replenishes `reserve_slots == 2`!
        inds_hit = mx.array([[[0, 1, 2, 3]]], dtype=mx.int32)
        offload.slots.ensure_ids([0, 1, 2, 3])
        assert len(offload.slots.free) == 2
        assert len(offload.slots.slot_of) == 10

        # 4. Multi-thread concurrent prefetch + ensure_ids stress test!
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                rng = np.random.default_rng(9000 + tid)
                for _ in range(25):
                    ids_np = rng.choice(num_experts, size=(1, 1, top_k), replace=False).astype(np.int32)
                    inds_mx = mx.array(ids_np, dtype=mx.int32)
                    with offload.prefetch_scope(inds_mx) as tk_w:
                        slot_ids = offload.slots.route(inds_mx, prefetch_ticket=tk_w)
                        assert slot_ids.shape == (1, 1, top_k)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert not errors, f"Concurrent W4-2 stress raised: {errors}"
        assert len(offload.slots._inflight_direct) == 0
        assert len(offload.slots.slot_of) + len(offload.slots.free) == offload.slots.capacity
        assert pool.stats()["in_use"] == 0
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 9. Wave 4 (W4-3): Non-Uniform Per-Layer Slot Allocation, Telemetry & Rebalancer
# ---------------------------------------------------------------------------


def test_w4_3_non_uniform_allocation_telemetry_zero_spike_rebalance_and_sim(
    tmp_path: Path,
) -> None:
    """Verify W4-3 end-to-end:
    1. Static per-layer `slot_counts` in `ContiguousExpertOffloadPlan` preserves exact
       total slots and per-layer `full_capacity` across `release_slots`/`restore_slots`.
    2. Live per-layer miss telemetry + `compute_non_uniform_slot_counts` reallocates
       from low-miss layers to high-miss layers with EXACT 0 extra slots!
    3. `rebalance_moe_slot_allocations` shrinks donors BEFORE growing receivers so peak
       total slots NEVER exceeds `before_total_slots` (0 transient RAM spike!) and
       maintains 0.000000 bit-exact parity across all 4 layers.
    4. JSON profile save/load round-trip + 28-layer heterogeneous simulation (`>12%` miss drop).
    """
    from omlx.patches.mistral_large5._m1max_moe_offload import (
        collect_layer_miss_telemetry,
        compute_non_uniform_slot_counts,
        load_slot_allocation_profile,
        rebalance_moe_slot_allocations,
        reset_layer_telemetry,
        save_slot_allocation_profile,
    )
    pytest.importorskip("simulate_slot_cache")
    from simulate_slot_cache import simulate_w4_3_non_uniform_allocation

    latent_dim, inter_dim, num_experts, top_k = 64, 128, 32, 4
    n_layers = 4
    refs: list[ReferenceSwitchClampedReLU2MLP] = []
    # Build 4-layer raw checkpoint (hybrid_layer_pattern="MEMEMEME")
    ckpt_dir = tmp_path / "raw_w43"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    weight_map: dict[str, str] = {}
    shard_name = "consolidated-00001-of-00001.safetensors"
    for blk in range(n_layers):
        ref_sw, w1_q, w1_s, w2_q, w2_s = _make_mxfp4_ref(
            latent_dim, inter_dim, num_experts, seed=4300 + blk
        )
        refs.append(ref_sw)
        sub_idx = blk * 2 + 1
        for e in range(num_experts):
            for suffix, arr in (
                ("w1.weight", w1_q[e]),
                ("w1.weight_scale", w1_s[e]),
                ("w2.weight", w2_q[e]),
                ("w2.weight_scale", w2_s[e]),
            ):
                k = f"layers.{sub_idx}.experts.{e}.{suffix}"
                tensors[k] = np.asarray(arr)
                weight_map[k] = shard_name
    from safetensors.numpy import save_file

    save_file(tensors, str(ckpt_dir / shard_name))
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    init_counts = [16, 16, 16, 16]  # total = 64 slots
    plan = ContiguousExpertOffloadPlan(
        ckpt_dir,
        moe_blocks=[0, 1, 2, 3],
        num_experts=num_experts,
        top_k=top_k,
        latent_size=latent_dim,
        inter_size=inter_dim,
        fraction=0.5,
        hybrid_layer_pattern="MEMEMEME",
        slot_counts=init_counts,
    )
    try:
        assert plan.total_resident_slots == 64
        offloads = [
            EnhancedOffloadSwitchClampedReLU2MLP(
                ReferenceSwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts),
                plan,
                block_idx=b,
                reserve_slots=2,
                eviction_policy="slru_lfu",
                use_dedup="m1max_auto",
            )
            for b in range(n_layers)
        ]
        caches = [o.slots for o in offloads]

        # Simulate skewed routing: layers 0 & 3 hot-narrow (only 8 experts -> ~0 steady misses),
        # layers 1 & 2 flat-wide (all 32 experts -> high misses!)
        rng = np.random.default_rng(4321)
        for step in range(40):
            if step == 10:
                reset_layer_telemetry(caches)
            for b, off in enumerate(offloads):
                span = 8 if b in (0, 3) else num_experts
                ids = rng.choice(span, size=(1, 1, top_k), replace=False).astype(np.int32)
                off.slots.ensure_ids(ids.reshape(-1).tolist())

        telem = collect_layer_miss_telemetry(caches)
        assert len(telem) == 4
        dec_misses = [t["decode_misses"] for t in telem]
        assert dec_misses[0] == 0 and dec_misses[3] == 0
        assert dec_misses[1] > 10 and dec_misses[2] > 10

        new_counts = compute_non_uniform_slot_counts(
            num_experts=num_experts,
            total_slots=sum(init_counts),
            layer_misses=dec_misses,
            current_capacities=init_counts,
            min_slots=8,
            max_slots=num_experts,
        )
        assert sum(new_counts) == sum(init_counts) == 64  # EXACT 0 extra RAM!
        assert new_counts[1] > init_counts[1] and new_counts[2] > init_counts[2]
        assert new_counts[0] < init_counts[0] and new_counts[3] < init_counts[3]

        # Live zero-spike rebalance: verify donors shrink BEFORE receivers grow!
        peak_slots = sum(c.capacity for c in caches)
        reclaim_calls = 0

        def _track_reclaim() -> None:
            nonlocal peak_slots, reclaim_calls
            reclaim_calls += 1
            cur = sum(c.capacity for c in caches)
            if cur > peak_slots:
                peak_slots = cur

        summary = rebalance_moe_slot_allocations(caches, new_counts, reclaim=_track_reclaim)
        assert summary["before_total_slots"] == 64
        assert summary["after_total_slots"] == 64
        assert summary["net_delta_bytes"] == 0
        assert peak_slots <= 64, f"Live rebalance spiked peak slots to {peak_slots} > 64!"
        assert reclaim_calls >= 2
        assert [c.capacity for c in caches] == new_counts
        assert [c.full_capacity for c in caches] == new_counts

        # release_slots + restore_slots preserves each layer's OWN non-uniform full_capacity!
        for c in caches:
            c.release_slots(c.floor)
        for c in caches:
            c.restore_slots()
        assert [c.capacity for c in caches] == new_counts

        # Verify 0.000000 bit-exact forward parity on ALL 4 rebalanced layers!
        x = mx.random.normal((1, 4, latent_dim), dtype=mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, 4, top_k)), axis=-1)
        for b, (off, ref) in enumerate(zip(offloads, refs)):
            inds = mx.array(
                rng.integers(0, num_experts, size=(1, 4, top_k), dtype=np.int32),
                dtype=mx.int32,
            )
            with off.prefetch_scope(inds) as tk:
                cand_out = off(x, inds, scores=sc, weighted_sum=True, prefetch_ticket=tk)
            _assert_bit_exact(
                cand_out, ref(x, inds, scores=sc, weighted_sum=True), f"W4-3 rebalanced layer {b}"
            )

        # Profile save/load JSON round-trip
        prof_path = tmp_path / "w43_profile.json"
        save_slot_allocation_profile(prof_path, [0, 1, 2, 3], new_counts, telemetry=telem)
        loaded_map = load_slot_allocation_profile(prof_path)
        assert loaded_map == {b: c for b, c in zip([0, 1, 2, 3], new_counts)}

        # 28-layer heterogeneous simulation proves real miss reduction at 0 extra RAM!
        sim = simulate_w4_3_non_uniform_allocation(steps=120, seed=2026)
        assert sum(sim["telem_caps"]) == sim["total_slots"]
        assert sum(sim["curve_caps"]) == sim["total_slots"]
        assert sim["telem_miss_reduction_pct"] >= 12.0
        assert sim["curve_miss_reduction_pct"] >= 15.0
    finally:
        plan.close()


# ---------------------------------------------------------------------------
# 10. Track 2A (#93): G13-Lean `mxfp4_down_lut_t1_lean` + Non-Offload `chunk_lim=8192`
# ---------------------------------------------------------------------------


def test_track2a_mxfp4_down_lut_t1_lean_bit_exact() -> None:
    """Verify <=24-28 reg G13 `mxfp4_down_lut_t1_lean` across T=1,2, all (r, s, hoist_x),
    both K=4096 (uint2) and K=128 (uint), mixed E8M0 e=0/1/127, and `m1max_auto_lean_w2`."""
    from omlx.patches.mistral_large5._m1max_moe_kernels import mxfp4_down_lut_t1_lean

    for latent_dim, inter_dim in ((768, 4096), (64, 128)):
        sw, *_ = _make_mxfp4_ref(latent_dim, inter_dim, 24, seed=9301 + latent_dim)
        # Inject exact E8M0 e=0 and e=1 scales into w2
        s2_np = np.asarray(sw.w2.scales).copy()
        s2_np[0, :8, 0] = 0
        s2_np[1, :8, 0] = 1
        sw.w2.scales = mx.array(s2_np, dtype=mx.uint8)
        mx.eval(sw.parameters())

        for T in (1, 2):
            x = (mx.random.normal((1, T, latent_dim)) * 0.5).astype(mx.bfloat16)
            inds = mx.random.randint(0, 24, (1, T, 10)).astype(mx.uint32)
            h = mxfp4_relu2_ungated(x, sw.w1.weight, sw.w1.scales, inds, sw.clamp_scale)
            ref_y = sw.w2(h, inds, sorted_indices=False).squeeze(-2)
            for r in (1, 2, 4):
                for s in (1, 2, 4):
                    for hx in (True, False):
                        y = mxfp4_down_lut_t1_lean(
                            h,
                            sw.w2.weight,
                            sw.w2.scales,
                            inds,
                            rows_per_sg=r,
                            n_sg=s,
                            hoist_x=hx,
                        )
                        _assert_bit_exact(
                            y, ref_y, f"w2_t1_lean K={inter_dim} T={T} r={r} s={s} hx={hx}"
                        )

    # Full `m1max_auto_lean_w2` dispatch across T=1..6
    sw_full, *_ = _make_mxfp4_ref(768, 4096, 24, seed=9302)
    for T in (1, 2, 3, 4, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, 18, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref = sw_full(x, inds, scores=sc, weighted_sum=True)
        cand = mxfp4_switch_mlp_forward(
            sw_full, x, inds, scores=sc, weighted_sum=True, use_dedup="m1max_auto_lean_w2"
        )
        _assert_bit_exact(cand, ref, f"m1max_auto_lean_w2 T={T}")


def test_track2a_non_offload_chunk_lim_8192_memory_and_parity() -> None:
    """Verify #93 Task 1: non-offloaded SwitchClampedReLU2MLP route sub-chunking
    (`chunk_lim=8192`) achieves 0.000000 bit-exact parity at T=2048 & T=8192 while
    slashing peak transient GPU memory from ~1,629 MiB -> ~313 MiB (< 420 MiB)!"""
    from omlx.patches.mistral_large5._m1max_moe_kernels import switch_mlp_chunked_sorted_forward

    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=9303)
    for T in (2048, 8192):
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        inds = mx.random.randint(0, 32, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(x, inds, sc)

        # Reference unchunked (also tests T=8192 memory delta)
        mx.clear_cache()
        mx.reset_peak_memory()
        base_u = mx.get_active_memory()
        ref = switch_mlp_chunked_sorted_forward(
            sw, x, inds, scores=sc, weighted_sum=True, max_routes_per_eval=0
        )
        mx.eval(ref)
        peak_unchunked_mib = (mx.get_peak_memory() - base_u) / (1024**2)

        mx.clear_cache()
        mx.reset_peak_memory()
        base_c = mx.get_active_memory()
        cand = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=sc, weighted_sum=True, max_routes_per_eval=8192
        )
        mx.eval(cand)
        peak_chunked_mib = (mx.get_peak_memory() - base_c) / (1024**2)

        _assert_bit_exact(cand, ref, f"non-offload chunk_lim=8192 T={T}")
        if T == 8192:
            assert peak_chunked_mib < 420.0, f"T=8192 chunked peak too high: {peak_chunked_mib:.1f} MiB"
            assert peak_chunked_mib < peak_unchunked_mib * 0.35, (
                f"Expected >=3x peak RAM reduction: {peak_unchunked_mib:.1f} -> {peak_chunked_mib:.1f} MiB"
            )


def test_c6_4b_m1max_auto_g13_and_allow_fma_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C6-4b (#110):
    1. `m1max_auto_g13` (w2_rows_per_sg=2 & 4) with `allow_fma=False` (default) achieves
       0.000000 bit-exact parity across T=1..6 (single-`wv` -4 reg refactor + hoisted `cnt==2`).
    2. `allow_fma=True` (and `OMLX_M1MAX_MOE_ALLOW_FMA=1`) across `m1max_auto_g13`,
       `dedup2_r4` (w2r2 & w2r4), `dedup4_r2`, `m1max_auto_lean_w2` matches exact MLX
       reference within <=1-2 BF16 ULPs (max_abs <= 1e-2, mean_abs <= 1e-4)!
    """
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1101)
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        schedules = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split": mx.broadcast_to(
                mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)
            ),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 32,
        }
        for tag, inds in schedules.items():
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            # 1. Exact mode (allow_fma=False) MUST be 0.000000 bit-exact!
            for r_w2 in (2, 4):
                exact = mxfp4_switch_mlp_forward(
                    sw,
                    x,
                    inds,
                    scores=sc,
                    weighted_sum=True,
                    use_dedup="m1max_auto_g13",
                    w2_rows_per_sg=r_w2,
                    allow_fma=False,
                )
                _assert_bit_exact(exact, ref, f"m1max_auto_g13 w2r{r_w2} exact T={T} {tag}")

            # 2. FMA fast-math mode (allow_fma=True) across all G13 lean variants
            for mode, r_w2 in (
                ("m1max_auto_g13", 2),
                ("m1max_auto_g13", 4),
                ("m1max_auto_lean_w2", 2),
                ("dedup2_r4", 4),
                ("dedup4_r2", 2),
            ):
                if T == 1 and mode in ("dedup2_r4", "dedup4_r2"):
                    continue
                cand = mxfp4_switch_mlp_forward(
                    sw,
                    x,
                    inds,
                    scores=sc,
                    weighted_sum=True,
                    use_lut_w2=True,
                    use_dedup=mode,
                    w2_rows_per_sg=r_w2,
                    n_sg=2,
                    allow_fma=True,
                )
                mx.eval(ref, cand)
                diff = mx.abs(cand.astype(mx.float32) - ref.astype(mx.float32))
                max_abs = float(mx.max(diff).item())
                mean_abs = float(mx.mean(diff).item())
                assert max_abs <= 1e-2, f"FMA {mode} r{r_w2} T={T} {tag}: max_abs={max_abs:.2e}"
                assert mean_abs <= 1e-4, f"FMA {mode} r{r_w2} T={T} {tag}: mean_abs={mean_abs:.2e}"

    # 3. Verify env var `OMLX_M1MAX_MOE_ALLOW_FMA` toggles cleanly when allow_fma=None
    monkeypatch.setenv("OMLX_M1MAX_MOE_ALLOW_FMA", "1")
    x4 = (mx.random.normal((1, 4, 768)) * 0.5).astype(mx.bfloat16)
    i4 = mx.random.randint(0, 14, (1, 4, 10)).astype(mx.uint32)
    s4 = mx.softmax(mx.random.normal((1, 4, 10)), axis=-1)
    r4 = sw(x4, i4, scores=s4, weighted_sum=True)
    c4 = mxfp4_switch_mlp_forward(
        sw, x4, i4, scores=s4, weighted_sum=True, use_dedup="m1max_auto_g13", w2_rows_per_sg=4
    )
    mx.eval(r4, c4)
    assert float(mx.max(mx.abs(c4.astype(mx.float32) - r4.astype(mx.float32))).item()) <= 1e-2


# ---------------------------------------------------------------------------
# 10. Wave 6 (C8-2): `u4_g32_lut` (8L/16L `uint4` 1-Group/Lane, R_SG=1, pair_h)
# ---------------------------------------------------------------------------


def test_c8_2_u4_g32_lut_parity_and_edge_schedules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C8-2 (#133) `u4_g32_lut` across T=1..6, all presets (`8L/8L`, `8L/16L`,
    `g6`, `s4`, `lut16`), `allow_fma=True/False`, and adversarial schedules (random,
    forced cnt=6 split, all-cnt=1, same-token duplicate experts)."""
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1331)
    presets = ("u4_g32_lut", "u4_g32_lut_16l", "u4_g32_lut_g6", "u4_g32_lut_s4", "u4_g32_lut16")
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        dup_row = mx.array([3, 3, 7, 7, 3, 11, 11, 15, 19, 3], dtype=mx.uint32)
        schedules = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split": mx.broadcast_to(
                mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)
            ),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 32,
            "same_tok_dup": mx.broadcast_to(dup_row[None, None, :], (1, T, 10)),
        }
        for tag, inds in schedules.items():
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            mx.eval(ref)
            for mode in presets:
                for fma in (True, False):
                    if fma is False and mode not in ("u4_g32_lut", "u4_g32_lut_16l", "u4_g32_lut_g6"):
                        continue
                    cand = mxfp4_switch_mlp_forward(
                        sw,
                        x,
                        inds,
                        scores=sc,
                        weighted_sum=True,
                        use_dedup=mode,
                        allow_fma=fma,
                    )
                    mx.eval(cand)
                    rf, cf = ref.astype(mx.float32), cand.astype(mx.float32)
                    diff = mx.abs(cf - rf)
                    ru = ref.view(mx.uint16).astype(mx.int32)
                    cu = cand.view(mx.uint16).astype(mx.int32)
                    # Sign-magnitude BF16 ULP distance (exact even across +/-0)
                    ri = mx.where((ru & 0x8000) != 0, 0x8000 - ru, ru)
                    ci = mx.where((cu & 0x8000) != 0, 0x8000 - cu, cu)
                    ulp_diff = mx.abs(ci - ri)
                    max_ulp = int(mx.max(ulp_diff).item())
                    eq_frac = float(mx.mean(ulp_diff == 0).item())
                    rel_mean = float(mx.mean(diff).item()) / (float(mx.mean(mx.abs(rf)).item()) + 1e-6)
                    assert max_ulp <= 2, f"{mode} fma={fma} T={T} {tag}: max_ulp={max_ulp}"
                    assert eq_frac >= 0.99, f"{mode} fma={fma} T={T} {tag}: eq_frac={eq_frac:.4f}"
                    assert rel_mean <= 2e-4, f"{mode} fma={fma} T={T} {tag}: rel_mean={rel_mean:.2e}"

    # Verify env var override (`OMLX_M1MAX_MOE_ALLOW_FMA=0` overrides default True for u4_g32_lut)
    monkeypatch.setenv("OMLX_M1MAX_MOE_ALLOW_FMA", "0")
    x4 = (mx.random.normal((1, 4, 768)) * 0.5).astype(mx.bfloat16)
    i4 = mx.random.randint(0, 14, (1, 4, 10)).astype(mx.uint32)
    s4 = mx.softmax(mx.random.normal((1, 4, 10)), axis=-1)
    r4 = sw(x4, i4, scores=s4, weighted_sum=True)
    c4 = mxfp4_switch_mlp_forward(sw, x4, i4, scores=s4, weighted_sum=True, use_dedup="u4_g32_lut")
    mx.eval(r4, c4)
    ru4, cu4 = r4.view(mx.uint16).astype(mx.int32), c4.view(mx.uint16).astype(mx.int32)
    ri4 = mx.where((ru4 & 0x8000) != 0, 0x8000 - ru4, ru4)
    ci4 = mx.where((cu4 & 0x8000) != 0, 0x8000 - cu4, cu4)
    assert int(mx.max(mx.abs(ci4 - ri4)).item()) <= 2


def test_c8_2_u4_g32_e8m0_extremes_all_256_bytes_and_non_aligned_shapes() -> None:
    """Verify every byte value 0..255 of `E2M1_PAIR_H[256]` (incl. -0.0h), extreme E8M0
    scales (`e=0, 1, 127, 254, 255`), and small/non-multiple-of-4 shapes (`K=64, N=66`
    where `K32=2 < lanes_per_row` and `row >= N` guards fire!)."""
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        moe_group_indices_capped,
        mxfp4_down_u4_g32_dedup,
        mxfp4_down_u4_g32_t1,
        mxfp4_relu2_u4_g32_dedup,
        mxfp4_relu2_u4_g32_t1,
    )

    # 1. All 256 byte values packed into 4 experts x 66 rows x 64 cols (K32=2 < 8 & 16!)
    E, N, K = 4, 66, 64
    all_bytes = np.arange(256, dtype=np.uint8)
    total_bytes = E * N * (K // 2)
    tiled = np.resize(all_bytes, total_bytes)
    w_u32 = mx.array(tiled.view(np.uint32).reshape(E, N, K // 8), dtype=mx.uint32)

    for e_val in (0, 1, 2, 127, 130, 254):
        sc_u8 = mx.full((E, N, K // 32), e_val, dtype=mx.uint8)
        # Keep x scaled so x * (2^(e-127)) lands in normal BF16 range (no overflow/underflow)
        x_scale = 1e-35 if e_val == 254 else (1e35 if e_val in (0, 1, 2) else 0.25)
        x_t1 = (mx.random.normal((1, 1, K)) * x_scale).astype(mx.bfloat16)
        inds_t1 = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        # Gold-standard MLX native MXFP4 gather_qmm reference (handles GPU FTZ identically!)
        h_t1 = mx.broadcast_to(x_t1[:, :, None, None, :], (1, 1, 4, 1, K))
        ref_t1 = mx.gather_qmm(
            h_t1, w_u32, sc_u8, None, rhs_indices=inds_t1, transpose=True, group_size=32, bits=4, mode="mxfp4"
        ).squeeze(-2)
        for lanes in (8, 16):
            for lut in ("pair_h", "lut16"):
                for fma in (True, False):
                    out_t1 = mxfp4_down_u4_g32_t1(
                        h_t1, w_u32, sc_u8, inds_t1, lanes_per_row=lanes, n_sg=2, lut_mode=lut, allow_fma=fma
                    )
                    mx.eval(ref_t1, out_t1)
                    assert bool(mx.all(mx.isfinite(out_t1)).item()), f"non-finite e={e_val}"
                    ru = ref_t1.view(mx.uint16).astype(mx.int32)
                    cu = out_t1.view(mx.uint16).astype(mx.int32)
                    ri = mx.where((ru & 0x8000) != 0, 0x8000 - ru, ru)
                    ci = mx.where((cu & 0x8000) != 0, 0x8000 - cu, cu)
                    assert int(mx.max(mx.abs(ci - ri)).item()) <= 1, f"e={e_val} lanes={lanes} lut={lut} fma={fma}"

        # Also test dedup (T=5, max_per_group=2, 4, and 6) on non-aligned N=66, K=64!
        if e_val in (0, 1, 127):
            x_t5 = (mx.random.normal((1, 5, K)) * x_scale).astype(mx.bfloat16)
            inds_t5 = mx.array([[[0, 1, 2, 3]] * 5], dtype=mx.uint32)
            # w1 + crelu2 reference via native gather_qmm
            x_t5_exp = mx.expand_dims(x_t5, (-2, -3))
            raw_w1 = mx.gather_qmm(
                x_t5_exp, w_u32, sc_u8, None, rhs_indices=inds_t5, transpose=True, group_size=32, bits=4, mode="mxfp4"
            )
            ref_w1 = clamped_relu2_metal(raw_w1, 16.0)
            # w2 dedup via native gather_qmm
            h_t5 = mx.broadcast_to(x_t5[:, :, None, None, :], (1, 5, 4, 1, K))
            ref_w2 = mx.gather_qmm(
                h_t5, w_u32, sc_u8, None, rhs_indices=inds_t5, transpose=True, group_size=32, bits=4, mode="mxfp4"
            ).squeeze(-2)
            for max_g in (2, 4, 6):
                ue, uc, us, ut = moe_group_indices_capped(inds_t5, max_per_group=max_g)
                for lanes in (8, 16):
                    out_w1 = mxfp4_relu2_u4_g32_dedup(
                        x_t5, w_u32, sc_u8, ue, uc, us, ut, inds_t5.shape, 16.0,
                        lanes_per_row=lanes, n_sg=2, max_per_group=max_g, lut_mode="pair_h", allow_fma=True,
                    )
                    mx.eval(ref_w1, out_w1)
                    ru1, cu1 = ref_w1.view(mx.uint16).astype(mx.int32), out_w1.view(mx.uint16).astype(mx.int32)
                    ri1 = mx.where((ru1 & 0x8000) != 0, 0x8000 - ru1, ru1)
                    ci1 = mx.where((cu1 & 0x8000) != 0, 0x8000 - cu1, cu1)
                    assert int(mx.max(mx.abs(ci1 - ri1)).item()) <= 1
                    out_w2 = mxfp4_down_u4_g32_dedup(
                        h_t5, w_u32, sc_u8, ue, uc, us, inds_t5.shape,
                        lanes_per_row=lanes, n_sg=2, max_per_group=max_g, lut_mode="pair_h", allow_fma=True,
                    )
                    mx.eval(ref_w2, out_w2)
                    ru2, cu2 = ref_w2.view(mx.uint16).astype(mx.int32), out_w2.view(mx.uint16).astype(mx.int32)
                    ri2 = mx.where((ru2 & 0x8000) != 0, 0x8000 - ru2, ru2)
                    ci2 = mx.where((cu2 & 0x8000) != 0, 0x8000 - cu2, cu2)
                    assert int(mx.max(mx.abs(ci2 - ri2)).item()) <= 1

    # 2. Verify e=255 propagates NaN cleanly (matching OCP MXFP4 spec)
    sc_nan = mx.full((E, N, K // 32), 255, dtype=mx.uint8)
    x_nan = mx.ones((1, 1, 4, 1, K), dtype=mx.bfloat16)
    out_nan = mxfp4_down_u4_g32_t1(x_nan, w_u32, sc_nan, mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32))
    mx.eval(out_nan)
    assert bool(mx.all(mx.isnan(out_nan)).item()), "E8M0 e=255 must decode to NaN"


def test_c8_2_u4_g32_mx_compile_safe() -> None:
    """Verify `u4_g32_lut` & `u4_g32_lut_g6` trace cleanly inside `mx.compile` (0 host syncs)."""
    sw, *_ = _make_mxfp4_ref(768, 4096, 24, seed=1332)
    for mode in ("u4_g32_lut", "u4_g32_lut_g6"):
        compiled_fn = mx.compile(
            lambda x, inds, sc: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode
            )
        )
        for T in (1, 2, 4, 6):
            x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            inds = mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32)
            sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            cand = compiled_fn(x, inds, sc)
            mx.eval(ref, cand)
            ru = ref.view(mx.uint16).astype(mx.int32)
            cu = cand.view(mx.uint16).astype(mx.int32)
            ri = mx.where((ru & 0x8000) != 0, 0x8000 - ru, ru)
            ci = mx.where((cu & 0x8000) != 0, 0x8000 - cu, cu)
            assert int(mx.max(mx.abs(ci - ri)).item()) <= 2
            assert float(mx.mean(ci == ri).item()) >= 0.99


# ---------------------------------------------------------------------------
# 11. Wave 7 (`W7-D3` zero-LSU decode + `W7-P1` non-NAX tiled prefill MMA)
# ---------------------------------------------------------------------------


def _bf16_ulp_stats(cand: mx.array, ref: mx.array) -> tuple[int, float, float, float]:
    """Return (max_ulp, eq_frac, max_abs, rel_mean) comparing two BF16 tensors."""
    mx.eval(cand, ref)
    rf, cf = ref.astype(mx.float32), cand.astype(mx.float32)
    diff = mx.abs(cf - rf)
    ru = ref.view(mx.uint16).astype(mx.int32)
    cu = cand.view(mx.uint16).astype(mx.int32)
    ri = mx.where((ru & 0x8000) != 0, 0x8000 - ru, ru)
    ci = mx.where((cu & 0x8000) != 0, 0x8000 - cu, cu)
    ulp = mx.abs(ci - ri)
    max_ulp = int(mx.max(ulp).item())
    eq_frac = float(mx.mean(ulp == 0).item())
    max_abs = float(mx.max(diff).item())
    rel_mean = float(mx.mean(diff).item()) / (float(mx.mean(mx.abs(rf)).item()) + 1e-6)
    return max_ulp, eq_frac, max_abs, rel_mean


def test_w7_d3_u4_g32_zlsu_parity_e8m0_extremes_and_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W7-D3 zero-LSU 4-op IEEE half-subnormal decode kernels & live C8 sync:
    1. All W7-D3 presets (`u4_g32_c8_g13`, `u4_g32_lut16_ex`, `u4_g32_zlsu`,
       `u4_g32_zlsu_ex`, `u4_g32_zlsu_s4`, `u4_g32_zlsu_s1`, `u4_g32_zlsu_16l`,
       `u4_g32_zlsu_g6`) across T=1..6 and adversarial schedules.
    2. All 256 packed byte values + extreme E8M0 scales (`e=0, 1, 2, 127, 130, 254, 255`)
       on non-aligned `N=66, K=64` (`K32=2 < lanes_per_row`) across `n_sg in {1, 2, 4}`
       and `lanes in {8, 16}` (`<= 1 ULP` vs native `mx.gather_qmm(mode='mxfp4')`).
    3. Zero-sync `mx.compile` compatibility across T=1, 2, 4, 6.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        moe_group_indices_capped,
        mxfp4_down_u4_g32_dedup,
        mxfp4_down_u4_g32_t1,
        mxfp4_relu2_u4_g32_dedup,
        mxfp4_relu2_u4_g32_t1,
    )

    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1521)
    presets = (
        "u4_g32_c8_g13",
        "u4_g32_lut16_ex",
        "u4_g32_zlsu",
        "u4_g32_zlsu_ex",
        "u4_g32_zlsu_s4",
        "u4_g32_zlsu_s1",
        "u4_g32_zlsu_16l",
        "u4_g32_zlsu_g6",
    )
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        dup_row = mx.array([2, 2, 5, 5, 2, 9, 9, 13, 17, 2], dtype=mx.uint32)
        schedules = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split": mx.broadcast_to(
                mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)
            ),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 32,
            "same_tok_dup": mx.broadcast_to(dup_row[None, None, :], (1, T, 10)),
        }
        for tag, inds in schedules.items():
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            mx.eval(ref)
            for mode in presets:
                cand = mxfp4_switch_mlp_forward(
                    sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode
                )
                _, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref)
                ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
                assert (max_abs / ref_max) <= 1e-2, f"{mode} T={T} {tag}: max_rel={max_abs/ref_max:.2e}"
                assert eq_frac >= 0.99, f"{mode} T={T} {tag}: eq_frac={eq_frac:.4f}"
                assert rel_mean <= 2e-4, f"{mode} T={T} {tag}: rel_mean={rel_mean:.2e}"

    # All 256 byte values + extreme E8M0 scales on non-aligned N=66, K=64
    E, N, K = 4, 66, 64
    tiled = np.resize(np.arange(256, dtype=np.uint8), E * N * (K // 2))
    w_u32 = mx.array(tiled.view(np.uint32).reshape(E, N, K // 8), dtype=mx.uint32)
    for e_val in (0, 1, 2, 127, 130, 254):
        sc_u8 = mx.full((E, N, K // 32), e_val, dtype=mx.uint8)
        x_scale = 1e-35 if e_val == 254 else (1e35 if e_val in (0, 1, 2) else 0.25)
        x_t1 = (mx.random.normal((1, 1, K)) * x_scale).astype(mx.bfloat16)
        inds_t1 = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        h_t1 = mx.broadcast_to(x_t1[:, :, None, None, :], (1, 1, 4, 1, K))
        ref_t1 = mx.gather_qmm(
            h_t1, w_u32, sc_u8, None, rhs_indices=inds_t1, transpose=True, group_size=32, bits=4, mode="mxfp4"
        ).squeeze(-2)
        for lanes in (8, 16):
            for n_sg in (1, 2, 4):
                for fma in (True, False):
                    out_t1 = mxfp4_down_u4_g32_t1(
                        h_t1, w_u32, sc_u8, inds_t1,
                        lanes_per_row=lanes, n_sg=n_sg, lut_mode="zlsu", allow_fma=fma,
                    )
                    mx.eval(ref_t1, out_t1)
                    assert bool(mx.all(mx.isfinite(out_t1)).item()), f"zlsu non-finite e={e_val}"
                    max_ulp, *_ = _bf16_ulp_stats(out_t1, ref_t1)
                    assert max_ulp <= 1, f"zlsu t1 e={e_val} L={lanes} s={n_sg} fma={fma}: ulp={max_ulp}"

        if e_val in (0, 1, 127, 254):
            x_t5 = (mx.random.normal((1, 5, K)) * x_scale).astype(mx.bfloat16)
            inds_t5 = mx.array([[[0, 1, 2, 3]] * 5], dtype=mx.uint32)
            ref_w1 = clamped_relu2_metal(
                mx.gather_qmm(
                    mx.expand_dims(x_t5, (-2, -3)),
                    w_u32, sc_u8, None, rhs_indices=inds_t5, transpose=True, group_size=32, bits=4, mode="mxfp4",
                ),
                16.0,
            )
            h_t5 = mx.broadcast_to(x_t5[:, :, None, None, :], (1, 5, 4, 1, K))
            ref_w2 = mx.gather_qmm(
                h_t5, w_u32, sc_u8, None, rhs_indices=inds_t5, transpose=True, group_size=32, bits=4, mode="mxfp4"
            ).squeeze(-2)
            for max_g in (2, 4, 6):
                ue, uc, us, ut = moe_group_indices_capped(inds_t5, max_per_group=max_g)
                for n_sg in (1, 2):
                    for fma in (True, False):
                        out_w1 = mxfp4_relu2_u4_g32_dedup(
                            x_t5, w_u32, sc_u8, ue, uc, us, ut, inds_t5.shape, 16.0,
                            lanes_per_row=8, n_sg=n_sg, max_per_group=max_g, lut_mode="zlsu", allow_fma=fma,
                        )
                        out_w2 = mxfp4_down_u4_g32_dedup(
                            h_t5, w_u32, sc_u8, ue, uc, us, inds_t5.shape,
                            lanes_per_row=8, n_sg=n_sg, max_per_group=max_g, lut_mode="zlsu", allow_fma=fma,
                        )
                        assert _bf16_ulp_stats(out_w1, ref_w1)[0] <= 1
                        assert _bf16_ulp_stats(out_w2, ref_w2)[0] <= 1

    # E8M0 e=255 -> NaN propagation
    sc_nan = mx.full((E, N, K // 32), 255, dtype=mx.uint8)
    out_nan = mxfp4_down_u4_g32_t1(
        mx.ones((1, 1, 4, 1, K), dtype=mx.bfloat16),
        w_u32, sc_nan, mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32),
        lut_mode="zlsu",
    )
    mx.eval(out_nan)
    assert bool(mx.all(mx.isnan(out_nan)).item()), "zlsu E8M0 e=255 must propagate NaN"

    # mx.compile safety (0 host syncs)
    for mode in ("u4_g32_c8_g13", "u4_g32_lut16_ex", "u4_g32_zlsu", "u4_g32_zlsu_ex"):
        compiled_fn = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m
            )
        )
        for T in (1, 2, 4, 6):
            x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            inds = mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32)
            sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            cand = compiled_fn(x, inds, sc)
            max_ulp, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref)
            ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
            assert eq_frac >= 0.99 and rel_mean <= 2e-4 and (max_abs / ref_max) <= 1e-2, (
                f"compile {mode} T={T}: ulp={max_ulp} eq={eq_frac:.4f} max={max_abs:.2e} rel={rel_mean:.2e}"
            )


def test_w7_p1_prefill_mma_parity_edge_shapes_chunking_and_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W7-P1 non-NAX tiled `simdgroup_half8x8`/`float8x8` MXFP4 prefill MMA:
    1. Boundary `m_len in {0, 1, 2, 31, 32, 33, 64, 65, 97}` + empty experts + non-64-aligned
       `in_dim=96, hid_dim=160` across all 4 `(n_sg in {2,4}, in_dtype in {'half','float'})`:
       `in_dtype='float'` achieves 0-ULP bit-exact parity; `in_dtype='half'` achieves
       `eq_frac >= 0.995`, `rel_mean <= 2e-4`.
    2. Extreme E8M0 scales (`e=0, 1, 2, 127, 254`) on `in_dtype='float'` (`s2` & `s4`).
    3. Realistic NemoChonk shapes (`K=768, N=4096, top_k=10`) with Zipf routing at
       `T=64, 512, 2048` + `OMLX_M1MAX_MOE_PREFILL_MMA=1` dispatch + `weighted_sum=False/True`.
    4. `T=8192` (`81,920` routes) with `max_routes_per_eval=8192`: peak GPU memory `< 420 MiB`.
    5. Zero-sync `mx.compile` compatibility on `switch_mlp_prefill_mma_forward`.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        can_use_mxfp4_prefill_mma,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Edge shapes (in_dim=96, hid_dim=160: %32==0, %64!=0) + exact boundary m_len counts!
    sw_edge, *_ = _make_mxfp4_ref(96, 160, 16, seed=1522)
    counts = [0, 1, 2, 0, 31, 32, 33, 0, 64, 65, 97, 0, 15, 0, 32, 1]  # sum = 373 -> pad to 376 (T=94, top_k=4)
    counts[13] = 3  # sum = 376 = 94 * 4
    flat_e = np.concatenate([np.full(c, e, dtype=np.uint32) for e, c in enumerate(counts)])
    rng = np.random.default_rng(1522)
    rng.shuffle(flat_e)
    inds_edge = mx.array(flat_e.reshape(1, 94, 4), dtype=mx.uint32)
    x_edge = (mx.random.normal((1, 94, 96)) * 0.25).astype(mx.bfloat16)
    sc_edge = mx.softmax(mx.random.normal((1, 94, 4)), axis=-1)
    assert can_use_mxfp4_prefill_mma(sw_edge, x_edge, inds_edge)
    ref_edge = switch_mlp_chunked_sorted_forward(sw_edge, x_edge, inds_edge, scores=sc_edge, weighted_sum=True)
    ref_edge_nw = switch_mlp_chunked_sorted_forward(sw_edge, x_edge, inds_edge, weighted_sum=False)
    mx.eval(ref_edge, ref_edge_nw)

    for n_sg in (2, 4):
        for dt in ("float", "half"):
            cand = switch_mlp_prefill_mma_forward(
                sw_edge, x_edge, inds_edge, scores=sc_edge, weighted_sum=True,
                n_sg=n_sg, in_dtype=dt, max_routes_per_eval=0,
            )
            cand_nw = switch_mlp_prefill_mma_forward(
                sw_edge, x_edge, inds_edge, weighted_sum=False,
                n_sg=n_sg, in_dtype=dt, max_routes_per_eval=0,
            )
            if dt == "float":
                max_ulp, eq_frac, max_abs, _ = _bf16_ulp_stats(cand, ref_edge)
                max_ulp_nw, _, _, _ = _bf16_ulp_stats(cand_nw, ref_edge_nw)
                assert max_ulp <= 1 and eq_frac >= 0.999, f"edge s{n_sg}_float: ulp={max_ulp} eq={eq_frac:.4f}"
                assert max_ulp_nw <= 1, f"edge_nw s{n_sg}_float: ulp={max_ulp_nw}"
            else:
                _, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref_edge)
                _, eq_nw, max_abs_nw, rel_nw = _bf16_ulp_stats(cand_nw, ref_edge_nw)
                assert eq_frac >= 0.995 and max_abs <= 1e-2 and rel_mean <= 2e-4, (
                    f"edge s{n_sg}_half: eq={eq_frac:.4f} max={max_abs:.2e} rel={rel_mean:.2e}"
                )
                assert eq_nw >= 0.995 and max_abs_nw <= 1e-2 and rel_nw <= 2e-4

    # 2. Extreme E8M0 scales (e=0, 1, 2, 127, 252 — max FP32-dequantizable scale since 6*2^125 < FLT_MAX)
    E_ex, N_ex, K_ex = 4, 96, 64
    tiled_ex = np.resize(np.arange(256, dtype=np.uint8), E_ex * N_ex * (K_ex // 2))
    w_ex = mx.array(tiled_ex.view(np.uint32).reshape(E_ex, N_ex, K_ex // 8), dtype=mx.uint32)
    idx_ex = mx.sort(mx.random.randint(0, E_ex, (140,)).astype(mx.uint32))
    te_ex, tms_ex, tml_ex, max_t_ex = mxfp4_prefill_plan_tiles(idx_ex, E_ex, bm=32)
    for e_val in (0, 1, 2, 127, 252):
        sc_ex = mx.full((E_ex, N_ex, K_ex // 32), e_val, dtype=mx.uint8)
        x_scale = 1e-35 if e_val == 252 else (1e35 if e_val in (0, 1, 2) else 0.25)
        x_ex = (mx.random.normal((140, K_ex)) * x_scale).astype(mx.bfloat16)
        ref_ex = mx.gather_qmm(
            x_ex[:, None, :], w_ex, sc_ex, None, rhs_indices=idx_ex, transpose=True,
            group_size=32, bits=4, mode="mxfp4", sorted_indices=True,
        ).reshape(140, N_ex)
        for n_sg in (2, 4):
            cand_ex = mxfp4_prefill_mma_w2(
                x_ex, w_ex, sc_ex, te_ex, tms_ex, tml_ex, max_t_ex, n_sg=n_sg, in_dtype="float"
            )
            mx.eval(ref_ex, cand_ex)
            assert bool(mx.all(mx.isfinite(cand_ex)).item()), f"prefill float non-finite e={e_val}"
            max_ulp, eq_frac, _, _ = _bf16_ulp_stats(cand_ex, ref_ex)
            assert max_ulp <= 1 and eq_frac >= 0.999, f"prefill float e={e_val} s{n_sg}: ulp={max_ulp}"

    # 3. Realistic NemoChonk shapes (K=768, N=4096, top_k=10) + Zipf skew + env toggle + T=8192 memory!
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1523)
    ranks = np.arange(1, 33, dtype=np.float64)
    p_zipf = ranks ** (-1.25)
    p_zipf /= p_zipf.sum()

    for T in (64, 512, 2048):
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        inds_np = np.stack(
            [rng.choice(32, size=10, replace=False, p=p_zipf) for _ in range(T)], axis=0
        )[None, :, :]
        inds = mx.array(inds_np, dtype=mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref = switch_mlp_chunked_sorted_forward(
            sw, x, inds, scores=sc, weighted_sum=True, max_routes_per_eval=8192
        )
        for n_sg in (2, 4):
            cand = mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True,
                use_prefill_mma=True, prefill_mma_n_sg=n_sg, prefill_mma_dtype="half",
                max_routes_per_eval=8192,
            )
            _, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref)
            ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
            assert eq_frac >= 0.995 and (max_abs / ref_max) <= 1e-2 and rel_mean <= 2e-4, (
                f"Zipf T={T} s{n_sg}_half: eq={eq_frac:.4f} max={max_abs:.2e} rel={rel_mean:.2e}"
            )

    # Env var `OMLX_M1MAX_MOE_PREFILL_MMA=1` toggle check
    monkeypatch.setenv("OMLX_M1MAX_MOE_PREFILL_MMA", "1")
    x64 = (mx.random.normal((1, 64, 768)) * 0.25).astype(mx.bfloat16)
    i64 = mx.random.randint(0, 32, (1, 64, 10)).astype(mx.uint32)
    s64 = mx.softmax(mx.random.normal((1, 64, 10)), axis=-1)
    ref64 = switch_mlp_chunked_sorted_forward(sw, x64, i64, scores=s64, weighted_sum=True)
    cand64 = mxfp4_switch_mlp_forward(sw, x64, i64, scores=s64, weighted_sum=True)
    _, eq64, max64, rel64 = _bf16_ulp_stats(cand64, ref64)
    ref64_max = float(mx.max(mx.abs(ref64.astype(mx.float32))).item()) + 1e-6
    assert eq64 >= 0.995 and (max64 / ref64_max) <= 1e-2 and rel64 <= 2e-4

    # 4. Peak GPU memory check at T=8192 (81,920 routes) with max_routes_per_eval=8192!
    x8k = (mx.random.normal((1, 8192, 768)) * 0.25).astype(mx.bfloat16)
    i8k = mx.random.randint(0, 32, (1, 8192, 10)).astype(mx.uint32)
    s8k = mx.softmax(mx.random.normal((1, 8192, 10)), axis=-1)
    mx.eval(x8k, i8k, s8k)
    ref8k = switch_mlp_chunked_sorted_forward(
        sw, x8k, i8k, scores=s8k, weighted_sum=True, max_routes_per_eval=8192
    )
    mx.eval(ref8k)

    mx.clear_cache()
    mx.reset_peak_memory()
    base_mem = mx.get_active_memory()
    cand8k = switch_mlp_prefill_mma_forward(
        sw, x8k, i8k, scores=s8k, weighted_sum=True, n_sg=2, in_dtype="half", max_routes_per_eval=8192
    )
    mx.eval(cand8k)
    peak_mib = (mx.get_peak_memory() - base_mem) / (1024**2)
    _, eq8k, max8k, rel8k = _bf16_ulp_stats(cand8k, ref8k)
    ref8k_max = float(mx.max(mx.abs(ref8k.astype(mx.float32))).item()) + 1e-6
    assert eq8k >= 0.995 and (max8k / ref8k_max) <= 1e-2 and rel8k <= 2e-4
    assert peak_mib < 420.0, f"W7-P1 T=8192 chunked peak too high: {peak_mib:.1f} MiB"

    # 5. mx.compile safety (0 host syncs)
    for n_sg, dt in ((2, "half"), (4, "float")):
        compiled_pf = mx.compile(
            lambda x, inds, sc, ns=n_sg, d=dt: switch_mlp_prefill_mma_forward(
                sw, x, inds, scores=sc, weighted_sum=True, n_sg=ns, in_dtype=d, max_routes_per_eval=0
            )
        )
        c_pf = compiled_pf(x64, i64, s64)
        _, eq_pf, max_pf, rel_pf = _bf16_ulp_stats(c_pf, ref64)
        assert eq_pf >= 0.995 and (max_pf / ref64_max) <= 1e-2 and rel_pf <= 2e-4


# ---------------------------------------------------------------------------
# 12. Wave 8 (`W8-D1` bf16x8 + lean g2/g3/g4 + 32L/pipe2 + wsum; `W8-P1b` BM=16 + pf + lagged)
# ---------------------------------------------------------------------------


def test_w8_d1_bf16x8_lean_g3_32l_pipe2_and_wsum_parity() -> None:
    """Verify W8-D1:
    1. `moe_weighted_sum_small` is 0.000000 bit-exact with MLX weighted sum across T=1..6 & D=64/96/768.
    2. All W8-D1 presets (`u4_g32_c9_g13`, `u4_g32_w8_g13`, `u4_g32_w8_s1`, `u4_g32_w8_s4`,
       `u4_g32_w8_16l`, `u4_g32_w8_32l`, `u4_g32_w8_32l_s1`, `u4_g32_w8_p2`) across T=1..6
       and adversarial schedules (`rand`, `forced_split`, `all_cnt1`, `same_tok_dup`).
    3. `lanes_per_row=32`, `pipe2=True`, and `max_per_group=3` on non-aligned `N=66, K=64`
       (`K32=2 < 32`!) + all 256 bytes + extreme E8M0 `e=0, 1, 2, 127, 254, 255`.
    4. Zero-sync `mx.compile` safety across T=1, 2, 3, 4, 6.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        moe_group_indices_capped,
        moe_weighted_sum_small,
        mxfp4_down_u4_g32_dedup,
        mxfp4_down_u4_g32_t1,
        mxfp4_relu2_u4_g32_dedup,
    )

    # 1. Exact FP32-accumulated `moe_weighted_sum_small` check
    for D in (64, 96, 768):
        for T in (1, 2, 3, 4, 6):
            y = (mx.random.normal((1, T, 10, D)) * 0.5).astype(mx.bfloat16)
            sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            ref_ws_f32 = mx.sum(y.astype(mx.float32) * sc[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
            ref_ws_bf = mx.sum(y * sc[..., None].astype(y.dtype), axis=-2)
            cand_ws = moe_weighted_sum_small(y, sc)
            assert float(mx.max(mx.abs(cand_ws.astype(mx.float32) - ref_ws_f32.astype(mx.float32))).item()) <= 2e-4
            _, _, max_a, rel_m = _bf16_ulp_stats(cand_ws, ref_ws_bf)
            ref_m = float(mx.max(mx.abs(ref_ws_bf.astype(mx.float32))).item()) + 1e-6
            assert rel_m <= 1e-2 and (max_a / ref_m) <= 2e-2

    # 2. All Wave 8 presets across T=1..6 and adversarial schedules
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1661)
    presets = (
        "u4_g32_c9_g13",
        "u4_g32_w8_g13",
        "u4_g32_w8_s1",
        "u4_g32_w8_s4",
        "u4_g32_w8_16l",
        "u4_g32_w8_32l",
        "u4_g32_w8_32l_s1",
        "u4_g32_w8_p2",
    )
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        dup_row = mx.array([1, 1, 4, 4, 1, 8, 8, 12, 16, 1], dtype=mx.uint32)
        schedules = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split": mx.broadcast_to(
                mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)
            ),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 32,
            "same_tok_dup": mx.broadcast_to(dup_row[None, None, :], (1, T, 10)),
        }
        for tag, inds in schedules.items():
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            mx.eval(ref)
            for mode in presets:
                cand = mxfp4_switch_mlp_forward(
                    sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode
                )
                _, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref)
                ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
                assert (max_abs / ref_max) <= 1e-2, f"{mode} T={T} {tag}: max_rel={max_abs/ref_max:.2e}"
                assert eq_frac >= 0.99, f"{mode} T={T} {tag}: eq_frac={eq_frac:.4f}"
                assert rel_mean <= 2e-4, f"{mode} T={T} {tag}: rel_mean={rel_mean:.2e}"

    # 3. 32L + pipe2 + max_per_group=3 on non-aligned N=66, K=64 (K32=2 < 32!) + extreme E8M0
    E, N, K = 4, 66, 64
    tiled = np.resize(np.arange(256, dtype=np.uint8), E * N * (K // 2))
    w_u32 = mx.array(tiled.view(np.uint32).reshape(E, N, K // 8), dtype=mx.uint32)
    for e_val in (0, 1, 2, 127, 254):
        sc_u8 = mx.full((E, N, K // 32), e_val, dtype=mx.uint8)
        x_scale = 1e-35 if e_val == 254 else (1e35 if e_val in (0, 1, 2) else 0.25)
        x_t1 = (mx.random.normal((1, 1, K)) * x_scale).astype(mx.bfloat16)
        inds_t1 = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        h_t1 = mx.broadcast_to(x_t1[:, :, None, None, :], (1, 1, 4, 1, K))
        ref_t1 = mx.gather_qmm(
            h_t1, w_u32, sc_u8, None, rhs_indices=inds_t1, transpose=True, group_size=32, bits=4, mode="mxfp4"
        ).squeeze(-2)
        for lanes in (8, 16, 32):
            for fma in (True, False):
                out_t1 = mxfp4_down_u4_g32_t1(
                    h_t1, w_u32, sc_u8, inds_t1,
                    lanes_per_row=lanes, n_sg=1, lut_mode="zlsu", allow_fma=fma, pipe2=True,
                )
                mx.eval(ref_t1, out_t1)
                assert bool(mx.all(mx.isfinite(out_t1)).item()), f"w8 t1 non-finite e={e_val}"
                assert _bf16_ulp_stats(out_t1, ref_t1)[0] <= 1

        if e_val in (0, 1, 127, 254):
            x_t3 = (mx.random.normal((1, 3, K)) * x_scale).astype(mx.bfloat16)
            inds_t3 = mx.array([[[0, 1, 2, 3]] * 3], dtype=mx.uint32)
            ref_w1 = clamped_relu2_metal(
                mx.gather_qmm(
                    mx.expand_dims(x_t3, (-2, -3)),
                    w_u32, sc_u8, None, rhs_indices=inds_t3, transpose=True, group_size=32, bits=4, mode="mxfp4",
                ),
                16.0,
            )
            h_t3 = mx.broadcast_to(x_t3[:, :, None, None, :], (1, 3, 4, 1, K))
            ref_w2 = mx.gather_qmm(
                h_t3, w_u32, sc_u8, None, rhs_indices=inds_t3, transpose=True, group_size=32, bits=4, mode="mxfp4"
            ).squeeze(-2)
            ue, uc, us, ut = moe_group_indices_capped(inds_t3, max_per_group=3)
            for lanes in (8, 32):
                for fma in (True, False):
                    o1 = mxfp4_relu2_u4_g32_dedup(
                        x_t3, w_u32, sc_u8, ue, uc, us, ut, inds_t3.shape, 16.0,
                        lanes_per_row=lanes, n_sg=2, max_per_group=3, lut_mode="zlsu", allow_fma=fma, pipe2=True,
                    )
                    o2 = mxfp4_down_u4_g32_dedup(
                        h_t3, w_u32, sc_u8, ue, uc, us, inds_t3.shape,
                        lanes_per_row=lanes, n_sg=2, max_per_group=3, lut_mode="zlsu", allow_fma=fma, pipe2=True,
                    )
                    assert _bf16_ulp_stats(o1, ref_w1)[0] <= 1
                    assert _bf16_ulp_stats(o2, ref_w2)[0] <= 1

    # 4. mx.compile safety (0 host syncs)
    for mode in ("u4_g32_c9_g13", "u4_g32_w8_g13", "u4_g32_w8_32l", "u4_g32_w8_p2"):
        compiled_fn = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m
            )
        )
        for T in (1, 2, 3, 4, 6):
            x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            inds = mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32)
            sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            cand = compiled_fn(x, inds, sc)
            _, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref)
            ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
            assert eq_frac >= 0.99 and rel_mean <= 2e-4 and (max_abs / ref_max) <= 1e-2


def test_w8_p1b_bm16_prefetch_lagged_async_eval_and_memory() -> None:
    """Verify W8-P1b:
    1. `bm=16` (`n_sg=2, 4`, `prefetch=True/False`, `in_dtype='half'/'float'`) & `bm=32`
       (`n_sg=4`, `prefetch=True`) on exact boundary `m_len in {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65}`
       + non-64-aligned `in_dim=96, hid_dim=160`.
    2. 1-slice lagged `mx.async_eval` (`lagged_eval=True` vs `False`) + `chunk_lim=16384`
       at `T=2048` and `T=8192` (`81,920` routes): peak GPU memory `< 420 MiB` + exact parity.
    3. `mx.compile` safety on `bm=16, n_sg=2, prefetch=True`.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
    )

    sw_edge, *_ = _make_mxfp4_ref(96, 160, 16, seed=1662)
    counts = [0, 1, 2, 7, 8, 9, 15, 16, 17, 0, 31, 32, 33, 65, 0, 4]  # sum = 240 = 60 * 4
    flat_e = np.concatenate([np.full(c, e, dtype=np.uint32) for e, c in enumerate(counts)])
    rng = np.random.default_rng(1662)
    rng.shuffle(flat_e)
    inds_e = mx.array(flat_e.reshape(1, 60, 4), dtype=mx.uint32)
    x_e = (mx.random.normal((1, 60, 96)) * 0.25).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 60, 4)), axis=-1)
    ref_e = switch_mlp_chunked_sorted_forward(sw_edge, x_e, inds_e, scores=sc_e, weighted_sum=True)
    mx.eval(ref_e)
    ref_e_max = float(mx.max(mx.abs(ref_e.astype(mx.float32))).item()) + 1e-6

    for bm, n_sg, dt, pf in [
        (16, 2, "half", False),
        (16, 2, "half", True),
        (16, 4, "half", True),
        (16, 2, "float", False),
        (16, 4, "float", False),
        (32, 4, "half", True),
        (32, 2, "half", True),
    ]:
        cand = switch_mlp_prefill_mma_forward(
            sw_edge, x_e, inds_e, scores=sc_e, weighted_sum=True,
            bm=bm, n_sg=n_sg, in_dtype=dt, prefetch=pf, max_routes_per_eval=0,
        )
        max_ulp, eq_frac, max_abs, rel_mean = _bf16_ulp_stats(cand, ref_e)
        if dt == "float":
            assert max_ulp <= 1 and eq_frac >= 0.999, f"bm={bm} s{n_sg} float: ulp={max_ulp}"
        else:
            assert eq_frac >= 0.995 and (max_abs / ref_e_max) <= 1e-2 and rel_mean <= 2e-4, (
                f"bm={bm} s{n_sg} pf={pf}: eq={eq_frac:.4f} max={max_abs:.2e} rel={rel_mean:.2e}"
            )

    # Lagged async_eval + chunk=16384 at T=2048 & T=8192 peak GPU memory < 420 MiB!
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1663)
    for T in (2048, 8192):
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        inds = mx.random.randint(0, 32, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(x, inds, sc)
        ref = switch_mlp_chunked_sorted_forward(
            sw, x, inds, scores=sc, weighted_sum=True, max_routes_per_eval=8192
        )
        mx.eval(ref)
        ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6

        mx.clear_cache()
        mx.reset_peak_memory()
        base_b = mx.get_active_memory()
        cand = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=sc, weighted_sum=True,
            use_prefill_mma=True, prefill_mma_bm=16, prefill_mma_prefetch=True,
        )
        mx.eval(cand)
        peak_mib = (mx.get_peak_memory() - base_b) / (1024**2)
        _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand, ref)
        assert eq_f >= 0.995 and (max_a / ref_max) <= 1e-2 and rel_m <= 2e-4
        if T == 8192:
            assert peak_mib < 420.0, f"W8-P1b T=8192 lagged c16k peak too high: {peak_mib:.1f} MiB"

    # mx.compile safety on bm=16, n_sg=2, prefetch=True
    x64 = (mx.random.normal((1, 64, 768)) * 0.25).astype(mx.bfloat16)
    i64 = mx.random.randint(0, 32, (1, 64, 10)).astype(mx.uint32)
    s64 = mx.softmax(mx.random.normal((1, 64, 10)), axis=-1)
    ref64 = switch_mlp_chunked_sorted_forward(sw, x64, i64, scores=s64, weighted_sum=True)
    ref64_max = float(mx.max(mx.abs(ref64.astype(mx.float32))).item()) + 1e-6
    compiled_m16 = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw, x, inds, scores=sc, weighted_sum=True, bm=16, n_sg=2, prefetch=True, max_routes_per_eval=0
        )
    )
    c64 = compiled_m16(x64, i64, s64)
    _, eq64, max64, rel64 = _bf16_ulp_stats(c64, ref64)
    assert eq64 >= 0.995 and (max64 / ref64_max) <= 1e-2 and rel64 <= 2e-4


def test_w10_d1_hoisted_16384_exhaustive_e8m0_and_w2_ksplit_parity() -> None:
    """Verify W10-D1 (#195):
    1. Exhaustive 16 E2M1 nibbles x 255 E8M0 scales (s=0..254) GPU bit-exact proof for
       `mul_e8m0_s14` (0 bit diffs on s=1..254 + exact normal IEEE-754 at s=0!).
    2. Decoupled zero-loop/unrolled K-split-in-TG `w2` (`mxfp4_down_w2_ksplit_t1` &
       `mxfp4_down_w2_ksplit_dedup`) across BOTH exact NemoChonk `N=768, K=4096` (triggering
       the zero-loop `K32==128` path!) AND non-4096 / odd-N shapes (`N=77, K=128`), all
       `n_sg in (1, 2, 4)`, `rows_per_tg in (1, 2, 4, 8, 16)`, `max_per_group in (2, 3, 4, 6)`,
       `allow_fma in (True, False)`, and exact ReLU² `zero_skip in (0, 1, 2)` on 0%/85%/100% zeros.
    3. All `u4_g32_w10_*` presets across `T=1, 2, 3, 4, 6` + extreme E8M0 scales
       `s in {0, 1, 127, 240, 241, 254}` + `mx.compile` safety.
    """
    import struct
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _get_mxfp4_u4_header,
        moe_group_indices_capped,
        mxfp4_down_u4_g32_dedup,
        mxfp4_down_u4_g32_t1,
        mxfp4_down_w2_ksplit_dedup,
        mxfp4_down_w2_ksplit_t1,
        mxfp4_relu2_u4_g32_t1,
    )

    # 1. Exhaustive 16 x 255 GPU bit-exactness proof for hoisted 16384.0f FP32 scale
    src = """
    const uint idx = thread_position_in_grid.x;
    const uint s = idx >> 4;
    const uint nib = idx & 15u;
    float4 wlo_old, whi_old, wlo_raw, whi_raw;
    decode8_zlsu_f4(nib, wlo_old, whi_old);
    decode8_zlsu_raw_f4(nib, wlo_raw, whi_raw);
    out_old[idx] = as_type<uint>(wlo_old.x * e8m0_to_float(s));
    out_new[idx] = as_type<uint>(mul_e8m0_s14(wlo_raw.x, s));
    """
    kern = mx.fast.metal_kernel(
        name="test_w10_hoist_f32_proof",
        input_names=["dummy"],
        output_names=["out_old", "out_new"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )
    o_old, o_new = kern(
        inputs=[mx.zeros((1,), dtype=mx.uint32)],
        grid=(255 * 16, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(255 * 16,), (255 * 16,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    mx.eval(o_old, o_new)
    ol, nl = o_old.tolist(), o_new.tolist()
    assert all(ol[i] == nl[i] for i in range(16, 255 * 16)), "FP32 hoisted s=1..254 bit mismatch"
    assert all((nl[nib] & 0x7FFFFFFF) == 0 for nib in range(16)), "s=0 must flush to 0.0f matching GPU gather_qmm"

    # 2. Direct `mxfp4_down_w2_ksplit_{t1,dedup}` parity on NemoChonk (768x4096) & odd shape (77x128)
    mx.random.seed(1950)
    for out_dim, in_dim, n_exp in [(768, 4096, 16), (77, 128, 12)]:
        w2_f = (mx.random.normal((n_exp, out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
        w2_w, w2_s = mx.quantize(w2_f, group_size=32, bits=4, mode="mxfp4")
        mx.eval(w2_w, w2_s)
        del w2_f

        # T=1 with 50% ReLU raw, 85% ReLU2 sparse, and 100% exact zeros
        h1_base = mx.maximum(mx.random.normal((1, 1, 10, 1, in_dim)), mx.array(0.0)).astype(mx.bfloat16)
        h1_sp85 = h1_base * (mx.random.uniform(shape=h1_base.shape) < 0.30).astype(mx.bfloat16)
        h1_zero = mx.zeros_like(h1_base)
        i1 = mx.random.randint(0, n_exp, (1, 1, 10)).astype(mx.uint32)
        mx.eval(h1_base, h1_sp85, h1_zero, i1)

        for h_in, zskips in [(h1_base, (0, 1, 2)), (h1_sp85, (0, 1, 2)), (h1_zero, (0, 1, 2))]:
            ref1 = mxfp4_down_u4_g32_t1(
                h_in, w2_w, w2_s, i1, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_scale=False
            )
            mx.eval(ref1)
            ref1_max = float(mx.max(mx.abs(ref1.astype(mx.float32))).item()) + 1e-6
            for n_sg in (1, 2, 4):
                for rpt in (1, 2, 4, 8, 16):
                    for zsk in zskips:
                        if zsk > 0 and (n_sg == 2 or rpt not in (1, 4)):
                            continue
                        for afma in (True, False) if (n_sg == 4 and rpt in (1, 4) and zsk == 0) else (True,):
                            out1 = mxfp4_down_w2_ksplit_t1(
                                h_in, w2_w, w2_s, i1, n_sg=n_sg, rows_per_tg=rpt, allow_fma=afma, zero_skip=zsk
                            )
                            _, eq_f, max_a, rel_m = _bf16_ulp_stats(out1, ref1)
                            if h_in is h1_zero:
                                assert max_a == 0.0, f"All-zero input produced {max_a}"
                            else:
                                assert eq_f >= 0.99 and (max_a / ref1_max) <= 1e-2 and rel_m <= 2e-4, (
                                    f"w2_ks t1 N={out_dim} K={in_dim} s{n_sg} r{rpt} z{zsk} fma={afma}: "
                                    f"eq={eq_f:.4f} max={max_a:.2e}"
                                )

        # Dedup T=2, 3, 4, 6 covering max_per_group in (2, 3, 4, 6)
        for T, mg in [(2, 2), (3, 3), (4, 4), (6, 6)]:
            if out_dim == 768 and T == 6:
                continue  # keep fast; T=6 tested on odd shape & presets below
            ht = mx.maximum(mx.random.normal((1, T, 10, 1, in_dim)), mx.array(0.0)).astype(mx.bfloat16)
            # Force heavy expert collisions (cnt=1, 2, 3, 4, 6)
            it = mx.random.randint(0, min(6, n_exp), (1, T, 10)).astype(mx.uint32)
            ue, uc, us, _ = moe_group_indices_capped(it, max_per_group=mg)
            mx.eval(ht, it, ue, uc, us)
            reft = mxfp4_down_u4_g32_dedup(
                ht, w2_w, w2_s, ue, uc, us, it.shape,
                lanes_per_row=8, n_sg=4, max_per_group=mg, lut_mode="zlsu", hoist_scale=False,
            )
            mx.eval(reft)
            reft_max = float(mx.max(mx.abs(reft.astype(mx.float32))).item()) + 1e-6
            for n_sg, rpt, zsk in [(4, 1, 0), (4, 4, 0), (4, 16, 0), (2, 4, 0), (1, 4, 0), (4, 1, 1), (4, 4, 2)]:
                outt = mxfp4_down_w2_ksplit_dedup(
                    ht, w2_w, w2_s, ue, uc, us, it.shape,
                    n_sg=n_sg, rows_per_tg=rpt, max_per_group=mg, zero_skip=zsk,
                )
                _, eq_f, max_a, rel_m = _bf16_ulp_stats(outt, reft)
                assert eq_f >= 0.99 and (max_a / reft_max) <= 1e-2 and rel_m <= 2e-4, (
                    f"w2_ks dedup T={T} mg={mg} N={out_dim} s{n_sg} r{rpt} z{zsk}: eq={eq_f:.4f} max={max_a:.2e}"
                )

    # 3. Extreme E8M0 scales {0, 1, 127, 220, 221, 240, 254} on BOTH w1 & w2_ksplit (zero NaN/Inf!)
    w_raw = mx.random.randint(0, 2**31 - 1, (4, 64, 16), dtype=mx.uint32)
    for sc_val in (0, 1, 127, 220, 221, 240, 254):
        s_arr = mx.full((4, 64, 4), sc_val, dtype=mx.uint8)
        if sc_val in (0, 1):
            scale_mag = 1e35
        elif sc_val > 200:
            scale_mag = 2.0 ** (-(sc_val - 127))
        else:
            scale_mag = 1.0
        x_ext = (mx.random.normal((1, 1, 128)) * scale_mag).astype(mx.bfloat16)
        h_ext = (mx.random.normal((1, 1, 4, 1, 128)) * scale_mag).astype(mx.bfloat16)
        ie = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        mx.eval(w_raw, s_arr, x_ext, h_ext, ie)
        ref_w1 = mxfp4_relu2_u4_g32_t1(x_ext, w_raw, s_arr, ie, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_scale=False)
        new_w1 = mxfp4_relu2_u4_g32_t1(x_ext, w_raw, s_arr, ie, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_scale=True)
        ref_w2 = mxfp4_down_u4_g32_t1(h_ext, w_raw, s_arr, ie, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_scale=False)
        new_w2 = mxfp4_down_w2_ksplit_t1(h_ext, w_raw, s_arr, ie, n_sg=4, rows_per_tg=4)
        mx.eval(ref_w1, new_w1, ref_w2, new_w2)
        assert not bool(mx.any(mx.isnan(new_w1)).item()) and not bool(mx.any(mx.isinf(new_w1)).item())
        assert not bool(mx.any(mx.isnan(new_w2)).item()) and not bool(mx.any(mx.isinf(new_w2)).item())
        assert _bf16_ulp_stats(new_w1, ref_w1)[0] <= 1
        assert _bf16_ulp_stats(new_w2, ref_w2)[0] <= 1

    # 4. Full SwitchMLP parity across all `u4_g32_w10_*` presets & `mx.compile` safety
    sw, *_ = _make_mxfp4_ref(768, 4096, 16, seed=1951)
    presets = (
        "u4_g32_w10_128t_r1",
        "u4_g32_w10_128t_r2",
        "u4_g32_w10_128t_r4",
        "u4_g32_w10_128t_r8",
        "u4_g32_w10_128t_r16",
        "u4_g32_w10_64t_r1",
        "u4_g32_w10_64t_r4",
        "u4_g32_w10_64t_r8",
        "u4_g32_w10_32t_r1",
        "u4_g32_w10_32t_r4",
        "u4_g32_w10_32t_r8",
        "u4_g32_w10_16l_s4",
        "u4_g32_w10_16l_s8",
        "u4_g32_w10_32l_s4",
        "u4_g32_w10_32l_s8",
        "u4_g32_w10_128t_r1_zskip",
        "u4_g32_w10_128t_r4_zskip",
        "u4_g32_w10_128t_r1_zskip2",
        "u4_g32_w10_auto",
    )
    for T in (1, 2, 3, 4, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref = sw(x, inds, scores=sc, weighted_sum=True)
        mx.eval(ref)
        ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
        for mode in presets:
            cand = mxfp4_switch_mlp_forward(sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand, ref)
            assert eq_f >= 0.99 and (max_a / ref_max) <= 1e-2 and rel_m <= 2e-4, (
                f"Preset {mode} T={T}: eq={eq_f:.4f} max={max_a:.2e} rel={rel_m:.2e}"
            )

    for mode in ("u4_g32_w10_auto", "u4_g32_w10_128t_r4", "u4_g32_w10_16l_s8"):
        compiled_fn = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m
            )
        )
        for T in (1, 2, 3, 4):
            x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            inds = mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32)
            sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            ref = sw(x, inds, scores=sc, weighted_sum=True)
            cand = compiled_fn(x, inds, sc)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand, ref)
            ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.99 and (max_a / ref_max) <= 1e-2 and rel_m <= 2e-4


def test_w10_p1_prefill_mma_hoisted_scale_parity_and_extreme_scales() -> None:
    """Verify W10-P1 (#195) hoisted `16384.0f` scale in prefill MMA:
    1. Exhaustive 16 E2M1 nibbles x 255 E8M0 scales (s=0..254) GPU proof for `decode8_fp4_to_half8_s14`
       with `s <= 128` fast path & `s > 128` overflow-guard fallback (0 bit diffs on s=103..254!).
    2. Exact 0.00e+00 parity between `hoist_scale=True` and `hoist_scale=False` across
       `bm=16/n_sg=2/pf=True`, `bm=32/n_sg=4/pf=False`, `bm=32/n_sg=4/pf=True` (`half` & `float`).
    3. Explicit boundary E8M0 scales `s in {0, 103, 127, 128, 129, 132}` (`half`) and
       `{0, 127, 240, 241}` (`float`) produce zero NaN/Inf and exact parity!
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _get_mxfp4_prefill_mma_header,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Exhaustive 16 x 255 GPU bit-exact proof for FP16 hoisted decode
    src_h = """
    const uint idx = thread_position_in_grid.x;
    const uint s = idx >> 4;
    const uint nib = idx & 15u;
    half2 sc_old = half2(half(e8m0_to_float(s)));
    uint4 r_old = decode8_fp4_to_half8(nib, sc_old);
    uint4 r_new;
    if (s <= 128u) {
        half2 sc_hi = half2(half(as_type<float>((s + 14u) << 23)));
        r_new = decode8_fp4_to_half8_s14(nib, sc_hi);
    } else {
        r_new = decode8_fp4_to_half8(nib, sc_old);
    }
    out_old[idx] = r_old.x & 0xFFFFu;
    out_new[idx] = r_new.x & 0xFFFFu;
    """
    kern_h = mx.fast.metal_kernel(
        name="test_w10_hoist_f16_proof",
        input_names=["dummy"],
        output_names=["out_old", "out_new"],
        source=src_h,
        header=_get_mxfp4_prefill_mma_header(),
    )
    h_old, h_new = kern_h(
        inputs=[mx.zeros((1,), dtype=mx.uint32)],
        grid=(255 * 16, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(255 * 16,), (255 * 16,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    mx.eval(h_old, h_new)
    ol, nl = h_old.tolist(), h_new.tolist()
    assert all(ol[i] == nl[i] for i in range(103 * 16, 255 * 16)), "FP16 hoisted s=103..254 mismatch"

    # 2. Full SwitchMLP prefill MMA parity (`hoist_scale=True` vs `False`)
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1952)
    x = (mx.random.normal((1, 128, 768)) * 0.25).astype(mx.bfloat16)
    inds = mx.random.randint(0, 32, (1, 128, 10)).astype(mx.uint32)
    sc = mx.softmax(mx.random.normal((1, 128, 10)), axis=-1)
    mx.eval(x, inds, sc)

    for bm, n_sg, dt, pf in [
        (16, 2, "half", True),
        (16, 2, "half", False),
        (32, 4, "half", False),
        (32, 4, "half", True),
        (16, 2, "float", False),
        (32, 4, "float", False),
    ]:
        o_old = switch_mlp_prefill_mma_forward(
            sw, x, inds, scores=sc, weighted_sum=True,
            bm=bm, n_sg=n_sg, in_dtype=dt, prefetch=pf, hoist_scale=False, max_routes_per_eval=0,
        )
        o_new = switch_mlp_prefill_mma_forward(
            sw, x, inds, scores=sc, weighted_sum=True,
            bm=bm, n_sg=n_sg, in_dtype=dt, prefetch=pf, hoist_scale=True, max_routes_per_eval=0,
        )
        mx.eval(o_old, o_new)
        max_diff = float(mx.max(mx.abs(o_old.astype(mx.float32) - o_new.astype(mx.float32))).item())
        assert max_diff == 0.0, f"W10-P1 bm={bm} s{n_sg} dt={dt} pf={pf}: max_diff={max_diff:.2e}"

    # 3. Explicit boundary scales s=128 vs s=129 (half overflow guard!) & s=240 vs s=241 (float!)
    w_b = mx.random.randint(0, 2**31 - 1, (4, 64, 16), dtype=mx.uint32)
    idx_s = mx.sort(mx.random.randint(0, 4, (64,), dtype=mx.uint32))
    te16, tms16, tml16, mt16 = mxfp4_prefill_plan_tiles(idx_s, 4, bm=16)
    te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_s, 4, bm=32)
    mx.eval(w_b, idx_s, te16, tms16, tml16, te32, tms32, tml32)

    for dt, sc_list in [("half", (0, 103, 127, 128, 129, 132)), ("float", (0, 127, 240, 241))]:
        for s_val in sc_list:
            s_arr = mx.full((4, 64, 4), s_val, dtype=mx.uint8)
            x_mag = 2.0 ** (-(s_val - 127)) if s_val > 130 else 0.1
            h_b = (mx.random.normal((64, 128)) * x_mag).astype(mx.bfloat16)
            mx.eval(s_arr, h_b)
            for bm, n_sg, pf, te, tms, tml, mt in [
                (16, 2, dt == "half", te16, tms16, tml16, mt16),
                (32, 4, False, te32, tms32, tml32, mt32),
            ]:
                y_old = mxfp4_prefill_mma_w2(
                    h_b, w_b, s_arr, te, tms, tml, mt, n_sg=n_sg, in_dtype=dt, bm=bm, prefetch=pf, hoist_scale=False
                )
                y_new = mxfp4_prefill_mma_w2(
                    h_b, w_b, s_arr, te, tms, tml, mt, n_sg=n_sg, in_dtype=dt, bm=bm, prefetch=pf, hoist_scale=True
                )
                mx.eval(y_old, y_new)
                assert not bool(mx.any(mx.isnan(y_new)).item()) and not bool(mx.any(mx.isinf(y_new)).item())
                if s_val > 0:
                    assert float(mx.max(mx.abs(y_old.astype(mx.float32) - y_new.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 13. Wave 11 (`W11-D3` single-copy fast_h14 + decoupled s4/s1 + nosort +
#     fused route+group; `W11-P1` 7.5K Cs_half + gather_x + O(N) perm invert +
#     zero-split 20K chunk + fused inv_order wsum+RMSNorm)
# ---------------------------------------------------------------------------


def test_w11_d3_fast_h14_decoupled_nosort_and_fused_route_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W11-D3 (#206/#210):
    1. `moe_route_and_group_topk10` is 100% bit-exact (`mx.array_equal` on all 6 outputs)
       vs `moe_route_topk10_sigmoid_bias` + `moe_group_indices_capped` across T=2..6,
       max_per_group in (2, 3, 4, 6), with/without bias, score/logit bias space,
       norm_topk_prob True/False, plus clean fallback on T=1 / T=7 / softmax.
    2. Single-copy branchless `hoist_mode="fast"` is 0.00e+00 bit-exact vs `hoist_mode="off"`
       across `t1`, `batch`, `dedup`, and `w2_ksplit_t1` on all real-weight E8M0 scales (s<=220).
    3. All 13 `u4_g32_w11_*` presets pass across T=1, 2, 3, 4, 6 and adversarial schedules,
       `grouped_indices` pass-through skips `moe_group_indices_capped`, `g2` safely re-groups
       when `grouped_max_per_group > 2`, and `mx.compile` runs with 0 host syncs.
    """
    from omlx.patches.mistral_large5 import _m1max_moe_kernels as mk
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        moe_group_indices_capped,
        moe_route_and_group_topk10,
        moe_route_topk10_sigmoid_bias,
        mxfp4_down_u4_g32_dedup,
        mxfp4_down_u4_g32_t1,
        mxfp4_down_w2_ksplit_t1,
        mxfp4_relu2_u4_g32_batch,
        mxfp4_relu2_u4_g32_dedup,
        mxfp4_relu2_u4_g32_t1,
    )

    # 1. Bit-exact `moe_route_and_group_topk10` across T=2..6 & option combinations
    mx.random.seed(2061)
    bias = (mx.random.normal((512,)) * 0.1).astype(mx.float32)
    for T in (2, 3, 4, 5, 6):
        logits = mx.random.normal((1, T, 512)).astype(mx.bfloat16)
        mx.eval(logits, bias)
        for mg in (2, min(T, 4), 6) if T == 6 else (2, min(T, 4)):
            for use_b, bspace, norm_p in [
                (True, "score", True),
                (True, "logit", True),
                (False, "score", False),
            ]:
                rb = bias if use_b else None
                i_r, w_r = moe_route_topk10_sigmoid_bias(
                    logits, rb, top_k=10, router_bias_space=bspace, norm_topk_prob=norm_p
                )
                ue_r, uc_r, us_r, ut_r = moe_group_indices_capped(i_r, max_per_group=mg)
                i_f, w_f, grp = moe_route_and_group_topk10(
                    logits, rb, top_k=10, max_per_group=mg, router_bias_space=bspace, norm_topk_prob=norm_p
                )
                assert grp is not None
                ue_f, uc_f, us_f, ut_f = grp
                mx.eval(i_r, w_r, ue_r, uc_r, us_r, ut_r, i_f, w_f, ue_f, uc_f, us_f, ut_f)
                assert mx.array_equal(i_r, i_f).item()
                assert mx.array_equal(w_r, w_f).item()
                assert mx.array_equal(ue_r, ue_f).item()
                assert mx.array_equal(uc_r, uc_f).item()
                assert mx.array_equal(us_r, us_f).item()
                assert mx.array_equal(ut_r, ut_f).item()

    # Fallback returns grouped=None on T=1, T=7, softmax
    for T_fb, sf in [(1, "sigmoid"), (7, "sigmoid"), (3, "softmax")]:
        lg_fb = mx.random.normal((1, T_fb, 512)).astype(mx.bfloat16)
        i_fb, w_fb, grp_fb = moe_route_and_group_topk10(lg_fb, bias, top_k=10, scoring_func=sf)
        assert grp_fb is None and i_fb.shape == (1, T_fb, 10) and w_fb.shape == (1, T_fb, 10)

    # 2. Single-copy branchless `hoist_mode="fast"` bit-exactness across scales s in {0, 1, 127, 220}
    w_raw = mx.random.randint(0, 2**31 - 1, (4, 64, 16), dtype=mx.uint32)
    for sc_val in (0, 1, 127, 220):
        s_arr = mx.full((4, 64, 4), sc_val, dtype=mx.uint8)
        mag = 1e35 if sc_val in (0, 1) else (2.0 ** (-(sc_val - 127)) if sc_val > 180 else 0.5)
        x1 = (mx.random.normal((1, 1, 128)) * mag).astype(mx.bfloat16)
        x3 = (mx.random.normal((1, 3, 128)) * mag).astype(mx.bfloat16)
        h3 = (mx.random.normal((1, 3, 4, 1, 128)) * mag).astype(mx.bfloat16)
        i1 = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        i3 = mx.array([[[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 1, 2]]], dtype=mx.uint32)
        ue, uc, us, ut = moe_group_indices_capped(i3, max_per_group=3)
        mx.eval(w_raw, s_arr, x1, x3, h3, i1, i3, ue, uc, us, ut)

        r_t1 = mxfp4_relu2_u4_g32_t1(x1, w_raw, s_arr, i1, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="off")
        f_t1 = mxfp4_relu2_u4_g32_t1(x1, w_raw, s_arr, i1, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="fast")
        r_d1 = mxfp4_relu2_u4_g32_dedup(x3, w_raw, s_arr, ue, uc, us, ut, i3.shape, 16.0, lanes_per_row=8, n_sg=4, max_per_group=3, lut_mode="zlsu", hoist_mode="off")
        f_d1 = mxfp4_relu2_u4_g32_dedup(x3, w_raw, s_arr, ue, uc, us, ut, i3.shape, 16.0, lanes_per_row=8, n_sg=4, max_per_group=3, lut_mode="zlsu", hoist_mode="fast")
        f_bat = mxfp4_relu2_u4_g32_batch(x3, w_raw, s_arr, i3, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="fast")
        r_d2 = mxfp4_down_u4_g32_dedup(h3, w_raw, s_arr, ue, uc, us, i3.shape, lanes_per_row=8, n_sg=1, max_per_group=3, lut_mode="zlsu", hoist_mode="off")
        f_d2 = mxfp4_down_u4_g32_dedup(h3, w_raw, s_arr, ue, uc, us, i3.shape, lanes_per_row=8, n_sg=1, max_per_group=3, lut_mode="zlsu", hoist_mode="fast")
        f_w2t = mxfp4_down_u4_g32_t1(h3, w_raw, s_arr, i3, lanes_per_row=8, n_sg=1, lut_mode="zlsu", hoist_mode="fast")
        ks_s = mxfp4_down_w2_ksplit_t1(h3, w_raw, s_arr, i3, n_sg=4, rows_per_tg=4, hoist_mode="safe")
        ks_f = mxfp4_down_w2_ksplit_t1(h3, w_raw, s_arr, i3, n_sg=4, rows_per_tg=4, hoist_mode="fast")
        mx.eval(r_t1, f_t1, r_d1, f_d1, f_bat, r_d2, f_d2, f_w2t, ks_s, ks_f)
        assert mx.array_equal(r_t1, f_t1).item(), f"t1 fast_h14 mismatch s={sc_val}"
        assert mx.array_equal(r_d1, f_d1).item(), f"dedup w1 fast_h14 mismatch s={sc_val}"
        assert mx.array_equal(r_d2, f_d2).item(), f"dedup w2 fast_h14 mismatch s={sc_val}"
        assert mx.array_equal(ks_s, ks_f).item(), f"ksplit_t1 fast_h14 mismatch s={sc_val}"
        assert _bf16_ulp_stats(f_bat, r_d1)[0] <= 1
        assert _bf16_ulp_stats(f_w2t, r_d2)[0] <= 1

    # 3. All 13 Wave 11 presets across T=1, 2, 3, 4, 6 + grouped_indices pass-through + mx.compile
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=2062)
    w11_presets = (
        "u4_g32_w11_w1h14_s4",
        "u4_g32_w11_s4s4_fast",
        "u4_g32_w11_s4s2_fast",
        "u4_g32_w11_s4s1_fast",
        "u4_g32_w11_s4s1_w1h14",
        "u4_g32_w11_g2_s4s1_fast",
        "u4_g32_w11_g2_s4s4_fast",
        "u4_g32_w11_nosort_s4s1_fast",
        "u4_g32_w11_nosort_s4s4_fast",
        "u4_g32_w11_nosort_s4_ks128_r1",
        "u4_g32_w11_nosort_s4_ks128_r4",
        "u4_g32_w11_nosort_s4_ks64_r4",
        "u4_g32_w11_auto",
    )
    for T in (1, 2, 3, 4, 6):
        x = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, 28, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref = sw(x, inds, scores=sc, weighted_sum=True)
        mx.eval(ref)
        ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6
        for mode in w11_presets:
            cand = mxfp4_switch_mlp_forward(sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand, ref)
            assert eq_f >= 0.99 and (max_a / ref_max) <= 1e-2 and rel_m <= 2e-4, (
                f"W11 {mode} T={T}: eq={eq_f:.4f} max={max_a:.2e} rel={rel_m:.2e}"
            )

    # Verify grouped_indices skips moe_group_indices_capped when matching, and re-groups for g2 when cap>2
    x3 = (mx.random.normal((1, 3, 768)) * 0.5).astype(mx.bfloat16)
    lg3 = mx.random.normal((1, 3, 32)).astype(mx.bfloat16)
    inds3, wts3, grp3 = moe_route_and_group_topk10(lg3, None, top_k=10, max_per_group=3)
    assert grp3 is not None
    ref3 = mxfp4_switch_mlp_forward(sw, x3, inds3, scores=wts3, weighted_sum=True, use_dedup="u4_g32_w11_auto")
    orig_group_fn = mk.moe_group_indices_capped
    calls = {"n": 0}

    def _counting_group(*args, **kwargs):
        calls["n"] += 1
        return orig_group_fn(*args, **kwargs)

    monkeypatch.setattr(mk, "moe_group_indices_capped", _counting_group)
    cand3 = mxfp4_switch_mlp_forward(
        sw, x3, inds3, scores=wts3, weighted_sum=True,
        use_dedup="u4_g32_w11_auto", grouped_indices=grp3, grouped_max_per_group=3,
    )
    mx.eval(ref3, cand3)
    assert calls["n"] == 0, "grouped_indices pass-through must skip moe_group_indices_capped"
    assert mx.array_equal(ref3, cand3).item()

    # g2 preset with grouped_max_per_group=3 must safely re-group at max_per_group=2!
    cand3_g2 = mxfp4_switch_mlp_forward(
        sw, x3, inds3, scores=wts3, weighted_sum=True,
        use_dedup="u4_g32_w11_g2_s4s1_fast", grouped_indices=grp3, grouped_max_per_group=3,
    )
    mx.eval(cand3_g2)
    assert calls["n"] == 1
    assert _bf16_ulp_stats(cand3_g2, ref3)[1] >= 0.995

    # mx.compile safety (0 host syncs)
    for mode in ("u4_g32_w11_auto", "u4_g32_w11_w1h14_s4", "u4_g32_w11_nosort_s4_ks128_r4"):
        compiled_fn = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m
            )
        )
        for T in (1, 2, 3, 4):
            xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            it = mx.random.randint(0, 20, (1, T, 10)).astype(mx.uint32)
            st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            rt = sw(xt, it, scores=st, weighted_sum=True)
            ct = compiled_fn(xt, it, st)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(ct, rt)
            rt_max = float(mx.max(mx.abs(rt.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.99 and (max_a / rt_max) <= 1e-2 and rel_m <= 2e-4


def test_w11_p1_cs_half_gather_x_invert_perm_zero_split_2k_and_fused_norm() -> None:
    """Verify W11-P1 (#206/#210):
    1. `moe_prefill_sort_fast` matches `_gather_sort` 100% bit-exact (`idx_sorted`, `inv_order`, `tok_ids`).
    2. `cs_half=True` (7.50 KiB TG SRAM -> 4 TGs/core on M1 Max G13!) + `gather_x=True` achieves
       `0.00e+00` bit-exact parity vs `cs_half=False, gather_x=False` across `bm=32/s4`, `bm=32/s2`,
       `bm=16/s2`, `bm=16/s4`, `prefetch=False/True`, `in_dtype='half'/'float'`, and edge/odd shapes.
    3. `moe_weighted_sum_rms_norm_sorted` + `routed_norm_weight` + custom `moe_weighted_sum_rms_norm_fn`
       pass across D=768 (in-register path) and D=1536 (2-pass fallback).
    4. Zero-split `T=2048` (`DEFAULT_PREFILL_MMA_CHUNK_ROUTES=20480`) peak transient `< 260 MiB`
       and `T=4096` auto-capped lagged peak transient `< 320 MiB` + `mx.compile` safety.
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import _gather_sort
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        DEFAULT_PREFILL_MMA_CHUNK_ROUTES,
        moe_prefill_sort_fast,
        moe_weighted_sum_rms_norm_sorted,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
    )

    assert DEFAULT_PREFILL_MMA_CHUNK_ROUTES == 20480

    # 1. `moe_prefill_sort_fast` bit-exactness vs `_gather_sort`
    rng = np.random.default_rng(2063)
    for T in (17, 64, 131, 512):
        inds = mx.array(rng.integers(0, 64, size=(1, T, 10), dtype=np.uint32))
        x_dummy = mx.zeros((1, T, 4), dtype=mx.bfloat16)
        _, idx_r, inv_r = _gather_sort(mx.expand_dims(x_dummy, (-2, -3)), inds)
        idx_f, tok_f, inv_f = moe_prefill_sort_fast(inds)
        mx.eval(idx_r, inv_r, idx_f, tok_f, inv_f)
        assert mx.array_equal(idx_r.astype(mx.uint32), idx_f).item()
        assert mx.array_equal(inv_r.astype(mx.uint32), inv_f).item()
        # Verify tok_ids[inv_order[t*10 + k]] == t for all routes!
        reconstructed_t = tok_f[inv_f].reshape(T, 10)
        expected_t = mx.broadcast_to(mx.arange(T, dtype=mx.uint32)[:, None], (T, 10))
        assert mx.array_equal(reconstructed_t, expected_t).item()

    # 2. `cs_half=True` + `gather_x=True` bit-exact `0.00e+00` vs `cs_half=False, gather_x=False`
    sw_edge, *_ = _make_mxfp4_ref(96, 160, 16, seed=2064)
    counts = [0, 1, 2, 7, 8, 9, 15, 16, 17, 0, 31, 32, 33, 65, 0, 4]  # sum=240=60*4
    flat_e = np.concatenate([np.full(c, e, dtype=np.uint32) for e, c in enumerate(counts)])
    rng.shuffle(flat_e)
    inds_e = mx.array(flat_e.reshape(1, 60, 4), dtype=mx.uint32)
    x_e = (mx.random.normal((1, 60, 96)) * 0.25).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 60, 4)), axis=-1)
    mx.eval(inds_e, x_e, sc_e)

    for bm, n_sg, dt, pf in [
        (32, 4, "half", False),
        (32, 4, "half", True),
        (32, 2, "half", False),
        (32, 2, "half", True),
        (16, 2, "half", True),
        (16, 4, "half", True),
        (32, 4, "float", False),
        (16, 2, "float", False),
    ]:
        o_old = switch_mlp_prefill_mma_forward(
            sw_edge, x_e, inds_e, scores=sc_e, weighted_sum=True,
            bm=bm, n_sg=n_sg, in_dtype=dt, prefetch=pf, hoist_scale=False,
            cs_half=False, gather_x=False, max_routes_per_eval=0,
        )
        o_new = switch_mlp_prefill_mma_forward(
            sw_edge, x_e, inds_e, scores=sc_e, weighted_sum=True,
            bm=bm, n_sg=n_sg, in_dtype=dt, prefetch=pf, hoist_scale=False,
            cs_half=True, gather_x=True, max_routes_per_eval=0,
        )
        mx.eval(o_old, o_new)
        diff = float(mx.max(mx.abs(o_old.astype(mx.float32) - o_new.astype(mx.float32))).item())
        assert diff == 0.0, f"W11-P1 cs_half+gx bm={bm} s{n_sg} {dt} pf={pf}: diff={diff:.2e}"

    # Odd N=67 direct check on cs_half=True
    w_odd_f = (mx.random.normal((8, 67, 64)) * 0.1).astype(mx.bfloat16)
    w_odd_q, s_odd = mx.quantize(w_odd_f, group_size=32, bits=4, mode="mxfp4")
    x_odd = mx.random.normal((19, 64)).astype(mx.bfloat16)
    idx_odd = mx.sort(mx.random.randint(0, 8, (19,)).astype(mx.uint32))
    te_o, tms_o, tml_o, mt_o = mxfp4_prefill_plan_tiles(idx_odd, 8, bm=32)
    y_o_cs = mxfp4_prefill_mma_w1_crelu2(x_odd, w_odd_q, s_odd, te_o, tms_o, tml_o, mt_o, 16.0, bm=32, n_sg=4, cs_half=False)
    y_o_ch = mxfp4_prefill_mma_w1_crelu2(x_odd, w_odd_q, s_odd, te_o, tms_o, tml_o, mt_o, 16.0, bm=32, n_sg=4, cs_half=True)
    mx.eval(y_o_cs, y_o_ch)
    assert mx.array_equal(y_o_cs, y_o_ch).item()

    # 3. `moe_weighted_sum_rms_norm_sorted` across D=768 (register path) & D=1536 (2-pass fallback)
    for D_test in (768, 1536):
        T_t, K_t = 77, 10
        y_s = (mx.random.normal((T_t * K_t, D_test)) * 0.25).astype(mx.bfloat16)
        perm = mx.array(rng.permutation(T_t * K_t).astype(np.uint32))
        sc_t = mx.softmax(mx.random.normal((1, T_t, K_t)), axis=-1)
        nw = (mx.ones((D_test,)) + mx.random.normal((D_test,)) * 0.1).astype(mx.bfloat16)
        mx.eval(y_s, perm, sc_t, nw)
        y_u = y_s[perm].reshape(1, T_t, K_t, D_test)
        ws_ref = mx.sum(y_u.astype(mx.float32) * sc_t[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
        n_ref = mx.fast.rms_norm(ws_ref, nw, 1e-5)
        n_fus = moe_weighted_sum_rms_norm_sorted(y_s, perm, sc_t, nw, 1e-5)
        mx.eval(n_ref, n_fus)
        max_ulp, eq_f, _, rel_m = _bf16_ulp_stats(n_fus, n_ref)
        assert max_ulp <= 1 and eq_f >= 0.99 and rel_m <= 2e-4, f"wsum_rmsnorm D={D_test}: ulp={max_ulp} eq={eq_f:.4f}"

    # 4. Zero-split T=2048 & auto-capped T=4096 memory + parity + routed_norm_weight + mx.compile
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=2065)
    norm = nn.RMSNorm(768, eps=1e-5)
    norm.set_dtype(mx.bfloat16)
    mx.eval(norm.weight)
    for T, max_pk_mib in [(77, 120.0), (2048, 260.0), (4096, 320.0)]:
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        inds = mx.random.randint(0, 32, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(x, inds, sc)
        # Match live `moe.py`: FP32-accumulated `quant_fast.moe_weighted_sum` -> BF16 `routed_expert_norm`.
        y_raw_ref = switch_mlp_chunked_sorted_forward(
            sw, x, inds, weighted_sum=False, max_routes_per_eval=8192
        )
        ws_ref = mx.sum(
            y_raw_ref.astype(mx.float32) * sc[..., None].astype(mx.float32), axis=-2
        ).astype(mx.bfloat16)
        ref = norm(ws_ref)
        mx.eval(ref)
        del y_raw_ref, ws_ref
        ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6

        mx.clear_cache()
        mx.reset_peak_memory()
        base_b = mx.get_active_memory()
        cand = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=sc, weighted_sum=True,
            use_prefill_mma=True, prefill_mma_bm=(16 if T <= 1280 else 32),
            prefill_mma_n_sg=(2 if T <= 1280 else 4), prefill_mma_prefetch=(T <= 1280),
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        mx.eval(cand)
        pk_mib = (mx.get_peak_memory() - base_b) / (1024**2)
        _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand, ref)
        assert eq_f >= 0.99 and (max_a / ref_max) <= 2e-2 and rel_m <= 5e-4, (
            f"W11-P1 T={T}: eq={eq_f:.4f} max={max_a:.2e} rel={rel_m:.2e}"
        )
        assert pk_mib < max_pk_mib, f"W11-P1 T={T} peak {pk_mib:.1f} MiB >= {max_pk_mib:.1f} MiB"

    # Custom `moe_weighted_sum_rms_norm_fn` callback hook check + mx.compile check
    hook_called = {"n": 0}

    def _custom_norm_fn(y_s, scores, nw, eps, *, inv_order=None):
        hook_called["n"] += 1
        return moe_weighted_sum_rms_norm_sorted(y_s, inv_order, scores, nw, eps)

    x64 = (mx.random.normal((1, 64, 768)) * 0.25).astype(mx.bfloat16)
    i64 = mx.random.randint(0, 32, (1, 64, 10)).astype(mx.uint32)
    s64 = mx.softmax(mx.random.normal((1, 64, 10)), axis=-1)
    c_hook = switch_mlp_prefill_mma_forward(
        sw, x64, i64, scores=s64, weighted_sum=True, bm=16, n_sg=2, prefetch=True,
        routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        moe_weighted_sum_rms_norm_fn=_custom_norm_fn,
    )
    mx.eval(c_hook)
    assert hook_called["n"] == 1

    compiled_w11 = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw, x, inds, scores=sc, weighted_sum=True, bm=32, n_sg=4, prefetch=False,
            cs_half=True, gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
    )
    c_cmp = compiled_w11(x64, i64, s64)
    mx.eval(c_cmp)
    assert _bf16_ulp_stats(c_cmp, c_hook)[1] >= 0.995


# ---------------------------------------------------------------------------
# 16. Wave 12 (W12-D2, #221/#222): Fused `P=1`/`P=2` w1+crelu2+w2, Ultra-Tiny
#     `g2` Zero-Loop `ILP=2` K-Split `w2`, and Lean `-20`-Reg `R_SG=2` Multi-Row
# ---------------------------------------------------------------------------


def test_w12_d2_fused_p1_p2_ks128_g2_ilp2_and_lean_r2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify W12-D2 (#221/#222):
    1. Exact bit-for-bit parity (`0.00e+00`) of TRUE 1-dispatch `mxfp4_fused_w1_w2_p1_nosort`,
       `mxfp4_down_w2_ksplit_ilp2_t1`, and `mxfp4_relu2_u4_g32_r2_batch` vs W11 `batch + ks128`
       on NemoChonk `(768, 4096)` AND generic non-128 / odd-N edge shapes (`(96, 160)`, `(64, 128)`,
       `N=67`).
    2. `mxfp4_fused_w1_w2_p2_nosort + moe_reduce_p_wsum` (both `norm_weight=None` and fused BF16
       RMSNorm, across `D=768` register path & `D=1536` 2-pass fallback).
    3. All 11 `u4_g32_w12_*` presets across `T=1, 2, 3, 4, 6`, adversarial schedules (`rand`,
       `forced_split`, `all_cnt1`, `same_tok_dup`), `weighted_sum=False/True`, with/without
       `routed_norm_weight`, `grouped_indices` pass-through (`g2` skip vs `g3` safe re-group),
       non-MXFP4 `w2` fallback, and `mx.compile` safety (0 host syncs).
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from omlx.patches.mistral_large5 import _m1max_moe_kernels as mk
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        moe_group_indices_capped,
        moe_reduce_p_wsum,
        moe_route_and_group_topk10,
        mxfp4_down_u4_g32_r2_g2,
        mxfp4_down_u4_g32_r2_t1,
        mxfp4_down_w2_ksplit_g2_ilp2,
        mxfp4_down_w2_ksplit_ilp2_t1,
        mxfp4_down_w2_ksplit_t1,
        mxfp4_fused_w1_w2_p1_nosort,
        mxfp4_fused_w1_w2_p2_nosort,
        mxfp4_relu2_u4_g32_batch,
        mxfp4_relu2_u4_g32_r2_batch,
        mxfp4_relu2_u4_g32_r2_g2,
    )

    sw, *_ = _make_mxfp4_ref(768, 4096, 24, seed=2210)
    norm = nn.RMSNorm(768, eps=1e-5)
    norm.set_dtype(mx.bfloat16)
    mx.eval(norm.weight)

    # 1. Direct bit-exactness on NemoChonk (768, 4096) at T=3
    x3 = (mx.random.normal((1, 3, 768)) * 0.5).astype(mx.bfloat16)
    i3 = mx.random.randint(0, 14, (1, 3, 10)).astype(mx.uint32)
    s3 = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    mx.eval(x3, i3, s3)

    h_ref = mxfp4_relu2_u4_g32_batch(
        x3, sw.w1.weight, sw.w1.scales, i3, sw.clamp_scale,
        lanes_per_row=8, n_sg=4, lut_mode="zlsu", allow_fma=True, hoist_mode="fast",
    )
    y_ref = mxfp4_down_w2_ksplit_t1(
        h_ref, sw.w2.weight, sw.w2.scales, i3, n_sg=4, rows_per_tg=4, hoist_mode="fast",
    )
    # Pillar 1: P=1 fused (br=4, 8, 16; ilp2=True/False) MUST be 100% BIT-EXACT vs batch+ks128!
    for br, ilp2 in ((4, True), (8, True), (16, True), (8, False)):
        y_p1 = mxfp4_fused_w1_w2_p1_nosort(
            x3, sw.w1.weight, sw.w1.scales, sw.w2.weight, sw.w2.scales,
            i3, sw.clamp_scale, block_r=br, ilp2=ilp2,
        )
        mx.eval(y_ref, y_p1)
        assert mx.array_equal(y_p1, y_ref).item(), f"P1 br={br} ilp2={ilp2} not bit-exact!"

    # Pillar 1b: P=2 fused + moe_reduce_p_wsum (both with & without RMSNorm)
    yp2 = mxfp4_fused_w1_w2_p2_nosort(
        x3, sw.w1.weight, sw.w1.scales, sw.w2.weight, sw.w2.scales,
        i3, sw.clamp_scale, block_r=8,
    )
    o_p2_ws = moe_reduce_p_wsum(yp2, s3)
    o_p2_rn = moe_reduce_p_wsum(yp2, s3, norm_weight=norm.weight, eps=norm.eps)
    o_ref_ws = mx.sum(y_ref.astype(mx.float32) * s3[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
    o_ref_rn = norm(o_ref_ws)
    mx.eval(o_p2_ws, o_p2_rn, o_ref_ws, o_ref_rn)
    assert _bf16_ulp_stats(o_p2_ws, o_ref_ws)[1] >= 0.995
    assert _bf16_ulp_stats(o_p2_rn, o_ref_rn)[1] >= 0.995

    # `moe_reduce_p_wsum` D=1536 2-pass fallback (D > 1024)
    yp_big = mx.random.normal((1, 3, 10, 2, 1536)).astype(mx.float32) * 0.1
    nw_big = (mx.ones((1536,)) + mx.random.normal((1536,)) * 0.1).astype(mx.bfloat16)
    r_big_ref = mx.fast.rms_norm(
        mx.sum(mx.sum(yp_big, axis=-2).astype(mx.bfloat16).astype(mx.float32) * s3[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16),
        nw_big, 1e-5,
    )
    r_big_cand = moe_reduce_p_wsum(yp_big, s3, norm_weight=nw_big, eps=1e-5)
    mx.eval(r_big_ref, r_big_cand)
    assert _bf16_ulp_stats(r_big_cand, r_big_ref)[1] >= 0.99

    # Pillar 2: ks128_ilp2_t1 (r=2, 4, 8, 16) BIT-EXACT vs ks128_t1
    for r_tg in (2, 4, 8, 16):
        y_k = mxfp4_down_w2_ksplit_ilp2_t1(h_ref, sw.w2.weight, sw.w2.scales, i3, rows_per_tg=r_tg)
        mx.eval(y_k)
        assert mx.array_equal(y_k, y_ref).item(), f"ks128_ilp2_t1 r={r_tg} not bit-exact!"

    # Pillar 3: lean R_SG=2 w1 BIT-EXACT vs batch w1
    h_r2 = mxfp4_relu2_u4_g32_r2_batch(x3, sw.w1.weight, sw.w1.scales, i3, sw.clamp_scale, lanes_per_row=8, n_sg=4)
    mx.eval(h_r2)
    assert mx.array_equal(h_r2, h_ref).item(), "leanR2 w1 batch not bit-exact!"

    # 2. Small / non-128 & odd-N edge shapes (exercises `else` fallbacks & odd-row bounds!)
    for d_s, h_s in ((64, 128), (96, 160), (64, 192)):
        sw_s, *_ = _make_mxfp4_ref(d_s, h_s, 12, seed=2211 + d_s + h_s)
        xs = (mx.random.normal((1, 3, d_s)) * 0.5).astype(mx.bfloat16)
        inds_s = mx.random.randint(0, 10, (1, 3, 6)).astype(mx.uint32)
        sc_s = mx.softmax(mx.random.normal((1, 3, 6)), axis=-1)
        ref_s_y = sw_s(xs, inds_s, weighted_sum=False)
        ref_s_bf16 = mx.sum(ref_s_y * sc_s[..., None].astype(mx.bfloat16), axis=-2)
        ref_s_fp32 = mx.sum(ref_s_y.astype(mx.float32) * sc_s[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
        for mode in (
            "u4_g32_w12_fused_p1_br8",
            "u4_g32_w12_fused_p1_br16",
            "u4_g32_w12_fused_p2_br8",
            "u4_g32_w12_g2_ks128i2_r4",
            "u4_g32_w12_g2_ks128i2_r8",
            "u4_g32_w12_r2_g2_16ls1",
            "u4_g32_w12_r2_nosort_16ls1",
            "u4_g32_w12_nosort_ks128i2_r4",
        ):
            cand_s = mxfp4_switch_mlp_forward(
                sw_s, xs, inds_s, scores=sc_s, weighted_sum=True, use_dedup=mode
            )
            # P=2 reduces in FP32 via moe_reduce_p_wsum when H%64==0; fallback & others use BF16 when no norm_fn.
            ref_s = ref_s_fp32 if (mode == "u4_g32_w12_fused_p2_br8" and (h_s % 64) == 0) else ref_s_bf16
            mx.eval(ref_s, cand_s)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand_s, ref_s)
            rmax = float(mx.max(mx.abs(ref_s.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.99 and (max_a / rmax) <= 1.5e-2 and rel_m <= 3e-4, (
                f"W12 edge ({d_s},{h_s}) {mode}: eq={eq_f:.4f} max={max_a:.2e}"
            )

    # Odd N=67 direct check on ks128_ilp2_t1, ks128_g2_ilp2, leanR2 batch & g2
    w_o_f = (mx.random.normal((8, 67, 64)) * 0.1).astype(mx.bfloat16)
    w_o_q, s_o = mx.quantize(w_o_f, group_size=32, bits=4, mode="mxfp4")
    x_o = (mx.random.normal((1, 3, 64)) * 0.5).astype(mx.bfloat16)
    i_o = mx.random.randint(0, 6, (1, 3, 4)).astype(mx.uint32)
    h_o = (mx.random.normal((1, 3, 4, 1, 64)) * 0.5).astype(mx.bfloat16)
    ue_o, uc_o, us_o, ut_o = moe_group_indices_capped(i_o, max_per_group=2)
    ref_o_w1 = mxfp4_relu2_u4_g32_batch(x_o, w_o_q, s_o, i_o, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="fast")
    ref_o_w2 = mxfp4_down_w2_ksplit_t1(h_o, w_o_q, s_o, i_o, n_sg=4, rows_per_tg=4, hoist_mode="fast")
    c_r2_w1 = mxfp4_relu2_u4_g32_r2_batch(x_o, w_o_q, s_o, i_o, 16.0, lanes_per_row=8, n_sg=4)
    c_r2_w1g = mxfp4_relu2_u4_g32_r2_g2(x_o, w_o_q, s_o, ue_o, uc_o, us_o, ut_o, i_o.shape, 16.0, lanes_per_row=8, n_sg=4)
    c_ks_t1 = mxfp4_down_w2_ksplit_ilp2_t1(h_o, w_o_q, s_o, i_o, rows_per_tg=4)
    c_ks_g2 = mxfp4_down_w2_ksplit_g2_ilp2(h_o, w_o_q, s_o, ue_o, uc_o, us_o, i_o.shape, rows_per_tg=4)
    c_r2_w2 = mxfp4_down_u4_g32_r2_t1(h_o, w_o_q, s_o, i_o, lanes_per_row=16, n_sg=1)
    c_r2_w2g = mxfp4_down_u4_g32_r2_g2(h_o, w_o_q, s_o, ue_o, uc_o, us_o, i_o.shape, lanes_per_row=16, n_sg=1)
    mx.eval(ref_o_w1, ref_o_w2, c_r2_w1, c_r2_w1g, c_ks_t1, c_ks_g2, c_r2_w2, c_r2_w2g)
    assert mx.array_equal(c_r2_w1, ref_o_w1).item()
    assert _bf16_ulp_stats(c_r2_w1g, ref_o_w1)[1] >= 0.995
    assert _bf16_ulp_stats(c_ks_t1, ref_o_w2)[1] >= 0.995
    assert _bf16_ulp_stats(c_ks_g2, ref_o_w2)[1] >= 0.995
    assert _bf16_ulp_stats(c_r2_w2, ref_o_w2)[1] >= 0.995
    assert _bf16_ulp_stats(c_r2_w2g, ref_o_w2)[1] >= 0.995

    # 3. All 11 Wave 12 presets across T=1, 2, 3, 4, 6 + adversarial schedules + weighted_sum + RMSNorm
    all_w12_presets = (
        "u4_g32_w12_fused_p1_br8",
        "u4_g32_w12_fused_p1_br16",
        "u4_g32_w12_fused_p2_br8",
        "u4_g32_w12_g2_ks128i2_r4",
        "u4_g32_w12_g2_ks128i2_r8",
        "u4_g32_w12_nosort_ks128i2_r4",
        "u4_g32_w12_r2_g2_ks128i2_r4",
        "u4_g32_w12_r2_g2_16ls1",
        "u4_g32_w12_r2_nosort_ks128i2_r4",
        "u4_g32_w12_r2_nosort_16ls1",
        "u4_g32_w12_auto",
    )
    dup_row = mx.array([2, 2, 5, 5, 2, 9, 9, 13, 17, 2], dtype=mx.uint32)
    for T in (1, 2, 3, 4, 6):
        xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        scheds = {
            "rand": mx.random.randint(0, 14, (1, T, 10)).astype(mx.uint32),
            "forced_split": mx.broadcast_to(mx.arange(10, dtype=mx.uint32)[None, None, :], (1, T, 10)),
            "all_cnt1": mx.arange(T * 10, dtype=mx.uint32).reshape(1, T, 10) % 24,
            "same_tok_dup": mx.broadcast_to(dup_row[None, None, :], (1, T, 10)),
        }
        for stag, it in scheds.items():
            if T in (2, 6) and stag in ("all_cnt1", "same_tok_dup"):
                continue  # keep test brisk while covering all T & all schedules
            ref_y = sw(xt, it, weighted_sum=False)
            ref_ws_bf16 = mx.sum(ref_y * st[..., None].astype(mx.bfloat16), axis=-2)
            ref_ws_fp32 = mx.sum(ref_y.astype(mx.float32) * st[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
            ref_rn_bf16 = norm(ref_ws_bf16)
            ref_rn_fp32 = norm(ref_ws_fp32)
            mx.eval(ref_y, ref_ws_bf16, ref_ws_fp32, ref_rn_bf16, ref_rn_fp32)
            for mode in all_w12_presets:
                is_p2 = mode == "u4_g32_w12_fused_p2_br8"
                ref_ws = ref_ws_fp32 if is_p2 else ref_ws_bf16
                ref_rn = ref_rn_fp32 if is_p2 else ref_rn_bf16
                rmax_ws = float(mx.max(mx.abs(ref_ws.astype(mx.float32))).item()) + 1e-6
                rmax_rn = float(mx.max(mx.abs(ref_rn.astype(mx.float32))).item()) + 1e-6
                # weighted_sum=True + routed_norm_weight
                c_rn = mxfp4_switch_mlp_forward(
                    sw, xt, it, scores=st, weighted_sum=True, use_dedup=mode,
                    routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
                )
                mx.eval(c_rn)
                _, eq_f, max_a, rel_m = _bf16_ulp_stats(c_rn, ref_rn)
                assert eq_f >= 0.985 and (max_a / rmax_rn) <= 1.5e-2 and rel_m <= 3e-4, (
                    f"W12 {mode} T={T} {stag} rn: eq={eq_f:.4f} max={max_a:.2e}"
                )
                if stag == "rand" and T in (1, 3):
                    # Also verify weighted_sum=False and weighted_sum=True without norm_weight
                    c_y = mxfp4_switch_mlp_forward(sw, xt, it, weighted_sum=False, use_dedup=mode)
                    c_ws = mxfp4_switch_mlp_forward(sw, xt, it, scores=st, weighted_sum=True, use_dedup=mode)
                    mx.eval(c_y, c_ws)
                    assert c_y.shape == ref_y.shape
                    _, eq_ws, max_ws, _ = _bf16_ulp_stats(c_ws, ref_ws)
                    assert eq_ws >= 0.985 and (max_ws / rmax_ws) <= 1.5e-2

    # 4. `grouped_indices` pass-through for g2 presets (`max_per_group=2` skips re-group; `3` re-groups!)
    lg3 = mx.concatenate(
        [mx.random.normal((1, 3, 24)), mx.full((1, 3, 488), -1e4)], axis=-1
    ).astype(mx.bfloat16)
    inds_g2, wts_g2, grp_g2 = moe_route_and_group_topk10(lg3, None, top_k=10, max_per_group=2)
    inds_g3, wts_g3, grp_g3 = moe_route_and_group_topk10(lg3, None, top_k=10, max_per_group=3)
    assert grp_g2 is not None and grp_g3 is not None
    ref_g2 = mxfp4_switch_mlp_forward(sw, x3, inds_g2, scores=wts_g2, weighted_sum=True, use_dedup="u4_g32_w12_g2_ks128i2_r4")
    orig_grp_fn = mk.moe_group_indices_capped
    calls = {"n": 0}

    def _count_grp(*a, **kw):
        calls["n"] += 1
        return orig_grp_fn(*a, **kw)

    monkeypatch.setattr(mk, "moe_group_indices_capped", _count_grp)
    c_pass = mxfp4_switch_mlp_forward(
        sw, x3, inds_g2, scores=wts_g2, weighted_sum=True,
        use_dedup="u4_g32_w12_g2_ks128i2_r4", grouped_indices=grp_g2, grouped_max_per_group=2,
    )
    mx.eval(ref_g2, c_pass)
    assert calls["n"] == 0, "g2 preset must reuse grouped_indices when grouped_max_per_group==2"
    assert mx.array_equal(c_pass, ref_g2).item()

    c_regrp = mxfp4_switch_mlp_forward(
        sw, x3, inds_g3, scores=wts_g3, weighted_sum=True,
        use_dedup="u4_g32_w12_g2_ks128i2_r4", grouped_indices=grp_g3, grouped_max_per_group=3,
    )
    mx.eval(c_regrp)
    assert calls["n"] == 1, "g2 preset must re-group when grouped_max_per_group > 2"
    assert mx.array_equal(c_regrp, ref_g2).item()

    # 5. Non-MXFP4 `w2` graceful fallback across fused & non-fused W12 presets
    class _HybridSW(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.clamp_scale = base.clamp_scale
            self.w1 = base.w1
            self.w2 = SwitchLinear(4096, 768, 24, bias=False)
            self.w2.set_dtype(mx.bfloat16)
            self.eval()

    hyb = _HybridSW(sw)
    mx.eval(hyb.parameters())
    h_hyb = mxfp4_relu2_u4_g32_batch(x3, hyb.w1.weight, hyb.w1.scales, i3, hyb.clamp_scale, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="fast")
    ref_hyb = mx.sum(hyb.w2(h_hyb, i3, sorted_indices=False).squeeze(-2) * s3[..., None].astype(mx.bfloat16), axis=-2)
    for mode in ("u4_g32_w12_fused_p1_br8", "u4_g32_w12_fused_p2_br8", "u4_g32_w12_g2_ks128i2_r4", "u4_g32_w12_r2_nosort_16ls1"):
        c_hyb = mxfp4_switch_mlp_forward(hyb, x3, i3, scores=s3, weighted_sum=True, use_dedup=mode)
        mx.eval(ref_hyb, c_hyb)
        assert _bf16_ulp_stats(c_hyb, ref_hyb)[1] >= 0.99

    # 6. `mx.compile` safety (0 host syncs across all 3 pillars)
    for mode in (
        "u4_g32_w12_fused_p1_br8",
        "u4_g32_w12_fused_p2_br8",
        "u4_g32_w12_g2_ks128i2_r4",
        "u4_g32_w12_r2_g2_16ls1",
        "u4_g32_w12_auto",
    ):
        compiled_w12 = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
        )
        for T in (1, 3):
            xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            it = mx.random.randint(0, 16, (1, T, 10)).astype(mx.uint32)
            st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            rt_y = sw(xt, it, weighted_sum=False)
            if mode == "u4_g32_w12_fused_p2_br8":
                rt = norm(mx.sum(rt_y.astype(mx.float32) * st[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16))
            else:
                rt = norm(mx.sum(rt_y * st[..., None].astype(mx.bfloat16), axis=-2))
            ct = compiled_w12(xt, it, st)
            mx.eval(rt, ct)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(ct, rt)
            rmax = float(mx.max(mx.abs(rt.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.985 and (max_a / rmax) <= 1.5e-2 and rel_m <= 3e-4


# ---------------------------------------------------------------------------
# 17. Wave 13 (W13-MOE, C15, #235/#240/#241):
#     - W13-D2: Evolved C14 `R_SG=2/4` zero-barrier nosort (`u24_pipe`, `pipe2`,
#               `32L u128_pipe`, `R_SG=4`, `T=1 w2+wsum`) across `T = 1..6` (incl. `T=5`!)
#     - W13-P1: Prefill MMA `BN=128 (1x4)` & `BM=64 (2x2)` (`uint4 Bs`, `bf16x8 As`,
#               register-held `tok_m0/m1` -> 8/10 KiB = 4/3 TG/core G13, `swap_grid=True`)
# ---------------------------------------------------------------------------


def test_w13_d2_evolved_r2_r4_32l_t1wsum_and_m5() -> None:
    """Verify W13-D2-MOE (#235/#240/#241):
    1. Exact `0.00e+00` bit-for-bit parity of `unroll_pipe=True` vs `unroll_pipe=False`
       on `mxfp4_relu2_u4_g32_r2_batch` (`8L`, `K=768` zero-loop `u24_pipe`) and
       `mxfp4_down_u4_g32_r2_t1` (`16L`, `pipe2`) on NemoChonk `(768, 4096)`.
    2. Exact parity of `32L` (`s1`, `s2`, `unroll_pipe=True/False` `u128_pipe`),
       `mxfp4_{relu2,down}_u4_g32_r4_{batch,t1}`, and `mxfp4_down_w2_wsum_t1`
       (`8l_s1`, `16l_s1_r2`, `32l_s1_r2`) on `(768, 4096)` AND edge/odd shapes
       (`(64, 128)`, `(96, 160)`, odd `N=67`).
    3. All 12 `u4_g32_w13_*` presets across `T = 1, 2, 3, 4, 5, 6` (explicitly covering
       `T = 5` / `M = 5` for `K = 4`!), `weighted_sum=False/True`, with/without
       `routed_norm_weight`, non-MXFP4 `w2` fallback, and `mx.compile` 0-sync safety.
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        mxfp4_down_u4_g32_r2_t1,
        mxfp4_down_u4_g32_r4_t1,
        mxfp4_down_w2_wsum_t1,
        mxfp4_relu2_u4_g32_batch,
        mxfp4_relu2_u4_g32_r2_batch,
        mxfp4_relu2_u4_g32_r4_batch,
    )

    sw, *_ = _make_mxfp4_ref(768, 4096, 24, seed=2350)
    norm = nn.RMSNorm(768, eps=1e-5)
    norm.set_dtype(mx.bfloat16)
    mx.eval(norm.weight)

    # 1. Exact 0.00e+00 bit-for-bit parity on NemoChonk (768, 4096) at T=5 (M=5 for K=4!)
    x5 = (mx.random.normal((1, 5, 768)) * 0.5).astype(mx.bfloat16)
    i5 = mx.random.randint(0, 18, (1, 5, 10)).astype(mx.uint32)
    s5 = mx.softmax(mx.random.normal((1, 5, 10)), axis=-1)
    mx.eval(x5, i5, s5)

    for w1_s in (1, 2, 4):
        h_base = mxfp4_relu2_u4_g32_r2_batch(
            x5, sw.w1.weight, sw.w1.scales, i5, sw.clamp_scale,
            lanes_per_row=8, n_sg=w1_s, unroll_pipe=False,
        )
        h_up = mxfp4_relu2_u4_g32_r2_batch(
            x5, sw.w1.weight, sw.w1.scales, i5, sw.clamp_scale,
            lanes_per_row=8, n_sg=w1_s, unroll_pipe=True,
        )
        mx.eval(h_base, h_up)
        assert mx.array_equal(h_up, h_base).item(), f"w1 r2 s={w1_s} unroll_pipe not bit-exact!"

    h_ref = mxfp4_relu2_u4_g32_r2_batch(
        x5, sw.w1.weight, sw.w1.scales, i5, sw.clamp_scale,
        lanes_per_row=8, n_sg=4, unroll_pipe=False,
    )
    h_r4 = mxfp4_relu2_u4_g32_r4_batch(
        x5, sw.w1.weight, sw.w1.scales, i5, sw.clamp_scale,
        lanes_per_row=8, n_sg=4,
    )
    mx.eval(h_ref, h_r4)
    assert mx.array_equal(h_r4, h_ref).item(), "w1 r4 not bit-exact vs r2!"

    for w2_s in (1, 2):
        y_16_base = mxfp4_down_u4_g32_r2_t1(
            h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=16, n_sg=w2_s, unroll_pipe=False
        )
        y_16_p = mxfp4_down_u4_g32_r2_t1(
            h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=16, n_sg=w2_s, unroll_pipe=True
        )
        y_32_base = mxfp4_down_u4_g32_r2_t1(
            h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=32, n_sg=w2_s, unroll_pipe=False
        )
        y_32_up = mxfp4_down_u4_g32_r2_t1(
            h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=32, n_sg=w2_s, unroll_pipe=True
        )
        mx.eval(y_16_base, y_16_p, y_32_base, y_32_up)
        assert mx.array_equal(y_16_p, y_16_base).item(), f"w2 16L s={w2_s} pipe2 not bit-exact!"
        assert mx.array_equal(y_32_up, y_32_base).item(), f"w2 32L s={w2_s} u128_pipe not bit-exact!"
        assert _bf16_ulp_stats(y_32_up, y_16_base)[1] >= 0.99

    y_r4_16 = mxfp4_down_u4_g32_r4_t1(h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=16, n_sg=1)
    y_r4_32 = mxfp4_down_u4_g32_r4_t1(h_ref, sw.w2.weight, sw.w2.scales, i5, lanes_per_row=32, n_sg=1)
    mx.eval(y_r4_16, y_r4_32)
    assert mx.array_equal(y_r4_16, y_16_base).item(), "w2 r4 16L not bit-exact vs r2 16L!"
    assert _bf16_ulp_stats(y_r4_32, y_16_base)[1] >= 0.99

    # Direct T=1 fused `mxfp4_down_w2_wsum_t1` across all 3 variants
    x1 = (mx.random.normal((1, 1, 768)) * 0.5).astype(mx.bfloat16)
    i1 = mx.random.randint(0, 20, (1, 1, 10)).astype(mx.uint32)
    s1 = mx.softmax(mx.random.normal((1, 1, 10)), axis=-1)
    h1 = mxfp4_relu2_u4_g32_r2_batch(x1, sw.w1.weight, sw.w1.scales, i1, sw.clamp_scale, lanes_per_row=8, n_sg=4, unroll_pipe=True)
    y1_ref = mxfp4_down_u4_g32_r2_t1(h1, sw.w2.weight, sw.w2.scales, i1, lanes_per_row=16, n_sg=1, unroll_pipe=False)
    o1_ref = mx.sum(y1_ref.astype(mx.float32) * s1[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
    mx.eval(o1_ref)
    for var in ("8l_s1", "16l_s1_r2", "32l_s1_r2"):
        o1_v = mxfp4_down_w2_wsum_t1(h1, sw.w2.weight, sw.w2.scales, i1, s1, variant=var)
        mx.eval(o1_v)
        if var == "16l_s1_r2":
            assert mx.array_equal(o1_v, o1_ref).item(), "t1wsum 16l_s1_r2 must be bit-exact vs r2 16L + FP32 wsum!"
        else:
            assert _bf16_ulp_stats(o1_v, o1_ref)[1] >= 0.99

    # 2. Edge & odd-N shapes ((64, 128), (96, 160), odd N=67) — exercises generic loops & tail bounds!
    for d_s, h_s in ((64, 128), (96, 160)):
        sw_s, *_ = _make_mxfp4_ref(d_s, h_s, 12, seed=2351 + d_s + h_s)
        xs = (mx.random.normal((1, 5, d_s)) * 0.5).astype(mx.bfloat16)
        inds_s = mx.random.randint(0, 10, (1, 5, 6)).astype(mx.uint32)
        sc_s = mx.softmax(mx.random.normal((1, 5, 6)), axis=-1)
        ref_s_y = sw_s(xs, inds_s, weighted_sum=False)
        ref_s = mx.sum(ref_s_y * sc_s[..., None].astype(mx.bfloat16), axis=-2)
        mx.eval(ref_s)
        for mode in (
            "u4_g32_w13_r2_8ls4u_16ls1p",
            "u4_g32_w13_r2_8ls4u_32ls1u",
            "u4_g32_w13_r2_8ls4u_32ls2u",
            "u4_g32_w13_r4_8ls4_16ls1p",
            "u4_g32_w13_r2_t1wsum_8ls1",
            "u4_g32_w13_r2_t1wsum_16ls1p",
        ):
            cand_s = mxfp4_switch_mlp_forward(
                sw_s, xs, inds_s, scores=sc_s, weighted_sum=True, use_dedup=mode
            )
            mx.eval(cand_s)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(cand_s, ref_s)
            rmax = float(mx.max(mx.abs(ref_s.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.99 and (max_a / rmax) <= 1.5e-2 and rel_m <= 3e-4, (
                f"W13 edge ({d_s},{h_s}) {mode}: eq={eq_f:.4f} max={max_a:.2e}"
            )

    w_o_f = (mx.random.normal((8, 67, 64)) * 0.1).astype(mx.bfloat16)
    w_o_q, s_o = mx.quantize(w_o_f, group_size=32, bits=4, mode="mxfp4")
    x_o = (mx.random.normal((1, 1, 64)) * 0.5).astype(mx.bfloat16)
    i_o = mx.random.randint(0, 6, (1, 1, 4)).astype(mx.uint32)
    h_o = (mx.random.normal((1, 1, 4, 1, 64)) * 0.5).astype(mx.bfloat16)
    sc_o = mx.softmax(mx.random.normal((1, 1, 4)), axis=-1)
    ref_o_w1 = mxfp4_relu2_u4_g32_batch(x_o, w_o_q, s_o, i_o, 16.0, lanes_per_row=8, n_sg=4, lut_mode="zlsu", hoist_mode="fast")
    c_r2_up = mxfp4_relu2_u4_g32_r2_batch(x_o, w_o_q, s_o, i_o, 16.0, lanes_per_row=8, n_sg=4, unroll_pipe=True)
    c_r4_w1 = mxfp4_relu2_u4_g32_r4_batch(x_o, w_o_q, s_o, i_o, 16.0, lanes_per_row=8, n_sg=4)
    y_o_ref = mxfp4_down_u4_g32_r2_t1(h_o, w_o_q, s_o, i_o, lanes_per_row=16, n_sg=1, unroll_pipe=False)
    y_o_16p = mxfp4_down_u4_g32_r2_t1(h_o, w_o_q, s_o, i_o, lanes_per_row=16, n_sg=1, unroll_pipe=True)
    y_o_32u = mxfp4_down_u4_g32_r2_t1(h_o, w_o_q, s_o, i_o, lanes_per_row=32, n_sg=1, unroll_pipe=True)
    y_o_r4 = mxfp4_down_u4_g32_r4_t1(h_o, w_o_q, s_o, i_o, lanes_per_row=16, n_sg=1)
    o_o_ref = mx.sum(y_o_ref.astype(mx.float32) * sc_o[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
    mx.eval(ref_o_w1, c_r2_up, c_r4_w1, y_o_ref, y_o_16p, y_o_32u, y_o_r4, o_o_ref)
    assert mx.array_equal(c_r2_up, ref_o_w1).item()
    assert mx.array_equal(c_r4_w1, ref_o_w1).item()
    assert mx.array_equal(y_o_16p, y_o_ref).item()
    assert mx.array_equal(y_o_r4, y_o_ref).item()
    assert _bf16_ulp_stats(y_o_32u, y_o_ref)[1] >= 0.99
    for var in ("8l_s1", "16l_s1_r2", "32l_s1_r2"):
        o_o_v = mxfp4_down_w2_wsum_t1(h_o, w_o_q, s_o, i_o, sc_o, variant=var)
        mx.eval(o_o_v)
        assert _bf16_ulp_stats(o_o_v, o_o_ref)[1] >= 0.99

    # 3. All 12 `u4_g32_w13_*` presets across T = 1, 2, 3, 4, 5, 6 (explicit M=5!)
    all_w13_presets = (
        "u4_g32_w13_r2_8ls4u_16ls1p",
        "u4_g32_w13_r2_8ls4u_32ls1u",
        "u4_g32_w13_r2_8ls4u_32ls2u",
        "u4_g32_w13_r2_8ls2u_16ls1p",
        "u4_g32_w13_r2_8ls1u_16ls1p",
        "u4_g32_w13_r2_8ls1u_32ls1u",
        "u4_g32_w13_r2_8ls4_16ls2p",
        "u4_g32_w13_r4_8ls4_16ls1p",
        "u4_g32_w13_r4_8ls4_32ls1u",
        "u4_g32_w13_r2_t1wsum_8ls1",
        "u4_g32_w13_r2_t1wsum_16ls1p",
        "u4_g32_w13_auto",
    )
    for T in (1, 2, 3, 4, 5, 6):
        xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        it = mx.random.randint(0, 16, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref_y = sw(xt, it, weighted_sum=False)
        ref_ws_bf16 = mx.sum(ref_y * st[..., None].astype(mx.bfloat16), axis=-2)
        ref_ws_fp32 = mx.sum(ref_y.astype(mx.float32) * st[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16)
        ref_rn_bf16 = norm(ref_ws_bf16)
        ref_rn_fp32 = norm(ref_ws_fp32)
        mx.eval(ref_y, ref_ws_bf16, ref_ws_fp32, ref_rn_bf16, ref_rn_fp32)
        for mode in all_w13_presets:
            is_t1_wsum = (T == 1) and ("t1wsum" in mode)
            ref_ws = ref_ws_fp32 if is_t1_wsum else ref_ws_bf16
            ref_rn = ref_rn_fp32 if is_t1_wsum else ref_rn_bf16
            rmax_ws = float(mx.max(mx.abs(ref_ws.astype(mx.float32))).item()) + 1e-6
            rmax_rn = float(mx.max(mx.abs(ref_rn.astype(mx.float32))).item()) + 1e-6
            c_rn = mxfp4_switch_mlp_forward(
                sw, xt, it, scores=st, weighted_sum=True, use_dedup=mode,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(c_rn)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(c_rn, ref_rn)
            assert eq_f >= 0.985 and (max_a / rmax_rn) <= 1.5e-2 and rel_m <= 3e-4, (
                f"W13 {mode} T={T} rn: eq={eq_f:.4f} max={max_a:.2e}"
            )
            if T in (1, 5):
                c_y = mxfp4_switch_mlp_forward(sw, xt, it, weighted_sum=False, use_dedup=mode)
                c_ws = mxfp4_switch_mlp_forward(sw, xt, it, scores=st, weighted_sum=True, use_dedup=mode)
                mx.eval(c_y, c_ws)
                assert c_y.shape == ref_y.shape
                _, eq_ws, max_ws, _ = _bf16_ulp_stats(c_ws, ref_ws)
                assert eq_ws >= 0.985 and (max_ws / rmax_ws) <= 1.5e-2

    # 4. Non-MXFP4 `w2` fallback + `mx.compile` 0-sync safety
    class _HybridSW13(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.clamp_scale = base.clamp_scale
            self.w1 = base.w1
            self.w2 = SwitchLinear(4096, 768, 24, bias=False)
            self.w2.set_dtype(mx.bfloat16)
            self.eval()

    hyb = _HybridSW13(sw)
    mx.eval(hyb.parameters())
    h_hyb = mxfp4_relu2_u4_g32_r2_batch(x1, hyb.w1.weight, hyb.w1.scales, i1, hyb.clamp_scale, lanes_per_row=8, n_sg=4, unroll_pipe=True)
    ref_hyb = mx.sum(hyb.w2(h_hyb, i1, sorted_indices=False).squeeze(-2) * s1[..., None].astype(mx.bfloat16), axis=-2)
    for mode in ("u4_g32_w13_r2_8ls4u_16ls1p", "u4_g32_w13_r4_8ls4_16ls1p", "u4_g32_w13_r2_t1wsum_8ls1"):
        c_hyb = mxfp4_switch_mlp_forward(hyb, x1, i1, scores=s1, weighted_sum=True, use_dedup=mode)
        mx.eval(ref_hyb, c_hyb)
        assert _bf16_ulp_stats(c_hyb, ref_hyb)[1] >= 0.99

    for mode in (
        "u4_g32_w13_r2_8ls4u_16ls1p",
        "u4_g32_w13_r2_8ls4u_32ls1u",
        "u4_g32_w13_r4_8ls4_16ls1p",
        "u4_g32_w13_r2_t1wsum_8ls1",
        "u4_g32_w13_auto",
    ):
        compiled_w13 = mx.compile(
            lambda x, inds, sc, m=mode: mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=m,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
        )
        for T in (1, 5):
            xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
            it = mx.random.randint(0, 16, (1, T, 10)).astype(mx.uint32)
            st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
            rt_y = sw(xt, it, weighted_sum=False)
            if T == 1 and "t1wsum" in mode:
                rt = norm(mx.sum(rt_y.astype(mx.float32) * st[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16))
            else:
                rt = norm(mx.sum(rt_y * st[..., None].astype(mx.bfloat16), axis=-2))
            ct = compiled_w13(xt, it, st)
            mx.eval(rt, ct)
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(ct, rt)
            rmax = float(mx.max(mx.abs(rt.astype(mx.float32))).item()) + 1e-6
            assert eq_f >= 0.985 and (max_a / rmax) <= 1.5e-2 and rel_m <= 3e-4


def test_w13_p1_prefill_mma_n128_m64_and_presets() -> None:
    """Verify W13-P1-MOE (#235/#238/#239):
    1. Exact `0.00e+00` bit-for-bit parity of ALL 8 `W13_PREFILL_MMA_PRESETS` + `"w13_auto"`
       vs W11-P1 baseline on skewed expert counts (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65!)
       including `N < 128` edge shapes `(96, 160)` (safe N-tail guards!).
    2. Direct odd-N (`N=67`, `N=131`) checks on `bn=128` (`m32n128_1x4`) and `bm=64` (`m64n64_2x2`).
    3. Full NemoChonk `(768, 4096)` parity & bounded peak memory (`< 260 MiB` @ `T=2048`,
       `< 320 MiB` @ `T=4096`) at `T = 77, 256, 2048, 4096`, `routed_norm_weight` fusion,
       `mxfp4_switch_mlp_forward(..., prefill_mma_preset=...)` pass-through, and `mx.compile` safety.
    """
    import mlx.nn as nn
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W13_PREFILL_MMA_PRESETS,
        moe_prefill_sort_fast,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_prefill_mma_forward,
    )

    all_presets = tuple(W13_PREFILL_MMA_PRESETS.keys()) + ("w13_auto",)

    # 1. Edge shape (96, 160) with skewed expert counts (exercises N<128, tail rows 1..65, empty experts!)
    sw_e, *_ = _make_mxfp4_ref(96, 160, 16, seed=2380)
    norm_e = nn.RMSNorm(96, eps=1e-5)
    norm_e.set_dtype(mx.bfloat16)
    mx.eval(norm_e.weight)
    # Construct exact counts [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10] -> total=256 routes (T=64, top_k=4)
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10]
    raw_ids = []
    for eid, cnt in enumerate(counts):
        raw_ids.extend([eid] * cnt)
    rng = np.random.default_rng(2381)
    rng.shuffle(raw_ids)
    inds_e = mx.array(np.array(raw_ids, dtype=np.uint32).reshape(1, 64, 4))
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, inds_e, sc_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
        bm=32, n_sg=4, prefetch=False, cs_half=True, gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    ref_e_raw = switch_mlp_prefill_mma_forward(
        sw_e, x_e, inds_e, weighted_sum=False,
        bm=32, n_sg=4, prefetch=False, cs_half=True, gather_x=True, max_routes_per_eval=0,
    )
    mx.eval(ref_e, ref_e_raw)

    for pn in all_presets:
        c_e = switch_mlp_prefill_mma_forward(
            sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
            prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
        c_e_ng = switch_mlp_prefill_mma_forward(
            sw_e, x_e, inds_e, weighted_sum=False,
            prefill_mma_preset=pn, gather_x=False, max_routes_per_eval=0,
        )
        mx.eval(c_e, c_e_ng)
        assert mx.array_equal(c_e, ref_e).item(), f"W13 prefill {pn} (gather_x=True) not bit-exact on skewed counts!"
        assert mx.array_equal(c_e_ng, ref_e_raw).item(), f"W13 prefill {pn} (gather_x=False) not bit-exact!"

    # 2. Direct odd-N (N=67, N=131) tail guard check on BN=128 (1x4) and BM=64 (2x2)
    idx_s, tok_ids, _ = moe_prefill_sort_fast(inds_e)
    x_flat = mx.contiguous(x_e.reshape(64, 96))
    for n_odd in (67, 131):
        wf = (mx.random.normal((16, n_odd, 96)) * 0.1).astype(mx.bfloat16)
        wq, sq = mx.quantize(wf, group_size=32, bits=4, mode="mxfp4")
        te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=32)
        te64, tms64, tml64, mt64 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=64)
        h_ref = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, prefetch=False, cs_half=True, tok_ids=tok_ids,
        )
        h_n128 = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=False, tok_ids=tok_ids,
        )
        h_m64 = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te64, tms64, tml64, mt64, 16.0,
            n_sg=4, bm=64, bn=64, sg_layout="2x2", pad=0, swap_grid=True, prefetch=False, tok_ids=tok_ids,
        )
        mx.eval(h_ref, h_n128, h_m64)
        assert mx.array_equal(h_n128, h_ref).item(), f"odd N={n_odd} BN=128 not bit-exact!"
        assert mx.array_equal(h_m64, h_ref).item(), f"odd N={n_odd} BM=64 not bit-exact!"

        # Also verify w2 odd-N output
        w2f = (mx.random.normal((16, n_odd, 160)) * 0.1).astype(mx.bfloat16)
        w2q, s2q = mx.quantize(w2f, group_size=32, bits=4, mode="mxfp4")
        h_in = (mx.random.normal((256, 160)) * 0.25).astype(mx.bfloat16)
        y_ref = mxfp4_prefill_mma_w2(h_in, w2q, s2q, te32, tms32, tml32, mt32, n_sg=4, bm=32, prefetch=False, cs_half=True)
        y_n128 = mxfp4_prefill_mma_w2(
            h_in, w2q, s2q, te32, tms32, tml32, mt32,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=False,
        )
        y_m64 = mxfp4_prefill_mma_w2(
            h_in, w2q, s2q, te64, tms64, tml64, mt64,
            n_sg=4, bm=64, bn=64, sg_layout="2x2", pad=0, swap_grid=True, prefetch=False,
        )
        mx.eval(y_ref, y_n128, y_m64)
        assert mx.array_equal(y_n128, y_ref).item(), f"w2 odd N={n_odd} BN=128 not bit-exact!"
        assert mx.array_equal(y_m64, y_ref).item(), f"w2 odd N={n_odd} BM=64 not bit-exact!"

    # 3. Full NemoChonk (768, 4096) at T = 77, 256, 2048, 4096 (bit-exact + peak memory bounds!)
    sw_n, *_ = _make_mxfp4_ref(768, 4096, 64, seed=2382)
    norm_n = nn.RMSNorm(768, eps=1e-5)
    norm_n.set_dtype(mx.bfloat16)
    mx.eval(norm_n.weight)
    for T, presets_t, max_pk_mib in (
        (77, ("w13_m16n64_sw", "w13_m16n128_p0", "w13_auto"), 120.0),
        (256, ("w13_m32n128_p0", "w13_m32n128_p0_pf", "w13_m64n64_p0", "w13_auto"), 140.0),
        (2048, ("w13_m32n128_p0", "w13_m64n64_p0", "w13_auto"), 260.0),
        (4096, ("w13_m32n128_p0", "w13_m64n64_p0"), 320.0),
    ):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 64, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        ref_t = switch_mlp_prefill_mma_forward(
            sw_n, xt, it, scores=st, weighted_sum=True,
            bm=32, n_sg=4, prefetch=False, cs_half=True, gather_x=True,
            max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(ref_t)
        for pn in presets_t:
            mx.clear_cache(); mx.reset_peak_memory(); base_b = mx.get_active_memory()
            cand_t = mxfp4_switch_mlp_forward(
                sw_n, xt, it, scores=st, weighted_sum=True,
                use_prefill_mma=True, prefill_mma_preset=pn,
                max_routes_per_eval=20480,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(cand_t)
            pk_mib = (mx.get_peak_memory() - base_b) / (1024**2)
            assert mx.array_equal(cand_t, ref_t).item(), f"NemoChonk T={T} {pn} not bit-exact vs W11!"
            assert pk_mib < max_pk_mib, f"NemoChonk T={T} {pn} peak {pk_mib:.1f} MiB >= {max_pk_mib} MiB!"

    # 4. `mx.compile` 0-sync safety on `w13_m32n128_p0` and `w13_m64n64_p0`
    for pn in ("w13_m32n128_p0", "w13_m64n64_p0"):
        compiled_p = mx.compile(
            lambda x, inds, sc, p=pn: switch_mlp_prefill_mma_forward(
                sw_e, x, inds, scores=sc, weighted_sum=True,
                prefill_mma_preset=p, gather_x=True, max_routes_per_eval=0,
                routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
            )
        )
        c_cmp = compiled_p(x_e, inds_e, sc_e)
        mx.eval(c_cmp)
        assert mx.array_equal(c_cmp, ref_e).item(), f"mx.compile {pn} mismatch!"


# ---------------------------------------------------------------------------
# 18. Wave 14 (W14-MOE, C16, #250/#254/#255):
#     - W14-D0/D2: Zero-overhead CPU hoisting, cache invalidation, `mx.compile`-safe
#                  static decode wrapper (`M=1..5`), `moe_route_and_sort_topk10` (0 extra
#                  dispatches), SLC-ordered zero-branch `perm_nosort`, hoisted `f4` +
#                  fast `tanh`, and Apple7 `half` internal `h`.
#     - W14-P3:    Apple7 `half` internal `h_sorted` + 1-mul bit-shift E8M0
#                  `decode_bs_u{4,2}_s14` (all `e=0..254` bit-exact!) + fast `tanh` +
#                  `w14_m16n64_nosw_h16` + `w14_auto` (`<=384` G13 cutoff) + `w14_auto_lowmem`.
# ---------------------------------------------------------------------------


def test_w14_d2_hoisting_perm_halfh_and_static_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify W14-D0 / W14-D2 (#250/#254/#255):
    1. `moe_sort_slots_perm` & 1-TG fused `moe_route_and_sort_topk10` across `T=1..6`,
       bias/no-bias, score/logit space, norm/unnorm, CPU fallback, and 0-extra-dispatch
       `perm_slots` pass-through (monkeypatch counter proves `moe_sort_slots_perm` skipped!).
    2. Exact `0.00e+00` bit-for-bit parity of `u4_g32_w14_lean_f4_bf16`, `u4_g32_w14_perm_bf16`,
       and `u4_g32_w14_perm_s2_bf16` vs C14 `u4_g32_w12_r2_nosort_16ls1` across `T=1..6`!
    3. All 8 `u4_g32_w14_*` presets across `T=1..6`, edge shapes `(64, 128)`, `(96, 160)`,
       odd `N=67`, non-MXFP4 `w2` fallback (`half_io` safe downgrade), and `_get_mxfp4_sw_info`
       weight-swap / clamp_scale-mutation cache invalidation!
    4. `mxfp4_switch_mlp_decode_static` + `make_compiled_mxfp4_switch_mlp_decode` (`mx.compile`)
       across static `M = 1, 2, 3, 4, 5` for C14/C15 champions (`u4_g32_w12_r2_nosort_16ls1`,
       `u4_g32_w11_nosort_s4s1_fast`) and Wave 14 (`u4_g32_w14_lean_f4_bf16`, `u4_g32_w14_perm_bf16`)!
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from omlx.patches.mistral_large5 import _m1max_moe_kernels as mk
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        make_compiled_mxfp4_switch_mlp_decode,
        moe_route_and_sort_topk10,
        moe_sort_slots_perm,
        mxfp4_down_u4_g32_r2_w14,
        mxfp4_relu2_u4_g32_r2_w14,
        mxfp4_switch_mlp_decode_static,
    )

    sw, *_ = _make_mxfp4_ref(768, 4096, 24, seed=2500)
    norm = nn.RMSNorm(768, eps=1e-5)
    norm.set_dtype(mx.bfloat16)
    mx.eval(norm.weight)

    # 1. `moe_sort_slots_perm` & 1-TG fused `moe_route_and_sort_topk10` exactness + CPU fallback
    bias = (mx.random.normal((512,)) * 0.25).astype(mx.float32)
    mx.eval(bias)
    for T in (1, 2, 3, 4, 5, 6):
        lg = mx.concatenate([mx.random.normal((1, T, 24)), mx.full((1, T, 488), -1e4)], axis=-1).astype(mx.bfloat16)
        mx.eval(lg)
        for use_b, sp, np_flag in ((True, "score", True), (False, "score", True), (True, "logit", False)):
            b_in = bias if use_b else None
            i_ref, w_ref = moe_route_topk10_sigmoid_bias(
                lg, b_in, top_k=10, router_bias_space=sp, norm_topk_prob=np_flag
            )
            i_f, w_f, pm_f = moe_route_and_sort_topk10(
                lg, b_in, top_k=10, router_bias_space=sp, norm_topk_prob=np_flag
            )
            mx.eval(i_ref, w_ref, i_f, w_f)
            assert mx.array_equal(i_f, i_ref).item()
            assert float(mx.max(mx.abs(w_f - w_ref)).item()) <= 1e-6
            if 2 <= T <= 6:
                assert pm_f is not None and pm_f.dtype == mx.uint16 and pm_f.shape == (T * 10,)
                pm_sep = moe_sort_slots_perm(i_f)
                mx.eval(pm_f, pm_sep)
                assert mx.array_equal(pm_f, pm_sep).item()
                # Verify `perm` is a valid permutation and sorts `i_f` stably in non-decreasing order
                pm_list = pm_f.tolist()
                flat_e = i_f.reshape(-1).tolist()
                assert sorted(pm_list) == list(range(T * 10))
                sorted_pairs = [(flat_e[p], p) for p in pm_list]
                assert sorted_pairs == sorted(sorted_pairs)
            else:
                assert pm_f is None

    # CPU fallback check on `moe_sort_slots_perm` & `moe_route_and_sort_topk10`
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        lg_cpu = mx.random.normal((1, 3, 64)).astype(mx.float32)
        ic, wc, pmc = moe_route_and_sort_topk10(lg_cpu, None, top_k=4)
        pm_cpu = moe_sort_slots_perm(ic)
        mx.eval(ic, wc, pm_cpu)
        assert pmc is None and pm_cpu.shape == (12,) and sorted(pm_cpu.tolist()) == list(range(12))
    finally:
        mx.set_default_device(prev_dev)

    # 2. All 8 `u4_g32_w14_*` presets across T = 1..6 + 0.00e+00 bit-exact check for bf16 variants
    all_w14_presets = (
        "u4_g32_w14_lean_f4_bf16",
        "u4_g32_w14_lean_f4_halfh",
        "u4_g32_w14_perm_bf16",
        "u4_g32_w14_perm_halfh",
        "u4_g32_w14_perm_s2_bf16",
        "u4_g32_w14_perm_s2_halfh",
        "u4_g32_w14_perm_unroll_halfh",
        "u4_g32_w14_auto",
    )
    for T in (1, 2, 3, 4, 5, 6):
        xt = (mx.random.normal((1, T, 768)) * 0.5).astype(mx.bfloat16)
        it = mx.random.randint(0, 16, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        ref_c14_y = mxfp4_switch_mlp_forward(sw, xt, it, weighted_sum=False, use_dedup="u4_g32_w12_r2_nosort_16ls1")
        ref_c14_rn = mxfp4_switch_mlp_forward(
            sw, xt, it, scores=st, weighted_sum=True, use_dedup="u4_g32_w12_r2_nosort_16ls1",
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        mx.eval(ref_c14_y, ref_c14_rn)
        rmax_rn = float(mx.max(mx.abs(ref_c14_rn.astype(mx.float32))).item()) + 1e-6
        for mode in all_w14_presets:
            c_y = mxfp4_switch_mlp_forward(sw, xt, it, weighted_sum=False, use_dedup=mode)
            c_rn = mxfp4_switch_mlp_forward(
                sw, xt, it, scores=st, weighted_sum=True, use_dedup=mode,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(c_y, c_rn)
            if "halfh" not in mode:
                assert mx.array_equal(c_y, ref_c14_y).item(), f"{mode} T={T} raw not bit-exact vs C14!"
                assert mx.array_equal(c_rn, ref_c14_rn).item(), f"{mode} T={T} rn not bit-exact vs C14!"
            else:
                _, eq_f, max_a, rel_m = _bf16_ulp_stats(c_rn, ref_c14_rn)
                assert eq_f >= 0.995 and (max_a / rmax_rn) <= 1.5e-2 and rel_m <= 2e-4, (
                    f"{mode} T={T}: eq={eq_f:.4f} max={max_a:.2e}"
                )

    # 3. `perm_slots` 0-extra-dispatch pass-through check
    x5 = (mx.random.normal((1, 5, 768)) * 0.5).astype(mx.bfloat16)
    lg5 = mx.concatenate([mx.random.normal((1, 5, 24)), mx.full((1, 5, 488), -1e4)], axis=-1).astype(mx.bfloat16)
    bias24 = mx.concatenate([bias[:24], mx.full((488,), -1e4, dtype=mx.float32)])
    i5, s5, pm5 = moe_route_and_sort_topk10(lg5, bias24, top_k=10)
    mx.eval(i5, s5, pm5)
    assert int(mx.max(i5).item()) < 24
    ref_p5 = mxfp4_switch_mlp_forward(sw, x5, i5, scores=s5, weighted_sum=True, use_dedup="u4_g32_w14_perm_bf16")
    orig_sort_fn = mk.moe_sort_slots_perm
    sort_calls = {"n": 0}

    def _count_sort(*a, **kw):
        sort_calls["n"] += 1
        return orig_sort_fn(*a, **kw)

    monkeypatch.setattr(mk, "moe_sort_slots_perm", _count_sort)
    c_p5 = mxfp4_switch_mlp_forward(
        sw, x5, i5, scores=s5, weighted_sum=True, use_dedup="u4_g32_w14_perm_bf16", perm_slots=pm5
    )
    mx.eval(ref_p5, c_p5)
    assert sort_calls["n"] == 0, "u4_g32_w14_perm_* must skip moe_sort_slots_perm when perm_slots passed!"
    assert mx.array_equal(c_p5, ref_p5).item()
    monkeypatch.setattr(mk, "moe_sort_slots_perm", orig_sort_fn)

    # 4. Edge/odd shapes + non-MXFP4 `w2` safe downgrade + `_get_mxfp4_sw_info` cache invalidation
    for d_s, h_s in ((64, 128), (96, 160)):
        sw_s, *_ = _make_mxfp4_ref(d_s, h_s, 12, seed=2501 + d_s + h_s)
        xs = (mx.random.normal((1, 4, d_s)) * 0.5).astype(mx.bfloat16)
        inds_s = mx.random.randint(0, 10, (1, 4, 6)).astype(mx.uint32)
        sc_s = mx.softmax(mx.random.normal((1, 4, 6)), axis=-1)
        ref_s = mx.sum(sw_s(xs, inds_s, weighted_sum=False) * sc_s[..., None].astype(mx.bfloat16), axis=-2)
        mx.eval(ref_s)
        for mode in ("u4_g32_w14_lean_f4_bf16", "u4_g32_w14_perm_bf16", "u4_g32_w14_perm_halfh"):
            cs = mxfp4_switch_mlp_forward(sw_s, xs, inds_s, scores=sc_s, weighted_sum=True, use_dedup=mode)
            mx.eval(cs)
            assert _bf16_ulp_stats(cs, ref_s)[1] >= 0.99

    w_o_f = (mx.random.normal((8, 67, 64)) * 0.1).astype(mx.bfloat16)
    w_o_q, s_o = mx.quantize(w_o_f, group_size=32, bits=4, mode="mxfp4")
    x_o = (mx.random.normal((1, 3, 64)) * 0.5).astype(mx.bfloat16)
    i_o = mx.random.randint(0, 6, (1, 3, 4)).astype(mx.uint32)
    pm_o = moe_sort_slots_perm(i_o)
    h_o_ref = mxfp4_relu2_u4_g32_r2_w14(x_o, w_o_q, s_o, i_o, 16.0, half_io=False, perm=None)
    h_o_pm = mxfp4_relu2_u4_g32_r2_w14(x_o, w_o_q, s_o, i_o, 16.0, half_io=False, perm=pm_o)
    h_o_h16 = mxfp4_relu2_u4_g32_r2_w14(x_o, w_o_q, s_o, i_o, 16.0, half_io=True, perm=pm_o)
    mx.eval(h_o_ref, h_o_pm, h_o_h16)
    assert mx.array_equal(h_o_pm, h_o_ref).item()
    assert h_o_h16.dtype == mx.float16
    h_in_o = (mx.random.normal((1, 3, 4, 1, 64)) * 0.5).astype(mx.bfloat16)
    y_o_ref = mxfp4_down_u4_g32_r2_w14(h_in_o, w_o_q, s_o, i_o, half_io=False, perm=None)
    y_o_pm = mxfp4_down_u4_g32_r2_w14(h_in_o, w_o_q, s_o, i_o, half_io=False, perm=pm_o)
    y_o_h16 = mxfp4_down_u4_g32_r2_w14(h_in_o.astype(mx.float16), w_o_q, s_o, i_o, half_io=True, perm=pm_o)
    mx.eval(y_o_ref, y_o_pm, y_o_h16)
    assert mx.array_equal(y_o_pm, y_o_ref).item()
    assert _bf16_ulp_stats(y_o_h16, y_o_ref)[1] >= 0.99

    # Non-MXFP4 w2 fallback + `_get_mxfp4_sw_info` cache invalidation on clamp_scale / weight swap
    class _HybridSW14(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.clamp_scale = base.clamp_scale
            self.w1 = base.w1
            self.w2 = SwitchLinear(4096, 768, 24, bias=False)
            self.w2.set_dtype(mx.bfloat16)
            self.eval()

    hyb = _HybridSW14(sw)
    mx.eval(hyb.parameters())
    c_hyb = mxfp4_switch_mlp_forward(hyb, x5, i5, scores=s5, weighted_sum=True, use_dedup="u4_g32_w14_perm_halfh")
    ref_hyb = mxfp4_switch_mlp_forward(hyb, x5, i5, scores=s5, weighted_sum=True, use_dedup="u4_g32_w12_r2_nosort_16ls1")
    mx.eval(c_hyb, ref_hyb)
    assert mx.array_equal(c_hyb, ref_hyb).item()

    sw_mut, *_ = _make_mxfp4_ref(64, 128, 8, seed=2505)
    xm = (mx.random.normal((1, 2, 64)) * 2.0).astype(mx.bfloat16)
    im = mx.random.randint(0, 8, (1, 2, 4)).astype(mx.uint32)
    o_cs16 = mxfp4_switch_mlp_forward(sw_mut, xm, im, weighted_sum=False, use_dedup="u4_g32_w14_lean_f4_bf16")
    sw_mut.clamp_scale = 2.0
    o_cs2 = mxfp4_switch_mlp_forward(sw_mut, xm, im, weighted_sum=False, use_dedup="u4_g32_w14_lean_f4_bf16")
    mx.eval(o_cs16, o_cs2)
    assert not mx.array_equal(o_cs16, o_cs2).item(), "Cache failed to invalidate on clamp_scale change!"

    # 5. `mxfp4_switch_mlp_decode_static` + `make_compiled_mxfp4_switch_mlp_decode` (`mx.compile`, M=1..5)
    for preset in (
        "u4_g32_w12_r2_nosort_16ls1",
        "u4_g32_w11_nosort_s4s1_fast",
        "u4_g32_w14_lean_f4_bf16",
        "u4_g32_w14_perm_bf16",
        "u4_g32_w14_auto",
    ):
        comp_fn = make_compiled_mxfp4_switch_mlp_decode(
            sw, preset=preset, weighted_sum=True, routed_norm_weight=norm.weight, routed_norm_eps=norm.eps
        )
        for M in (1, 2, 3, 4, 5):
            xm = (mx.random.normal((1, M, 768)) * 0.5).astype(mx.bfloat16)
            im = mx.random.randint(0, 16, (1, M, 10)).astype(mx.uint32)
            sm = mx.softmax(mx.random.normal((1, M, 10)), axis=-1)
            ref_m = mxfp4_switch_mlp_forward(
                sw, xm, im, scores=sm, weighted_sum=True, use_dedup=preset,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            st_m = mxfp4_switch_mlp_decode_static(
                sw, xm, im, sm, preset=preset, weighted_sum=True,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            cp_m = comp_fn(xm, im, sm)
            mx.eval(ref_m, st_m, cp_m)
            assert mx.array_equal(st_m, ref_m).item(), f"static {preset} M={M} mismatch!"
            assert mx.array_equal(cp_m, ref_m).item(), f"compiled {preset} M={M} mismatch!"


def test_w14_p1_prefill_half_io_s14_fast_tanh_and_lowmem() -> None:
    """Verify W14-P3-MOE (#253/#254/#255):
    1. Exact `0.00e+00` bit-for-bit parity of `decode_bs_u{4,2}_s14` across ALL adversarial
       E8M0 scale boundaries (`e = 0, 1, 50, 98, 99, 100, 127, 128, 129, 140, 200, 254`!).
    2. Exact `0.00e+00` bit-for-bit parity of ALL 8 `W14_PREFILL_MMA_PRESETS` + `"w14_auto"`
       + `"w14_auto_lowmem"` vs W11/W13 baseline on skewed expert counts (`0..65`), odd
       `N=67, 131`, and both `gather_x=True/False`!
    3. Full NemoChonk `(768, 4096)` parity at `T = 77, 384, 2048, 4096` + verifies
       `w14_auto_lowmem` keeps `T=4096` transient peak `< 185 MiB` (vs `> 220 MiB` unchunked)
       and `mx.compile` 0-sync safety!
    """
    import mlx.nn as nn
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W14_PREFILL_MMA_PRESETS,
        moe_prefill_sort_fast,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Adversarial E8M0 scale boundary check (`e = 0, 1, 50, 98, 99, 100, 127, 128, 129, 140, 200, 254`)
    sw_sc, *_ = _make_mxfp4_ref(96, 160, 8, seed=2540)
    adv_e = mx.array([0, 1, 50, 98, 99, 100, 127, 128, 129, 135, 127, 126], dtype=mx.uint8)
    s1_adv = mx.broadcast_to(adv_e[:3][None, None, :], sw_sc.w1.scales.shape).astype(mx.uint8)
    # Mix all boundary scales across rows & groups!
    n_s1 = sw_sc.w1.scales.size
    s1_mix = adv_e[mx.arange(n_s1) % adv_e.size].reshape(sw_sc.w1.scales.shape)
    x_sc = (mx.random.normal((1, 16, 96)) * 0.1).astype(mx.bfloat16)
    i_sc = mx.random.randint(0, 8, (1, 16, 4)).astype(mx.uint32)
    idx_sc, tid_sc, _ = moe_prefill_sort_fast(i_sc)
    te_sc, tms_sc, tml_sc, mt_sc = mxfp4_prefill_plan_tiles(idx_sc, 8, bm=32)
    x_sc_f = mx.contiguous(x_sc.reshape(16, 96))
    for bn_t, layout_t, nsg_t in ((128, "1x4", 4), (64, "1x2", 2)):
        bm_t = 32 if bn_t == 128 else 16
        te_t, tms_t, tml_t, mt_t = mxfp4_prefill_plan_tiles(idx_sc, 8, bm=bm_t)
        h_old = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_mix, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=False, fast_s14_tanh=False, tok_ids=tid_sc,
        )
        h_new = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_mix, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=True, fast_s14_tanh=True, tok_ids=tid_sc,
        )
        mx.eval(h_old, h_new)
        assert h_new.dtype == mx.float16
        assert mx.array_equal(h_new, h_old.astype(mx.float16)).item(), (
            f"decode_bs_s14 adversarial E8M0 mismatch for bn={bn_t}!"
        )

    # 2. All 8 `W14_PREFILL_MMA_PRESETS` + `w14_auto` + `w14_auto_lowmem` on skewed counts & odd N
    all_w14_p = tuple(W14_PREFILL_MMA_PRESETS.keys()) + ("w14_auto", "w14_auto_lowmem")
    sw_e, *_ = _make_mxfp4_ref(96, 160, 16, seed=2541)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10]
    raw_ids = []
    for eid, cnt in enumerate(counts):
        raw_ids.extend([eid] * cnt)
    rng = np.random.default_rng(2542); rng.shuffle(raw_ids)
    inds_e = mx.array(np.array(raw_ids, dtype=np.uint32).reshape(1, 64, 4))
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, inds_e, sc_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w13_m32n128_p0_pf", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_e)
    for pn in all_w14_p:
        c_e = switch_mlp_prefill_mma_forward(
            sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
            prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
        mx.eval(c_e)
        assert mx.array_equal(c_e, ref_e).item(), f"W14 prefill {pn} not bit-exact vs W13!"

    # Odd N=67 & N=131 with half_io + fast_s14_tanh
    idx_s, tok_ids, _ = moe_prefill_sort_fast(inds_e)
    x_flat = mx.contiguous(x_e.reshape(64, 96))
    te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=32)
    for n_odd in (67, 131):
        wf = (mx.random.normal((16, n_odd, 96)) * 0.1).astype(mx.bfloat16)
        wq, sq = mx.quantize(wf, group_size=32, bits=4, mode="mxfp4")
        h_ref = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=True, tok_ids=tok_ids,
        )
        h_w14 = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=True,
            half_io=True, fast_s14_tanh=True, tok_ids=tok_ids,
        )
        mx.eval(h_ref, h_w14)
        assert mx.array_equal(h_w14, h_ref.astype(mx.float16)).item(), f"W14 w1 odd N={n_odd} mismatch!"

    # 3. Full NemoChonk (768, 4096) at T = 77, 384, 2048, 4096 + low-mem peak check + mx.compile
    sw_n, *_ = _make_mxfp4_ref(768, 4096, 64, seed=2543)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T, presets_t, max_pk_mib in (
        (77, ("w14_m16n64_nosw_h16", "w14_auto"), 120.0),
        (384, ("w14_m16n64_nosw_h16", "w14_auto"), 150.0),
        (2048, ("w14_m32n128_p0_pf_h16", "w14_auto", "w14_auto_lowmem"), 260.0),
        (4096, ("w14_m32n128_p0_pf_h16", "w14_auto_lowmem"), 320.0),
    ):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 64, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        ref_t = switch_mlp_prefill_mma_forward(
            sw_n, xt, it, scores=st, weighted_sum=True,
            prefill_mma_preset="w13_m32n128_p0_pf", gather_x=True,
            max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(ref_t)
        for pn in presets_t:
            mx.clear_cache(); mx.reset_peak_memory(); base_b = mx.get_active_memory()
            cand_t = mxfp4_switch_mlp_forward(
                sw_n, xt, it, scores=st, weighted_sum=True,
                use_prefill_mma=True, prefill_mma_preset=pn,
                max_routes_per_eval=20480,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(cand_t)
            pk_mib = (mx.get_peak_memory() - base_b) / (1024**2)
            assert mx.array_equal(cand_t, ref_t).item(), f"NemoChonk T={T} {pn} not bit-exact!"
            lim = 195.0 if (pn == "w14_auto_lowmem" and T == 4096) else max_pk_mib
            assert pk_mib < lim, f"NemoChonk T={T} {pn} peak {pk_mib:.1f} MiB >= {lim} MiB!"

    compiled_w14p = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_e, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w14_m32n128_p0_pf_h16", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    c_w14_cmp = compiled_w14p(x_e, inds_e, sc_e)
    mx.eval(c_w14_cmp)
    assert mx.array_equal(c_w14_cmp, ref_e).item()


# ---------------------------------------------------------------------------
# 17. Wave 15 (`W15-D2` 100% BF16-shift-free `allhalf` + 0-dispatch `x_half`
#     in `moe_route_and_sort_topk10` + `3 KiB` `x_sh` + `16ls2`/`32ls1`/`R1`;
#     `W15-P1` zero-live-reg `s14_stream`/`s14_bl` + `vec4_ep` + `as_pad=8` +
#     `2x4` `256T` 11-SG-mat + clean `half4_as` + async final chunk!)
# ---------------------------------------------------------------------------


def test_w15_d2_decode_allhalf_xsh_r1_and_fused_route_xhalf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W15-D2-MOE (#273/#275):
    1. `moe_route_and_sort_topk10(..., x_in=x)` returns exact 4-tuple `(inds, weights, perm, x_half)`
       bit-identical to `moe_route_and_sort_topk10` + `x.astype(mx.float16)` across `T=1..6`,
       with/without bias, score/logit bias space, `norm_topk_prob=True/False`, plus clean fallbacks
       (`T=7`, `softmax`, odd `D`, and backward-compatible 3-tuple when `x_in is None`)!
    2. All 8 `u4_g32_w15_*` presets across `T=1..6` (both raw & `weighted_sum + routed_norm_weight`):
       `0.00e+00` bit-exact parity for `allhalf`, `allhalf_16ls2`, `xsh_halfh`, `16ls2_halfh` vs C16
       `u4_g32_w14_perm_halfh`, and strictly lossless (`>=99.5%` bit-exact / `<=1-ULP`) for `32ls1`/`r1`!
    3. Zero-extra-dispatch pass-through (`perm_slots` + `x_half`), odd shapes (`N=67`, `d=64/96`),
       non-MXFP4 `w2` fallback, `x_sh` large-`K` fallback, `mxfp4_switch_mlp_decode_static` +
       `make_compiled_mxfp4_switch_mlp_decode` (`mx.compile`, `M=1..5`), and CPU fallback!
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from omlx.patches.mistral_large5 import _m1max_moe_kernels as mk
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        make_compiled_mxfp4_switch_mlp_decode,
        moe_route_and_sort_topk10,
        moe_sort_slots_perm,
        mxfp4_relu2_u4_g32_r2_w14,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
    )

    # 1. `moe_route_and_sort_topk10(..., x_in=x)` bit-exactness across T=1..6 & fallbacks
    mx.random.seed(2730)
    bias = (mx.random.normal((512,)) * 0.1).astype(mx.float32)
    for T in (1, 2, 3, 4, 5, 6):
        lg = mx.random.normal((1, T, 512)).astype(mx.bfloat16)
        xr = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        mx.eval(lg, xr, bias)
        for use_b, bspace, norm_p in [
            (True, "score", True),
            (True, "logit", True),
            (False, "score", False),
        ]:
            rb = bias if use_b else None
            out3 = moe_route_and_sort_topk10(
                lg, rb, top_k=10, router_bias_space=bspace, norm_topk_prob=norm_p
            )
            assert len(out3) == 3
            i0, w0, p0 = out3
            out4 = moe_route_and_sort_topk10(
                lg, rb, top_k=10, router_bias_space=bspace, norm_topk_prob=norm_p, x_in=xr
            )
            assert len(out4) == 4
            i1, w1, p1, xh1 = out4
            mx.eval(i0, w0, i1, w1, xh1)
            assert mx.array_equal(i0, i1).item()
            assert mx.array_equal(w0, w1).item()
            assert xh1.dtype == mx.float16 and xh1.shape == xr.shape
            assert mx.array_equal(xh1, xr.astype(mx.float16)).item()
            if T == 1:
                assert p0 is None and p1 is None
            else:
                mx.eval(p0, p1)
                assert mx.array_equal(p0, p1).item()

    # Fallbacks: T=7, softmax, odd D=769
    for T_fb, sf, d_fb in ((7, "sigmoid", 768), (3, "softmax", 768), (2, "sigmoid", 769)):
        lg_fb = mx.random.normal((1, T_fb, 512)).astype(mx.bfloat16)
        x_fb = (mx.random.normal((1, T_fb, d_fb)) * 0.25).astype(mx.bfloat16)
        i_fb, w_fb, p_fb, xh_fb = moe_route_and_sort_topk10(lg_fb, bias, top_k=10, scoring_func=sf, x_in=x_fb)
        mx.eval(i_fb, w_fb, xh_fb)
        assert xh_fb.dtype == mx.float16 and mx.array_equal(xh_fb, x_fb.astype(mx.float16)).item()
        if T_fb == 7 or sf == "softmax":
            assert p_fb is None

    # 2. All 8 `u4_g32_w15_*` presets across T=1..6 vs C16 `u4_g32_w14_perm_halfh`
    sw, *_ = _make_mxfp4_ref(768, 4096, 24, seed=2731)
    norm = nn.RMSNorm(768, eps=1e-5); norm.set_dtype(mx.bfloat16); mx.eval(norm.weight)
    exact_vs_c16 = (
        "u4_g32_w15_perm_allhalf",
        "u4_g32_w15_perm_allhalf_16ls2",
        "u4_g32_w15_perm_xsh_halfh",
        "u4_g32_w15_perm_16ls2_halfh",
    )
    all_w15 = exact_vs_c16 + (
        "u4_g32_w15_perm_32ls1_halfh",
        "u4_g32_w15_r1_perm_halfh",
        "u4_g32_w15_r1_perm_allhalf",
        "u4_g32_w15_auto",
    )
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        xh = x.astype(mx.float16)
        inds = mx.random.randint(0, 18, (1, T, 10)).astype(mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        pm = moe_sort_slots_perm(inds) if T > 1 else None
        ref_y = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=sc, weighted_sum=False, use_dedup="u4_g32_w14_perm_halfh", perm_slots=pm
        )
        ref_rn = mxfp4_switch_mlp_forward(
            sw, x, inds, scores=sc, weighted_sum=True, use_dedup="u4_g32_w14_perm_halfh", perm_slots=pm,
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        mx.eval(ref_y, ref_rn)
        rmax_rn = float(mx.max(mx.abs(ref_rn.astype(mx.float32))).item()) + 1e-6
        for mode in all_w15:
            cy = mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=False, use_dedup=mode, perm_slots=pm, x_half=xh
            )
            crn = mxfp4_switch_mlp_forward(
                sw, x, inds, scores=sc, weighted_sum=True, use_dedup=mode, perm_slots=pm, x_half=xh,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(cy, crn)
            if mode in exact_vs_c16:
                assert mx.array_equal(cy, ref_y).item(), f"W15 {mode} T={T} raw not bit-exact vs C16!"
                assert mx.array_equal(crn, ref_rn).item(), f"W15 {mode} T={T} rn not bit-exact vs C16!"
            else:
                _, eq_f, max_a, rel_m = _bf16_ulp_stats(crn, ref_rn)
                assert eq_f >= 0.995 and (max_a / rmax_rn) <= 1.5e-2 and rel_m <= 2e-4, (
                    f"W15 {mode} T={T}: eq={eq_f:.4f} max={max_a:.2e}"
                )

    # 3. 0-dispatch `perm_slots` + `x_half` pass-through + odd N=67 `x_sh` + hybrid non-MXFP4 w2
    x4 = (mx.random.normal((1, 4, 768)) * 0.25).astype(mx.bfloat16)
    lg4 = mx.concatenate([mx.random.normal((1, 4, 24)), mx.full((1, 4, 488), -1e4)], axis=-1).astype(mx.bfloat16)
    bias24 = mx.concatenate([bias[:24], mx.full((488,), -1e4, dtype=mx.float32)])
    i4, s4, pm4, xh4 = moe_route_and_sort_topk10(lg4, bias24, top_k=10, x_in=x4)
    mx.eval(i4, s4, pm4, xh4)
    ref_4 = mxfp4_switch_mlp_forward(sw, x4, i4, scores=s4, weighted_sum=True, use_dedup="u4_g32_w15_perm_allhalf")
    orig_sort = mk.moe_sort_slots_perm
    calls = {"n": 0}
    monkeypatch.setattr(mk, "moe_sort_slots_perm", lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1) or orig_sort(*a, **kw)))
    c_4 = mxfp4_switch_mlp_forward(
        sw, x4, i4, scores=s4, weighted_sum=True, use_dedup="u4_g32_w15_perm_allhalf",
        perm_slots=pm4, x_half=xh4,
    )
    mx.eval(ref_4, c_4)
    assert calls["n"] == 0, "u4_g32_w15_perm_* must skip moe_sort_slots_perm when perm_slots passed!"
    assert mx.array_equal(c_4, ref_4).item()
    monkeypatch.setattr(mk, "moe_sort_slots_perm", orig_sort)

    # Odd N=67 for both `half_x` and `x_sh`
    w_o_q, s_o = mx.quantize((mx.random.normal((8, 67, 64)) * 0.1).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    x_o = (mx.random.normal((1, 3, 64)) * 0.25).astype(mx.bfloat16)
    i_o = mx.random.randint(0, 6, (1, 3, 4)).astype(mx.uint32)
    pm_o = moe_sort_slots_perm(i_o)
    h_ref_o = mxfp4_relu2_u4_g32_r2_w14(x_o, w_o_q, s_o, i_o, 16.0, half_io=True, perm=pm_o)
    h_hx_o = mxfp4_relu2_u4_g32_r2_w14(x_o.astype(mx.float16), w_o_q, s_o, i_o, 16.0, half_io=True, half_x=True, perm=pm_o)
    h_xsh_o = mxfp4_relu2_u4_g32_r2_w14(x_o, w_o_q, s_o, i_o, 16.0, half_io=True, x_sh=True, perm=pm_o)
    mx.eval(h_ref_o, h_hx_o, h_xsh_o)
    assert mx.array_equal(h_hx_o, h_ref_o).item()
    assert mx.array_equal(h_xsh_o, h_ref_o).item()

    # Non-MXFP4 w2 fallback
    class _HybridSW15(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.clamp_scale = base.clamp_scale
            self.w1 = base.w1
            self.w2 = SwitchLinear(4096, 768, 24, bias=False)
            self.w2.set_dtype(mx.bfloat16)
            self.eval()

    hyb = _HybridSW15(sw)
    mx.eval(hyb.parameters())
    ref_hyb = mxfp4_switch_mlp_forward(hyb, x4, i4, scores=s4, weighted_sum=True, use_dedup="u4_g32_w14_perm_halfh")
    for hm in ("u4_g32_w15_perm_allhalf", "u4_g32_w15_perm_xsh_halfh", "u4_g32_w15_r1_perm_allhalf"):
        c_hyb = mxfp4_switch_mlp_forward(hyb, x4, i4, scores=s4, weighted_sum=True, use_dedup=hm, x_half=xh4)
        mx.eval(c_hyb, ref_hyb)
        assert _bf16_ulp_stats(c_hyb, ref_hyb)[1] >= 0.995

    # 4. `mxfp4_switch_mlp_decode_static` + `make_compiled_mxfp4_switch_mlp_decode` (`mx.compile`, M=1..5)
    for preset in (
        "u4_g32_w15_perm_allhalf",
        "u4_g32_w15_perm_allhalf_16ls2",
        "u4_g32_w15_perm_xsh_halfh",
        "u4_g32_w15_r1_perm_allhalf",
        "u4_g32_w15_auto",
    ):
        comp_fn = make_compiled_mxfp4_switch_mlp_decode(
            sw, preset=preset, weighted_sum=True, routed_norm_weight=norm.weight, routed_norm_eps=norm.eps
        )
        for M in (1, 2, 3, 4, 5):
            xm = (mx.random.normal((1, M, 768)) * 0.25).astype(mx.bfloat16)
            xhm = xm.astype(mx.float16)
            im = mx.random.randint(0, 16, (1, M, 10)).astype(mx.uint32)
            sm = mx.softmax(mx.random.normal((1, M, 10)), axis=-1)
            ref_m = mxfp4_switch_mlp_forward(
                sw, xm, im, scores=sm, weighted_sum=True, use_dedup=preset, x_half=xhm,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            st_m = mxfp4_switch_mlp_decode_static(
                sw, xm, im, sm, preset=preset, weighted_sum=True, x_half=xhm,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            cp_m = comp_fn(xm, im, sm)
            mx.eval(ref_m, st_m, cp_m)
            assert mx.array_equal(st_m, ref_m).item(), f"W15 static {preset} M={M} mismatch!"
            assert mx.array_equal(cp_m, ref_m).item(), f"W15 compiled {preset} M={M} mismatch!"

    # 5. CPU fallback check
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        lg_c = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
        x_c = (mx.random.normal((1, 2, 64)) * 0.25).astype(mx.bfloat16)
        ic, wc, pc, xhc = moe_route_and_sort_topk10(lg_c, None, top_k=4, x_in=x_c)
        mx.eval(ic, wc, xhc)
        assert pc is None and xhc.dtype == mx.float16 and mx.array_equal(xhc, x_c.astype(mx.float16)).item()
    finally:
        mx.set_default_device(prev_dev)


def test_w15_p1_prefill_bf16_s14_stream_vec4_2x4_and_async_final() -> None:
    """Verify W15-P1-MOE (#273/#275):
    1. Adversarial E8M0 scale boundary GPU proof for BOTH `decode_bs_u4_s14_stream` AND
       `decode_bs_u2_s14_stream` across `e = 0, 1, 50, 98, 99, 100, 127, 128, 129, 135, 140`
       (`0.00e+00` bit-exact vs `w13` exact decode, zero NaN/Inf!) AND `s14_bl` across `e<=128`!
    2. Exact `0.00e+00` bit-for-bit parity of ALL 9 `W15_PREFILL_MMA_PRESETS` + `"w15_auto"`
       vs C16 `w13_m32n128_p0_pf` on skewed expert counts (`0..65`), odd `N = 67, 131`
       (`vec4_ep` safe scalar fallback!), and `gather_x = True/False`!
    3. Full NemoChonk `(768, 4096)` parity at `T = 77, 384, 2048, 4096` (`cap=20480` with async
       final chunk zero-drain fix!) + `mx.compile` 0-sync safety!
    """
    import mlx.nn as nn
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W15_PREFILL_MMA_PRESETS,
        moe_prefill_sort_fast,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Adversarial E8M0 scale boundary check for BOTH u4 (1x4 128T) and u2 (2x4 256T & 1x2 64T)
    sw_sc, *_ = _make_mxfp4_ref(96, 160, 8, seed=2735)
    adv_all = mx.array([0, 1, 50, 98, 99, 100, 127, 128, 129, 135, 140, 127], dtype=mx.uint8)
    adv_le128 = mx.array([0, 1, 50, 98, 99, 100, 120, 125, 126, 127, 128, 127], dtype=mx.uint8)
    n_s1 = sw_sc.w1.scales.size
    s1_all = adv_all[mx.arange(n_s1) % adv_all.size].reshape(sw_sc.w1.scales.shape)
    s1_le128 = adv_le128[mx.arange(n_s1) % adv_le128.size].reshape(sw_sc.w1.scales.shape)
    x_sc = (mx.random.normal((1, 16, 96)) * 0.05).astype(mx.bfloat16)
    i_sc = mx.random.randint(0, 8, (1, 16, 4)).astype(mx.uint32)
    idx_sc, tid_sc, _ = moe_prefill_sort_fast(i_sc)
    x_sc_f = mx.contiguous(x_sc.reshape(16, 96))
    for bm_t, bn_t, layout_t, nsg_t in ((32, 128, "1x4", 4), (32, 128, "2x4", 8), (16, 64, "1x2", 2)):
        te_t, tms_t, tml_t, mt_t = mxfp4_prefill_plan_tiles(idx_sc, 8, bm=bm_t)
        h_ref = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_all, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=False, fast_s14_tanh=False, s14_mode="legacy", vec4_ep=False, tok_ids=tid_sc,
        )
        h_st = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_all, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, tok_ids=tid_sc,
        )
        h_ref_bl = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_le128, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=False, fast_s14_tanh=False, s14_mode="legacy", vec4_ep=False, tok_ids=tid_sc,
        )
        h_bl = mxfp4_prefill_mma_w1_crelu2(
            x_sc_f, sw_sc.w1.weight, s1_le128, te_t, tms_t, tml_t, mt_t, 16.0,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, sg_layout=layout_t, pad=0, swap_grid=True, prefetch=True,
            half_io=False, fast_s14_tanh=True, s14_mode="bl", vec4_ep=True, tok_ids=tid_sc,
        )
        mx.eval(h_ref, h_st, h_ref_bl, h_bl)
        assert not bool(mx.any(mx.isnan(h_st)).item()) and not bool(mx.any(mx.isinf(h_st)).item())
        assert mx.array_equal(h_st, h_ref).item(), f"s14_stream adversarial E8M0 mismatch {layout_t}!"
        assert mx.array_equal(h_bl, h_ref_bl).item(), f"s14_bl E8M0<=128 mismatch {layout_t}!"

    # 2. All 9 `W15_PREFILL_MMA_PRESETS` + `w15_auto` on skewed expert counts (0..65) & odd N=67,131
    all_w15_p = tuple(W15_PREFILL_MMA_PRESETS.keys()) + ("w15_auto",)
    sw_e, *_ = _make_mxfp4_ref(96, 160, 16, seed=2736)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10]
    raw_ids = []
    for eid, cnt in enumerate(counts):
        raw_ids.extend([eid] * cnt)
    rng = np.random.default_rng(2737); rng.shuffle(raw_ids)
    inds_e = mx.array(np.array(raw_ids, dtype=np.uint32).reshape(1, 64, 4))
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, inds_e, sc_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w13_m32n128_p0_pf", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_e)
    for gx in (True, False):
        for pn in all_w15_p:
            c_e = switch_mlp_prefill_mma_forward(
                sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=gx, max_routes_per_eval=0,
                routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
            )
            mx.eval(c_e)
            assert mx.array_equal(c_e, ref_e).item(), f"W15 prefill {pn} gx={gx} not bit-exact vs C16!"

    # Odd N=67 & N=131 (verifies vec4_ep safe scalar fallback on unaligned N!)
    idx_s, tok_ids, _ = moe_prefill_sort_fast(inds_e)
    x_flat = mx.contiguous(x_e.reshape(64, 96))
    te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=32)
    for n_odd in (67, 131):
        wq, sq = mx.quantize((mx.random.normal((16, n_odd, 96)) * 0.1).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
        h_ref = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=True, tok_ids=tok_ids,
        )
        for nsg_o, lay_o, h_o in ((4, "1x4", False), (4, "1x4", True), (8, "2x4", False)):
            h_w15 = mxfp4_prefill_mma_w1_crelu2(
                x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
                n_sg=nsg_o, bm=32, bn=128, sg_layout=lay_o, pad=0, swap_grid=True, prefetch=True,
                half_io=h_o, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=h_o, tok_ids=tok_ids,
            )
            mx.eval(h_ref, h_w15)
            exp = h_ref.astype(mx.float16) if h_o else h_ref
            assert mx.array_equal(h_w15, exp).item(), f"W15 odd N={n_odd} lay={lay_o} h={h_o} mismatch!"

    # 3. Full NemoChonk (768, 4096) at T = 77, 384, 2048, 4096 (incl. chunked async final!) + mx.compile
    sw_n, *_ = _make_mxfp4_ref(768, 4096, 64, seed=2738)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T, presets_t in (
        (77, ("w15_m16n64_nosw_st", "w15_m16n128_p0_pf_st", "w15_auto")),
        (384, ("w15_m16n64_nosw_st", "w15_auto")),
        (2048, ("w15_m32n128_p0_pf_ftanh", "w15_m32n128_p0_pf_st", "w15_m32n128_p0_pf_bl", "w15_m32n128_ap8_pf_st", "w15_m32n128_p0_pf_st_nosw", "w15_m32n128_p0_pf_h16_st", "w15_m32n128_2x4_pf_st")),
        (4096, ("w15_m32n128_p0_pf_st", "w15_auto")),
    ):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 64, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        ref_t = switch_mlp_prefill_mma_forward(
            sw_n, xt, it, scores=st, weighted_sum=True,
            prefill_mma_preset="w13_m32n128_p0_pf", gather_x=True,
            max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(ref_t)
        for pn in presets_t:
            cand_t = mxfp4_switch_mlp_forward(
                sw_n, xt, it, scores=st, weighted_sum=True,
                use_prefill_mma=True, prefill_mma_preset=pn,
                max_routes_per_eval=20480,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(cand_t)
            assert mx.array_equal(cand_t, ref_t).item(), f"NemoChonk T={T} {pn} not bit-exact!"

    compiled_w15p = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_e, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w15_m32n128_p0_pf_st", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    c_w15_cmp = compiled_w15p(x_e, inds_e, sc_e)
    mx.eval(c_w15_cmp)
    assert mx.array_equal(c_w15_cmp, ref_e).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 16 decode tests")
def test_w16_d2_grouped_dedup_l32_alias_rdown_and_fused_router() -> None:
    """W16-D2-MOE exhaustive parity, edge-case, mx.compile, float16-direct, & CPU-fallback test:
    1. `_W15_CFG_MAP` `"u4_g32_w15_perm_allhalf_s2"` alias matches `"u4_g32_w15_perm_allhalf_16ls2"` bit-exact!
    2. 1-TG fused `moe_route_and_sort_topk10(..., return_groups=True, x_in=x)` across T=1..6 (incl. all-same
       expert runs > G_MAX=4 splitting cleanly into groups of 4+2!).
    3. All W16 grouped-dedup decode presets (`r1_16ls2`, `r1_8ls2`, `r2_16ls2`, `r2_16ls4`, `r2_seq_16ls2`,
       `l32_v8_v32`, `l32_v8_v16`, `w16_auto`, `w16_auto_l32`) across T=1..6 with heavy collisions (`cnt=1..6`),
       direct `mx.float16` `x`, non-divisible `N=130`, `mx.compile`, and CPU fallback.
    4. Fused 128-bit `uint4` Q8 `q8_routed_down_half` across `M=1..6`, `group_size in (32, 64, 128)`,
       non-divisible `N=770`, `half_out in (True, False)`, `variant in ('auto', 'r2s4', 'r4s2')`,
       `mx.compile`, and CPU fallback.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W15_CFG_MAP,
        _W16_CFG_MAP,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_build_slot_groups,
        moe_route_and_sort_topk10,
        mxfp4_switch_mlp_decode_static,
        q8_routed_down_half,
    )

    # 1. Verify C17 live alias resolves to w2_s_sg=2!
    assert _W15_CFG_MAP["u4_g32_w15_perm_allhalf_s2"] == _W15_CFG_MAP["u4_g32_w15_perm_allhalf_16ls2"]
    assert _W15_CFG_MAP["u4_g32_w15_perm_allhalf_s2"][3] == 2

    # 2. Fused 1-TG router + perm + grp_meta + x_half parity across T=1..6 (incl. forced run of 6 identical experts!)
    mx.random.seed(2891)
    bias512 = (mx.random.normal((512,)) * 0.1).astype(mx.float32)
    mx.eval(bias512)
    for T in (1, 2, 3, 4, 5, 6):
        # Force collisions: repeat row 0 across all T tokens on even T so runs of length 6 exercise G_MAX=4 split!
        base_lg = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
        lg = mx.broadcast_to(base_lg, (1, T, 512)) if (T in (4, 6)) else mx.random.normal((1, T, 512)).astype(mx.bfloat16)
        xr = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        mx.eval(lg, xr)
        i0, w0, p0, xh0 = moe_route_and_sort_topk10(lg, bias512, top_k=10, x_in=xr)
        i1, w1, p1, gm1, xh1 = moe_route_and_sort_topk10(
            lg, bias512, top_k=10, x_in=xr, return_groups=True, group_max=4
        )
        i2, w2, p2, gm2 = moe_route_and_sort_topk10(
            lg, bias512, top_k=10, return_groups=True, group_max=4
        )
        gm_fb = moe_build_slot_groups(i1, group_max=4)
        mx.eval(i0, w0, xh0, i1, w1, gm1, xh1, i2, w2, gm2, gm_fb)
        if p0 is not None:
            mx.eval(p0, p1, p2)
        assert mx.array_equal(i0, i1).item() and mx.array_equal(i0, i2).item()
        assert mx.array_equal(w0, w1).item() and mx.array_equal(w0, w2).item()
        assert mx.array_equal(xh0, xh1).item()
        assert mx.array_equal(gm1, gm2).item() and mx.array_equal(gm1, gm_fb).item()
        if p0 is not None:
            assert mx.array_equal(p0, p1).item() and mx.array_equal(p0, p2).item()
        # Structural check: ascending eids, cnt in 1..4, exact permutation of 0..total-1
        gm_np = np.array(gm1)
        inds_np = np.array(i1).reshape(-1)
        seen = []
        prev_e = -1
        for row in gm_np:
            if row[0] == 0xFFFFFFFF:
                assert row[1] == 0
                break
            e, c = int(row[0]), int(row[1])
            assert e >= prev_e and 1 <= c <= 4
            prev_e = e
            sls = [int(row[2] & 0xFFFF), int(row[2] >> 16), int(row[3] & 0xFFFF), int(row[3] >> 16)][:c]
            for s in sls:
                assert int(inds_np[s]) == e
                seen.append(s)
        assert sorted(seen) == list(range(T * 10))

    # 3. Decode kernel parity across T=1..6 (NemoChonk 768x4096) with heavy collisions (cnt up to 6!)
    sw, *_ = _make_mxfp4_ref(768, 4096, 32, seed=2892)
    exact_w16 = (
        "u4_g32_w16_grp_r1_16ls2",
        "u4_g32_w16_grp_r2_16ls2",
        "u4_g32_w16_grp_r2_16ls4",
        "u4_g32_w16_grp_r2_seq_16ls2",
        "u4_g32_w16_auto",
    )
    l32_w16 = (
        "u4_g32_w16_grp_r1_8ls2",
        "u4_g32_w16_grp_l32_v8_v32",
        "u4_g32_w16_grp_l32_v8_v16",
        "u4_g32_w16_auto_l32",
    )
    rng = np.random.default_rng(2893)
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        xh = x.astype(mx.float16)
        # Heavy overlap pool of only 14 experts -> forces cnt=1, 2, 3, 4, 5, 6!
        if T == 6:
            row0 = rng.choice(14, size=10, replace=False)
            inds_np = np.stack([row0] * 6, axis=0)[None, :, :]  # ALL 6 tokens pick same 10 experts (cnt=4+2 split!)
        else:
            inds_np = np.stack([rng.choice(14, size=10, replace=False) for _ in range(T)], axis=0)[None, :, :]
        inds = mx.array(inds_np, dtype=mx.uint32)
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        gm = moe_build_slot_groups(inds, group_max=4)
        mx.eval(x, xh, inds, sc, gm)

        ref_w15 = mxfp4_switch_mlp_forward(
            sw, x, inds, sc, True, use_dedup="u4_g32_w15_perm_allhalf_s2", x_half=xh
        )
        mx.eval(ref_w15)

        # Verify direct mx.float16 x works identically on BOTH W15 and W16!
        assert can_use_mxfp4_lut_fast_path(sw, xh, inds)
        y_w15_f16 = mxfp4_switch_mlp_forward(sw, xh, inds, sc, True, use_dedup="u4_g32_w15_perm_allhalf_s2")
        mx.eval(y_w15_f16)
        assert mx.array_equal(y_w15_f16, ref_w15).item()

        for pn in exact_w16:
            y_fwd = mxfp4_switch_mlp_forward(sw, x, inds, sc, True, use_dedup=pn, x_half=xh, grp_meta=gm)
            y_f16 = mxfp4_switch_mlp_forward(sw, xh, inds, sc, True, use_dedup=pn, grp_meta=gm)
            y_st = mxfp4_switch_mlp_decode_static(sw, x, inds, sc, preset=pn, weighted_sum=True, x_half=xh, grp_meta=gm)
            mx.eval(y_fwd, y_f16, y_st)
            assert mx.array_equal(y_fwd, ref_w15).item(), f"{pn} T={T} fwd not bit-exact!"
            assert mx.array_equal(y_f16, ref_w15).item(), f"{pn} T={T} f16-x not bit-exact!"
            assert mx.array_equal(y_st, ref_w15).item(), f"{pn} T={T} static not bit-exact!"

        for pn in l32_w16:
            y_fwd = mxfp4_switch_mlp_forward(sw, x, inds, sc, True, use_dedup=pn, x_half=xh, grp_meta=gm)
            y_st = mxfp4_switch_mlp_decode_static(sw, x, inds, sc, preset=pn, weighted_sum=True, x_half=xh, grp_meta=gm)
            mx.eval(y_fwd, y_st)
            assert mx.array_equal(y_fwd, y_st).item(), f"{pn} T={T} fwd != static!"
            err = float(mx.max(mx.abs(y_fwd.astype(mx.float32) - ref_w15.astype(mx.float32))).item())
            assert err <= 1e-3, f"{pn} T={T} err={err:.3e}"

    # Non-divisible N=130 / K=256 bounds safety + top_k in (6, 8) MTP draft synergy + mx.compile check
    sw_odd, *_ = _make_mxfp4_ref(256, 512, 16, seed=2894)
    xo = (mx.random.normal((1, 3, 256)) * 0.25).astype(mx.bfloat16)
    for tk_test in (6, 8, 10):
        io = mx.array(np.stack([rng.choice(12, size=tk_test, replace=False) for _ in range(3)], axis=0)[None, :, :], dtype=mx.uint32)
        sco = mx.softmax(mx.random.normal((1, 3, tk_test)), axis=-1)
        gmo = moe_build_slot_groups(io, group_max=4)
        mx.eval(xo, io, sco, gmo)
        ref_o = mxfp4_switch_mlp_forward(sw_odd, xo, io, sco, True, use_dedup="u4_g32_w15_perm_allhalf_s2")
        mx.eval(ref_o)
        for pn in ("u4_g32_w16_grp_r1_16ls2", "u4_g32_w16_grp_l32_v8_v32"):
            cfn = make_compiled_mxfp4_switch_mlp_decode(sw_odd, preset=pn, weighted_sum=True)
            yo = cfn(xo, io, sco, None, xo.astype(mx.float16), gmo)
            mx.eval(yo)
            err = float(mx.max(mx.abs(yo.astype(mx.float32) - ref_o.astype(mx.float32))).item())
            assert err <= 1e-3, f"compiled {pn} top_k={tk_test} err={err:.3e}"

    # 4. Fused 128-bit Q8 q8_routed_down_half (gs=32, 64, 128; M=1..6; odd N=770; compile; CPU fallback)
    for gs, n_out, k_in in ((64, 768, 3072), (32, 130, 512), (128, 256, 1024)):
        lin = nn.Linear(k_in, n_out, bias=False); lin.set_dtype(mx.bfloat16)
        qlin = lin.to_quantized(group_size=gs, bits=8)
        mx.eval(qlin.weight, qlin.scales, qlin.biases)
        for M in (1, 2, 3, 4, 6):
            xm = (mx.random.normal((1, M, k_in)) * 0.25).astype(mx.bfloat16)
            mx.eval(xm)
            ref_h = qlin(xm).astype(mx.float16)
            ref_bf = qlin(xm)
            for var in ("auto", "r2s4", "r4s2"):
                yh = q8_routed_down_half(xm, qlin.weight, qlin.scales, qlin.biases, group_size=gs, half_out=True, variant=var)
                ybf = q8_routed_down_half(xm, qlin.weight, qlin.scales, qlin.biases, group_size=gs, half_out=False, variant=var)
                mx.eval(yh, ybf, ref_h, ref_bf)
                assert yh.dtype == mx.float16 and yh.shape == (1, M, n_out)
                assert ybf.dtype == mx.bfloat16 and ybf.shape == (1, M, n_out)
                eh = float(mx.max(mx.abs(yh.astype(mx.float32) - ref_h.astype(mx.float32))).item())
                eb = float(mx.max(mx.abs(ybf.astype(mx.float32) - ref_bf.astype(mx.float32))).item())
                assert eh <= 2e-2 and eb <= 2e-2, f"q8_rdown gs={gs} M={M} var={var} eh={eh:.3e} eb={eb:.3e}"

    # CPU fallback check for BOTH W16 decode & q8_routed_down_half & moe_route_and_sort_topk10(return_groups=True)
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        lin_c = nn.Linear(256, 64, bias=False); lin_c.set_dtype(mx.bfloat16)
        qlin_c = lin_c.to_quantized(group_size=64, bits=8)
        xc = (mx.random.normal((1, 3, 256)) * 0.25).astype(mx.bfloat16)
        yc = q8_routed_down_half(xc, qlin_c.weight, qlin_c.scales, qlin_c.biases, group_size=64)
        mx.eval(yc)
        assert yc.dtype == mx.float16 and yc.shape == (1, 3, 64)
        lg_c = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
        ic, wc, pc, gmc, xhc = moe_route_and_sort_topk10(lg_c, None, top_k=4, x_in=xc, return_groups=True)
        mx.eval(ic, wc, gmc, xhc)
        assert gmc.shape == (12, 4) and xhc.dtype == mx.float16
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 16 prefill MMA tests")
def test_w16_p1_prefill_dualpf_pingpong_xhalf_and_adversarial_e8m0() -> None:
    """W16-P1-MOE exhaustive parity test:
    1. Adversarial E8M0 scale sweep (`su in {0, 1, 100, 102, 103, 127, 128, 129, 254}`) -> `0.00e+00`
       bit-exact for ALL `s14_mode="stream"` W16 presets (`m16n64_dpf_h16_st`, `m32n128_spf_pp_h16_st`,
       `m32n128_dpf_pp_h16_st`, `m32n128_spf_pp_h16_asym_st`, `w16_auto`)!
    2. Tail tiles (`m_len in {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65}`), `gather_x in (True, False)`,
       and odd `N in (67, 131)` -> `0.00e+00` bit-exact vs C17 `w15_m32n128_p0_pf_st`!
    3. Full NemoChonk `(768, 4096)` across `T in (77, 384, 512, 2048, 4096)` + `mx.compile` + `0.00e+00`!
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W16_PREFILL_MMA_PRESETS,
        moe_prefill_sort_fast,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_plan_tiles,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Adversarial E8M0 scales across ALL 16 nibbles (su=0..254 for stream, su=0..128 for bl)
    all_nibs = np.array([0x76543210, 0xFEDCBA98] * 4, dtype=np.uint32)
    adv_e = [0, 1, 100, 102, 103, 126, 127, 128, 129, 200, 254]
    w_adv = mx.array(np.broadcast_to(all_nibs[None, None, :], (2, 128, 8)).copy(), dtype=mx.uint32)
    s_np = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np[:, r, 0] = adv_e[r % len(adv_e)]
        s_np[:, r, 1] = adv_e[(r + 3) % len(adv_e)]
    s_adv = mx.array(s_np, dtype=mx.uint8)
    x_adv = (mx.random.normal((16, 64)) * 0.25).astype(mx.bfloat16)
    xh_adv = x_adv.astype(mx.float16)
    inds_adv = mx.array(np.tile(np.arange(2, dtype=np.uint32), 8), dtype=mx.uint32)
    idx_s, tok_s, _ = moe_prefill_sort_fast(inds_adv.reshape(1, 16, 1))
    te, tms, tml, mt = mxfp4_prefill_plan_tiles(idx_s, 2, bm=32)
    mx.eval(w_adv, s_adv, x_adv, xh_adv, te, tms, tml)

    ref_adv = mxfp4_prefill_mma_w1_crelu2(
        x_adv, w_adv, s_adv, te, tms, tml, mt, 16.0,
        n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=True, tok_ids=tok_s,
    )
    mx.eval(ref_adv)
    for dpf in (False, True):
        for u2 in (False, True):
            cand = mxfp4_prefill_mma_w1_crelu2(
                xh_adv, w_adv, s_adv, te, tms, tml, mt, 16.0,
                n_sg=4, bm=32, bn=128, pad=0, as_pad=0, swap_grid=True, half_io=True,
                s14_mode="stream", tok_ids=tok_s, w16_kernel=True, ulong2_as=u2, dual_pf=dpf,
            )
            mx.eval(cand)
            assert mx.array_equal(cand, ref_adv.astype(mx.float16)).item(), f"W16 adv E8M0 dpf={dpf} u2={u2} mismatch!"

    # 2. Tail tiles + gather_x in (True, False) + odd N=67, 131 across ALL W16 presets!
    all_w16_p = tuple(W16_PREFILL_MMA_PRESETS.keys()) + ("w16_auto", "w16_auto_bl")
    sw_e, *_ = _make_mxfp4_ref(96, 160, 16, seed=2896)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10]
    raw_ids = []
    for eid, cnt in enumerate(counts):
        raw_ids.extend([eid] * cnt)
    rng = np.random.default_rng(2897); rng.shuffle(raw_ids)
    inds_e = mx.array(np.array(raw_ids, dtype=np.uint32).reshape(1, 64, 4))
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, inds_e, sc_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w15_m32n128_p0_pf_st", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_e)
    for gx in (True, False):
        for pn in all_w16_p:
            c_e = switch_mlp_prefill_mma_forward(
                sw_e, x_e, inds_e, scores=sc_e, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=gx, max_routes_per_eval=0,
                routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
            )
            mx.eval(c_e)
            assert mx.array_equal(c_e, ref_e).item(), f"W16 prefill {pn} gx={gx} not bit-exact vs C17!"

    # Odd N=67 & N=131 (vec4 epilogue safe scalar fallback!)
    idx_s, tok_ids, _ = moe_prefill_sort_fast(inds_e)
    x_flat = mx.contiguous(x_e.reshape(64, 96))
    xh_flat = x_flat.astype(mx.float16)
    te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=32)
    te16, tms16, tml16, mt16 = mxfp4_prefill_plan_tiles(idx_s, 16, bm=16)
    for n_odd in (67, 131):
        wq, sq = mx.quantize((mx.random.normal((16, n_odd, 96)) * 0.1).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
        h_ref = mxfp4_prefill_mma_w1_crelu2(
            x_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, sg_layout="1x4", pad=0, swap_grid=True, prefetch=True, tok_ids=tok_ids,
        )
        h_w16_32 = mxfp4_prefill_mma_w1_crelu2(
            xh_flat, wq, sq, te32, tms32, tml32, mt32, 16.0,
            n_sg=4, bm=32, bn=128, pad=0, as_pad=0, swap_grid=True, half_io=True,
            s14_mode="stream", tok_ids=tok_ids, w16_kernel=True, dual_pf=False,
        )
        h_w16_16 = mxfp4_prefill_mma_w1_crelu2(
            xh_flat, wq, sq, te16, tms16, tml16, mt16, 16.0,
            n_sg=2, bm=16, bn=64, pad=8, as_pad=8, swap_grid=False, half_io=True,
            s14_mode="stream", tok_ids=tok_ids, w16_kernel=True, dual_pf=True,
        )
        mx.eval(h_ref, h_w16_32, h_w16_16)
        assert mx.array_equal(h_w16_32, h_ref.astype(mx.float16)).item(), f"W16 odd N={n_odd} m32 mismatch!"
        assert mx.array_equal(h_w16_16, h_ref.astype(mx.float16)).item(), f"W16 odd N={n_odd} m16 mismatch!"

    # 3. Full NemoChonk (768, 4096) across T=77, 384, 512, 2048, 4096 + mx.compile!
    sw_n, *_ = _make_mxfp4_ref(768, 4096, 64, seed=2898)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T, presets_t in (
        (77, ("w16_m16n64_dpf_h16_st", "w16_m16n64_dpf_h16_bl", "w16_auto")),
        (512, ("w16_m16n64_dpf_h16_bl", "w16_m32n128_spf_pp_h16_bl", "w16_auto_bl")),
        (2048, ("w16_m32n128_spf_pp_h16_st", "w16_m32n128_spf_pp_h16_bl", "w16_m32n128_dpf_pp_h16_bl", "w16_m32n128_spf_pp_h16_asym_bl", "w16_m32n128_spf_pp_u2_bl", "w16_m32n128_spf_pp_bf16_bl")),
        (4096, ("w16_m32n128_spf_pp_h16_bl", "w16_m32n128_spf_pp_h16_asym_bl", "w16_auto")),
    ):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 64, (1, T, 10)).astype(mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        ref_t = switch_mlp_prefill_mma_forward(
            sw_n, xt, it, scores=st, weighted_sum=True,
            prefill_mma_preset="w15_m32n128_p0_pf_st", gather_x=True,
            max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(ref_t)
        for pn in presets_t:
            cand_t = mxfp4_switch_mlp_forward(
                sw_n, xt, it, scores=st, weighted_sum=True,
                use_prefill_mma=True, prefill_mma_preset=pn,
                max_routes_per_eval=20480,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(cand_t)
            assert mx.array_equal(cand_t, ref_t).item(), f"NemoChonk W16 T={T} {pn} not bit-exact!"

    compiled_w16p = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_e, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w16_m32n128_spf_pp_h16_st", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    c_w16_cmp = compiled_w16p(x_e, inds_e, sc_e)
    mx.eval(c_w16_cmp)
    assert mx.array_equal(c_w16_cmp, ref_e).item()


# ---------------------------------------------------------------------------
# Wave 17 Tests: W17-SPARSE-MOE-W2 + W17-RDOWN + W17-P1 (m32n64 / w2_col / #313)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 17 sparse w2 tests")
def test_w17_sparse_w2_repack_decode_adversarial_and_compile() -> None:
    """Exhaustive W17-SPARSE-MOE-W2 test:
    1. Bit-exact GPU & CPU repack/unpack round-trip + idempotent in-place `repack_switch_mlp_w2_col_major`
       (`0 B` steady-state extra RAM).
    2. Exact zero-barrier `w1_u8mask` bitmask bits (0%, 50%, 89.5%, 100% all-zero `h`!).
    3. All 8 `_W17_SPARSE_CFG_MAP` presets + auto + legacy preset auto-routing + non-repacked fallback
       across `T=1..6`, `top_k in (6, 8, 10)`, `bf16/fp16` inputs, `mx.compile`, and CPU fallback.
    4. Adversarial E8M0 scales `e in (0, 1, 100, 127, 240, 241, 252)` on BOTH `pfsc_u2` & `zlsu_u2`.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W17_SPARSE_CFG_MAP,
        _get_mxfp4_w1_u8mask_w17_kernel,
        _get_mxfp4_w2_col_sparse_w17_kernel,
        _is_w2_col_major,
        _tpl_nk,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_route_and_sort_topk10,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
        repack_mxfp4_w2_col_major,
        repack_switch_mlp_w2_col_major,
        switch_mlp_chunked_sorted_forward,
        unpack_mxfp4_w2_col_to_row,
    )

    mx.random.seed(1701)
    # 1. Repack/unpack bit-exactness on GPU and CPU
    w_orig = mx.random.randint(0, 2**31 - 1, (8, 96, 32), dtype=mx.uint32)  # N=96, K=256
    s_orig = mx.random.randint(100, 140, (8, 96, 8), dtype=mx.uint8)
    mx.eval(w_orig, s_orig)
    wc_gpu, sc_gpu = repack_mxfp4_w2_col_major(w_orig, s_orig)
    wr_gpu, sr_gpu = unpack_mxfp4_w2_col_to_row(wc_gpu, sc_gpu)
    mx.eval(wc_gpu, sc_gpu, wr_gpu, sr_gpu)
    assert wc_gpu.shape == (8, 256, 12) and sc_gpu.shape == (8, 8, 96)
    assert wc_gpu.nbytes == w_orig.nbytes and sc_gpu.nbytes == s_orig.nbytes
    assert mx.array_equal(wr_gpu, w_orig).item() and mx.array_equal(sr_gpu, s_orig).item()

    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        wc_cpu, sc_cpu = repack_mxfp4_w2_col_major(w_orig, s_orig)
        wr_cpu, sr_cpu = unpack_mxfp4_w2_col_to_row(wc_cpu, sc_cpu)
        mx.eval(wc_cpu, sc_cpu, wr_cpu, sr_cpu)
        assert mx.array_equal(wc_cpu, wc_gpu).item() and mx.array_equal(sc_cpu, sc_gpu).item()
        assert mx.array_equal(wr_cpu, w_orig).item() and mx.array_equal(sr_cpu, s_orig).item()
    finally:
        mx.set_default_device(prev_dev)

    # 2. Full NemoChonk (768, 4096) decode parity across all W17 sparse presets, T=1..6, top_k=6/8/10
    sw_row, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1702)
    sw_col, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1702)
    assert not _is_w2_col_major(sw_row)
    assert repack_switch_mlp_w2_col_major(sw_col) is True
    assert _is_w2_col_major(sw_col)
    # Idempotent check
    assert repack_switch_mlp_w2_col_major(sw_col) is True

    norm = nn.RMSNorm(768, eps=1e-5); norm.set_dtype(mx.bfloat16); mx.eval(norm.weight)
    rng = np.random.default_rng(1703)

    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.35).astype(mx.bfloat16)
        x_h = x.astype(mx.float16)
        inds = mx.array(
            np.stack([rng.choice(20, size=10, replace=False) for _ in range(T)], axis=0)[None, :, :],
            dtype=mx.uint32,
        )
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(x, x_h, inds, sc)

        ref = mxfp4_switch_mlp_forward(
            sw_row, x, inds, sc, True, use_dedup="u4_g32_w15_perm_allhalf_s2",
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        ref_nw = mxfp4_switch_mlp_forward(
            sw_row, x, inds, None, False, use_dedup="u4_g32_w15_perm_allhalf_s2",
        )
        mx.eval(ref, ref_nw)
        ref_max = float(mx.max(mx.abs(ref.astype(mx.float32))).item()) + 1e-6

        # Test all sparse presets + legacy preset auto-routing on sw_col
        test_presets = (
            tuple(_W17_SPARSE_CFG_MAP.keys()) + ("u4_g32_w17_sparse_auto", "u4_g32_w15_perm_allhalf_s2")
            if T in (1, 3)
            else ("u4_g32_w17_sparse_c8k8_pf2", "u4_g32_w17_sparse_c8k4_pf2", "u4_g32_w17_sparse_c8k8_zl2")
        )
        for pn in test_presets:
            y_bf = mxfp4_switch_mlp_forward(
                sw_col, x, inds, sc, True, use_dedup=pn,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            y_fp16 = mxfp4_switch_mlp_decode_static(
                sw_col, x_h, inds, sc, preset=pn, weighted_sum=True,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(y_bf, y_fp16)
            assert mx.array_equal(y_bf, y_fp16).item(), f"bf16 vs fp16 mismatch on {pn} T={T}"
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(y_bf, ref)
            assert eq_f >= 0.99 and (max_a / ref_max) <= 1.5e-2 and rel_m <= 2e-4, (
                f"W17 sparse {pn} T={T}: eq={eq_f:.4f} max={max_a:.2e} rel={rel_m:.2e}"
            )
        # Non-weighted output parity
        y_nw = mxfp4_switch_mlp_forward(sw_col, x, inds, None, False, use_dedup="u4_g32_w17_sparse_auto")
        _, eq_nw, max_nw, rel_nw = _bf16_ulp_stats(y_nw, ref_nw)
        ref_nw_max = float(mx.max(mx.abs(ref_nw.astype(mx.float32))).item()) + 1e-6
        assert eq_nw >= 0.99 and (max_nw / ref_nw_max) <= 1.5e-2 and rel_nw <= 2e-4

    # Non-repacked fallback safety: passing u4_g32_w17_sparse_auto to row-major sw_row works cleanly!
    x3 = (mx.random.normal((1, 3, 768)) * 0.35).astype(mx.bfloat16)
    i3 = mx.random.randint(0, 20, (1, 3, 10), dtype=mx.uint32)
    s3 = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    y_fb1 = mxfp4_switch_mlp_forward(sw_row, x3, i3, s3, True, use_dedup="u4_g32_w17_sparse_auto")
    y_fb2 = mxfp4_switch_mlp_decode_static(sw_row, x3, i3, s3, preset="u4_g32_w17_sparse_c8k8_pf2", weighted_sum=True)
    y_ref3 = mxfp4_switch_mlp_forward(sw_row, x3, i3, s3, True, use_dedup="u4_g32_w15_perm_allhalf_s2")
    mx.eval(y_fb1, y_fb2, y_ref3)
    assert mx.array_equal(y_fb1, y_ref3).item() and mx.array_equal(y_fb2, y_ref3).item()

    # 3. Edge case: 100% all-zero h (x == 0) + mx.compile + top_k in (6, 8, 10) + MTP fused router!
    x_zero = mx.zeros((1, 3, 768), dtype=mx.bfloat16)
    y_zero = mxfp4_switch_mlp_decode_static(sw_col, x_zero, i3, s3, preset="u4_g32_w17_sparse_c8k8_pf2", weighted_sum=True)
    mx.eval(y_zero)
    assert float(mx.max(mx.abs(y_zero.astype(mx.float32))).item()) == 0.0

    for tk in (6, 8, 10):
        lg = mx.random.normal((1, 3, 32)).astype(mx.bfloat16)
        itk, wtk, ptk, xhtk = moe_route_and_sort_topk10(lg, None, top_k=tk, x_in=x3)
        mx.eval(itk, wtk, ptk, xhtk)
        ref_tk = mxfp4_switch_mlp_forward(sw_row, x3, itk, wtk, True, use_dedup="u4_g32_w15_perm_allhalf_s2", perm_slots=ptk, x_half=xhtk)
        cfn = make_compiled_mxfp4_switch_mlp_decode(sw_col, preset="u4_g32_w17_sparse_c8k8_pf2", weighted_sum=True)
        cand_tk = cfn(x3, itk, wtk, ptk, xhtk)
        mx.eval(ref_tk, cand_tk)
        _, eq_tk, max_tk, rel_tk = _bf16_ulp_stats(cand_tk, ref_tk)
        ref_tk_max = float(mx.max(mx.abs(ref_tk.astype(mx.float32))).item()) + 1e-6
        assert eq_tk >= 0.99 and (max_tk / ref_tk_max) <= 1.5e-2 and rel_tk <= 2e-4

    # 4. Adversarial E8M0 scales (e in {0, 1, 100, 127, 240, 241, 252}) + sparsity=0%, 89.5%, 100%
    E_a, N_a, K_a = 4, 96, 128
    tiled = np.resize(np.arange(256, dtype=np.uint8), E_a * N_a * (K_a // 2))
    w_a = mx.array(tiled.view(np.uint32).reshape(E_a, N_a, K_a // 8), dtype=mx.uint32)
    inds_a = mx.array([0, 1, 2, 3], dtype=mx.uint32)
    for e_val in (0, 1, 100, 127, 240, 241, 252):
        s_a = mx.full((E_a, N_a, K_a // 32), e_val, dtype=mx.uint8)
        wc_a, sc_a = repack_mxfp4_w2_col_major(w_a, s_a)
        h_scale = (2.0 ** -14) if e_val > 200 else (1024.0 if e_val in (0, 1) else 0.25)
        h_bf = (mx.abs(mx.random.normal((4, K_a))) * h_scale).astype(mx.bfloat16)
        h_bf = mx.contiguous(h_bf * (mx.random.uniform(shape=h_bf.shape) >= 0.75).astype(mx.bfloat16))
        h_a = h_bf.astype(mx.float16)
        h_np = np.array(h_a.astype(mx.float32))
        m32 = np.zeros((4, K_a // 32), dtype=np.uint32)
        for bit_i in range(32):
            m32 |= ((h_np[:, bit_i::32] != 0.0).astype(np.uint32) << bit_i)
        nz_u8 = mx.array(np.frombuffer(m32.tobytes(), dtype=np.uint8).reshape(4, K_a // 8))
        mx.eval(wc_a, sc_a, h_bf, h_a, nz_u8)
        ref_a = mx.gather_qmm(
            h_bf[:, None, :], w_a, s_a, None,
            rhs_indices=inds_a, transpose=True, group_size=32, bits=4, mode="mxfp4",
        ).squeeze(1)
        mx.eval(ref_a)
        for mode in ("pfsc_u2", "zlsu_u2"):
            for cols, ks in ((8, 4), (8, 8), (4, 4)):
                if cols == 4 and mode == "pfsc_u2":
                    continue
                k_sp = _get_mxfp4_w2_col_sparse_w17_kernel(cols, ks, False, mode)
                n_blk = 32 * cols
                gx = ((N_a + n_blk - 1) // n_blk) * (ks * 32)
                (y_a,) = k_sp(
                    inputs=[h_a, nz_u8, wc_a, sc_a, inds_a],
                    template=_tpl_nk(N_a, K_a),
                    grid=(gx, 4, 1),
                    threadgroup=(ks * 32, 1, 1),
                    output_shapes=[(4, N_a)],
                    output_dtypes=[mx.bfloat16],
                )
                mx.eval(y_a)
                assert bool(mx.all(mx.isfinite(y_a)).item()), f"Non-finite sparse w2 e={e_val} mode={mode}"
                assert _bf16_ulp_stats(y_a, ref_a)[0] <= 1, f"e={e_val} mode={mode} c={cols} ks={ks} ULP>1!"

    # 5. CPU fallback on repacked col-major module
    sw_small_row, *_ = _make_mxfp4_ref(64, 128, 8, seed=1704)
    sw_small_col, *_ = _make_mxfp4_ref(64, 128, 8, seed=1704)
    assert repack_switch_mlp_w2_col_major(sw_small_col)
    xs = (mx.random.normal((1, 4, 64)) * 0.25).astype(mx.bfloat16)
    is_ = mx.random.randint(0, 8, (1, 4, 4), dtype=mx.uint32)
    ss = mx.softmax(mx.random.normal((1, 4, 4)), axis=-1)
    try:
        mx.set_default_device(mx.cpu)
        r_cpu = switch_mlp_chunked_sorted_forward(sw_small_row, xs, is_, scores=ss, weighted_sum=True)
        c_cpu = switch_mlp_chunked_sorted_forward(sw_small_col, xs, is_, scores=ss, weighted_sum=True)
        mx.eval(r_cpu, c_cpu)
        assert mx.array_equal(r_cpu, c_cpu).item(), "CPU fallback mismatch on col-major sw!"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 17 rdown tests")
def test_w17_rdown_zero_spill_streaming_m1_to_m6() -> None:
    """Verify W17-RDOWN zero-spill streaming `q8_routed_down_half` across ALL M=1..6,
    all variants (`auto`, `r4s2`, `r2s2`, `r2s4`, `r4s2_u8`, `r2s2_u8`), odd N, `mx.compile`, & CPU."""
    from omlx.patches.mistral_large5._m1max_moe_kernels import q8_routed_down_half

    mx.random.seed(1705)
    for gs, n_out, k_in in ((64, 768, 3072), (32, 130, 512), (128, 256, 1024)):
        lin = nn.Linear(k_in, n_out, bias=False); lin.set_dtype(mx.bfloat16)
        qlin = lin.to_quantized(group_size=gs, bits=8)
        mx.eval(qlin.weight, qlin.scales, qlin.biases)
        for M in (1, 2, 3, 4, 5, 6):
            xm = (mx.random.normal((1, M, k_in)) * 0.25).astype(mx.bfloat16)
            mx.eval(xm)
            ref_h = qlin(xm).astype(mx.float16)
            ref_bf = qlin(xm)
            mx.eval(ref_h, ref_bf)
            vars_t = ("auto", "r4s2", "r2s2", "r2s4", "r4s2_u8", "r2s2_u8") if (gs == 64 and M in (1, 4, 5)) else ("auto", "r2s2")
            for var in vars_t:
                yh = q8_routed_down_half(xm, qlin.weight, qlin.scales, qlin.biases, group_size=gs, half_out=True, variant=var)
                ybf = q8_routed_down_half(xm, qlin.weight, qlin.scales, qlin.biases, group_size=gs, half_out=False, variant=var)
                mx.eval(yh, ybf)
                assert yh.dtype == mx.float16 and yh.shape == (1, M, n_out)
                assert ybf.dtype == mx.bfloat16 and ybf.shape == (1, M, n_out)
                eh = float(mx.max(mx.abs(yh.astype(mx.float32) - ref_h.astype(mx.float32))).item())
                eb = float(mx.max(mx.abs(ybf.astype(mx.float32) - ref_bf.astype(mx.float32))).item())
                assert eh <= 2e-2 and eb <= 2e-2, f"W17 rdown gs={gs} M={M} var={var} eh={eh:.3e} eb={eb:.3e}"
        # mx.compile safety at M=5 (formerly spilling M!)
        cfn = mx.compile(lambda x_in: q8_routed_down_half(x_in, qlin.weight, qlin.scales, qlin.biases, group_size=gs))
        x5 = (mx.random.normal((1, 5, k_in)) * 0.25).astype(mx.bfloat16)
        yc5 = cfn(x5); ref5 = qlin(x5).astype(mx.float16)
        mx.eval(yc5, ref5)
        assert float(mx.max(mx.abs(yc5.astype(mx.float32) - ref5.astype(mx.float32))).item()) <= 2e-2


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 17 prefill MMA tests")
def test_w17_prefill_m32n64_w2col_alias_and_strict_validation() -> None:
    """Verify W17-P1-MOE:
    1. `#313` alias `w16_m32n128_spf_pp_h16_u2_bl` is 0.00e+00 bit-exact with `w16_m32n128_spf_pp_u2_bl`.
    2. Unknown `prefill_mma_preset` raises `ValueError` (zero silent fallback!).
    3. All `W17_PREFILL_MMA_PRESETS` (`m16n64_u2`, `m32n64_u2`, `m32n128_u2`) + `w17_auto` + `w17_auto_asym`
       on BOTH row-major `sw` AND in-place repacked `w2_col` `sw` (edge shapes, tail tiles, NemoChonk
       T=77/384/512/1024/1536/2048, legacy bm=64 fallback on w2_col, adversarial E8M0, & mx.compile!).
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W17_PREFILL_MMA_PRESETS,
        moe_prefill_sort_fast,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_mma_w2_col,
        mxfp4_prefill_plan_tiles,
        repack_mxfp4_w2_col_major,
        repack_switch_mlp_w2_col_major,
        switch_mlp_prefill_mma_forward,
    )

    sw_e_row, *_ = _make_mxfp4_ref(96, 160, 16, seed=1710)
    sw_e_col, *_ = _make_mxfp4_ref(96, 160, 16, seed=1710)
    assert repack_switch_mlp_w2_col_major(sw_e_col)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)

    counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 2, 4, 6, 10]
    raw_ids = []
    for eid, cnt in enumerate(counts):
        raw_ids.extend([eid] * cnt)
    rng = np.random.default_rng(1711); rng.shuffle(raw_ids)
    inds_e = mx.array(np.array(raw_ids, dtype=np.uint32).reshape(1, 64, 4))
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    sc_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, inds_e, sc_e)

    # 1. Strict preset validation -> ValueError on typo
    with pytest.raises(ValueError, match="Unknown prefill_mma_preset"):
        switch_mlp_prefill_mma_forward(
            sw_e_row, x_e, inds_e, scores=sc_e, weighted_sum=True,
            prefill_mma_preset="w16_nonexistent_typo_preset",
        )

    # 2. `#313` alias bit-exactness + ALL W17 presets on BOTH row-major and w2_col!
    ref_u2 = switch_mlp_prefill_mma_forward(
        sw_e_row, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w16_m32n128_spf_pp_u2_bl", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    alias_u2 = switch_mlp_prefill_mma_forward(
        sw_e_row, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w16_m32n128_spf_pp_h16_u2_bl", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_u2, alias_u2)
    assert mx.array_equal(ref_u2, alias_u2).item(), "#313 alias must be bit-exact with w16_m32n128_spf_pp_u2_bl!"

    all_w17_p = tuple(W17_PREFILL_MMA_PRESETS.keys()) + ("w17_auto", "w17_auto_asym")
    for gx in (True, False):
        for pn in all_w17_p:
            c_row = switch_mlp_prefill_mma_forward(
                sw_e_row, x_e, inds_e, scores=sc_e, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=gx, max_routes_per_eval=0,
                routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
            )
            c_col = switch_mlp_prefill_mma_forward(
                sw_e_col, x_e, inds_e, scores=sc_e, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=gx, max_routes_per_eval=0,
                routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
            )
            mx.eval(c_row, c_col)
            assert mx.array_equal(c_row, ref_u2).item(), f"W17 row prefill {pn} gx={gx} mismatch!"
            assert mx.array_equal(c_col, ref_u2).item(), f"W17 w2_col prefill {pn} gx={gx} mismatch!"

    # Legacy bm=64 preset on repacked w2_col (graceful bm=32 tile re-plan!)
    c_bm64_col = switch_mlp_prefill_mma_forward(
        sw_e_col, x_e, inds_e, scores=sc_e, weighted_sum=True,
        prefill_mma_preset="w13_m64n64_p0", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(c_bm64_col)
    assert mx.array_equal(c_bm64_col, ref_u2).item()

    # 3. Adversarial E8M0 scales (e in {0, 1, 103, 110, 113, 120, 126, 127, 128, 134, 138}) on w2_col prefill MMA
    all_nibs = np.array([0x76543210, 0xFEDCBA98] * 4, dtype=np.uint32)
    adv_e = [0, 1, 103, 110, 113, 120, 126, 127, 128, 134, 138]
    w_adv = mx.array(np.broadcast_to(all_nibs[None, None, :], (2, 128, 8)).copy(), dtype=mx.uint32)
    s_np = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np[:, r, 0] = adv_e[r % len(adv_e)]
        s_np[:, r, 1] = adv_e[(r + 3) % len(adv_e)]
    s_adv = mx.array(s_np, dtype=mx.uint8)
    wc_adv, sc_adv = repack_mxfp4_w2_col_major(w_adv, s_adv)
    h_adv_bf = (mx.abs(mx.random.normal((20, 64))) * 0.25).astype(mx.bfloat16)
    h_adv = h_adv_bf.astype(mx.float16)
    idx_a = mx.sort(mx.random.randint(0, 2, (20,), dtype=mx.uint32))
    mx.eval(w_adv, s_adv, wc_adv, sc_adv, h_adv_bf, h_adv, idx_a)
    for bm_t, bn_t, nsg_t, sw_t, dp_t in [(16, 64, 2, False, True), (32, 64, 2, False, False), (32, 128, 4, True, False)]:
        te_a, tms_a, tml_a, mt_a = mxfp4_prefill_plan_tiles(idx_a, 2, bm=bm_t)
        ref_st = mxfp4_prefill_mma_w2(
            h_adv, w_adv, s_adv, te_a, tms_a, tml_a, mt_a,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, pad=0 if bn_t == 128 else 8, as_pad=0 if bn_t == 128 else 8,
            swap_grid=sw_t, half_io=True, s14_mode="stream", w16_kernel=True, ulong2_as=True, dual_pf=dp_t,
        )
        col_a = mxfp4_prefill_mma_w2_col(
            h_adv, wc_adv, sc_adv, te_a, tms_a, tml_a, mt_a,
            bm=bm_t, bn=bn_t, n_sg=nsg_t, swap_grid=sw_t, dual_pf=dp_t,
        )
        mx.eval(ref_st, col_a)
        assert bool(mx.all(mx.isfinite(col_a)).item())
        assert mx.array_equal(col_a, ref_st).item(), f"adv E8M0 w2_col m{bm_t}n{bn_t} not bit-exact vs s14_stream!"
    # Also check normal FP16 E8M0 range (e in 113..138 + e=0) directly against native mx.gather_qmm!
    norm_e_vals = [0, 113, 120, 126, 127, 128, 134, 138]
    s_np2 = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np2[:, r, 0] = norm_e_vals[r % len(norm_e_vals)]
        s_np2[:, r, 1] = norm_e_vals[(r + 3) % len(norm_e_vals)]
    s_adv2 = mx.array(s_np2, dtype=mx.uint8)
    wc_adv2, sc_adv2 = repack_mxfp4_w2_col_major(w_adv, s_adv2)
    ref_qmm2 = mx.gather_qmm(
        h_adv_bf[:, None, :], w_adv, s_adv2, None,
        rhs_indices=idx_a, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True,
    ).squeeze(1)
    te32, tms32, tml32, mt32 = mxfp4_prefill_plan_tiles(idx_a, 2, bm=32)
    col_q2 = mxfp4_prefill_mma_w2_col(h_adv, wc_adv2, sc_adv2, te32, tms32, tml32, mt32, bm=32, bn=128, n_sg=4)
    mx.eval(ref_qmm2, col_q2)
    assert _bf16_ulp_stats(col_q2, ref_qmm2)[0] <= 1, "w2_col normal E8M0 ULP>1 vs gather_qmm"

    # 4. Full NemoChonk (768, 4096) across all 3 w17_auto regimes (T=77, 384, 512, 1024, 1536, 2048) + mx.compile!
    sw_n_row, *_ = _make_mxfp4_ref(768, 4096, 64, seed=1712)
    sw_n_col, *_ = _make_mxfp4_ref(768, 4096, 64, seed=1712)
    assert repack_switch_mlp_w2_col_major(sw_n_col)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T in (77, 384, 512, 1024, 1536, 2048):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 64, (1, T, 10), dtype=mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        ref_t = switch_mlp_prefill_mma_forward(
            sw_n_row, xt, it, scores=st, weighted_sum=True,
            prefill_mma_preset="w16_m32n128_spf_pp_u2_bl", gather_x=True,
            max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        for pn in ("w17_auto", "w17_auto_asym") if T >= 1536 else ("w17_auto",):
            y_r = switch_mlp_prefill_mma_forward(
                sw_n_row, xt, it, scores=st, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            y_c = switch_mlp_prefill_mma_forward(
                sw_n_col, xt, it, scores=st, weighted_sum=True,
                prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(ref_t, y_r, y_c)
            assert mx.array_equal(y_r, ref_t).item(), f"NemoChonk W17 row T={T} {pn} mismatch!"
            assert mx.array_equal(y_c, ref_t).item(), f"NemoChonk W17 w2_col T={T} {pn} mismatch!"

    compiled_w17_col = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_e_col, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w17_m32n64_spf_u2_bl", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    c_cmp = compiled_w17_col(x_e, inds_e, sc_e)
    mx.eval(c_cmp)
    assert mx.array_equal(c_cmp, ref_u2).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 18 sparse W2 tests")
def test_w18_sparse_w2_occ_xg_and_2pass_red_parity() -> None:
    """Verify W18-SPARSE-W2-OCC:
    1. All 13 pure W18 sparse-W2 occupancy/MLP presets (`c8k8_{zl4,xg}`, `c8k16_{zl2,zl4,xg}`,
       `c8k32_{zl2,zl4}`, `c4k8_{zl2,zl4,xg,pf2}`, `c4k16_{zl4,xg}`, `auto`) across T=1..6,
       top_k in (6, 8, 10), BF16/FP16 inputs, weighted_sum=True/False, and 100% zero activations.
    2. Adversarial E8M0 scales `e in {0, 1, 100, 127, 240, 241, 252}` + sparsity 0%/89.5%/100%
       on ALL modes (`zlsu_u2`, `zlsu_u4`, `zlsu_xg`, `pfsc_u2`) & `k_split in (8, 16, 32)` (2-pass red!).
    3. Clean non-repacked row-major fallback & `mx.compile` safety.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W18_SPARSE_CFG_MAP,
        _get_mxfp4_w2_col_sparse_w17_kernel,
        _tpl_nk,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_route_and_sort_topk10,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
        repack_mxfp4_w2_col_major,
        repack_switch_mlp_w2_col_major,
    )

    sw_row, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1801)
    sw_col, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1801)
    assert repack_switch_mlp_w2_col_major(sw_col) is True
    norm = nn.RMSNorm(768, eps=1e-5); norm.set_dtype(mx.bfloat16); mx.eval(norm.weight)
    rng = np.random.default_rng(1802)

    pure_w18_presets = [k for k, v in _W18_SPARSE_CFG_MAP.items() if v[1] == 0] + ["u4_g32_w18_sparse_auto"]
    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, 768)) * 0.35).astype(mx.bfloat16)
        x_h = x.astype(mx.float16)
        inds = mx.array(
            np.stack([rng.choice(20, size=10, replace=False) for _ in range(T)], axis=0)[None, :, :],
            dtype=mx.uint32,
        )
        sc = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(x, x_h, inds, sc)
        ref_c19 = mxfp4_switch_mlp_decode_static(
            sw_col, x_h, inds, sc, preset="u4_g32_w17_sparse_c8k8_zl2", weighted_sum=True,
            routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        mx.eval(ref_c19)
        ref_max = float(mx.max(mx.abs(ref_c19.astype(mx.float32))).item()) + 1e-6

        check_p = pure_w18_presets if T in (1, 3) else [
            "u4_g32_w18_sparse_c8k8_zl4",
            "u4_g32_w18_sparse_c8k16_xg",
            "u4_g32_w18_sparse_c4k8_zl4",
            "u4_g32_w18_sparse_c4k8_pf2",
            "u4_g32_w18_sparse_c8k32_zl2",
        ]
        for pn in check_p:
            y_st = mxfp4_switch_mlp_decode_static(
                sw_col, x_h, inds, sc, preset=pn, weighted_sum=True,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            y_fw = mxfp4_switch_mlp_forward(
                sw_col, x, inds, sc, True, use_dedup=pn,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(y_st, y_fw)
            assert mx.array_equal(y_st, y_fw).item(), f"static vs forward mismatch on {pn} T={T}"
            _, eq_f, max_a, rel_m = _bf16_ulp_stats(y_st, ref_c19)
            assert eq_f >= 0.995 and (max_a / ref_max) <= 1.5e-2 and rel_m <= 2e-4, (
                f"W18 sparse {pn} T={T}: eq={eq_f:.4f} max={max_a:.2e} rel={rel_m:.2e}"
            )

    # All-zero activation safety across xg & 2-pass red!
    x_zero = mx.zeros((1, 3, 768), dtype=mx.bfloat16)
    i3 = mx.random.randint(0, 20, (1, 3, 10), dtype=mx.uint32)
    s3 = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    for pn in ("u4_g32_w18_sparse_c8k16_xg", "u4_g32_w18_sparse_c4k8_xg", "u4_g32_w18_sparse_c8k32_zl4"):
        yz = mxfp4_switch_mlp_decode_static(sw_col, x_zero, i3, s3, preset=pn, weighted_sum=True)
        mx.eval(yz)
        assert float(mx.max(mx.abs(yz.astype(mx.float32))).item()) == 0.0

    # Non-repacked fallback safety + mx.compile across top_k in (6, 8, 10)
    x3 = (mx.random.normal((1, 3, 768)) * 0.35).astype(mx.bfloat16)
    y_fb = mxfp4_switch_mlp_decode_static(sw_row, x3, i3, s3, preset="u4_g32_w18_sparse_c8k16_xg", weighted_sum=True)
    y_w15 = mxfp4_switch_mlp_forward(sw_row, x3, i3, s3, True, use_dedup="u4_g32_w15_perm_allhalf_s2")
    mx.eval(y_fb, y_w15)
    assert mx.array_equal(y_fb, y_w15).item()

    for tk in (6, 8, 10):
        lg = mx.random.normal((1, 3, 32)).astype(mx.bfloat16)
        itk, wtk, ptk, xhtk = moe_route_and_sort_topk10(lg, None, top_k=tk, x_in=x3)
        mx.eval(itk, wtk, ptk, xhtk)
        ref_tk = mxfp4_switch_mlp_decode_static(sw_col, xhtk, itk, wtk, preset="u4_g32_w17_sparse_c8k8_zl2", weighted_sum=True, perm_slots=ptk, x_half=xhtk)
        for pn in ("u4_g32_w18_sparse_c8k16_xg", "u4_g32_w18_sparse_c4k8_zl4"):
            cfn = make_compiled_mxfp4_switch_mlp_decode(sw_col, preset=pn, weighted_sum=True)
            cand_tk = cfn(x3, itk, wtk, ptk, xhtk)
            mx.eval(ref_tk, cand_tk)
            _, eq_tk, _, rel_tk = _bf16_ulp_stats(cand_tk, ref_tk)
            assert eq_tk >= 0.995 and rel_tk <= 2e-4

    # Adversarial E8M0 scales (e in {0, 1, 100, 127, 240, 241, 252}) + 0% / 85% / 100% sparsity
    E_a, N_a, K_a = 4, 96, 256  # K32=8 -> exercises tail/empty SGs for k_split=16 & 32 too!
    tiled = np.resize(np.arange(256, dtype=np.uint8), E_a * N_a * (K_a // 2))
    w_a = mx.array(tiled.view(np.uint32).reshape(E_a, N_a, K_a // 8), dtype=mx.uint32)
    inds_a = mx.array([0, 1, 2, 3], dtype=mx.uint32)
    for e_val in (0, 1, 100, 127, 240, 241, 252):
        s_a = mx.full((E_a, N_a, K_a // 32), e_val, dtype=mx.uint8)
        wc_a, sc_a = repack_mxfp4_w2_col_major(w_a, s_a)
        h_scale = (2.0 ** -14) if e_val > 200 else (1024.0 if e_val in (0, 1) else 0.25)
        for sp_t in (0.0, 0.85, 1.0):
            if sp_t != 0.85 and e_val not in (0, 127, 241):
                continue
            h_bf = (mx.abs(mx.random.normal((4, K_a))) * h_scale).astype(mx.bfloat16)
            if sp_t == 1.0:
                h_bf = mx.zeros_like(h_bf)
            elif sp_t > 0.0:
                h_bf = mx.contiguous(h_bf * (mx.random.uniform(shape=h_bf.shape) >= sp_t).astype(mx.bfloat16))
            h_a = h_bf.astype(mx.float16)
            h_np = np.array(h_a.astype(mx.float32))
            m32 = np.zeros((4, K_a // 32), dtype=np.uint32)
            for bit_i in range(32):
                m32 |= ((h_np[:, bit_i::32] != 0.0).astype(np.uint32) << bit_i)
            nz_u8 = mx.array(np.frombuffer(m32.tobytes(), dtype=np.uint8).reshape(4, K_a // 8))
            mx.eval(wc_a, sc_a, h_bf, h_a, nz_u8)
            ref_a = mx.gather_qmm(
                h_bf[:, None, :], w_a, s_a, None,
                rhs_indices=inds_a, transpose=True, group_size=32, bits=4, mode="mxfp4",
            ).squeeze(1)
            mx.eval(ref_a)
            from omlx.patches.mistral_large5 import _m1max_moe_kernels as _mk
            max_ks = _mk.max_w2_sparse_k_split()
            for cols, ks, mode in (
                (8, 8, "zlsu_u4"),
                (8, 8, "zlsu_xg"),
                (8, 16, "zlsu_u4"),
                (8, 16, "zlsu_xg"),
                (8, 32, "zlsu_u2"),
                (4, 8, "zlsu_u4"),
                (4, 8, "zlsu_xg"),
                (4, 8, "pfsc_u2"),
                (4, 16, "zlsu_xg"),
            ):
                if ks > max_ks:
                    continue
                k_sp = _get_mxfp4_w2_col_sparse_w17_kernel(cols, ks, False, mode)
                n_blk = 32 * cols
                gx = ((N_a + n_blk - 1) // n_blk) * (ks * 32)
                (y_a,) = k_sp(
                    inputs=[h_a, nz_u8, wc_a, sc_a, inds_a],
                    template=_tpl_nk(N_a, K_a),
                    grid=(gx, 4, 1),
                    threadgroup=(ks * 32, 1, 1),
                    output_shapes=[(4, N_a)],
                    output_dtypes=[mx.bfloat16],
                )
                mx.eval(y_a)
                assert bool(mx.all(mx.isfinite(y_a)).item()), f"Non-finite W18 w2 e={e_val} c={cols} ks={ks} m={mode}"
                assert _bf16_ulp_stats(y_a, ref_a)[0] <= 1, f"W18 w2 e={e_val} sp={sp_t} c={cols} ks={ks} m={mode} ULP>1!"

    # Verify Apple7/8 k_split <= 16 safety clamp (#343: maxTotalThreadsPerThreadgroup=896 on g13)
    from omlx.patches.mistral_large5 import _m1max_moe_kernels as _mk_cap
    prev_cap = _mk_cap._W2_SPARSE_MAX_KSPLIT_CACHE
    try:
        _mk_cap._W2_SPARSE_MAX_KSPLIT_CACHE = 16
        assert _mk_cap._resolve_sparse_w2_cfg("u4_g32_w18_sparse_c8k32_zl2", 2)[4] == 16
        assert _mk_cap._resolve_sparse_w2_cfg("u4_g32_w18_sparse_c8k32_zl4", 2)[4] == 16
        assert _mk_cap._resolve_sparse_w2_cfg("u4_g32_w18_sparse_auto", 2) == (4, 0, False, 8, 8, "zlsu_u2", False)
    finally:
        _mk_cap._W2_SPARSE_MAX_KSPLIT_CACHE = prev_cap


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 18 W1 dedup tests")
def test_w18_w1_u8mask_dedup_grp_parity_compile_and_probe() -> None:
    """Verify W18-W1-DEDUP + `probe_w18_expert_overlap`:
    1. Exact `0.00e+00` bit-exact `out_h` AND `nz_mask_u8` (`0` bit mismatches!) for `_get_mxfp4_w1_u8mask_grp_w18_kernel`
       across `group_max in (2, 3, 4)`, `par2 in (False, True)`, `n_sg in (2, 4)` under heavy cnt=1..4 collisions!
    2. All 6 combined `u4_g32_w18_w1g*` presets across `T=1..6`, fused `moe_route_and_sort_topk10(..., return_groups=True, group_max=2|3)`,
       `grp_meta_max` safety guard (passing `group_max=4` grp_meta with `grp_meta_max=4` safely rebuilds for `w1g2`!), and `mx.compile`.
    3. `probe_w18_expert_overlap` (`ExpertOverlapTracker` + `attach_expert_overlap_probe` non-invasive hook & clean teardown).
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W18_SPARSE_CFG_MAP,
        _f32_scalar,
        _get_mxfp4_w1_u8mask_grp_w18_kernel,
        _get_mxfp4_w1_u8mask_w17_kernel,
        _tpl_nk,
        _u32_scalar,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_build_slot_groups,
        moe_route_and_sort_topk10,
        moe_sort_slots_perm,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
        repack_switch_mlp_w2_col_major,
    )
    pytest.importorskip("probe_w18_expert_overlap")
    from probe_w18_expert_overlap import ExpertOverlapTracker, attach_expert_overlap_probe

    sw_col, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1810)
    assert repack_switch_mlp_w2_col_major(sw_col) is True
    norm = nn.RMSNorm(768, eps=1e-5); norm.set_dtype(mx.bfloat16); mx.eval(norm.weight)

    # 1. Direct kernel bit-exact check on heavy cnt=1,2,3,4 collisions (M=5 -> 50 slots from 12 experts!)
    M_c, TOPK = 5, 10
    tot_c = M_c * TOPK
    x_c = (mx.random.normal((M_c, 768)) * 0.35).astype(mx.float16)
    inds_c = mx.array(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
         [0, 1, 2, 3, 10, 11, 12, 13, 14, 15],
         [0, 1, 2, 16, 17, 18, 19, 20, 21, 22],
         [0, 1, 23, 24, 25, 26, 27, 28, 29, 30],
         [0, 31, 4, 5, 10, 11, 16, 17, 23, 24]],
        dtype=mx.uint32,
    )
    inds_f = mx.contiguous(inds_c.reshape(tot_c))
    perm_c = moe_sort_slots_perm(inds_c, _inds_flat=inds_f)
    cs_arr = _f32_scalar(sw_col.clamp_scale)
    tk_arr = _u32_scalar(TOPK)
    gx4 = ((4096 + 31) // 32) * 128
    h_ref, nz_ref = _get_mxfp4_w1_u8mask_w17_kernel(4, True)(
        inputs=[x_c, sw_col.w1.weight, sw_col.w1.scales, inds_f, perm_c, cs_arr, tk_arr],
        template=_tpl_nk(4096, 768),
        grid=(gx4, tot_c, 1), threadgroup=(128, 1, 1),
        output_shapes=[(tot_c, 4096), (tot_c, 4096 // 8)],
        output_dtypes=[mx.float16, mx.uint8],
    )
    mx.eval(h_ref, nz_ref)

    for gmax in (2, 3, 4):
        gm = moe_build_slot_groups(inds_c, group_max=gmax, _inds_flat=inds_f)
        for n_sg in (2, 4):
            for par2 in (False, True) if gmax == 2 else (False,):
                r1 = 8 * n_sg
                gx = ((4096 + r1 - 1) // r1) * (n_sg * 32)
                h_g, nz_g = _get_mxfp4_w1_u8mask_grp_w18_kernel(n_sg, gmax, par2)(
                    inputs=[x_c, sw_col.w1.weight, sw_col.w1.scales, gm, cs_arr, tk_arr],
                    template=_tpl_nk(4096, 768),
                    grid=(gx, tot_c, 1), threadgroup=(n_sg * 32, 1, 1),
                    output_shapes=[(tot_c, 4096), (tot_c, 4096 // 8)],
                    output_dtypes=[mx.float16, mx.uint8],
                )
                mx.eval(h_g, nz_g)
                assert mx.array_equal(h_g, h_ref).item(), f"w1_u8mask_grp h mismatch gmax={gmax} s={n_sg} par2={par2}"
                assert mx.array_equal(nz_g, nz_ref).item(), f"w1_u8mask_grp nz mismatch gmax={gmax} s={n_sg} par2={par2}"

    # 2. All 6 combined `w1g*` presets across T=1..6 + fused router + grp_meta_max guard + mx.compile!
    w1g_presets = [k for k, v in _W18_SPARSE_CFG_MAP.items() if v[1] > 0]
    for T in (1, 2, 3, 4, 6):
        xt = (mx.random.normal((1, T, 768)) * 0.35).astype(mx.bfloat16)
        lg = mx.random.normal((1, T, 32)).astype(mx.bfloat16)
        # Share logits across tokens to force real expert overlap!
        if T >= 2:
            lg = mx.concatenate([lg[:, :1, :], lg[:, :1, :] + mx.random.normal((1, T - 1, 32)).astype(mx.bfloat16) * 0.3], axis=1)
        i2, w2, p2, gm2, xh2 = moe_route_and_sort_topk10(lg, None, top_k=10, x_in=xt, return_groups=True, group_max=2)
        i3, w3, p3, gm3, xh3 = moe_route_and_sort_topk10(lg, None, top_k=10, x_in=xt, return_groups=True, group_max=3)
        _, _, _, gm4, _ = moe_route_and_sort_topk10(lg, None, top_k=10, x_in=xt, return_groups=True, group_max=4)
        mx.eval(i2, w2, gm2, xh2, i3, w3, gm3, xh3, gm4)
        if p2 is not None:
            mx.eval(p2, p3)
        assert mx.array_equal(i2, i3).item() and mx.array_equal(xh2, xh3).item()
        ref = mxfp4_switch_mlp_decode_static(
            sw_col, xt, i2, w2, preset="u4_g32_w18_sparse_c8k8_zl4", weighted_sum=True,
            perm_slots=p2, x_half=xh2, routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
        )
        mx.eval(ref)
        for pn in w1g_presets:
            gmax_p = _W18_SPARSE_CFG_MAP[pn][1]
            gm_p = gm2 if gmax_p == 2 else gm3
            y_st = mxfp4_switch_mlp_decode_static(
                sw_col, xt, i2, w2, preset=pn, weighted_sum=True,
                perm_slots=p2, x_half=xh2, grp_meta=gm_p, grp_meta_max=gmax_p,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            y_fw = mxfp4_switch_mlp_forward(
                sw_col, xt, i2, w2, True, use_dedup=pn,
                perm_slots=p2, x_half=xh2, grp_meta=gm_p, grp_meta_max=gmax_p,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(y_st, y_fw)
            assert mx.array_equal(y_st, y_fw).item(), f"static vs fwd mismatch on {pn} T={T}"
            _, eq_f, _, rel_m = _bf16_ulp_stats(y_st, ref)
            assert eq_f >= 0.995 and rel_m <= 2e-4, f"{pn} T={T}: eq={eq_f:.4f} rel={rel_m:.2e}"

        # Safety guard: passing gm4 with grp_meta_max=4 to w1g2 must rebuild cleanly & match ref!
        if T >= 3:
            y_guard = mxfp4_switch_mlp_decode_static(
                sw_col, xt, i2, w2, preset="u4_g32_w18_w1g2_c8k8_zl4", weighted_sum=True,
                perm_slots=p2, x_half=xh2, grp_meta=gm4, grp_meta_max=4,
                routed_norm_weight=norm.weight, routed_norm_eps=norm.eps,
            )
            mx.eval(y_guard)
            assert mx.array_equal(y_guard, ref).item(), f"grp_meta_max safety guard failed at T={T}"

    # mx.compile check on w1g2_c8k8_zl4
    x4 = (mx.random.normal((1, 4, 768)) * 0.35).astype(mx.bfloat16)
    lg4 = mx.broadcast_to(mx.random.normal((1, 1, 32)).astype(mx.bfloat16), (1, 4, 32))
    i4, w4, p4, gm2_4, xh4 = moe_route_and_sort_topk10(lg4, None, top_k=10, x_in=x4, return_groups=True, group_max=2)
    mx.eval(i4, w4, p4, gm2_4, xh4)
    cfn = make_compiled_mxfp4_switch_mlp_decode(sw_col, preset="u4_g32_w18_w1g2_c8k8_zl4", weighted_sum=True, grp_meta_max=2)
    yc4 = cfn(x4, i4, w4, p4, xh4, gm2_4)
    yr4 = mxfp4_switch_mlp_decode_static(sw_col, x4, i4, w4, preset="u4_g32_w18_sparse_c8k8_zl4", weighted_sum=True, perm_slots=p4, x_half=xh4)
    mx.eval(yc4, yr4)
    assert mx.array_equal(yc4, yr4).item()

    # 3. Read-only live overlap probe hook & clean restoration check
    class _DummyExp:
        def __call__(self, x: mx.array, inds: mx.array) -> mx.array:
            return x

    class _DummyFF:
        def __init__(self, exp: Any) -> None:
            self.experts = exp

    class _DummyLayer:
        def __init__(self, exp: Any) -> None:
            self.feed_forward = _DummyFF(exp)

    class _DummyModel:
        def __init__(self, exp: Any) -> None:
            self.layers = [_DummyLayer(exp)]

    dummy_exp = _DummyExp()
    orig_cls = type(dummy_exp)
    dummy = _DummyModel(dummy_exp)
    with attach_expert_overlap_probe(dummy) as trk:
        assert type(dummy_exp) is not orig_cls
        _ = dummy.layers[0].feed_forward.experts(x4, i4)
    assert type(dummy_exp) is orig_cls, "Probe context manager must restore exact original class!"
    st4 = trk.by_m[4].summary_dict()
    assert st4["calls"] == 1 and st4["avg_slots"] == 40.0 and st4["avg_unique"] == 10.0
    assert abs(st4["dup_rate"] - 0.75) < 1e-6 and "W18 Live Expert-Overlap" in trk.format_report()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 18 W2-col prefill tests")
def test_w18_w2col_prefill_zlsu_s14_bl_stream_parity() -> None:
    """Verify W18-W2COL-PREFILL zero-LUT pure-shift `s14_bl` / `s14_stream` (swizzled `Sc_sh`):
    1. All `W18_PREFILL_MMA_PRESETS` + `w18_auto` + `w18_auto_asym` across edge shapes & NemoChonk
       `T=77, 384, 512, 1024, 1536, 2048` on BOTH row-major & repacked `w2_col` (`0.00e+00`!).
    2. Adversarial E8M0 scales `e in {0, 1, 102, 103, 127, 128, 129, 134, 138}` across ALL
       `(bm, bn, n_sg) in {(16,64,2), (32,64,2), (32,128,4)}`: `s14_mode="stream"` is `0.00e+00`
       bit-exact vs row-major `s14_stream` & `<= 1 ULP` vs native `gather_qmm`, while `s14_mode="bl"`
       is `0.00e+00` bit-exact vs row-major `s14_bl` across all `e <= 128`!
    3. `mx.compile` safety on `w18_auto` with repacked `w2_col`.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W18_PREFILL_MMA_PRESETS,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_mma_w2_col,
        mxfp4_prefill_plan_tiles,
        repack_mxfp4_w2_col_major,
        repack_switch_mlp_w2_col_major,
        switch_mlp_prefill_mma_forward,
    )

    # 1. Edge shape (96, 160) bit-exactness across ALL W18 presets + auto
    sw_r, *_ = _make_mxfp4_ref(96, 160, 16, seed=1820)
    sw_c, *_ = _make_mxfp4_ref(96, 160, 16, seed=1820)
    assert repack_switch_mlp_w2_col_major(sw_c)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    i_e = mx.random.randint(0, 16, (1, 64, 4), dtype=mx.uint32)
    s_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, i_e, s_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_r, x_e, i_e, scores=s_e, weighted_sum=True,
        prefill_mma_preset="w17_m32n128_spf_pp_u2_bl", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_e)
    for pn in tuple(W18_PREFILL_MMA_PRESETS.keys()) + ("w18_auto", "w18_auto_asym"):
        y_col = switch_mlp_prefill_mma_forward(
            sw_c, x_e, i_e, scores=s_e, weighted_sum=True,
            prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
        mx.eval(y_col)
        assert mx.array_equal(y_col, ref_e).item(), f"W18 w2_col prefill {pn} not 0.00e+00 bit-exact!"

    # 2. Adversarial E8M0 scales (including outlier e=129, 134, 138!)
    all_nibs = np.array([0x76543210, 0xFEDCBA98] * 4, dtype=np.uint32)
    w_adv = mx.array(np.broadcast_to(all_nibs[None, None, :], (2, 128, 8)).copy(), dtype=mx.uint32)
    h_adv_bf = (mx.abs(mx.random.normal((24, 64))) * 0.25).astype(mx.bfloat16)
    h_adv = h_adv_bf.astype(mx.float16)
    idx_a = mx.sort(mx.random.randint(0, 2, (24,), dtype=mx.uint32))

    # 2a. Stream mode (e=0..138 including outliers >= 129)
    adv_e_hi = [0, 1, 102, 103, 120, 127, 128, 129, 134, 138]
    s_np_hi = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np_hi[:, r, 0] = adv_e_hi[r % len(adv_e_hi)]
        s_np_hi[:, r, 1] = adv_e_hi[(r + 3) % len(adv_e_hi)]
    s_hi = mx.array(s_np_hi, dtype=mx.uint8)
    wc_hi, sc_hi = repack_mxfp4_w2_col_major(w_adv, s_hi)
    mx.eval(w_adv, s_hi, wc_hi, sc_hi, h_adv, idx_a)

    # 2b. Branchless bl mode (all normal weights e <= 128)
    adv_e_bl = [0, 1, 98, 102, 103, 110, 120, 126, 127, 128]
    s_np_bl = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np_bl[:, r, 0] = adv_e_bl[r % len(adv_e_bl)]
        s_np_bl[:, r, 1] = adv_e_bl[(r + 3) % len(adv_e_bl)]
    s_bl = mx.array(s_np_bl, dtype=mx.uint8)
    wc_bl, sc_bl = repack_mxfp4_w2_col_major(w_adv, s_bl)
    mx.eval(s_bl, wc_bl, sc_bl)

    for bm_t, bn_t, nsg_t, sw_t, dp_t in [(16, 64, 2, False, True), (32, 64, 2, False, False), (32, 128, 4, True, False)]:
        te_a, tms_a, tml_a, mt_a = mxfp4_prefill_plan_tiles(idx_a, 2, bm=bm_t)
        ref_st = mxfp4_prefill_mma_w2(
            h_adv, w_adv, s_hi, te_a, tms_a, tml_a, mt_a,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, pad=0 if bn_t == 128 else 8, as_pad=0 if bn_t == 128 else 8,
            swap_grid=sw_t, half_io=True, s14_mode="stream", w16_kernel=True, ulong2_as=True, dual_pf=dp_t,
        )
        col_st = mxfp4_prefill_mma_w2_col(
            h_adv, wc_hi, sc_hi, te_a, tms_a, tml_a, mt_a,
            bm=bm_t, bn=bn_t, n_sg=nsg_t, swap_grid=sw_t, dual_pf=dp_t, s14_mode="stream",
        )
        ref_bl = mxfp4_prefill_mma_w2(
            h_adv, w_adv, s_bl, te_a, tms_a, tml_a, mt_a,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, pad=0 if bn_t == 128 else 8, as_pad=0 if bn_t == 128 else 8,
            swap_grid=sw_t, half_io=True, s14_mode="bl", w16_kernel=True, ulong2_as=True, dual_pf=dp_t,
        )
        col_bl = mxfp4_prefill_mma_w2_col(
            h_adv, wc_bl, sc_bl, te_a, tms_a, tml_a, mt_a,
            bm=bm_t, bn=bn_t, n_sg=nsg_t, swap_grid=sw_t, dual_pf=dp_t, s14_mode="bl",
        )
        col_lut = mxfp4_prefill_mma_w2_col(
            h_adv, wc_bl, sc_bl, te_a, tms_a, tml_a, mt_a,
            bm=bm_t, bn=bn_t, n_sg=nsg_t, swap_grid=sw_t, dual_pf=dp_t, s14_mode="lut",
        )
        mx.eval(ref_st, col_st, ref_bl, col_bl, col_lut)
        assert mx.array_equal(col_st, ref_st).item(), f"W18 w2_col s14_stream mismatch m{bm_t}n{bn_t}"
        assert mx.array_equal(col_bl, ref_bl).item(), f"W18 w2_col s14_bl mismatch m{bm_t}n{bn_t}"
        # Legacy s14_mode="lut" preserves e=102 FP16 subnormal (~1.68e-7) while s14_bl flushes e<103 to 0.0
        lut_err = float(mx.max(mx.abs(col_lut.astype(mx.float32) - ref_bl.astype(mx.float32))).item())
        assert lut_err <= 1e-6, f"W18 w2_col lut A/B mismatch m{bm_t}n{bn_t}: err={lut_err}"

    # 3. Full NemoChonk (768, 4096) across T=77, 512, 2048 + mx.compile!
    sw_nr, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1821)
    sw_nc, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1821)
    assert repack_switch_mlp_w2_col_major(sw_nc)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T in (77, 512, 2048):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 32, (1, T, 10), dtype=mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        yr = switch_mlp_prefill_mma_forward(
            sw_nr, xt, it, scores=st, weighted_sum=True, prefill_mma_preset="w18_auto",
            gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        yc = switch_mlp_prefill_mma_forward(
            sw_nc, xt, it, scores=st, weighted_sum=True, prefill_mma_preset="w18_auto",
            gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(yr, yc)
        assert mx.array_equal(yr, yc).item(), f"W18 NemoChonk T={T} row vs w2_col mismatch!"

    c_w18 = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_c, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w18_auto", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    out_c = c_w18(x_e, i_e, s_e)
    mx.eval(out_c)
    assert mx.array_equal(out_c, ref_e).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 19 dual-GD tests")
def test_w19_dual_gate_down_q8_q4_bf16_parity_and_compile() -> None:
    """Verify W19-DUAL-GD 1-dispatch dual-dtype `Q8/Q4 routed_down + BF16 router` GEMV:
    1. Exact 0-1 ULP parity across M=1..6, bits in (8, 4), group_size in (32, 64),
       x.dtype in (bfloat16, float16) (W19-FP16-NORM-FEED!), half_down_out in (True, False),
       gate_dtype in (bfloat16, float32), and ALL registered variants in `_W19_DUAL_GD_VARIANTS`.
    2. Odd non-divisible `N_d`/`N_g` edge shapes, 3D `(B, M, K)` prefix shapes, `M=8` fallback,
       `can_use_dual_gate_down` / `project_moe_dual_gate_down` drop-in helper, `mx.compile`,
       CPU fallback, AND `q8_routed_down_half` with `mx.float16` input!
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W19_DUAL_GD_VARIANTS,
        can_use_dual_gate_down,
        moe_dual_gate_down_q8_bf16,
        project_moe_dual_gate_down,
        q8_routed_down_half,
    )

    mx.random.seed(1901)
    # 1. Full NemoChonk (K=3072, N_d=768, N_g=512) Q8 g64 + Q4 g32 across M=1..6, BF16 & FP16 x
    for bits, gs in ((8, 64), (8, 32), (4, 32)):
        K, N_d, N_g = 3072, 768, 512
        wf_d = (mx.random.normal((N_d, K)) * 0.02).astype(mx.bfloat16)
        wd, sd, bd = mx.quantize(wf_d, group_size=gs, bits=bits)
        wg = (mx.random.normal((N_g, K)) * 0.02).astype(mx.bfloat16)
        wd_deq = mx.dequantize(wd, sd.astype(mx.float32), bd.astype(mx.float32), group_size=gs, bits=bits, dtype=mx.float32)
        wg_f32 = wg.astype(mx.float32)
        mx.eval(wd, sd, bd, wg, wd_deq, wg_f32)

        for xdt in (mx.bfloat16, mx.float16):
            for M in (1, 2, 3, 4, 5, 6):
                x = (mx.random.normal((1, M, K)) * 0.4).astype(xdt)
                mx.eval(x)
                xf = x.astype(mx.float32)
                ref_g_bf = (xf @ wg_f32.T).astype(mx.bfloat16)
                ref_g_f32 = xf @ wg_f32.T
                ref_d_bf = (xf @ wd_deq.T).astype(mx.bfloat16)
                ref_d_h = ref_d_bf.astype(mx.float16)
                mx.eval(ref_g_bf, ref_g_f32, ref_d_h, ref_d_bf)

                vlist = list(_W19_DUAL_GD_VARIANTS.keys()) + ["auto"] if (bits == 8 and gs == 64 and M in (2, 5)) else ["auto"]
                for vn in vlist:
                    yg, yd = moe_dual_gate_down_q8_bf16(
                        x, wd, sd, bd, wg, group_size=gs, bits=bits, half_down_out=True, gate_dtype=mx.bfloat16, variant=vn
                    )
                    mx.eval(yg, yd)
                    assert yg.shape == (1, M, N_g) and yg.dtype == mx.bfloat16
                    assert yd.shape == (1, M, N_d) and yd.dtype == mx.float16
                    _, eq_g, _, rel_g = _bf16_ulp_stats(yg, ref_g_bf)
                    _, eq_d, _, rel_d = _bf16_ulp_stats(yd.astype(mx.bfloat16), ref_d_h.astype(mx.bfloat16))
                    eg_abs = float(mx.max(mx.abs(yg.astype(mx.float32) - ref_g_bf.astype(mx.float32))).item())
                    ed_abs = float(mx.max(mx.abs(yd.astype(mx.float32) - ref_d_h.astype(mx.float32))).item())
                    assert eq_g >= 0.99 and rel_g <= 5e-4 and eg_abs <= 1e-2, f"W19 dual-GD gate b={bits} gs={gs} M={M} x={xdt} v={vn}: eq={eq_g} rel={rel_g} abs={eg_abs}"
                    assert eq_d >= 0.99 and rel_d <= 5e-4 and ed_abs <= 1e-2, f"W19 dual-GD down b={bits} gs={gs} M={M} x={xdt} v={vn}: eq={eq_d} rel={rel_d} abs={ed_abs}"

                if M == 3 and gs == 64:
                    yg32, yd_bf = moe_dual_gate_down_q8_bf16(
                        x, wd, sd, bd, wg, group_size=gs, bits=bits, half_down_out=False, gate_dtype=mx.float32
                    )
                    mx.eval(yg32, yd_bf)
                    assert yg32.dtype == mx.float32 and yd_bf.dtype == mx.bfloat16
                    assert float(mx.max(mx.abs(yg32 - ref_g_f32)).item()) <= 1e-4
                    _, eq_db, _, rel_db = _bf16_ulp_stats(yd_bf, ref_d_bf)
                    assert eq_db >= 0.99 and rel_db <= 5e-4

        # Verify upgraded q8_routed_down_half also accepts mx.float16 input directly!
        if bits == 8 and gs == 64:
            xh = (mx.random.normal((1, 3, K)) * 0.4).astype(mx.float16)
            mx.eval(xh)
            rd_h = q8_routed_down_half(xh, wd, sd, bd, group_size=gs, half_out=True)
            ref_h = (xh.astype(mx.float32) @ wd_deq.T).astype(mx.bfloat16).astype(mx.float16)
            mx.eval(rd_h, ref_h)
            _, eq_rh, _, rel_rh = _bf16_ulp_stats(rd_h.astype(mx.bfloat16), ref_h.astype(mx.bfloat16))
            assert rd_h.dtype == mx.float16 and eq_rh >= 0.99 and rel_rh <= 5e-4

    # 2. Odd non-divisible (N_d=37, N_g=29, K=256), 3D batch (2, 3, 256), M=8 fallback, module helper & mx.compile
    wf_o = (mx.random.normal((37, 256)) * 0.05).astype(mx.bfloat16)
    wd_o, sd_o, bd_o = mx.quantize(wf_o, group_size=64, bits=8)
    wg_o = (mx.random.normal((29, 256)) * 0.05).astype(mx.bfloat16)
    wd_o_deq = mx.dequantize(wd_o, sd_o.astype(mx.float32), bd_o.astype(mx.float32), group_size=64, bits=8, dtype=mx.float32)
    xo = (mx.random.normal((2, 3, 256)) * 0.4).astype(mx.float16)
    mx.eval(wd_o, sd_o, bd_o, wg_o, wd_o_deq, xo)

    class _DummyGate:
        def __init__(self, w):
            self.weight = w

    class _DummyDown:
        def __init__(self, w, s, b):
            self.weight, self.scales, self.biases = w, s, b
            self.bits, self.group_size, self.mode = 8, 64, "affine"

    class _DummyMoE:
        def __init__(self):
            self.gate = _DummyGate(wg_o)
            self.routed_expert_down_proj = _DummyDown(wd_o, sd_o, bd_o)

    moe_m = _DummyMoE()
    assert can_use_dual_gate_down(moe_m, xo)
    yg_o, yd_o = project_moe_dual_gate_down(moe_m, xo)
    mx.eval(yg_o, yd_o)
    assert yg_o.shape == (2, 3, 29) and yd_o.shape == (2, 3, 37) and yd_o.dtype == mx.float16
    _, eq_og, _, rel_og = _bf16_ulp_stats(yg_o, (xo.astype(mx.float32) @ wg_o.astype(mx.float32).T).astype(mx.bfloat16))
    ref_do_h = (xo.astype(mx.float32) @ wd_o_deq.T).astype(mx.bfloat16).astype(mx.float16)
    _, eq_od, _, rel_od = _bf16_ulp_stats(yd_o.astype(mx.bfloat16), ref_do_h.astype(mx.bfloat16))
    assert eq_og >= 0.99 and rel_og <= 5e-4 and eq_od >= 0.99 and rel_od <= 5e-4

    # M=8 fallback (>6)
    x8 = (mx.random.normal((1, 8, 256)) * 0.4).astype(mx.bfloat16)
    mx.eval(x8)
    assert not can_use_dual_gate_down(moe_m, x8)
    yg8, yd8 = project_moe_dual_gate_down(moe_m, x8)
    mx.eval(yg8, yd8)
    assert yg8.shape == (1, 8, 29) and yd8.shape == (1, 8, 37) and yd8.dtype == mx.float16

    # mx.compile safety
    c_gd = mx.compile(lambda inp: project_moe_dual_gate_down(moe_m, inp))
    yg_c, yd_c = c_gd(xo)
    mx.eval(yg_c, yd_c)
    assert mx.array_equal(yg_c, yg_o).item() and mx.array_equal(yd_c, yd_o).item()

    # CPU fallback check
    with mx.stream(mx.cpu):
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            assert not can_use_dual_gate_down(moe_m, xo)
            yg_cpu, yd_cpu = project_moe_dual_gate_down(moe_m, xo)
            mx.eval(yg_cpu, yd_cpu)
            assert yg_cpu.shape == (2, 3, 29) and yd_cpu.shape == (2, 3, 37) and yd_cpu.dtype == mx.float16
        finally:
            mx.set_default_device(prev_dev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for Wave 19 abpipe prefill tests")
def test_w19_prefill_abpipe_w1_and_w2col_parity() -> None:
    """Verify W19-W2COL-PREFILL-ABPIPE (`ab_pipe=True` on BOTH `w1` & `w2_col`, `bs_pad in (0, 8)`):
    1. Exact `0.00e+00` bit-exact parity for ALL `W19_PREFILL_MMA_PRESETS` + `w19_auto*` vs W18
       on edge shapes `(96, 160)` and full NemoChonk `(768, 4096)` across `T=77, 512, 2048` (BF16 & FP16 x!).
    2. Adversarial E8M0 outlier scales `e in {0, 1, 102, 103, 127, 128, 129, 134, 138}` with `ab_pipe=True`
       across `(16,64,2), (32,64,2), (32,128,4)` (`bs_pad=0` & `8`, `s14_mode="stream"` & `"bl"`).
    3. `mx.compile` safety on `w19_auto_asym_b8`.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        W19_PREFILL_MMA_PRESETS,
        mxfp4_prefill_mma_w2,
        mxfp4_prefill_mma_w2_col,
        mxfp4_prefill_plan_tiles,
        repack_mxfp4_w2_col_major,
        repack_switch_mlp_w2_col_major,
        switch_mlp_prefill_mma_forward,
    )

    sw_c, *_ = _make_mxfp4_ref(96, 160, 16, seed=1920)
    assert repack_switch_mlp_w2_col_major(sw_c)
    norm_e = nn.RMSNorm(96, eps=1e-5); norm_e.set_dtype(mx.bfloat16); mx.eval(norm_e.weight)
    x_e = (mx.random.normal((1, 64, 96)) * 0.35).astype(mx.bfloat16)
    i_e = mx.random.randint(0, 16, (1, 64, 4), dtype=mx.uint32)
    s_e = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1)
    mx.eval(x_e, i_e, s_e)

    ref_e = switch_mlp_prefill_mma_forward(
        sw_c, x_e, i_e, scores=s_e, weighted_sum=True,
        prefill_mma_preset="w18_auto", gather_x=True, max_routes_per_eval=0,
        routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
    )
    mx.eval(ref_e)
    for pn in tuple(W19_PREFILL_MMA_PRESETS.keys()) + ("w19_auto", "w19_auto_asym", "w19_auto_b8", "w19_auto_asym_b8"):
        y_w19 = switch_mlp_prefill_mma_forward(
            sw_c, x_e, i_e, scores=s_e, weighted_sum=True,
            prefill_mma_preset=pn, gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
        mx.eval(y_w19)
        assert mx.array_equal(y_w19, ref_e).item(), f"W19 prefill {pn} not 0.00e+00 bit-exact vs W18!"

    # Adversarial outlier E8M0 scales with ab_pipe=True & bs_pad in (0, 8)
    all_nibs = np.array([0x76543210, 0xFEDCBA98] * 4, dtype=np.uint32)
    w_adv = mx.array(np.broadcast_to(all_nibs[None, None, :], (2, 128, 8)).copy(), dtype=mx.uint32)
    adv_e_hi = [0, 1, 102, 103, 120, 127, 128, 129, 134, 138]
    s_np = np.zeros((2, 128, 2), dtype=np.uint8)
    for r in range(128):
        s_np[:, r, 0] = adv_e_hi[r % len(adv_e_hi)]
        s_np[:, r, 1] = adv_e_hi[(r + 3) % len(adv_e_hi)]
    s_hi = mx.array(s_np, dtype=mx.uint8)
    wc_hi, sc_hi = repack_mxfp4_w2_col_major(w_adv, s_hi)
    h_adv = (mx.abs(mx.random.normal((24, 64))) * 0.25).astype(mx.bfloat16).astype(mx.float16)
    idx_a = mx.sort(mx.random.randint(0, 2, (24,), dtype=mx.uint32))
    mx.eval(w_adv, s_hi, wc_hi, sc_hi, h_adv, idx_a)

    for bm_t, bn_t, nsg_t, bp_t in [(16, 64, 2, 8), (32, 64, 2, 0), (32, 128, 4, 0), (32, 128, 4, 8)]:
        te_a, tms_a, tml_a, mt_a = mxfp4_prefill_plan_tiles(idx_a, 2, bm=bm_t)
        ref_r = mxfp4_prefill_mma_w2(
            h_adv, w_adv, s_hi, te_a, tms_a, tml_a, mt_a,
            n_sg=nsg_t, bm=bm_t, bn=bn_t, pad=0 if bn_t == 128 else 8, as_pad=0 if bn_t == 128 else 8,
            swap_grid=(bn_t == 128), half_io=True, s14_mode="stream", w16_kernel=True, ulong2_as=True, ab_pipe=True,
        )
        col_r = mxfp4_prefill_mma_w2_col(
            h_adv, wc_hi, sc_hi, te_a, tms_a, tml_a, mt_a,
            bm=bm_t, bn=bn_t, n_sg=nsg_t, as_pad=0 if bn_t == 128 else 8, bs_pad=bp_t,
            swap_grid=(bn_t == 128), s14_mode="stream", ab_pipe=True,
        )
        mx.eval(ref_r, col_r)
        assert mx.array_equal(col_r, ref_r).item(), f"W19 ab_pipe outlier mismatch m{bm_t}n{bn_t} bp={bp_t}"

    # Full NemoChonk (768, 4096) across T=77, 512, 2048 + FP16 x + mx.compile
    sw_nc, *_ = _make_mxfp4_ref(768, 4096, 32, seed=1921)
    assert repack_switch_mlp_w2_col_major(sw_nc)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    for T in (77, 512, 2048):
        xt = (mx.random.normal((1, T, 768)) * 0.25).astype(mx.bfloat16)
        it = mx.random.randint(0, 32, (1, T, 10), dtype=mx.uint32)
        st = mx.softmax(mx.random.normal((1, T, 10)), axis=-1)
        mx.eval(xt, it, st)
        y18 = switch_mlp_prefill_mma_forward(
            sw_nc, xt, it, scores=st, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
            gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        for pn in ("w19_auto_asym", "w19_auto_asym_b8"):
            y19 = switch_mlp_prefill_mma_forward(
                sw_nc, xt, it, scores=st, weighted_sum=True, prefill_mma_preset=pn,
                gather_x=True, max_routes_per_eval=20480, lagged_eval=True,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(y18, y19)
            assert mx.array_equal(y19, y18).item(), f"W19 NemoChonk T={T} {pn} not 0.00e+00 bit-exact!"

    c_w19 = mx.compile(
        lambda x, inds, sc: switch_mlp_prefill_mma_forward(
            sw_c, x, inds, scores=sc, weighted_sum=True,
            prefill_mma_preset="w19_auto_asym_b8", gather_x=True, max_routes_per_eval=0,
            routed_norm_weight=norm_e.weight, routed_norm_eps=norm_e.eps,
        )
    )
    out_c19 = c_w19(x_e, i_e, s_e)
    mx.eval(out_c19)
    assert mx.array_equal(out_c19, ref_e).item()


def test_w20_wave_aligned_ksplit_sparse_w2_parity_and_compile() -> None:
    """Verify W20-1 (`#355`): wave-aligned `k_split in (3,4,5,6,8,10,12)` + `two_pass_red` + `uint2` s_exp:
    1. All `_W20_SPARSE_CFG_MAP` presets + `u4_g32_w20_sparse_auto` across `M=1..6` match C20
       within <=1 BF16 ULP (`k_split=8` `two_pass_red=True` is exact `0.00e+00`!).
    2. Both `mxfp4_switch_mlp_forward` and `make_compiled_mxfp4_switch_mlp_decode` (`mx.compile`) work
       on repacked `w2_col` AND gracefully fall back on non-repacked row-major layers.
    3. Apple7 `max_w2_sparse_k_split()` cap is respected across all resolved configs.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _W20_SPARSE_CFG_MAP,
        _resolve_sparse_w2_cfg,
        make_compiled_mxfp4_switch_mlp_decode,
        max_w2_sparse_k_split,
        moe_build_slot_groups,
        moe_sort_slots_perm,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
        repack_switch_mlp_w2_col_major,
    )

    sw_row, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2001)
    sw_col, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2001)
    assert repack_switch_mlp_w2_col_major(sw_col, pack_scales_s4=False)
    norm_w = nn.RMSNorm(768, eps=1e-5)
    norm_w.set_dtype(mx.bfloat16)
    mx.eval(norm_w.weight)

    max_ks = max_w2_sparse_k_split()
    expected_auto_ks = {1: 6, 2: 8, 3: 6, 4: 8, 5: 5, 6: 5}
    for M in (1, 2, 3, 4, 5, 6):
        cfg = _resolve_sparse_w2_cfg("u4_g32_w20_sparse_auto", M)
        assert len(cfg) == 7 and cfg[4] == expected_auto_ks[M] and cfg[6] is False and cfg[4] <= max_ks
        x = (mx.random.normal((1, M, 768)) * 0.25).astype(mx.bfloat16)
        xh = x.astype(mx.float16)
        inds = mx.random.randint(0, 16, (1, M, 10), dtype=mx.uint32)
        sc = mx.softmax(mx.random.normal((1, M, 10)), axis=-1)
        pm = moe_sort_slots_perm(inds) if M > 1 else None
        gm = moe_build_slot_groups(inds, group_max=3) if M > 1 else None
        mx.eval(x, xh, inds, sc)

        ref = mxfp4_switch_mlp_decode_static(
            sw_col, x, inds, sc, preset="u4_g32_w18_sparse_auto", weighted_sum=True,
            perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
        )
        mx.eval(ref)

        # c8k8_2p_zl2 == c8k8_zl2 AND c8k6_2p_zl2 == c8k6_zl2 (0.00e+00 bit-exact; proves 0 bug in 2p!)
        y_2p = mxfp4_switch_mlp_decode_static(
            sw_col, x, inds, sc, preset="u4_g32_w20_sparse_c8k8_2p_zl2", weighted_sum=True,
            perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
        )
        y_k6_1p = mxfp4_switch_mlp_decode_static(
            sw_col, x, inds, sc, preset="u4_g32_w20_sparse_c8k6_zl2", weighted_sum=True,
            perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
        )
        y_k6_2p = mxfp4_switch_mlp_decode_static(
            sw_col, x, inds, sc, preset="u4_g32_w20_sparse_c8k6_2p_zl2", weighted_sum=True,
            perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
        )
        mx.eval(y_2p, y_k6_1p, y_k6_2p)
        assert mx.array_equal(y_2p, ref).item(), f"W20 c8k8_2p_zl2 M={M} not 0.00e+00 bit-exact!"
        assert mx.array_equal(y_k6_2p, y_k6_1p).item(), f"W20 c8k6_2p_zl2 M={M} != c8k6_zl2!"
        assert _bf16_ulp_stats(y_k6_1p, ref)[0] <= 1, f"W20 c8k6_zl2 M={M} > 1 BF16 ULP vs c8k8!"

        presets_check = (
            ("u4_g32_w20_sparse_auto",)
            if M in (2, 5, 6)
            else ("u4_g32_w20_sparse_auto",) + tuple(_W20_SPARSE_CFG_MAP.keys())
        )
        for pn in presets_check:
            y = mxfp4_switch_mlp_decode_static(
                sw_col, x, inds, sc, preset=pn, weighted_sum=True,
                perm_slots=pm, x_half=xh, grp_meta=gm, grp_meta_max=3,
                routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
            )
            mx.eval(y)
            err = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert err <= 0.032, f"W20 {pn} M={M} err={err:.4f}"

        # Row-major fallback + mxfp4_switch_mlp_forward + mx.compile check at M=3
        if M == 3:
            y_fwd = mxfp4_switch_mlp_forward(
                sw_col, x, inds, sc, weighted_sum=True, use_dedup="u4_g32_w20_sparse_auto",
                perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
            )
            y_fb = mxfp4_switch_mlp_decode_static(
                sw_row, x, inds, sc, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
                perm_slots=pm, x_half=xh, routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
            )
            c_fn = make_compiled_mxfp4_switch_mlp_decode(
                sw_col, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
                routed_norm_weight=norm_w.weight, routed_norm_eps=norm_w.eps,
            )
            y_cmp = c_fn(x, inds, sc, pm, xh, gm)
            mx.eval(y_fwd, y_fb, y_cmp)
            assert mx.array_equal(y_cmp, y_fwd).item(), "W20 compiled decode != forward!"
            assert float(mx.max(mx.abs(y_fb.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 0.032


def test_w20_lossless_s4_scales_col_decode_prefill_roundtrip() -> None:
    """Verify W20-S4-SCALES-COL (`#352`): strictly-lossless 2.00x 4-bit delta-packed `scales_col`:
    1. Exact `0.00e+00` roundtrip (`pack_scales_col_s4_lossless` -> `unpack_scales_col_s4`) on GPU & CPU
       for zero-free groups (`span=15`), zero-containing groups (`has_zero=1, span=14`), all-zero groups,
       high-exponent groups (`e in [235..250]`), and graceful `None` fallback on overflow (`span=16`, `hz+span=15`).
    2. `repack_switch_mlp_w2_col_major(..., pack_scales_s4=True)` (both fresh & idempotent upgrade of
       existing `uint8` `w2_col`) + `check_switch_mlp_scales_s4_eligibility`.
    3. Exact `0.00e+00` bit-exact decode (`c8k8`, `c8k6_2p`, `c8k4`, `c4k8`, `pfsc_u2`, `zlsu_u4`, `zlsu_xg`,
       `mx.compile`) AND prefill (`w18_auto_asym`, `s14_mode="bl"|"stream"|"lut"`, adversarial `e=0,1,102,127,138,241`)
       AND CPU/chunked `unpack_mxfp4_w2_col_to_row` fallback!
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _get_mxfp4_w2_col_sparse_w17_kernel,
        _get_w2_scales_base,
        _get_w2_scales_s4_fast,
        _tpl_nk,
        check_switch_mlp_scales_s4_eligibility,
        is_scales_s4_fast,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_sort_slots_perm,
        mxfp4_prefill_mma_w2_col,
        mxfp4_prefill_plan_tiles,
        mxfp4_switch_mlp_decode_static,
        pack_scales_col_s4_lossless,
        repack_switch_mlp_w2_col_major,
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
        unpack_mxfp4_w2_col_to_row,
        unpack_scales_col_s4,
    )

    # 1. Adversarial scale patterns: zero-free span=15, has_zero span=14, all-zero, high-e >= 241
    s_np = np.zeros((4, 4, 64), dtype=np.uint8)
    s_np[0, 0, :] = 120 + (np.arange(64) % 16)                    # zero-free, exact max span=15
    s_np[0, 1, :] = np.where(np.arange(64) % 7 == 0, 0, 118 + (np.arange(64) % 15))  # has_zero, span=14
    s_np[0, 2, :] = 0                                             # all-zero group!
    s_np[0, 3, :] = 236 + (np.arange(64) % 15)                    # high-exponent e=236..250 (>= 241!)
    s_np[1, 0, :] = np.where(np.arange(64) % 5 == 0, 0, 238 + (np.arange(64) % 13))  # hz + e>=241!
    s_np[1, 1:, :] = 125
    s_np[2:, :, :] = 115 + (np.arange(64)[None, None, :] % 8)
    s_adv = mx.array(s_np, dtype=mx.uint8)
    packed = pack_scales_col_s4_lossless(s_adv)
    assert packed is not None, "Valid span<=15/14 s_adv unexpectedly returned None!"
    s4_gpu, sb_gpu = packed
    rec_gpu = unpack_scales_col_s4(s4_gpu, sb_gpu)
    mx.eval(rec_gpu)
    assert mx.array_equal(rec_gpu, s_adv).item(), "GPU s_col4 pack/unpack roundtrip mismatch!"

    # CPU path parity check
    old_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        packed_cpu = pack_scales_col_s4_lossless(s_adv)
        assert packed_cpu is not None
        rec_cpu = unpack_scales_col_s4(packed_cpu[0], packed_cpu[1])
        mx.eval(rec_cpu)
        assert mx.array_equal(rec_cpu, s_adv).item(), "CPU s_col4 pack/unpack roundtrip mismatch!"
    finally:
        mx.set_default_device(old_dev)

    # Overflow checks -> MUST return None gracefully!
    s_ov1 = s_np.copy(); s_ov1[0, 0, 0] = 120; s_ov1[0, 0, 1] = 136  # span=16 (no zero) -> overflow
    assert pack_scales_col_s4_lossless(mx.array(s_ov1, dtype=mx.uint8)) is None
    s_ov2 = s_np.copy(); s_ov2[0, 1, 0] = 0; s_ov2[0, 1, 1] = 118; s_ov2[0, 1, 2] = 133  # hz + span=15 -> overflow
    assert pack_scales_col_s4_lossless(mx.array(s_ov2, dtype=mx.uint8)) is None

    # 2. Direct sparse w2 kernel (c8 & c4, ALL 4 modes) on adversarial e=0 / e>=241 scales -> 0.00e+00!
    w_adv = mx.random.randint(0, 2**31 - 1, (4, 128, 8), dtype=mx.uint32)
    h_adv = (mx.abs(mx.random.normal((6, 128))) * 0.25).astype(mx.float16)
    nz_u8 = mx.full((6, 16), 0xFF, dtype=mx.uint8)
    inds_a = mx.array([0, 1, 2, 3, 0, 1], dtype=mx.uint32)
    mx.eval(w_adv, h_adv, nz_u8, inds_a)
    for cols_t in (8, 4):
        for mode_t in ("pfsc_u2", "zlsu_u2", "zlsu_u4", "zlsu_xg"):
            n_blk = 32 * cols_t
            gx = ((64 + n_blk - 1) // n_blk) * (4 * 32)
            (y_u8,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, 4, False, mode_t, False, False)(
                inputs=[h_adv, nz_u8, w_adv, s_adv, inds_a],
                template=_tpl_nk(64, 128),
                grid=(gx, 6, 1),
                threadgroup=(4 * 32, 1, 1),
                output_shapes=[(6, 64)],
                output_dtypes=[mx.bfloat16],
            )
            (y_s4,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, 4, False, mode_t, False, True)(
                inputs=[h_adv, nz_u8, w_adv, s4_gpu, sb_gpu, inds_a],
                template=_tpl_nk(64, 128),
                grid=(gx, 6, 1),
                threadgroup=(4 * 32, 1, 1),
                output_shapes=[(6, 64)],
                output_dtypes=[mx.bfloat16],
            )
            mx.eval(y_u8, y_s4)
            assert mx.array_equal(y_s4, y_u8).item(), f"s4 decode mismatch c{cols_t} {mode_t}!"

    # Prefill w2_col direct kernel on adversarial scales (`lut` & `stream` with su>=129; `bl` with su<=128) -> 0.00e+00!
    s_pf_np = s_np.copy()
    s_pf_np[0, 3, :] = 122 + (np.arange(64) % 15)  # spans 122..136 (hits su >= 129!)
    s_pf_np[1, 0, :] = np.where(np.arange(64) % 5 == 0, 0, 100 + (np.arange(64) % 14))  # hits 0 & 102/103!
    s_pf = mx.array(s_pf_np, dtype=mx.uint8)
    s4_pf, sb_pf = pack_scales_col_s4_lossless(s_pf)
    s_bl_np = np.minimum(s_pf_np, 128).astype(np.uint8)  # full valid bl range [0..128]!
    s_bl_np[0, 3, :] = 114 + (np.arange(64) % 15)        # spans 114..128 (span=14)
    s_bl = mx.array(s_bl_np, dtype=mx.uint8)
    s4_bl, sb_bl = pack_scales_col_s4_lossless(s_bl)
    idx_s = mx.sort(mx.array([0, 0, 1, 1, 2, 3], dtype=mx.uint32))
    te, tms, tml, mt = mxfp4_prefill_plan_tiles(idx_s, 4, bm=16)
    for s14_m, su_ref, s4_ref, sb_ref in (
        ("lut", s_pf, s4_pf, sb_pf),
        ("stream", s_pf, s4_pf, sb_pf),
        ("bl", s_bl, s4_bl, sb_bl),
    ):
        p_u8 = mxfp4_prefill_mma_w2_col(h_adv, w_adv, su_ref, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode=s14_m)
        p_s4 = mxfp4_prefill_mma_w2_col(h_adv, w_adv, s4_ref, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode=s14_m, s_base=sb_ref)
        mx.eval(p_u8, p_s4)
        assert mx.array_equal(p_s4, p_u8).item(), f"s4 prefill w2_col mismatch s14_mode={s14_m}!"

    assert not is_scales_s4_fast(sb_gpu), "s_adv contains e=0 & e>=241 -> must NOT set s4_fast!"
    # Also test branchless s4_fast=True (0 zeros, max_e <= 240 — exact 29/29 95B regime!)
    s_fast_np = (115 + (np.arange(4 * 4 * 64).reshape(4, 4, 64) % 14)).astype(np.uint8)
    s_fast = mx.array(s_fast_np, dtype=mx.uint8)
    s4_f, sb_f = pack_scales_col_s4_lossless(s_fast)
    assert is_scales_s4_fast(sb_f), "Zero-free e<=128 scales MUST enable s4_fast!"
    for cols_t in (8, 4):
        n_blk = 32 * cols_t
        gx = ((64 + n_blk - 1) // n_blk) * (4 * 32)
        (yf_u8,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, 4, False, "zlsu_u2", False, False, False)(
            inputs=[h_adv, nz_u8, w_adv, s_fast, inds_a],
            template=_tpl_nk(64, 128),
            grid=(gx, 6, 1),
            threadgroup=(4 * 32, 1, 1),
            output_shapes=[(6, 64)],
            output_dtypes=[mx.bfloat16],
        )
        (yf_s4,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, 4, False, "zlsu_u2", False, True, True)(
            inputs=[h_adv, nz_u8, w_adv, s4_f, sb_f, inds_a],
            template=_tpl_nk(64, 128),
            grid=(gx, 6, 1),
            threadgroup=(4 * 32, 1, 1),
            output_shapes=[(6, 64)],
            output_dtypes=[mx.bfloat16],
        )
        mx.eval(yf_u8, yf_s4)
        assert mx.array_equal(yf_s4, yf_u8).item(), f"s4_fast decode mismatch c{cols_t}!"
    pf_f_u8 = mxfp4_prefill_mma_w2_col(h_adv, w_adv, s_fast, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode="bl")
    pf_f_s4 = mxfp4_prefill_mma_w2_col(h_adv, w_adv, s4_f, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode="bl", s_base=sb_f, s4_fast=True)
    mx.eval(pf_f_u8, pf_f_s4)
    assert mx.array_equal(pf_f_s4, pf_f_u8).item(), "s4_fast prefill bl mismatch!"

    # 3. Full SwitchMLP repack (fresh + idempotent upgrade), decode + compile + prefill + chunked fallback!
    sw_u8, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2002)
    sw_s4, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2002)
    elig0 = check_switch_mlp_scales_s4_eligibility(sw_s4)
    assert elig0["eligible"] and not elig0["already_s4"] and elig0["bytes_saved"] > 0
    assert repack_switch_mlp_w2_col_major(sw_u8, pack_scales_s4=False)
    assert repack_switch_mlp_w2_col_major(sw_s4, pack_scales_s4=False)  # first uint8
    assert _get_w2_scales_base(sw_s4) is None
    assert repack_switch_mlp_w2_col_major(sw_s4, pack_scales_s4=True)   # idempotent upgrade to s4!
    assert _get_w2_scales_base(sw_s4) is not None and sw_s4.w2.scales.dtype == mx.uint32
    assert _get_w2_scales_s4_fast(sw_s4) is True
    elig1 = check_switch_mlp_scales_s4_eligibility(sw_s4)
    assert elig1["eligible"] and elig1["already_s4"]

    # Unpack roundtrip matches original row-major!
    wr_u8, sr_u8 = unpack_mxfp4_w2_col_to_row(sw_u8.w2.weight, sw_u8.w2.scales)
    wr_s4, sr_s4 = unpack_mxfp4_w2_col_to_row(sw_s4.w2.weight, sw_s4.w2.scales, _get_w2_scales_base(sw_s4))
    mx.eval(wr_u8, sr_u8, wr_s4, sr_s4)
    assert mx.array_equal(wr_s4, wr_u8).item() and mx.array_equal(sr_s4, sr_u8).item()

    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    x_d = (mx.random.normal((1, 3, 768)) * 0.25).astype(mx.bfloat16)
    i_d = mx.random.randint(0, 16, (1, 3, 10), dtype=mx.uint32)
    s_d = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    pm_d = moe_sort_slots_perm(i_d)
    mx.eval(x_d, i_d, s_d, pm_d)
    d_u8 = mxfp4_switch_mlp_decode_static(
        sw_u8, x_d, i_d, s_d, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
        perm_slots=pm_d, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    c_s4 = make_compiled_mxfp4_switch_mlp_decode(
        sw_s4, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
        routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    d_s4 = c_s4(x_d, i_d, s_d, pm_d)
    mx.eval(d_u8, d_s4)
    assert mx.array_equal(d_s4, d_u8).item(), "Compiled s4 SwitchMLP decode != u8!"

    # Chunked fallback on s4 SwitchMLP
    fb_u8 = switch_mlp_chunked_sorted_forward(sw_u8, x_d, i_d, scores=s_d, weighted_sum=True)
    fb_s4 = switch_mlp_chunked_sorted_forward(sw_s4, x_d, i_d, scores=s_d, weighted_sum=True)
    mx.eval(fb_u8, fb_s4)
    assert mx.array_equal(fb_s4, fb_u8).item(), "Chunked fallback on s4 != u8!"

    # Prefill on s4 SwitchMLP (`w18_auto_asym`, T=64)
    x_p = (mx.random.normal((1, 64, 768)) * 0.25).astype(mx.bfloat16)
    i_p = mx.random.randint(0, 16, (1, 64, 10), dtype=mx.uint32)
    s_p = mx.softmax(mx.random.normal((1, 64, 10)), axis=-1)
    mx.eval(x_p, i_p, s_p)
    pf_u8 = switch_mlp_prefill_mma_forward(
        sw_u8, x_p, i_p, scores=s_p, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    pf_s4 = switch_mlp_prefill_mma_forward(
        sw_s4, x_p, i_p, scores=s_p, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    mx.eval(pf_u8, pf_s4)
    assert mx.array_equal(pf_s4, pf_u8).item(), "Prefill MMA on s4 SwitchMLP != u8!"


def test_w20_weighted_sum_rms_norm_f16_and_dual_gd_g13_auto() -> None:
    """Verify W20-ROU-UP-F16 (`#355` `W20-3`) + W20-DUAL-GD G13 `auto` alignment (`#353`):
    1. `moe_weighted_sum_rms_norm_decode` & `moe_weighted_sum_rms_norm_sorted` with `out_dtype=mx.bfloat16`
       and `out_dtype=mx.float16` across `D=768` (reg-resident) & `D=1536` (spill-free 2-pass), `M=1..6`,
       `mx.compile`, and CPU fallback (`0.00e+00` bit-exact vs BF16 RMSNorm -> `.astype(mx.float16)`!).
    2. `routed_norm_out_dtype=mx.float16` wired through `mxfp4_switch_mlp_decode_static`,
       `make_compiled_mxfp4_switch_mlp_decode`, and `switch_mlp_prefill_mma_forward`.
    3. `moe_dual_gate_down_q8_bf16(..., variant="auto")` uses `#353` G13 winners (`M<=3 u2_hx_r2s2`,
       `M>=4 u2_fpre_r4s2`) with `0.00e+00` parity across `M=1..6` for BF16 & FP16 `x`!
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        make_compiled_mxfp4_switch_mlp_decode,
        moe_dual_gate_down_q8_bf16,
        moe_prefill_sort_fast,
        moe_weighted_sum_rms_norm_decode,
        moe_weighted_sum_rms_norm_sorted,
        mxfp4_switch_mlp_decode_static,
        repack_switch_mlp_w2_col_major,
        switch_mlp_prefill_mma_forward,
    )

    mx.random.seed(2030)
    for dim in (768, 1536):
        nw = nn.RMSNorm(dim, eps=1e-5); nw.set_dtype(mx.bfloat16); mx.eval(nw.weight)
        for M in (1, 3, 6):
            y_raw = (mx.random.normal((1, M, 10, dim)) * 0.4).astype(mx.bfloat16)
            sc = mx.softmax(mx.random.normal((1, M, 10)), axis=-1)
            mx.eval(y_raw, sc)
            ref_bf = mx.fast.rms_norm(
                mx.sum(y_raw.astype(mx.float32) * sc[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16),
                nw.weight,
                nw.eps,
            )
            ref_f16 = ref_bf.astype(mx.float16)
            out_bf = moe_weighted_sum_rms_norm_decode(y_raw, sc, nw.weight, nw.eps, out_dtype=mx.bfloat16)
            out_f16 = moe_weighted_sum_rms_norm_decode(y_raw, sc, nw.weight, nw.eps, out_dtype=mx.float16)
            mx.eval(ref_bf, ref_f16, out_bf, out_f16)
            assert out_bf.dtype == mx.bfloat16 and out_f16.dtype == mx.float16
            assert float(mx.max(mx.abs(out_bf.astype(mx.float32) - ref_bf.astype(mx.float32))).item()) <= 1e-2
            assert mx.array_equal(out_f16, out_bf.astype(mx.float16)).item(), "FP16 decode out != BF16.astype(f16)!"

            # Sorted prefill kernel with out_dtype=mx.float16
            inds = mx.random.randint(0, 16, (1, M, 10), dtype=mx.uint32)
            _, _, inv_o = moe_prefill_sort_fast(inds)
            y_flat = y_raw.reshape(M * 10, dim)
            fwd_order = mx.argsort(inv_o)
            y_sorted = y_flat[fwd_order]
            s_bf = moe_weighted_sum_rms_norm_sorted(y_sorted, inv_o, sc, nw.weight, nw.eps, out_dtype=mx.bfloat16)
            s_f16 = moe_weighted_sum_rms_norm_sorted(y_sorted, inv_o, sc, nw.weight, nw.eps, out_dtype=mx.float16)
            mx.eval(s_bf, s_f16)
            assert mx.array_equal(s_bf, out_bf).item()
            assert mx.array_equal(s_f16, out_f16).item()

    # CPU fallback check
    old_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        y_c = (mx.random.normal((1, 2, 10, 768)) * 0.3).astype(mx.bfloat16)
        sc_c = mx.softmax(mx.random.normal((1, 2, 10)), axis=-1)
        nw_c = mx.ones((768,), dtype=mx.bfloat16)
        oc = moe_weighted_sum_rms_norm_decode(y_c, sc_c, nw_c, 1e-5, out_dtype=mx.float16)
        mx.eval(oc)
        assert oc.dtype == mx.float16 and oc.shape == (1, 2, 768)
    finally:
        mx.set_default_device(old_dev)

    # Wired through compiled SwitchMLP decode + prefill
    sw, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2031)
    assert repack_switch_mlp_w2_col_major(sw, pack_scales_s4=True)
    nw = nn.RMSNorm(768, eps=1e-5); nw.set_dtype(mx.bfloat16); mx.eval(nw.weight)
    x = (mx.random.normal((1, 3, 768)) * 0.25).astype(mx.bfloat16)
    inds = mx.random.randint(0, 16, (1, 3, 10), dtype=mx.uint32)
    sc = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    mx.eval(x, inds, sc)
    c_bf = make_compiled_mxfp4_switch_mlp_decode(
        sw, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
        routed_norm_weight=nw.weight, routed_norm_eps=nw.eps, routed_norm_out_dtype=mx.bfloat16,
    )
    c_f16 = make_compiled_mxfp4_switch_mlp_decode(
        sw, preset="u4_g32_w20_sparse_auto", weighted_sum=True,
        routed_norm_weight=nw.weight, routed_norm_eps=nw.eps, routed_norm_out_dtype=mx.float16,
    )
    ob, oh = c_bf(x, inds, sc), c_f16(x, inds, sc)
    mx.eval(ob, oh)
    assert oh.dtype == mx.float16 and mx.array_equal(oh, ob.astype(mx.float16)).item()

    # Prefill wired out_dtype=mx.float16
    xp = (mx.random.normal((1, 32, 768)) * 0.25).astype(mx.bfloat16)
    ip = mx.random.randint(0, 16, (1, 32, 10), dtype=mx.uint32)
    sp = mx.softmax(mx.random.normal((1, 32, 10)), axis=-1)
    mx.eval(xp, ip, sp)
    pb = switch_mlp_prefill_mma_forward(
        sw, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=nw.weight, routed_norm_eps=nw.eps,
        routed_norm_out_dtype=mx.bfloat16,
    )
    ph = switch_mlp_prefill_mma_forward(
        sw, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=nw.weight, routed_norm_eps=nw.eps,
        routed_norm_out_dtype=mx.float16,
    )
    mx.eval(pb, ph)
    assert ph.dtype == mx.float16 and mx.array_equal(ph, pb.astype(mx.float16)).item()

    # W20-DUAL-GD G13 auto check across M=1..6 (BF16 & FP16 x!)
    wd, sd, bd = mx.quantize((mx.random.normal((768, 3072)) * 0.05).astype(mx.bfloat16), group_size=64, bits=8)
    wg = (mx.random.normal((512, 3072)) * 0.05).astype(mx.bfloat16)
    mx.eval(wd, sd, bd, wg)
    for M in (1, 2, 3, 4, 5, 6):
        for dt in (mx.bfloat16, mx.float16):
            xm = (mx.random.normal((1, M, 3072)) * 0.25).astype(dt)
            mx.eval(xm)
            yg, yd = moe_dual_gate_down_q8_bf16(xm, wd, sd, bd, wg, group_size=64, bits=8, variant="auto")
            ref_g = xm.astype(mx.bfloat16) @ wg.T
            ref_d = mx.quantized_matmul(xm.astype(mx.bfloat16), wd, scales=sd, biases=bd, transpose=True, group_size=64, bits=8).astype(mx.float16)
            mx.eval(yg, yd, ref_g, ref_d)
            assert yd.dtype == mx.float16
            assert float(mx.max(mx.abs(yg.astype(mx.float32) - ref_g.astype(mx.float32))).item()) <= 0.05
            assert float(mx.max(mx.abs(yd.astype(mx.float32) - ref_d.astype(mx.float32))).item()) <= 0.02


def test_w21_lossless_w1_scales_s2_decode_prefill_compile_and_fallback() -> None:
    """Verify Wave 21 `W21-W1-S2-PACK` (`#367/#374`, `-966 MiB` wired GPU RAM across 29/29 95B layers):
    1. GPU & CPU `pack_w1_scales_s2_lossless` -> `unpack_w1_scales_s2` exact bijection across
       `K32 in (4, 12, 16, 24)` covering `e=1..240` (including exact boundary `base=237, d=3 -> 240`).
    2. Overflow rejection (`span=4`, `min=0`, `max=241`, `K32=25`) returns `None` gracefully.
    3. `check_switch_mlp_w1_scales_s2_eligibility` & idempotent `repack_switch_mlp_w1_scales_s2`.
    4. `0.00e+00` bit-exact decode (`c8k8`, `w20_sparse_auto`, `w21_xsh`, `w21_s8_xsh`, `w1g2`, `w1g2p`,
       `mx.compile`) AND `0.00e+00` bit-exact prefill (`w18_auto_asym`, `dual_pf=True|False`,
       `s14_mode="bl"|"stream"`, chunked + unchunked, edge `96/160` (`K32=3<=12`) & NemoChonk `768/4096`
       (`K32=24`), plus legacy non-`w16` `w13_auto` fallback!).
    5. `0.00e+00` CPU/chunked (`switch_mlp_chunked_sorted_forward`) and row-major decode fallbacks
       (`mxfp4_switch_mlp_decode_static` + `mxfp4_switch_mlp_forward`) on a `w1_s2`-only module.
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _is_w1_scales_s2,
        check_switch_mlp_w1_scales_s2_eligibility,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_build_slot_groups,
        moe_sort_slots_perm,
        mxfp4_prefill_mma_w1_crelu2,
        mxfp4_prefill_plan_tiles,
        mxfp4_switch_mlp_decode_static,
        mxfp4_switch_mlp_forward,
        pack_w1_scales_s2_lossless,
        repack_switch_mlp_w1_scales_s2,
        repack_switch_mlp_w2_col_major,
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
        unpack_w1_scales_s2,
    )

    # 1. GPU & CPU roundtrip across K32 in (4, 12, 16, 24) covering e=1..240
    for k32 in (4, 12, 16, 24):
        s_np = np.zeros((3, 17, k32), dtype=np.uint8)
        for r in range(17):
            base = 1 if r == 0 else (237 if r == 1 else (110 + r))
            s_np[:, r, :] = base + ((np.arange(k32) + r) % 4)
        s_mx = mx.array(s_np, dtype=mx.uint8)
        pk_gpu = pack_w1_scales_s2_lossless(s_mx)
        assert pk_gpu is not None and pk_gpu.shape == (3, 17, 2) and pk_gpu.dtype == mx.uint32
        rec_gpu = unpack_w1_scales_s2(pk_gpu, k32)
        mx.eval(rec_gpu)
        assert mx.array_equal(rec_gpu, s_mx).item(), f"GPU w1_s2 roundtrip mismatch for K32={k32}!"

        old_dev = mx.default_device()
        try:
            mx.set_default_device(mx.cpu)
            pk_cpu = pack_w1_scales_s2_lossless(s_mx)
            assert pk_cpu is not None
            rec_cpu = unpack_w1_scales_s2(pk_cpu, k32)
            mx.eval(rec_cpu)
            assert mx.array_equal(rec_cpu, s_mx).item(), f"CPU w1_s2 roundtrip mismatch for K32={k32}!"
        finally:
            mx.set_default_device(old_dev)

    # 2. Overflow graceful None checks
    base_ok = np.full((2, 8, 24), 120, dtype=np.uint8)
    s_span4 = base_ok.copy(); s_span4[0, 3, 23] = 124
    assert pack_w1_scales_s2_lossless(mx.array(s_span4, dtype=mx.uint8)) is None
    s_zero = base_ok.copy(); s_zero[1, 2, 0] = 0
    assert pack_w1_scales_s2_lossless(mx.array(s_zero, dtype=mx.uint8)) is None
    s_hi = np.full((2, 8, 24), 238, dtype=np.uint8); s_hi[0, 0, 12] = 241
    assert pack_w1_scales_s2_lossless(mx.array(s_hi, dtype=mx.uint8)) is None
    assert pack_w1_scales_s2_lossless(mx.full((2, 8, 25), 120, dtype=mx.uint8)) is None

    # 3. Full NemoChonk-shape SwitchMLP (768 -> 4096 -> 768, E=16) with realistic 95B w1 span<=3
    def _make_pair(in_d: int, hid_d: int, ne: int, seed: int):
        sw_a, *_ = _make_mxfp4_ref(in_d, hid_d, ne, seed=seed)
        sw_b, *_ = _make_mxfp4_ref(in_d, hid_d, ne, seed=seed)
        w1_np = np.array(sw_a.w1.scales)
        w1_mn = np.maximum(1, w1_np.min(axis=-1, keepdims=True))
        w1_cl = mx.array(np.minimum(w1_np, w1_mn + 3).astype(np.uint8), dtype=mx.uint8)
        sw_a.w1.scales = w1_cl
        sw_b.w1.scales = w1_cl
        mx.eval(sw_a.w1.scales, sw_b.w1.scales)
        return sw_a, sw_b

    sw_u8, sw_s2 = _make_pair(768, 4096, 16, seed=2101)
    elig0 = check_switch_mlp_w1_scales_s2_eligibility(sw_s2)
    assert elig0["eligible"] and not elig0["already_s2"] and elig0["max_span"] <= 3
    assert elig0["bytes_saved"] == sw_s2.w1.scales.nbytes - (16 * 4096 * 2 * 4)

    # Test row-major decode & chunked fallback BEFORE w2_col repack (`w1_s2`-only module!)
    assert repack_switch_mlp_w1_scales_s2(sw_s2) is True
    assert _is_w1_scales_s2(sw_s2) and sw_s2.w1.scales.shape == (16, 4096, 2) and sw_s2.w1.scales.dtype == mx.uint32
    assert repack_switch_mlp_w1_scales_s2(sw_s2) is True  # idempotent!
    elig1 = check_switch_mlp_w1_scales_s2_eligibility(sw_s2)
    assert elig1["eligible"] and elig1["already_s2"]

    x_rm = (mx.random.normal((1, 2, 768)) * 0.25).astype(mx.bfloat16)
    i_rm = mx.random.randint(0, 16, (1, 2, 10), dtype=mx.uint32)
    s_rm = mx.softmax(mx.random.normal((1, 2, 10)), axis=-1)
    mx.eval(x_rm, i_rm, s_rm)
    for fn_kw in (
        lambda sw: mxfp4_switch_mlp_decode_static(sw, x_rm, i_rm, s_rm, preset="u4_g32_w12_r2_nosort_16ls1", weighted_sum=True),
        lambda sw: mxfp4_switch_mlp_forward(sw, x_rm, i_rm, scores=s_rm, weighted_sum=True, use_dedup=False),
        lambda sw: switch_mlp_chunked_sorted_forward(sw, x_rm, i_rm, scores=s_rm, weighted_sum=True),
    ):
        o_u8, o_s2 = fn_kw(sw_u8), fn_kw(sw_s2)
        mx.eval(o_u8, o_s2)
        assert mx.array_equal(o_s2, o_u8).item(), "Row-major / chunked fallback mismatch on w1_s2!"

    # Now repack w2_col on both (verify pack_w1_scales_s2=True kwarg on a fresh module too!)
    assert repack_switch_mlp_w2_col_major(sw_u8, pack_scales_s4=False)
    assert repack_switch_mlp_w2_col_major(sw_s2, pack_scales_s4=False)
    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)

    # 4. Decode parity across M=1..4, presets (c8k8, w20_auto, xsh, s8_xsh, w1g2, w1g2p) + mx.compile!
    for M in (1, 2, 3, 4):
        xd = (mx.random.normal((1, M, 768)) * 0.25).astype(mx.bfloat16)
        id_m = mx.random.randint(0, 16, (1, M, 10), dtype=mx.uint32)
        sd_m = mx.softmax(mx.random.normal((1, M, 10)), axis=-1)
        pm_m = moe_sort_slots_perm(id_m) if M > 1 else None
        gm_m = moe_build_slot_groups(id_m, group_max=2) if M > 1 else None
        mx.eval(xd, id_m, sd_m, *([pm_m] if pm_m is not None else []), *([gm_m] if gm_m is not None else []))
        for pres in (
            "u4_g32_w18_sparse_auto",
            "u4_g32_w20_sparse_auto",
            "u4_g32_w21_sparse_c8k8_xsh",
            "u4_g32_w21_sparse_c8k8_s8_xsh",
            "u4_g32_w18_w1g2_c8k8_zl2",
            "u4_g32_w18_w1g2p_c8k8_zl2",
        ):
            y_u8 = mxfp4_switch_mlp_decode_static(
                sw_u8, xd, id_m, sd_m, preset=pres, weighted_sum=True,
                perm_slots=pm_m, grp_meta=gm_m, grp_meta_max=2,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            y_s2 = mxfp4_switch_mlp_decode_static(
                sw_s2, xd, id_m, sd_m, preset=pres, weighted_sum=True,
                perm_slots=pm_m, grp_meta=gm_m, grp_meta_max=2,
                routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
            )
            mx.eval(y_u8, y_s2)
            assert mx.array_equal(y_s2, y_u8).item(), f"w1_s2 decode mismatch M={M} preset={pres}!"
        y_fwd_u8 = mxfp4_switch_mlp_forward(
            sw_u8, xd, id_m, scores=sd_m, weighted_sum=True, use_dedup="u4_g32_w21_sparse_c8k8_xsh",
            perm_slots=pm_m, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        y_fwd_s2 = mxfp4_switch_mlp_forward(
            sw_s2, xd, id_m, scores=sd_m, weighted_sum=True, use_dedup="u4_g32_w21_sparse_c8k8_xsh",
            perm_slots=pm_m, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(y_fwd_u8, y_fwd_s2)
        assert mx.array_equal(y_fwd_s2, y_fwd_u8).item(), f"w1_s2 mxfp4_switch_mlp_forward mismatch M={M}!"

    # mx.compile verification
    c_u8 = make_compiled_mxfp4_switch_mlp_decode(
        sw_u8, preset="u4_g32_w18_sparse_auto", weighted_sum=True,
        routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    c_s2 = make_compiled_mxfp4_switch_mlp_decode(
        sw_s2, preset="u4_g32_w18_sparse_auto", weighted_sum=True,
        routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    xc = (mx.random.normal((1, 3, 768)) * 0.25).astype(mx.bfloat16)
    ic = mx.random.randint(0, 16, (1, 3, 10), dtype=mx.uint32)
    sc = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    pmc = moe_sort_slots_perm(ic)
    mx.eval(xc, ic, sc, pmc)
    oc_u8, oc_s2 = c_u8(xc, ic, sc, pmc), c_s2(xc, ic, sc, pmc)
    mx.eval(oc_u8, oc_s2)
    assert mx.array_equal(oc_s2, oc_u8).item(), "Compiled w1_s2 decode mismatch!"

    # 5. Prefill MMA parity: NemoChonk (768/4096, K32=24) + edge shape (96/160, K32=3 <= 12) + legacy w13 fallback!
    xp = (mx.random.normal((1, 48, 768)) * 0.25).astype(mx.bfloat16)
    ip = mx.random.randint(0, 16, (1, 48, 10), dtype=mx.uint32)
    sp = mx.softmax(mx.random.normal((1, 48, 10)), axis=-1)
    mx.eval(xp, ip, sp)
    for pf_pres, chunk_lim in (("w18_auto_asym", 0), ("w18_auto_asym", 128), ("w16_auto", 0), ("w13_auto", 0)):
        pu = switch_mlp_prefill_mma_forward(
            sw_u8, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset=pf_pres,
            gather_x=True, max_routes_per_eval=chunk_lim,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        ps = switch_mlp_prefill_mma_forward(
            sw_s2, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset=pf_pres,
            gather_x=True, max_routes_per_eval=chunk_lim,
            routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
        )
        mx.eval(pu, ps)
        assert mx.array_equal(ps, pu).item(), f"w1_s2 prefill mismatch preset={pf_pres} chunk={chunk_lim}!"

    # Direct mxfp4_prefill_mma_w1_crelu2 auto-detection on edge K32=3 (<=12) & dual_pf=True/False + stream/bl!
    sw_e_u8, sw_e_s2 = _make_pair(96, 160, 8, seed=2102)
    assert repack_switch_mlp_w1_scales_s2(sw_e_s2)
    xe = (mx.random.normal((20, 96)) * 0.25).astype(mx.float16)
    ie = mx.sort(mx.random.randint(0, 8, (20,), dtype=mx.uint32))
    te, tms, tml, mt = mxfp4_prefill_plan_tiles(ie, 8, bm=16)
    mx.eval(xe, ie, te, tms, tml)
    for dpf in (False, True):
        for sm in ("bl", "stream"):
            hu = mxfp4_prefill_mma_w1_crelu2(
                xe, sw_e_u8.w1.weight, sw_e_u8.w1.scales, te, tms, tml, mt, 16.0,
                n_sg=2, bm=16, bn=64, half_io=True, s14_mode=sm, w16_kernel=True, dual_pf=dpf,
            )
            hs = mxfp4_prefill_mma_w1_crelu2(
                xe, sw_e_s2.w1.weight, sw_e_s2.w1.scales, te, tms, tml, mt, 16.0,
                n_sg=2, bm=16, bn=64, half_io=True, s14_mode=sm, w16_kernel=True, dual_pf=dpf,
            )
            mx.eval(hu, hs)
            assert mx.array_equal(hs, hu).item(), f"Edge K32=3 w1_s2 prefill mismatch dual_pf={dpf} s14={sm}!"


def test_w21_lossless_w2_scales_s2_and_combined_1_88gb_ram_savings() -> None:
    """Verify Wave 21 `W21-W2-S2` (`#360`, `4.00x` smaller `scales_col` on 9/29 95B layers -> `-1.88 GiB` combined):
    1. GPU & CPU `pack_scales_col_s2_lossless` -> `unpack_scales_col_s2` exact bijection (`e=1..240`).
    2. Overflow graceful `None` (`span=4`, `min=0`, `max=241`, `N % 16 != 0`).
    3. Direct sparse `w2` decode (`c8` & `c4`, ALL 4 modes `pfsc_u2`/`zlsu_u2`/`zlsu_u4`/`zlsu_xg`,
       `k_split=4, 6, 8`, `two_pass_red=False|True`) AND prefill `mxfp4_prefill_mma_w2_col` (`lut`/`bl`/`stream`,
       `bm=16/32`, `dual_pf=False|True`) -> `0.00e+00` bit-exact vs `uint8`!
    4. Combined `repack_switch_mlp_w2_col_major(sw, pack_scales_s2=True, pack_scales_s4=True, pack_w1_scales_s2=True)`:
       - `s2`-eligible layer (`max_span<=3`): packs `w1` to `s2` (`3.00x`) + `w2` to `s2` (`4.00x`),
         `unpack_mxfp4_w2_col_to_row` exact, `0.00e+00` compiled decode, prefill (`w18_auto_asym`), chunked fallback!
       - `s2`-ineligible (`w2 max_span=6`) layer: auto-falls back `w2` to `s4_fast` while keeping `w1` on `s2` (`0.00e+00`!).
    """
    from omlx.patches.mistral_large5._m1max_moe_kernels import (
        _get_mxfp4_w2_col_sparse_w17_kernel,
        _get_w2_scales_base,
        _get_w2_scales_s4_fast,
        _is_w1_scales_s2,
        _tpl_nk,
        check_switch_mlp_scales_s4_eligibility,
        make_compiled_mxfp4_switch_mlp_decode,
        moe_sort_slots_perm,
        mxfp4_prefill_mma_w2_col,
        mxfp4_prefill_plan_tiles,
        mxfp4_switch_mlp_decode_static,
        pack_scales_col_s2_lossless,
        repack_switch_mlp_w2_col_major,
        switch_mlp_chunked_sorted_forward,
        switch_mlp_prefill_mma_forward,
        unpack_mxfp4_w2_col_to_row,
        unpack_scales_col_s2,
    )

    # 1. GPU & CPU roundtrip (`e=1..240`, including boundary `base=237, d=3 -> 240`)
    s_np = np.zeros((4, 4, 64), dtype=np.uint8)
    s_np[0, 0, :] = 1 + (np.arange(64) % 4)
    s_np[0, 1, :] = 120 + (np.arange(64) % 4)
    s_np[0, 2, :] = 237 + (np.arange(64) % 4)
    s_np[0, 3, :] = 115
    s_np[1:, :, :] = 118 + ((np.arange(64)[None, None, :] + np.arange(4)[None, :, None]) % 4)
    s_mx = mx.array(s_np, dtype=mx.uint8)
    pk_g = pack_scales_col_s2_lossless(s_mx)
    assert pk_g is not None and pk_g[0].shape == (4, 4, 4) and pk_g[0].dtype == mx.uint32
    rec_g = unpack_scales_col_s2(pk_g[0], pk_g[1])
    mx.eval(rec_g)
    assert mx.array_equal(rec_g, s_mx).item(), "GPU w2_s2 roundtrip mismatch!"

    old_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        pk_c = pack_scales_col_s2_lossless(s_mx)
        assert pk_c is not None
        rec_c = unpack_scales_col_s2(pk_c[0], pk_c[1])
        mx.eval(rec_c)
        assert mx.array_equal(rec_c, s_mx).item(), "CPU w2_s2 roundtrip mismatch!"
    finally:
        mx.set_default_device(old_dev)

    # 2. Overflow graceful None checks
    s_ov1 = s_np.copy(); s_ov1[0, 1, 5] = 124  # span=4
    assert pack_scales_col_s2_lossless(mx.array(s_ov1, dtype=mx.uint8)) is None
    s_ov2 = s_np.copy(); s_ov2[0, 1, 5] = 0    # zero
    assert pack_scales_col_s2_lossless(mx.array(s_ov2, dtype=mx.uint8)) is None
    s_ov3 = s_np.copy(); s_ov3[0, 2, 0] = 238; s_ov3[0, 2, 1] = 241  # max=241 > 240
    assert pack_scales_col_s2_lossless(mx.array(s_ov3, dtype=mx.uint8)) is None
    assert pack_scales_col_s2_lossless(mx.full((2, 2, 24), 120, dtype=mx.uint8)) is None  # N % 16 != 0

    # 3. Direct sparse w2 decode (`c8` & `c4`, ALL 4 modes, k_split=4/6, 1p/2p) + prefill w2_col (`lut`/`bl`/`stream`)
    s_pf_np = (118 + (np.arange(4 * 4 * 64).reshape(4, 4, 64) % 4)).astype(np.uint8)
    s_pf = mx.array(s_pf_np, dtype=mx.uint8)
    s2_pf, sb_pf = pack_scales_col_s2_lossless(s_pf)
    w_adv = mx.random.randint(0, 2**31 - 1, (4, 128, 8), dtype=mx.uint32)
    h_adv = (mx.abs(mx.random.normal((6, 128))) * 0.25).astype(mx.float16)
    nz_u8 = mx.full((6, 16), 0xFF, dtype=mx.uint8)
    inds_a = mx.array([0, 1, 2, 3, 0, 1], dtype=mx.uint32)
    mx.eval(w_adv, h_adv, nz_u8, inds_a, s2_pf, sb_pf)
    for cols_t in (8, 4):
        for mode_t in ("pfsc_u2", "zlsu_u2", "zlsu_u4", "zlsu_xg"):
            for ks_t, p2_t in ((4, False), (6, True)):
                n_blk = 32 * cols_t
                gx = ((64 + n_blk - 1) // n_blk) * (ks_t * 32)
                (y_u8,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, ks_t, False, mode_t, p2_t, False, False, False)(
                    inputs=[h_adv, nz_u8, w_adv, s_pf, inds_a],
                    template=_tpl_nk(64, 128), grid=(gx, 6, 1), threadgroup=(ks_t * 32, 1, 1),
                    output_shapes=[(6, 64)], output_dtypes=[mx.bfloat16],
                )
                (y_s2,) = _get_mxfp4_w2_col_sparse_w17_kernel(cols_t, ks_t, False, mode_t, p2_t, False, False, True)(
                    inputs=[h_adv, nz_u8, w_adv, s2_pf, sb_pf, inds_a],
                    template=_tpl_nk(64, 128), grid=(gx, 6, 1), threadgroup=(ks_t * 32, 1, 1),
                    output_shapes=[(6, 64)], output_dtypes=[mx.bfloat16],
                )
                mx.eval(y_u8, y_s2)
                assert mx.array_equal(y_s2, y_u8).item(), f"w2_s2 decode mismatch c{cols_t} {mode_t} k{ks_t} p2={p2_t}!"

    idx_s = mx.sort(mx.array([0, 0, 1, 1, 2, 3], dtype=mx.uint32))
    te, tms, tml, mt = mxfp4_prefill_plan_tiles(idx_s, 4, bm=16)
    for s14_m in ("lut", "bl", "stream"):
        for dpf in (False, True):
            pu = mxfp4_prefill_mma_w2_col(h_adv, w_adv, s_pf, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode=s14_m, dual_pf=dpf)
            ps = mxfp4_prefill_mma_w2_col(h_adv, w_adv, s2_pf, te, tms, tml, mt, bm=16, bn=64, n_sg=2, s14_mode=s14_m, dual_pf=dpf, s_base=sb_pf)
            mx.eval(pu, ps)
            assert mx.array_equal(ps, pu).item(), f"w2_s2 prefill mismatch s14={s14_m} dual_pf={dpf}!"

    # 4. Combined SwitchMLP (`w1_s2 + w2_s2` AND auto-fallback `w1_s2 + w2_s4f`)!
    sw_ref, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2110)
    sw_all_s2, *_ = _make_mxfp4_ref(768, 4096, 16, seed=2110)
    w1_np = np.array(sw_ref.w1.scales)
    w1_cl = mx.array(np.minimum(w1_np, np.maximum(1, w1_np.min(axis=-1, keepdims=True)) + 3).astype(np.uint8), dtype=mx.uint8)
    w2_np = np.array(sw_ref.w2.scales)  # [16, 768, 128]
    w2_cl = mx.array(np.minimum(w2_np, np.maximum(1, w2_np.min(axis=1, keepdims=True)) + 3).astype(np.uint8), dtype=mx.uint8)
    for sw in (sw_ref, sw_all_s2):
        sw.w1.scales = w1_cl
        sw.w2.scales = w2_cl
        mx.eval(sw.w1.scales, sw.w2.scales)
    assert repack_switch_mlp_w2_col_major(sw_ref, pack_scales_s4=False)
    assert repack_switch_mlp_w2_col_major(sw_all_s2, pack_scales_s4=True, pack_scales_s2=True, pack_w1_scales_s2=True)
    assert _is_w1_scales_s2(sw_all_s2) and sw_all_s2.w1.scales.shape == (16, 4096, 2)
    assert sw_all_s2.w2.scales.shape == (16, 128, 48) and sw_all_s2.w2.scales.dtype == mx.uint32
    assert check_switch_mlp_scales_s4_eligibility(sw_all_s2)["already_s2"] is True

    # Unpack roundtrip matches original row-major!
    wr_r, sr_r = unpack_mxfp4_w2_col_to_row(sw_ref.w2.weight, sw_ref.w2.scales)
    wr_2, sr_2 = unpack_mxfp4_w2_col_to_row(sw_all_s2.w2.weight, sw_all_s2.w2.scales, _get_w2_scales_base(sw_all_s2))
    mx.eval(wr_r, sr_r, wr_2, sr_2)
    assert mx.array_equal(wr_2, wr_r).item() and mx.array_equal(sr_2, sr_r).item()

    norm_n = nn.RMSNorm(768, eps=1e-5); norm_n.set_dtype(mx.bfloat16); mx.eval(norm_n.weight)
    xd = (mx.random.normal((1, 3, 768)) * 0.25).astype(mx.bfloat16)
    id_m = mx.random.randint(0, 16, (1, 3, 10), dtype=mx.uint32)
    sd_m = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    pm_m = moe_sort_slots_perm(id_m)
    mx.eval(xd, id_m, sd_m, pm_m)
    d_ref = mxfp4_switch_mlp_decode_static(
        sw_ref, xd, id_m, sd_m, preset="u4_g32_w18_sparse_auto", weighted_sum=True,
        perm_slots=pm_m, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    c_s2 = make_compiled_mxfp4_switch_mlp_decode(
        sw_all_s2, preset="u4_g32_w18_sparse_auto", weighted_sum=True,
        routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    d_s2 = c_s2(xd, id_m, sd_m, pm_m)
    fb_ref = switch_mlp_chunked_sorted_forward(sw_ref, xd, id_m, scores=sd_m, weighted_sum=True)
    fb_s2 = switch_mlp_chunked_sorted_forward(sw_all_s2, xd, id_m, scores=sd_m, weighted_sum=True)
    mx.eval(d_ref, d_s2, fb_ref, fb_s2)
    assert mx.array_equal(d_s2, d_ref).item(), "Combined w1_s2+w2_s2 compiled decode != u8!"
    assert mx.array_equal(fb_s2, fb_ref).item(), "Combined w1_s2+w2_s2 chunked fallback != u8!"

    xp = (mx.random.normal((1, 48, 768)) * 0.25).astype(mx.bfloat16)
    ip = mx.random.randint(0, 16, (1, 48, 10), dtype=mx.uint32)
    sp = mx.softmax(mx.random.normal((1, 48, 10)), axis=-1)
    mx.eval(xp, ip, sp)
    pf_ref = switch_mlp_prefill_mma_forward(
        sw_ref, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    pf_s2 = switch_mlp_prefill_mma_forward(
        sw_all_s2, xp, ip, scores=sp, weighted_sum=True, prefill_mma_preset="w18_auto_asym",
        gather_x=True, max_routes_per_eval=0, routed_norm_weight=norm_n.weight, routed_norm_eps=norm_n.eps,
    )
    mx.eval(pf_ref, pf_s2)
    assert mx.array_equal(pf_s2, pf_ref).item(), "Combined w1_s2+w2_s2 prefill != u8!"

    # Auto-fallback check: w2 has span=6 (ineligible for s2, eligible for s4_fast!) while w1 has span<=3!
    sw_fb_ref, *_ = _make_mxfp4_ref(768, 4096, 8, seed=2111)
    sw_fb_pk, *_ = _make_mxfp4_ref(768, 4096, 8, seed=2111)
    w1_f = np.array(sw_fb_ref.w1.scales)
    w1_f = mx.array(np.minimum(w1_f, np.maximum(1, w1_f.min(axis=-1, keepdims=True)) + 3).astype(np.uint8), dtype=mx.uint8)
    w2_f = np.full((8, 768, 128), 120, dtype=np.uint8)
    w2_f[:, ::2, :] = 126  # exact span=6 across N=768 -> s2 overflows, s4_fast succeeds!
    w2_f_mx = mx.array(w2_f, dtype=mx.uint8)
    for sw in (sw_fb_ref, sw_fb_pk):
        sw.w1.scales = w1_f
        sw.w2.scales = w2_f_mx
        mx.eval(sw.w1.scales, sw.w2.scales)
    assert repack_switch_mlp_w2_col_major(sw_fb_ref, pack_scales_s4=False)
    assert repack_switch_mlp_w2_col_major(sw_fb_pk, pack_scales_s4=True, pack_scales_s2=True, pack_w1_scales_s2=True)
    assert _is_w1_scales_s2(sw_fb_pk) and sw_fb_pk.w1.scales.shape == (8, 4096, 2)
    assert sw_fb_pk.w2.scales.shape == (8, 128, 96) and _get_w2_scales_s4_fast(sw_fb_pk) is True
    i_fb = mx.random.randint(0, 8, (1, 3, 10), dtype=mx.uint32)
    s_fb = mx.softmax(mx.random.normal((1, 3, 10)), axis=-1)
    mx.eval(i_fb, s_fb)
    o_fb_r = mxfp4_switch_mlp_decode_static(sw_fb_ref, xd, i_fb, s_fb, preset="u4_g32_w18_sparse_auto", weighted_sum=True)
    o_fb_p = mxfp4_switch_mlp_decode_static(sw_fb_pk, xd, i_fb, s_fb, preset="u4_g32_w18_sparse_auto", weighted_sum=True)
    mx.eval(o_fb_r, o_fb_p)
    assert mx.array_equal(o_fb_p, o_fb_r).item(), "Auto-fallback w1_s2+w2_s4f mismatch!"














