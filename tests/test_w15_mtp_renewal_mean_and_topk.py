# SPDX-License-Identifier: Apache-2.0
"""Wave 15 (C17) verification tests for W15-MTP-1 & W15-MTP-2.

Strictly lossless (0.0000 target distribution bias, 0 extra host syncs, 0 `-INFINITY` literals).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.mistral_large5._m1max_mtp_adaptive import M1MaxAdaptiveDepthController, VerifyTelemetry
from omlx.patches.mistral_large5._m1max_mtp_fast import _fast_top_k_indices, _fast_top_k_indices_from_bmax
import omlx.patches.mistral_large5._m1max_mtp_pipeline as pipe


def test_w15_symmetric_renewal_mean_t_ms_no_bimodal_p20_crush():
    """#275 Smoking Gun #1: bimodal K=1/K=2 latencies MUST converge to unbiased mean E[T], not p20(t[1])."""
    rng = np.random.default_rng(275)
    c = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    # Exact #275 live pipe_trace bimodal K=1 (24% @ 27.6ms, 76% @ 41.5ms -> true mean 38.16ms)
    # and K=2 (24% @ 33.5ms, 76% @ 45.0ms -> true mean 42.24ms, true dt = +4.08ms!)
    for _ in range(90):
        t1 = (27.6 if rng.random() < 0.24 else 41.5) + float(rng.normal(0.0, 1.2))
        c.observe(1, 1, max(20.0, t1), time_sample=True)
    for _ in range(40):
        t2 = (33.5 if rng.random() < 0.24 else 45.0) + float(rng.normal(0.0, 1.2))
        c.observe(2, 1, max(22.0, t2), time_sample=True)

    assert 35.5 <= c.t[1] <= 40.5, f"Bimodal t[1] crushed toward p20: t[1]={c.t[1]:.2f} vs mean 38.2"
    assert 39.5 <= c.t[2] <= 45.0, f"Bimodal t[2] drifted: t[2]={c.t[2]:.2f} vs mean 42.2"
    dt = c.t[2] - c.t[1]
    assert 1.9 <= dt <= 7.0, f"Fake bimodal dt gap: dt={dt:.2f}ms (true +4.1ms)"

    # Verify real 8K -> 1K drop (3 consecutive confirming fast cycles) STILL snaps fast!
    c_drop = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    for _ in range(10):
        c_drop.observe(1, 1, 46.3)
    assert abs(c_drop.t[1] - 46.3) < 0.5
    for _ in range(3):
        c_drop.observe(1, 1, 30.0)  # 3 consecutive fast cycles confirm real 8K->1K regime drop!
    assert c_drop.t[1] < 38.0, f"Real 8K->1K 3-cycle drop failed to snap: {c_drop.t[1]:.2f}"


def test_w15_priority2d_fast_12cyc_low_n_reprobe_and_cache_audit_cycle2_guard():
    """#275: fast 12-cycle re-probe breaks n<=4 +10ms locks; budget=0 Cycle-2 presubmit auto-marks untimed."""
    # 1. Priority 2d breaks u172/u203/u235/u236/u239 n=3 t[2]=50.7ms lock in <= 14 cycles!
    c = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    c.t = {1: 35.0, 2: 50.7}
    c.t_n = {1: 10, 2: 3}
    c.t_age = {1: 0.0, 2: 0.0}
    c.t_unobs_cycles = {1: 0, 2: 0}
    c.cur = 1
    tel = VerifyTelemetry(True, 0.68, 0.65, 0.55, 14)
    depths = []
    for _ in range(16):
        d = c.cur
        depths.append(d)
        c.observe_telemetry(d, min(d, 1), tel)
        c.observe(d, min(d, 1), 35.0 if d == 1 else 41.0)
    assert any(d == 2 for d in depths), f"Priority 2d never re-probed n=3 +15.7ms lock in 16 cyc: {depths}"
    assert c.t[2] < 45.0, f"Re-probed t[2] did not snap down cleanly: {c.describe()}"

    # 2. budget=0 cache_audit Cycle-2 first presubmit (stats.cycles==1, procs truthy,
    #    no prior Cycle-0 direct-entry presubmit) auto-marks is_cold_cycle1=True, untimed=True!
    vocab = 64

    def _fake_bb(model, inputs, cache, n_confirmed=1, capture_layer_ids=None):
        t_len = int(inputs.shape[1])
        logits = mx.zeros((1, t_len, vocab), dtype=mx.float32)
        logits = logits.at[:, :, 5].add(8.0)
        return (logits, mx.zeros((1, t_len, 8), dtype=mx.bfloat16))

    gb = SimpleNamespace(
        uids=[0],
        model=SimpleNamespace(),
        prompt_cache=[SimpleNamespace(offset=16)],
        _num_tokens=[1],
        max_tokens=[48],
        _matchers=[None],
    )
    st = SimpleNamespace(
        next_main=mx.array([5], dtype=mx.uint32),
        drafts=mx.array([5, 5], dtype=mx.uint32),
        draft_accept_lps=None,
        copy_drafts=False,
        queue=[(5, None, "verify")],
        controller=M1MaxAdaptiveDepthController(max_depth=5, base_depth=2),
        stats=SimpleNamespace(cycles=1, copy_cycles=0),
    )
    inert_proc = SimpleNamespace(_done=True, _think_start_id=35)
    t_now = time.perf_counter()
    p2 = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_bb, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=t_now, procs=[inert_proc],
    )
    assert p2 is not None
    assert p2.is_cold_cycle1 is True and p2.untimed is True
    assert pipe.compute_pipelined_cycle_ms(p2, t_now + 0.062, 62.0) == 0.0
    pipe.take_pending_verify(st)

    # Cycle 3 (stats.cycles==2, _m1max_had_first_presubmit==True) is cleanly timed!
    st.stats.cycles = 2
    t_now2 = time.perf_counter()
    p3 = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_bb, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=t_now2, procs=[inert_proc],
    )
    assert p3 is not None
    assert p3.is_cold_cycle1 is False and p3.untimed is False
    assert pipe.compute_pipelined_cycle_ms(p3, t_now2 + 0.038, 10.0) > 35.0


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("k", [32, 64, 128, 256])
def test_w15_simd_coalesced_topk_exact_parity_and_adversarial_ties(dtype, k):
    """W15-MTP-2: 32x-decontended SIMD-coalesced 1-dispatch Top-K is 0.00e+00 exact across dtypes/K/ties."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU test")
    vocab = 262144
    rng = np.random.default_rng(1500 + k)
    raw = rng.normal(-2.0, 2.5, size=(vocab,)).astype(np.float32)
    # Mix of sharp Zipfian peaks and clustered ties (non-multiple-of-32 survivor counts!)
    peaks = rng.choice(vocab, size=k + 17, replace=False)
    raw[peaks] += rng.uniform(5.0, 16.0, size=k + 17).astype(np.float32)
    vals = mx.array(raw).astype(dtype)
    bmax = vals.reshape(vocab // 128, 128).max(axis=-1).astype(mx.float32)
    mx.eval(vals, bmax)

    ref_ids = mx.argpartition(-vals, kth=k - 1)[:k]
    ref_vals = mx.sort(mx.take(vals, ref_ids).astype(mx.float32))
    got_ids = _fast_top_k_indices_from_bmax(vals, bmax, k)
    got_vals = mx.sort(mx.take(vals, got_ids).astype(mx.float32))
    got_2st = _fast_top_k_indices(vals, k)
    got_2st_vals = mx.sort(mx.take(vals, got_2st).astype(mx.float32))
    mx.eval(ref_vals, got_ids, got_vals, got_2st, got_2st_vals)

    assert len(set(got_ids.tolist())) == k
    assert len(set(got_2st.tolist())) == k
    assert float(mx.max(mx.abs(got_vals - ref_vals)).item()) == 0.0
    assert float(mx.max(mx.abs(got_2st_vals - ref_vals)).item()) == 0.0

    # Adversarial all-equal ties (>2048 survivors) -> clean fallback, 0 duplicate IDs
    eq_vals = mx.full((vocab,), -1.25, dtype=dtype)
    eq_bmax = mx.full((vocab // 128,), -1.25, dtype=mx.float32)
    eq_ids = _fast_top_k_indices_from_bmax(eq_vals, eq_bmax, k)
    mx.eval(eq_ids)
    assert len(set(eq_ids.tolist())) == k
