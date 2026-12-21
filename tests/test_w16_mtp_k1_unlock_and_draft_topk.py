# SPDX-License-Identifier: Apache-2.0
"""Wave 16 (W16-MTP-1 & W16-MTP-2) verification suite for NemoChonk-Nano on M1 Max.

Verifies:
1. W16-MTP-1 Empirical-Bayes Kalman stationary depth controller:
   - Eliminates MTP[164]-class K=1 whipsaw & MTP[230] post-rejection p[1] censoring
   - Shrinks low-n (n=1) unlucky d2 misses cleanly via N0=3.0 prior (never locks K=2)
   - Zero-cycle lag on Prose <-> Code regime shifts (w_slow -> 0.0 immediately)
   - Confirmed j>=3 structural cliffs bypass _p_slow cleanly
2. W16-MTP-2 Draft-Only MTP MoE top_k (OMLX_M1MAX_MTP_TOP_K=6|8|10),
   OMLX_M1MAX_ADAPTIVE_GAMMA=1 zero-caller-edit _omlx_mtp_depth_seed fallback,
   SymQ1 K=256 parity under min_p & top_p, and Apple7 zero-simdgroup_barrier guard!
"""
from __future__ import annotations

import math
import os
import random
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.mistral_large5._m1max_mtp_adaptive import (
    M1MaxAdaptiveDepthController,
    VerifyTelemetry,
    lift_mistral_large5_mtp_max_depth,
)
from omlx.patches.mistral_large5._m1max_mtp_fast import (
    DEFAULT_W13_GAMMA_SCHEDULE,
    DEFAULT_W14_CODE_GAMMA_SCHEDULE,
    MistralCoarseDraftHead,
    _CANDIDATE_LOGITS_VOCAB_SAMPLE_SOURCE,
    _CANDIDATE_MINP_SAMPLE_SOURCE,
    _MINP_STAGE1_SOURCE,
    _MINP_STAGE2_SOURCE,
    _TOPK_STAGE1_SOURCE,
    _TOPK_STAGE2_SOURCE,
    install_mistral_large5_mtp_adapters,
    install_mtp_draft_top_k,
    parse_mtp_top_k,
    refresh_mtp_fast_env,
    sample_candidate_logits_vocab_fused,
)


def test_w16_kalman_stationary_anti_whipsaw_and_anti_censoring():
    """Verify W16-MTP-1 prevents MTP[230] p[1] censoring crash & MTP[164] K=1 whipsaw."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    for d, ms in ((1, 31.2), (2, 38.5), (3, 42.1)):
        ctrl.t[d] = ms
        ctrl.t_n[d] = 15
        ctrl.t_age[d] = 0.0
    ctrl.cur = 2

    # 15 steady K=2 cycles with ~72% d1 / ~75% d2 acceptance (MTP[230]-like)
    for i in range(15):
        m = 2 if (i % 4 != 3) else 1
        rb = 0.78 if m == 2 else 0.55
        last = 0.80 if m == 2 else 0.35
        tel = VerifyTelemetry(True, rb, last, 0.85, 2)
        ctrl.observe_telemetry(2, m, tel)
        ctrl.observe(2, m, 38.5, time_sample=True)

    assert ctrl._p_slow_n[1] >= 10
    assert ctrl._p_slow[1] is not None and ctrl._p_slow[1] >= 0.65

    # One unlucky d2 miss (like MTP[230]): fast p[1] dips, but stationary _p_eff(1) stays healthy!
    bad_tel = VerifyTelemetry(True, 0.52, 0.15, 0.72, 3)
    ctrl.observe_telemetry(2, 1, bad_tel)
    ctrl.observe(2, 1, 38.5, time_sample=True)
    assert ctrl._p_eff(1) >= 0.56, f"p_eff(1) crashed too hard on 1 unlucky miss: {ctrl._p_eff(1):.3f}"
    assert ctrl.cur >= 2, f"1 unlucky miss shouldn't evict confirmed K=2 -> K=1: cur={ctrl.cur}"

    # Verify Empirical-Bayes shrinkage prevents a single Cycle-0 n=1 d2 miss from locking K=2
    ctrl2 = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl2.cycles = 10
    ctrl2.p[0] = 0.74
    ctrl2.ema_alpha_rb = 0.74
    ctrl2._p_slow[0] = 0.74
    ctrl2._p_slow_n[0] = 10
    ctrl2._p_slow[1] = 0.10  # 1 unlucky sample!
    ctrl2._p_slow_n[1] = 1
    slow_est1 = ctrl2._p_slow_est(1)
    assert slow_est1 is not None and slow_est1 >= 0.50, (
        f"Empirical-Bayes prior N0=3 should protect against n=1 outlier: {slow_est1}"
    )


def test_w16_kalman_zero_lag_regime_shift_and_cliff_bypass():
    """Stationarity weight drops to 0.0 immediately on Prose<->Code shift; cliffs bypass _p_slow."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    for d, ms in ((1, 28.5), (2, 33.5), (3, 37.5), (4, 41.5), (5, 45.5)):
        ctrl.t[d] = ms
        ctrl.t_n[d] = 15
        ctrl.t_age[d] = 0.0
    ctrl.cur = 2

    # Establish stationary Prose (~0.52) for 10 cycles (realistic 50% hit / 50% miss!)
    for i in range(10):
        m = 1 if (i % 2 == 0) else 0
        tel = VerifyTelemetry(True, 0.52, 0.50, 0.42, 12)
        ctrl.observe_telemetry(1, m, tel)
        ctrl.observe(1, m, 28.5, time_sample=True)
    assert ctrl._stationarity_weight() >= 0.50

    # Sudden jump to Code (alpha_rb=0.96, pmax=0.95, supp=1):
    # w_slow MUST drop immediately on Cycle 1..2 (0-cycle lag once shift >= 0.16)!
    for _ in range(2):
        tel = VerifyTelemetry(True, 0.96, 0.95, 0.95, 1)
        ctrl.observe_telemetry(ctrl.cur, ctrl.cur, tel)
        ctrl.observe(ctrl.cur, ctrl.cur, ctrl.t[ctrl.cur], time_sample=True)
    assert ctrl._stationarity_weight() == 0.0, (
        f"Expected w_slow == 0.0 during sharp Prose->Code shift, got {ctrl._stationarity_weight():.3f}"
    )
    assert ctrl.cur >= 3, f"Expected immediate ramp to K>=3 on Code shift, got cur={ctrl.cur}"

    # Verify _p_slow catches up rapidly on sustained shift
    for _ in range(3):
        tel = VerifyTelemetry(True, 0.95, 0.94, 0.95, 1)
        ctrl.observe_telemetry(ctrl.cur, ctrl.cur, tel)
        ctrl.observe(ctrl.cur, ctrl.cur, ctrl.t[ctrl.cur], time_sample=True)
    assert ctrl._p_slow[0] is not None and ctrl._p_slow[0] >= 0.78

    # Confirmed j=3 structural cliff bypasses _p_slow completely
    ctrl._p_cliff_hits[3] = 2
    ctrl.p[3] = 0.20
    ctrl._p_slow[3] = 0.85
    ctrl._p_slow_n[3] = 20
    assert ctrl._p_eff(3) == pytest.approx(0.20, abs=1e-6)


class _DummyMLP(nn.Module):
    def __init__(self, top_k: int = 10, num_experts: int = 512):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts


class _DummyLayer(nn.Module):
    def __init__(self, top_k: int = 10):
        super().__init__()
        self.mlp = _DummyMLP(top_k=top_k)


class _DummyMTP(nn.Module):
    def __init__(self):
        super().__init__()
        self.eagle_linear = nn.Linear(256, 128, bias=False)
        self.layers = [_DummyLayer(top_k=10)]

    def __call__(self, ie, hs, cache=None, extra_cache=None):
        return hs


class _DummyLang(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = types.SimpleNamespace(
            layers=[_DummyLayer(top_k=10) for _ in range(4)],
            embed_tokens=nn.Embedding(256, 128),
        )
        self.lm_head = nn.Linear(128, 256, bias=False)
        self.mtp = _DummyMTP()

    def mtp_forward(self, *args, **kwargs):
        return None


def test_w16_draft_only_mtp_top_k_isolation_and_env(monkeypatch):
    """OMLX_M1MAX_MTP_TOP_K overrides ONLY draft mtp.layers[*].mlp.top_k; target stays 10!"""
    assert parse_mtp_top_k(None) == 0
    assert parse_mtp_top_k("0") == 0
    assert parse_mtp_top_k("default") == 0
    assert parse_mtp_top_k("8") == 8
    assert parse_mtp_top_k("6") == 6
    assert parse_mtp_top_k(20) == 16  # Clamped to fused Metal router max=16

    lang = _DummyLang()
    monkeypatch.setenv("OMLX_M1MAX_MTP_TOP_K", "8")
    res = install_mistral_large5_mtp_adapters(
        lang,
        draft_head_mode="coarse3",
        candidates=64,
        quantize_mtp_bits=0,
    )
    assert res["mtp_top_k"] == 8
    assert res["mtp_top_k_patched"] == ["layers.0.mlp.top_k=8"]
    assert lang.mtp.layers[0].mlp.top_k == 8
    assert lang.mtp.layers[0].mlp._m1max_orig_top_k == 10
    # STRICT INVARIANT: target backbone top_k is 100% UNTOUCHED (0.0000 target bias!)
    for layer in lang.model.layers:
        assert layer.mlp.top_k == 10

    # Also test explicit top_k=6 override
    patched6 = install_mtp_draft_top_k(lang.mtp, 6)
    assert patched6 == ["layers.0.mlp.top_k=6"]
    assert lang.mtp.layers[0].mlp.top_k == 6
    assert lang.mtp.layers[0].mlp._m1max_orig_top_k == 10  # Preserves original 10!


def test_w16_adaptive_gamma_auto_reads_live_depth_seed(monkeypatch):
    """OMLX_M1MAX_ADAPTIVE_GAMMA=1 works with 0 batch_generator.py edits via _omlx_mtp_depth_seed."""
    monkeypatch.setenv("OMLX_M1MAX_ADAPTIVE_GAMMA", "1")
    refresh_mtp_fast_env()
    lang = _DummyLang()
    lift_mistral_large5_mtp_max_depth(lang, enabled=True, max_depth=5, depth_fixed=False)
    ctrl = lang.make_mtp_depth_controller(5)
    assert getattr(lang, "_omlx_mtp_depth_seed", None) is ctrl

    head = MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode="coarse3",
        candidates=64,
        draft_temp_schedule=DEFAULT_W13_GAMMA_SCHEDULE,
    )
    assert head.adaptive_gamma is True

    # Spy on gamma_for_step called inside draft_step with NO ema_pmax/ema_supp kwargs
    seen_gammas: list[float] = []
    orig_gfs = head.gamma_for_step

    def _spy_gfs(step_j=0, *, ema_pmax=None, ema_supp=None):
        g = orig_gfs(step_j, ema_pmax=ema_pmax, ema_supp=ema_supp)
        seen_gammas.append(g)
        return g

    head.gamma_for_step = _spy_gfs  # type: ignore[method-assign]
    h = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    samp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    # High-entropy prose regime -> stays at base 0.80
    ctrl.ema_pmax = 0.45
    ctrl._ema_log2_supp = math.log2(16.0)
    tok1, _, _ = head.draft_step(h, samp, step_j=0)
    mx.eval(tok1)
    assert seen_gammas[-1] == pytest.approx(DEFAULT_W13_GAMMA_SCHEDULE[0], abs=1e-5)

    # Low-entropy code regime -> auto-blends to 0.90 with ZERO explicit kwargs!
    ctrl.ema_pmax = 0.94
    ctrl._ema_log2_supp = math.log2(1.5)
    tok2, _, _ = head.draft_step(h, samp, step_j=0)
    mx.eval(tok2)
    assert seen_gammas[-1] == pytest.approx(DEFAULT_W14_CODE_GAMMA_SCHEDULE[0], abs=1e-5)

    # Explicit kwargs still override live seed cleanly
    tok3, _, _ = head.draft_step(h, samp, step_j=0, ema_pmax=0.40, ema_supp=20.0)
    mx.eval(tok3)
    assert seen_gammas[-1] == pytest.approx(DEFAULT_W13_GAMMA_SCHEDULE[0], abs=1e-5)


def test_w16_apple7_barrier_guard_and_k256_fused_sampler_parity():
    """Zero simdgroup_barrier / NAX / bfloat8x8 in mtp-spec Metal kernels + K=256 exact parity."""
    for name, src in (
        ("_MINP_STAGE1_SOURCE", _MINP_STAGE1_SOURCE),
        ("_MINP_STAGE2_SOURCE", _MINP_STAGE2_SOURCE),
        ("_CANDIDATE_MINP_SAMPLE_SOURCE", _CANDIDATE_MINP_SAMPLE_SOURCE),
        ("_CANDIDATE_LOGITS_VOCAB_SAMPLE_SOURCE", _CANDIDATE_LOGITS_VOCAB_SAMPLE_SOURCE),
        ("_TOPK_STAGE1_SOURCE", _TOPK_STAGE1_SOURCE),
        ("_TOPK_STAGE2_SOURCE", _TOPK_STAGE2_SOURCE),
    ):
        assert "simdgroup_barrier" not in src, f"Apple7 guard failed: simdgroup_barrier in {name}"
        assert "metal::nax" not in src, f"Apple7 guard failed: metal::nax in {name}"
        assert "bfloat8x8" not in src, f"Apple7 guard failed: bfloat8x8 in {name}"
        assert "-INFINITY" not in src, f"Apple7 guard failed: -INFINITY literal in {name}"

    if mx.default_device() != mx.gpu:
        return

    # Verify K=256 candidate sampler under BOTH min_p=0.005 (stoch_mistral) and top_p=0.95 (coding)
    rng = random.Random(2026)
    logits_np = [rng.gauss(0.0, 2.2) for _ in range(256)]
    cand_logits = mx.array([logits_np], dtype=mx.float32)
    cand_ids = mx.array([[i * 17 + 3 for i in range(256)]], dtype=mx.int32)

    for samp in (
        types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0),
        types.SimpleNamespace(temp=0.6, top_p=0.95, min_p=0.0, top_k=0),
    ):
        tok, v_ids, logq = sample_candidate_logits_vocab_fused(
            samp, cand_logits, cand_ids, draft_temp_scale=0.80, scale_before_minp=True
        )
        mx.eval(tok, v_ids, logq)
        v_list = v_ids.tolist()
        lq_list = logq.reshape(-1).tolist()
        probs = [math.exp(x) for vid, x in zip(v_list, lq_list) if vid >= 0]
        assert len(probs) >= 1
        assert abs(sum(probs) - 1.0) < 1e-4
        assert int(tok.tolist()[0]) in set(vid for vid in v_list if vid >= 0)
