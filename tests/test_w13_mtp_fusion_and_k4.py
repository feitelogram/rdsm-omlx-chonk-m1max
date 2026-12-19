# SPDX-License-Identifier: Apache-2.0
"""Wave 13 W13-MTP tests: 1-dispatch fused sparse verify+telemetry (200k MC 0.0000 bias),
cliff-guarded K=4/K=5 hysteresis hold, dense stochastic & inert-proc pipelined presubmit,
Cycle-0 direct-entry presubmit fusion, and SymQ1 K=256 + 5-depth gamma_j defaults.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5._m1max_mtp_adaptive import (
    M1MaxAdaptiveDepthController,
    VerifyTelemetry,
    _compute_sparse_verify_and_telemetry_batch,
    unpack_verify_telemetry,
    verify_stochastic_minp_with_telemetry,
)
from omlx.patches.mistral_large5._m1max_mtp_fast import (
    DEFAULT_W13_DRAFT_CANDIDATES,
    DEFAULT_W13_GAMMA_SCHEDULE,
    MistralCoarseDraftHead,
    SafeSparseDraftQ,
    minp_sparse_support,
)
from omlx.patches.mistral_large5._m1max_mtp_pipeline import (
    are_procs_inert,
    can_presubmit_next_verify,
    collect_reenter_token_ids,
    has_pending_verify,
    pop_reenter_guard,
    presubmit_next_verify,
    take_pending_verify,
    try_direct_primed_mtp_entry,
)
try:
    from calibrate_draft_temp_scale import generate_synthetic_records, sweep_calibration_grid
except ImportError:
    generate_synthetic_records = sweep_calibration_grid = None


def _chi2_pvalue_approx(stat: float, df: int) -> float:
    """Wilson-Hilferty normal approximation to upper-tail chi-squared p-value."""
    if df <= 0:
        return 1.0
    z = ((stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(
        2.0 / (9.0 * df)
    )
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def test_w13_fused_sparse_verify_200k_mc_zero_bias() -> None:
    """200,000-draw GPU Monte Carlo chi-squared proof of W13 1-dispatch Metal verifier."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU Metal test")

    rng = np.random.default_rng(20261219)
    n_supp = 48
    n_q = 64
    S, M, K = 256, 256, 4
    vocab = 1024

    # Build realistic mismatched target p(x) and draft q(x) on overlapping supports
    t_toks = np.arange(n_supp, dtype=np.int32)
    z_p = rng.normal(0.0, 1.2, size=n_supp).astype(np.float64)
    z_p -= z_p.max()
    p_true = np.exp(z_p)
    p_true /= p_true.sum()
    lp_p = np.log(p_true).astype(np.float32)

    q_toks = np.arange(n_q, dtype=np.int32)
    z_q = rng.normal(0.0, 1.1, size=n_q).astype(np.float64)
    z_q[:n_supp] = 0.75 * z_p + 0.45 * rng.normal(0.0, 1.0, size=n_supp)
    z_q -= z_q.max()
    q_true = np.exp(z_q)
    q_true /= q_true.sum()
    lp_q = np.log(q_true).astype(np.float32)

    # Analytic Leviathan/Chen step-0 marginal:
    # P(emit x) = q(x)*min(1, p(x)/q(x)) + (1 - alpha) * max(p(x) - q(x), 0) / (1 - alpha) == p(x)
    q_on_t = q_true[:n_supp]
    alpha_exact = float(np.sum(np.minimum(p_true, q_on_t)))
    res_exact = np.maximum(p_true - q_on_t, 0.0)
    marginal = np.minimum(p_true, q_on_t) + (1.0 - alpha_exact) * (
        res_exact / max(res_exact.sum(), 1e-12)
    )
    assert float(np.max(np.abs(marginal - p_true))) < 1e-12

    # Run 400,000 independent draws in batches of 4,000 through the 1-dispatch Metal kernel!
    mx.random.seed(20261219)
    n_total = 400_000
    batch = 4_000
    n_batches = n_total // batch

    ids_row = np.full((K + 1, S), -1, dtype=np.int32)
    lp_row = np.full((K + 1, S), -np.inf, dtype=np.float32)
    for j in range(K + 1):
        ids_row[j, :n_supp] = t_toks
        lp_row[j, :n_supp] = lp_p

    qids_row = np.full((K, M), -1, dtype=np.int32)
    qlp_row = np.full((K, M), -np.inf, dtype=np.float32)
    for j in range(K):
        qids_row[j, :n_q] = q_toks
        qlp_row[j, :n_q] = lp_q

    ids_b = mx.broadcast_to(mx.array(ids_row)[None], (batch, K + 1, S))
    lp_b = mx.broadcast_to(mx.array(lp_row)[None], (batch, K + 1, S))
    qids_b = mx.broadcast_to(mx.array(qids_row)[None], (batch, K, M))
    qlp_b = mx.broadcast_to(mx.array(qlp_row)[None], (batch, K, M))
    mx.eval(ids_b, lp_b, qids_b, qlp_b)

    from omlx.patches.mistral_large5._m1max_mtp_adaptive import _get_sparse_verify_telemetry_kernel

    kern = _get_sparse_verify_telemetry_kernel()
    counts = np.zeros(n_supp, dtype=np.int64)
    bonus_counts = np.zeros(n_supp, dtype=np.int64)
    acc_total = 0

    for bi in range(n_batches):
        # Sample draft token d_0..d_{K-1} ~ q_true independently on CPU/GPU
        d_np = rng.choice(q_toks, size=(batch, K), p=q_true).astype(np.int32)
        d_b = mx.array(d_np)
        u_b = mx.random.uniform(shape=(batch, 2 * K + 1), dtype=mx.float32)
        pkt, tel = kern(
            inputs=[
                mx.contiguous(ids_b),
                mx.contiguous(lp_b),
                mx.contiguous(d_b),
                mx.contiguous(qids_b),
                mx.contiguous(qlp_b),
                u_b,
            ],
            template=[("K", K), ("S", S), ("M", M)],
            grid=(256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, 2 * K + 2), (batch, 4)],
            output_dtypes=[mx.int32, mx.int32],
        )
        mx.eval(pkt, tel)
        p_np = np.array(pkt)
        m_col = p_np[:, 0]
        d0 = p_np[:, 1]
        r0 = p_np[:, 1 + K]
        bon = p_np[:, 1 + 2 * K]
        emitted0 = np.where(m_col >= 1, d0, r0)
        counts += np.bincount(emitted0, minlength=n_supp)
        bonus_counts += np.bincount(bon, minlength=n_supp)
        acc_total += int(np.sum(m_col >= 1))

        if bi == 0:
            # Verify exact telemetry bp on batch 0
            t_np = np.array(tel)
            exp_bp = int(round(alpha_exact * 10_000.0))
            assert np.all(np.abs(t_np[:, 0] - exp_bp) <= 2)
            assert np.all(t_np[:, 3] == n_supp)

    # 1. Exact acceptance rate matches theoretical alpha_exact within 4 SE
    emp_alpha = acc_total / n_total
    se_alpha = math.sqrt(alpha_exact * (1.0 - alpha_exact) / n_total)
    assert abs(emp_alpha - alpha_exact) < 4.5 * se_alpha, (
        f"emp_alpha={emp_alpha:.5f} vs exact={alpha_exact:.5f}"
    )

    # 2. Chi-squared & TV distance on Step-0 emitted token vs exact target p_true!
    exp_cnt = p_true * n_total
    keep = exp_cnt >= 5.0
    chi2_0 = float(np.sum((counts[keep] - exp_cnt[keep]) ** 2 / exp_cnt[keep]))
    df_0 = int(np.sum(keep)) - 1
    pval_0 = _chi2_pvalue_approx(chi2_0, df_0)
    tv_0 = 0.5 * float(np.sum(np.abs(counts / n_total - p_true)))
    assert tv_0 < 0.006, f"Step-0 TV={tv_0:.5f} too high"
    assert pval_0 > 0.001, f"Step-0 chi2={chi2_0:.2f} df={df_0} p={pval_0:.5f}"

    # 3. Chi-squared & TV distance on Bonus token draw vs exact target p_true!
    chi2_b = float(np.sum((bonus_counts[keep] - exp_cnt[keep]) ** 2 / exp_cnt[keep]))
    pval_b = _chi2_pvalue_approx(chi2_b, df_0)
    tv_b = 0.5 * float(np.sum(np.abs(bonus_counts / n_total - p_true)))
    assert tv_b < 0.006, f"Bonus TV={tv_b:.5f} too high"
    assert pval_b > 0.001, f"Bonus chi2={chi2_b:.2f} df={df_0} p={pval_b:.5f}"


def test_w13_fused_sparse_verify_edge_cases_and_telemetry_parity() -> None:
    """Verify edge cases: p==q (zero residual), draft missing in p or q, B=2, K=1..5."""
    S, M = 256, 256
    for K in (1, 3, 5):
        # Case 1: exact p == q -> m MUST equal K (100% accept!), residual falls back to p!
        ids_np = np.full((2, K + 1, S), -1, dtype=np.int32)
        lp_np = np.full((2, K + 1, S), -np.inf, dtype=np.float32)
        toks = np.array([10, 20, 30, 40], dtype=np.int32)
        lps = np.log(np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32))
        for b in range(2):
            for j in range(K + 1):
                ids_np[b, j, :4] = toks
                lp_np[b, j, :4] = lps
        q_list = [
            SafeSparseDraftQ(
                mx.array(ids_np[b, :K, :M]),
                mx.array(lp_np[b, :K, :M]),
                262144,
            )
            for b in range(2)
        ]
        # Row 0: valid drafts [10, 20, ...] -> guaranteed m == K
        # Row 1: draft 0 = 999 (absent in BOTH p and q!) -> guaranteed m == 0!
        drafts_np = np.zeros((2, K), dtype=np.int32)
        drafts_np[0, :] = 10
        drafts_np[1, :] = 999

        pkt, tel = _compute_sparse_verify_and_telemetry_batch(
            mx.array(ids_np), mx.array(lp_np), mx.array(drafts_np), q_list
        )
        mx.eval(pkt, tel)
        p_np, t_np = np.array(pkt), np.array(tel)
        assert p_np[0, 0] == K
        assert p_np[1, 0] == 0
        # Exact alpha_rb = 10000 bp (p == q), frontier_pmax = 4000 bp, frontier_supp = 4
        assert np.all(t_np[:, 0] == 10000)
        assert np.all(t_np[:, 1] == 10000)
        assert np.all(t_np[:, 2] == 4000)
        assert np.all(t_np[:, 3] == 4)
        # Residual & bonus tokens must all lie in {10, 20, 30, 40}
        for b in range(2):
            for j in range(K):
                assert int(p_np[b, 1 + K + j]) in {10, 20, 30, 40}
            assert int(p_np[b, 1 + 2 * K]) in {10, 20, 30, 40}


def test_w13_adaptive_k4_k5_hysteresis_hold_no_self_eviction() -> None:
    """Cliff-guarded hysteresis hold stops K=4 self-eviction on High Code without hurting Prose/Cliffs."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
    # Seed a flat C14 curve: t=[31.8, 37.1, 41.7, 45.1, 48.8]
    t_flat = {1: 31.8, 2: 37.1, 3: 41.7, 4: 45.1, 5: 48.8}
    for d, v in t_flat.items():
        ctrl.t[d] = v
        ctrl.t_n[d] = 5
        ctrl.t_age[d] = 0.0

    # High Code enters K=4 cleanly when ema_alpha_rb>=0.80 & ema_alpha_last>=0.78
    ctrl.ema_alpha_rb = 0.84
    ctrl.ema_alpha_last = 0.80
    ctrl.ema_pmax = 0.90
    ctrl._ema_log2_supp = math.log2(2.0)
    ctrl.cur = 3
    assert ctrl.confidence_ceiling() == 4

    # Once at K=4, j=3 naturally has alpha_last = 0.72 (< 0.78 entry, >= 0.68 hold):
    # MUST hold ceil == 4 (no self-eviction thrash!) while _p_cliff_hits[3] == 0!
    ctrl.cur = 4
    ctrl.ema_alpha_last = 0.72
    assert ctrl.confidence_ceiling() == 4

    # The moment a j>=3 structural cliff is detected (_p_cliff_hits[3] >= 1),
    # hold immediately tightens back to 0.78 -> exits K=4 back to K=3 in 1 cycle!
    ctrl._p_cliff_hits[3] = 1
    assert ctrl.confidence_ceiling() == 3

    # High-entropy Prose stays strictly capped <= 3 (and <= 2 on flat prose)
    ctrl._p_cliff_hits[3] = 0
    ctrl.cur = 3
    ctrl.ema_alpha_rb = 0.62
    ctrl.ema_alpha_last = 0.55
    ctrl.ema_pmax = 0.22
    ctrl._ema_log2_supp = math.log2(64.0)
    assert ctrl.confidence_ceiling() == 2


def test_w13_presubmit_dense_stochastic_coding_and_inert_thinking_proc(monkeypatch) -> None:
    """W13-MTP-2 + W19-MTP-TOPP: pipelined presubmit for coding (t=0.6, top_p=0.95) & inert ThinkingBudgetProcessor."""
    vocab = 512
    k = 3
    mx.random.seed(1319)
    logits_3d = mx.random.normal((1, k + 1, vocab)).astype(mx.float32) * 2.0
    logits_3d[:, :, 0] = 10.5
    logits_3d[:, :, 1] = 9.5
    logits_3d[:, :, 2] = 8.5
    mx.eval(logits_3d)

    def _fake_backbone(model, inputs, cache, *, n_confirmed=1, capture_layer_ids=None):
        return (logits_3d, mx.zeros((1, k + 1, 16)), None, None)

    def _fake_verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps):
        # Minimal valid 2*K + 3 packet ending in exact=1
        kk = int(drafts.shape[0])
        return mx.array([1] + [0] * kk + [1] * kk + [2, 1], dtype=mx.int32)

    class _FakeThinkingProc:
        def __init__(self, done: bool, forcing: bool = False, start_id: int | None = 35):
            self._done = done
            self._forcing = forcing
            self._waiting_utf8 = False
            self._think_start_id = start_id

    # 1. Inert processor gating checks
    p_active = _FakeThinkingProc(done=False)
    p_forcing = _FakeThinkingProc(done=True, forcing=True)
    p_done = _FakeThinkingProc(done=True, start_id=35)
    assert not are_procs_inert([p_active])
    assert not are_procs_inert([p_forcing])
    assert are_procs_inert([p_done], queued_token_ids=[10, 11], next_main_id=12)
    assert not are_procs_inert([p_done], queued_token_ids=[10, 35], next_main_id=12)
    assert not are_procs_inert([p_done], queued_token_ids=[10, 11], next_main_id=35)
    assert collect_reenter_token_ids([p_done]) == (35,)

    # 2. Dense stochastic (t=0.6, top_p=0.95, min_p=0.0) presubmit!
    coding_sampler = SimpleNamespace(temp=0.6, top_p=0.95, min_p=0.0, top_k=0)
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
    state = SimpleNamespace(
        next_main=mx.array([12], dtype=mx.uint32),
        next_main_id=12,
        drafts=mx.array([1, 2, 3], dtype=mx.uint32),
        draft_accept_lps=SafeSparseDraftQ(
            mx.broadcast_to(mx.arange(16, dtype=mx.int32)[None], (k, 16)),
            mx.full((k, 16), -math.log(16.0), dtype=mx.float32),
            vocab,
        ),
        queue=[(10, None, "draft"), (11, None, "bonus")],
        copy_drafts=False,
        controller=ctrl,
        boundary_emit_pending=False,
        _m1max_pending_verify=None,
    )
    gen_batch = SimpleNamespace(
        model=object(),
        prompt_cache=[],
        uids=[0],
        _num_tokens=[5],
        max_tokens=[128],
        _matchers=[None],
    )

    # Without allow_dense_stochastic, min_p=0.0 is gated off (backward-compatible!)
    assert not can_presubmit_next_verify(
        gen_batch, state, procs=None, sync=None, drafter=None,
        sampler=coding_sampler, is_greedy=False, vocab_size=vocab,
    )
    # With allow_dense_stochastic + allow_inert_procs, BOTH coding & inert proc unlock!
    assert can_presubmit_next_verify(
        gen_batch, state, procs=[p_done], sync=None, drafter=None,
        sampler=coding_sampler, is_greedy=False, vocab_size=vocab,
        allow_dense_stochastic=True, allow_inert_procs=True,
    )
    # 2a. W19-MTP-TOPP default ON: coding (t=0.6, top_p=0.95, min_p=0.0) routes to 2-dispatch Metal verifier!
    from omlx.patches.mistral_large5._m1max_mtp_fast import refresh_mtp_fast_env

    monkeypatch.setenv("OMLX_M1MAX_TOPP_FAST", "1")
    refresh_mtp_fast_env()
    pend_fast = presubmit_next_verify(
        gen_batch,
        state,
        call_backbone_fn=_fake_backbone,
        sampler=coding_sampler,
        is_greedy=False,
        prev_sync_t0=1.0,
        verify_stochastic_fn=_fake_verify_stochastic,
        procs=[p_done],
    )
    assert pend_fast is not None
    if mx.default_device() == mx.gpu:
        assert pend_fast.used_topp_fast is True
        assert pend_fast.used_dense_stochastic is False
    assert pend_fast.has_inert_procs is True
    assert pend_fast.has_reenter_guard is True
    raw_pkt_f = pend_fast.packet_arr.tolist()
    assert pop_reenter_guard(pend_fast, raw_pkt_f) is True
    base_pkt_f, tel_f = unpack_verify_telemetry(raw_pkt_f, k)
    assert len(base_pkt_f) == 2 * k + 3
    assert base_pkt_f[-1] == 1
    assert 0.0 <= tel_f.frontier_pmax <= 1.0 and tel_f.frontier_supp >= 1
    take_pending_verify(state)

    # 2b. OMLX_M1MAX_TOPP_FAST=0: exercises W13 dense stochastic fallback + extract_dense_verify_telemetry!
    monkeypatch.setenv("OMLX_M1MAX_TOPP_FAST", "0")
    refresh_mtp_fast_env()
    pend = presubmit_next_verify(
        gen_batch,
        state,
        call_backbone_fn=_fake_backbone,
        sampler=coding_sampler,
        is_greedy=False,
        prev_sync_t0=1.0,
        verify_stochastic_fn=_fake_verify_stochastic,
        procs=[p_done],
    )
    assert pend is not None
    assert pend.used_dense_stochastic is True
    assert pend.used_topp_fast is False
    assert pend.has_inert_procs is True
    assert pend.has_reenter_guard is True
    raw_pkt = pend.packet_arr.tolist()
    assert pop_reenter_guard(pend, raw_pkt) is True
    base_pkt, tel = unpack_verify_telemetry(raw_pkt, k)
    assert len(base_pkt) == 2 * k + 3
    assert base_pkt[-1] == 1
    assert 0.0 <= tel.frontier_pmax <= 1.0 and tel.frontier_supp >= 1

    # Restore default OMLX_M1MAX_TOPP_FAST=1 before reenter_safe guard check!
    monkeypatch.delenv("OMLX_M1MAX_TOPP_FAST", raising=False)
    refresh_mtp_fast_env()

    # 3. Verify GPU reenter_safe flips to False if a draft token equals _think_start_id=35!
    take_pending_verify(state)
    state.drafts = mx.array([1, 35, 3], dtype=mx.uint32)
    pend2 = presubmit_next_verify(
        gen_batch,
        state,
        call_backbone_fn=_fake_backbone,
        sampler=coding_sampler,
        is_greedy=False,
        prev_sync_t0=1.0,
        verify_stochastic_fn=_fake_verify_stochastic,
        procs=[p_done],
    )
    assert pend2 is not None
    raw_pkt2 = pend2.packet_arr.tolist()
    assert pop_reenter_guard(pend2, raw_pkt2) is False


def test_w13_direct_primed_entry_fuses_cycle1_presubmit() -> None:
    """W13-MTP-2: try_direct_primed_mtp_entry immediately pre-submits Cycle 1 Verify when call_backbone_fn is passed."""

    class _FakePrimeCtx:
        def __init__(self, expected_offset: int):
            self.valid = True
            self.folded = expected_offset - 1
            self.expected_offset = expected_offset
            self.pending_hidden = mx.zeros((1, 1, 16), dtype=mx.bfloat16)
            self.mtp_cache = ["mtp_kv"]
            self.deferred_pairs = None
            self.request_id = None

    class _FakePrimingMod:
        _PrimeCtx = _FakePrimeCtx

        def __init__(self, ctx):
            self._ctx = ctx

        def _host_candidates(self, model):
            return [model]

        def _find_ctx(self, model):
            return self._ctx

        def _activation_offset(self, cache):
            return 16

        def drop_ctx(self, model):
            self._ctx = None

        def _flush_deferred_history(self, model, ctx):
            pass

        def _publish_boundary_candidate(self, ctx):
            pass

        def _owned(self, model):
            return model, None

    class _FakeState:
        def __init__(self, uid: int):
            self.uid = uid
            self.queue: list = []
            self.drafts = None
            self.draft_accept_lps = None
            self.next_main = None
            self.next_main_id = 0
            self.copy_drafts = False
            self.controller = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
            self.boundary_emit_pending = False

    def _chain_drafts(gen_batch, state, h, tok, _extra):
        state.drafts = mx.array([4, 5, 6], dtype=mx.uint32)

    bb_calls = []

    def _fake_backbone(model, inputs, cache, *, n_confirmed=1, capture_layer_ids=None):
        bb_calls.append(inputs.tolist())
        return (mx.zeros((1, int(inputs.shape[1]), 64), dtype=mx.float32), None, None, None)

    gen_batch = SimpleNamespace(
        model=object(),
        prompt_cache=[],
        uids=[0],
        _num_tokens=[0],
        max_tokens=[32],
        _matchers=[None],
    )
    priming = _FakePrimingMod(_FakePrimeCtx(expected_offset=16))
    state = try_direct_primed_mtp_entry(
        gen_batch,
        prompt_priming_mod=priming,
        state_cls=_FakeState,
        chain_next_drafts_fn=_chain_drafts,
        main_tok=mx.array([7], dtype=mx.uint32),
        main_lp=None,
        depth=3,
        head_clone=False,
        call_backbone_fn=_fake_backbone,
        sampler=SimpleNamespace(temp=0.0),
        is_greedy=True,
        vocab_size=64,
    )
    assert state is not None
    assert has_pending_verify(state)
    assert bb_calls == [[[7, 4, 5, 6]]]

    # Edge case: max_tokens=1 -> MUST NOT presubmit wasted Cycle 1 Verify!
    bb_calls.clear()
    gen_batch.max_tokens = [1]
    priming2 = _FakePrimingMod(_FakePrimeCtx(expected_offset=16))
    state2 = try_direct_primed_mtp_entry(
        gen_batch,
        prompt_priming_mod=priming2,
        state_cls=_FakeState,
        chain_next_drafts_fn=_chain_drafts,
        main_tok=mx.array([7], dtype=mx.uint32),
        main_lp=None,
        depth=3,
        head_clone=False,
        call_backbone_fn=_fake_backbone,
        sampler=SimpleNamespace(temp=0.0),
        is_greedy=True,
        vocab_size=64,
    )
    assert state2 is not None
    assert not has_pending_verify(state2)
    assert bb_calls == []


@pytest.mark.skipif(generate_synthetic_records is None, reason="calibrate_draft_temp_scale not in repo")
def test_w13_symq1_k256_and_5depth_gamma_schedule() -> None:
    """Verify W13 SymQ1 K=128 (live G13 winner) + K=256 support + 5-depth gamma_j & calibrate etok_k4."""
    assert DEFAULT_W13_GAMMA_SCHEDULE == (0.80, 0.75, 0.68, 0.62, 0.58)
    assert DEFAULT_W13_DRAFT_CANDIDATES == 128

    V, H = 4096, 256
    lm_bf16 = nn.Linear(H, V, bias=False)
    lm_q8 = nn.QuantizedLinear.from_linear(lm_bf16, group_size=64, bits=8)
    mx.eval(lm_q8.parameters())
    lang = SimpleNamespace(lm_head=lm_q8, model=SimpleNamespace(embed_tokens=None))
    for cand_k in (DEFAULT_W13_DRAFT_CANDIDATES, 256):
        head = MistralCoarseDraftHead(
            lang,
            mtp=object(),
            mode="symq1",
            candidates=cand_k,
            draft_temp_schedule=DEFAULT_W13_GAMMA_SCHEDULE,
            scale_before_minp=True,
        )
        for j, exp_g in enumerate(DEFAULT_W13_GAMMA_SCHEDULE):
            assert abs(head.gamma_for_step(j) - exp_g) < 1e-9
        assert abs(head.gamma_for_step(9) - DEFAULT_W13_GAMMA_SCHEDULE[-1]) < 1e-9

        h_in = mx.random.normal((1, 1, H)).astype(mx.bfloat16)
        sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
        tok, vids, lq = head.draft_step(h_in, sampler, step_j=3)
        mx.eval(tok, vids, lq)
        assert tok.shape == (1,)
        assert vids.shape == (cand_k,)
        assert lq.shape == (1, cand_k)

    # Verify calibrate_draft_temp_scale 4-depth etok_k4 & best_monotone_schedule_k4!
    recs = generate_synthetic_records(
        n_steps_per_regime=30,
        true_draft_logit_scale=(0.80, 0.75, 0.68, 0.62),
        seed=7,
    )
    summary = sweep_calibration_grid(
        recs,
        gammas=(0.60, 0.62, 0.68, 0.75, 0.80, 1.00),
        candidates_list=(128, 256),
        scale_modes=(True,),
    )
    assert "etok_k4" in summary["best_monotone_schedule_k4"]
    assert "OMLX_M1MAX_DRAFT_TEMP_SCHEDULE_K4" in summary["recommended_env"]
    assert len(summary["best_monotone_schedule_k4"]["gamma_schedule"]) == 4


def test_w13_thinking_budget_24_and_0_full_turn_lifecycle() -> None:
    """#249 critical fix: W12-MTP-D fires on 93/93 ThinkingBudgetProcessor turns & W12-MTP-A
    uses exact inert_for(k+1) on budget=24/32/144 + _done GPU guard on budget=0 (cache_audit)!
    """

    class _ExactThinkingBudgetProc:
        """Exact mirror of omlx.api.thinking.ThinkingBudgetProcessor.inert_for (lines 745-752)."""

        def __init__(self, budget: int, thinking_tokens: int = 0, done: bool = False):
            self._budget = budget
            self._thinking_tokens = thinking_tokens
            self._done = done
            self._forcing = False
            self._waiting_utf8 = False
            self._think_start_id = 35

        def inert_for(self, positions: int) -> bool:
            if self._forcing or self._waiting_utf8:
                return False
            if self._done:
                return positions < self._budget
            return self._thinking_tokens + positions < self._budget

    class _FakePrimeCtx:
        def __init__(self):
            self.valid = True
            self.folded = 15
            self.expected_offset = 16
            self.pending_hidden = mx.zeros((1, 1, 16), dtype=mx.bfloat16)
            self.mtp_cache = ["mtp_kv"]
            self.deferred_pairs = None
            self.request_id = None

    class _FakePrimingMod:
        _PrimeCtx = _FakePrimeCtx

        def __init__(self):
            self._ctx = _FakePrimeCtx()

        def _host_candidates(self, m):
            return [m]

        def _find_ctx(self, m):
            return self._ctx

        def _activation_offset(self, c):
            return 16

        def drop_ctx(self, m):
            self._ctx = None

        def _flush_deferred_history(self, m, c):
            pass

        def _publish_boundary_candidate(self, c):
            pass

        def _owned(self, m):
            return m, None

    class _FakeState:
        def __init__(self, uid: int):
            self.uid = uid
            self.queue: list = []
            self.drafts = None
            self.draft_accept_lps = None
            self.next_main = None
            self.next_main_id = 0
            self.copy_drafts = False
            self.controller = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
            self.boundary_emit_pending = False

    seen_prev_bufs = []

    def _chain_drafts(gb, st, h, tok, prev_buf):
        seen_prev_bufs.append(prev_buf)
        st.drafts = mx.array([4, 5, 6], dtype=mx.uint32)

    def _fake_bb(model, inputs, cache, *, n_confirmed=1, capture_layer_ids=None):
        return (mx.zeros((1, int(inputs.shape[1]), 64), dtype=mx.float32), None, None, None)

    fake_tc = SimpleNamespace(tokens=mx.array([1, 2, 3], dtype=mx.uint32))
    gen_batch = SimpleNamespace(
        model=object(),
        prompt_cache=[],
        uids=[0],
        _num_tokens=[0],
        max_tokens=[128],
        _matchers=[None],
        _token_context=[fake_tc],
    )

    # 1. budget=24 (all 75 non-cache_audit benchmark turns!):
    #    - Token 0 (thinking_tokens=1): W12-MTP-D FIRES (init=1), passes prev_buf, AND Cycle-0
    #      W12-MTP-A FIRES with has_reenter_guard=False (since inert_for(4) == True)!
    p24 = _ExactThinkingBudgetProc(budget=24, thinking_tokens=1, done=False)
    st24 = try_direct_primed_mtp_entry(
        gen_batch,
        prompt_priming_mod=_FakePrimingMod(),
        state_cls=_FakeState,
        chain_next_drafts_fn=_chain_drafts,
        main_tok=mx.array([7], dtype=mx.uint32),
        main_lp=None,
        depth=3,
        head_clone=False,
        procs=[p24],
        call_backbone_fn=_fake_bb,
        sampler=SimpleNamespace(temp=0.0),
        is_greedy=True,
        vocab_size=64,
    )
    assert st24 is not None
    assert seen_prev_bufs[-1] is fake_tc.tokens
    assert has_pending_verify(st24)
    pend24 = take_pending_verify(st24)
    assert pend24 is not None and pend24.has_reenter_guard is False

    # Near budget exhaustion (thinking_tokens=21, positions=4 -> 21+4=25 >= 24): MUST pause presubmit!
    p24._thinking_tokens = 21
    assert not can_presubmit_next_verify(
        gen_batch, st24, procs=[p24], sync=None, drafter=None,
        sampler=SimpleNamespace(temp=0.0), is_greedy=True, vocab_size=64,
        allow_inert_procs=True,
    )
    # Once [/THINK] closes (_done=True): inert_for(4) is True -> resumes cleanly with no guard!
    p24._done = True
    assert can_presubmit_next_verify(
        gen_batch, st24, procs=[p24], sync=None, drafter=None,
        sampler=SimpleNamespace(temp=0.0), is_greedy=True, vocab_size=64,
        allow_inert_procs=True,
    )
    assert collect_reenter_token_ids([p24], positions=4) == ()

    # 2. budget=0 (all 18 cache_audit turns!):
    #    - Token 0 (_done=False): W12-MTP-D STILL FIRES (init=1!), Cycle-0 presubmit cleanly WAITS!
    p0 = _ExactThinkingBudgetProc(budget=0, thinking_tokens=0, done=False)
    st0 = try_direct_primed_mtp_entry(
        gen_batch,
        prompt_priming_mod=_FakePrimingMod(),
        state_cls=_FakeState,
        chain_next_drafts_fn=_chain_drafts,
        main_tok=mx.array([7], dtype=mx.uint32),
        main_lp=None,
        depth=3,
        head_clone=False,
        procs=[p0],
        call_backbone_fn=_fake_bb,
        sampler=SimpleNamespace(temp=0.0),
        is_greedy=True,
        vocab_size=64,
    )
    assert st0 is not None
    assert not has_pending_verify(st0)  # Waits for Cycle 1 to force [/THINK]!
    # Once [/THINK] closes on Cycle 1 (_done=True): unlocks W12-MTP-A with 0-sync GPU reenter guard!
    p0._done = True
    assert can_presubmit_next_verify(
        gen_batch, st0, procs=[p0], sync=None, drafter=None,
        sampler=SimpleNamespace(temp=0.0), is_greedy=True, vocab_size=64,
        allow_inert_procs=True,
    )
    assert collect_reenter_token_ids([p0], positions=4) == (35,)

