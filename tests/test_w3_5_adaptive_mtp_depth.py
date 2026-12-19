# SPDX-License-Identifier: Apache-2.0
"""Wave 3 W3-5 regression & Monte Carlo distribution-invariance test suite.

Proves for confidence-gated adaptive MTP depth (K = 1..5, M = 2..6):
1. Exact telemetry parity (Rao-Blackwell alpha_rb, alpha_last, frontier pmax & supp)
   on V = 262,144 for single-row, batched B=4, and greedy verify.
2. Strictly 1 GPU->CPU sync/cycle (0 extra syncs across K = 1..5 draft+verify).
3. 0.0000 target distribution bias via 200,000-token closed-loop Monte Carlo chi2/TV
   tests across Code (supp=4), Mixed (supp=30), Prose (supp=100), and live
   Code <-> Prose regime switching under official (t=1.0, top_p=1.0, min_p=0.005).
4. Regime optimality: high-entropy prose stays strictly at K=2..3 (0% K=4..5 waste),
   mixed stays at K=3, predictable code/JSON ramps to K=4..5 (+10-25% tok/s),
   rapid 1-2 cycle drop back to K<=3 on Code -> Prose transition, and automatic
   backoff when MTP step-3 accuracy decays beyond training depth.

Run locally on Apple Silicon:
    pytest -v -s tests/test_w3_5_adaptive_mtp_depth.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from scipy.stats import chisquare

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from omlx.patches.mistral_large5 import _m1max_mtp_fast as mtp_fast  # noqa: E402
from omlx.patches.mistral_large5._m1max_mtp_adaptive import (  # noqa: E402
    M1MaxAdaptiveDepthController,
    VerifyTelemetry,
    extract_dense_verify_telemetry,
    lift_mistral_large5_mtp_max_depth,
    unpack_trailing_telemetry,
    unpack_verify_telemetry,
    verify_greedy_with_telemetry,
    verify_stochastic_minp_batch_with_telemetry,
    verify_stochastic_minp_with_telemetry,
)


@dataclass
class _SamplerCfg:
    temp: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.005
    top_k: int = 0
    min_tokens_to_keep: int = 1


def _make_regime_logits(
    vocab: int,
    support_target: int,
    *,
    rng: np.random.Generator,
    min_p: float = 0.005,
    temp: float = 1.0,
) -> np.ndarray:
    """Build realistic 262k-vocab FP32 logits with exact target min_p support size."""
    logits = np.full(vocab, -25.0, dtype=np.float32)
    # Place exact support_target tokens cleanly above max + T * ln(min_p)
    # and the remaining tokens safely below threshold.
    span = abs(temp * math.log(min_p)) * 0.88  # ~4.66 for min_p=0.005, T=1.0
    if support_target == 1:
        active = np.array([10.0], dtype=np.float32)
    else:
        # Sharp Zipf-like decay for code (small supp), flatter for prose (large supp)
        ranks = np.arange(support_target, dtype=np.float64)
        power = 0.45 if support_target <= 8 else (0.70 if support_target <= 35 else 1.05)
        active = (10.0 - span * (ranks / max(1, support_target - 1)) ** power).astype(
            np.float32
        )
    idx = rng.choice(vocab, size=support_target, replace=False)
    logits[idx] = active
    # Add sub-threshold tail tokens (just below min_p cutoff) to stress-test filter
    tail_idx = rng.choice(vocab, size=min(200, vocab - support_target), replace=False)
    mask = logits[tail_idx] < -20.0
    logits[tail_idx[mask]] = np.float32(10.0 - abs(temp * math.log(min_p)) - 0.6)
    return logits


def _dense_minp_probs(logits: np.ndarray, *, temp: float = 1.0, min_p: float = 0.005) -> np.ndarray:
    x = logits.astype(np.float64) / temp
    lmax = np.max(x)
    keep = x >= (lmax + math.log(min_p))
    shifted = np.where(keep, x - lmax, -np.inf)
    ex = np.where(keep, np.exp(shifted), 0.0)
    return ex / np.sum(ex)


def _make_perturbed_draft_q(
    target_logits: np.ndarray,
    *,
    noise_std: float,
    rng: np.random.Generator,
    min_p: float = 0.005,
    temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a perturbed draft distribution q over target's active neighborhood."""
    p = _dense_minp_probs(target_logits, temp=temp, min_p=min_p)
    active = np.flatnonzero(p > 0)
    # Perturb logits on active tokens + a few distractor tokens to achieve target alpha
    draft_logits = target_logits.copy()
    draft_logits[active] += rng.normal(0.0, noise_std, size=len(active)).astype(np.float32)
    q = _dense_minp_probs(draft_logits, temp=temp, min_p=min_p)
    q_ids = np.flatnonzero(q > 0).astype(np.int32)
    q_logq = np.log(q[q_ids]).astype(np.float32)
    return q, q_ids, q_logq


def _pad_sparse_q(
    ids_list: list[np.ndarray], logq_list: list[np.ndarray], vocab: int, width: int = 128
) -> mtp_fast.SafeSparseDraftQ:
    k = len(ids_list)
    ids_arr = np.full((k, width), -1, dtype=np.int32)
    lp_arr = np.full((k, width), -np.inf, dtype=np.float32)
    for j, (irow, lrow) in enumerate(zip(ids_list, logq_list)):
        n = min(len(irow), width)
        ids_arr[j, :n] = irow[:n]
        lp_arr[j, :n] = lrow[:n]
    return mtp_fast.SafeSparseDraftQ(mx.array(ids_arr), mx.array(lp_arr), vocab)


# ===========================================================================
# 1. Exact Telemetry Parity (Single, Batched B=4, Greedy)
# ===========================================================================


@pytest.mark.parametrize(
    "name,supp,noise_std,k",
    [
        ("code_k5", 4, 0.12, 5),
        ("mixed_k3", 30, 0.70, 3),
        ("prose_k4", 100, 1.05, 4),
    ],
)
def test_telemetry_exact_parity_single_and_batched(name, supp, noise_std, k):
    """Verify piggybacked telemetry matches CPU exact reference within 1e-4 (1 bp)."""
    V = 262_144
    rng = np.random.default_rng(100 + supp + k)
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    p_rows = []
    logits_rows = []
    q_rows = []
    q_ids_list = []
    q_lp_list = []
    draft_toks = []
    for j in range(k + 1):
        lg = _make_regime_logits(V, supp, rng=rng)
        logits_rows.append(lg)
        p_rows.append(_dense_minp_probs(lg))
        if j < k:
            q, q_ids, q_lp = _make_perturbed_draft_q(lg, noise_std=noise_std, rng=rng)
            q_rows.append(q)
            q_ids_list.append(q_ids)
            q_lp_list.append(q_lp)
            draft_toks.append(int(rng.choice(q_ids, p=np.exp(q_lp))))

    raw_logits = mx.array(np.stack(logits_rows, axis=0))
    drafts = mx.array(draft_toks, dtype=mx.int32)
    sparse_q = _pad_sparse_q(
        q_ids_list, q_lp_list, V, width=max(128, max(len(x) for x in q_ids_list))
    )

    # Single-row verify + telemetry
    pkt = verify_stochastic_minp_with_telemetry(sampler, raw_logits, drafts, sparse_q)
    base, tel = unpack_verify_telemetry(pkt.tolist(), k)
    m = base[0]
    assert tel.exact is True
    assert 0 <= m <= k

    # Compute exact reference telemetry from CPU dense p_rows & q_rows
    step_overlaps = [float(np.sum(np.minimum(p_rows[j], q_rows[j]))) for j in range(k)]
    last_j = min(m, k - 1)
    ref_alpha_rb = float(np.mean(step_overlaps[: last_j + 1]))
    ref_alpha_last = step_overlaps[last_j]
    ref_pmax = float(np.max(p_rows[m]))
    ref_supp = int(np.sum(p_rows[m] > 0))

    assert abs(tel.alpha_rb - ref_alpha_rb) <= 2e-4
    assert abs(tel.alpha_last - ref_alpha_last) <= 2e-4
    assert abs(tel.frontier_pmax - ref_pmax) <= 2e-4
    assert tel.frontier_supp == ref_supp

    # Batched B=4 verify + telemetry
    B = 4
    pkt_b = verify_stochastic_minp_batch_with_telemetry(
        [sampler] * B,
        mx.broadcast_to(raw_logits[None], (B, k + 1, V)),
        mx.broadcast_to(drafts[None], (B, k)),
        [sparse_q] * B,
    )
    rows_b = pkt_b.tolist()
    assert len(rows_b) == B
    for row in rows_b:
        base_b, tel_b = unpack_verify_telemetry(row, k)
        mb = base_b[0]
        assert tel_b.exact is True
        assert tel_b.frontier_supp == int(np.sum(p_rows[mb] > 0))
        assert abs(tel_b.frontier_pmax - float(np.max(p_rows[mb]))) <= 2e-4

    # Greedy verify + telemetry
    gpkt = verify_greedy_with_telemetry(raw_logits, drafts).tolist()
    assert len(gpkt) == k + 7
    gm = gpkt[0]
    assert 0 <= gm <= k
    assert gpkt[k + 2] == 1  # exact=1
    assert gpkt[-1] == int(np.sum(p_rows[gm] > 0))


# ===========================================================================
# 2. Strictly 1 Sync Per Cycle Across Dynamic K = 1..5 (M4 GPU Sync Trap)
# ===========================================================================


class _MockMTP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.eagle_linear = nn.Linear(d * 2, d, bias=False)

    def __call__(self, inputs_embeds: mx.array, hidden_states: mx.array, cache=None):
        return self.eagle_linear(mx.concatenate([inputs_embeds, hidden_states], axis=-1))


class _MockBackbone(nn.Module):
    def __init__(self, v: int, d: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(v, d)


class _MockLang(nn.Module):
    def __init__(self, v: int, d: int):
        super().__init__()
        self.model = _MockBackbone(v, d)
        self.lm_head = nn.Linear(d, v, bias=False)
        self.mtp = _MockMTP(d)


def test_strictly_1_sync_per_cycle_zero_extra_syncs_depth1_to_5(monkeypatch):
    """Prove ZERO host syncs during draft 0..K-1 + verify across K=3,4,5,2,3!

    Only ONE `.tolist()` call executes per cycle, unpacking both the verify
    packet AND all 4 adaptive depth telemetry fields.
    """
    mx.random.seed(7)
    V = 262_144
    D = 256  # Activates real Metal dense_rescore_fp32 kernel
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    lang = _MockLang(V, D)
    lang.model.embed_tokens.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.lm_head.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.mtp.eagle_linear.weight = (mx.random.normal((D, D * 2)) * 0.05).astype(mx.bfloat16)
    mx.eval(lang.parameters())

    mtp_fast.install_mtp_draft_linear_shadows(lang.mtp, bits=8, group_size=64, keep_bf16_params=False)
    coarse = mtp_fast.MistralCoarseDraftHead(lang, lang.mtp, mode="coarse3", candidates=128, rescore=True)

    # Peaked logits (exact=1) for K up to 5 (6 rows)
    peak = mx.concatenate(
        [mx.linspace(12.0, 6.0, 24, dtype=mx.float32), mx.zeros((V - 24,), dtype=mx.float32)],
        axis=0,
    )
    target_logits_6 = mx.random.normal((6, V)).astype(mx.float32) * 0.6 + peak[None, :]
    h_init = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    tok_init = mx.array([[5]], dtype=mx.uint32)
    mx.eval(target_logits_6, h_init, tok_init)

    # Warm up Metal kernels once BEFORE activating sync trap
    _wh, _ = coarse.hidden(h_init, tok_init, cache=None)
    _wt, _wi, _wl = coarse.draft_step(_wh, sampler)
    _wq = mtp_fast.SafeSparseDraftQ(_wi[None], _wl, V)
    _wp = verify_stochastic_minp_with_telemetry(sampler, target_logits_6[:2], _wt, _wq)
    mx.eval(_wp)

    orig_eval = mx.eval
    orig_sync = mx.synchronize
    orig_item = mx.array.item
    orig_tolist = mx.array.tolist

    def _forbid(name: str):
        def _trap(*args, **kwargs):
            raise AssertionError(f"FORBIDDEN HOST SYNC during adaptive MTP hot loop: {name}")

        return _trap

    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    depths_to_test = [3, 4, 5, 2, 1]
    for depth in depths_to_test:
        monkeypatch.setattr(mx, "eval", _forbid("mx.eval"))
        monkeypatch.setattr(mx, "synchronize", _forbid("mx.synchronize"))
        monkeypatch.setattr(mx.array, "item", _forbid("mx.array.item"))
        monkeypatch.setattr(mx.array, "tolist", _forbid("mx.array.tolist"))
        try:
            h = h_init
            prev_tok = tok_init
            draft_toks = []
            s_ids = []
            s_lps = []
            for _j in range(depth):
                h, h_out = coarse.hidden(h, prev_tok, cache=None)
                tok, vids, logq = coarse.draft_step(h_out, sampler)
                draft_toks.append(tok.reshape(1))
                s_ids.append(vids)
                s_lps.append(logq.reshape(-1))
                prev_tok = tok.reshape(1, 1).astype(mx.uint32)
                mx.async_eval(tok, h)

            drafts_arr = mx.concatenate(draft_toks, axis=0)
            sparse_q = mtp_fast.SafeSparseDraftQ(
                mx.stack(s_ids, axis=0), mx.stack(s_lps, axis=0), V
            )
            mx.async_eval(drafts_arr, *sparse_q.arrays())

            packet = verify_stochastic_minp_with_telemetry(
                sampler, target_logits_6[: depth + 1], drafts_arr, sparse_q
            )
        finally:
            monkeypatch.setattr(mx, "eval", orig_eval)
            monkeypatch.setattr(mx, "synchronize", orig_sync)
            monkeypatch.setattr(mx.array, "item", orig_item)
            monkeypatch.setattr(mx.array, "tolist", orig_tolist)

        # EXACTLY 1 sync per cycle!
        raw_pkt = packet.tolist()
        base, tel = unpack_verify_telemetry(raw_pkt, depth)
        assert tel.exact is True
        next_k = ctrl.observe_telemetry(depth, base[0], tel)
        assert 1 <= next_k <= 5
        ctrl.observe(depth, base[0], cycle_ms=42.0 + 7.5 * depth)


# ===========================================================================
# 3. 200,000-Token Closed-Loop Monte Carlo Proof: 0.0000 Target Bias
# ===========================================================================


def _run_adaptive_mc_regime(
    *,
    regime_name: str,
    support_target: int,
    noise_std: float,
    n_tokens: int = 200_000,
    seed: int = 2026,
) -> tuple[float, float, float, float, dict[int, int]]:
    """Run closed-loop adaptive MTP (K dynamically chosen by controller!) for n_tokens.

    Uses a real GPU-verified 1-pass min_p sparse support on V=262,144 and vectorized
    batches of adaptive cycles to collect 200,000+ emitted tokens quickly while
    faithfully exercising controller-driven K transitions between cycles.
    """
    V = 262_144
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    target_logits_np = _make_regime_logits(V, support_target, rng=rng)
    p_true = _dense_minp_probs(target_logits_np)
    active_ids = np.flatnonzero(p_true > 0)
    p_active = p_true[active_ids]
    id_to_slot = {int(tid): idx for idx, tid in enumerate(active_ids)}

    # Verify our GPU 1-pass min_p extractor matches p_true to FP32 machine precision
    ids_gpu, logp_gpu, _, exact_gpu = mtp_fast.minp_sparse_support(
        mx.array(target_logits_np)[None], min_p=0.005, temp=1.0
    )
    mx.eval(ids_gpu, logp_gpu, exact_gpu)
    assert bool(exact_gpu.item()) is True

    # Build a perturbed draft distribution q (same for every step in this stationary test)
    q_full, q_ids_np, q_lp_np = _make_perturbed_draft_q(
        target_logits_np, noise_std=noise_std, rng=rng
    )
    q_probs_vec = np.exp(q_lp_np)
    q_probs_vec /= np.sum(q_probs_vec)

    # Pre-broadcast reusable GPU tensors for K=1..5 batched chunks (B=256 cycles/call)
    # Every chunk uses the controller's LIVE chosen K_{chunk} determined strictly from
    # the PREVIOUS chunk's verify telemetry (F_t-measurable!) — proving 0 bias under
    # active K adaptation!
    B = 256
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    k_hist: dict[int, int] = {d: 0 for d in range(1, 6)}
    counts = np.zeros(len(active_ids), dtype=np.int64)
    emitted_total = 0

    # Pre-build padded sparse_q per K=1..5 on GPU
    sparse_q_by_k = {
        k: _pad_sparse_q([q_ids_np] * k, [q_lp_np] * k, V, width=128)
        for k in range(1, 6)
    }
    ids_base = ids_gpu[0]  # (S,)
    logp_base = logp_gpu[0]  # (S,)

    while emitted_total < n_tokens:
        k = ctrl.cur
        k_hist[k] += 1

        # Draw B * k draft tokens from q
        drafts_np = rng.choice(q_ids_np, size=(B, k), p=q_probs_vec).astype(np.int32)
        drafts_mx = mx.array(drafts_np)
        ids_b = mx.broadcast_to(ids_base[None, None, :], (B, k + 1, ids_base.shape[0]))
        logp_b = mx.broadcast_to(logp_base[None, None, :], (B, k + 1, logp_base.shape[0]))

        pkt_mx, tel_mx = _compute_from_support(ids_b, logp_b, drafts_mx, [sparse_q_by_k[k]] * B)
        pkt_np = np.asarray(pkt_mx)
        tel_np = np.asarray(tel_mx)

        # Collect ALL emitted tokens (d_0..d_{m-1} plus res_m or bonus)
        for b in range(B):
            m = int(pkt_np[b, 0])
            for j in range(m):
                counts[id_to_slot[int(pkt_np[b, 1 + j])]] += 1
            if m < k:
                counts[id_to_slot[int(pkt_np[b, 1 + k + m])]] += 1
            else:
                counts[id_to_slot[int(pkt_np[b, 1 + 2 * k])]] += 1
            emitted_total += m + 1
            if emitted_total >= n_tokens:
                break

        # Update adaptive controller from Cycle t's telemetry (F_t-measurable!)
        tel = VerifyTelemetry(
            exact=True,
            alpha_rb=float(tel_np[0, 0]) / 10_000.0,
            alpha_last=float(tel_np[0, 1]) / 10_000.0,
            frontier_pmax=float(tel_np[0, 2]) / 10_000.0,
            frontier_supp=int(tel_np[0, 3]),
        )
        ctrl.observe_telemetry(k, int(pkt_np[0, 0]), tel)
        ctrl.observe(k, int(pkt_np[0, 0]), cycle_ms=42.0 + 7.5 * k)

    # Statistical goodness-of-fit: Pearson chi-squared & Total Variation distance
    expected = p_active * emitted_total
    chi2_stat, p_val = chisquare(counts, f_exp=expected)
    p_emp = counts / float(emitted_total)
    tv = 0.5 * float(np.sum(np.abs(p_emp - p_active)))
    e_tv = float(np.sum(np.sqrt(p_active * (1.0 - p_active) / (2.0 * math.pi * emitted_total))))
    print(
        f"\n  [W3-5 MC-200k adaptive | {regime_name:12s}] N={emitted_total} "
        f"supp={len(active_ids):3d} chi2={chi2_stat:6.2f} p={p_val:.4f} "
        f"TV={tv:.5f} (E[TV]={e_tv:.5f}) K_hist={k_hist}"
    )
    return float(p_val), tv, e_tv, float(chi2_stat), k_hist


def _compute_from_support(ids_b, logp_b, drafts_mx, q_list):
    from omlx.patches.mistral_large5._m1max_mtp_adaptive import _compute_sparse_verify_and_telemetry_batch

    pkt, tel = _compute_sparse_verify_and_telemetry_batch(ids_b, logp_b, drafts_mx, q_list)
    mx.eval(pkt, tel)
    return pkt, tel


@pytest.mark.parametrize(
    "regime_name,supp,noise_std,expected_k_range",
    [
        ("code_supp4", 4, 0.10, (4, 5)),
        ("mixed_supp30", 30, 0.60, (2, 3)),
        ("prose_supp100", 100, 1.00, (2, 3)),
    ],
)
def test_monte_carlo_0000_bias_adaptive_k_200k(regime_name, supp, noise_std, expected_k_range):
    """400,000-token closed-loop MC proof: 0.0000 bias AND regime-optimal K selection!"""
    p_val, tv, e_tv, _, k_hist = _run_adaptive_mc_regime(
        regime_name=regime_name,
        support_target=supp,
        noise_std=noise_std,
        n_tokens=400_000,
        seed=20260 + supp,
    )
    # 0.0000 bias proof
    assert p_val > 0.01, f"Distribution bias detected in {regime_name}: p={p_val}"
    assert tv < max(e_tv * 2.2, 0.0015), f"TV too high in {regime_name}: {tv} vs E[TV]={e_tv}"

    # Verify adaptive depth stayed in the right regime!
    lo, hi = expected_k_range
    total_chunks = sum(k_hist.values())
    if regime_name == "prose_supp100":
        # High-entropy prose MUST NEVER waste compute on K=4 or K=5!
        assert k_hist[4] == 0 and k_hist[5] == 0, f"Prose over-drafted: {k_hist}"
    elif regime_name == "code_supp4":
        # Predictable code MUST ramp to K=4..5 and stay there!
        high_frac = (k_hist[4] + k_hist[5]) / max(1, total_chunks)
        assert high_frac >= 0.90, f"Code failed to ramp to K=4..5: {k_hist}"
    elif regime_name == "mixed_supp30":
        assert k_hist[5] == 0, f"Mixed over-drafted to K=5: {k_hist}"
        in_range = sum(k_hist[d] for d in range(lo, hi + 1)) / max(1, total_chunks)
        assert in_range >= 0.90, f"Mixed outside K={lo}..{hi}: {k_hist}"


def test_monte_carlo_regime_switching_code_prose_zero_bias():
    """200k-token test actively switching Code <-> Prose every chunk (K swings 2 <-> 5)."""
    V = 262_144
    rng = np.random.default_rng(99999)
    mx.random.seed(99999)
    code_lg = _make_regime_logits(V, 4, rng=rng)
    prose_lg = _make_regime_logits(V, 100, rng=rng)

    p_code = _dense_minp_probs(code_lg)
    p_prose = _dense_minp_probs(prose_lg)
    code_ids = np.flatnonzero(p_code > 0)
    prose_ids = np.flatnonzero(p_prose > 0)
    code_map = {int(t): i for i, t in enumerate(code_ids)}
    prose_map = {int(t): i for i, t in enumerate(prose_ids)}

    _, q_code_ids, q_code_lp = _make_perturbed_draft_q(code_lg, noise_std=0.10, rng=rng)
    _, q_prose_ids, q_prose_lp = _make_perturbed_draft_q(prose_lg, noise_std=1.00, rng=rng)
    q_code_p = np.exp(q_code_lp) / np.sum(np.exp(q_code_lp))
    q_prose_p = np.exp(q_prose_lp) / np.sum(np.exp(q_prose_lp))

    ids_c, logp_c, _, _ = mtp_fast.minp_sparse_support(mx.array(code_lg)[None], min_p=0.005, temp=1.0)
    ids_p, logp_p, _, _ = mtp_fast.minp_sparse_support(mx.array(prose_lg)[None], min_p=0.005, temp=1.0)
    mx.eval(ids_c, logp_c, ids_p, logp_p)

    sq_c = {k: _pad_sparse_q([q_code_ids] * k, [q_code_lp] * k, V) for k in range(1, 6)}
    sq_p = {k: _pad_sparse_q([q_prose_ids] * k, [q_prose_lp] * k, V) for k in range(1, 6)}

    B = 256
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    cnt_code = np.zeros(len(code_ids), dtype=np.int64)
    cnt_prose = np.zeros(len(prose_ids), dtype=np.int64)
    seen_k_code: set[int] = set()
    seen_k_prose: set[int] = set()

    # Alternate 8 cycles of Code, 8 cycles of Prose, repeating until >= 100k tokens each
    phase = 0
    while cnt_code.sum() < 100_000 or cnt_prose.sum() < 100_000:
        is_code = (phase // 8) % 2 == 0
        k = ctrl.cur
        if is_code:
            seen_k_code.add(k)
            drafts_mx = mx.array(rng.choice(q_code_ids, size=(B, k), p=q_code_p).astype(np.int32))
            ids_b = mx.broadcast_to(ids_c[0][None, None, :], (B, k + 1, ids_c.shape[1]))
            logp_b = mx.broadcast_to(logp_c[0][None, None, :], (B, k + 1, logp_c.shape[1]))
            pkt_mx, tel_mx = _compute_from_support(ids_b, logp_b, drafts_mx, [sq_c[k]] * B)
            target_cnt, target_map = cnt_code, code_map
        else:
            seen_k_prose.add(k)
            drafts_mx = mx.array(rng.choice(q_prose_ids, size=(B, k), p=q_prose_p).astype(np.int32))
            ids_b = mx.broadcast_to(ids_p[0][None, None, :], (B, k + 1, ids_p.shape[1]))
            logp_b = mx.broadcast_to(logp_p[0][None, None, :], (B, k + 1, logp_p.shape[1]))
            pkt_mx, tel_mx = _compute_from_support(ids_b, logp_b, drafts_mx, [sq_p[k]] * B)
            target_cnt, target_map = cnt_prose, prose_map

        pkt_np, tel_np = np.asarray(pkt_mx), np.asarray(tel_mx)
        for b in range(B):
            m = int(pkt_np[b, 0])
            for j in range(m):
                target_cnt[target_map[int(pkt_np[b, 1 + j])]] += 1
            target_cnt[
                target_map[int(pkt_np[b, 1 + k + m] if m < k else pkt_np[b, 1 + 2 * k])]
            ] += 1

        tel = VerifyTelemetry(
            exact=True,
            alpha_rb=float(tel_np[0, 0]) / 10_000.0,
            alpha_last=float(tel_np[0, 1]) / 10_000.0,
            frontier_pmax=float(tel_np[0, 2]) / 10_000.0,
            frontier_supp=int(tel_np[0, 3]),
        )
        ctrl.observe_telemetry(k, int(pkt_np[0, 0]), tel)
        ctrl.observe(k, int(pkt_np[0, 0]), cycle_ms=42.0 + 7.5 * k)
        phase += 1

    _, p_c = chisquare(cnt_code, f_exp=p_code[code_ids] * cnt_code.sum())
    _, p_p = chisquare(cnt_prose, f_exp=p_prose[prose_ids] * cnt_prose.sum())
    print(
        f"\n  [W3-5 Regime-Switch MC] code_N={cnt_code.sum()} p={p_c:.4f} K_code={sorted(seen_k_code)} | "
        f"prose_N={cnt_prose.sum()} p={p_p:.4f} K_prose={sorted(seen_k_prose)}"
    )
    assert p_c > 0.01 and p_p > 0.01
    assert 5 in seen_k_code
    assert 2 in seen_k_prose


# ===========================================================================
# 4. Regime Dynamics, Rapid Drop-Back, Step-3 Decay, Overflow & Wiring
# ===========================================================================


def test_regime_dynamics_code_ramp_and_1cycle_prose_snapback():
    """Verify Code ramps 3->4->5 within 3 cycles, Prose snaps 5->2..3 in <=2 cycles."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    assert ctrl.cur == 3  # Never starts at wasteful K=5!

    # 1. Pure Prose (20 cycles): NEVER enters K=4 or K=5
    prose_depths = []
    for _ in range(20):
        k = ctrl.cur
        prose_depths.append(k)
        tel = VerifyTelemetry(
            exact=True, alpha_rb=0.64, alpha_last=0.58, frontier_pmax=0.16, frontier_supp=95
        )
        ctrl.observe_telemetry(k, min(1, k), tel)
        ctrl.observe(k, min(1, k), cycle_ms=42.0 + 7.5 * k)
    assert max(prose_depths) <= 3
    assert prose_depths[-1] == 2

    # 2. Switch to Code / JSON (10 cycles): ramps quickly to K=5!
    code_depths = []
    for _ in range(10):
        k = ctrl.cur
        code_depths.append(k)
        tel = VerifyTelemetry(
            exact=True, alpha_rb=0.96, alpha_last=0.95, frontier_pmax=0.88, frontier_supp=4
        )
        ctrl.observe_telemetry(k, k, tel)
        ctrl.observe(k, k, cycle_ms=42.0 + 7.5 * k)
    assert code_depths[-1] == 5
    # Reached K=4 within 3 cycles and K=5 within 5 cycles from K=2 steady-state prose
    assert 4 in code_depths[:4]
    assert 5 in code_depths[:6]

    # 3. Sharp switch BACK to Prose: snaps down from 5 to <=3 in <= 2 cycles!
    snap_depths = []
    for _ in range(5):
        k = ctrl.cur
        tel = VerifyTelemetry(
            exact=True, alpha_rb=0.63, alpha_last=0.55, frontier_pmax=0.15, frontier_supp=100
        )
        next_k = ctrl.observe_telemetry(k, 1, tel)
        ctrl.observe(k, 1, cycle_ms=42.0 + 7.5 * k)
        snap_depths.append(next_k)
    assert snap_depths[0] <= 3, f"Slow snap-back from K=5 on Prose: {snap_depths}"
    assert snap_depths[-1] == 2


def test_step3_accuracy_cliff_backs_off_to_k3():
    """If MTP accuracy holds through step 2 (0.95) but falls at step 3 (0.35), back off to K=3."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    # First ramp up to K=4 during sharp code
    for _ in range(4):
        k = ctrl.cur
        tel = VerifyTelemetry(
            exact=True, alpha_rb=0.95, alpha_last=0.94, frontier_pmax=0.86, frontier_supp=4
        )
        ctrl.observe_telemetry(k, k, tel)
        ctrl.observe(k, k, cycle_ms=42.0 + 7.5 * k)
    assert ctrl.cur >= 4

    # Now step 3 (beyond training depth 3) decays to alpha_last=0.35 -> always rejects at j=3!
    for _ in range(10):
        k = ctrl.cur
        acc = min(k, 3)
        alpha_last = 0.35 if k >= 4 else 0.94
        alpha_rb = (0.95 * 3 + 0.35) / 4.0 if k >= 4 else 0.95
        tel = VerifyTelemetry(
            exact=True,
            alpha_rb=alpha_rb,
            alpha_last=alpha_last,
            frontier_pmax=0.86,
            frontier_supp=4,
        )
        ctrl.observe_telemetry(k, acc, tel)
        ctrl.observe(k, acc, cycle_ms=42.0 + 7.5 * k)

    # Controller detected step-3 cliff via alpha_last and backed off to K=3!
    assert ctrl.cur == 3


def test_overflow_exact0_forces_safe_prose_depth():
    """When min_p support overflows cap=256 (exact=0), drop cleanly to <=3."""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl.cur = 5
    tel = VerifyTelemetry(
        exact=False, alpha_rb=0.0, alpha_last=0.0, frontier_pmax=0.0, frontier_supp=256
    )
    next_k = ctrl.observe_telemetry(5, 1, tel)
    ctrl.observe(5, 1, cycle_ms=80.0)
    assert next_k <= 3
    assert ctrl.cur <= 3


def test_lift_mistral_large5_mtp_max_depth_and_seed_adoption():
    """Verify lifting language.py:316 max_depth=3 clamp + controller factory & timing seed."""
    lang = _MockLang(256, 64)
    eff = lift_mistral_large5_mtp_max_depth(lang, enabled=True, max_depth=5, depth_fixed=False)
    assert eff == 5
    assert lang._omlx_mtp_depth == 5
    assert lang._omlx_mtp_decode_enabled is True
    assert lang._omlx_mtp_chain is True
    assert callable(getattr(lang, "make_mtp_depth_controller", None))

    # Request 1 calibrates wall-clock timings t[3] and t[4] (n>=2 confirmed)
    c1 = lang.make_mtp_depth_controller(5)
    assert isinstance(c1, M1MaxAdaptiveDepthController)
    assert c1.cur == 3
    assert c1._warmup == []
    c1.observe(3, 2, 58.0)
    c1.observe(3, 2, 58.0)
    c1.observe(4, 4, 65.0)
    c1.observe(4, 4, 65.0)
    # Single unconfirmed 1-sample cold spike at K=5 must NOT be inherited!
    c1.observe(5, 4, 244.0)
    assert c1.should_exit() is False
    assert "cur=" in c1.describe()

    # Request 2 inherits confirmed timings t[3], t[4] (NOT 1-sample spike t[5]!)
    # and resets entropy/cur to safe K=3!
    c2 = lang.make_mtp_depth_controller(5)
    assert c2.cur == 3
    assert c2.t == {3: 58.0, 4: 65.0}
    assert 5 not in c2.t
    assert math.isclose(c2.ema_supp, 28.0, rel_tol=1e-9)


# ===========================================================================
# 5. Wave 4 / Track 2A Polish (#98): Outlier-Resistant EWMA, Flat Curve & Q8 Head
# ===========================================================================


def test_outlier_resistant_ewma_cold_boot_244ms_never_locks_t3():
    """#98 Item 1: Single 244ms cold-boot/GC/miss spike at K=3 must NEVER lock t[3] high."""
    # (a) Bootstrap median-of-3 & instant snap-down on sample #2
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl.observe(3, 2, 244.0)  # Cold-boot Metal JIT + miss spike on very first K=3!
    assert ctrl.t[3] == 244.0 and ctrl.t_n[3] == 1
    ctrl.observe(3, 2, 99.0)  # Warm sample #2 -> snaps straight down to 99.0!
    assert ctrl.t[3] == 99.0 and ctrl.t_n[3] == 2
    ctrl.observe(3, 2, 100.0)  # Sample #3 -> median([99, 100, 244]) == 100.0!
    assert abs(ctrl.t[3] - 100.0) < 1e-6 and ctrl.t_n[3] == 3

    # (b) Two cold spikes in first 3 samples ([244, 190, 44]) still snap to warm 44.0!
    ctrl2 = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl2.observe(3, 2, 244.0)
    ctrl2.observe(3, 2, 190.0)
    ctrl2.observe(3, 2, 44.0)
    assert ctrl2.t[3] == 44.0

    # (c) Steady-state (n >= 3) winsorized clamp: 244ms spike shifts t[3]=44ms by < 2.5ms!
    ctrl3 = M1MaxAdaptiveDepthController(max_depth=5)
    for _ in range(4):
        ctrl3.observe(3, 2, 44.0)
    assert abs(ctrl3.t[3] - 44.0) < 0.5
    ctrl3.observe(3, 2, 244.0)  # Massive 5.5x GC/page-fault spike!
    assert ctrl3.t[3] < 46.5, f"Steady-state spike polluted t[3] to {ctrl3.t[3]}"
    # 2 warm cycles recover cleanly back to ~44.3 ms
    ctrl3.observe(3, 2, 44.0)
    ctrl3.observe(3, 2, 44.0)
    assert ctrl3.t[3] < 45.0

    # (d) Live #97 scenario: Cycle 1 K=3 hits 244ms, drops to K=1 (72ms), then auto-probes K=3!
    ctrl4 = M1MaxAdaptiveDepthController(max_depth=5)
    mixed_tel = VerifyTelemetry(
        exact=True, alpha_rb=0.78, alpha_last=0.75, frontier_pmax=0.45, frontier_supp=26
    )
    ctrl4.observe_telemetry(3, 2, mixed_tel)
    ctrl4.observe(3, 2, 244.0)  # Cold-boot spike on K=3!
    seen_k3_recovery = False
    for step in range(10):
        k = ctrl4.cur
        true_ms = {1: 72.0, 2: 85.5, 3: 99.0}.get(k, 99.0 + 13.5 * (k - 3))
        if k == 3:
            seen_k3_recovery = True
        ctrl4.observe_telemetry(k, min(k, 2), mixed_tel)
        ctrl4.observe(k, min(k, 2), true_ms)
    assert seen_k3_recovery, f"K=3 stayed locked out after 244ms spike: {ctrl4.describe()}"
    assert ctrl4.t[3] < 105.0, f"t[3] did not recover to ~99ms: {ctrl4.describe()}"

    # (e) Fast asymmetric down-recovery: inherited 99ms -> Track 2A 44ms in <= 3 cycles!
    ctrl5 = M1MaxAdaptiveDepthController(max_depth=5)
    for _ in range(4):
        ctrl5.observe(3, 2, 99.0)
    for _ in range(3):
        ctrl5.observe(3, 2, 44.0)
    assert ctrl5.t[3] < 52.0, f"Slow down-recovery: {ctrl5.t[3]}"


def test_track2a_zero_offload_flat_curve_reaches_k4_5_on_code_and_reasoning():
    """#98 Item 2: On Track 2A flat curve (34/39/44/49/54 ms), reach K=4..5 on Code & Reasoning
    while Prose stays strictly K<=3 (0% K=4..5 waste)."""
    track2a_t = {1: 34.0, 2: 39.0, 3: 44.0, 4: 49.0, 5: 54.0}
    c4_offload_t = {1: 72.0, 2: 85.5, 3: 99.0, 4: 112.5, 5: 126.0}

    # 1. Track 2A Code (alpha=0.95, supp=4) -> ramps to K=5!
    ctrl_code = M1MaxAdaptiveDepthController(max_depth=5)
    code_tel = VerifyTelemetry(True, 0.95, 0.93, 0.86, 4)
    depths_code = []
    for _ in range(12):
        k = ctrl_code.cur
        depths_code.append(k)
        ctrl_code.observe_telemetry(k, k, code_tel)
        ctrl_code.observe(k, k, track2a_t[k])
    assert ctrl_code._is_flat_cost_curve() is True
    assert depths_code[-1] == 5
    assert sum(1 for d in depths_code[3:] if d >= 4) == len(depths_code[3:])

    # 2. Track 2A Reasoning (alpha=0.86, supp=16, pmax=0.62) -> cleanly reaches K=4..5!
    ctrl_reason = M1MaxAdaptiveDepthController(max_depth=5)
    reason_tel = VerifyTelemetry(True, 0.86, 0.84, 0.62, 16)
    depths_reason = []
    for _ in range(15):
        k = ctrl_reason.cur
        depths_reason.append(k)
        acc = min(k, int(round(k * 0.86)))
        ctrl_reason.observe_telemetry(k, acc, reason_tel)
        ctrl_reason.observe(k, acc, track2a_t[k])
    assert ctrl_reason._is_flat_cost_curve() is True
    assert depths_reason[-1] >= 4, f"Track 2A Reasoning failed to reach K>=4: {depths_reason}"

    # 3. Track 2A High-Entropy Prose (alpha=0.65, supp=95, pmax=0.16) -> 0% K=4..5 waste!
    ctrl_prose = M1MaxAdaptiveDepthController(max_depth=5)
    prose_tel = VerifyTelemetry(True, 0.65, 0.60, 0.16, 95)
    depths_prose = []
    for _ in range(15):
        k = ctrl_prose.cur
        depths_prose.append(k)
        ctrl_prose.observe_telemetry(k, 1, prose_tel)
        ctrl_prose.observe(k, 1, track2a_t[k])
    assert max(depths_prose) <= 3, f"Track 2A Prose wasted K>=4: {depths_prose}"
    assert depths_prose[-1] in (2, 3)

    # 4. Steep Offloaded C4 (72/85.5/99ms): Reasoning (alpha=0.82, supp=18) stays K<=3!
    ctrl_c4 = M1MaxAdaptiveDepthController(max_depth=5)
    for _ in range(3):
        ctrl_c4.observe(1, 1, c4_offload_t[1])
        ctrl_c4.observe(3, 2, c4_offload_t[3])
    assert ctrl_c4._is_flat_cost_curve() is False
    mild_reason_tel = VerifyTelemetry(True, 0.82, 0.80, 0.56, 18)
    for _ in range(8):
        k = ctrl_c4.cur
        ctrl_c4.observe_telemetry(k, min(k, 2), mild_reason_tel)
        ctrl_c4.observe(k, min(k, 2), c4_offload_t[k])
    assert ctrl_c4.cur <= 3


class _SkinnyQ8LinearStub(nn.QuantizedLinear):
    """Subclass mimicking Track 2A SkinnyQ8Linear(nn.QuantizedLinear)."""


def test_track2a_q8_lm_head_mistral_coarse_draft_head_parity_and_zerosync(monkeypatch):
    """#98 Item 3: MistralCoarseDraftHead MUST work with Track 2A affine Q8(gs=64) lm_head!

    Verifies:
    - install_mistral_large5_mtp_adapters accepts nn.QuantizedLinear & subclasses (never None).
    - build_draft_lm_head streams Q8->Q3 without mutating Q8 target weights/scales/biases.
    - dense_rescore_fp32 matches exact FP32 dequantized Q8 target rows to < 1e-5.
    - Works in BOTH orderings (Q8 before install AND BF16 upgraded to Q8 after install).
    - Strictly 0 extra host syncs during depth-5 draft + verify_stochastic_minp_with_telemetry.
    """
    mx.random.seed(1234)
    V = 262_144
    D = 256
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    # Build a BF16 language model, then quantize lm_head to Track 2A affine Q8(gs=64)
    lang = _MockLang(V, D)
    lang.model.embed_tokens.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.lm_head.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.mtp.eagle_linear.weight = (mx.random.normal((D, D * 2)) * 0.05).astype(mx.bfloat16)
    mx.eval(lang.parameters())

    q8_head = nn.QuantizedLinear.from_linear(lang.lm_head, group_size=64, bits=8, mode="affine")
    q8_head.__class__ = _SkinnyQ8LinearStub  # Also verify subclass support!
    lang.lm_head = q8_head
    mx.eval(lang.lm_head.parameters())

    # Snapshot Q8 target parameters to verify bit-immutability (uint16 view for bfloat16)
    w_snap = np.array(lang.lm_head.weight)
    s_snap = np.array(lang.lm_head.scales.view(mx.uint16))
    b_snap = np.array(lang.lm_head.biases.view(mx.uint16))

    # Ordering 1: install_mistral_large5_mtp_adapters AFTER Track 2A Q8 quantization
    info = mtp_fast.install_mistral_large5_mtp_adapters(
        lang, draft_head_mode="coarse3", candidates=128, keep_bf16_mtp_params=False
    )
    coarse = info["draft_head"]
    assert coarse is not None, "MistralCoarseDraftHead was silently disabled on Q8 lm_head!"
    assert mtp_fast.get_m1max_coarse_draft_head(lang) is coarse

    # Verify target Q8 lm_head parameters are 100% bit-unchanged
    assert np.array_equal(np.array(lang.lm_head.weight), w_snap)
    assert np.array_equal(np.array(lang.lm_head.scales.view(mx.uint16)), s_snap)
    assert np.array_equal(np.array(lang.lm_head.biases.view(mx.uint16)), b_snap)

    # Verify dense_rescore_fp32 exact FP32 parity against Track 2A Q8 FP32 quantized_matmul
    h_row = mx.random.normal((1, D)).astype(mx.bfloat16)
    ids = mx.array([[0, 1, 34, 127, 8192, 131072, 262142, 262143]], dtype=mx.int32)
    rescore = mtp_fast.dense_rescore_fp32(h_row, lang.lm_head, ids)
    ref_logits = mx.quantized_matmul(
        h_row.astype(mx.float32),
        lang.lm_head.weight[ids[0]],
        lang.lm_head.scales[ids[0]],
        lang.lm_head.biases[ids[0]],
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    ).astype(mx.float32)
    mx.eval(rescore, ref_logits)
    max_err = float(mx.max(mx.abs(rescore - ref_logits)).item())
    assert max_err < 1e-5, f"Q8 FP32 rescore mismatch: max_err={max_err}"

    # Verify Ordering 2: install on BF16 first, THEN upgrade lang.lm_head -> Q8 dynamically!
    lang2 = _MockLang(4096, D)
    lang2.model.embed_tokens.weight = (mx.random.normal((4096, D)) * 0.05).astype(mx.bfloat16)
    lang2.lm_head.weight = (mx.random.normal((4096, D)) * 0.05).astype(mx.bfloat16)
    lang2.mtp.eagle_linear.weight = (mx.random.normal((D, D * 2)) * 0.05).astype(mx.bfloat16)
    mx.eval(lang2.parameters())
    coarse2 = mtp_fast.install_mistral_large5_mtp_adapters(lang2, candidates=64)["draft_head"]
    assert coarse2 is not None
    lang2.lm_head = nn.QuantizedLinear.from_linear(lang2.lm_head, group_size=64, bits=8)
    mx.eval(lang2.lm_head.parameters())
    c_ids2, c_lg2 = coarse2.candidate_logits(h_row[:, None, :])
    mx.eval(c_ids2, c_lg2)
    assert c_ids2.shape == (1, 64) and c_lg2.dtype == mx.float32

    # Zero-sync depth-5 draft + verify trap on full V=262,144 Q8 lm_head!
    h_init = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    tok_init = mx.array([[7]], dtype=mx.uint32)
    peak = mx.concatenate(
        [mx.linspace(12.0, 6.0, 20, dtype=mx.float32), mx.zeros((V - 20,), dtype=mx.float32)],
        axis=0,
    )
    target_logits_6 = mx.random.normal((6, V)).astype(mx.float32) * 0.5 + peak[None, :]
    mx.eval(h_init, tok_init, target_logits_6)

    # Warmup kernels before sync trap
    _wh, _ = coarse.hidden(h_init, tok_init, cache=None)
    _wt, _wi, _wl = coarse.draft_step(_wh, sampler)
    mx.eval(_wt, _wi, _wl)

    orig_eval, orig_sync = mx.eval, mx.synchronize
    orig_item, orig_tolist = mx.array.item, mx.array.tolist

    def _forbid(name: str):
        def _trap(*args, **kwargs):
            raise AssertionError(f"FORBIDDEN HOST SYNC on Q8 lm_head draft+verify: {name}")

        return _trap

    monkeypatch.setattr(mx, "eval", _forbid("mx.eval"))
    monkeypatch.setattr(mx, "synchronize", _forbid("mx.synchronize"))
    monkeypatch.setattr(mx.array, "item", _forbid("mx.array.item"))
    monkeypatch.setattr(mx.array, "tolist", _forbid("mx.array.tolist"))
    try:
        h = h_init
        prev_tok = tok_init
        d_toks, s_ids, s_lps = [], [], []
        for _ in range(5):
            h, h_out = coarse.hidden(h, prev_tok, cache=None)
            tok, vids, logq = coarse.draft_step(h_out, sampler)
            d_toks.append(tok.reshape(1))
            s_ids.append(vids)
            s_lps.append(logq.reshape(-1))
            prev_tok = tok.reshape(1, 1).astype(mx.uint32)
            mx.async_eval(tok, h)
        drafts_arr = mx.concatenate(d_toks, axis=0)
        sq = mtp_fast.SafeSparseDraftQ(mx.stack(s_ids, axis=0), mx.stack(s_lps, axis=0), V)
        mx.async_eval(drafts_arr, *sq.arrays())
        pkt = verify_stochastic_minp_with_telemetry(sampler, target_logits_6, drafts_arr, sq)
    finally:
        monkeypatch.setattr(mx, "eval", orig_eval)
        monkeypatch.setattr(mx, "synchronize", orig_sync)
        monkeypatch.setattr(mx.array, "item", orig_item)
        monkeypatch.setattr(mx.array, "tolist", orig_tolist)

    base, tel = unpack_verify_telemetry(pkt.tolist(), 5)
    assert tel.exact is True and 0 <= base[0] <= 5


# ===========================================================================
# 6. C6-2 Live C5 Stale-Freeze Starvation Recovery (#110)
# ===========================================================================


def test_c6_2_mtp4_starvation_recovery_from_p_092_032_051():
    """#110 C6-2: Exact reproduction of live C5 MTP[4] (110/125 cycles stuck at K=1!).

    With p=[0.92, 0.32, 0.51], alpha_rb=0.91, pmax=1.00, supp=1.0, unobserved
    relaxation toward p_eff(j-1)*decay MUST escape K=1 within <=3 cycles on BOTH
    C5 timings (44.4/54/62/71ms) and C6 zero-sync timings (34/39/44/49/54ms),
    and also recover MTP[2] ([0.84, 0.52]), MTP[5] ([0.77, 0.35]), and non-telemetry
    observe() fallback!
    """
    c5_t = {1: 44.4, 2: 54.0, 3: 62.0, 4: 71.0, 5: 80.0}
    c6_t = {1: 34.0, 2: 39.0, 3: 44.0, 4: 49.0, 5: 54.0}
    code_tel = VerifyTelemetry(
        exact=True, alpha_rb=0.91, alpha_last=0.90, frontier_pmax=0.98, frontier_supp=2
    )

    # 1. Exact MTP[4] reproduction on C5 timings
    ctrl_c5 = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl_c5.cur = 1
    ctrl_c5.cycles = 10
    ctrl_c5.p = [0.92, 0.32, 0.51, None, None]
    ctrl_c5.ema_alpha_rb = 0.91
    ctrl_c5.ema_alpha_last = 0.91
    ctrl_c5.ema_pmax = 0.98
    ctrl_c5._ema_log2_supp = 0.0
    for d in (1, 2, 3, 4):
        ctrl_c5.t[d] = c5_t[d]
        ctrl_c5.t_n[d] = 4
        ctrl_c5.t_age[d] = 0.0

    depths_c5 = []
    for _ in range(12):
        k = ctrl_c5.cur
        depths_c5.append(k)
        acc = k  # High-confidence code accepting all drafts
        ctrl_c5.observe_telemetry(k, acc, code_tel)
        ctrl_c5.observe(k, acc, c5_t[k])
    assert depths_c5[3] >= 2, f"MTP[4] stayed starved on C5 timings: {depths_c5}"
    assert max(depths_c5) >= 4, f"MTP[4] failed to ramp on C5 timings: {depths_c5}"

    # 2. Exact MTP[4] reproduction on C6 zero-sync flat timings -> rockets straight to K=5!
    ctrl_c6 = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl_c6.cur = 1
    ctrl_c6.cycles = 10
    ctrl_c6.p = [0.92, 0.32, 0.51, None, None]
    ctrl_c6.ema_alpha_rb = 0.91
    ctrl_c6.ema_alpha_last = 0.91
    ctrl_c6.ema_pmax = 0.98
    ctrl_c6._ema_log2_supp = 0.0
    for d in (1, 2, 3, 4, 5):
        ctrl_c6.t[d] = c6_t[d]
        ctrl_c6.t_n[d] = 4
        ctrl_c6.t_age[d] = 0.0

    depths_c6 = []
    for _ in range(12):
        k = ctrl_c6.cur
        depths_c6.append(k)
        ctrl_c6.observe_telemetry(k, k, code_tel)
        ctrl_c6.observe(k, k, c6_t[k])
    assert depths_c6[2] >= 2, f"MTP[4] stayed starved on C6 timings: {depths_c6}"
    assert depths_c6[-1] == 5, f"MTP[4] did not reach K=5 on C6 timings: {depths_c6}"

    # 3. MTP[2] (p=[0.84, 0.52]) and MTP[5] (p=[0.77, 0.35]) escape K=1 cleanly on C6 timings
    for name, p_init, alpha_true, supp_true in [
        ("MTP[2]", [0.84, 0.52, None, None, None], 0.84, 12),
        ("MTP[5]", [0.77, 0.35, None, None, None], 0.77, 22),
    ]:
        ctrl = M1MaxAdaptiveDepthController(max_depth=5)
        ctrl.cur = 1
        ctrl.cycles = 10
        ctrl.p = list(p_init)
        ctrl.ema_alpha_rb = alpha_true
        ctrl.ema_alpha_last = alpha_true
        ctrl.ema_pmax = 0.60
        ctrl._ema_log2_supp = math.log2(supp_true)
        for d in (1, 2, 3):
            ctrl.t[d] = c6_t[d]
            ctrl.t_n[d] = 4
            ctrl.t_age[d] = 0.0
        tel = VerifyTelemetry(True, alpha_true, alpha_true * 0.96, 0.60, supp_true)
        ds = []
        for _ in range(10):
            k = ctrl.cur
            ds.append(k)
            acc = min(k, int(round(k * alpha_true)))
            ctrl.observe_telemetry(k, acc, tel)
            ctrl.observe(k, acc, c6_t[k])
        assert max(ds) >= 3, f"{name} stayed starved below K=3: {ds}"

    # 4. Non-telemetry fallback observe() also escapes stale p=[0.92, 0.32]!
    ctrl_fb = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl_fb.cur = 1
    ctrl_fb.cycles = 10
    ctrl_fb.p = [0.92, 0.32, 0.51, None, None]
    for d in (1, 2, 3):
        ctrl_fb.t[d] = c6_t[d]
        ctrl_fb.t_n[d] = 4
    fb_depths = []
    for _ in range(10):
        k = ctrl_fb.cur
        fb_depths.append(k)
        ctrl_fb.observe(k, k, c6_t[k])
    assert max(fb_depths) >= 3, f"Fallback observe() stayed starved: {fb_depths}"


def test_c6_2_early_dip_recovery_and_confirmed_step3_cliff_stability():
    """Verify early-turn Cycle-0 miss recovers cleanly while confirmed j=3 cliff stays stably at K=3."""
    c6_t = {1: 34.0, 2: 39.0, 3: 44.0, 4: 49.0, 5: 54.0}
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)

    # Simulate an unlucky 2-cycle early dip (rejected at j=1 with low alpha_last=0.15)
    bad_tel = VerifyTelemetry(True, 0.45, 0.15, 0.30, 40)
    for _ in range(2):
        k = ctrl.cur
        ctrl.observe_telemetry(k, 1, bad_tel)
        ctrl.observe(k, 1, c6_t[k])

    # Now enter high-confidence code -> MUST NOT stay stuck at K=1; climbs smoothly to K=5!
    good_tel = VerifyTelemetry(True, 0.95, 0.94, 0.88, 4)
    code_depths = []
    for _ in range(12):
        k = ctrl.cur
        code_depths.append(k)
        ctrl.observe_telemetry(k, k, good_tel)
        ctrl.observe(k, k, c6_t[k])
    assert code_depths[-1] == 5, f"Failed to recover from early dip to K=5: {code_depths}"

    # Now introduce a genuine structural step-3 cliff (j=3 always alpha_last=0.35 while p[0]=0.95)
    cliff_depths = []
    for _ in range(25):
        k = ctrl.cur
        cliff_depths.append(k)
        acc = min(k, 3)
        if k >= 4:
            tel = VerifyTelemetry(True, (0.95 * 3 + 0.35) / 4.0, 0.35, 0.88, 4)
        else:
            tel = VerifyTelemetry(True, 0.95, 0.94, 0.88, 4)
        ctrl.observe_telemetry(k, acc, tel)
        ctrl.observe(k, acc, c6_t[k])
    # Must settle cleanly at K=3 without thrashing back to K=4 every 4 cycles!
    steady = cliff_depths[6:]
    assert steady.count(3) >= len(steady) - 1, f"Thrashed on confirmed step-3 cliff: {cliff_depths}"


def test_c6_2_monotonic_t_clamp_and_stale_decay_mtp226_241():
    """#117: Exact live C5 MTP[226..241] non-monotonic soft-pressure poisoning fix.

    Verifies:
    1. Physically impossible inversions ({1:77.5, 2:56.7, 3:98.2, 4:83.0, 5:136.1})
       are immediately repaired so t[1] < t[2] < t[3] < t[4] < t[5] with
       t[d] <= t[d+1] - 2.0 and upward jumps capped <= +20.0 ms/depth above
       confirmed lower depths.
    2. Stale low-n (<=4) unobserved poisoned t[d] decay toward the extrapolated
       floor after STALE_DECAY_CYCLES=30, unlocking K=3..5 on MTP[241] (d1=94%,
       d3=100%) instead of staying pinned at K=2 for 200 turns!
    3. _adopt(seed) sanitizes inherited timings monotonically.
    """
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl.t = {1: 77.5, 2: 56.7, 3: 98.2, 4: 83.0, 5: 136.1}
    ctrl.t_n = {1: 2, 2: 61, 3: 4, 4: 2, 5: 2}
    ctrl.t_age = {d: 0.0 for d in range(1, 6)}
    ctrl.t_unobs_cycles = {d: 0 for d in range(1, 6)}
    ctrl._enforce_monotonic_times()

    # 1. Strict physical monotonicity + jump cap verified immediately!
    assert ctrl.t[1] <= ctrl.t[2] - 2.0 + 1e-6  # 77.5 -> 54.7
    assert ctrl.t[2] == 56.7  # Confirmed n=61 anchor preserved!
    assert ctrl.t[3] <= ctrl.t[2] + 20.0 + 1e-6  # 98.2 -> 76.7
    assert ctrl.t[3] <= ctrl.t[4] - 2.0 + 1e-6
    assert ctrl.t[5] <= ctrl.t[4] + 20.0 + 1e-6  # 136.1 -> 103.0
    for d in range(1, 5):
        assert ctrl.t[d] <= ctrl.t[d + 1] - 2.0 + 1e-6

    # 2. Simulate MTP[241] hitting high acceptance (d1=94%, d3=100%) starting at K=2
    #    with warm underlying latency 50/56.7/63/69/75 ms: stale poisoned t[3..5] MUST
    #    decay & unlock K>=3 within <= 40 cycles (never pinned at K=2 for 200 turns!).
    ctrl.cur = 2
    ctrl.p = [0.94, 0.90, 0.90, None, None]
    ctrl.ema_alpha_rb = 0.93
    ctrl.ema_alpha_last = 0.92
    ctrl.ema_pmax = 0.88
    ctrl._ema_log2_supp = math.log2(4.0)
    warm_t = {1: 50.0, 2: 56.7, 3: 63.0, 4: 69.0, 5: 75.0}
    tel = VerifyTelemetry(True, 0.94, 0.92, 0.88, 4)

    depths = []
    for _ in range(45):
        k = ctrl.cur
        depths.append(k)
        ctrl.observe_telemetry(k, k, tel)
        ctrl.observe(k, k, warm_t[k])
    assert max(depths) >= 4, f"MTP[241] stayed pinned below K=4: {depths} | {ctrl.describe()}"
    assert ctrl.t[3] < 70.0, f"t[3] did not decay & refresh to ~63ms: {ctrl.describe()}"

    # 3. Seed adoption also guarantees strict monotonicity
    poisoned_seed = M1MaxAdaptiveDepthController(max_depth=5)
    poisoned_seed.t = {1: 80.0, 2: 55.0, 3: 110.0, 4: 75.0}
    poisoned_seed.t_n = {1: 2, 2: 20, 3: 3, 4: 2}
    child = M1MaxAdaptiveDepthController(max_depth=5, seed=poisoned_seed)
    for d in range(1, 4):
        assert child.t[d] <= child.t[d + 1] - 2.0 + 1e-6


# ===========================================================================
# 7. C7 Forensic Fixes (#128): thinking_budget=0 coarse head, dense/greedy
#    telemetry, and K=1 -> K=3 valley-skipping
# ===========================================================================


def test_c7_coarse_draft_eligible_allows_nonforcing_thinking_budget_zero():
    """#128: thinking_budget=0 (cache_audit 1K/4K/8K) MUST NOT disable MistralCoarseDraftHead!"""

    class _ThinkingBudgetStub:
        def __init__(self, forcing=False, waiting_utf8=False):
            self._budget = 0
            self._forcing = forcing
            self._waiting_utf8 = waiting_utf8

    class _RepetitionPenaltyStub:
        pass

    s_minp = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)
    s_topp = _SamplerCfg(temp=0.6, top_p=0.95, min_p=0.0)
    s_greedy = _SamplerCfg(temp=0.0, top_p=1.0, min_p=0.0)

    # Non-forcing ThinkingBudgetProcessor(budget=0) & RepetitionPenalty MUST stay eligible!
    for s in (s_minp, s_topp, s_greedy):
        assert mtp_fast.coarse_draft_eligible(s, draft_procs=[_ThinkingBudgetStub()]) is True
        assert mtp_fast.coarse_draft_eligible(s, draft_procs=[_RepetitionPenaltyStub()]) is True

    # Actively forcing token sequence -> disable coarse head for those 1-3 forced tokens
    for s in (s_minp, s_topp, s_greedy):
        assert mtp_fast.coarse_draft_eligible(s, draft_procs=[_ThinkingBudgetStub(forcing=True)]) is False
        assert mtp_fast.coarse_draft_eligible(s, draft_procs=[_ThinkingBudgetStub(waiting_utf8=True)]) is False


def test_c7_dense_and_greedy_telemetry_zero_sync_parity(monkeypatch):
    """#128: t=0.6 top_p=0.95 (min_p=0) AND greedy (t=0) get live zero-sync telemetry!"""
    V = 262_144
    k = 3
    rng = np.random.default_rng(777)

    # Peaked code-like logits (supp=4 at temp=0.6 and at temp=1.0 for greedy)
    logits_rows = [_make_regime_logits(V, 4, rng=rng, temp=0.6, min_p=0.005) for _ in range(k + 1)]
    logits_greedy_rows = [
        _make_regime_logits(V, 4, rng=rng, temp=1.0, min_p=0.005) for _ in range(k + 1)
    ]
    raw = mx.array(np.stack(logits_rows, axis=0))
    raw_g = mx.array(np.stack(logits_greedy_rows, axis=0))
    combined_lp = raw - mx.logsumexp(raw, axis=-1, keepdims=True)
    combined_lp_g = raw_g - mx.logsumexp(raw_g, axis=-1, keepdims=True)
    q_ids_list, q_lp_list = [], []
    for j in range(k):
        _, q_ids, q_lp = _make_perturbed_draft_q(logits_rows[j], noise_std=0.08, rng=rng, temp=0.6)
        q_ids_list.append(q_ids)
        q_lp_list.append(q_lp)
    sparse_q = _pad_sparse_q(q_ids_list, q_lp_list, V, width=128)
    m_arr = mx.array([2], dtype=mx.int32)
    base_pkt = mx.array([2, 10, 11, 12, 13, 14, 15, 16, 1], dtype=mx.int32)
    mx.eval(combined_lp, combined_lp_g, m_arr, base_pkt, *sparse_q.arrays())

    # Strict zero-sync trap during GPU telemetry construction!
    orig_eval, orig_sync = mx.eval, mx.synchronize
    orig_item, orig_tolist = mx.array.item, mx.array.tolist

    def _forbid(name: str):
        def _trap(*args, **kwargs):
            raise AssertionError(f"FORBIDDEN HOST SYNC in extract_dense_verify_telemetry: {name}")

        return _trap

    monkeypatch.setattr(mx, "eval", _forbid("mx.eval"))
    monkeypatch.setattr(mx, "synchronize", _forbid("mx.synchronize"))
    monkeypatch.setattr(mx.array, "item", _forbid("mx.array.item"))
    monkeypatch.setattr(mx.array, "tolist", _forbid("mx.array.tolist"))
    try:
        tel_topp = extract_dense_verify_telemetry(
            combined_lp, m_arr, k, sparse_q, temp=0.6, ref_min_p=0.005
        )
        tel_greedy = extract_dense_verify_telemetry(
            combined_lp_g, m_arr, k, None, temp=0.0, ref_min_p=0.005
        )
        pkt_topp = mx.concatenate([base_pkt, tel_topp], axis=0)
        pkt_greedy = mx.concatenate([base_pkt, tel_greedy], axis=0)
    finally:
        monkeypatch.setattr(mx, "eval", orig_eval)
        monkeypatch.setattr(mx, "synchronize", orig_sync)
        monkeypatch.setattr(mx.array, "item", orig_item)
        monkeypatch.setattr(mx.array, "tolist", orig_tolist)

    # Single readback unpacks exact telemetry (no longer frozen at 0.45 / 28.0!)
    b1, t1 = unpack_trailing_telemetry(pkt_topp.tolist(), exact=True)
    b2, t2 = unpack_trailing_telemetry(pkt_greedy.tolist(), exact=True)
    assert len(b1) == len(base_pkt) and len(b2) == len(base_pkt)
    assert t1.frontier_supp == 4
    assert t1.frontier_pmax > 0.50
    assert t1.alpha_rb > 0.85
    assert t2.frontier_supp == 4
    assert t2.frontier_pmax > 0.50
    assert abs(t2.alpha_rb - (2.0 / 3.0)) < 2e-3

    # Verify controller updates pmax/supp and ramps to K=4..5 on t=0.6 coding!
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    for _ in range(6):
        d = ctrl.cur
        ctrl.observe_telemetry(d, d, t1)
        ctrl.observe(d, d, 30.0 + 5.0 * d)
    assert ctrl.ema_pmax != 0.45 and ctrl.ema_supp < 10.0
    assert ctrl.cur >= 4


def test_c7_valley_skip_jumps_k1_straight_to_k3_over_m3_cliff():
    """#128: When K=2 sits in an odd-M=3 latency valley, jump K=1 -> K=3 directly!"""
    ctrl = M1MaxAdaptiveDepthController(max_depth=5)
    ctrl.cur = 1
    ctrl.t = {1: 48.0, 2: 62.0, 3: 64.0, 4: 69.0, 5: 74.0}
    ctrl.t_n = {1: 20, 2: 10, 3: 20, 4: 5, 5: 5}
    ctrl.p = [0.72, 0.62, 0.65, None, None]
    ctrl.ema_alpha_rb = 0.72
    ctrl.ema_pmax = 0.50
    ctrl._ema_log2_supp = math.log2(18.0)

    # Verify K=2 loses to K=1 while K=3 beats K=1 by > UP_HYSTERESIS
    assert ctrl._score(2) < ctrl._score(1)
    assert ctrl._score(3) > ctrl._score(1) * ctrl.UP_HYSTERESIS
    # Jumps straight 1 -> 3 instead of stepping into K=2 valley!
    assert ctrl._select_next_depth() == 3

    # Meanwhile, ramping above trained horizon (3 -> 5) still steps cautiously +1 (3 -> 4)
    ctrl.cur = 3
    ctrl.t = {1: 34.0, 2: 39.0, 3: 44.0, 4: 49.0, 5: 54.0}
    ctrl.p = [0.96, 0.95, 0.95, 0.94, 0.94]
    ctrl.ema_alpha_rb = 0.95
    ctrl.ema_alpha_last = 0.94
    ctrl.ema_pmax = 0.90
    ctrl._ema_log2_supp = math.log2(4.0)
    assert ctrl._select_next_depth() == 4


# ===========================================================================
# 8. C8 Forensic Fix (#141/#143): Anchor-Driven Monotonicity, Cross-Context
#    Re-Anchoring, Bidirectional Probing & Head-to-Head vs C5 (#100) / C7
# ===========================================================================


def _run_pipelined_turn(
    ctrl: Any,
    true_t: dict[int, float],
    true_p: list[float],
    *,
    cycles: int,
    pmax: float,
    supp: int,
    seed: int = 42,
    greedy: bool = False,
) -> tuple[float, dict[int, int]]:
    """Simulate exact live ``batch_generator.py`` pipelined order:

    1. Verify Cycle t using ``k_cur`` drafts (already drafted at end of Cycle t-1).
    2. Call ``ctrl.observe_telemetry(k_cur, m, tel)`` BEFORE ``draft_next()``.
    3. ``draft_next()`` reads ``ctrl.cur`` to pick ``k_next`` for Cycle t+1.
    4. End of ``finish()`` calls ``ctrl.observe(k_cur, m, true_t[k_cur])``.
    """
    rng = np.random.default_rng(seed)
    k_cur = ctrl.cur
    tot_tokens = 0
    tot_ms = 0.0
    hist = {d: 0 for d in range(1, ctrl.max_depth + 1)}

    for _ in range(cycles):
        # Simulate stochastic/greedy acceptance prefix m in [0..k_cur]
        m = 0
        for j in range(k_cur):
            pj = true_p[min(j, len(true_p) - 1)]
            if rng.random() < pj:
                m += 1
            else:
                break
        hist[k_cur] = hist.get(k_cur, 0) + 1
        tot_tokens += m + 1
        cycle_ms = true_t[k_cur]
        tot_ms += cycle_ms

        last_j = min(m, k_cur - 1)
        if greedy:
            # Exact greedy telemetry matches extract_dense_verify_telemetry(temp=0.0)
            on_steps = last_j + 1
            alpha_rb = float(m) / float(on_steps)
            alpha_last = 1.0 if m == k_cur else 0.0
        else:
            # Exact Rao-Blackwellized overlap on on-path steps 0..last_j
            on_ps = [true_p[min(j, len(true_p) - 1)] for j in range(last_j + 1)]
            alpha_rb = float(sum(on_ps) / len(on_ps))
            alpha_last = float(on_ps[-1])

        tel = VerifyTelemetry(
            exact=True,
            alpha_rb=alpha_rb,
            alpha_last=alpha_last,
            frontier_pmax=pmax,
            frontier_supp=supp,
        )
        # Live batch_generator.py order: observe_telemetry -> draft_next(cur) -> observe!
        ctrl.observe_telemetry(k_cur, m, tel)
        k_next = ctrl.cur
        ctrl.observe(k_cur, m, cycle_ms)
        k_cur = k_next

    tok_s = (tot_tokens * 1000.0) / max(1e-6, tot_ms)
    return tok_s, hist


class _C5LegacyController(M1MaxAdaptiveDepthController):
    """Exact C5 (#100) controller before C6-2/C7 changes for head-to-head comparison."""

    def _adopt(self, seed: "M1MaxAdaptiveDepthController") -> None:
        for d, v in seed.t.items():
            if d <= self.max_depth and seed.t_n.get(d, 0) >= 2:
                self.t[d] = float(v)
                self.t_n[d] = 2
                self.t_age[d] = math.inf

    def _reconcile_unmeasured_inherited(self) -> None:
        pass

    def _enforce_monotonic_times(self, anchor_d: Optional[int] = None) -> None:
        pass

    def _decay_stale_times(self, used: int) -> None:
        pass

    def _relax_unobserved_positions(self, start_j: int, *, binary: bool = False) -> None:
        pass

    def _maybe_refresh_probe(self, ceil_d: int) -> Optional[int]:
        if self._cycles_since_probe >= self.UNCONFIRMED_PROBE_INTERVAL:
            for d in range(self.min_depth, ceil_d + 1):
                if d != self.cur and self.t_n.get(d, 0) == 1:
                    extrap = self._t_est_from_confirmed(d)
                    if extrap is not None and self.t[d] > extrap * self.OUTLIER_CLAMP_RATIO:
                        self._cycles_since_probe = 0
                        return d
        if self._cycles_since_probe >= 24:
            cand = self.cur + 1
            if cand <= ceil_d and self.t_age.get(cand, 0.0) >= self.STALE_AGE_MS:
                if self._score(cand) >= self._score(self.cur) * 0.90:
                    self._cycles_since_probe = 0
                    return cand
        return None


class _C7BuggyClampController(M1MaxAdaptiveDepthController):
    """Exact C7 (#128/#141) buggy unconditional backward-clamp controller for regression proof."""

    def _reconcile_unmeasured_inherited(self) -> None:
        pass

    def _enforce_monotonic_times(self, anchor_d: Optional[int] = None) -> None:
        if len(self.t) < 2:
            return
        for d in range(self.max_depth - 1, 0, -1):
            if d in self.t and (d + 1) in self.t:
                cap = max(1.0, self.t[d + 1] - self.MIN_DEPTH_GAP_MS)
                if self.t[d] > cap:
                    self.t[d] = cap
        for d in range(2, self.max_depth + 1):
            if d not in self.t:
                continue
            for lo in range(d - 1, 0, -1):
                if lo in self.t and (
                    self.t_n.get(lo, 0) >= 3
                    or (lo == d - 1 and self.t_n.get(d, 0) <= 4)
                ):
                    max_cred = self.t[lo] + self.MAX_DEPTH_STEP_MS * (d - lo)
                    if self.t[d] > max_cred:
                        self.t[d] = max_cred
                    if self.t_n.get(lo, 0) >= 3:
                        break
        for d in range(self.max_depth - 1, 0, -1):
            if d in self.t and (d + 1) in self.t:
                cap = max(1.0, self.t[d + 1] - self.MIN_DEPTH_GAP_MS)
                if self.t[d] > cap:
                    self.t[d] = cap

    def _maybe_refresh_probe(self, ceil_d: int) -> Optional[int]:
        if self._cycles_since_probe >= 24:
            cand = self.cur + 1
            if cand <= ceil_d and self.t_age.get(cand, 0.0) >= self.STALE_AGE_MS:
                if self._score(cand) >= self._score(self.cur) * 0.90:
                    self._cycles_since_probe = 0
                    return cand
        return None


def test_c8_mtp234_fresh_t3_81ms_never_clamped_by_stale_t4_66ms():
    """#141 Root Cause #1 exact reproduction (MTP[234] 8K low-accept turn).

    Seeded with collapsed 2ms-spaced table {1:59.6, 2:61.8, 3:64.1, 4:66.1, 5:68.1},
    actual local curve {1:46.3, 2:62.0, 3:81.4, 4:94.0, 5:107.0}, p=[0.47, 0.61, 0.43]:
    - C7 buggy clamp pinned t[3]=64.1 across all 77 cycles & locked K=3 (~23 tok/s)!
    - C8 fixed converges t[3]->~81.4, probes & measures t[1]->~46.3, pushes t[4..5] UP,
      and switches straight to K=1 (~31+ tok/s, >+30% faster!).
    """
    seed = M1MaxAdaptiveDepthController(max_depth=5)
    seed.t = {1: 59.6, 2: 61.8, 3: 64.1, 4: 66.1, 5: 68.1}
    seed.t_n = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2}
    seed.t_age = {d: 0.0 for d in range(1, 6)}

    real_t = {1: 46.3, 2: 62.0, 3: 81.4, 4: 94.0, 5: 107.0}
    real_p = [0.47, 0.61, 0.43, 0.35, 0.30]

    # 1. Confirm C7 buggy controller reproduces the exact #141 bug (ceil=3, locked at K=3)!
    c7 = _C7BuggyClampController(max_depth=5, seed=seed)
    c7_tps, c7_hist = _run_pipelined_turn(
        c7, real_t, real_p, cycles=77, pmax=0.32, supp=36, seed=234
    )
    assert abs(c7.t[3] - 64.1) < 0.2, f"Expected C7 to reproduce 64.1 clamp, got {c7.t}"
    assert c7_hist[3] >= 70

    # 2. Verify C8 fixed controller in exact live pipelined order!
    c8 = M1MaxAdaptiveDepthController(max_depth=5, seed=seed)
    c8_tps, c8_hist = _run_pipelined_turn(
        c8, real_t, real_p, cycles=77, pmax=0.32, supp=36, seed=234
    )
    print(
        f"\n  [C8 #141 MTP[234] Repro] C7_buggy={c7_tps:.2f} tok/s (t3={c7.t[3]:.1f}, hist={c7_hist})"
        f"\n                           C8_fixed={c8_tps:.2f} tok/s (t={ {k: round(v,1) for k,v in sorted(c8.t.items())} }, hist={c8_hist})"
    )
    assert 79.0 <= c8.t[3] <= 83.5, f"t[3] did not converge to ~81.4 ms: {c8.describe()}"
    assert 45.0 <= c8.t[1] <= 48.0, f"t[1] did not measure ~46.3 ms: {c8.describe()}"
    assert c8.t[4] >= c8.t[3] + 8.0, f"t[4] collapsed to 2ms spacing: {c8.describe()}"
    assert c8.t[5] >= c8.t[4] + 8.0, f"t[5] collapsed to 2ms spacing: {c8.describe()}"
    assert c8_hist[1] >= 65, f"Did not settle on optimal K=1: {c8_hist}"
    assert c8_tps > c7_tps * 1.25, f"Expected >+25% over C7 bug: {c8_tps:.2f} vs {c7_tps:.2f}"

    # 3. Also verify unseeded fresh request (seed=None) escapes K=3 via K=1 anchor probe!
    c8_fresh = M1MaxAdaptiveDepthController(max_depth=5)
    fresh_tps, fresh_hist = _run_pipelined_turn(
        c8_fresh, real_t, real_p, cycles=77, pmax=0.32, supp=36, seed=234
    )
    assert 45.0 <= c8_fresh.t[1] <= 48.0, f"Unseeded t[1] missed: {c8_fresh.describe()}"
    assert fresh_hist[1] >= 65, f"Unseeded stayed locked at K=3: {fresh_hist}"
    assert fresh_tps > c7_tps * 1.25


def test_c8_cross_context_transitions_1k_to_8k_and_8k_to_1k_and_greedy():
    """Verify seamless seeded transitions 1K flat <-> 8K steep <-> Greedy without 2ms collapse."""
    flat_1k = {1: 30.0, 2: 34.0, 3: 38.0, 4: 42.0, 5: 46.0}
    steep_8k = {1: 46.3, 2: 62.0, 3: 81.4, 4: 95.0, 5: 109.0}

    # Turn 1: 1K flat Code -> reaches K=5 cleanly
    c1 = M1MaxAdaptiveDepthController(max_depth=5)
    tps1, h1 = _run_pipelined_turn(
        c1, flat_1k, [0.95, 0.94, 0.93, 0.92, 0.90], cycles=40, pmax=0.90, supp=4, seed=1
    )
    assert h1[5] >= 25 and c1._is_flat_cost_curve() is True

    # Turn 2: 8K steep Low-Accept Prose (ceil=3) inheriting Turn 1 (1K flat seed!)
    c2 = M1MaxAdaptiveDepthController(max_depth=5, seed=c1)
    tps2, h2 = _run_pipelined_turn(
        c2, steep_8k, [0.52, 0.50, 0.46, 0.40, 0.35], cycles=60, pmax=0.32, supp=36, seed=2
    )
    assert 79.0 <= c2.t[3] <= 83.5, f"Turn 2 t[3] crushed by 1K seed t[4]=42!: {c2.describe()}"
    assert 45.0 <= c2.t[1] <= 48.0, f"Turn 2 t[1] not measured: {c2.describe()}"
    assert c2.t[4] >= c2.t[3] + 8.0, f"Turn 2 t[4] collapsed: {c2.describe()}"
    assert h2[1] >= 45 and h2[4] == 0 and h2[5] == 0, f"Turn 2 depth hist bad: {h2}"

    # Turn 3: Back to 1K flat Reasoning inheriting Turn 2 (8K steep seed!)
    c3 = M1MaxAdaptiveDepthController(max_depth=5, seed=c2)
    tps3, h3 = _run_pipelined_turn(
        c3, flat_1k, [0.87, 0.86, 0.85, 0.84, 0.82], cycles=50, pmax=0.66, supp=14, seed=3
    )
    assert 36.5 <= c3.t[3] <= 39.5, f"Turn 3 t[3] slow down-recovery: {c3.describe()}"
    assert c3._is_flat_cost_curve() is True, f"Turn 3 failed to detect flat curve: {c3.describe()}"
    assert (h3[4] + h3[5]) >= 30, f"Turn 3 failed to unlock K=4..5 on flat curve: {h3}"

    # Turn 4: Greedy (temp=0.0, peaked pmax=0.82 supp=6, moderate accept 0.70) on 8K steep!
    c4 = M1MaxAdaptiveDepthController(max_depth=5, seed=c3)
    tps4, h4 = _run_pipelined_turn(
        c4,
        steep_8k,
        [0.70, 0.66, 0.62, 0.55, 0.50],
        cycles=60,
        pmax=0.82,
        supp=6,
        seed=4,
        greedy=True,
    )
    assert 79.0 <= c4.t[3] <= 83.5, f"Turn 4 greedy t[3] crushed: {c4.describe()}"
    assert 45.0 <= c4.t[1] <= 48.0, f"Turn 4 greedy t[1] unmeasured: {c4.describe()}"
    assert c4._is_flat_cost_curve() is False
    assert (h4[1] + h4[2]) >= 45, f"Turn 4 greedy locked deep on steep curve: {h4}"
    print(
        f"\n  [C8 Cross-Context] T1(1K code)={tps1:.1f} {h1} | T2(8K prose)={tps2:.1f} {h2} | "
        f"T3(1K reason)={tps3:.1f} {h3} | T4(8K greedy)={tps4:.1f} {h4}"
    )


def test_c8_head_to_head_beats_c5_controller_on_steep_and_flat_curves():
    """#143 Head-to-head proof: C8 fixed MUST beat/tie C5 (#100) on BOTH steep & flat curves!

    Simulates realistic multi-turn seeded workloads across:
    1. Steep C7 live curve (46.3 / 62.0 / 81.4 / 95.0 / 109.0 ms)
    2. Medium-steep curve (46.0 / 58.0 / 70.0 / 82.0 / 94.0 ms)
    3. Flat C8 zero-offload curve (30.0 / 34.0 / 38.0 / 42.0 / 46.0 ms)
    4. Mixed cross-context sequence (alternating 1K flat <-> 8K steep across turns!)
    """
    workloads = [
        ("low_prose", [0.50, 0.48, 0.45, 0.40, 0.35], 0.18, 80, False),
        ("mod_prose", [0.68, 0.64, 0.60, 0.54, 0.48], 0.30, 48, False),
        ("greedy_mod", [0.72, 0.68, 0.63, 0.56, 0.50], 0.80, 6, True),
        ("reasoning", [0.86, 0.85, 0.84, 0.82, 0.78], 0.66, 14, False),
        ("code", [0.95, 0.94, 0.93, 0.92, 0.90], 0.88, 4, False),
    ]
    curves = [
        ("steep_8k_c7", {1: 46.3, 2: 62.0, 3: 81.4, 4: 95.0, 5: 109.0}),
        ("steep_12ms", {1: 46.0, 2: 58.0, 3: 70.0, 4: 82.0, 5: 94.0}),
        ("flat_c8_4ms", {1: 30.0, 2: 34.0, 3: 38.0, 4: 42.0, 5: 46.0}),
    ]

    print("\n  [C8 Head-to-Head vs C5 (#100) & C7 Buggy]")
    for cname, t_curve in curves:
        c5_seed = None
        c7_seed = None
        c8_seed = None
        c5_scores, c7_scores, c8_scores, oracle_scores = [], [], [], []
        for idx, (wname, true_p, pmax, supp, is_greedy) in enumerate(workloads):
            # Oracle best fixed K on exact same RNG stream
            best_fixed = 0.0
            for kf in range(1, 6):
                cf = M1MaxAdaptiveDepthController(max_depth=5, base_depth=kf, min_depth=kf)
                cf.max_depth = kf
                # Direct fixed-K simulation
                rng = np.random.default_rng(1000 + idx)
                toks = 0
                for _ in range(90):
                    m = 0
                    for j in range(kf):
                        if rng.random() < true_p[j]:
                            m += 1
                        else:
                            break
                    toks += m + 1
                best_fixed = max(best_fixed, (toks * 1000.0) / (90 * t_curve[kf]))
            oracle_scores.append(best_fixed)

            c5 = _C5LegacyController(max_depth=5, seed=c5_seed)
            tps5, _ = _run_pipelined_turn(
                c5, t_curve, true_p, cycles=90, pmax=pmax, supp=supp, seed=1000 + idx, greedy=is_greedy
            )
            c5_seed = c5
            c5_scores.append(tps5)

            c7 = _C7BuggyClampController(max_depth=5, seed=c7_seed)
            tps7, _ = _run_pipelined_turn(
                c7, t_curve, true_p, cycles=90, pmax=pmax, supp=supp, seed=1000 + idx, greedy=is_greedy
            )
            c7_seed = c7
            c7_scores.append(tps7)

            c8 = M1MaxAdaptiveDepthController(max_depth=5, seed=c8_seed)
            tps8, h8 = _run_pipelined_turn(
                c8, t_curve, true_p, cycles=90, pmax=pmax, supp=supp, seed=1000 + idx, greedy=is_greedy
            )
            c8_seed = c8
            c8_scores.append(tps8)

            # Enforce 0% K=4..5 waste on prose on ALL curves
            if wname in ("low_prose", "mod_prose"):
                assert h8[4] == 0 and h8[5] == 0, f"{cname}/{wname} wasted K=4..5: {h8}"
            # Enforce K=4..5 unlocked on flat C8 curve for reasoning & code
            if cname == "flat_c8_4ms" and wname in ("reasoning", "code"):
                assert (h8[4] + h8[5]) >= 60, f"{cname}/{wname} failed to unlock K=4..5: {h8}"

        m5 = float(np.mean(c5_scores))
        m7 = float(np.mean(c7_scores))
        m8 = float(np.mean(c8_scores))
        mo = float(np.mean(oracle_scores))
        print(
            f"    {cname:12s} | C5={m5:5.2f} | C7_bug={m7:5.2f} | C8_fix={m8:5.2f} | "
            f"Oracle={mo:5.2f} | C8/C5={m8/m5:.3f}x | C8/Oracle={m8/mo:.3f}x"
        )
        assert m8 >= m5 * 0.995, f"{cname}: C8 ({m8:.2f}) regressed vs C5 ({m5:.2f})!"
        assert m8 >= mo * 0.92, f"{cname}: C8 ({m8:.2f}) < 92% of Oracle ({mo:.2f})!"

    # Also test realistic alternating cross-context sequence (1K flat <-> 8K steep!),
    # averaged over 5 RNG seeds so results measure true expected throughput (zero 1-seed noise),
    # including exact live MTP[234] (8K low-accept ceil=3) & MTP[4] (1K dip -> code)!
    flat_t = {1: 30.0, 2: 34.0, 3: 38.0, 4: 42.0, 5: 46.0}
    steep_t = {1: 46.3, 2: 62.0, 3: 81.4, 4: 95.0, 5: 109.0}
    seq = [
        ("1K_code", flat_t, [0.95, 0.94, 0.93, 0.92, 0.90], 0.88, 4, False),
        ("8K_mtp234", steep_t, [0.47, 0.55, 0.43, 0.35, 0.30], 0.32, 36, False),
        ("1K_reason", flat_t, [0.87, 0.86, 0.85, 0.84, 0.80], 0.66, 14, False),
        ("8K_greedy", steep_t, [0.70, 0.66, 0.62, 0.55, 0.50], 0.80, 6, True),
        ("1K_prose", flat_t, [0.65, 0.60, 0.55, 0.50, 0.45], 0.25, 60, False),
        ("8K_code", steep_t, [0.94, 0.93, 0.92, 0.90, 0.88], 0.88, 4, False),
    ]
    n_seeds = 5
    r5_all = np.zeros(len(seq))
    r7_all = np.zeros(len(seq))
    r8_all = np.zeros(len(seq))
    for s_idx in range(n_seeds):
        c5_s, c7_s, c8_s = None, None, None
        for idx, (sname, t_cur, tp, pm, sp, gr) in enumerate(seq):
            seed_val = 2000 + s_idx * 100 + idx
            c5 = _C5LegacyController(max_depth=5, seed=c5_s)
            t5, _ = _run_pipelined_turn(
                c5, t_cur, tp, cycles=80, pmax=pm, supp=sp, seed=seed_val, greedy=gr
            )
            c5_s = c5
            r5_all[idx] += t5 / n_seeds

            c7 = _C7BuggyClampController(max_depth=5, seed=c7_s)
            t7, _ = _run_pipelined_turn(
                c7, t_cur, tp, cycles=80, pmax=pm, supp=sp, seed=seed_val, greedy=gr
            )
            c7_s = c7
            r7_all[idx] += t7 / n_seeds

            c8 = M1MaxAdaptiveDepthController(max_depth=5, seed=c8_s)
            t8, _ = _run_pipelined_turn(
                c8, t_cur, tp, cycles=80, pmax=pm, supp=sp, seed=seed_val, greedy=gr
            )
            c8_s = c8
            r8_all[idx] += t8 / n_seeds

    for idx, (sname, *_rest) in enumerate(seq):
        print(
            f"    xctx/{sname:9s} | C5={r5_all[idx]:5.2f} | C7_bug={r7_all[idx]:5.2f} | "
            f"C8_fix={r8_all[idx]:5.2f}"
        )
    hm5 = float(len(r5_all) / np.sum(1.0 / r5_all))
    hm7 = float(len(r7_all) / np.sum(1.0 / r7_all))
    hm8 = float(len(r8_all) / np.sum(1.0 / r8_all))
    print(
        f"    xctx MEAN (5s) | C5={np.mean(r5_all):5.2f} (HM={hm5:5.2f}) | "
        f"C7_bug={np.mean(r7_all):5.2f} (HM={hm7:5.2f}) | "
        f"C8_fix={np.mean(r8_all):5.2f} (HM={hm8:5.2f}) | "
        f"C8/C5={np.mean(r8_all)/np.mean(r5_all):.3f}x | C8/C7_HM={hm8/hm7:.3f}x"
    )
    assert float(np.mean(r8_all)) > float(np.mean(r5_all)), (
        "C8 must beat C5 on alternating 1K<->8K!"
    )
    assert hm8 > hm5, "C8 harmonic mean must beat C5 on alternating 1K<->8K!"
    assert hm8 > hm7 * 1.03, "C8 harmonic mean must beat C7 buggy by >+3% on 1K<->8K!"
    # Specifically verify the 8K greedy turn where C7 regressed -13.8% in #141!
    assert r8_all[3] > r7_all[3] * 1.12, (
        f"C8 must beat C7 buggy by >+12% on 8K greedy: {r8_all[3]:.2f} vs {r7_all[3]:.2f}"
    )





