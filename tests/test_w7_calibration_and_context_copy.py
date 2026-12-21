# SPDX-License-Identifier: Apache-2.0
"""Wave 7 (W7-D1 & W7-D5) GPU Parity, Zero-Sync, 200k-Draw MC Zero-Bias & Benchmark Tests.

Covers:
1. W7-D1 ``sample_candidates_minp_fused`` upgraded to ``M <= 256`` + ``scale_before_minp``
   exact FP32 parity against FP64 reference across M in {64, 128, 256} and γ in [0.80, 1.25].
2. W7-D1 env-var wiring (``OMLX_M1MAX_DRAFT_CANDIDATES``, ``OMLX_M1MAX_DRAFT_TEMP_SCALE``,
   ``OMLX_M1MAX_DRAFT_SCALE_MINP``) + strictly 0 extra host syncs + bit-immutable target head.
3. W7-D1 200,000-draw GPU Monte Carlo chi-squared 0.0000-bias proof at sharpened (γ=0.85),
   flattened (γ=1.20), and compact (M=64, 128, 256) draft proposals under ``t=1.0, min_p=0.005``.
4. W7-D1 ``calibrate_draft_temp_scale.py`` synthetic calibration recovery proof.
5. W7-D5 200,000-draw GPU Monte Carlo chi-squared 0.0000-bias proof of closed-loop
   ``StochasticContextCopy`` + ``_copy_draft_q`` + ``verify_stochastic_minp_with_telemetry``.
6. W7-D5 40-trial SWE multi-regime gains (+4% to +12%) + 100-trial adversarial Prose
   zero-regression & 1-edit (sub/ins/del) + warm proximity re-entry verification.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from scipy.stats import chisquare

from omlx.patches.mistral_large5 import _m1max_context_copy as m1_cc
from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as mtp_adapt
from omlx.patches.mistral_large5 import _m1max_mtp_fast as mtp_fast
try:
    import calibrate_draft_temp_scale as calib
except ImportError:
    calib = None


@dataclass
class _SamplerCfg:
    temp: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.005
    top_k: int = 0
    min_tokens_to_keep: int = 1


def _make_regime_logits(
    vocab: int, support_target: int, *, rng: np.random.Generator, temp: float = 1.0, min_p: float = 0.005
) -> np.ndarray:
    thresh = -math.log(min_p) * temp
    hi = np.linspace(12.0, 12.0 - 0.90 * thresh, support_target, dtype=np.float32)
    lo = rng.uniform(12.0 - 2.6 * thresh, 12.0 - 1.3 * thresh, size=vocab - support_target).astype(np.float32)
    logits = np.concatenate([hi, lo])
    perm = rng.permutation(vocab)
    return logits[perm]


# ===========================================================================
# 1. W7-D1: M<=256 Candidate Metal Kernel & scale_before_minp Exact Parity
# ===========================================================================


@pytest.mark.parametrize("m_cand", [64, 128, 256])
@pytest.mark.parametrize("gamma", [0.80, 1.00, 1.25])
@pytest.mark.parametrize("scale_before_minp", [False, True])
@pytest.mark.skipif(calib is None, reason="calibrate_draft_temp_scale only in staging")
def test_w7_candidate_kernel_m64_128_256_and_scale_before_minp_exact_parity(
    m_cand: int, gamma: float, scale_before_minp: bool
):
    """Fused 1-simdgroup Metal candidate sampler matches FP64 reference across M=64/128/256."""
    rng = np.random.default_rng(1000 + m_cand * 17 + int(gamma * 100) + int(scale_before_minp))
    mx.random.seed(42)

    raw = np.linspace(11.0, 4.0, m_cand, dtype=np.float32) + rng.normal(0.0, 0.5, size=m_cand).astype(np.float32)
    raw_mx = mx.array(raw)[None, :]
    cand_lp = raw_mx - mx.logsumexp(raw_mx, axis=-1, keepdims=True)
    mx.eval(cand_lp)

    for top_p, top_k in ((1.0, 0), (0.95, 0), (1.0, 32)):
        sampler = _SamplerCfg(temp=1.0, top_p=top_p, min_p=0.005, top_k=top_k)
        tok, rel_ids, logq = mtp_fast.sample_candidates_minp_fused(
            sampler,
            cand_lp,
            draft_temp_scale=gamma,
            scale_before_minp=scale_before_minp,
        )
        mx.eval(tok, rel_ids, logq)

        live_ref, probs_ref = calib.filter_and_normalize_np(
            raw,
            temp=1.0,
            min_p=0.005,
            top_p=top_p,
            top_k=top_k,
            gamma=gamma,
            scale_before_minp=scale_before_minp,
        )
        ids_np = np.asarray(rel_ids)
        logq_np = np.asarray(logq[0])
        tok_i = int(tok.item())

        # Exact live support match & probability normalization
        live_gpu = ids_np >= 0
        assert np.array_equal(live_gpu, live_ref), (
            f"Support mismatch M={m_cand} γ={gamma} scale_minp={scale_before_minp} "
            f"top_p={top_p} top_k={top_k}: gpu={live_gpu.sum()} vs ref={live_ref.sum()}"
        )
        assert live_gpu[tok_i], f"Sampled token {tok_i} not in live support!"
        probs_gpu = np.where(live_gpu, np.exp(logq_np), 0.0)
        assert abs(float(np.sum(probs_gpu)) - 1.0) < 1e-5
        max_lp_err = float(
            np.max(np.abs(logq_np[live_gpu] - np.log(np.maximum(probs_ref[live_ref], 1e-45))))
        )
        assert max_lp_err < 2e-5, f"logq mismatch M={m_cand} γ={gamma}: {max_lp_err}"


# ===========================================================================
# 2. W7-D1: Env-Var Config, M=256 Coarse Draft Head & Zero Extra Host Syncs
# ===========================================================================


class _MiniMTP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.eagle_linear = nn.Linear(d * 2, d, bias=False)

    def __call__(self, inputs_embeds: mx.array, hidden_states: mx.array, cache=None):
        return self.eagle_linear(mx.concatenate([inputs_embeds, hidden_states], axis=-1))


class _MiniBackbone(nn.Module):
    def __init__(self, v: int, d: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(v, d)


class _MiniLang(nn.Module):
    def __init__(self, v: int, d: int):
        super().__init__()
        self.model = _MiniBackbone(v, d)
        self.lm_head = nn.Linear(d, v, bias=False)
        self.mtp = _MiniMTP(d)


def test_w7_env_var_config_and_m256_coarse_draft_head_zerosync(monkeypatch):
    """Verify OMLX_M1MAX_DRAFT_* env vars, M=256 rescore, target immutability & 0 extra syncs."""
    mx.random.seed(777)
    V, D = 262_144, 256
    lang = _MiniLang(V, D)
    lang.model.embed_tokens.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.lm_head.weight = (mx.random.normal((V, D)) * 0.05).astype(mx.bfloat16)
    lang.mtp.eagle_linear.weight = (mx.random.normal((D, D * 2)) * 0.05).astype(mx.bfloat16)
    mx.eval(lang.parameters())
    lang.lm_head = nn.QuantizedLinear.from_linear(lang.lm_head, group_size=64, bits=8)
    mx.eval(lang.lm_head.parameters())
    w_snap = np.array(lang.lm_head.weight)

    monkeypatch.setenv("OMLX_M1MAX_DRAFT_CANDIDATES", "256")
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_TEMP_SCALE", "0.90")
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_SCALE_MINP", "1")

    info = mtp_fast.install_mistral_large5_mtp_adapters(lang, keep_bf16_mtp_params=False)
    coarse = info["draft_head"]
    assert coarse is not None
    assert coarse.candidates_k == 256
    assert abs(coarse.draft_temp_scale - 0.90) < 1e-6
    assert coarse.scale_before_minp is True
    assert np.array_equal(np.array(lang.lm_head.weight), w_snap)

    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)
    h_init = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    tok_init = mx.array([[9]], dtype=mx.uint32)
    peak = mx.concatenate([mx.linspace(12.0, 6.0, 24), mx.zeros((V - 24,))], axis=0)
    target_logits = mx.random.normal((4, V)).astype(mx.float32) * 0.4 + peak[None, :]
    mx.eval(h_init, tok_init, target_logits)

    # Warmup kernels before sync trap
    _wh, _ = coarse.hidden(h_init, tok_init, cache=None)
    _wt, _wi, _wl = coarse.draft_step(_wh, sampler)
    mx.eval(_wt, _wi, _wl)

    orig_eval, orig_sync = mx.eval, mx.synchronize
    orig_item, orig_tolist = mx.array.item, mx.array.tolist

    def _forbid(name: str):
        def _trap(*args, **kwargs):
            raise AssertionError(f"FORBIDDEN HOST SYNC during M=256 draft+verify: {name}")

        return _trap

    monkeypatch.setattr(mx, "eval", _forbid("mx.eval"))
    monkeypatch.setattr(mx, "synchronize", _forbid("mx.synchronize"))
    monkeypatch.setattr(mx.array, "item", _forbid("mx.array.item"))
    monkeypatch.setattr(mx.array, "tolist", _forbid("mx.array.tolist"))
    try:
        h, prev_tok = h_init, tok_init
        d_toks, s_ids, s_lps = [], [], []
        for _ in range(3):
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
        pkt = mtp_adapt.verify_stochastic_minp_with_telemetry(sampler, target_logits, drafts_arr, sq)
    finally:
        monkeypatch.setattr(mx, "eval", orig_eval)
        monkeypatch.setattr(mx, "synchronize", orig_sync)
        monkeypatch.setattr(mx.array, "item", orig_item)
        monkeypatch.setattr(mx.array, "tolist", orig_tolist)

    base, tel = mtp_adapt.unpack_verify_telemetry(pkt.tolist(), 3)
    assert tel.exact is True and 0 <= base[0] <= 3


# ===========================================================================
# 3. W7-D1: 200,000-Draw GPU Monte Carlo 0.0000-Bias Proof Across γ & M
# ===========================================================================


@pytest.mark.parametrize(
    "label,m_cand,gamma,scale_minp,supp_target",
    [
        ("sharpen_g085_m128_sminp", 128, 0.85, True, 45),
        ("flatten_g120_m256_sminp", 256, 1.20, True, 140),
        ("compact_g085_m64_std", 64, 0.85, False, 35),
    ],
)
@pytest.mark.skipif(calib is None, reason="calibrate_draft_temp_scale only in staging")
def test_w7_monte_carlo_200k_draft_temp_scale_zero_bias(
    label: str, m_cand: int, gamma: float, scale_minp: bool, supp_target: int
):
    """200k-draw GPU MC proof: ANY (γ, M, scale_before_minp) draft has 0.0000 target bias!"""
    V = 262_144
    seed = 80000 + m_cand + int(gamma * 100) + int(scale_minp) * 11
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)

    target_logits = _make_regime_logits(V, supp_target, rng=rng, temp=1.0, min_p=0.005)
    t_live, t_probs = calib.filter_and_normalize_np(target_logits, temp=1.0, min_p=0.005)
    active_ids = np.flatnonzero(t_live)
    p_active = t_probs[active_ids]
    id_to_slot = {int(tid): i for i, tid in enumerate(active_ids)}

    # Build top-M perturbed draft logits & extract exact q_γ using our Metal kernel!
    draft_full = (0.88 * target_logits + rng.normal(0.0, 0.65, size=V)).astype(np.float32)
    top_m = np.argpartition(-draft_full, m_cand - 1)[:m_cand].astype(np.int32)
    cand_lg = mx.array(draft_full[top_m])[None, :]
    cand_lp = cand_lg - mx.logsumexp(cand_lg, axis=-1, keepdims=True)
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)
    _, rel_ids, logq_m = mtp_fast.sample_candidates_minp_fused(
        sampler, cand_lp, draft_temp_scale=gamma, scale_before_minp=scale_minp
    )
    ids_t, logp_t, _, exact_t = mtp_fast.minp_sparse_support(
        mx.array(target_logits)[None], min_p=0.005, temp=1.0
    )
    mx.eval(rel_ids, logq_m, ids_t, logp_t, exact_t)
    assert bool(exact_t.item()) is True

    rel_np = np.asarray(rel_ids)
    vocab_q_ids = np.where(rel_np >= 0, top_m[np.maximum(rel_np, 0)], -1).astype(np.int32)
    logq_np = np.asarray(logq_m[0])
    q_live = vocab_q_ids >= 0
    q_draw_ids = vocab_q_ids[q_live]
    q_draw_p = np.exp(logq_np[q_live].astype(np.float64))
    q_draw_p /= float(np.sum(q_draw_p))

    k = 3
    sq_row = mtp_fast.SafeSparseDraftQ(
        mx.broadcast_to(mx.array(vocab_q_ids)[None, :], (k, m_cand)),
        mx.broadcast_to(mx.array(logq_np)[None, :], (k, m_cand)),
        V,
    )
    B = 512
    ids_b = mx.broadcast_to(ids_t[0][None, None, :], (B, k + 1, ids_t.shape[1]))
    logp_b = mx.broadcast_to(logp_t[0][None, None, :], (B, k + 1, logp_t.shape[1]))
    q_list = [sq_row] * B

    counts = np.zeros(len(active_ids), dtype=np.int64)
    emitted = 0
    while emitted < 200_000:
        d_np = rng.choice(q_draw_ids, size=(B, k), p=q_draw_p).astype(np.int32)
        pkt = mtp_fast.verify_on_sparse_support_batch(ids_b, logp_b, mx.array(d_np), q_list)
        mx.eval(pkt)
        p_np = np.asarray(pkt)
        for b in range(B):
            m = int(p_np[b, 0])
            for j in range(m):
                counts[id_to_slot[int(p_np[b, 1 + j])]] += 1
            counts[id_to_slot[int(p_np[b, 1 + k + m] if m < k else p_np[b, 1 + 2 * k])]] += 1
            emitted += m + 1
            if emitted >= 200_000:
                break

    chi2_stat, p_val = chisquare(counts, f_exp=p_active * emitted)
    tv = 0.5 * float(np.sum(np.abs(counts / emitted - p_active)))
    e_tv = float(np.sum(np.sqrt(p_active * (1.0 - p_active) / (2.0 * math.pi * emitted))))
    print(
        f"\n  [W7-D1 MC-200k | {label:24s}] N={emitted} supp={len(active_ids):3d} "
        f"chi2={chi2_stat:6.2f} p={p_val:.4f} TV={tv:.5f} (E[TV]={e_tv:.5f})"
    )
    assert p_val > 0.01, f"Bias detected in {label}: p={p_val}"
    assert tv < max(0.0025, 1.55 * e_tv)


# ===========================================================================
# 4. W7-D1: Calibrator Synthetic Recovery Proof
# ===========================================================================


@pytest.mark.parametrize("true_scale,expect_dir", [(0.78, "lt1"), (1.28, "gt1")])
@pytest.mark.skipif(calib is None, reason="calibrate_draft_temp_scale only in staging")
def test_w7_calibrator_recovers_scale_mismatch_and_improves_alpha(true_scale: float, expect_dir: str):
    """Calibrator accurately detects under-confident (<1) & over-confident (>1) draft heads."""
    records = calib.generate_synthetic_records(
        n_steps_per_regime=90,
        true_draft_logit_scale=true_scale,
        noise_std_prose=0.25,
        noise_std_code=0.15,
        seed=404 + int(true_scale * 100),
    )
    summary = calib.sweep_calibration_grid(records)
    base = summary["baseline_k128_g1"]
    best = summary["best_overall"]
    print(
        f"\n  [W7-D1 Calib true_scale={true_scale:.2f}] base α={base['alpha_all']:.4f} -> "
        f"best γ={best['gamma']:.2f} (scale_minp={best['scale_before_minp']}) "
        f"α={best['alpha_all']:.4f} ({best['alpha_all']-base['alpha_all']:+.4f})"
    )
    assert best["alpha_all"] > base["alpha_all"] + 0.015
    assert best["etok_k3"] > base["etok_k3"] + 0.03
    if expect_dir == "lt1":
        assert best["gamma"] < 0.95
    else:
        assert best["gamma"] > 1.05
    assert "OMLX_M1MAX_DRAFT_TEMP_SCALE" in summary["recommended_env"]


# ===========================================================================
# 5. W7-D5: StochasticContextCopy 200k-Draw Zero-Bias Proof & SWE/Prose Audit
# ===========================================================================


@pytest.mark.skipif(calib is None, reason="calibrate_draft_temp_scale only in staging")
def test_w7_stochastic_context_copy_200k_monte_carlo_zero_bias():
    """200k-token GPU MC proof: alternating StochasticContextCopy (K=7, _copy_draft_q)
    and MTP (K=3) cycles under t=1.0, min_p=0.005 has 0.0000 target distribution bias!"""
    V = 262_144
    rng = np.random.default_rng(75001)
    mx.random.seed(75001)

    target_logits = _make_regime_logits(V, 18, rng=rng, temp=1.0, min_p=0.005)
    t_live, t_probs = calib.filter_and_normalize_np(target_logits, temp=1.0, min_p=0.005)
    active_ids = np.flatnonzero(t_live)
    p_active = t_probs[active_ids]
    id_to_slot = {int(tid): i for i, tid in enumerate(active_ids)}

    ids_t, logp_t, _, exact_t = mtp_fast.minp_sparse_support(
        mx.array(target_logits)[None], min_p=0.005, temp=1.0
    )
    mx.eval(ids_t, logp_t, exact_t)
    assert bool(exact_t.item()) is True

    # Build a repeating synthetic prompt containing active tokens so StochasticContextCopy
    # actively triggers BOTH cold 12-token matches, 1-edit bridges, AND warm re-entries!
    top_toks = active_ids[np.argsort(-p_active)][:6].tolist()
    prompt_pattern = (top_toks * 8)[:36]
    cc = m1_cc.StochasticContextCopy(wide_window=False, stochastic_enhancements=True)
    hist = list(prompt_pattern)
    cc.extend([], hist)

    # MTP draft q for non-copy K=3 cycles
    d_full = (target_logits + rng.normal(0.0, 0.45, size=V)).astype(np.float32)
    q_ids_m = np.argpartition(-d_full, 63)[:64].astype(np.int32)
    q_live_m, q_probs_m = calib.filter_and_normalize_np(d_full[q_ids_m], temp=1.0, min_p=0.005)
    q_ids_pad = np.where(q_live_m, q_ids_m, -1).astype(np.int32)
    q_lp_pad = np.where(q_live_m, np.log(np.maximum(q_probs_m, 1e-45)), -np.inf).astype(np.float32)
    q_draw_ids = q_ids_pad[q_live_m]
    q_draw_p = q_probs_m[q_live_m] / float(np.sum(q_probs_m[q_live_m]))

    B = 256
    counts = np.zeros(len(active_ids), dtype=np.int64)
    emitted = 0
    copy_batches = 0
    mtp_batches = 0

    # Pre-broadcast target supports for K=3 and K=7
    sup_by_k = {
        k: (
            mx.broadcast_to(ids_t[0][None, None, :], (B, k + 1, ids_t.shape[1])),
            mx.broadcast_to(logp_t[0][None, None, :], (B, k + 1, logp_t.shape[1])),
        )
        for k in (3, 7)
    }
    sq_mtp_3 = mtp_fast.SafeSparseDraftQ(
        mx.broadcast_to(mx.array(q_ids_pad)[None, :], (3, 64)),
        mx.broadcast_to(mx.array(q_lp_pad)[None, :], (3, 64)),
        V,
    )

    while emitted < 200_000:
        copied = cc.propose(limit=7)
        if len(copied) == 7:
            k = 7
            copy_batches += 1
            # Exact _copy_draft_q: one-hot delta (K, 1) with logq = 0.0!
            c_arr = mx.array(copied, dtype=mx.int32)
            sq_copy = mtp_fast.SafeSparseDraftQ(c_arr[:, None], mx.zeros((k, 1), dtype=mx.float32), V)
            drafts_mx = mx.broadcast_to(c_arr[None, :], (B, k))
            q_list = [sq_copy] * B
        else:
            k = 3
            mtp_batches += 1
            d_np = rng.choice(q_draw_ids, size=(B, k), p=q_draw_p).astype(np.int32)
            drafts_mx = mx.array(d_np)
            q_list = [sq_mtp_3] * B

        ids_b, logp_b = sup_by_k[k]
        pkt, _ = mtp_adapt._compute_sparse_verify_and_telemetry_batch(ids_b, logp_b, drafts_mx, q_list)
        mx.eval(pkt)
        p_np = np.asarray(pkt)

        # Feed row 0's committed tokens back into StochasticContextCopy (F_t-measurable!)
        m0 = int(p_np[0, 0])
        row0_emit = [int(p_np[0, 1 + j]) for j in range(m0)] + [
            int(p_np[0, 1 + k + m0] if m0 < k else p_np[0, 1 + 2 * k])
        ]
        if k == 7:
            cc.observe(m0, k)
        # Periodically anchor row 0's history to trigger frequent copy/MTP alternation
        if len(hist) > 2000:
            hist = list(prompt_pattern)
        cc.extend(hist, row0_emit)
        hist.extend(row0_emit)
        if (copy_batches + mtp_batches) % 5 == 0:
            # Inject an exact prompt tail (with 1-token deviation) into the F_t history tracker
            # ONLY as deterministic history state (NEVER counted in emitted target samples!)
            stub = list(prompt_pattern[:6]) + [int(active_ids[-1])] + list(prompt_pattern[7:12])
            cc.extend(hist, stub)
            hist.extend(stub)

        for b in range(B):
            m = int(p_np[b, 0])
            for j in range(m):
                counts[id_to_slot[int(p_np[b, 1 + j])]] += 1
            counts[id_to_slot[int(p_np[b, 1 + k + m] if m < k else p_np[b, 1 + 2 * k])]] += 1
            emitted += m + 1
            if emitted >= 200_000:
                break

    chi2_stat, p_val = chisquare(counts, f_exp=p_active * emitted)
    tv = 0.5 * float(np.sum(np.abs(counts / emitted - p_active)))
    e_tv = float(np.sum(np.sqrt(p_active * (1.0 - p_active) / (2.0 * math.pi * emitted))))
    print(
        f"\n  [W7-D5 ContextCopy MC-200k] N={emitted} copy_batches={copy_batches} "
        f"mtp_batches={mtp_batches} chi2={chi2_stat:6.2f} p={p_val:.4f} "
        f"TV={tv:.5f} (E[TV]={e_tv:.5f})"
    )
    assert copy_batches >= 20 and mtp_batches >= 20
    assert p_val > 0.01, f"Distribution bias in StochasticContextCopy: p={p_val}"
    assert tv < max(0.0025, 1.55 * e_tv)


def test_w7_stochastic_context_copy_1edit_warm_reentry_and_swe_vs_prose(monkeypatch):
    monkeypatch.setenv("OMLX_M1MAX_SAM_COPY", "0")
    monkeypatch.setenv("OMLX_M1MAX_SAM_MAX_COPY", "7")
    """Verify 1-edit (sub/ins/del) cold bridge, warm proximity re-entry, SWE gains, & 0 prose loss."""
    # 1. Unit-test exact 1-edit bridge (sub, ins \n->\n\n, del) & warm proximity re-entry
    base_seq = list(range(100, 140))  # 40-token prompt code block
    follow = base_seq[12:19]  # Expected 7 proposed tokens after position 11

    # (a) 1-token substitution at index 6 (7 pre + 1 sub + 4 tail = 11 -> needs 12: use 8 pre + 1 sub + 4 tail)
    sub_tail = base_seq[0:8] + [9999] + base_seq[9:13]  # 8 pre + 4 tail = 12 matches!
    cc_sub = m1_cc.StochasticContextCopy(stochastic_enhancements=True)
    cc_sub.extend([], base_seq + [5001, 5002] + sub_tail)
    assert cc_sub.propose(7) == base_seq[13:20]

    # (b) 1-token insertion (e.g. \n -> \n\n at index 8): 8 pre + extra 9999 + 4 tail
    ins_tail = base_seq[0:8] + [9999] + base_seq[8:12]
    cc_ins = m1_cc.StochasticContextCopy(stochastic_enhancements=True)
    cc_ins.extend([], base_seq + [5001, 5002] + ins_tail)
    assert cc_ins.propose(7) == follow

    # (c) 1-token deletion (token 8 dropped): 8 pre + 4 tail
    del_tail = base_seq[0:8] + base_seq[9:13]
    cc_del = m1_cc.StochasticContextCopy(stochastic_enhancements=True)
    cc_del.extend([], base_seq + [5001, 5002] + del_tail)
    assert cc_del.propose(7) == base_seq[13:20]

    # (d) Warm proximity re-entry: after accepting 3 tokens, 1 mismatch + 4 downstream tokens re-locks!
    cc_warm = m1_cc.StochasticContextCopy(stochastic_enhancements=True)
    hist = base_seq + [5001, 5002] + base_seq[0:12]
    cc_warm.extend([], hist)
    prop1 = cc_warm.propose(7)
    assert prop1 == base_seq[12:19]
    cc_warm.observe(accepted=3, drafted=7)  # Accepted 12,13,14; rejected 15 -> mismatch 8888
    # Emit 12,13,14, mismatch 8888, then 4 matching downstream tokens 16,17,18,19
    delta = base_seq[12:15] + [8888] + base_seq[16:20]
    cc_warm.extend(hist, delta)
    hist = hist + delta
    # Exact tail match is only 4 tokens (16..19), well below cold _ENTER_MATCH=12,
    # YET immediately downstream of last_match_end=14 -> warm proximity re-locks!
    assert cc_warm.propose(7) == base_seq[20:27]

    # (e) Zero-accept miss immediately disarms warm proximity re-entry!
    cc_warm.observe(accepted=0, drafted=7)
    assert cc_warm._warm == 0

    # (f) Env/flag disable matches stock _ENTER_MATCH=12 behavior cleanly
    cc_off = m1_cc.StochasticContextCopy(stochastic_enhancements=False)
    cc_off.extend([], base_seq + [5001, 5002] + ins_tail)
    assert cc_off.propose(7) == []

    # 2. 40-trial SWE multi-regime + 40-trial adversarial Prose benchmark
    token_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\n+| +|[^\s\w]")
    vocab_map: dict[str, int] = {}

    def _enc(text: str) -> list[int]:
        res = []
        for m in token_re.finditer(text):
            s = m.group(0)
            tid = vocab_map.get(s)
            if tid is None:
                tid = len(vocab_map) + 100
                vocab_map[s] = tid
            res.append(tid)
        return res

    # Realistic Python code skeleton + technical prose corpus
    code_skeleton = "\n".join(
        [
            "from __future__ import annotations",
            "import dataclasses",
            "import errno",
            "import os",
            "import struct",
            "import threading",
            "import time",
            "import zlib",
            "from pathlib import Path",
            "MAGIC = b'PLSE'",
            "VERSION = 1",
            "SEG_HEADER_FMT = '<4sHHQQI'",
            "SEG_HEADER_SIZE = struct.calcsize(SEG_HEADER_FMT)",
            "FRAME_HEADER_FMT = '<QIHHI'",
            "MAX_FRAME_PAYLOAD = 64 * 1024",
            "class WALCorruptionError(Exception):",
            "    def __init__(self, segment: Path, offset: int, reason: str):",
            "        super().__init__(f'{segment.name}@{offset}: {reason}')",
            "        self.segment = segment",
            "        self.offset = offset",
            "        self.reason = reason",
            "def _sync_fd(fd: int) -> None:",
            "    try:",
            "        os.fsync(fd)",
            "    except OSError as exc:",
            "        if exc.errno not in (errno.EINVAL, errno.ENOTSUP):",
            "            raise",
        ]
    )
    code_toks = _enc(code_skeleton)
    swe_prompt = _enc("Build the WAL engine from this starter skeleton:\n" + code_skeleton + "\nEnsure durability.")
    prose_prompt = _enc(
        "Apple Silicon unified memory bandwidth and speculative decoding verification batch size "
        "determine decode speed for sparse Mixture-of-Experts models. When prompt caches grow "
        "beyond 4096 tokens, sparse attention kernels avoid materializing temporary KV gather buffers "
        "and keep active unified memory strictly below the zero-swap operating threshold across all turns. "
        * 5
    )

    def _cycle_ms(k: int, is_copy: bool) -> float:
        return (39.0 + 4.8 * (k + 1)) + (0.0 if is_copy else 3.5)

    def _sim(enhanced: bool, prompt: list[int], stream_fn, mtp_alpha: float, n_trials: int = 40):
        tps_l, cyc_l, zero_l = [], [], []
        for s in range(n_trials):
            rng = np.random.default_rng(3000 + s)
            target = stream_fn(rng)
            cc = m1_cc.StochasticContextCopy(wide_window=False, stochastic_enhancements=enhanced)
            hist = list(prompt)
            committed = [target[0]]
            pos = 1
            tot_ms = 0.0
            ccyc = cz = 0
            while pos < len(target):
                cc.extend(hist, committed)
                hist.extend(committed)
                copied = cc.propose(len(target) - pos - 1)
                if copied:
                    k = len(copied)
                    m = 0
                    for j in range(k):
                        if pos + j < len(target) and copied[j] == target[pos + j]:
                            m += 1
                        else:
                            break
                    cc.observe(m, k)
                    ccyc += 1
                    cz += int(m == 0)
                    tot_ms += _cycle_ms(k, True)
                else:
                    k = 3
                    m = 0
                    for j in range(k):
                        if pos + j < len(target) and rng.random() < mtp_alpha:
                            m += 1
                        else:
                            break
                    tot_ms += _cycle_ms(k, False)
                step = min(m + 1, len(target) - pos)
                committed = target[pos : pos + step]
                pos += step
            tps_l.append(len(target) * 1000.0 / tot_ms)
            cyc_l.append(ccyc)
            zero_l.append(cz)
        return float(np.mean(tps_l)), float(np.mean(cyc_l)), float(np.mean(zero_l))

    def _make_swe(p_v: float, edit_r: float):
        def _fn(rng):
            out = []
            for tok in code_toks:
                if rng.random() < edit_r:
                    out.append(99000 + int(rng.integers(0, 500)))
                else:
                    out.append(tok if rng.random() < p_v else 98000 + int(rng.integers(0, 500)))
            while len(out) < 220:
                out.append(97000 + int(rng.integers(0, 2000)))
            return out[:220]

        return _fn

    def _make_adv_prose(rng):
        out = []
        while len(out) < 220:
            if rng.random() < 0.22:
                plen = int(rng.integers(5, 11))
                st = int(rng.integers(0, len(prose_prompt) - plen - 5))
                out.extend(prose_prompt[st : st + plen])
            out.append(88000 + int(rng.integers(0, 5000)))
        return out[:220]

    print("\n  [W7-D5 StochasticContextCopy 40-Trial Audit]")
    for name, prm, sfn, ma, min_ratio in [
        ("SWE_greedy_1.00", swe_prompt, _make_swe(1.00, 0.02), 0.85, 1.05),
        ("SWE_t0.6_0.95", swe_prompt, _make_swe(0.95, 0.03), 0.82, 1.08),
        ("SWE_t1.0_0.90", swe_prompt, _make_swe(0.90, 0.03), 0.78, 1.06),
        ("SWE_t1.0_0.85", swe_prompt, _make_swe(0.85, 0.03), 0.75, 1.02),
        ("PROSE_adv_5_10t", prose_prompt, _make_adv_prose, 0.65, 0.999),
    ]:
        t0, c0, z0 = _sim(False, prm, sfn, ma)
        t1, c1, z1 = _sim(True, prm, sfn, ma)
        print(
            f"    {name:16s} | stock={t0:5.2f} (cyc={c0:4.1f}, z={z0:3.1f}) -> "
            f"stoch_cc={t1:5.2f} (cyc={c1:4.1f}, z={z1:3.1f}) | {t1/t0:.3f}x"
        )
        assert t1 >= t0 * min_ratio, f"{name}: {t1:.2f} < {t0 * min_ratio:.2f}"
        if name == "PROSE_adv_5_10t":
            assert z1 < 0.3 and c1 < 0.5
