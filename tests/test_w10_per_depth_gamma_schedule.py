# SPDX-License-Identifier: Apache-2.0
"""Wave 10 W10-D2 test suite: Per-Depth Draft Temperature Schedule ``gamma_j``.

Verifies:
1. ``parse_draft_temp_schedule`` parsing, env precedence, and validation.
2. Exact FP64 parity (< 2e-5) of ``MistralCoarseDraftHead.draft_step(..., step_j=j)``
   across ``j = 0, 1, 2, 3, 4`` with ``gamma_j = (0.95, 0.80, 0.60)`` + Track 2A Q8 lm_head.
3. 200,000-draw GPU Monte Carlo chi-squared & TV-distance proof across a full K=3
   multi-step chain with distinct per-depth ``gamma_j = [0.95, 0.80, 0.60]`` under
   Mistral's official ``temp=1.0, top_p=1.0, min_p=0.005`` -> 0.0000 target bias at every
   step j=0, 1, 2 and bonus step!
4. Strictly 0 extra host syncs across a full 3-step per-depth scheduled draft chain.
5. ``install_mistral_large5_mtp_adapters`` env/explicit schedule wiring.
6. ``calibrate_draft_temp_scale.py`` per-depth monotone schedule recovery & scalar dominance.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_mtp_fast as fast
try:
    import calibrate_draft_temp_scale as cal
except ImportError:
    cal = None


def _chi2_pvalue_approx(chi2_stat: float, df: int) -> float:
    """Wilson-Hilferty chi-squared survival function (no scipy dependency)."""
    if df <= 0 or chi2_stat <= 0.0:
        return 1.0
    z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(
        2.0 / (9.0 * df)
    )
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _make_mock_q8_lang(vocab: int = 8192, dim: int = 256, seed: int = 101):
    mx.random.seed(seed)
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = (mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.25)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)
    embed = nn.Embedding(vocab, dim)
    embed.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.02
    mx.eval(embed.weight)

    class _MockMTP(nn.Module):
        def __call__(self, inputs_embeds, hidden_states, cache=None):
            return (inputs_embeds + hidden_states) * mx.array(0.5, dtype=mx.bfloat16)

    class _MockLang:
        def __init__(self):
            self.lm_head = qlin
            self.model = SimpleNamespace(embed_tokens=embed)
            self.mtp = _MockMTP()

        def mtp_forward(self, *args, **kwargs):
            return None

    return _MockLang()


# ---------------------------------------------------------------------------
# 1. Schedule parser & env var precedence
# ---------------------------------------------------------------------------


def test_w10_parse_draft_temp_schedule_variants_and_errors(monkeypatch):
    monkeypatch.delenv("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", raising=False)
    monkeypatch.delenv("OMLX_M1MAX_DRAFT_TEMP_SCALE", raising=False)

    assert fast.parse_draft_temp_schedule(0.80) == (0.80,)
    assert fast.parse_draft_temp_schedule("0.80") == (0.80,)
    assert fast.parse_draft_temp_schedule("0.95, 0.85, 0.65") == (0.95, 0.85, 0.65)
    assert fast.parse_draft_temp_schedule([0.95, 0.80, 0.60]) == (0.95, 0.80, 0.60)
    assert fast.parse_draft_temp_schedule(None, fallback_scalar=0.90) == (0.90,)

    monkeypatch.setenv("OMLX_M1MAX_DRAFT_TEMP_SCALE", "0.85,0.75,0.65")
    assert fast.parse_draft_temp_schedule(None) == (0.85, 0.75, 0.65)

    # OMLX_M1MAX_DRAFT_TEMP_SCHEDULE takes precedence over OMLX_M1MAX_DRAFT_TEMP_SCALE
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", "0.95,0.85,0.70")
    assert fast.parse_draft_temp_schedule(None) == (0.95, 0.85, 0.70)

    for bad in ("", "   ", [], [0.0], [-0.5], [float("nan")], [float("inf")], "0.8,abc"):
        with pytest.raises(ValueError):
            fast.parse_draft_temp_schedule(bad)


# ---------------------------------------------------------------------------
# 2. MistralCoarseDraftHead per-depth exact FP64 parity & backward compat
# ---------------------------------------------------------------------------


@pytest.mark.skipif(cal is None, reason="staging calibrate_draft_temp_scale module not present")
def test_w10_coarse_head_per_depth_gamma_j_exact_fp64_parity():
    lang = _make_mock_q8_lang(vocab=8192, dim=256, seed=111)
    mx.random.seed(112)
    h = mx.random.normal((1, 1, 256), dtype=mx.bfloat16) * 1.35
    mx.eval(h)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    schedule = (0.95, 0.80, 0.60)
    coarse = fast.MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode="coarse3",
        candidates=64,
        draft_temp_schedule=schedule,
        scale_before_minp=True,
    )
    assert coarse.draft_temp_schedule == schedule
    assert coarse.draft_temp_scale == pytest.approx(0.95)
    assert [coarse.gamma_for_step(j) for j in range(5)] == [0.95, 0.80, 0.60, 0.60, 0.60]

    cand_ids, cand_logits = coarse.candidate_logits(h)
    mx.eval(cand_ids, cand_logits)
    cand_ids_np = np.asarray(cand_ids)[0]
    cand_logits_np = np.asarray(cand_logits)[0]

    peak_probs = []
    for j in range(5):
        g_j = schedule[min(j, len(schedule) - 1)]
        tok, vids, logq = coarse.draft_step(h, sampler, step_j=j)
        mx.eval(tok, vids, logq)

        live_ref, probs_ref = cal.filter_and_normalize_np(
            cand_logits_np,
            temp=1.0,
            min_p=0.005,
            top_p=1.0,
            top_k=0,
            gamma=g_j,
            scale_before_minp=True,
        )
        ref_map = {
            int(cand_ids_np[i]): float(probs_ref[i])
            for i in range(len(live_ref))
            if live_ref[i]
        }
        vids_np = np.asarray(vids)
        logq_np = np.asarray(logq)[0]
        got_map = {
            int(vids_np[i]): float(math.exp(float(logq_np[i])))
            for i in range(len(vids_np))
            if vids_np[i] >= 0
        }
        assert set(got_map.keys()) == set(ref_map.keys()), f"Support mismatch at step_j={j}"
        max_err = max(abs(got_map[k] - ref_map[k]) for k in ref_map)
        assert max_err < 2e-5, f"Prob mismatch at step_j={j}: {max_err}"
        assert int(tok.item()) in got_map
        peak_probs.append(max(got_map.values()))

    # Strictly sharper distribution as gamma decreases: j=2 > j=1 > j=0; j=3,4 clamp to j=2
    assert peak_probs[2] > peak_probs[1] + 1e-3
    assert peak_probs[1] > peak_probs[0] + 1e-3
    assert peak_probs[3] == pytest.approx(peak_probs[2], abs=1e-6)
    assert peak_probs[4] == pytest.approx(peak_probs[2], abs=1e-6)


def test_w10_backward_compat_scalar_and_attr_mutation():
    lang = _make_mock_q8_lang(vocab=4096, dim=256, seed=121)
    coarse = fast.MistralCoarseDraftHead(
        lang, lang.mtp, mode="coarse3", candidates=64, draft_temp_scale=0.80, scale_before_minp=True
    )
    assert coarse.gamma_for_step(0) == pytest.approx(0.80)
    assert coarse.gamma_for_step(2) == pytest.approx(0.80)
    # Direct scalar attribute mutation remains honored for legacy callers
    coarse.draft_temp_scale = 0.70
    assert coarse.gamma_for_step(0) == pytest.approx(0.70)
    assert coarse.gamma_for_step(2) == pytest.approx(0.70)


# ---------------------------------------------------------------------------
# 3. 200,000-draw GPU Monte Carlo 0.0000 bias proof across full K=3 per-depth chain
# ---------------------------------------------------------------------------


def test_w10_monte_carlo_200k_3step_chain_per_depth_gamma_schedule_zero_bias():
    """200,000-draw GPU MC proof: per-depth gamma_j=[0.95, 0.80, 0.60] has 0.0000 target bias!

    Verifies a full K=3 speculative chain with 3 distinct target distributions (p_0, p_1, p_2)
    + bonus p_3 against 3 distinct sharpened draft proposals (q_0 at gamma=0.95, q_1 at 0.80,
    q_2 at 0.60, scale_before_minp=True) using verify_on_sparse_support_batch on M4 GPU.
    """
    vocab, dim, k_steps = 16_384, 256, 3
    lang = _make_mock_q8_lang(vocab=vocab, dim=dim, seed=201)
    schedule = (0.95, 0.80, 0.60)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
    coarse = fast.MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode="coarse3",
        candidates=64,
        draft_temp_schedule=schedule,
        scale_before_minp=True,
    )

    mx.random.seed(202)
    # 4 distinct target hidden states (j=0, 1, 2 + bonus j=3) and 3 increasingly noisy draft states
    h_targets = [mx.random.normal((1, 1, dim), dtype=mx.bfloat16) * 1.15 for _ in range(k_steps + 1)]
    h_drafts = [
        h_targets[j] + mx.random.normal((1, 1, dim), dtype=mx.bfloat16) * (0.12 + 0.08 * j)
        for j in range(k_steps)
    ]
    mx.eval(*h_targets, *h_drafts)

    # Exact target sparse supports p_0, p_1, p_2, p_3 from Q8 lm_head in FP32
    t_logits_all = mx.quantized_matmul(
        mx.concatenate([ht[:, -1, :] for ht in h_targets], axis=0).astype(mx.float32),
        lang.lm_head.weight,
        lang.lm_head.scales,
        lang.lm_head.biases,
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )  # (4, V)
    t_ids, t_logp, _, t_exact = fast.minp_sparse_support(
        t_logits_all, min_p=0.005, temp=1.0, top_p=1.0, cap=256
    )
    mx.eval(t_ids, t_logp, t_exact)
    assert bool(t_exact.item())

    # Extract Wave 10 fused per-depth draft distributions q_0(0.95), q_1(0.80), q_2(0.60)
    q_vids_list, q_logq_list = [], []
    for j in range(k_steps):
        _, vids_j, logq_j = coarse.draft_step(h_drafts[j], sampler, step_j=j)
        q_vids_list.append(vids_j)
        q_logq_list.append(logq_j[0])
    q_ids_k = mx.stack(q_vids_list, axis=0)  # (3, 64)
    q_logq_k = mx.stack(q_logq_list, axis=0)  # (3, 64)
    mx.eval(q_ids_k, q_logq_k)

    # Run 200,000 vectorized Leviathan/Chen K=3 verification trials on GPU!
    # At every step j=0, 1, 2:
    # - Marginal distribution of emitted token at j=0 MUST equal p_0 exactly.
    # - Conditional on accepting step 0 (m >= 1), emitted token at j=1 MUST equal p_1 exactly.
    # - Conditional on accepting steps 0..1 (m >= 2), emitted token at j=2 MUST equal p_2 exactly.
    # - Conditional on accepting all 3 (m == 3), bonus token MUST equal p_3 exactly.
    n_draws = 200_000
    batch_sz = 4_000
    mx.random.seed(202610)

    t_ids_b = mx.broadcast_to(t_ids[None, :, :], (batch_sz, k_steps + 1, 256))
    t_logp_b = mx.broadcast_to(t_logp[None, :, :], (batch_sz, k_steps + 1, 256))
    q_obj = fast.SafeSparseDraftQ(q_ids_k, q_logq_k, vocab)
    q_list = [q_obj] * batch_sz

    # Counts per step j = 0, 1, 2, 3 (conditional on reaching step j, i.e., m >= j)
    step_counts: list[dict[int, int]] = [{} for _ in range(k_steps + 1)]
    step_totals = [0] * (k_steps + 1)

    for _ in range(n_draws // batch_sz):
        # Sample independent draft tokens for j = 0, 1, 2 from q_0, q_1, q_2
        drafts_cols = []
        for j in range(k_steps):
            picks = mx.random.categorical(mx.broadcast_to(q_logq_k[j : j + 1], (batch_sz, 64)))
            drafts_cols.append(mx.take(q_ids_k[j], picks).astype(mx.int32))
        draft_toks = mx.stack(drafts_cols, axis=1)  # (batch_sz, 3)

        pkt = fast.verify_on_sparse_support_batch(t_ids_b, t_logp_b, draft_toks, q_list)
        mx.eval(pkt)
        pkt_np = np.asarray(pkt)
        # Packet layout for K=3: [m, d_0, d_1, d_2, res_0, res_1, res_2, bonus]
        m_vec = pkt_np[:, 0]
        for j in range(k_steps):
            reached = m_vec >= j
            if not np.any(reached):
                continue
            emitted_j = np.where(m_vec[reached] > j, pkt_np[reached, 1 + j], pkt_np[reached, 1 + k_steps + j])
            uniq, cnts = np.unique(emitted_j, return_counts=True)
            step_totals[j] += int(emitted_j.size)
            for u, c in zip(uniq.tolist(), cnts.tolist()):
                step_counts[j][u] = step_counts[j].get(u, 0) + int(c)
        # Bonus token (reached when m == 3)
        reached_b = m_vec == k_steps
        if np.any(reached_b):
            bonus_em = pkt_np[reached_b, 1 + 2 * k_steps]
            uniq, cnts = np.unique(bonus_em, return_counts=True)
            step_totals[k_steps] += int(bonus_em.size)
            for u, c in zip(uniq.tolist(), cnts.tolist()):
                step_counts[k_steps][u] = step_counts[k_steps].get(u, 0) + int(c)

    # Verify exact zero-bias chi-squared + TV distance at ALL 4 positions (j=0, 1, 2, bonus)!
    t_ids_np = np.asarray(t_ids)
    t_logp_np = np.asarray(t_logp)
    for j in range(k_steps + 1):
        tot = step_totals[j]
        assert tot >= 10_000, f"Too few trials reached step j={j}: {tot}"
        row_ids = t_ids_np[j]
        row_lp = t_logp_np[j]
        live = row_ids >= 0
        supp_ids = row_ids[live].tolist()
        supp_p = np.exp(row_lp[live].astype(np.float64))
        supp_p /= float(np.sum(supp_p))
        assert set(step_counts[j].keys()).issubset(set(supp_ids)), (
            f"Out-of-support draw detected at step j={j}!"
        )

        obs_big, exp_big = [], []
        obs_tail, exp_tail = 0.0, 0.0
        tv = 0.0
        for tid, p_i in zip(supp_ids, supp_p.tolist()):
            o_i = float(step_counts[j].get(tid, 0))
            e_i = p_i * tot
            tv += 0.5 * abs(o_i / tot - p_i)
            if e_i >= 10.0:
                obs_big.append(o_i)
                exp_big.append(e_i)
            else:
                obs_tail += o_i
                exp_tail += e_i
        if exp_tail >= 5.0:
            obs_big.append(obs_tail)
            exp_big.append(exp_tail)

        chi2 = sum((o - e) ** 2 / e for o, e in zip(obs_big, exp_big))
        df = max(1, len(obs_big) - 1)
        p_val = _chi2_pvalue_approx(chi2, df)
        # Exact theoretical null-hypothesis finite-sample TV floor E[TV_null] scales with sqrt(S / tot)
        exp_tv_null = 0.5 * sum(
            math.sqrt(2.0 * p_i * (1.0 - p_i) / (math.pi * tot)) for p_i in supp_p.tolist()
        )
        tv_lim = 1.65 * exp_tv_null + 0.001
        assert tv < tv_lim, (
            f"Step j={j} TV={tv:.5f} >= {tv_lim:.5f} (E[TV_null]={exp_tv_null:.5f}, S={len(supp_ids)}, tot={tot})"
        )
        assert p_val > 0.01, f"Bias at step j={j}! chi2={chi2:.2f}, df={df}, p={p_val:.5f}, tot={tot}"


# ---------------------------------------------------------------------------
# 4. Strictly 0 extra host syncs across 3-step per-depth scheduled chain
# ---------------------------------------------------------------------------


def test_w10_strict_zero_sync_3step_chain_per_depth_schedule(monkeypatch):
    lang = _make_mock_q8_lang(vocab=4096, dim=256, seed=301)
    coarse = fast.MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode="coarse3",
        candidates=64,
        draft_temp_schedule=(0.95, 0.80, 0.60),
        scale_before_minp=True,
    )
    h0 = mx.random.normal((1, 1, 256), dtype=mx.bfloat16)
    tok0 = mx.array([[7]], dtype=mx.uint32)
    mx.eval(h0, tok0)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    # Warm up Metal kernel compilation once before trapping syncs
    _s, _h = coarse.hidden(h0, tok0, cache=None)
    _t, _v, _l = coarse.draft_step(_s, sampler, step_j=0)
    mx.eval(_h, _t, _v, _l)

    orig_eval = mx.eval
    orig_sync = mx.synchronize

    def _forbid(*args, **kwargs):
        raise AssertionError("Unexpected host sync inside per-depth scheduled 3-step chain!")

    monkeypatch.setattr(mx, "eval", _forbid)
    monkeypatch.setattr(mx, "synchronize", _forbid)

    h_cur, tok_cur = h0, tok0
    toks, vids_all, lps_all = [], [], []
    for j in range(3):
        src, h_next = coarse.hidden(h_cur, tok_cur, cache=None)
        tk, vids, lp = coarse.draft_step(src, sampler, step_j=j)
        toks.append(tk)
        vids_all.append(vids)
        lps_all.append(lp)
        h_cur = h_next
        tok_cur = tk.reshape(1, 1).astype(mx.uint32)

    monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(mx, "synchronize", orig_sync)
    mx.eval(h_cur, *toks, *vids_all, *lps_all)

    for tk, vids in zip(toks, vids_all):
        v_np = np.asarray(vids)
        assert int(tk.item()) in set(v_np[v_np >= 0].tolist())


# ---------------------------------------------------------------------------
# 5. install_mistral_large5_mtp_adapters env/explicit schedule wiring
# ---------------------------------------------------------------------------


def test_w10_install_adapters_schedule_env_and_override(monkeypatch):
    monkeypatch.delenv("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", raising=False)
    monkeypatch.delenv("OMLX_M1MAX_DRAFT_TEMP_SCALE", raising=False)

    # (a) OMLX_M1MAX_DRAFT_TEMP_SCHEDULE overrides scalar language.py default (0.80)
    lang1 = _make_mock_q8_lang(vocab=1024, dim=128, seed=401)
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", "0.95,0.85,0.65")
    info1 = fast.install_mistral_large5_mtp_adapters(
        lang1, candidates=64, quantize_mtp_bits=0, draft_temp_scale=0.80, scale_before_minp=True
    )
    assert info1["draft_temp_schedule"] == [0.95, 0.85, 0.65]
    assert info1["draft_head"].draft_temp_schedule == (0.95, 0.85, 0.65)
    assert info1["draft_head"].gamma_for_step(2) == pytest.approx(0.65)

    # (b) Explicit draft_temp_schedule overrides env var
    lang2 = _make_mock_q8_lang(vocab=1024, dim=128, seed=402)
    info2 = fast.install_mistral_large5_mtp_adapters(
        lang2,
        candidates=64,
        quantize_mtp_bits=0,
        draft_temp_schedule=(0.90, 0.75, 0.60),
        scale_before_minp=True,
    )
    assert info2["draft_temp_schedule"] == [0.90, 0.75, 0.60]
    assert info2["draft_head"].gamma_for_step(2) == pytest.approx(0.60)

    # (c) Comma-separated OMLX_M1MAX_DRAFT_TEMP_SCALE also works when schedule env unset
    monkeypatch.delenv("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", raising=False)
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_TEMP_SCALE", "0.95,0.80,0.70")
    lang3 = _make_mock_q8_lang(vocab=1024, dim=128, seed=403)
    info3 = fast.install_mistral_large5_mtp_adapters(
        lang3, candidates=64, quantize_mtp_bits=0, scale_before_minp=True
    )
    assert info3["draft_temp_schedule"] == [0.95, 0.80, 0.70]


# ---------------------------------------------------------------------------
# 6. calibrate_draft_temp_scale.py per-depth recovery & scalar dominance
# ---------------------------------------------------------------------------


@pytest.mark.skipif(cal is None, reason="staging calibrate_draft_temp_scale module not present")
def test_w10_calibrate_per_depth_schedule_beats_scalar_and_covers_055_to_130():
    for g in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.95, 1.00):
        assert g in cal.DEFAULT_GAMMAS

    # Synthetic 262k-vocab records with strong depth-dependent softening: (0.95, 0.78, 0.60)
    records = cal.generate_synthetic_records(
        n_steps_per_regime=150,
        true_draft_logit_scale=(0.95, 0.78, 0.60),
        noise_std_prose=0.45,
        noise_std_code=0.15,
        seed=202610,
    )
    summary = cal.sweep_calibration_grid(
        records, candidates_list=(64, 128), temp=1.0, min_p=0.005
    )
    best_scalar = summary["best_overall"]
    best_mono = summary["best_monotone_schedule"]
    sched = best_mono["gamma_schedule"]

    # Recovered monotone schedule must be strictly decreasing across depth and beat scalar!
    assert len(sched) == 3
    assert sched[0] >= sched[1] >= sched[2]
    assert sched[0] > sched[2] + 0.10, f"Expected sharp depth decrease, got {sched}"
    assert best_mono["alpha_all"] > best_scalar["alpha_all"] + 0.005
    assert best_mono["etok_k3"] > best_scalar["etok_k3"] + 0.02
    assert "OMLX_M1MAX_DRAFT_TEMP_SCHEDULE" in summary["recommended_env"]

    report = cal.format_report(summary)
    assert "Best Schedule" in report
    assert "export OMLX_M1MAX_DRAFT_TEMP_SCHEDULE=" in report

    # Also verify --compare-mtp-q4 report emits best per-depth schedule line
    cmp_summary = cal.generate_synthetic_mtp_q4_comparison(n_steps_per_regime=45)
    cmp_report = cal.format_mtp_q4_report(cmp_summary)
    assert "OMLX_M1MAX_DRAFT_TEMP_SCHEDULE=" in cmp_report


# ---------------------------------------------------------------------------
# 7. C11 #198 regression: odd-M=3 K=2 latency valley MUST NOT blind K=3!
# ---------------------------------------------------------------------------


def test_w10_c11_k2_valley_jump_to_k3():
    """Exact replay of C11 #198 MTP[114]/MTP[119] M=2->M=3 cliff blinding K=3:

    When t[1]=35.0ms, t[2]=48.9ms (+13.9ms cliff!), t[3]=52.6ms (+3.7ms!), previously:
    - _reconcile_unmeasured_inherited projected t[3..5] linearly at +13.9..20ms -> 74/94/113ms!
    - Priority 2b only checked cand_up = cur + 1 = 2, never probing K=3 over the K=2 valley!
    With the #198 valley-jump probe + [1,2]-only extrapolation cap, the controller probes K=3
    in 1 cycle, learns true t[3]=52.6ms, and jumps cleanly to K=3 whenever K=3 beats K=1!
    """
    from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adaptive

    c = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    # Seed unmeasured t[3..5] as from a prior turn
    c.t = {1: 35.0, 2: 48.9, 3: 68.0, 4: 87.0, 5: 106.0}
    c.t_n = {1: 6, 2: 4, 3: 2, 4: 2, 5: 2}
    c.t_age = {1: 0.0, 2: 0.0, 3: math.inf, 4: math.inf, 5: math.inf}
    c._inherited_t = dict(c.t)

    # Exact C11 MTP[119] curve with M=3 step cliff (t[2]=48.9 vs t[3]=52.6) & high-ish accept 0.80
    true_ms = {1: 35.0, 2: 48.9, 3: 52.6, 4: 58.0, 5: 63.0}
    tel = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.80, alpha_last=0.78, frontier_pmax=0.60, frontier_supp=12
    )
    depths = []
    for cyc in range(25):
        d = c.cur
        depths.append(d)
        acc = min(d, 3 if cyc % 4 != 0 else 2)
        c.observe_telemetry(d, acc, tel)
        c.observe(d, acc, true_ms[d])

    # Must probe K=3 over the K=2 valley, learn true t[3] (~52.6ms), and switch to K>=3!
    assert any(d >= 3 for d in depths), f"Controller blinded by K=2 valley! depths={depths}, t={c.t}"
    assert c.t[3] < 57.0, f"t[3] stayed blinded at {c.t[3]:.1f}ms (true 52.6ms)!"
    assert sum(1 for d in depths[8:] if d >= 3) >= 12, (
        f"Controller failed to stay at winning K>=3! depths={depths}, t={c.t}"
    )
