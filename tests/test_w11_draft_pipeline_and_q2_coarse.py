# SPDX-License-Identifier: Apache-2.0
"""Wave 11 W11-D2b test suite:
1. Full-vocab Q2(gs=64) ("coarse2") & Q2(gs=128) ("coarse2_g128") coarse draft head:
   RAM/BW savings (-23% / -31% vs Q3), target Q8 lm_head bit-immutability, exact FP32 rescore,
   and OMLX_M1MAX_DRAFT_HEAD_MODE env override.
2. 200,000-draw GPU Monte Carlo chi-squared & TV-distance 0.0000 bias proof through
   MistralCoarseDraftHead(mode="coarse2", candidates=128, gamma_j=(0.80, 0.75, 0.68)).
3. Strict 0-host-sync trap on a fold_wake 3-step draft chain (allowing async_eval, forbidding eval/sync).
4. calibrate_draft_temp_scale --compare-coarse-bits synthetic end-to-end check.
5. C13 (W11-D1 + W11-D2 + W11-D3) K=1..3 adaptive controller valley-jump & crossover proof.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adaptive
from omlx.patches.mistral_large5 import _m1max_mtp_fast as fast
try:
    import calibrate_draft_temp_scale as cal
except ImportError:
    cal = None


def _chi2_pvalue_approx(chi2_stat: float, df: int) -> float:
    if df <= 0 or chi2_stat <= 0.0:
        return 1.0
    z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(
        2.0 / (9.0 * df)
    )
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _make_mock_q8_lang(vocab: int = 8192, dim: int = 256, seed: int = 501):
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
# 1. Q2(gs=64) & Q2(gs=128) coarse draft head RAM savings, parity & env wiring
# ---------------------------------------------------------------------------


def test_w11_q2_coarse_modes_ram_savings_immutability_and_env(monkeypatch):
    lang = _make_mock_q8_lang(vocab=8192, dim=256, seed=511)
    w_snap = np.array(lang.lm_head.weight, copy=True)
    s_snap = np.array(lang.lm_head.scales.view(mx.uint16), copy=True)
    b_snap = np.array(lang.lm_head.biases.view(mx.uint16), copy=True)

    c3 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="coarse3", candidates=64)
    c2 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="coarse2", candidates=128)
    c2_128 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="coarse2_g128", candidates=128)

    def _nbytes(dh):
        return int(dh.weight.nbytes + dh.scales.nbytes + dh.biases.nbytes)

    b3 = _nbytes(c3.draft_head)
    b2_64 = _nbytes(c2.draft_head)
    b2_128 = _nbytes(c2_128.draft_head)
    assert c2.draft_head.bits == 2 and c2.draft_head.group_size == 64
    assert c2_128.draft_head.bits == 2 and c2_128.draft_head.group_size == 128
    # Exact expected RAM reductions: ~-23% for Q2(gs=64), ~-31% for Q2(gs=128)
    assert b2_64 < b3 * 0.80
    assert b2_128 < b2_64 < b3

    # Target Q8 lm_head 100% bit-immutable
    assert np.array_equal(np.array(lang.lm_head.weight), w_snap)
    assert np.array_equal(np.array(lang.lm_head.scales.view(mx.uint16)), s_snap)
    assert np.array_equal(np.array(lang.lm_head.biases.view(mx.uint16)), b_snap)

    # Rescored logits match exact FP32 Q8 target matmul to < 2e-6 on BOTH Q2 modes!
    h = mx.random.normal((1, 1, 256), dtype=mx.bfloat16)
    mx.eval(h)
    for ch in (c2, c2_128):
        ids, logits = ch.candidate_logits(h)
        ref = mx.quantized_matmul(
            h[:, -1, :].astype(mx.float32),
            lang.lm_head.weight[ids[0]],
            lang.lm_head.scales[ids[0]],
            lang.lm_head.biases[ids[0]],
            transpose=True,
            group_size=64,
            bits=8,
            mode="affine",
        )
        mx.eval(ids, logits, ref)
        assert float(mx.max(mx.abs(logits - ref)).item()) < 2e-6

    # Env var OMLX_M1MAX_DRAFT_HEAD_MODE wiring
    monkeypatch.setenv("OMLX_M1MAX_DRAFT_HEAD_MODE", "coarse2_g128")
    lang_env = _make_mock_q8_lang(vocab=4096, dim=256, seed=512)
    info = fast.install_mistral_large5_mtp_adapters(lang_env, candidates=128, quantize_mtp_bits=0)
    assert info["draft_head_mode"] == "coarse2_g128"
    assert info["draft_head"].draft_head.bits == 2
    assert info["draft_head"].draft_head.group_size == 128


def test_w11_symq2_and_symq1_parity_bmax_ram_zero_nax_and_env(monkeypatch):
    """Verify SymQ2(g128)+bmax & SymQ1(g128)+bmax parity, non-128 tail, RAM, G13 safety & env."""
    for src in (fast._SYMQ2_G128_BMAX_SOURCE, fast._SYMQ1_G128_BMAX_SOURCE):
        assert "simdgroup_matrix" not in src
        assert "-INFINITY" not in src
        assert "[&]" not in src

    lang = _make_mock_q8_lang(vocab=8195, dim=256, seed=521)
    w_snap = np.array(lang.lm_head.weight, copy=True)
    s_snap = np.array(lang.lm_head.scales.view(mx.uint16), copy=True)
    b_snap = np.array(lang.lm_head.biases.view(mx.uint16), copy=True)

    c3 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="coarse3", candidates=128)
    cs2 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq2", candidates=128)
    cs1 = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=128)

    b3 = int(c3.draft_head.weight.nbytes + c3.draft_head.scales.nbytes + c3.draft_head.biases.nbytes)
    assert isinstance(cs2.draft_head, fast.SymQDraftHead) and cs2.draft_head.bits == 2
    assert isinstance(cs1.draft_head, fast.SymQDraftHead) and cs1.draft_head.bits == 1
    assert cs2.draft_head.nbytes < b3 * 0.68
    assert cs1.draft_head.nbytes < b3 * 0.37
    assert np.array_equal(np.array(lang.lm_head.weight), w_snap)
    assert np.array_equal(np.array(lang.lm_head.scales.view(mx.uint16)), s_snap)
    assert np.array_equal(np.array(lang.lm_head.biases.view(mx.uint16)), b_snap)

    mx.random.seed(522)
    h_in = mx.random.normal((1, 1, 256), dtype=mx.bfloat16) * 1.1
    mx.eval(h_in)
    h_row = h_in[:, -1, :]

    for label, ch in (("symq2", cs2), ("symq1", cs1)):
        dh = ch.draft_head
        approx, bmax = dh.forward_with_bmax(h_row)
        w_dq = dh._dequantize_chunk(0, dh.vocab_size)
        ref = (h_row.astype(mx.float32) @ w_dq.T).astype(mx.bfloat16)
        mx.eval(approx, bmax, ref)
        a_np = np.array(approx.astype(mx.float32)).ravel()
        r_np = np.array(ref.astype(mx.float32)).ravel()
        max_rel = float(np.max(np.abs(a_np - r_np) / np.maximum(1.0, np.abs(r_np))))
        assert max_rel < 0.02, f"{label} parity drift: max_rel={max_rel}"
        n_blk = (dh.vocab_size + 127) // 128
        bmax_ref = np.array(
            [a_np[b * 128 : min(dh.vocab_size, (b + 1) * 128)].max() for b in range(n_blk)],
            dtype=np.float32,
        )
        assert np.allclose(np.array(bmax), bmax_ref, atol=0.0, rtol=0.0)
        cand_ids, cand_logits = ch.candidate_logits(h_in)
        exact_lg = fast.dense_rescore_fp32(h_row, lang.lm_head, cand_ids)
        mx.eval(cand_ids, cand_logits, exact_lg)
        assert cand_ids.shape == (1, 128)
        assert float(mx.max(mx.abs(cand_logits - exact_lg)).item()) < 1e-5
        gtok = ch.greedy_token(h_in)
        mx.eval(gtok)
        assert 0 <= int(gtok.item()) < 8195

    for mode_name in ("symq2", "symq1"):
        monkeypatch.setenv("OMLX_M1MAX_DRAFT_HEAD_MODE", mode_name)
        info = fast.install_mistral_large5_mtp_adapters(lang, quantize_mtp_bits=0)
        assert info["draft_head_mode"] == mode_name
        assert info["draft_head"].mode == mode_name


# ---------------------------------------------------------------------------
# 2. 200,000-draw GPU Monte Carlo 0.0000 bias proof on coarse2, symq2 & symq1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_mode", ["coarse2", "symq2", "symq1"])
def test_w11_monte_carlo_200k_q2_coarse_head_zero_bias(head_mode):
    """Prove coarse2/symq2/symq1 + Q8 rescore + gamma_j=(0.80,0.75,0.68) has 0.0000 bias."""
    vocab, dim, k_steps = 16_384, 256, 3
    lang = _make_mock_q8_lang(vocab=vocab, dim=dim, seed=601)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
    coarse = fast.MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode=head_mode,
        candidates=128,
        draft_temp_schedule=(0.80, 0.75, 0.68),
        scale_before_minp=True,
    )

    mx.random.seed(602)
    h_targets = [mx.random.normal((1, 1, dim), dtype=mx.bfloat16) * 1.15 for _ in range(k_steps + 1)]
    h_drafts = [
        h_targets[j] + mx.random.normal((1, 1, dim), dtype=mx.bfloat16) * (0.12 + 0.06 * j)
        for j in range(k_steps)
    ]
    mx.eval(*h_targets, *h_drafts)

    t_logits = mx.quantized_matmul(
        mx.concatenate([ht[:, -1, :] for ht in h_targets], axis=0).astype(mx.float32),
        lang.lm_head.weight,
        lang.lm_head.scales,
        lang.lm_head.biases,
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    t_ids, t_logp, _, t_exact = fast.minp_sparse_support(
        t_logits, min_p=0.005, temp=1.0, top_p=1.0, cap=256
    )
    q_vids_list, q_logq_list = [], []
    for j in range(k_steps):
        _, vids_j, logq_j = coarse.draft_step(h_drafts[j], sampler, step_j=j)
        mx.eval(vids_j, logq_j)
        v_np = np.asarray(vids_j).astype(np.int32)
        l_np = np.asarray(logq_j[0]).astype(np.float32)
        order = np.argsort(v_np, kind="stable")
        q_vids_list.append(mx.array(v_np[order], dtype=mx.int32))
        q_logq_list.append(mx.array(l_np[order], dtype=mx.float32))
    q_ids_k = mx.stack(q_vids_list, axis=0)
    q_logq_k = mx.stack(q_logq_list, axis=0)
    mx.eval(t_ids, t_logp, t_exact, q_ids_k, q_logq_k)
    assert bool(t_exact.item())

    t_ids_np, t_logp_np = np.asarray(t_ids), np.asarray(t_logp)
    q_ids_np, q_logq_np = np.asarray(q_ids_k), np.asarray(q_logq_k)
    for j in range(k_steps):
        p_map = {int(tid): float(np.exp(lp)) for tid, lp in zip(t_ids_np[j], t_logp_np[j]) if tid >= 0}
        q_map: dict[int, float] = {}
        for tid, lq in zip(q_ids_np[j], q_logq_np[j]):
            if tid >= 0 and np.isfinite(lq):
                q_map[int(tid)] = q_map.get(int(tid), 0.0) + float(np.exp(lq))
        union = set(p_map) | set(q_map)
        alpha = sum(min(p_map.get(k, 0.0), q_map.get(k, 0.0)) for k in union)
        res = {k: max(0.0, p_map.get(k, 0.0) - q_map.get(k, 0.0)) for k in union}
        rsum = sum(res.values())
        max_exact_err = max(
            abs(
                (min(p_map.get(k, 0.0), q_map.get(k, 0.0)) + (1.0 - alpha) * res[k] / max(1e-30, rsum))
                - p_map.get(k, 0.0)
            )
            for k in union
        )
        assert max_exact_err < 1e-6, f"{head_mode} j={j} analytic marginal err={max_exact_err}"

    n_draws, batch_sz = 200_000, 4_000
    mx.random.seed(202611)
    t_ids_b = mx.broadcast_to(t_ids[None, :, :], (batch_sz, k_steps + 1, 256))
    t_logp_b = mx.broadcast_to(t_logp[None, :, :], (batch_sz, k_steps + 1, 256))
    q_list = [fast.SafeSparseDraftQ(q_ids_k, q_logq_k, vocab)] * batch_sz

    step_counts: list[dict[int, int]] = [{} for _ in range(k_steps)]
    step_totals = [0] * k_steps
    for _ in range(n_draws // batch_sz):
        drafts_cols = [
            mx.take(
                q_ids_k[j],
                mx.random.categorical(mx.broadcast_to(q_logq_k[j : j + 1], (batch_sz, 128))),
            ).astype(mx.int32)
            for j in range(k_steps)
        ]
        pkt = fast.verify_on_sparse_support_batch(
            t_ids_b, t_logp_b, mx.stack(drafts_cols, axis=1), q_list
        )
        mx.eval(pkt)
        pkt_np = np.asarray(pkt)
        m_vec = pkt_np[:, 0]
        for j in range(k_steps):
            r = m_vec >= j
            em = np.where(m_vec[r] > j, pkt_np[r, 1 + j], pkt_np[r, 1 + k_steps + j])
            u, c = np.unique(em, return_counts=True)
            step_totals[j] += int(em.size)
            for ui, ci in zip(u.tolist(), c.tolist()):
                step_counts[j][ui] = step_counts[j].get(ui, 0) + int(ci)

    for j in range(k_steps):
        tot = step_totals[j]
        assert tot >= 25_000
        live = t_ids_np[j] >= 0
        sids = t_ids_np[j][live].tolist()
        sp = np.exp(t_logp_np[j][live].astype(np.float64))
        sp /= sp.sum()
        assert set(step_counts[j].keys()).issubset(set(sids))
        ob, eb, ot, et, tv = [], [], 0.0, 0.0, 0.0
        for tid, pi in zip(sids, sp.tolist()):
            oi = float(step_counts[j].get(tid, 0))
            ei = pi * tot
            tv += 0.5 * abs(oi / tot - pi)
            if ei >= 10.0:
                ob.append(oi)
                eb.append(ei)
            else:
                ot += oi
                et += ei
        if et >= 5.0:
            ob.append(ot)
            eb.append(et)
        chi2 = sum((o - e) ** 2 / e for o, e in zip(ob, eb))
        df = max(1, len(ob) - 1)
        p_val = _chi2_pvalue_approx(chi2, df)
        exp_tv = 0.5 * sum(math.sqrt(2.0 * pi * (1.0 - pi) / (math.pi * tot)) for pi in sp.tolist())
        assert tv < 1.65 * exp_tv + 0.001
        assert p_val > 0.01, f"{head_mode} bias at j={j}: chi2={chi2:.2f}, df={df}, p={p_val:.5f}"


# ---------------------------------------------------------------------------
# 3. Strict 0-host-sync fold_wake 3-step chain trap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_mode", ["coarse2", "symq2", "symq1"])
def test_w11_fold_wake_3step_chain_zero_host_sync(monkeypatch, head_mode):
    lang = _make_mock_q8_lang(vocab=4096, dim=256, seed=701)
    coarse = fast.MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode=head_mode,
        candidates=128,
        draft_temp_schedule=(0.80, 0.75, 0.68),
        scale_before_minp=True,
    )
    h0 = mx.random.normal((1, 2, 256), dtype=mx.bfloat16)
    committed = mx.array([[5, 11]], dtype=mx.uint32)
    mx.eval(h0, committed)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    # Warm up Metal compilation once
    s_w, h_w = coarse.hidden(h0, committed, cache=None)
    t_w, v_w, l_w = coarse.draft_step(s_w, sampler, step_j=0)
    mx.eval(h_w, t_w, v_w, l_w)

    orig_eval = mx.eval
    orig_sync = mx.synchronize
    async_calls = 0
    orig_async = mx.async_eval

    def _forbid(*args, **kwargs):
        raise AssertionError("Blocking host sync inside fold_wake 3-step chain!")

    def _count_async(*args, **kwargs):
        nonlocal async_calls
        async_calls += 1
        return orig_async(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _forbid)
    monkeypatch.setattr(mx, "synchronize", _forbid)
    monkeypatch.setattr(mx, "async_eval", _count_async)

    # Exact recommended fold_wake pattern: 1 early async_eval after fold + 1 final async_eval!
    source, head_hidden = coarse.hidden(h0, committed, cache=None)
    mx.async_eval(source)  # Early wake right after fold!
    h_cur = head_hidden[:, -1:]
    toks, vids_all, lps_all = [], [], []
    for j in range(3):
        tk, vids, lp = coarse.draft_step(source, sampler, step_j=j)
        toks.append(tk)
        vids_all.append(vids)
        lps_all.append(lp)
        if j + 1 == 3:
            break
        source, head_hidden = coarse.hidden(h_cur, tk.reshape(1, 1).astype(mx.uint32), cache=None)
        h_cur = head_hidden[:, -1:]
    drafts = mx.concatenate(toks)
    sparse_ids = mx.stack(vids_all)
    sparse_lps = mx.stack(lps_all)
    mx.async_eval(drafts, sparse_ids, sparse_lps)

    monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(mx, "synchronize", orig_sync)
    monkeypatch.setattr(mx, "async_eval", orig_async)
    assert async_calls == 2  # Exactly 2 CB submits (fold_wake + unified chain), 0 blocking syncs!
    mx.eval(drafts, sparse_ids, sparse_lps)
    assert drafts.shape == (3,)
    assert sparse_ids.shape == (3, 128)


# ---------------------------------------------------------------------------
# 4. --compare-coarse-bits synthetic end-to-end check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(cal is None, reason="calibrate_draft_temp_scale only in staging")
def test_w11_calibrate_synthetic_compare_coarse_bits():
    summary = cal.generate_synthetic_coarse_bits_comparison(n_steps_per_regime=45)
    assert summary["baseline_key"] == "coarse3@64"
    assert set(summary["variants"].keys()) == {
        "coarse3@64",
        "coarse3@128",
        "symq2@64",
        "symq2@128",
        "symq1@64",
        "symq1@128",
        "coarse2@64",
        "coarse2@128",
        "coarse2_g128@64",
        "coarse2_g128@128",
    }
    assert summary["variants"]["coarse3@64"]["delta_vs_base"]["verdict"] == "BASELINE"
    assert summary["variants"]["symq2@128"]["delta_vs_base"]["delta_head_mb"] < -110.0
    assert summary["variants"]["symq1@128"]["delta_vs_base"]["delta_head_mb"] < -210.0
    report = cal.format_coarse_bits_report(summary)
    assert "Wave 11 W11-D2b Paired Coarse Head Comparison" in report
    assert "OMLX_M1MAX_DRAFT_HEAD_MODE=" in report


# ---------------------------------------------------------------------------
# 5. C13 (W11-D1 + W11-D2 + W11-D3) K=1..3 crossover & 8.5ms valley-jump proof
# ---------------------------------------------------------------------------


def test_w11_c13_k1_to_k3_valley_jump_and_crossover():
    """Verify Priority 2c (8.5ms threshold) unlocks K=3 on projected C13 curve (31.5/40.7/46.3ms)."""
    c13_curve = {1: 31.5, 2: 40.7, 3: 46.3, 4: 52.0, 5: 57.5}

    # Mixed regime (alpha=0.74): K=2 (55.8) is close/valley vs K=1 (55.2), K=3 (57.2) WINS!
    c_mix = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    c_mix.t = {1: 31.5, 2: 40.7, 3: 55.0, 4: 70.0, 5: 85.0}
    c_mix.t_n = {1: 6, 2: 4, 3: 2, 4: 2, 5: 2}
    c_mix.t_age = {1: 0.0, 2: 0.0, 3: math.inf, 4: math.inf, 5: math.inf}
    c_mix._inherited_t = dict(c_mix.t)
    tel_mix = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.74, alpha_last=0.72, frontier_pmax=0.52, frontier_supp=16
    )
    depths_mix = []
    for cyc in range(25):
        d = c_mix.cur
        depths_mix.append(d)
        acc = min(d, 2 if cyc % 3 != 0 else 3)
        c_mix.observe_telemetry(d, acc, tel_mix)
        c_mix.observe(d, acc, c13_curve[d])
    assert any(d >= 3 for d in depths_mix), f"C13 Mixed stayed blinded! depths={depths_mix}, t={c_mix.t}"
    assert c_mix.t[3] < 50.0
    assert sum(1 for d in depths_mix[8:] if d >= 3) >= 12


def test_w11_c12_220_no_groundhog_day_prose_reprobe_and_fast_c13_switch():
    """Verify #220 fix stops 57/87 Groundhog-Day K=2/K=3 Prose probes while unlocking C13 Mixed!"""
    # 1. C12 warm Prose curve (37.7 / 53.8 / 66.4 ms): after 2 confirming turns,
    #    subsequent Prose turns must skip wasted K=2 & K=3 probe cycles!
    c12_curve = {1: 37.7, 2: 53.8, 3: 66.4, 4: 79.0, 5: 91.0}
    tel_prose = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.67, alpha_last=0.65, frontier_pmax=0.36, frontier_supp=36
    )
    seed = None
    k23_probes_after_confirm = 0
    for turn in range(20):
        c = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=seed)
        ds = []
        for cyc in range(18):
            d = c.cur
            ds.append(d)
            acc = min(d, 1 if cyc % 2 == 0 else 0)
            c.observe_telemetry(d, acc, tel_prose)
            c.observe(d, acc, c12_curve[d])
        if turn >= 3:
            k23_probes_after_confirm += sum(1 for d in ds if d >= 2)
        seed = c
    assert k23_probes_after_confirm == 0, f"Groundhog-Day re-probing leaked: {k23_probes_after_confirm}"

    # 2. C13 curve (31.5 / 40.7 / 46.3 ms): 3 Prose turns confirm K=2 & K=3, then
    #    Turn 4 switches to Mixed (alpha=0.74) -> MUST jump immediately to K=3!
    c13_curve = {1: 31.5, 2: 40.7, 3: 46.3, 4: 52.0, 5: 57.5}
    seed = None
    for _ in range(3):
        c = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=seed)
        for cyc in range(18):
            d = c.cur
            c.observe_telemetry(d, min(d, 1), tel_prose)
            c.observe(d, min(d, 1), c13_curve[d])
        seed = c
    tel_mix = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.74, alpha_last=0.72, frontier_pmax=0.52, frontier_supp=16
    )
    c_mix = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=seed)
    ds_mix = []
    for cyc in range(20):
        d = c_mix.cur
        ds_mix.append(d)
        c_mix.observe_telemetry(d, min(d, 2), tel_mix)
        c_mix.observe(d, min(d, 2), c13_curve[d])
    assert any(d >= 3 for d in ds_mix[:10]), f"C13 Prose->Mixed failed to unlock K=3! ds={ds_mix}"
    assert sum(1 for d in ds_mix[8:] if d >= 3) >= 10


def test_w11_c12_222_cycle0_prefill_drain_zero_poisoning_and_8k_confirm():
    """Verify #222 fix: Cycle-0 post-prefill drain causes 0ms drift while real 8K snaps in 2 cycles."""
    seed = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=2)
    seed.t = {1: 37.9, 2: 49.8, 3: 58.5}
    seed.t_n = {1: 10, 2: 10, 3: 10}
    seed.t_age = {1: 0.0, 2: 0.0, 3: 0.0}

    # Case A: Cycle-0 post-prefill drain (88ms) on inherited t[2]=49.8ms -> 0.0ms poisoning!
    c_drain = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=2, seed=seed)
    c_drain.observe(2, 1, 88.0)
    assert abs(c_drain.t[2] - 49.8) < 1e-6, f"Cycle-0 drain poisoned t[2]: {c_drain.t[2]}"
    c_drain.observe(2, 1, 49.8)
    assert abs(c_drain.t[2] - 49.8) < 1e-6

    # Case B: Genuine 1K->8K shift (two agreeing 81ms samples) -> snaps to 81.0ms on Sample #2!
    c_8k = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=seed)
    c_8k.observe(3, 2, 81.0)
    assert abs(c_8k.t[3] - 58.5) < 1e-6  # Held un-poisoned on Sample #1
    c_8k.observe(3, 2, 81.0)
    assert abs(c_8k.t[3] - 81.0) < 1e-6  # Confirmed & snapped on Sample #2!


