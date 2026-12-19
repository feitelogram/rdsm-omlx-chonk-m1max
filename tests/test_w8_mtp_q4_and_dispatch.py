# SPDX-License-Identifier: Apache-2.0
"""Wave 8 W8-D4 test suite:
1. Exact 2-dispatch Metal Top-K kernel parity (BF16/FP16/FP32, non-128-multiple V, ties, NaNs, -inf)
2. Fused 1-dispatch affine Q8(gs=64)->FP32 dense rescore parity (< 2e-6 vs exact FP32 QMM)
3. Fused 1-dispatch candidate logits -> vocab-ID sampler parity (gamma, scale_before_minp, top_p, top_k, min_p)
4. Regression proof for C9 W7-D1 wiring bug (#167 #1): coarse.draft_step honors gamma=0.80 + scale_before_minp=True
5. 200,000-draw GPU Monte Carlo 0.0000 bias proof end-to-end through fused Wave 8 pipeline
6. Draft-only MTP Q8 / Q4_safe / Q4 shadows + target parameter immutability + router preservation
7. DraftQuantizedEmbedding streaming + auto-skip on native nn.Embedding + strict 0-host-sync 3-step draft chain
8. calibrate_draft_temp_scale --compare-mtp-q4 synthetic end-to-end check
"""

from __future__ import annotations

import math
import os
from pathlib import Path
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
    if df <= 0:
        return 1.0
    if chi2_stat <= 0.0:
        return 1.0
    z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(
        2.0 / (9.0 * df)
    )
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# 1. Exact 2-dispatch Metal Top-K kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("vocab,k", [(262_144, 64), (262_144, 128), (262_140, 64), (16_384, 64)])
def test_w8_metal_topk_exact_parity(dtype, vocab, k):
    rng = np.random.default_rng(100 + vocab + k)
    raw = rng.normal(0.0, 3.0, size=(1, vocab)).astype(np.float32)
    scores = mx.array(raw).astype(dtype)
    mx.eval(scores)
    scores_f32 = np.asarray(scores.astype(mx.float32))[0]

    ids = fast._fast_top_k_indices(scores, k)
    mx.eval(ids)
    assert ids.shape == (1, k)
    assert ids.dtype == mx.int32

    ids_np = np.asarray(ids)[0]
    assert len(set(ids_np.tolist())) == k
    assert int(ids_np.min()) >= 0 and int(ids_np.max()) < vocab

    got_vals = np.sort(scores_f32[ids_np])[::-1]
    ref_vals = np.sort(scores_f32)[-k:][::-1]
    assert np.array_equal(got_vals, ref_vals)


def test_w8_metal_topk_adversarial_edge_cases():
    vocab, k = 262_144, 64

    # (a) All identical ties
    zeros = mx.zeros((1, vocab), dtype=mx.bfloat16)
    ids = fast._fast_top_k_indices(zeros, k)
    mx.eval(ids)
    ids_np = np.asarray(ids)[0]
    assert len(set(ids_np.tolist())) == k
    assert int(ids_np.min()) >= 0 and int(ids_np.max()) < vocab

    # (b) All negative BF16 values (exercises ~b bit-flip with 2-pass BF16 mode)
    rng = np.random.default_rng(7)
    neg = (-np.abs(rng.normal(5.0, 2.0, size=(1, vocab))) - 0.1).astype(np.float32)
    neg_mx = mx.array(neg).astype(mx.bfloat16)
    mx.eval(neg_mx)
    neg_f32 = np.asarray(neg_mx.astype(mx.float32))[0]
    ids_neg = fast._fast_top_k_indices(neg_mx, k)
    mx.eval(ids_neg)
    assert np.array_equal(
        np.sort(neg_f32[np.asarray(ids_neg)[0]])[::-1],
        np.sort(neg_f32)[-k:][::-1],
    )

    # (c) All 64 top winners clustered inside ONE single 128-element block!
    base = np.full((1, vocab), -10.0, dtype=np.float32)
    cluster_start = 1234 * 128
    base[0, cluster_start : cluster_start + k] = np.linspace(5.0, 15.0, k, dtype=np.float32)
    cl_mx = mx.array(base).astype(mx.bfloat16)
    mx.eval(cl_mx)
    ids_cl = fast._fast_top_k_indices(cl_mx, k)
    mx.eval(ids_cl)
    assert set(np.asarray(ids_cl)[0].tolist()) == set(range(cluster_start, cluster_start + k))

    # (d) Sparse finite values mixed with NaN and -inf
    mix = np.full((1, vocab), np.nan, dtype=np.float32)
    mix[0, 1000:1010] = -np.inf
    live_pos = [5, 777, 50000, 131072, 262143]
    for i, pos in enumerate(live_pos):
        mix[0, pos] = float(i + 1.5)
    mix_mx = mx.array(mix, dtype=mx.float32)
    mx.eval(mix_mx)
    ids_mix = fast._fast_top_k_indices(mix_mx, k)
    mx.eval(ids_mix)
    got_set = set(np.asarray(ids_mix)[0].tolist())
    assert len(got_set) == k
    assert set(live_pos).issubset(got_set)


# ---------------------------------------------------------------------------
# 2. Fused 1-dispatch affine Q8(gs=64) -> FP32 dense rescore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("dim,m", [(256, 64), (3072, 64), (3072, 128), (3072, 256)])
def test_w8_dense_rescore_q8_fp32_exact_parity(scale_dtype, dim, m):
    mx.random.seed(42)
    v = 1024
    lin = nn.Linear(dim, v, bias=False)
    lin.weight = (mx.random.normal((v, dim), dtype=mx.float32) * 0.02).astype(scale_dtype)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    h = mx.random.normal((1, dim), dtype=mx.bfloat16)
    rng = np.random.default_rng(123 + dim + m)
    ids = mx.array(rng.choice(v, size=m, replace=False).astype(np.int32))[None, :]
    mx.eval(qlin.weight, qlin.scales, qlin.biases, h, ids)

    fused = fast.dense_rescore_fp32(h, qlin, ids)
    idx = ids[0]
    ref_qmm = mx.quantized_matmul(
        h.astype(mx.float32),
        qlin.weight[idx],
        qlin.scales[idx],
        qlin.biases[idx],
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(fused, ref_qmm)
    assert fused.shape == (1, m)
    assert fused.dtype == mx.float32
    max_err = float(mx.max(mx.abs(fused - ref_qmm)).item())
    assert max_err < 2e-6, f"scale_dtype={scale_dtype}, dim={dim}, m={m}, max_err={max_err}"


# ---------------------------------------------------------------------------
# 3. Fused 1-dispatch candidate logits -> vocab-ID sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [64, 128, 256])
@pytest.mark.parametrize(
    "temp,min_p,top_p,top_k,gamma,scale_before_minp",
    [
        (1.0, 0.005, 1.0, 0, 1.0, False),
        (1.0, 0.005, 1.0, 0, 0.80, True),
        (1.0, 0.005, 1.0, 0, 0.65, True),
        (1.0, 0.005, 1.0, 0, 1.25, False),
        (0.6, 0.0, 0.95, 0, 1.0, False),
        (1.0, 0.005, 0.90, 16, 0.80, True),
        (1.0, 1.0, 1.0, 0, 1.0, False),
    ],
)
@pytest.mark.skipif(cal is None, reason="staging-only calibrate_draft_temp_scale")
def test_w8_sample_candidate_logits_vocab_fused_exact_parity(
    m, temp, min_p, top_p, top_k, gamma, scale_before_minp
):
    rng = np.random.default_rng(999 + m)
    raw = rng.normal(0.0, 3.0, size=(1, m)).astype(np.float32)
    # Inject exact ties & a -inf masked slot to stress tie-preservation
    raw[0, 1] = raw[0, 0]
    raw[0, m - 1] = -np.inf
    cand_ids_np = rng.choice(262_144, size=m, replace=False).astype(np.int32)

    logits = mx.array(raw, dtype=mx.float32)
    cand_ids = mx.array(cand_ids_np)[None, :]
    sampler = SimpleNamespace(temp=temp, min_p=min_p, top_p=top_p, top_k=top_k)

    mx.random.seed(777)
    tok_new, vids_new, logq_new = fast.sample_candidate_logits_vocab_fused(
        sampler,
        logits,
        cand_ids,
        draft_temp_scale=gamma,
        scale_before_minp=scale_before_minp,
    )
    mx.eval(tok_new, vids_new, logq_new)

    # Compare against FP64 reference filter_and_normalize_np
    live_ref, probs_ref = cal.filter_and_normalize_np(
        raw[0],
        temp=temp,
        min_p=min_p,
        top_p=top_p,
        top_k=top_k,
        gamma=gamma,
        scale_before_minp=scale_before_minp,
    )
    vids_np = np.asarray(vids_new)
    logq_np = np.asarray(logq_new)[0]
    live_got = vids_np >= 0

    assert np.array_equal(live_got, live_ref), "Surviving support mismatch vs FP64 ref"
    assert np.array_equal(vids_np[live_got], cand_ids_np[live_ref])
    assert np.all(vids_np[~live_got] == -1)
    assert np.all(np.isneginf(logq_np[~live_got]))

    probs_got = np.zeros(m, dtype=np.float64)
    probs_got[live_got] = np.exp(logq_np[live_got].astype(np.float64))
    assert float(np.max(np.abs(probs_got - probs_ref))) < 1e-5
    assert int(tok_new.item()) in set(vids_np[live_got].tolist())


# ---------------------------------------------------------------------------
# 4 & 5. Regression test for C9 W7-D1 bug (#167 #1) + 200k-draw MC zero-bias proof
# ---------------------------------------------------------------------------


def _make_mock_q8_lang(vocab: int = 8192, dim: int = 256, seed: int = 11):
    mx.random.seed(seed)
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = (mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.25)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)
    embed = nn.Embedding(vocab, dim)
    embed.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.02
    mx.eval(embed.weight)
    lang = SimpleNamespace(
        lm_head=qlin,
        model=SimpleNamespace(embed_tokens=embed),
    )

    class _MockMTP(nn.Module):
        def __call__(self, inputs_embeds, hidden_states, cache=None):
            return (inputs_embeds + hidden_states) * mx.array(0.5, dtype=mx.bfloat16)

    return lang, _MockMTP()


@pytest.mark.skipif(cal is None, reason="staging-only calibrate_draft_temp_scale")
def test_w8_regression_c9_w7_d1_draft_step_applies_gamma_and_scale_minp():
    """Direct regression proof for #167 #1: coarse.draft_step MUST apply gamma=0.80 + scale_before_minp."""
    lang, mtp = _make_mock_q8_lang(vocab=8192, dim=256, seed=21)
    mx.random.seed(22)
    h = mx.random.normal((1, 1, 256), dtype=mx.bfloat16) * 1.4
    mx.eval(h)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    coarse_default = fast.MistralCoarseDraftHead(
        lang, mtp, mode="coarse3", candidates=64, draft_temp_scale=1.0, scale_before_minp=False
    )
    coarse_cal = fast.MistralCoarseDraftHead(
        lang, mtp, mode="coarse3", candidates=64, draft_temp_scale=0.80, scale_before_minp=True
    )

    cand_ids, cand_logits = coarse_cal.candidate_logits(h)
    tok_def, vids_def, logq_def = coarse_default.draft_step(h, sampler)
    tok_cal, vids_cal, logq_cal = coarse_cal.draft_step(h, sampler)
    mx.eval(cand_ids, cand_logits, tok_def, vids_def, logq_def, tok_cal, vids_cal, logq_cal)

    # 1. Calibrated gamma=0.80 must produce a strictly sharper distribution than gamma=1.00
    l_def = np.asarray(logq_def)[0]
    l_cal = np.asarray(logq_cal)[0]
    p_def = np.where(np.isfinite(l_def), np.exp(l_def), 0.0)
    p_cal = np.where(np.isfinite(l_cal), np.exp(l_cal), 0.0)
    assert float(np.max(p_cal)) > float(np.max(p_def)) + 1e-3, (
        "gamma=0.80 failed to sharpen draft distribution!"
    )

    # 2. Exact match vs FP64 reference with gamma=0.80, scale_before_minp=True
    #    (Compare by vocab token ID since parallel atomic Top-K compaction order can permute slots!)
    live_ref, probs_ref = cal.filter_and_normalize_np(
        np.asarray(cand_logits)[0],
        temp=1.0,
        min_p=0.005,
        top_p=1.0,
        top_k=0,
        gamma=0.80,
        scale_before_minp=True,
    )
    cand_ids_np = np.asarray(cand_ids)[0]
    ref_map = {int(cand_ids_np[i]): float(probs_ref[i]) for i in range(len(live_ref)) if live_ref[i]}
    vids_cal_np = np.asarray(vids_cal)
    got_map = {int(vids_cal_np[i]): float(p_cal[i]) for i in range(len(vids_cal_np)) if vids_cal_np[i] >= 0}
    assert set(got_map.keys()) == set(ref_map.keys())
    max_prob_err = max(abs(got_map[k] - ref_map[k]) for k in ref_map)
    assert max_prob_err < 2e-5
    assert int(tok_cal.item()) in got_map


def test_w8_monte_carlo_200k_draft_step_zero_bias_gamma080_q8_lm_head():
    """200,000-draw GPU Monte Carlo chi-squared proof through the FULL Wave 8 fused pipeline."""
    lang, mtp = _make_mock_q8_lang(vocab=16_384, dim=256, seed=31)
    mx.random.seed(32)
    h_target = mx.random.normal((1, 1, 256), dtype=mx.bfloat16) * 1.1
    # Slightly perturbed draft hidden state simulating real MTP layer error
    h_draft = h_target + mx.random.normal((1, 1, 256), dtype=mx.bfloat16) * 0.20
    mx.eval(h_target, h_draft)

    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
    coarse = fast.MistralCoarseDraftHead(
        lang, mtp, mode="coarse3", candidates=64, draft_temp_scale=0.80, scale_before_minp=True
    )

    # Exact target sparse support p(x) from Q8 lm_head in FP32
    target_logits = mx.quantized_matmul(
        h_target[:, -1, :].astype(mx.float32),
        lang.lm_head.weight,
        lang.lm_head.scales,
        lang.lm_head.biases,
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    t_ids, t_logp, t_cnt, t_exact = fast.minp_sparse_support(
        target_logits, min_p=0.005, temp=1.0, top_p=1.0, cap=256
    )
    mx.eval(t_ids, t_logp, t_cnt, t_exact)
    assert bool(t_exact.item())

    # Get Wave 8 fused draft distribution once from coarse.draft_step (deterministic support/logq)
    _, q_vids, q_logq = coarse.draft_step(h_draft, sampler)
    mx.eval(q_vids, q_logq)
    q_vids_np = np.asarray(q_vids)
    q_logq_np = np.asarray(q_logq)[0]
    q_live = q_vids_np >= 0
    assert int(np.sum(q_live)) >= 2

    # Run 200,000 vectorized Leviathan/Chen rejection-sampling draws on GPU using exact
    # Wave 8 q_vids + q_logq and target t_ids + t_logp via verify_on_sparse_support_batch!
    n_draws = 200_000
    batch_sz = 4_000
    mx.random.seed(202608)

    # verify_on_sparse_support_batch expects shape (B, K+1, CAP): step 0 + bonus step 1
    t_ids_b = mx.broadcast_to(t_ids[:, None, :], (batch_sz, 2, 256))
    t_logp_b = mx.broadcast_to(t_logp[:, None, :], (batch_sz, 2, 256))
    q_ids_1 = q_vids[None, :]
    q_logq_1 = q_logq
    q_vids_flat = q_vids

    counts: dict[int, int] = {}
    for _ in range(n_draws // batch_sz):
        # Draw batch_sz tokens from Wave 8 q_logq
        picks = mx.random.categorical(mx.broadcast_to(q_logq_1, (batch_sz, 64)))
        draft_toks = mx.take(q_vids_flat, picks)[:, None].astype(mx.int32)
        q_list = [fast.SafeSparseDraftQ(q_ids_1, q_logq_1, 16_384) for _ in range(batch_sz)]
        pkt = fast.verify_on_sparse_support_batch(t_ids_b, t_logp_b, draft_toks, q_list)
        mx.eval(pkt)
        pkt_np = np.asarray(pkt)
        # Packet layout for K=1: [m, d_0, res_0, bonus]
        # When m==1 -> d_0 was accepted (pkt[:, 1]); when m==0 -> residual res_0 emitted (pkt[:, 2])!
        emitted = np.where(pkt_np[:, 0] >= 1, pkt_np[:, 1], pkt_np[:, 2])
        uniq, cnts = np.unique(emitted, return_counts=True)
        for u, c in zip(uniq.tolist(), cnts.tolist()):
            counts[u] = counts.get(u, 0) + int(c)

    # Compare empirical counts vs exact target p(x)
    t_ids_np = np.asarray(t_ids)[0]
    t_logp_np = np.asarray(t_logp)[0]
    t_live = t_ids_np >= 0
    supp_ids = t_ids_np[t_live].tolist()
    supp_p = np.exp(t_logp_np[t_live].astype(np.float64))
    supp_p /= float(np.sum(supp_p))
    supp_set = set(supp_ids)

    # Zero mass outside target support
    assert set(counts.keys()).issubset(supp_set)

    # Pool tiny expected bins (< 10) for valid chi-squared test
    obs_big, exp_big = [], []
    obs_tail, exp_tail = 0.0, 0.0
    tv = 0.0
    for tid, p_i in zip(supp_ids, supp_p.tolist()):
        o_i = float(counts.get(tid, 0))
        e_i = p_i * n_draws
        tv += 0.5 * abs(o_i / n_draws - p_i)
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
    e_tv = float(
        np.sum(np.sqrt(supp_p * (1.0 - supp_p) / (2.0 * math.pi * n_draws)))
    )
    assert tv < max(e_tv * 2.0, 0.005), f"TV distance too large: {tv:.5f} vs E[TV]={e_tv:.5f}"
    assert p_val > 0.01, f"Sampling bias detected! chi2={chi2:.2f}, df={df}, p={p_val:.5f}"


# ---------------------------------------------------------------------------
# 6. Draft-only MTP Q8 / Q4_safe / Q4 shadows + target immutability
# ---------------------------------------------------------------------------


def _make_realistic_mock_mtp(dim: int = 256):
    mx.random.seed(55)

    def _bf16_lin(in_d: int, out_d: int) -> nn.Linear:
        l = nn.Linear(in_d, out_d, bias=False)
        l.weight = mx.random.normal((out_d, in_d), dtype=mx.bfloat16) * 0.02
        return l

    class _Indexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = _bf16_lin(dim, dim // 2)
            self.wk = _bf16_lin(dim, 64)
            self.weights_proj = _bf16_lin(dim, 8)  # MUST stay BF16!

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = _bf16_lin(dim, dim * 2)
            self.o_proj = _bf16_lin(dim, dim)
            self.indexer = _Indexer()

    class _Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = _bf16_lin(dim, dim * 2)
            self.w2 = _bf16_lin(dim, dim)

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = _bf16_lin(dim, 16)  # Router: MUST stay BF16!
            self.shared_experts = _Shared()
            self.routed_expert_down_proj = _bf16_lin(dim, 64)
            self.routed_expert_up_proj = _bf16_lin(64, dim)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Attn()
            self.mlp = _MLP()

    class _MTP(nn.Module):
        def __init__(self):
            super().__init__()
            self.eagle_linear = _bf16_lin(dim * 2, dim)
            self.layers = [_Layer()]

    m = _MTP()
    mx.eval(m.parameters())
    return m


def test_w8_parse_mtp_shadow_spec(monkeypatch):
    assert fast.parse_mtp_shadow_spec(8) == (8, False)
    assert fast.parse_mtp_shadow_spec("q8") == (8, False)
    assert fast.parse_mtp_shadow_spec(4) == (4, False)
    assert fast.parse_mtp_shadow_spec("q4") == (4, False)
    assert fast.parse_mtp_shadow_spec("4_safe") == (4, True)
    assert fast.parse_mtp_shadow_spec("q4_safe") == (4, True)
    assert fast.parse_mtp_shadow_spec("0") == (0, False)
    assert fast.parse_mtp_shadow_spec("bf16") == (0, False)

    monkeypatch.setenv("OMLX_M1MAX_MTP_BITS", "4_safe")
    assert fast.parse_mtp_shadow_spec(None) == (4, True)
    monkeypatch.setenv("OMLX_M1MAX_MTP_BITS", "4")
    assert fast.parse_mtp_shadow_spec(None) == (4, False)

    with pytest.raises(ValueError):
        fast.parse_mtp_shadow_spec("3")


def test_w8_mtp_shadow_q8_q4_safe_q4_and_target_immutability():
    # 1. keep_bf16_params=True preserves parameter tree bit-for-bit across Q8 -> Q4_safe -> Q4
    mtp = _make_realistic_mock_mtp(dim=256)
    orig_eagle = np.array(mtp.eagle_linear.weight.astype(mx.float32), copy=True)

    s8 = fast.install_mtp_draft_linear_shadows(mtp, bits="8", group_size=64, keep_bf16_params=True)
    assert len(s8) == 9
    assert all(q.bits == 8 for q in s8.values())
    assert type(mtp.layers[0].mlp.gate) is nn.Linear
    assert type(mtp.layers[0].self_attn.indexer.weights_proj) is nn.Linear
    # Original BF16 param preserved inside _DraftShadowLinear
    assert np.array_equal(np.array(mtp.eagle_linear.weight.astype(mx.float32)), orig_eagle)

    # Re-quantize live from _DraftShadowLinear -> Q4_safe (4 clean bulk Q4 + 5 Q8 incl. eagle_linear per #188!)
    s4s = fast.install_mtp_draft_linear_shadows(
        mtp, bits="4_safe", group_size=64, keep_bf16_params=True
    )
    assert len(s4s) == 9
    q4_names = [k for k, v in s4s.items() if v.bits == 4]
    q8_names = [k for k, v in s4s.items() if v.bits == 8]
    assert len(q4_names) == 4 and len(q8_names) == 5
    assert "eagle_linear" in q8_names
    assert "layers.0.self_attn.qkv_proj" in q4_names
    assert "layers.0.self_attn.indexer.wq_b" in q8_names
    assert "layers.0.mlp.routed_expert_down_proj" in q8_names
    assert np.array_equal(np.array(mtp.eagle_linear.weight.astype(mx.float32)), orig_eagle)

    # 2. keep_bf16_params=False (production RAM-saving mode) + live Q8 -> Q4 re-quantization
    mtp_prod = _make_realistic_mock_mtp(dim=256)
    s8_p = fast.install_mtp_draft_linear_shadows(
        mtp_prod, bits="8", group_size=64, keep_bf16_params=False
    )
    bytes_q8 = sum(q.weight.nbytes + q.scales.nbytes + q.biases.nbytes for q in s8_p.values())

    s4_p = fast.install_mtp_draft_linear_shadows(
        mtp_prod, bits="4", group_size=64, keep_bf16_params=False
    )
    assert len(s4_p) == 9
    assert all(q.bits == 4 for q in s4_p.values())
    bytes_q4 = sum(q.weight.nbytes + q.scales.nbytes + q.biases.nbytes for q in s4_p.values())
    # Q4(gs=64) is ~47% smaller than Q8(gs=64)
    assert bytes_q4 < bytes_q8 * 0.60
    # Forward pass works on Q4
    x = mx.random.normal((1, 512), dtype=mx.bfloat16)
    y = mtp_prod.eagle_linear(x)
    mx.eval(y)
    assert y.shape == (1, 256) and y.dtype == mx.bfloat16


# ---------------------------------------------------------------------------
# 7. DraftQuantizedEmbedding + STRICT 0-host-sync 3-step MTP draft chain
# ---------------------------------------------------------------------------


def test_w8_draft_quantized_embedding_and_strict_zero_sync_3step_chain(tmp_path: Path, monkeypatch):
    vocab, dim = 4096, 256
    mx.random.seed(88)
    w_bf16 = (mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.1)
    mx.eval(w_bf16)

    # Write a raw binary shard with non-zero header offset (exact PagedEmbedding.spec layout)
    shard_file = tmp_path / "model.safetensors"
    header_pad = b"\x00" * 128
    raw_u16 = np.asarray(w_bf16.view(mx.uint16))
    shard_file.write_bytes(header_pad + raw_u16.tobytes())

    class _MockPagedEmbedding:
        def __init__(self):
            self.spec = SimpleNamespace(
                shard_path=str(shard_file),
                vocab_size=vocab,
                dims=dim,
                row_bytes=dim * 2,
                abs_offset=len(header_pad),
                dtype=mx.bfloat16,
            )

        def __call__(self, x):
            raise AssertionError("Blocking PagedEmbedding host sync must NOT run during MTP draft!")

    # (a) Auto-skip on native GPU nn.Embedding (Track 2B)
    native_emb = nn.Embedding(vocab, dim)
    assert fast.build_draft_embed_tokens(native_emb, bits=3, group_size=128) is None

    # (b) Streaming quantization from PagedEmbedding shard works accurately for Q3 and Q4
    paged_emb = _MockPagedEmbedding()
    q3_emb = fast.build_draft_embed_tokens(paged_emb, bits=3, group_size=128, chunk_rows=1024)
    q4_emb = fast.build_draft_embed_tokens(paged_emb, bits=4, group_size=64, chunk_rows=1024)
    assert q3_emb is not None and q4_emb is not None
    assert q3_emb.nbytes < w_bf16.nbytes * 0.25
    assert q4_emb.nbytes < w_bf16.nbytes * 0.35

    probe_idx = mx.array([[0, 17, 2048, vocab - 1]], dtype=mx.uint32)
    ref_rows = w_bf16[probe_idx.astype(mx.int32)].astype(mx.float32)
    q3_rows = q3_emb(probe_idx).astype(mx.float32)
    q4_rows = q4_emb(probe_idx).astype(mx.float32)
    mx.eval(ref_rows, q3_rows, q4_rows)
    # Cosine similarity > 0.975 for Q3(gs=128) (Gaussian theoretical ~0.980) and > 0.995 for Q4(gs=64)
    def _cos(a, b):
        return float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)))).item())

    assert _cos(ref_rows, q3_rows) > 0.975
    assert _cos(ref_rows, q4_rows) > 0.995

    # (c) Build full MistralCoarseDraftHead with PagedEmbedding + draft_embed_bits=3
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = (mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.2)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)

    class _ChainMTP(nn.Module):
        def __call__(self, inputs_embeds, hidden_states, cache=None):
            return (inputs_embeds + hidden_states) * mx.array(0.5, dtype=mx.bfloat16)

    lang = SimpleNamespace(
        lm_head=qlin,
        model=SimpleNamespace(embed_tokens=paged_emb),
    )
    coarse = fast.MistralCoarseDraftHead(
        lang,
        _ChainMTP(),
        mode="coarse3",
        candidates=64,
        draft_temp_scale=0.80,
        scale_before_minp=True,
        draft_embed_bits=3,
    )
    assert coarse.draft_embed is not None

    h0 = mx.random.normal((1, 1, dim), dtype=mx.bfloat16)
    tok0 = mx.array([[42]], dtype=mx.uint32)
    mx.eval(h0, tok0)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    # Warm up Metal kernel compilation once before installing the strict 0-sync trap
    _w_src, _w_h = coarse.hidden(h0, tok0, cache=None)
    _w_t, _w_v, _w_lp = coarse.draft_step(_w_src, sampler)
    mx.eval(_w_h, _w_t, _w_v, _w_lp)

    # STRICT 0-HOST-SYNC TRAP across a full 3-step MTP draft chain!
    orig_eval = mx.eval
    orig_sync = mx.synchronize

    def _forbid(*args, **kwargs):
        raise AssertionError("Unexpected host sync inside 3-step MTP draft chain!")

    monkeypatch.setattr(mx, "eval", _forbid)
    monkeypatch.setattr(mx, "synchronize", _forbid)

    h_cur = h0
    tok_cur = tok0
    draft_toks = []
    draft_vids = []
    draft_lps = []
    for _j in range(3):
        src, h_next = coarse.hidden(h_cur, tok_cur, cache=None)
        tk, vids, lp = coarse.draft_step(src, sampler)
        draft_toks.append(tk)
        draft_vids.append(vids)
        draft_lps.append(lp)
        h_cur = h_next
        tok_cur = tk.reshape(1, 1).astype(mx.uint32)

    # Restore mx.eval and materialize the ENTIRE 3-step graph in ONE single eval!
    monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(mx, "synchronize", orig_sync)
    mx.eval(h_cur, *draft_toks, *draft_vids, *draft_lps)

    assert len(draft_toks) == 3
    for tk, vids, lp in zip(draft_toks, draft_vids, draft_lps):
        assert tk.shape == (1,)
        assert vids.shape == (64,)
        assert lp.shape == (1, 64)
        v_np = np.asarray(vids)
        assert int(tk.item()) in set(v_np[v_np >= 0].tolist())


# ---------------------------------------------------------------------------
# 8. calibrate_draft_temp_scale --compare-mtp-q4 end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.skipif(cal is None, reason="staging-only calibrate_draft_temp_scale")
def test_w8_calibrate_synthetic_compare_mtp_q4_end_to_end():
    assert 0.65 in cal.DEFAULT_GAMMAS and 0.70 in cal.DEFAULT_GAMMAS and 0.80 in cal.DEFAULT_GAMMAS
    summary = cal.generate_synthetic_mtp_q4_comparison(n_steps_per_regime=40)
    assert summary["baseline_mode"] == "8"
    assert set(summary["variants"].keys()) == {"8", "4_safe", "4"}
    assert summary["variants"]["8"]["delta_vs_base"]["verdict"] == "BASELINE"
    assert summary["variants"]["4_safe"]["delta_vs_base"]["delta_weight_mb"] < -30.0
    assert summary["variants"]["4"]["delta_vs_base"]["delta_weight_mb"] < -35.0
    report = cal.format_mtp_q4_report(summary)
    assert "Wave 8 W8-D4 Paired MTP Quantization Comparison" in report
    assert "OMLX_M1MAX_MTP_BITS=" in report


# ---------------------------------------------------------------------------
# 9. C9 #169 regression: cache_audit 1K->4K->8K must NOT upward-rescale unmeasured t[1]
# ---------------------------------------------------------------------------


def test_w8_c9_cache_audit_no_upward_rescale_unmeasured_t1():
    """Exact replay of C9 server.log MTP[224..232] (#169 adversary catch):

    On 1K -> 4K -> 8K cache_audit turns, t[3] climbs from 54.2 ms -> 69.1 ms while
    true t[1] is 42.9 ms. Previously _reconcile_unmeasured_inherited multiplied
    unmeasured t[1] upward by ratio=t[3]/base_3 (and _adopt ratcheted it across turns)
    to t_ms={1:64.4(n=2), 2:66.7(n=2), 3:69.1(n=17)}, preventing shallow-depth recovery!
    """
    from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adaptive

    # Turn 1 (1K prompt, MTP[224]): clean warm timings including t[1]=42.9, t[3]=54.2, t[4]=62.0
    c1 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
    for _ in range(5):
        c1.observe(1, 1, 42.9)
    for _ in range(5):
        c1.observe(2, 1, 48.5)
    for _ in range(10):
        c1.observe(3, 2, 54.2)
    for _ in range(3):
        c1.observe(4, 3, 62.0)

    # Turn 2 (4K cache_audit, MTP[229]): starts at K=3 with t[3]=69.1 ms (17 cycles),
    # never observes K=1 directly yet, AND high acceptance keeps it at K=3.
    c2 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c1)
    for _ in range(17):
        c2.observe(3, 3, 69.1)

    # Unmeasured t[1] MUST stay in true 43-49ms band (physical batch-ratio 50% share),
    # NEVER upward-rescaled to 61-64 ms like C9 MTP[229..232]!
    assert c2.t[1] <= 50.0, f"Unmeasured t[1] inflated to {c2.t[1]:.1f}ms (expected <= 50ms)!"
    assert c2.t[3] - c2.t[1] >= 18.0, f"Slope collapsed: t[1]={c2.t[1]:.1f}, t[3]={c2.t[3]:.1f}"
    # Meanwhile higher unmeasured depth t[4] (d > u) MUST still scale upward so it never crushes t[3]!
    assert c2.t[4] > c2.t[3] + 4.0, f"Stale t[4]={c2.t[4]:.1f}ms failed to scale above t[3]={c2.t[3]:.1f}ms!"

    # Turn 3 (8K cache_audit, MTP[230]): adopts from c2, measures t[3]=74.0 ms.
    # Multi-turn ratcheting must be strictly prevented (t[1] stays ~50ms, NEVER 61-64ms)!
    c3 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c2)
    for _ in range(12):
        c3.observe(3, 3, 74.0)
    assert c3.t[1] <= 52.0, f"Multi-turn ratcheting inflated t[1] to {c3.t[1]:.1f}ms!"
    assert c3.t[3] >= 71.0

    # Turn 4 (8K moderate-alpha prose ~0.62): with uninflated t[1] (~49ms) vs t[3] (~74ms),
    # controller MUST promptly choose K<=2 instead of staying locked at K=3!
    c4 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c3)
    tel_mod = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.62, alpha_last=0.58, frontier_pmax=0.35, frontier_supp=32
    )
    chosen_depths = []
    for _ in range(12):
        d = c4.cur
        chosen_depths.append(d)
        true_ms = {1: 45.0, 2: 58.0, 3: 72.0, 4: 86.0, 5: 100.0}[d]
        c4.observe_telemetry(d, min(d, 1), tel_mod)
        c4.observe(d, min(d, 1), true_ms)
    assert any(d <= 2 for d in chosen_depths), (
        f"Controller stayed locked at K=3 on steep 8K curve! depths={chosen_depths}, t={c4.t}"
    )


# ---------------------------------------------------------------------------
# 10. C10 #187/#188 regression: uid=142 -> 143..234 & MTP[224..225] +20ms phantom lock
# ---------------------------------------------------------------------------


def test_w8_c10_phantom_plus20ms_recovery_uid142_and_mtp224():
    """Exact replay of C10 #187/#188 +20ms phantom lock (95% K=1 across uid=143..234):

    1. uid=142 VM compressor spike: t[1]=50.2, t[2]=77.3(n=28), t[3]=95.4.
    2. uid=143 warm turn (real t={1:32.6, 2:40.1, 3:47.5}, alpha=0.68): MUST break free
       via Cycle-3 K=2 probe and run K>=2 instead of locking at K=1 with t[2]=t[1]+20ms!
    3. Multi-turn unmeasured deeper drop: if Turn 2 runs only K=1 (low-accept), Turn 3
       via _adopt MUST drop unmeasured d>1 (never propagating phantom +20ms turn-to-turn!).
    4. Intra-turn MTP[224] spike: transient n=3 spike on t[2] (capped to 41.9+20=61.9ms)
       MUST decay & probe free mid-turn when true t[2]=47.5ms (no circular shielding!).
    """
    from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adaptive

    # --- Scenario A: uid=142 compressor spike -> uid=143 warm recovery (alpha=0.68) ---
    c142 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
    for _ in range(20):
        c142.observe(1, 1, 50.2)
    for _ in range(28):
        c142.observe(2, 1, 77.3)
    for _ in range(10):
        c142.observe(3, 2, 95.4)

    c143 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c142)
    true_warm = {1: 32.6, 2: 40.1, 3: 47.5, 4: 55.0, 5: 62.5}
    tel_68 = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.68, alpha_last=0.66, frontier_pmax=0.45, frontier_supp=18
    )
    depths_143 = []
    for cyc in range(30):
        d = c143.cur
        depths_143.append(d)
        acc = min(d, 2 if cyc % 3 != 0 else 1)
        c143.observe_telemetry(d, acc, tel_68)
        c143.observe(d, acc, true_warm[d])

    # Must break free of K=1 lock and measure true t[2] (~40.1ms), NOT stay at t[1]+20ms!
    assert sum(1 for d in depths_143[6:] if d >= 2) >= 18, (
        f"uid=143 stayed pinned at K=1! depths={depths_143}, t={c143.t}"
    )
    assert c143.t[2] < 45.0, f"t[2] stayed stuck at phantom {c143.t[2]:.1f}ms!"

    # --- Scenario B: unmeasured deeper depths (d > anchor) MUST NOT propagate via _adopt ---
    c_low = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=c142)
    tel_low = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.42, alpha_last=0.40, frontier_pmax=0.22, frontier_supp=55
    )
    for _ in range(25):
        c_low.observe_telemetry(1, 0, tel_low)
        c_low.observe(1, 0, 38.0)
    # c_low ran K=1 locally; t[2], t[3] were unmeasured (t_age == inf)
    c225 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c_low)
    assert 2 not in c225.t and 3 not in c225.t, (
        f"_adopt leaked unmeasured deeper phantom depths into next turn: {c225.t}"
    )
    tel_hi = adaptive.VerifyTelemetry(
        exact=True, alpha_rb=0.92, alpha_last=0.90, frontier_pmax=0.95, frontier_supp=2
    )
    depths_225 = []
    for _ in range(20):
        d = c225.cur
        depths_225.append(d)
        c225.observe_telemetry(d, d, tel_hi)
        c225.observe(d, d, true_warm[d])
    assert sum(1 for d in depths_225 if d >= 2) >= 15, (
        f"MTP[225] (alpha=0.92) stayed stuck at K=1! depths={depths_225}, t={c225.t}"
    )

    # --- Scenario C: Intra-turn MTP[224] transient n=3 +20ms spike MUST break free mid-turn ---
    c224 = adaptive.M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    true_224 = {1: 41.9, 2: 47.5, 3: 53.0, 4: 59.0, 5: 65.0}
    # Establish confirmed t[1]=41.9 and inject transient n=3 compressor spike on t[2] -> 61.9ms
    for _ in range(6):
        c224.observe(1, 1, 41.9)
    for _ in range(3):
        c224.observe(2, 1, 95.0)
    # Also inject unmeasured/low-n t[3]=81.9, t[4]=101.9 to test circular shielding resistance!
    c224.t[3], c224.t_n[3], c224.t_age[3] = 81.9, 2, math.inf
    c224.t[4], c224.t_n[4], c224.t_age[4] = 101.9, 2, math.inf
    c224.cur = 1

    depths_224 = []
    for cyc in range(60):
        d = c224.cur
        depths_224.append(d)
        acc = min(d, 2 if cyc % 4 != 0 else 1)
        c224.observe_telemetry(d, acc, tel_68)
        c224.observe(d, acc, true_224[d])
    assert sum(1 for d in depths_224[35:] if d >= 2) >= 15, (
        f"Intra-turn MTP[224] +20ms spike never broke free! depths={depths_224}, t={c224.t}"
    )
    assert c224.t[2] < 53.0, f"Intra-turn t[2] stayed shielded at {c224.t[2]:.1f}ms!"

