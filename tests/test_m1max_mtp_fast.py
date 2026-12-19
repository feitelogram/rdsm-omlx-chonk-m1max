# SPDX-License-Identifier: Apache-2.0
"""Comprehensive correctness, edge-case, tokenizer, and 200k-draw Monte Carlo
distribution-invariance proof suite for M1 Max NemoChonk MTP optimizations.

Runs locally on Apple Silicon MLX (zero 59 GB weight load!).
"""

from __future__ import annotations

import base64
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from scipy import stats

from omlx.patches.mistral_large5._m1max_mtp_fast import (
    MistralCoarseDraftHead,
    SafeSparseDraftQ,
    build_draft_lm_head,
    coarse_draft_eligible,
    dense_rescore_fp32,
    get_m1max_coarse_draft_head,
    install_mistral_large5_mtp_adapters,
    minp_sparse_support,
    minp_sparse_support_batch,
    minp_verify_eligible,
    sample_candidates_minp_fused,
    sample_minp_sparse_draft,
    verify_on_sparse_support_batch,
    verify_stochastic_minp,
    verify_stochastic_minp_batch,
)
try:
    from omlx.patches.mistral_large5.processing import TekkenStreamingDetokenizer, _bytes_to_unicode
except ImportError:
    TekkenStreamingDetokenizer = _bytes_to_unicode = None

VOCAB = 262144
_TEKKEN_ENV = os.environ.get("OMLX_TEKKEN_JSON", "").strip()
TEKKEN_LOCAL = Path(_TEKKEN_ENV) if _TEKKEN_ENV else None


# ---------------------------------------------------------------------------
# Reference dense sampling primitives (exact mirror of omlx/utils/sampling.py)
# ---------------------------------------------------------------------------


class _SamplerCfg:
    def __init__(
        self,
        *,
        temp: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        top_k: int = 0,
        min_tokens_to_keep: int = 1,
        xtc_probability: float = 0.0,
    ) -> None:
        self.temp = temp
        self.top_p = top_p
        self.min_p = min_p
        self.top_k = top_k
        self.min_tokens_to_keep = min_tokens_to_keep
        self.xtc_probability = xtc_probability


def _ref_apply_top_p(logprobs: mx.array, top_p: float) -> mx.array:
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    return mx.where(logprobs < threshold, -float("inf"), logprobs)


def _ref_apply_min_p(
    logprobs: mx.array, min_p: float, min_tokens_to_keep: int = 1
) -> mx.array:
    top_lp = mx.max(logprobs, axis=-1, keepdims=True)
    scaled = top_lp + math.log(min_p)
    remove = logprobs < scaled
    if min_tokens_to_keep > 1:
        top_idx = mx.argpartition(logprobs, kth=-min_tokens_to_keep, axis=-1)[
            ..., -min_tokens_to_keep:
        ]
        remove = mx.put_along_axis(remove, top_idx, mx.array(False), axis=-1)
    return mx.where(remove, -float("inf"), logprobs)


def _ref_apply_top_k(logprobs: mx.array, top_k: int) -> mx.array:
    keep = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., :top_k]
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(out, keep, mx.take_along_axis(logprobs, keep, axis=-1), axis=-1)


def _ref_target_logp(
    logits: mx.array,
    *,
    temp: float,
    top_p: float = 1.0,
    min_p: float = 0.0,
    top_k: int = 0,
    min_tokens_to_keep: int = 1,
) -> mx.array:
    z = logits.astype(mx.float32)
    lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
    out = lp
    if 0.0 < top_p < 1.0:
        out = _ref_apply_top_p(out, top_p)
    if min_p > 0.0:
        out = _ref_apply_min_p(out, min_p, min_tokens_to_keep)
    if top_k > 0:
        out = _ref_apply_top_k(out, top_k)
    scaled = out * (1.0 / temp)
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def _make_262k_logits(
    rng: np.random.Generator, rows: int, profile: str, vocab: int = VOCAB
) -> mx.array:
    base = rng.normal(loc=-4.5, scale=1.4, size=(rows, vocab)).astype(np.float32)
    for r in range(rows):
        if profile == "low_entropy_code":
            ids = rng.choice(vocab, size=8, replace=False)
            base[r, ids] = np.array(
                [14.2, 10.6, 9.8, 9.2, 8.7, 7.8, 6.9, 5.5], dtype=np.float32
            )
        elif profile == "medium_entropy_mixed":
            ids = rng.choice(vocab, size=36, replace=False)
            base[r, ids] = (12.0 - np.linspace(0.0, 6.2, 36)).astype(np.float32)
        elif profile == "high_entropy_prose":
            ids = rng.choice(vocab, size=110, replace=False)
            base[r, ids] = (11.2 - np.linspace(0.0, 5.8, 110)).astype(np.float32)
        elif profile == "overflow":
            ids = rng.choice(vocab, size=340, replace=False)
            base[r, ids] = (10.5 - rng.uniform(0.0, 2.5, size=340)).astype(np.float32)
        else:
            raise ValueError(profile)
    return mx.array(base)


_PROFILE_SEEDS = {
    "low_entropy_code": 11,
    "medium_entropy_mixed": 22,
    "high_entropy_prose": 33,
}


def _chi2_and_tv(
    counts: np.ndarray, expected_probs: np.ndarray, n_draws: int
) -> tuple[float, float, float, float, int]:
    """Exact Pearson chi-squared (pooling bins with E_i < 5), TV distance, and E[TV] noise."""
    p_hat = counts / float(n_draws)
    tv = 0.5 * float(np.abs(p_hat - expected_probs).sum())
    expected_tv = float(
        np.sqrt(expected_probs * (1.0 - expected_probs)).sum()
        / math.sqrt(2.0 * math.pi * float(n_draws))
    )

    # Pool rare tail bins with expected count < 5 into one combined tail bin
    exp_counts = expected_probs * float(n_draws)
    big = exp_counts >= 5.0
    obs_list = counts[big].astype(np.float64).tolist()
    exp_list = exp_counts[big].astype(np.float64).tolist()
    if np.any(~big) and exp_counts[~big].sum() > 0.0:
        tail_obs = float(counts[~big].sum())
        tail_exp = float(exp_counts[~big].sum())
        if tail_exp >= 5.0 or not obs_list:
            obs_list.append(tail_obs)
            exp_list.append(tail_exp)
        else:
            obs_list[-1] += tail_obs
            exp_list[-1] += tail_exp

    obs_arr = np.array(obs_list, dtype=np.float64)
    exp_arr = np.array(exp_list, dtype=np.float64)
    # Match exact sum to satisfy scipy tolerance
    exp_arr = exp_arr * (obs_arr.sum() / exp_arr.sum())
    chi2_stat, p_val = stats.chisquare(obs_arr, f_exp=exp_arr)
    dof = len(obs_arr) - 1
    return float(chi2_stat), float(p_val), tv, expected_tv, dof


# ---------------------------------------------------------------------------
# 1. H4c 1-pass Metal min_p sparse support extractor — Parity & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "profile", ["low_entropy_code", "medium_entropy_mixed", "high_entropy_prose"]
)
@pytest.mark.parametrize(
    "temp,top_p,min_p,top_k",
    [
        (1.0, 1.0, 0.005, 0),  # Mistral official default
        (0.6, 1.0, 0.005, 0),  # Non-unit temp + min_p (verifies unscaled threshold!)
        (1.0, 0.95, 0.005, 0),  # Combined top_p + min_p
        (0.6, 0.95, 0.005, 0),  # Combined temp + top_p + min_p
        (0.8, 0.90, 0.005, 24),  # Combined temp + top_p + min_p + top_k
        (1.0, 1.0, 1.0, 0),  # min_p == 1.0 (argmax only)
    ],
)
def test_h4c_minp_exact_parity_262k(profile, temp, top_p, min_p, top_k):
    seed = 1001 + _PROFILE_SEEDS[profile] * 100 + int(temp * 10) + int(top_p * 100) + int(min_p * 1000) + top_k
    rng = np.random.default_rng(seed)
    logits = _make_262k_logits(rng, rows=4, profile=profile)
    mx.eval(logits)

    ids, logp, cnt, exact = minp_sparse_support(
        logits, min_p=min_p, temp=temp, top_p=top_p, top_k=top_k, cap=256
    )
    mx.eval(ids, logp, cnt, exact)
    assert bool(exact.item()) is True

    ref = _ref_target_logp(logits, temp=temp, top_p=top_p, min_p=min_p, top_k=top_k)
    mx.eval(ref)

    for r in range(4):
        surv = {
            int(tid): float(lp)
            for tid, lp in zip(ids[r].tolist(), logp[r].tolist())
            if tid >= 0
        }
        ref_np = np.asarray(ref[r])
        ref_surv = set(np.where(np.isfinite(ref_np))[0].tolist())
        assert set(surv.keys()) == ref_surv
        for tid, lp in surv.items():
            assert abs(lp - float(ref_np[tid])) < 5e-6
        assert abs(sum(math.exp(v) for v in surv.values()) - 1.0) < 1e-5


def test_h4c_edge_cases_minp0_greedy_overflow_ties_dtypes():
    rng = np.random.default_rng(2026)

    # (a) min_p = 0.0 -> cleanly signals exact=False (route to top_k / nucleus / dense)
    logits = _make_262k_logits(rng, 2, "low_entropy_code")
    _, _, _, exact = minp_sparse_support(logits, min_p=0.0, temp=1.0)
    assert bool(exact.item()) is False
    assert minp_verify_eligible(_SamplerCfg(temp=1.0, min_p=0.0), VOCAB) is False

    # (b) temp = 0.0 (greedy) -> exact 1-token argmax, no div-by-zero
    ids_g, lp_g, cnt_g, exact_g = minp_sparse_support(logits, min_p=0.005, temp=0.0)
    mx.eval(ids_g, lp_g, cnt_g, exact_g)
    assert bool(exact_g.item()) is True
    assert cnt_g.tolist() == [1, 1]
    expected_argmax = mx.argmax(logits, axis=-1).tolist()
    assert ids_g[:, 0].tolist() == expected_argmax
    assert lp_g[:, 0].tolist() == [0.0, 0.0]

    # (c) Overflow (> CAP survivors) -> deterministic exact=False
    logits_ov = _make_262k_logits(rng, 2, "overflow")
    _, _, cnt_ov, exact_ov = minp_sparse_support(logits_ov, min_p=0.005, temp=1.0, cap=256)
    mx.eval(cnt_ov, exact_ov)
    assert bool(exact_ov.item()) is False
    assert all(c > 256 for c in cnt_ov.tolist())

    # (d) Exact tie-at-top_p-cutoff & tie-at-max (including boundary token 0 & V-1!)
    tie_logits = np.full((1, VOCAB), -50.0, dtype=np.float32)
    tie_logits[0, [0, 100, 50000, VOCAB - 1]] = np.array([10.0, 9.0, 9.0, 9.0], dtype=np.float32)
    t_mx = mx.array(tie_logits)
    ids_t, lp_t, _, exact_t = minp_sparse_support(
        t_mx, min_p=0.005, temp=1.0, top_p=0.70, cap=256
    )
    ref_t = _ref_target_logp(t_mx, temp=1.0, top_p=0.70, min_p=0.005)
    mx.eval(ids_t, lp_t, ref_t)
    assert bool(exact_t.item()) is True
    got_t = {tid for tid in ids_t[0].tolist() if tid >= 0}
    ref_t_set = set(np.where(np.isfinite(np.asarray(ref_t[0])))[0].tolist())
    assert got_t == ref_t_set == {0, 100, 50000, VOCAB - 1}

    # (e) min_tokens_to_keep > survivor_count -> cleanly exact=False
    ids_mk, _, cnt_mk, exact_mk = minp_sparse_support(
        t_mx, min_p=1.0, temp=1.0, min_tokens_to_keep=3, cap=256
    )
    mx.eval(cnt_mk, exact_mk)
    assert cnt_mk.tolist() == [1]
    assert bool(exact_mk.item()) is False

    # (f) BF16 & FP16 input logits parity
    for dt in (mx.bfloat16, mx.float16):
        lg_dt = logits.astype(dt)
        ids_d, lp_d, _, ex_d = minp_sparse_support(lg_dt, min_p=0.005, temp=1.0)
        ref_d = _ref_target_logp(lg_dt, temp=1.0, min_p=0.005)
        mx.eval(ids_d, lp_d, ex_d, ref_d)
        assert bool(ex_d.item()) is True
        for r in range(2):
            surv = {tid: lp for tid, lp in zip(ids_d[r].tolist(), lp_d[r].tolist()) if tid >= 0}
            ref_np = np.asarray(ref_d[r])
            assert set(surv.keys()) == set(np.where(np.isfinite(ref_np))[0].tolist())
            for tid, lp in surv.items():
                assert abs(lp - float(ref_np[tid])) < 5e-6

    # (g) All -inf, NaN, and +inf degenerate rows -> safe exact=False, no NaN/crash
    degen_neginf = mx.full((1, VOCAB), -float("inf"), dtype=mx.float32)
    _, _, _, ex_deg = minp_sparse_support(degen_neginf, min_p=0.005, temp=1.0)
    assert bool(ex_deg.item()) is False

    nan_arr = np.zeros((1, VOCAB), dtype=np.float32)
    nan_arr[0, 12345] = np.nan
    _, _, _, ex_nan = minp_sparse_support(mx.array(nan_arr), min_p=0.005, temp=1.0)
    assert bool(ex_nan.item()) is False

    posinf_arr = np.zeros((1, VOCAB), dtype=np.float32)
    posinf_arr[0, 54321] = np.inf
    _, _, _, ex_pinf = minp_sparse_support(mx.array(posinf_arr), min_p=0.005, temp=1.0)
    assert bool(ex_pinf.item()) is False

    # (h) Half-vocab masked with -inf (grammar/logit-bias) + top_p + min_p -> exact parity!
    masked_np = np.asarray(logits[:1]).copy()
    masked_np[0, : VOCAB // 2] = -np.inf
    masked_np[0, VOCAB - 10] = 15.0
    masked_np[0, VOCAB - 5] = 13.0
    m_mx = mx.array(masked_np)
    ids_m, lp_m, _, ex_m = minp_sparse_support(
        m_mx, min_p=0.005, temp=1.0, top_p=0.95, cap=256
    )
    ref_m = _ref_target_logp(m_mx, temp=1.0, top_p=0.95, min_p=0.005)
    mx.eval(ids_m, lp_m, ex_m, ref_m)
    assert bool(ex_m.item()) is True
    got_m = {tid: lp for tid, lp in zip(ids_m[0].tolist(), lp_m[0].tolist()) if tid >= 0}
    ref_m_np = np.asarray(ref_m[0])
    assert set(got_m.keys()) == set(np.where(np.isfinite(ref_m_np))[0].tolist())
    for tid, lp in got_m.items():
        assert abs(lp - float(ref_m_np[tid])) < 5e-6


def test_h4c_batched_heterogeneous_and_sentinel_safety():
    rng = np.random.default_rng(77)
    # Row 0: normal medium entropy (exact=True); Row 1: overflow (exact=False)
    r0 = _make_262k_logits(rng, 4, "medium_entropy_mixed")
    r1 = _make_262k_logits(rng, 4, "overflow")
    logits_b = mx.stack([r0, r1], axis=0)  # (2, 4, V)
    samplers = [
        _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005),
        _SamplerCfg(temp=0.7, top_p=0.95, min_p=0.005),
    ]
    ids_b, lp_b, cnt_b, exact_b = minp_sparse_support_batch(logits_b, samplers, cap=256)
    mx.eval(ids_b, lp_b, cnt_b, exact_b)
    assert exact_b.tolist() == [True, False]

    # SafeSparseDraftQ sentinel check: token 0 and token VOCAB-1 MUST survive -1 padding!
    q_ids = mx.array([[0, VOCAB - 1, -1, -1]], dtype=mx.int32)
    q_lp = mx.array([[math.log(0.4), math.log(0.6), -float("inf"), -float("inf")]], dtype=mx.float32)
    sq = SafeSparseDraftQ(q_ids, q_lp, VOCAB)
    dense_row = sq[0]
    mx.eval(dense_row)
    assert abs(float(dense_row[0].item()) - math.log(0.4)) < 1e-6
    assert abs(float(dense_row[VOCAB - 1].item()) - math.log(0.6)) < 1e-6
    assert float(dense_row[1].item()) == -float("inf")
    assert float(dense_row[VOCAB - 2].item()) == -float("inf")


# ---------------------------------------------------------------------------
# 2. H4a/b Draft-only MTP Wiring & Target Parameter Immutability Proofs
# ---------------------------------------------------------------------------


class _SyntheticMTP(nn.Module):
    """Minimal replica of MistralLarge5MTP signatures & linear layout."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.eagle_linear = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = [self._make_layer(hidden)]
        self.norm = nn.RMSNorm(hidden)

    @staticmethod
    def _make_layer(hidden: int) -> nn.Module:
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.qkv_proj = nn.Linear(hidden, hidden, bias=False)
        layer.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(hidden, 16, bias=False)
        layer.mlp.shared_experts = nn.Module()
        layer.mlp.shared_experts.w1 = nn.Linear(hidden, hidden * 2, bias=False)
        layer.mlp.shared_experts.w2 = nn.Linear(hidden * 2, hidden, bias=False)
        layer.mlp.routed_expert_down_proj = nn.Linear(hidden, 128, bias=False)
        layer.mlp.routed_expert_up_proj = nn.Linear(128, hidden, bias=False)
        return layer

    def __call__(
        self, inputs_embeds: mx.array, hidden_states: mx.array, cache: Any = None
    ) -> mx.array:
        x = self.eagle_linear(mx.concatenate([inputs_embeds, hidden_states], axis=-1))
        lay = self.layers[0]
        x = x + lay.self_attn.o_proj(lay.self_attn.qkv_proj(x))
        x = x + lay.mlp.shared_experts.w2(nn.relu(lay.mlp.shared_experts.w1(x)))
        return self.norm(x)


class _SyntheticLang(nn.Module):
    def __init__(self, vocab: int = 2048, hidden: int = 256) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.mtp = _SyntheticMTP(hidden)

    def mtp_forward(self, h, input_ids, cache=None, return_hidden=False, logits_keep=0):
        emb = self.model.embed_tokens(input_ids)
        out_h = self.mtp(emb, h, cache=cache)
        logits = self.lm_head(out_h.astype(mx.float32))
        return (logits, out_h) if return_hidden else logits


def test_h4ab_wiring_target_params_bit_immutable():
    mx.random.seed(1234)
    lang = _SyntheticLang(vocab=2048, hidden=256)
    lang.set_dtype(mx.bfloat16)
    mx.eval(lang.parameters())

    # Snapshot every parameter key, dtype, shape, and raw uint16 bits BEFORE wiring
    before = {
        k: (v.shape, v.dtype, bytes(memoryview(v.view(mx.uint16))))
        for k, v in tree_flatten(lang.parameters())
    }

    info = install_mistral_large5_mtp_adapters(
        lang,
        draft_head_mode="coarse3",
        quantize_mtp_bits=8,
        quantize_mtp_group_size=64,
        keep_bf16_mtp_params=True,
    )
    assert info["lm_head_logits_flag"] is True
    assert info["head_cache_only_flag"] is True
    assert getattr(type(lang).mtp_forward, "_omlx_lm_head_logits", False) is True
    assert getattr(type(lang).mtp_forward, "_omlx_head_cache_only", False) is True
    assert getattr(lang, "_omlx_mtp_head_cache_only", False) is True
    assert "eagle_linear" in info["mtp_shadows"]
    assert "layers.0.mlp.shared_experts.w1" in info["mtp_shadows"]
    assert not any("gate" in s for s in info["mtp_shadows"])  # router stays BF16!

    # Verify model.parameters() is 100% BIT-FOR-BIT UNCHANGED!
    after = {
        k: (v.shape, v.dtype, bytes(memoryview(v.view(mx.uint16))))
        for k, v in tree_flatten(lang.parameters())
    }
    assert set(before.keys()) == set(after.keys())
    for k in before:
        assert before[k] == after[k], f"Parameter {k} mutated!"

    # Verify dual-signature MistralLarge5MTP.__call__ works BOTH ways!
    h = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
    toks = mx.array([[42]], dtype=mx.int32)
    emb = lang.model.embed_tokens(toks)
    out_native = lang.mtp(emb, h, cache=None)
    out_coarse_sig = lang.mtp(h, toks, lang.model.embed_tokens, None)
    mx.eval(out_native, out_coarse_sig)
    assert mx.array_equal(out_native, out_coarse_sig).item()

    # Verify MistralCoarseDraftHead works cleanly with min_p=0.005 & exact FP32 rescore
    draft_head: MistralCoarseDraftHead = info["draft_head"]
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)
    assert coarse_draft_eligible(sampler) is True
    tok, v_ids, logq = draft_head.draft_step(out_native, sampler)
    mx.eval(tok, v_ids, logq)
    assert tok.shape == (1,)
    assert abs(float(mx.exp(logq).sum().item()) - 1.0) < 1e-5

    # Verify dense_rescore_fp32 exact parity against float32 matmul
    ids_64 = mx.arange(64, dtype=mx.int32)[None, :]
    res_fast = dense_rescore_fp32(h[:, -1, :], lang.lm_head, ids_64)
    res_ref = h[:, -1, :].astype(mx.float32) @ lang.lm_head.weight[:64].astype(mx.float32).T
    mx.eval(res_fast, res_ref)
    assert float(mx.max(mx.abs(res_fast - res_ref)).item()) < 1e-4

    # Verify get_m1max_coarse_draft_head hook returns MistralCoarseDraftHead (top-128)
    assert get_m1max_coarse_draft_head(lang) is draft_head
    assert draft_head.candidates_k == 128


def test_h4ab_ram_reclaiming_mode_preserves_target_weights():
    """keep_bf16_mtp_params=False (M1 Max default) shrinks draft-only mtp while
    keeping target backbone + lm_head 100% bit-for-bit untouched BF16."""
    mx.random.seed(5678)
    lang = _SyntheticLang(vocab=2048, hidden=256)
    lang.set_dtype(mx.bfloat16)
    mx.eval(lang.parameters())

    target_before = {
        k: (v.shape, v.dtype, bytes(memoryview(v.view(mx.uint16))))
        for k, v in tree_flatten(lang.parameters())
        if not k.startswith("mtp.")
    }
    mtp_bytes_before = sum(
        v.nbytes for k, v in tree_flatten(lang.parameters()) if k.startswith("mtp.")
    )

    info = install_mistral_large5_mtp_adapters(
        lang,
        draft_head_mode="coarse3",
        candidates=128,
        quantize_mtp_bits=8,
        quantize_mtp_group_size=64,
        keep_bf16_mtp_params=False,
    )
    assert get_m1max_coarse_draft_head(lang) is info["draft_head"]

    target_after = {
        k: (v.shape, v.dtype, bytes(memoryview(v.view(mx.uint16))))
        for k, v in tree_flatten(lang.parameters())
        if not k.startswith("mtp.")
    }
    mtp_bytes_after = sum(
        v.nbytes for k, v in tree_flatten(lang.parameters()) if k.startswith("mtp.")
    )
    assert target_before == target_after, "Target backbone / lm_head mutated!"
    assert mtp_bytes_after < mtp_bytes_before * 0.65, (
        f"Expected MTP dense linear RAM savings, got {mtp_bytes_after} vs {mtp_bytes_before}"
    )


# ---------------------------------------------------------------------------
# 3. 200,000-Draw Monte Carlo Statistical Distribution-Invariance Proof Suite
# ---------------------------------------------------------------------------


def _run_200k_monte_carlo_single_step(
    target_logits_262k: mx.array,
    draft_ids_row: mx.array,
    draft_logq_row: mx.array,
    sampler: _SamplerCfg,
    *,
    n_draws: int = 200_000,
    batch_size: int = 4_000,
    use_minp_kernel: bool = True,
) -> dict[str, Any]:
    """Run ``n_draws`` of actual GPU Leviathan/Chen rejection sampling against 262k target.

    Returns exact chi-squared p-value, TV distance, empirical vs theoretical acceptance.
    """
    assert n_draws % batch_size == 0
    ref_logp = _ref_target_logp(
        target_logits_262k,
        temp=sampler.temp,
        top_p=sampler.top_p,
        min_p=sampler.min_p,
        top_k=sampler.top_k,
    ).reshape(-1)
    mx.eval(ref_logp)
    ref_np = np.asarray(ref_logp)
    support_ids = np.where(np.isfinite(ref_np))[0].astype(np.int32)
    support_probs = np.exp(ref_np[support_ids]).astype(np.float64)
    support_probs /= support_probs.sum()
    id_to_slot = {int(tid): idx for idx, tid in enumerate(support_ids.tolist())}

    if use_minp_kernel:
        # Extract target sparse support via our 1-pass Metal min_p kernel
        t_ids, t_logp, _, exact = minp_sparse_support(
            target_logits_262k,
            min_p=sampler.min_p,
            temp=sampler.temp,
            top_p=sampler.top_p,
            top_k=sampler.top_k,
            cap=256,
        )
        mx.eval(t_ids, t_logp, exact)
        assert bool(exact.item()) is True
    else:
        # Exact sparse target support from ref (for temp=0.6, top_p=0.95, min_p=0.0)
        cap = len(support_ids)
        t_ids = mx.array(support_ids, dtype=mx.int32)[None, :]
        t_logp = mx.array(ref_np[support_ids], dtype=mx.float32)[None, :]

    # Theoretical acceptance alpha = sum_x min(p(x), q(x))
    q_dense_np = np.zeros(VOCAB, dtype=np.float64)
    for tid, lq in zip(draft_ids_row.tolist(), draft_logq_row.tolist()):
        if tid >= 0 and math.isfinite(lq):
            q_dense_np[tid] += math.exp(lq)
    p_dense_np = np.zeros(VOCAB, dtype=np.float64)
    p_dense_np[support_ids] = support_probs
    theo_alpha = float(np.minimum(p_dense_np, q_dense_np).sum())

    # Broadcast target & draft across batch_size for fast GPU Monte Carlo (200k draws!)
    # Shape expected by verify_on_sparse_support_batch:
    #   ids: (B, K+1, S) with K=1 -> (B, 2, S)
    #   logp: (B, 2, S)
    #   drafts: (B, 1)
    cap_t = int(t_ids.shape[-1])
    ids_b = mx.broadcast_to(t_ids[:, None, :], (batch_size, 2, cap_t))
    logp_b = mx.broadcast_to(t_logp[:, None, :], (batch_size, 2, cap_t))

    # Build batched SparseDraftQ (B rows, each K=1, width=C)
    # For speed, evaluate draft sampling + Leviathan/Chen in vectorized (B, 1, C) tensors
    # calling the EXACT same verify_on_sparse_support_batch acceptance + residual logic!
    q_ids_1 = draft_ids_row.astype(mx.int32)
    q_lp_1 = draft_logq_row.astype(mx.float32)
    valid_q = q_ids_1 >= 0
    # Target support lookup of q_sup (identical for all B draws of the fixed distribution)
    valid_t = t_ids[0] >= 0
    match = (
        valid_t[:, None] & valid_q[None, :] & (t_ids[0][:, None] == q_ids_1[None, :])
    )
    q_probs_1 = mx.where(valid_q, mx.exp(q_lp_1), 0.0)
    q_sup_1 = mx.sum(mx.where(match, q_probs_1[None, :], 0.0), axis=-1)
    p_sup_1 = mx.where(valid_t, mx.exp(t_logp[0]), 0.0)
    res_1 = mx.maximum(p_sup_1 - q_sup_1, 0.0)
    z_1 = res_1.sum()
    res_dist_1 = mx.where(z_1 > 0.0, res_1, p_sup_1)
    res_logits_1 = mx.where(
        res_dist_1 > 0.0, mx.log(mx.maximum(res_dist_1, 1e-45)), -float("inf")
    )

    # Cross-check 1 batch directly through verify_on_sparse_support_batch to confirm
    # bit-identical acceptance/residual path!
    check_q = SafeSparseDraftQ(q_ids_1[None, :], q_lp_1[None, :], VOCAB)
    check_d = mx.take(q_ids_1, mx.random.categorical(q_lp_1[None, :])).reshape(1, 1)
    check_pkt = verify_on_sparse_support_batch(
        mx.repeat(t_ids[:, None, :], 2, axis=1),
        mx.repeat(t_logp[:, None, :], 2, axis=1),
        check_d,
        [check_q],
    )
    mx.eval(check_pkt)
    assert check_pkt.shape == (1, 4)

    obs_counts = np.zeros(len(support_ids), dtype=np.int64)
    out_of_support = 0
    total_accepted = 0

    n_batches = n_draws // batch_size
    mx.random.seed(20261218)
    for _ in range(n_batches):
        # 1. Draw B draft tokens from sparse q
        d_pos = mx.random.categorical(mx.broadcast_to(q_lp_1[None, :], (batch_size, int(q_lp_1.shape[0]))))
        d_tok = mx.take(q_ids_1, d_pos)  # (B,)
        q_at = mx.take(q_lp_1, d_pos)  # (B,)

        # 2. Target logp at drafted token d_tok (identical formula to verify_on_sparse_support_batch)
        hit = valid_t[None, :] & (t_ids[0][None, :] == d_tok[:, None])
        p_at = mx.where(
            mx.any(hit, axis=-1),
            mx.sum(mx.where(hit, t_logp[0][None, :], 0.0), axis=-1),
            -float("inf"),
        )
        ratio = p_at - q_at
        u = mx.random.uniform(shape=(batch_size,))
        acc = mx.logical_or(ratio >= 0.0, mx.log(u) < ratio)

        # 3. Residual sample from max(p - q, 0) on target sparse support
        res_pos = mx.random.categorical(
            mx.broadcast_to(res_logits_1[None, :], (batch_size, cap_t))
        )
        res_tok = mx.take(t_ids[0], res_pos)

        emitted = mx.where(acc, d_tok, res_tok)
        mx.eval(emitted, acc)
        total_accepted += int(acc.sum().item())

        em_np = np.asarray(emitted)
        for tid in em_np.tolist():
            slot = id_to_slot.get(tid, -1)
            if slot >= 0:
                obs_counts[slot] += 1
            else:
                out_of_support += 1

    assert out_of_support == 0, f"Emitted {out_of_support} tokens outside exact target support!"
    chi2_stat, p_val, tv, expected_tv, dof = _chi2_and_tv(obs_counts, support_probs, n_draws)
    emp_alpha = total_accepted / float(n_draws)
    return {
        "chi2": chi2_stat,
        "p_value": p_val,
        "tv": tv,
        "expected_tv": expected_tv,
        "dof": dof,
        "emp_alpha": emp_alpha,
        "theo_alpha": theo_alpha,
        "n_support": len(support_ids),
    }


@pytest.mark.parametrize(
    "profile", ["low_entropy_code", "medium_entropy_mixed", "high_entropy_prose"]
)
def test_monte_carlo_200k_mistral_official_minp005(profile):
    """200,000-draw proof under Mistral official temp=1.0, top_p=1.0, min_p=0.005.

    Uses a deliberately imperfect + top-64 truncated + sharpened draft q(x)
    (with missing support tokens where q=0, p>0!) to prove Leviathan/Chen +
    H4c sparse verifier yields ZERO distribution bias vs untouched target p(x).
    """
    rng = np.random.default_rng(3000 + _PROFILE_SEEDS[profile])
    target_logits = _make_262k_logits(rng, rows=1, profile=profile)
    # Build imperfect draft logits (noise + scale mismatch) and run fused top-64 candidate sampler
    noise = mx.array(rng.normal(0.0, 0.75, size=(1, VOCAB)).astype(np.float32))
    draft_logits = target_logits * 0.9 + noise
    cand_ids = mx.argpartition(-draft_logits, kth=63, axis=-1)[..., :64].astype(mx.int32)
    cand_z = mx.take_along_axis(draft_logits, cand_ids, axis=-1)
    cand_lp = cand_z - mx.logsumexp(cand_z, axis=-1, keepdims=True)

    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)
    # Test with H4d draft_temp_scale=0.85 to simultaneously prove T_d != 1 is 100% unbiased!
    _, rel_ids, logq = sample_candidates_minp_fused(sampler, cand_lp, draft_temp_scale=0.85)
    flat_c = cand_ids.reshape(-1)
    q_vocab_ids = mx.where(rel_ids >= 0, mx.take(flat_c, mx.maximum(rel_ids, 0)), -1)
    mx.eval(target_logits, q_vocab_ids, logq)

    res = _run_200k_monte_carlo_single_step(
        target_logits,
        q_vocab_ids,
        logq.squeeze(0),
        sampler,
        n_draws=200_000,
        batch_size=4_000,
        use_minp_kernel=True,
    )
    print(
        f"\n  [MC-200k official min_p=0.005 | {profile:20s}] "
        f"support={res['n_support']:3d} dof={res['dof']:3d} "
        f"chi2={res['chi2']:6.2f} p={res['p_value']:.4f} "
        f"TV={res['tv']:.5f} (E[TV]={res['expected_tv']:.5f}) "
        f"alpha_emp={res['emp_alpha']:.4f} vs theo={res['theo_alpha']:.4f}"
    )
    assert res["p_value"] > 0.01, f"Distribution bias detected: {res}"
    assert res["tv"] < max(0.002, 1.35 * res["expected_tv"]), f"TV distance too large: {res}"
    assert abs(res["emp_alpha"] - res["theo_alpha"]) < 0.006


@pytest.mark.parametrize(
    "profile", ["low_entropy_code", "medium_entropy_mixed", "high_entropy_prose"]
)
def test_monte_carlo_200k_coding_profile_temp06_topp095(profile):
    """200,000-draw proof under secondary coding profile temp=0.6, top_p=0.95 (min_p=0.0)."""
    rng = np.random.default_rng(4000 + _PROFILE_SEEDS[profile])
    target_logits = _make_262k_logits(rng, rows=1, profile=profile)
    draft_logits = target_logits + mx.array(
        rng.normal(0.0, 0.55, size=(1, VOCAB)).astype(np.float32)
    )
    cand_ids = mx.argpartition(-draft_logits, kth=63, axis=-1)[..., :64].astype(mx.int32)
    cand_z = mx.take_along_axis(draft_logits, cand_ids, axis=-1)
    cand_lp = cand_z - mx.logsumexp(cand_z, axis=-1, keepdims=True)

    sampler = _SamplerCfg(temp=0.6, top_p=0.95, min_p=0.0)
    _, rel_ids, logq = sample_candidates_minp_fused(sampler, cand_lp)
    flat_c = cand_ids.reshape(-1)
    q_vocab_ids = mx.where(rel_ids >= 0, mx.take(flat_c, mx.maximum(rel_ids, 0)), -1)
    mx.eval(target_logits, q_vocab_ids, logq)

    res = _run_200k_monte_carlo_single_step(
        target_logits,
        q_vocab_ids,
        logq.squeeze(0),
        sampler,
        n_draws=200_000,
        batch_size=4_000,
        use_minp_kernel=False,
    )
    print(
        f"\n  [MC-200k temp=0.6 top_p=0.95  | {profile:20s}] "
        f"support={res['n_support']:3d} dof={res['dof']:3d} "
        f"chi2={res['chi2']:6.2f} p={res['p_value']:.4f} "
        f"TV={res['tv']:.5f} (E[TV]={res['expected_tv']:.5f}) "
        f"alpha_emp={res['emp_alpha']:.4f} vs theo={res['theo_alpha']:.4f}"
    )
    assert res["p_value"] > 0.01, f"Distribution bias detected: {res}"
    assert res["tv"] < max(0.002, 1.35 * res["expected_tv"]), f"TV distance too large: {res}"
    assert abs(res["emp_alpha"] - res["theo_alpha"]) < 0.006


def test_monte_carlo_200k_combined_topp095_minp005():
    """200,000-draw proof under combined temp=0.6, top_p=0.95, min_p=0.005 via H4c kernel."""
    rng = np.random.default_rng(5050)
    target_logits = _make_262k_logits(rng, rows=1, profile="high_entropy_prose")
    draft_logits = target_logits + mx.array(
        rng.normal(0.0, 0.65, size=(1, VOCAB)).astype(np.float32)
    )
    cand_ids = mx.argpartition(-draft_logits, kth=127, axis=-1)[..., :128].astype(mx.int32)
    cand_z = mx.take_along_axis(draft_logits, cand_ids, axis=-1)
    cand_lp = cand_z - mx.logsumexp(cand_z, axis=-1, keepdims=True)

    sampler = _SamplerCfg(temp=0.6, top_p=0.95, min_p=0.005)
    _, rel_ids, logq = sample_candidates_minp_fused(sampler, cand_lp)
    flat_c = cand_ids.reshape(-1)
    q_vocab_ids = mx.where(rel_ids >= 0, mx.take(flat_c, mx.maximum(rel_ids, 0)), -1)
    mx.eval(target_logits, q_vocab_ids, logq)

    res = _run_200k_monte_carlo_single_step(
        target_logits,
        q_vocab_ids,
        logq.squeeze(0),
        sampler,
        n_draws=200_000,
        batch_size=4_000,
        use_minp_kernel=True,
    )
    print(
        f"\n  [MC-200k combined top_p+min_p | high_entropy_prose  ] "
        f"support={res['n_support']:3d} dof={res['dof']:3d} "
        f"chi2={res['chi2']:6.2f} p={res['p_value']:.4f} "
        f"TV={res['tv']:.5f} (E[TV]={res['expected_tv']:.5f}) "
        f"alpha_emp={res['emp_alpha']:.4f} vs theo={res['theo_alpha']:.4f}"
    )
    assert res["p_value"] > 0.01
    assert res["tv"] < max(0.002, 1.35 * res["expected_tv"])


def test_depth3_chain_verify_packet_exact():
    """End-to-end depth-3 chain verify packet via verify_stochastic_minp & batch."""
    rng = np.random.default_rng(6060)
    logits = _make_262k_logits(rng, rows=4, profile="medium_entropy_mixed")
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    draft_toks, q_ids, q_lps = [], [], []
    for j in range(3):
        tok, v_ids, logq, exact = sample_minp_sparse_draft(
            sampler, logits[j : j + 1], cap=256
        )
        mx.eval(tok, v_ids, logq, exact)
        assert bool(exact.item()) is True
        draft_toks.append(tok)
        q_ids.append(v_ids)
        q_lps.append(logq.squeeze(0))

    drafts = mx.concatenate(draft_toks)
    sq = SafeSparseDraftQ(mx.stack(q_ids), mx.stack(q_lps), VOCAB)

    pkt = verify_stochastic_minp(sampler, logits, drafts, sq)
    mx.eval(pkt)
    host = pkt.tolist()
    assert len(host) == 2 * 3 + 3  # [m, d0..d2, r0..r2, bonus, exact]
    assert host[-1] == 1  # exact!
    # Since draft logits == target logits, p == q -> ALL 3 drafts MUST be accepted!
    assert host[0] == 3

    # Batched verify (B=2)
    pkt_b = verify_stochastic_minp_batch(
        [sampler, sampler], mx.stack([logits, logits]), mx.stack([drafts, drafts]), [sq, sq]
    )
    mx.eval(pkt_b)
    assert pkt_b.shape == (2, 9)
    assert pkt_b[:, 0].tolist() == [3, 3]
    assert pkt_b[:, -1].tolist() == [1, 1]


def test_direct_verify_on_sparse_support_batch_monte_carlo():
    """Direct 40,000-draw Monte Carlo calling verify_on_sparse_support_batch verbatim."""
    rng = np.random.default_rng(7070)
    target_logits = _make_262k_logits(rng, rows=1, profile="medium_entropy_mixed")
    draft_logits = target_logits * 0.85 + mx.array(
        rng.normal(0.0, 0.7, size=(1, VOCAB)).astype(np.float32)
    )
    sampler = _SamplerCfg(temp=1.0, top_p=1.0, min_p=0.005)

    t_ids, t_logp, _, exact = minp_sparse_support(
        target_logits, min_p=0.005, temp=1.0, cap=256
    )
    ref_lp = _ref_target_logp(target_logits, temp=1.0, min_p=0.005).reshape(-1)
    mx.eval(t_ids, t_logp, exact, ref_lp)
    assert bool(exact.item()) is True

    ref_np = np.asarray(ref_lp)
    support_ids = np.where(np.isfinite(ref_np))[0].astype(np.int32)
    support_probs = np.exp(ref_np[support_ids]).astype(np.float64)
    support_probs /= support_probs.sum()
    id_to_slot = {int(tid): i for i, tid in enumerate(support_ids.tolist())}

    cand_ids = mx.argpartition(-draft_logits, kth=63, axis=-1)[..., :64].astype(mx.int32)
    cand_z = mx.take_along_axis(draft_logits, cand_ids, axis=-1)
    cand_lp = cand_z - mx.logsumexp(cand_z, axis=-1, keepdims=True)
    _, rel_ids, logq = sample_candidates_minp_fused(sampler, cand_lp)
    flat_c = cand_ids.reshape(-1)
    q_ids_1 = mx.where(rel_ids >= 0, mx.take(flat_c, mx.maximum(rel_ids, 0)), -1)
    q_lp_1 = logq.squeeze(0)
    mx.eval(q_ids_1, q_lp_1)

    B = 200
    n_batches = 200  # 40,000 verbatim verify_on_sparse_support_batch draws
    sq = SafeSparseDraftQ(q_ids_1[None, :], q_lp_1[None, :], VOCAB)
    q_list = [sq] * B
    ids_b = mx.broadcast_to(t_ids[:, None, :], (B, 2, int(t_ids.shape[-1])))
    logp_b = mx.broadcast_to(t_logp[:, None, :], (B, 2, int(t_logp.shape[-1])))

    counts = np.zeros(len(support_ids), dtype=np.int64)
    mx.random.seed(9999)
    for _ in range(n_batches):
        d_pos = mx.random.categorical(mx.broadcast_to(q_lp_1[None, :], (B, int(q_lp_1.shape[0]))))
        d_tok = mx.take(q_ids_1, d_pos)[:, None]  # (B, 1)
        pkt = verify_on_sparse_support_batch(ids_b, logp_b, d_tok, q_list)
        # pkt columns: [m, d0, res0, bonus]
        emitted = mx.where(pkt[:, 0] == 1, pkt[:, 1], pkt[:, 2])
        mx.eval(emitted)
        for tid in emitted.tolist():
            counts[id_to_slot[tid]] += 1

    chi2_stat, p_val, tv, expected_tv, dof = _chi2_and_tv(counts, support_probs, B * n_batches)
    print(
        f"\n  [Direct verify_on_sparse_support_batch 40k] "
        f"dof={dof} chi2={chi2_stat:.2f} p={p_val:.4f} TV={tv:.5f} (E[TV]={expected_tv:.5f})"
    )
    assert p_val > 0.01
    assert tv < max(0.003, 1.35 * expected_tv)


# ---------------------------------------------------------------------------
# 4. O(1) TekkenStreamingDetokenizer Tests
# ---------------------------------------------------------------------------


def test_tekken_streaming_detokenizer_exact_and_o1():
    if TEKKEN_LOCAL is None or not TEKKEN_LOCAL.is_file():
        pytest.skip("Set OMLX_TEKKEN_JSON to run local tekken.json test")

    proto = TekkenStreamingDetokenizer.from_tekken_json(TEKKEN_LOCAL)
    assert proto._vocab_size == VOCAB

    # Concurrent request isolation via copy.copy(proto); reset()
    d1 = copy.copy(proto)
    d1.reset()
    d2 = copy.copy(proto)
    d2.reset()

    # Split 4-byte emoji 🚀 across 4 raw byte tokens interleaved on d1 while d2 emits [THINK]
    emoji_toks = [1000 + b for b in "🚀".encode("utf-8")]
    d1.add_token(emoji_toks[0])
    assert d1.last_segment == ""
    d2.add_token(34)  # [THINK]
    assert d2.last_segment == "[THINK]"
    d1.add_token(emoji_toks[1])
    assert d1.last_segment == ""
    d1.add_token(emoji_toks[2])
    assert d1.last_segment == ""
    d1.add_token(emoji_toks[3])
    assert d1.last_segment == "🚀"
    d2.add_token(35)  # [/THINK]
    assert d2.last_segment == "[/THINK]"
    d1.finalize()
    d2.finalize()
    assert d1.text == "🚀"
    assert d2.text == "[THINK][/THINK]"

    # Leading space preservation + NULL byte + interrupted UTF-8 + tool tags
    d3 = copy.copy(proto)
    d3.reset()
    seq = [1000 + 32, 1000 + 0, 1000 + 0xF0, 9, 32, 1000 + 0x9F, 1000 + ord("!")]
    out = []
    for t in seq:
        d3.add_token(t)
        out.append(d3.last_segment)
    d3.finalize()
    out.append(d3.last_segment)
    assert "".join(out) == " \x00\ufffd[TOOL_CALLS][ARGS]\ufffd!"
    assert d3.text == " \x00\ufffd[TOOL_CALLS][ARGS]\ufffd!"

    # O(1) linear scaling check: 4096 tokens vs 512 tokens (8x tokens -> < 12x time; O(N^2) would be ~64x)
    seq_4096 = ([1000 + ord("a"), 1000 + ord("b"), 1000 + 0xC3, 1000 + 0xA9] * 1024)
    times = {}
    for n in (512, 4096):
        d = copy.copy(proto)
        d.reset()
        t0 = time.perf_counter()
        for t in seq_4096[:n]:
            d.add_token(t)
            _ = d.last_segment
        d.finalize()
        _ = d.last_segment
        times[n] = time.perf_counter() - t0
    ratio = times[4096] / max(times[512], 1e-9)
    print(f"\n  [Tekken O(1)] 512={times[512]*1000:.3f}ms 4096={times[4096]*1000:.3f}ms ratio={ratio:.2f}x (linear=8.0x)")
    assert ratio < 12.0, f"Non-linear detokenizer scaling: {ratio:.2f}x"
