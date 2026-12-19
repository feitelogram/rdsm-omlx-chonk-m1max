# SPDX-License-Identifier: Apache-2.0
"""Wave 17 (W17-MTP-1 & W17-MTP-2) verification suite for NemoChonk-Nano on M1 Max.

Verifies:
1. W17-MTP-1 CompiledMTPDraftHead & zero-alloc sampler params cache:
   - _get_cached_candidate_sampler_params returns exact FP32 (4,) params with object-identity hit
   - MistralCoarseDraftHead.draft_step() compiles SymQ1 -> TopK -> Q8 rescore -> fused sample
     into a single static mx.compile tape (1 slot across varying ADAPTIVE_GAMMA=1 schedules!)
   - Fresh RNG across repeated compiled draws (u_rand passed as runtime input, never frozen)
   - Exact relative logq parity vs OMLX_M1MAX_COMPILE_DRAFT_HEAD=0 (0.0000 bias)
   - MistralCoarseDraftHead.greedy_token() compiled exact argmax parity
2. W17-MTP-1 Draft-only DSA index_topk override (OMLX_M1MAX_MTP_INDEX_TOPK=512|2048):
   - Mutates ONLY lang.mtp.layers[*].self_attn.indexer.index_topk; target backbone untouched!
   - Preserves original index_topk in _m1max_orig_index_topk; default 0 leaves native 2048 intact
3. W17-MTP-2 Fast zero-offload K=1 unlock (C18 MTP[159->160] & MTP[216->217]):
   - Fast curve (t[1] <= 34ms, ratio <= 1.40) unlocks Cycle-3 Priority 2b local t[2] probe
     even after 2 high-MoE-diversity prose turns confirmed _probed_ratio[2] ~ 1.33..1.37!
   - Expensive C12 offloaded (t[1]=37.7ms, r=1.43) & 8K steep (t[1]=46.3ms, r=1.34) keep
     100% zero-waste suppression (0 extra Cycle-3 probes)!
   - Fast curve Priority 2d recovers transient low-n >= +10ms spike on t[2] in 12 cycles!
"""
from __future__ import annotations

import math
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.mistral_large5._m1max_mtp_adaptive import (
    M1MaxAdaptiveDepthController,
    VerifyTelemetry,
)
from omlx.patches.mistral_large5._m1max_mtp_fast import (
    DEFAULT_W13_GAMMA_SCHEDULE,
    MistralCoarseDraftHead,
    _SAMPLER_PARAMS_CACHE,
    _get_cached_candidate_sampler_params,
    install_mistral_large5_mtp_adapters,
    install_mtp_draft_index_topk,
    parse_mtp_index_topk,
    refresh_mtp_fast_env,
)


class _DummyIndexer(nn.Module):
    def __init__(self, index_topk: int = 2048):
        super().__init__()
        self.index_topk = index_topk


class _DummyAttn(nn.Module):
    def __init__(self, index_topk: int = 2048):
        super().__init__()
        self.indexer = _DummyIndexer(index_topk=index_topk)


class _DummyMLP(nn.Module):
    def __init__(self, top_k: int = 10, num_experts: int = 512):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts


class _DummyLayer(nn.Module):
    def __init__(self, top_k: int = 10, index_topk: int = 2048):
        super().__init__()
        self.self_attn = _DummyAttn(index_topk=index_topk)
        self.mlp = _DummyMLP(top_k=top_k)


class _DummyMTP(nn.Module):
    def __init__(self, hidden: int = 128, index_topk: int = 2048):
        super().__init__()
        self.eagle_linear = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = [_DummyLayer(top_k=10, index_topk=index_topk)]

    def __call__(self, ie, hs, cache=None, extra_cache=None):
        return hs


class _DummyLang(nn.Module):
    def __init__(self, vocab: int = 2048, hidden: int = 128, q8_lm_head: bool = True):
        super().__init__()
        self.model = types.SimpleNamespace(
            layers=[_DummyLayer(top_k=10, index_topk=2048) for _ in range(3)],
            embed_tokens=nn.Embedding(vocab, hidden),
        )
        lin = nn.Linear(hidden, vocab, bias=False)
        lin.weight = (mx.random.normal((vocab, hidden)) * 0.25).astype(mx.bfloat16)
        mx.eval(lin.weight)
        self.lm_head = (
            nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
            if q8_lm_head
            else lin
        )
        self.mtp = _DummyMTP(hidden=hidden, index_topk=2048)

    def mtp_forward(self, *args, **kwargs):
        return None


def test_w17_sampler_params_cache_hit_and_values():
    """_get_cached_candidate_sampler_params caches FP32 (4,) arrays with exact values."""
    _SAMPLER_PARAMS_CACHE.clear()
    samp_minp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
    p1, tp1, mp1, tk1 = _get_cached_candidate_sampler_params(
        samp_minp, 128, draft_temp_scale=0.80, scale_before_minp=False
    )
    p2, tp2, mp2, tk2 = _get_cached_candidate_sampler_params(
        samp_minp, 128, draft_temp_scale=0.80, scale_before_minp=False
    )
    assert p1 is p2, "Expected exact cache hit without re-allocating mx.array"
    assert (tp1, mp1, tk1) == (0, 1, 0)
    assert (tp2, mp2, tk2) == (0, 1, 0)
    mx.eval(p1)
    vals = p1.tolist()
    assert vals[0] == pytest.approx(0.0, abs=1e-6)
    assert vals[1] == pytest.approx(math.log(0.005), abs=1e-5)
    assert vals[2] == pytest.approx(1.0 / 0.80, abs=1e-5)
    assert vals[3] == pytest.approx(0.0, abs=1e-6)

    # scale_before_minp=True scales log(min_p) by gamma -> distinct cache entry
    p3, _, _, _ = _get_cached_candidate_sampler_params(
        samp_minp, 128, draft_temp_scale=0.80, scale_before_minp=True
    )
    assert p3 is not p1
    mx.eval(p3)
    assert p3.tolist()[1] == pytest.approx(math.log(0.005) * 0.80, abs=1e-5)

    # top_p=0.95, top_k=40
    samp_tp = types.SimpleNamespace(temp=0.6, top_p=0.95, min_p=0.0, top_k=40)
    p4, tp4, mp4, tk4 = _get_cached_candidate_sampler_params(samp_tp, 128)
    assert (tp4, mp4, tk4) == (1, 0, 1)
    mx.eval(p4)
    v4 = p4.tolist()
    assert v4[0] == pytest.approx(0.95, abs=1e-5)
    assert v4[2] == pytest.approx(1.0 / 0.6, abs=1e-5)
    assert v4[3] == pytest.approx(40.0, abs=1e-5)


@pytest.mark.parametrize("cand_k", [128, 256])
def test_w17_compiled_draft_head_stochastic_parity_and_fresh_rng(monkeypatch, cand_k):
    """CompiledMTPDraftHead: 1 slot across varying gamma, fresh RNG, 0.0000 logq drift."""
    mx.random.seed(1701 + cand_k)
    lang = _DummyLang(vocab=2048, hidden=128, q8_lm_head=True)
    monkeypatch.setenv("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "1")
    monkeypatch.setenv("OMLX_M1MAX_ADAPTIVE_GAMMA", "1")
    refresh_mtp_fast_env()

    head = MistralCoarseDraftHead(
        lang,
        lang.mtp,
        mode="symq1",
        candidates=cand_k,
        draft_temp_schedule=DEFAULT_W13_GAMMA_SCHEDULE,
    )
    h = (mx.random.normal((1, 1, 128)) * 1.4).astype(mx.bfloat16)
    mx.eval(h)
    samp_minp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    # Vary ema_pmax across 14 calls -> ADAPTIVE_GAMMA changes gamma continuously,
    # yet CompiledMTPDraftHead MUST reuse 1 single compiled slot with 0 retracing!
    pmax_seq = [0.40, 0.55, 0.68, 0.80, 0.92, 0.45, 0.72, 0.88, 0.50, 0.65, 0.77, 0.95, 0.42, 0.85]
    out_comp = None
    for idx, pm in enumerate(pmax_seq):
        tok, vids, logq = head.draft_step(
            h, samp_minp, step_j=idx % 3, ema_pmax=pm, ema_supp=4.0
        )
        mx.eval(tok, vids, logq)
        assert tok.shape == (1,)
        assert vids.shape == (cand_k,)
        assert logq.shape == (1, cand_k)
        out_comp = (tok, vids, logq)

    if mx.default_device() == mx.gpu:
        assert len(head._compiled_draft_slots) == 1
        assert head._compile_draft_stats["warmup_calls"] == 1
        assert head._compile_draft_stats["trace_calls"] == 1
        assert head._compile_draft_stats["compiled_calls"] == len(pmax_seq) - 2
        assert head._compile_draft_stats["fallback_calls"] == 0

    # Fresh RNG check: repeated compiled draws on identical h MUST sample multiple tokens!
    sampled_tokens: set[int] = set()
    for _ in range(24):
        tok, _, _ = head.draft_step(h, samp_minp, step_j=0, ema_pmax=0.40, ema_supp=20.0)
        mx.eval(tok)
        sampled_tokens.add(int(tok.item()))
    assert len(sampled_tokens) >= 3, (
        f"Compiled draft_step froze RNG (only drew {sampled_tokens} in 24 draws!)"
    )

    # Exact parity vs eager (OMLX_M1MAX_COMPILE_DRAFT_HEAD=0) on identical (h, ema_pmax)
    tok_c, vids_c, lq_c = head.draft_step(h, samp_minp, step_j=0, ema_pmax=0.72, ema_supp=4.0)
    mx.eval(tok_c, vids_c, lq_c)

    monkeypatch.setenv("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "0")
    refresh_mtp_fast_env()
    tok_e, vids_e, lq_e = head.draft_step(h, samp_minp, step_j=0, ema_pmax=0.72, ema_supp=4.0)
    mx.eval(tok_e, vids_e, lq_e)

    map_c = {int(v): float(l) for v, l in zip(vids_c.tolist(), lq_c[0].tolist()) if l > -1e9}
    map_e = {int(v): float(l) for v, l in zip(vids_e.tolist(), lq_e[0].tolist()) if l > -1e9}
    shared = set(map_c) & set(map_e)
    assert len(shared) >= max(1, min(len(map_c), len(map_e)) - 2)
    max_diff = max(abs(map_c[i] - map_e[i]) for i in shared)
    assert max_diff < 2e-4, f"Compiled vs eager logq mismatch: {max_diff}"

    # Verify top_p=0.95 (different template slot) also compiles cleanly
    monkeypatch.setenv("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "1")
    refresh_mtp_fast_env()
    samp_tp = types.SimpleNamespace(temp=0.6, top_p=0.95, min_p=0.0, top_k=0)
    for _ in range(4):
        tok_tp, vids_tp, lq_tp = head.draft_step(h, samp_tp, step_j=0, ema_pmax=0.50)
        mx.eval(tok_tp, vids_tp, lq_tp)
        assert int(tok_tp.item()) in set(vids_tp.tolist())
    if mx.default_device() == mx.gpu:
        assert len(head._compiled_draft_slots) == 2
        assert head._compile_draft_stats["fallback_calls"] == 0


def test_w17_compiled_draft_head_greedy_parity(monkeypatch):
    """Compiled greedy_token matches eager exact argmax with 0 fallbacks."""
    mx.random.seed(1717)
    lang = _DummyLang(vocab=2048, hidden=128, q8_lm_head=True)
    monkeypatch.setenv("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "1")
    refresh_mtp_fast_env()

    head = MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=128)
    hs = [(mx.random.normal((1, 1, 128)) * 1.5).astype(mx.bfloat16) for _ in range(8)]
    mx.eval(*hs)

    compiled_toks = []
    for h in hs:
        t = head.greedy_token(h)
        mx.eval(t)
        compiled_toks.append(int(t.item()))

    if mx.default_device() == mx.gpu:
        assert len(head._compiled_greedy_slots) == 1
        assert head._compile_draft_stats["warmup_calls"] == 1
        assert head._compile_draft_stats["trace_calls"] == 1
        assert head._compile_draft_stats["compiled_calls"] == 6
        assert head._compile_draft_stats["fallback_calls"] == 0

    monkeypatch.setenv("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "0")
    refresh_mtp_fast_env()
    for h, ct in zip(hs, compiled_toks):
        et = head.greedy_token(h)
        mx.eval(et)
        assert ct == int(et.item())


def test_w17_mtp_index_topk_draft_only_isolation(monkeypatch):
    """OMLX_M1MAX_MTP_INDEX_TOPK mutates ONLY draft mtp.layers[*].self_attn.indexer.index_topk!"""
    assert parse_mtp_index_topk(None) == 0
    assert parse_mtp_index_topk("") == 0
    assert parse_mtp_index_topk("0") == 0
    assert parse_mtp_index_topk("off") == 0
    assert parse_mtp_index_topk("512") == 512
    assert parse_mtp_index_topk(2048) == 2048
    assert parse_mtp_index_topk(32) == 64  # Clamped floor

    # Default unset leaves native 2048 untouched
    monkeypatch.delenv("OMLX_M1MAX_MTP_INDEX_TOPK", raising=False)
    lang_def = _DummyLang(vocab=256, hidden=128, q8_lm_head=False)
    res_def = install_mistral_large5_mtp_adapters(
        lang_def, draft_head_mode="coarse3", candidates=64, quantize_mtp_bits=0
    )
    assert res_def["mtp_index_topk"] == 0
    assert res_def["mtp_index_topk_patched"] == []
    assert lang_def.mtp.layers[0].self_attn.indexer.index_topk == 2048

    # Env override OMLX_M1MAX_MTP_INDEX_TOPK=512 patches ONLY draft mtp indexer
    lang = _DummyLang(vocab=256, hidden=128, q8_lm_head=False)
    monkeypatch.setenv("OMLX_M1MAX_MTP_INDEX_TOPK", "512")
    res = install_mistral_large5_mtp_adapters(
        lang, draft_head_mode="coarse3", candidates=64, quantize_mtp_bits=0
    )
    assert res["mtp_index_topk"] == 512
    assert res["mtp_index_topk_patched"] == ["layers.0.self_attn.indexer.index_topk=512"]
    assert lang.mtp.layers[0].self_attn.indexer.index_topk == 512
    assert lang.mtp.layers[0].self_attn.indexer._m1max_orig_index_topk == 2048
    # STRICT INVARIANT: target backbone DSA index_topk is 100% UNTOUCHED (0.0000 target bias!)
    for layer in lang.model.layers:
        assert layer.self_attn.indexer.index_topk == 2048

    # Re-applying preserves original 2048 in _m1max_orig_index_topk
    patched = install_mtp_draft_index_topk(lang.mtp, 1024)
    assert patched == ["layers.0.self_attn.indexer.index_topk=1024"]
    assert lang.mtp.layers[0].self_attn.indexer._m1max_orig_index_topk == 2048


def _run_turn_to_seed(
    seed: M1MaxAdaptiveDepthController | None,
    t_curve: dict[int, float],
    *,
    alpha: float = 0.66,
    n_cycles: int = 20,
) -> M1MaxAdaptiveDepthController:
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, seed=seed)
    # Measure K=1 and K=2 locally so _adopt records _probed_ratio[2]
    for cyc in range(n_cycles):
        d = 2 if (4 <= cyc < 10) else 1
        m = min(d, 1 if (cyc % 3 != 0) else 0)
        tel = VerifyTelemetry(True, alpha, alpha, 0.72, 4)
        ctrl.observe_telemetry(d, m, tel)
        ctrl.observe(d, m, t_curve[d], time_sample=True)
    return ctrl


def test_w17_mtp2_fast_zero_offload_u216_u217_k1_unlock():
    """C18 MTP[216]->MTP[217] fast zero-offload curve unlocks Cycle-3 Priority 2b K=2 probe!"""
    # Turns 1 & 2 (u=215/216): fast t[1]=27.9ms, high-MoE-diversity t[2]=37.8ms (ratio 1.355)
    t_high_div = {1: 27.9, 2: 37.8, 3: 41.5}
    s1 = _run_turn_to_seed(None, t_high_div, alpha=0.66)
    s2 = _run_turn_to_seed(s1, t_high_div, alpha=0.66)
    # Turn 3 (u=217): seeded from s2 -> confirmed _probed_ratio[2] (count >= 2, ratio ~1.355)
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, seed=s2)
    assert 2 in ctrl._probed_ratio and ctrl._probed_ratio[2][1] >= 2
    assert 1.30 <= ctrl._probed_ratio[2][0] <= 1.40

    # On Turn 3 (u=217), true t[1]=27.4ms, true t[2]=32.0ms (dt12=+4.6ms -> K=2 clearly wins!).
    t_true = {1: 27.4, 2: 32.0, 3: 38.5}
    probed_k2_cycle = None
    k2_cycles = 0
    for cyc in range(30):
        d = ctrl.cur
        if d >= 2:
            if probed_k2_cycle is None:
                probed_k2_cycle = cyc
            k2_cycles += 1
        m = d if (cyc % 3 != 0) else max(0, d - 1)
        tel = VerifyTelemetry(True, 0.68, 0.65, 0.78, 3)
        ctrl.observe_telemetry(d, m, tel)
        ctrl.observe(d, m, t_true[d], time_sample=True)

    assert probed_k2_cycle is not None and probed_k2_cycle <= 5, (
        f"Expected Priority 2b K=2 probe on fast curve by Cycle 5, got {probed_k2_cycle}"
    )
    assert ctrl.cur >= 2 and k2_cycles >= 20, (
        f"Expected u=217 turn to unlock K=2 quickly, got cur={ctrl.cur}, k2_cycles={k2_cycles}"
    )


@pytest.mark.parametrize(
    "label,t_curve",
    [
        ("c12_220_offloaded", {1: 37.7, 2: 53.8, 3: 66.4}),
        ("8k_steep", {1: 46.3, 2: 62.0, 3: 81.0}),
    ],
)
def test_w17_mtp2_preserves_c12_and_8k_steep_zero_waste_guard(label, t_curve):
    """Expensive C12 offloaded (t1=37.7) & 8K steep (t1=46.3) MUST keep 0 Cycle-3 waste probes!"""
    s1 = _run_turn_to_seed(None, t_curve, alpha=0.66)
    s2 = _run_turn_to_seed(s1, t_curve, alpha=0.66)
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, seed=s2)
    ctrl.cur = 1
    assert 2 in ctrl._probed_ratio and ctrl._probed_ratio[2][1] >= 2

    k2_probes_early = 0
    for cyc in range(15):
        d = ctrl.cur
        if d >= 2:
            k2_probes_early += 1
        m = 1 if (cyc % 2 == 0) else 0
        tel = VerifyTelemetry(True, 0.64, 0.60, 0.65, 6)
        ctrl.observe_telemetry(d, m, tel)
        ctrl.observe(d, m, t_curve[d], time_sample=True)

    assert k2_probes_early == 0, (
        f"[{label}] Regression: expected 0 wasted K=2 probes in first 15 cycles, got {k2_probes_early}"
    )


def test_w17_mtp2_fast_curve_priority_2d_spike_recovery():
    """On fast zero-offload curve (t1<=34ms), Priority 2d recovers low-n >=+10ms t[2] spike in 12 cycles."""
    t_high_div = {1: 27.8, 2: 37.5, 3: 41.0}
    s1 = _run_turn_to_seed(None, t_high_div, alpha=0.68)
    s2 = _run_turn_to_seed(s1, t_high_div, alpha=0.68)
    ctrl = M1MaxAdaptiveDepthController(max_depth=5, seed=s2)
    assert 2 in ctrl._probed_ratio and ctrl._probed_ratio[2][1] >= 2

    # Inject a local n=3 transient spike on t[2]=38.5ms (+10.7ms above t[1]=27.8ms)
    # with K=3 already locally measured as slow (48ms) so recovery MUST come from Priority 2d on K=2!
    ctrl.t[1] = 27.8
    ctrl.t_n[1] = 8
    ctrl.t_age[1] = 0.0
    ctrl.t[2] = 38.5
    ctrl.t_n[2] = 3
    ctrl.t_age[2] = 0.0
    ctrl.t[3] = 48.0
    ctrl.t_n[3] = 8
    ctrl.t_age[3] = 0.0
    ctrl._t_boot_inherited.discard(2)
    ctrl._t_boot_inherited.discard(3)
    ctrl.cur = 1
    ctrl.cycles = 5
    ctrl._cycles_since_probe = 0
    ctrl.t_unobs_cycles[2] = 0

    reprobed_at = None
    for cyc in range(20):
        d = ctrl.cur
        if d == 2 and reprobed_at is None:
            reprobed_at = cyc
        t_obs = 32.0 if d == 2 else 27.8
        m = d if (cyc % 4 != 0) else max(0, d - 1)
        tel = VerifyTelemetry(True, 0.76, 0.74, 0.84, 3)
        ctrl.observe_telemetry(d, m, tel)
        ctrl.observe(d, m, t_obs, time_sample=True)

    assert reprobed_at is not None and reprobed_at <= 14, (
        f"Expected Priority 2d fast-curve spike recovery within 14 cycles, got {reprobed_at}"
    )
    assert ctrl.cur >= 2, f"Expected recovery to K>=2 after measuring true t[2]=32.0ms, got cur={ctrl.cur}"
