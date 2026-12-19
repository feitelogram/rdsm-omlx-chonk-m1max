# SPDX-License-Identifier: Apache-2.0
"""Wave 12 W12-MTP test suite:
1. Non-mutating `would_queue_finish` (max_tokens + multi-token stop matcher clone safety).
2. `raw_logit_greedy_packet` 100% bit-exact parity vs `rows - logsumexp(rows)` (incl. telemetry)
   + host FP32 `select_logprobs` renormalization equivalence.
3. `can_presubmit_next_verify` full safety matrix & late-join `has_pending_verify` guard.
4. Strict 0-host-sync trap on `presubmit_next_verify` + 100% bit-exact greedy pipelined vs
   sequential token stream + exact inter-sync `compute_pipelined_cycle_ms` controller timing.
"""

from __future__ import annotations

import time
from collections import deque
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adaptive
from omlx.patches.mistral_large5 import _m1max_mtp_fast as fast
from omlx.patches.mistral_large5 import _m1max_mtp_pipeline as pipe


class _MockStopMatcher:
    """Minimal stop-sequence matcher supporting copy.copy() like mlx_lm's token matcher."""

    def __init__(self, stop_seq: list[int], matched: int = 0) -> None:
        self.stop_seq = list(stop_seq)
        self.matched = int(matched)

    def advance(self, token_id: int) -> bool:
        if token_id == self.stop_seq[self.matched]:
            self.matched += 1
            if self.matched >= len(self.stop_seq):
                return True
        else:
            self.matched = 1 if token_id == self.stop_seq[0] else 0
        return False


def _make_mock_batch(*, num_tokens: int = 10, max_tokens: int = 20, stop_seq=(99, 100)):
    return SimpleNamespace(
        uids=[1],
        _num_tokens=[num_tokens],
        max_tokens=[max_tokens],
        _matchers=[_MockStopMatcher(list(stop_seq))],
        model=None,
        prompt_cache=[],
    )


def test_w12_would_queue_finish_non_mutating_max_tokens_and_stop():
    # 1. max_tokens boundary
    gb = _make_mock_batch(num_tokens=18, max_tokens=20, stop_seq=(99, 100))
    st = SimpleNamespace(queue=deque([(1, None, "draft"), (2, None, "bonus")]))
    assert pipe.would_queue_finish(gb, st) is True
    assert gb._matchers[0].matched == 0  # Non-mutating!

    # 2. Not at max_tokens, no stop
    gb2 = _make_mock_batch(num_tokens=10, max_tokens=20, stop_seq=(99, 100))
    st2 = SimpleNamespace(queue=deque([(99, None, "draft"), (5, None, "verify")]))
    assert pipe.would_queue_finish(gb2, st2) is False
    assert gb2._matchers[0].matched == 0  # Non-mutating even after partial match!

    # 3. Multi-token stop sequence hit inside queue -> True, matcher untouched!
    st3 = SimpleNamespace(queue=deque([(99, None, "draft"), (100, None, "bonus")]))
    assert pipe.would_queue_finish(gb2, st3) is True
    assert gb2._matchers[0].matched == 0


@pytest.mark.parametrize("k_depth", [1, 2, 3, 4])
def test_w12_raw_logit_greedy_packet_bit_exact_vs_combined_lp(k_depth):
    mx.random.seed(1200 + k_depth)
    vocab = 8192
    rows = mx.random.normal((k_depth + 1, vocab), dtype=mx.float32) * 2.5
    targets_ref = mx.argmax(rows, axis=-1).astype(mx.int32)
    # Mix some matching drafts and a reject
    drafts = targets_ref[:k_depth]
    if k_depth >= 2:
        drafts = mx.concatenate([drafts[:-1], mx.array([(int(drafts[-1].item()) + 1) % vocab], dtype=mx.int32)])
    mx.eval(rows, drafts)

    # Old path: full (K+1, V) combined_lp = rows - logsumexp(rows)
    combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    targets_old = mx.argmax(combined_lp, axis=-1).astype(mx.int32)
    matches_old = (targets_old[:k_depth] == drafts).astype(mx.int32)
    m_old = mx.cumprod(matches_old).sum().reshape(1)
    tel_old = adaptive.extract_dense_verify_telemetry(combined_lp, m_old, k_depth, temp=0.0)
    pkt_old = mx.concatenate([m_old, targets_old, drafts, tel_old])

    # New W12-MTP-C path: raw FP32 rows directly (0 full-vocab logsumexp!)
    pkt_new = pipe.raw_logit_greedy_packet(rows, drafts, with_telemetry=True)
    mx.eval(pkt_old, pkt_new)
    assert mx.array_equal(pkt_old, pkt_new).item()

    # Verify host FP32 logprob renormalization equivalence (mirrors omlx/utils/sampling.py:877)
    r0 = np.asarray(rows[0]).astype(np.float32)
    lp0 = np.asarray(combined_lp[0]).astype(np.float32)
    norm_r0 = r0 - (r0.max() + np.log(np.exp(r0 - r0.max()).sum()))
    norm_lp0 = lp0 - (lp0.max() + np.log(np.exp(lp0 - lp0.max()).sum()))
    assert float(np.max(np.abs(norm_r0 - norm_lp0))) < 1e-5


def test_w12_can_presubmit_safety_matrix_and_env_toggle(monkeypatch):
    gb = _make_mock_batch(num_tokens=5, max_tokens=50, stop_seq=(999,))
    st = SimpleNamespace(
        next_main=mx.array([10], dtype=mx.uint32),
        drafts=mx.array([11, 12], dtype=mx.uint32),
        queue=deque([(10, None, "verify"), (11, None, "draft")]),
        boundary_emit_pending=False,
    )
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    kwargs = dict(
        procs=None,
        sync=None,
        drafter=None,
        sampler=sampler,
        is_greedy=False,
        vocab_size=262_144,
        final_cycle=False,
        has_stop_strings=False,
    )
    assert pipe.can_presubmit_next_verify(gb, st, **kwargs) is True

    # Env disable
    monkeypatch.setenv("OMLX_M1MAX_PIPELINED_VERIFY", "0")
    assert pipe.can_presubmit_next_verify(gb, st, **kwargs) is False
    monkeypatch.setenv("OMLX_M1MAX_PIPELINED_VERIFY", "1")

    # Safety rejections
    assert pipe.can_presubmit_next_verify(gb, st, **{**kwargs, "final_cycle": True}) is False
    assert pipe.can_presubmit_next_verify(gb, st, **{**kwargs, "has_stop_strings": True}) is False
    assert pipe.can_presubmit_next_verify(gb, st, **{**kwargs, "procs": [object()]}) is False
    assert pipe.can_presubmit_next_verify(gb, st, **{**kwargs, "sync": object()}) is False
    assert pipe.can_presubmit_next_verify(gb, st, **{**kwargs, "drafter": object()}) is False

    gb_multi = _make_mock_batch(num_tokens=5, max_tokens=50)
    gb_multi.uids = [1, 2]
    assert pipe.can_presubmit_next_verify(gb_multi, st, **kwargs) is False

    # Late-join guard when pending verify exists
    st._m1max_pending_verify = object()
    assert pipe.has_pending_verify(st) is True
    assert pipe.can_presubmit_next_verify(gb, st, **kwargs) is False
    pipe.clear_pending_verify(st)
    assert pipe.has_pending_verify(st) is False


def test_w12_presubmit_zero_host_sync_and_bit_exact_pipelined_loop(monkeypatch):
    mx.random.seed(1222)
    vocab, dim, k = 4096, 256, 2
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.4
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    emb = nn.Embedding(vocab, dim)
    emb.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.2
    w_blk = mx.random.normal((dim, dim), dtype=mx.bfloat16) * 0.05
    mx.eval(qlin.parameters(), emb.weight, w_blk)

    class _MockMTP(nn.Module):
        def __call__(self, e, h, cache=None):
            return (e + h) * mx.array(0.5, dtype=mx.bfloat16)

    lang = SimpleNamespace(lm_head=qlin, model=SimpleNamespace(embed_tokens=emb), mtp=_MockMTP())
    coarse = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=128)
    sampler_greedy = SimpleNamespace(temp=0.0, top_p=1.0, min_p=0.0, top_k=0)

    def _call_backbone(model, inp, cache, *, n_confirmed=1, capture_layer_ids=None):
        h = emb(inp)
        h = h + (h @ w_blk)
        logits = qlin(h).astype(mx.float32)
        return logits, h, None, None

    # 1. Strict 0-host-sync trap during presubmit_next_verify!
    gb = _make_mock_batch(num_tokens=2, max_tokens=50, stop_seq=(99999,))
    gb.model = lang
    st = SimpleNamespace(
        next_main=mx.array([7], dtype=mx.uint32),
        drafts=mx.array([8, 9], dtype=mx.uint32),
        draft_accept_lps=None,
        copy_drafts=False,
        controller=adaptive.M1MaxAdaptiveDepthController(max_depth=3, base_depth=2),
        queue=deque([(7, None, "init")]),
    )
    # Warm compile once
    _ = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_call_backbone, sampler=sampler_greedy, is_greedy=True, prev_sync_t0=time.perf_counter()
    )
    mx.eval(pipe.take_pending_verify(st).packet_arr)

    orig_eval, orig_sync, orig_async = mx.eval, mx.synchronize, mx.async_eval
    async_calls = 0

    def _forbid(*a, **kw):
        raise AssertionError("Blocking host sync inside presubmit_next_verify!")

    def _count_async(*a, **kw):
        nonlocal async_calls
        async_calls += 1
        return orig_async(*a, **kw)

    monkeypatch.setattr(mx, "eval", _forbid)
    monkeypatch.setattr(mx, "synchronize", _forbid)
    monkeypatch.setattr(mx, "async_eval", _count_async)
    t_prev = time.perf_counter()
    pend = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_call_backbone, sampler=sampler_greedy, is_greedy=True, prev_sync_t0=t_prev
    )
    monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(mx, "synchronize", orig_sync)
    monkeypatch.setattr(mx, "async_eval", orig_async)
    assert async_calls == 1
    assert pipe.has_pending_verify(st) is True
    popped = pipe.take_pending_verify(st)
    assert popped is pend and pipe.has_pending_verify(st) is False
    mx.eval(popped.packet_arr)
    cyc_ms = pipe.compute_pipelined_cycle_ms(popped, time.perf_counter(), fallback_ms=1.0)
    assert cyc_ms > 0.0

    # 2. 10-cycle bit-exact greedy equivalence: sequential vs pipelined!
    def _run_greedy_loop(pipelined: bool) -> list[int]:
        gb_l = _make_mock_batch(num_tokens=1, max_tokens=100, stop_seq=(99999,))
        gb_l.model = lang
        st_l = SimpleNamespace(
            next_main=mx.array([15], dtype=mx.uint32),
            drafts=mx.array([20, 21], dtype=mx.uint32),
            draft_accept_lps=None,
            copy_drafts=False,
            controller=adaptive.M1MaxAdaptiveDepthController(max_depth=3, base_depth=2),
            queue=deque([(15, None, "init")]),
        )
        emitted: list[int] = []
        for cyc in range(10):
            p = pipe.take_pending_verify(st_l) if pipelined else None
            if p is not None:
                logits, h, _, _ = p.verify_result
                pkt = p.packet_arr
            else:
                inp = mx.concatenate([st_l.next_main, st_l.drafts])
                logits, h, _, _ = _call_backbone(lang, inp[None, :], [])
                pkt = pipe.raw_logit_greedy_packet(logits[0], st_l.drafts, with_telemetry=True)
            host = pkt.tolist()
            host, tel = adaptive.unpack_trailing_telemetry(host, exact=True)
            m = int(host[0])
            t_ids = host[1 : k + 2]
            d_ids = host[k + 2 :]
            emit_last = t_ids[m]
            cyc_emits = [int(d) for d in d_ids[:m]] + [int(emit_last)]
            emitted.extend(cyc_emits)
            st_l.queue = deque([(tok, None, "emit") for tok in cyc_emits])
            comm = mx.array(cyc_emits, dtype=mx.uint32)
            st_l.next_main = comm[-1:]
            src, hh = coarse.hidden(h[:, : m + 1], comm.reshape(1, -1), cache=None)
            dtoks = []
            hc = hh[:, -1:]
            for j in range(k):
                tk = coarse.greedy_token(src).astype(mx.uint32)
                dtoks.append(tk)
                if j + 1 == k:
                    break
                src, hh = coarse.hidden(hc, tk.reshape(1, 1), cache=None)
                hc = hh[:, -1:]
            st_l.drafts = mx.concatenate(dtoks)
            if pipelined and cyc + 1 < 10:
                pipe.presubmit_next_verify(
                    gb_l,
                    st_l,
                    call_backbone_fn=_call_backbone,
                    sampler=sampler_greedy,
                    is_greedy=True,
                    prev_sync_t0=time.perf_counter(),
                )
        return emitted

    seq_toks = _run_greedy_loop(False)
    pip_toks = _run_greedy_loop(True)
    assert seq_toks == pip_toks and len(seq_toks) >= 10


def test_w12_presubmit_stochastic_minp_with_telemetry_zero_sync(monkeypatch):
    """Verify presubmit_next_verify on Mistral's official stochastic min_p=0.005 path."""
    mx.random.seed(1233)
    vocab, dim, k = 4096, 256, 2
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.45
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    emb = nn.Embedding(vocab, dim)
    emb.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.25
    mx.eval(qlin.parameters(), emb.weight)

    class _MockMTP(nn.Module):
        def __call__(self, e, h, cache=None):
            return (e + h) * mx.array(0.5, dtype=mx.bfloat16)

    lang = SimpleNamespace(lm_head=qlin, model=SimpleNamespace(embed_tokens=emb), mtp=_MockMTP())
    coarse = fast.MistralCoarseDraftHead(
        lang, lang.mtp, mode="symq1", candidates=128, draft_temp_schedule=(0.80, 0.75), scale_before_minp=True
    )
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)

    def _call_backbone(model, inp, cache, *, n_confirmed=1, capture_layer_ids=None):
        h = emb(inp)
        logits = qlin(h).astype(mx.float32)
        return logits, h, None, None

    h0 = mx.random.normal((1, 1, dim), dtype=mx.bfloat16)
    tok0 = mx.array([[12]], dtype=mx.uint32)
    src, hh = coarse.hidden(h0, tok0, cache=None)
    t1, v1, lp1 = coarse.draft_step(src, sampler, step_j=0)
    src2, _ = coarse.hidden(hh[:, -1:], t1.reshape(1, 1).astype(mx.uint32), cache=None)
    t2, v2, lp2 = coarse.draft_step(src2, sampler, step_j=1)
    drafts = mx.concatenate([t1, t2]).astype(mx.uint32)
    dq = fast.SafeSparseDraftQ(mx.stack([v1, v2]), mx.stack([lp1.squeeze(0), lp2.squeeze(0)]), vocab)
    mx.eval(drafts, *dq.arrays())

    gb = _make_mock_batch(num_tokens=2, max_tokens=50, stop_seq=(99999,))
    gb.model = lang
    st = SimpleNamespace(
        next_main=mx.array([12], dtype=mx.uint32),
        drafts=drafts,
        draft_accept_lps=dq,
        copy_drafts=False,
        controller=adaptive.M1MaxAdaptiveDepthController(max_depth=3, base_depth=2),
        queue=deque([(12, None, "init")]),
    )
    # Warm compile
    _ = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_call_backbone, sampler=sampler, is_greedy=False, prev_sync_t0=time.perf_counter()
    )
    mx.eval(pipe.take_pending_verify(st).packet_arr)

    orig_eval, orig_sync = mx.eval, mx.synchronize
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sync!")))
    monkeypatch.setattr(mx, "synchronize", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sync!")))
    pend = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_call_backbone, sampler=sampler, is_greedy=False, prev_sync_t0=time.perf_counter()
    )
    monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(mx, "synchronize", orig_sync)

    assert pend.used_minp_telemetry is True
    assert pend.used_greedy_telemetry is False
    popped = pipe.take_pending_verify(st)
    pkt_list = popped.packet_arr.tolist()
    base_pkt, tel = adaptive.unpack_verify_telemetry(pkt_list, k)
    assert len(base_pkt) == 2 * k + 3
    assert 0 <= int(base_pkt[0]) <= k
    assert 0.0 <= tel.alpha_rb <= 1.0 and tel.frontier_supp >= 1


# ---------------------------------------------------------------------------
# 5. W12-MTP-D: Direct Primed Entry (skips ~30ms un-speculated T=1 backbone!)
# ---------------------------------------------------------------------------


class _MockPrimeCtx:
    def __init__(self, *, mtp_cache, folded: int, expected_offset: int, pending_hidden: mx.array):
        self.valid = True
        self.folded = folded
        self.expected_offset = expected_offset
        self.pending_hidden = pending_hidden
        self.mtp_cache = mtp_cache
        self.deferred_pairs = None
        self.request_id = None


class _MockPromptPrimingMod:
    _PrimeCtx = _MockPrimeCtx

    def __init__(self, ctx: _MockPrimeCtx, uid: int = 1):
        self.active_ctx = None
        self.active_plan = None
        self.owned_uids = {uid: (ctx, None)}
        self.published = 0
        self.flushed = 0

    def _host_candidates(self, model):
        return [model]

    def _owned(self, model):
        return model, SimpleNamespace(uids=self.owned_uids)

    def _slot(self, host):
        return (self.active_ctx, self.active_plan)

    def _restore_slot(self, host, rec):
        self.active_ctx, self.active_plan = rec

    def _find_ctx(self, model):
        return self.active_ctx

    def drop_ctx(self, model):
        self.active_ctx = None

    def _activation_offset(self, cache):
        return int(cache[0].offset)

    def _flush_deferred_history(self, model, ctx):
        self.flushed += 1

    def _publish_boundary_candidate(self, ctx):
        self.published += 1


def test_w12_direct_primed_entry_bit_exact_and_non_destructive_fallback(monkeypatch):
    """Prove W12-MTP-D skips T=1 backbone, aligns cache/hist_offset, and matches legacy bit-for-bit."""
    mx.random.seed(1255)
    vocab, dim, k = 1024, 128, 2
    # Deterministic token-dependent mock model so Token 1..N are strictly position-exact!
    emb = nn.Embedding(vocab, dim)
    emb.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.25
    lin = nn.Linear(dim, vocab, bias=False)
    lin.weight = mx.random.normal((vocab, dim), dtype=mx.bfloat16) * 0.45
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    w_step = mx.random.normal((dim, dim), dtype=mx.bfloat16) * 0.08
    mx.eval(emb.weight, qlin.parameters(), w_step)

    class _SeqCache:
        def __init__(self, tokens_seen=None):
            self.tokens = list(tokens_seen or [])

        @property
        def offset(self):
            return len(self.tokens)

    class _MockMTP(nn.Module):
        def __call__(self, e, h, cache=None):
            if cache is not None:
                cache[0].tokens.extend([0] * int(e.shape[1]))
            return (e + h) * mx.array(0.5, dtype=mx.bfloat16)

    lang = SimpleNamespace(lm_head=qlin, model=SimpleNamespace(embed_tokens=emb), mtp=_MockMTP())
    coarse = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=64)

    def _backbone_run(tokens_1d: mx.array, cache: list[_SeqCache]):
        # Simple causal running sum in hidden space so cache alignment errors IMMEDIATELY diverge!
        hs = []
        tok_list = [int(t) for t in tokens_1d.tolist()]
        for tid in tok_list:
            cache[0].tokens.append(tid)
            pos_scale = mx.array(1.0 + 0.01 * len(cache[0].tokens), dtype=mx.bfloat16)
            h_t = (emb(mx.array([tid], dtype=mx.int32)) @ w_step + emb(mx.array([tid], dtype=mx.int32))) * pos_scale
            hs.append(h_t)
        h_seq = mx.stack(hs, axis=1)  # (1, T, dim)
        logits = qlin(h_seq).astype(mx.float32)
        return logits, h_seq

    prompt = [3, 17, 42, 91, 5, 88]
    L = len(prompt)
    # 1. Run prefill on prompt[0..L-1] -> get Token 1 (main_tok) and hidden(prompt[-1])
    pc_ref = [_SeqCache()]
    lg_pf, h_pf = _backbone_run(mx.array(prompt, dtype=mx.int32), pc_ref)
    main_tok = mx.argmax(lg_pf[0, -1:], axis=-1).astype(mx.uint32)
    main_lp = lg_pf[0, -1]
    pending_h = h_pf[:, -1:, :]
    mx.eval(main_tok, main_lp, pending_h)
    main_id = int(main_tok.item())

    # Ground-truth greedy sequence for 8 tokens starting at Token 1 (main_tok)
    gt_tokens = [main_id]
    pc_gt = [_SeqCache(prompt)]
    cur = main_id
    for _ in range(7):
        lg_s, _ = _backbone_run(mx.array([cur], dtype=mx.int32), pc_gt)
        cur = int(mx.argmax(lg_s[0, -1], axis=-1).item())
        gt_tokens.append(cur)

    # 2. Non-destructive fallback tests (mismatch offset, env=0, procs!=None)
    ctx_bad = _MockPrimeCtx(mtp_cache=[_SeqCache([0] * (L - 1))], folded=L - 1, expected_offset=L + 5, pending_hidden=pending_h)
    pp_bad = _MockPromptPrimingMod(ctx_bad, uid=7)
    gb_bad = _make_mock_batch(num_tokens=1, max_tokens=20)
    gb_bad.uids = [7]
    gb_bad.model = lang
    gb_bad.prompt_cache = [_SeqCache(prompt)]
    assert pipe.take_primed_direct_entry(pp_bad, lang, gb_bad.prompt_cache, uid=7) is None
    assert 7 in pp_bad.owned_uids  # Untouched on mismatch!

    ctx_ok = _MockPrimeCtx(mtp_cache=[_SeqCache([0] * (L - 1))], folded=L - 1, expected_offset=L, pending_hidden=pending_h)
    pp_env = _MockPromptPrimingMod(ctx_ok, uid=7)
    monkeypatch.setenv("OMLX_M1MAX_DIRECT_PRIMED_ENTRY", "0")
    assert pipe.take_primed_direct_entry(pp_env, lang, gb_bad.prompt_cache, uid=7) is None
    assert 7 in pp_env.owned_uids
    monkeypatch.setenv("OMLX_M1MAX_DIRECT_PRIMED_ENTRY", "1")

    # 3. Direct Primed Entry -> Cycle 1 -> Cycle 2 -> exact bit-for-bit match vs gt_tokens!
    pp_live = _MockPromptPrimingMod(ctx_ok, uid=7)
    gb = _make_mock_batch(num_tokens=1, max_tokens=20)
    gb.uids = [7]
    gb.model = lang
    gb.prompt_cache = [_SeqCache(prompt)]

    class _MockState:
        def __init__(self, uid):
            self.uid = uid
            self.queue = deque()
            self.drafts = None
            self.hist_offset = 0
            self.mtp_cache = None

    def _chain_drafts(gen_b, st, h_rows, committed, prev_buf):
        src, hh = coarse.hidden(h_rows, committed.reshape(1, -1), cache=st.mtp_cache)
        st.hist_offset += int(committed.shape[0])
        hc = hh[:, -1:]
        dtoks = []
        for j in range(st.depth):
            tk = coarse.greedy_token(src).astype(mx.uint32)
            dtoks.append(tk)
            if j + 1 == st.depth:
                break
            src, hh = coarse.hidden(hc, tk.reshape(1, 1), cache=st.mtp_cache)
            hc = hh[:, -1:]
        st.drafts = mx.concatenate(dtoks)
        mx.eval(st.drafts)

    st = pipe.try_direct_primed_mtp_entry(
        gb,
        prompt_priming_mod=pp_live,
        state_cls=_MockState,
        chain_next_drafts_fn=_chain_drafts,
        main_tok=main_tok,
        main_lp=main_lp,
        depth=k,
        head_clone=False,
    )
    assert st is not None
    assert pp_live.published == 1
    assert 7 not in pp_live.owned_uids
    assert gb.prompt_cache[0].offset == L  # ZERO T=1 backbone forward ran!
    assert st.hist_offset == L  # Folded (prompt[-1], main_tok): L-1 -> L!
    assert len(st.queue) == 1 and st.queue[0][0] == main_id

    # Simulate batch_generator.py:223 (first_sent=True pops Token 1) + 4 speculative verify cycles!
    emitted = [st.queue.popleft()[0]]
    while len(emitted) < len(gt_tokens):
        inp = mx.concatenate([st.next_main, st.drafts])
        lg, h_seq = _backbone_run(inp, gb.prompt_cache)
        pkt = pipe.raw_logit_greedy_packet(lg[0], st.drafts, with_telemetry=False).tolist()
        m = int(pkt[0])
        t_ids = pkt[1 : k + 2]
        d_ids = pkt[k + 2 :]
        emit_last = int(t_ids[m])
        cyc_emits = [int(d) for d in d_ids[:m]] + [emit_last]
        emitted.extend(cyc_emits)
        # Roll back prompt_cache keeping m+1 rows (main + m accepted drafts)
        trim = k - m
        if trim > 0:
            del gb.prompt_cache[0].tokens[-trim:]
        # Trim mtp_cache to committed hist_offset and fold (h[0..m], cyc_emits)
        del st.mtp_cache[0].tokens[st.hist_offset :]
        comm = mx.array(cyc_emits, dtype=mx.uint32)
        st.next_main = comm[-1:]
        _chain_drafts(gb, st, h_seq[:, : m + 1], comm, None)
        assert st.hist_offset == gb.prompt_cache[0].offset

    assert emitted[: len(gt_tokens)] == gt_tokens, f"Mismatch: {emitted[:len(gt_tokens)]} vs {gt_tokens}"


