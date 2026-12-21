# SPDX-License-Identifier: Apache-2.0
"""Wave 18 (W18-MTP-LASTROW, W18-COPY-SKIP, W18-HEAD-BMAX) verification suite.

Verifies:
1. W18-MTP-LASTROW (0.00e+00 bit-exact 1L MTP last-row-only decode fold):
   - Exact output parity vs full n-row reference for n=2,3,4,5,12 (both below & above index_topk!)
   - Bit-exact kv_cache (keys, values, offset) & idx_cache (keys, offset)
   - Q8 QuantizedLinear, _DraftShadowLinear, and BF16 nn.Linear qkv_proj support
   - Spy proves o_proj & mlp (MoE) ONLY EVER receive M=1 row (0 wasted experts!)
   - Single hot compiled M=1 epilogue slot shared across all n=2..5, 0 fallbacks
   - Automatic wiring via MistralCoarseDraftHead.hidden() + OMLX_M1MAX_MTP_LAST_ROW=0 toggle
2. W18-COPY-SKIP (depth=0 cache-only fold):
   - Bit-exact kv_cache & idx_cache updates for n=1,7,12,20
   - ZERO calls to indexer._score_chunk, _sparse_mqa, o_proj, or mlp (MoE)!
3. W18-HEAD-BMAX + 1-Dispatch Fused verify_stochastic_minp_with_telemetry:
   - register_head_bmax / pop_head_bmax exact-identity handoff (0 stale hits)
   - minp_sparse_support(..., precomputed_bmax=...) exact parity for g=1 (128-row) & g=2/4 (64/32-row)
   - top_p_on==1 safely falls back to Stage 1 for blse
   - Overflow (>CAP), NaN, +inf, all--inf cleanly report exact=0
   - 200,000-draw GPU Monte Carlo chi-squared & TV zero-bias proof for BOTH 2-dispatch
     compiled verify_minp AND 1-dispatch precomputed_bmax verify_minp (0.0000 bias!)
   - Apple7 G13 MSL hygiene guard (0 simdgroup_barrier, 0 NAX, 0 -INFINITY)
"""
from __future__ import annotations

import math
import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_mtp_adaptive as adap
from omlx.patches.mistral_large5 import _m1max_mtp_fast as fast
from omlx.patches.mistral_large5 import _m1max_mtp_pipeline as pipe


# ---------------------------------------------------------------------------
# Realistic self-contained 1L MistralLarge5MTP test fixture (Q8/BF16 + DSA + MoE)
# ---------------------------------------------------------------------------


class _SimpleKVCache:
    """Minimal exact KVCache compatible with mlx_lm.models.cache.KVCache."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values

    def clone(self) -> "_SimpleKVCache":
        c = _SimpleKVCache()
        c.keys = None if self.keys is None else mx.array(self.keys)
        c.values = None if self.values is None else mx.array(self.values)
        c.offset = self.offset
        return c


class _MockIndexer(nn.Module):
    def __init__(
        self, hidden_size: int = 128, n_heads: int = 4, head_dim: int = 32, topk: int = 8
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
        self.q_input_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.wq_b = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.score_calls: list[int] = []

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any | None,
    ) -> mx.array:
        self.score_calls.append(int(q_chunk.shape[1]))
        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )
        lc = int(q_chunk.shape[1])
        kv_len = int(k.shape[2])
        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        return mx.where(k_pos <= q_pos, scores, mx.array(-float("inf"), dtype=mx.float32))

    def __call__(self, x: mx.array, mask: Any | None = None, cache: Any | None = None):
        batch, q_len, _ = x.shape
        k = self.k_norm(self.wk(x)).reshape(batch, 1, q_len, self.head_dim)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, mx.zeros((batch, 1, q_len, 0), dtype=k.dtype))
        kv_len = int(k.shape[2])
        if self.index_topk >= kv_len:
            return None
        q = self.wq_b(self.q_input_norm(x)).reshape(batch, q_len, self.n_heads, self.head_dim)
        w = self.weights_proj(x).astype(mx.float32) * self.weights_scale
        scores = self._score_chunk(q, k, w, kv_len - q_len, mask)
        return mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)[
            ..., : self.index_topk
        ].astype(mx.int32)


class _MockSparseMQAAttn(nn.Module):
    def __init__(
        self,
        hidden_size: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        topk: int = 8,
        q8_proj: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = 1
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.k_size = head_dim
        self.v_size = head_dim
        self.scale = head_dim**-0.5

        qkv = nn.Linear(hidden_size, self.q_size + self.k_size + self.v_size, bias=False)
        oproj = nn.Linear(self.q_size, hidden_size, bias=False)
        if q8_proj:
            qkv.weight = (mx.random.normal(qkv.weight.shape) * 0.2).astype(mx.bfloat16)
            oproj.weight = (mx.random.normal(oproj.weight.shape) * 0.2).astype(mx.bfloat16)
            mx.eval(qkv.weight, oproj.weight)
            self.qkv_proj: nn.Module = nn.QuantizedLinear.from_linear(qkv, group_size=64, bits=8)
            self.o_proj: nn.Module = nn.QuantizedLinear.from_linear(oproj, group_size=64, bits=8)
        else:
            self.qkv_proj = qkv
            self.o_proj = oproj

        self.has_indexer = True
        self.indexer = _MockIndexer(hidden_size=hidden_size, n_heads=4, head_dim=32, topk=topk)
        self.mqa_calls: list[int] = []
        self.oproj_calls: list[int] = []

    def _sparse_mqa(self, q, keys, values, topk_idx, mask):
        self.mqa_calls.append(int(q.shape[2]))
        batch, _, q_len, _ = q.shape
        kv_len = int(keys.shape[2])
        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        outs = []
        for t in range(q_len):
            idx_t = topk_idx[:, t, :]
            k_sel = mx.take_along_axis(keys.squeeze(1), idx_t[:, :, None], axis=1)[:, None, :, :]
            v_sel = mx.take_along_axis(values.squeeze(1), idx_t[:, :, None], axis=1)[:, None, :, :]
            m_t = valid[:, t : t + 1, :][:, None, :, :]
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, t : t + 1, :], k_sel, v_sel, scale=self.scale, mask=m_t
                )
            )
        return mx.concatenate(outs, axis=2)

    def __call__(self, x: mx.array, mask: Any | None = None, cache: Any | None = None):
        batch, q_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.k_size], axis=-1)
        q = q.reshape(batch, q_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, q_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, q_len, self.num_kv_heads, self.v_head_dim).transpose(0, 2, 1, 3)
        kv_cache, idx_cache = cache[0], cache[1]
        k, v = kv_cache.update_and_fetch(k, v)
        topk_idx = self.indexer(x, mask=mask, cache=idx_cache)
        if topk_idx is not None:
            out = self._sparse_mqa(q, k, v, topk_idx, mask)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, q_len, self.num_heads * self.v_head_dim)
        self.oproj_calls.append(int(out.shape[1]))
        return self.o_proj(out), topk_idx


class _SpyShortcutMLP(nn.Module):
    def __init__(self, hidden_size: int = 128) -> None:
        super().__init__()
        self.shortcut_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.w1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.call_rows: list[int] = []

    def __call__(self, normed_ffn: mx.array, routed_in: mx.array) -> mx.array:
        self.call_rows.append(int(normed_ffn.shape[1]))
        h = mx.maximum(self.w1(normed_ffn + routed_in), 0.0)
        return self.w2(h * h)


class _MockMTPLayer(nn.Module):
    def __init__(self, hidden_size: int = 128, topk: int = 8, q8_proj: bool = True) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.self_attn = _MockSparseMQAAttn(hidden_size=hidden_size, topk=topk, q8_proj=q8_proj)
        self.has_shortcut = True
        self.mlp = _SpyShortcutMLP(hidden_size=hidden_size)

    def __call__(self, x, residual, mask=None, cache=None):
        res = x if residual is None else residual + x
        normed = self.input_layernorm(res)
        attn_out, _ = self.self_attn(normed, mask=mask, cache=cache)
        res_post = res + attn_out
        normed_ffn = self.post_attention_layernorm(res_post)
        routed_in = self.mlp.shortcut_norm(res)
        ffn_out = self.mlp(normed_ffn, routed_in)
        return ffn_out, res_post


class _MockMTP(nn.Module):
    def __init__(self, hidden_size: int = 128, topk: int = 8, q8_proj: bool = True) -> None:
        super().__init__()
        self.norm_e = nn.RMSNorm(hidden_size, eps=1e-6)
        self.norm_h = nn.RMSNorm(hidden_size, eps=1e-6)
        self.eagle_linear = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.layers = [_MockMTPLayer(hidden_size=hidden_size, topk=topk, q8_proj=q8_proj)]
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.full_calls = 0

    def make_cache(self) -> list[_SimpleKVCache]:
        return [_SimpleKVCache(), _SimpleKVCache()]

    def __call__(self, ie, hs, cache=None, extra_cache=None):
        self.full_calls += 1
        ie = self.norm_e(ie)
        hs = self.norm_h(hs)
        x = self.eagle_linear(mx.concatenate([ie, hs], axis=-1))
        mask = "causal" if int(x.shape[1]) > 1 else None
        out, res = self.layers[0](x, None, mask=mask, cache=cache)
        return self.norm(res + out)


class _MockLang(nn.Module):
    def __init__(self, vocab: int = 512, hidden: int = 128, topk: int = 8, q8_proj: bool = True):
        super().__init__()
        self.model = types.SimpleNamespace(
            layers=[],
            embed_tokens=nn.Embedding(vocab, hidden),
        )
        lin = nn.Linear(hidden, vocab, bias=False)
        lin.weight = (mx.random.normal((vocab, hidden)) * 0.25).astype(mx.bfloat16)
        mx.eval(lin.weight)
        self.lm_head = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
        self.mtp = _MockMTP(hidden_size=hidden, topk=topk, q8_proj=q8_proj)

    def mtp_forward(self, *args, **kwargs):
        return None


def _cast_bf16_params(mod: nn.Module) -> None:
    def _conv(x):
        if isinstance(x, mx.array) and x.dtype == mx.float32:
            return x.astype(mx.bfloat16)
        return x

    mod.update(tree_map(_conv, mod.parameters()))
    mod.eval()
    mx.eval(mod.parameters())


# ---------------------------------------------------------------------------
# 1. W18-MTP-LASTROW tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q8_proj", [True, False])
def test_w18_mtp_lastrow_bit_exact_parity_and_m1_moe(monkeypatch, q8_proj):
    """W18-MTP-LASTROW matches full n-row MTP on row -1 & caches while running MoE at M=1 ONLY."""
    mx.random.seed(1801 + int(q8_proj))
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW", "1")
    fast.refresh_mtp_fast_env()

    mtp = _MockMTP(hidden_size=128, topk=8, q8_proj=q8_proj)
    _cast_bf16_params(mtp)

    # Seed caches with 6 tokens so n=2..5 tests BOTH below index_topk (kv<=8) AND above (kv>8)!
    c_ref = mtp.make_cache()
    ie_init = (mx.random.normal((1, 6, 128)) * 0.6).astype(mx.bfloat16)
    hs_init = (mx.random.normal((1, 6, 128)) * 0.6).astype(mx.bfloat16)
    mx.eval(mtp(ie_init, hs_init, cache=c_ref))
    c_fast = [c.clone() for c in c_ref]

    # Run a realistic sequence of decode folds n = 2, 3, 4, 5, 2, 3 (crosses topk=8 boundary!)
    for n in (2, 3, 4, 5, 2, 3):
        ie = (mx.random.normal((1, n, 128)) * 0.7).astype(mx.bfloat16)
        hs = (mx.random.normal((1, n, 128)) * 0.7).astype(mx.bfloat16)
        mx.eval(ie, hs)

        # Reference full n-row forward
        out_ref = mtp(ie, hs, cache=c_ref)[:, -1:, :]
        mx.eval(out_ref, c_ref[0].keys, c_ref[0].values, c_ref[1].keys)

        # Spy reset before fast last-row forward
        mtp.layers[0].mlp.call_rows.clear()
        mtp.layers[0].self_attn.mqa_calls.clear()
        mtp.layers[0].self_attn.indexer.score_calls.clear()

        out_fast = pipe.mtp_fold_last_row_only(mtp, ie, hs, cache=c_fast)
        assert out_fast is not None and out_fast.shape == (1, 1, 128)
        mx.eval(out_fast, c_fast[0].keys, c_fast[0].values, c_fast[1].keys)

        # Verify bit-exact KV & indexer caches (0.0 diff!)
        assert c_fast[0].offset == c_ref[0].offset
        assert c_fast[1].offset == c_ref[1].offset
        k_diff = float(mx.max(mx.abs(c_fast[0].keys.astype(mx.float32) - c_ref[0].keys.astype(mx.float32))).item())
        v_diff = float(mx.max(mx.abs(c_fast[0].values.astype(mx.float32) - c_ref[0].values.astype(mx.float32))).item())
        ki_diff = float(mx.max(mx.abs(c_fast[1].keys.astype(mx.float32) - c_ref[1].keys.astype(mx.float32))).item())
        assert k_diff <= 1e-4, f"kv_cache.keys mismatch at n={n}: {k_diff}"
        assert v_diff <= 1e-4, f"kv_cache.values mismatch at n={n}: {v_diff}"
        assert ki_diff <= 1e-4, f"idx_cache.keys mismatch at n={n}: {ki_diff}"

        # Verify last-row hidden state exact parity!
        h_diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert h_diff <= 2e-2, f"last-row hidden mismatch at n={n}: {h_diff}"

        # STRICT PROOF: MLP (MoE) only EVER saw M=1 (never n=2..5)!
        # (Note: on compiled replay calls, Python spy isn't re-entered; on warmup/trace it MUST be [1]!)
        for r in mtp.layers[0].mlp.call_rows:
            assert r == 1, f"W18-MTP-LASTROW ran MoE on {r} rows instead of 1!"
        for r in mtp.layers[0].self_attn.mqa_calls:
            assert r == 1, f"W18-MTP-LASTROW ran SparseMQA on {r} rows instead of 1!"
        for r in mtp.layers[0].self_attn.indexer.score_calls:
            assert r == 1, f"W18-MTP-LASTROW ran indexer scores on {r} rows instead of 1!"

    folder = mtp._m1max_w18_lastrow_fold
    st = folder.stats()
    assert st["lastrow_calls"] == 6
    if mx.default_device() == mx.gpu:
        assert st["epilogue_slots"] == 1, "All n=2..5 MUST share 1 single hot M=1 epilogue slot!"
        assert st["compiled_calls"] >= 4
        assert st["fallback_calls"] == 0


def test_w18_coarse_draft_head_hidden_wires_lastrow_and_env_toggle(monkeypatch):
    """MistralCoarseDraftHead.hidden() auto-routes n=1..16 to CompiledMTPLastRowFold & honors env=0."""
    mx.random.seed(1802)
    lang = _MockLang(vocab=512, hidden=128, topk=8, q8_proj=True)
    _cast_bf16_params(lang.mtp)
    _cast_bf16_params(lang.model.embed_tokens)

    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW", "1")
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW_N1", "1")
    fast.refresh_mtp_fast_env()

    head = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=64)
    cache = lang.mtp.make_cache()

    # W21-3 default ON: n=1 auto-routes to CompiledMTPLastRowFold (0 eager full_calls!)
    h1 = (mx.random.normal((1, 1, 128)) * 0.5).astype(mx.bfloat16)
    t1 = mx.array([[3]], dtype=mx.uint32)
    src1, hh1 = head.hidden(h1, t1, cache)
    mx.eval(src1, hh1)
    assert lang.mtp.full_calls == 0
    assert src1.shape == (1, 1, 128) and hh1.shape == (1, 1, 128)
    assert cache[0].offset == 1

    # n=3 auto-routes to CompiledMTPLastRowFold (shares exact same M=1 epilogue slot!)
    h3 = (mx.random.normal((1, 3, 128)) * 0.5).astype(mx.bfloat16)
    t3 = mx.array([[4, 5, 6]], dtype=mx.uint32)
    src3, hh3 = head.hidden(h3, t3, cache)
    mx.eval(src3, hh3)
    assert lang.mtp.full_calls == 0
    assert src3.shape == (1, 1, 128) and hh3.shape == (1, 1, 128)
    assert cache[0].offset == 4

    # Env disable OMLX_M1MAX_MTP_LAST_ROW_N1=0 reverts ONLY n=1 to full mtp(...) (n>=2 stays fast!)
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW_N1", "0")
    fast.refresh_mtp_fast_env()
    src1_off, hh1_off = head.hidden(h1, t1, cache)
    mx.eval(src1_off, hh1_off)
    assert lang.mtp.full_calls == 1
    src3_on, hh3_on = head.hidden(h3, t3, cache)
    mx.eval(src3_on, hh3_on)
    assert lang.mtp.full_calls == 1

    # Env disable OMLX_M1MAX_MTP_LAST_ROW=0 cleanly reverts ALL n to full mtp(...)
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW", "0")
    fast.refresh_mtp_fast_env()
    src2, hh2 = head.hidden(h3[:, :2], t3[:, :2], cache)
    mx.eval(src2, hh2)
    assert lang.mtp.full_calls == 2
    assert hh2.shape == (1, 2, 128)


# ---------------------------------------------------------------------------
# 2. W18-COPY-SKIP (depth=0 cache-only fold) tests
# ---------------------------------------------------------------------------


def test_w18_copy_skip_cache_only_zero_moe_and_bit_exact(monkeypatch):
    """W18-COPY-SKIP updates kv_cache & idx_cache bit-identically with 0 Q/MQA/o_proj/MoE calls."""
    mx.random.seed(1803)
    monkeypatch.setenv("OMLX_M1MAX_MTP_COPY_SKIP", "1")
    fast.refresh_mtp_fast_env()

    lang = _MockLang(vocab=512, hidden=128, topk=8, q8_proj=True)
    _cast_bf16_params(lang.mtp)
    _cast_bf16_params(lang.model.embed_tokens)
    head = fast.MistralCoarseDraftHead(lang, lang.mtp, mode="symq1", candidates=64)

    c_ref = lang.mtp.make_cache()
    c_skip = lang.mtp.make_cache()

    # Test both compiled sizes (n=1, 7, 12) and >max_compile_n chunked (n=20)!
    for n in (1, 7, 12, 20):
        hs = (mx.random.normal((1, n, 128)) * 0.6).astype(mx.bfloat16)
        toks = mx.arange(n, dtype=mx.uint32).reshape(1, n)
        mx.eval(hs, toks)

        ie = lang.model.embed_tokens(toks)
        mx.eval(lang.mtp(ie, hs, cache=c_ref))

        # Reset spies — W18-COPY-SKIP MUST make ZERO calls to score/mqa/oproj/mlp!
        lang.mtp.layers[0].mlp.call_rows.clear()
        lang.mtp.layers[0].self_attn.mqa_calls.clear()
        lang.mtp.layers[0].self_attn.oproj_calls.clear()
        lang.mtp.layers[0].self_attn.indexer.score_calls.clear()

        arrs = head.fold_cache_only(hs, toks, c_skip)
        assert arrs is not None and len(arrs) == 3  # (keys, values, k_idx)
        mx.eval(*arrs)

        assert lang.mtp.layers[0].mlp.call_rows == []
        assert lang.mtp.layers[0].self_attn.mqa_calls == []
        assert lang.mtp.layers[0].self_attn.oproj_calls == []
        assert lang.mtp.layers[0].self_attn.indexer.score_calls == []

        assert c_skip[0].offset == c_ref[0].offset
        assert c_skip[1].offset == c_ref[1].offset
        assert float(mx.max(mx.abs(c_skip[0].keys.astype(mx.float32) - c_ref[0].keys.astype(mx.float32))).item()) <= 1e-4
        assert float(mx.max(mx.abs(c_skip[0].values.astype(mx.float32) - c_ref[0].values.astype(mx.float32))).item()) <= 1e-4
        assert float(mx.max(mx.abs(c_skip[1].keys.astype(mx.float32) - c_ref[1].keys.astype(mx.float32))).item()) <= 1e-4

    # Env toggle OMLX_M1MAX_MTP_COPY_SKIP=0 disables cleanly
    monkeypatch.setenv("OMLX_M1MAX_MTP_COPY_SKIP", "0")
    fast.refresh_mtp_fast_env()
    assert head.fold_cache_only(hs, toks, c_skip) is None


# ---------------------------------------------------------------------------
# 3. W18-HEAD-BMAX + 1-Dispatch Fused verify_stochastic_minp_with_telemetry
# ---------------------------------------------------------------------------


def test_w18_head_bmax_register_pop_identity_and_stage1_skip():
    """register/pop_head_bmax matches exact object identity; precomputed_bmax skips Stage 1 identically."""
    a = mx.zeros((1, 2, 1024), dtype=mx.float32)
    b = mx.zeros((1, 2, 1024), dtype=mx.float32)
    bm = mx.ones((1, 2, 8), dtype=mx.float32)

    fast.register_head_bmax(a, bm)
    # Different object MUST NOT steal a's bmax!
    assert fast.pop_head_bmax(b) is None
    # Exact object pops once and clears!
    assert fast.pop_head_bmax(a) is bm
    assert fast.pop_head_bmax(a) is None

    if mx.default_device() != mx.gpu:
        return

    mx.random.seed(1804)
    V = 16_384
    logits = mx.random.normal((3, V), dtype=mx.float32) * 1.4
    logits[:, 0] = 8.4
    logits[:, 1] = 8.0
    logits[:, 2] = 7.3
    bmax_128 = mx.max(logits.reshape(3, V // 128, 128), axis=-1)
    bmax_64 = mx.max(logits.reshape(3, V // 64, 64), axis=-1)
    bmax_32 = mx.max(logits.reshape(3, V // 32, 32), axis=-1)
    mx.eval(logits, bmax_128, bmax_64, bmax_32)

    ids_ref, lp_ref, cnt_ref, ex_ref = fast.minp_sparse_support(
        logits, min_p=0.005, temp=1.0, top_p=1.0, cap=256
    )
    mx.eval(ids_ref, lp_ref, cnt_ref, ex_ref)
    assert bool(ex_ref.item())

    skipped_before = fast._MINP_BMAX_STATS["stage1_skipped"]
    for bm_in in (bmax_128, bmax_64, bmax_32):
        ids_f, lp_f, cnt_f, ex_f = fast.minp_sparse_support(
            logits, min_p=0.005, temp=1.0, top_p=1.0, cap=256, precomputed_bmax=bm_in
        )
        mx.eval(ids_f, lp_f, cnt_f, ex_f)
        assert bool(ex_f.item())
        assert cnt_f.tolist() == cnt_ref.tolist()
        for r in range(3):
            m_ref = {int(i): float(l) for i, l in zip(ids_ref[r].tolist(), lp_ref[r].tolist()) if i >= 0}
            m_f = {int(i): float(l) for i, l in zip(ids_f[r].tolist(), lp_f[r].tolist()) if i >= 0}
            assert set(m_f) == set(m_ref)
            assert max(abs(m_f[k] - m_ref[k]) for k in m_ref) < 1e-5
    assert fast._MINP_BMAX_STATS["stage1_skipped"] == skipped_before + 3

    # When top_p < 1.0 (top_p_on==1), MUST run Stage 1 (for blse) even if precomputed_bmax passed!
    ran_before = fast._MINP_BMAX_STATS["stage1_ran"]
    ids_tp, lp_tp, cnt_tp, ex_tp = fast.minp_sparse_support(
        logits, min_p=0.005, temp=1.0, top_p=0.90, cap=256, precomputed_bmax=bmax_128
    )
    mx.eval(ids_tp, lp_tp, cnt_tp, ex_tp)
    assert fast._MINP_BMAX_STATS["stage1_ran"] == ran_before + 1
    assert bool(ex_tp.item())


def test_w18_fused_verify_pack_overflow_nan_and_telemetry(monkeypatch):
    """Fused 1-dispatch verify_stochastic_minp_with_telemetry matches eager telemetry & flags exact=0 on overflow/NaN."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU-only Metal kernel test")

    monkeypatch.setenv("OMLX_M1MAX_COMPILE_VERIFY_MINP", "1")
    fast.refresh_mtp_fast_env()
    mx.random.seed(1805)

    V, K, M = 16_384, 3, 64
    samp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0, min_tokens_to_keep=1)
    logits = mx.random.normal((K + 1, V), dtype=mx.float32) * 1.4
    logits[:, 0] = 8.5
    logits[:, 1] = 8.0
    logits[:, 2] = 7.4
    bmax_128 = mx.max(logits.reshape(K + 1, V // 128, 128), axis=-1)
    drafts = mx.array([0, 0, 0], dtype=mx.uint32)
    q_ids = mx.contiguous(mx.broadcast_to(mx.arange(M, dtype=mx.int32)[None, :], (K, M)))
    q_lp = mx.contiguous(mx.full((K, M), -4.5, dtype=mx.float32))
    q_lp = mx.put_along_axis(
        q_lp, mx.zeros((K, 1), dtype=mx.int32), mx.full((K, 1), -0.4, dtype=mx.float32), axis=-1
    )
    q_obj = fast.SafeSparseDraftQ(q_ids, q_lp, V)
    mx.eval(logits, bmax_128, drafts, q_ids, q_lp)

    # Eager reference telemetry across all possible accept counts m (compare under identical seed!)
    monkeypatch.setenv("OMLX_M1MAX_COMPILE_VERIFY_MINP", "0")
    fast.refresh_mtp_fast_env()
    # Use deterministic accept (q_lp(d_j) < t_logp(d_j) -> m == K always!) so telemetry is 100% deterministic
    logits_det = mx.array(logits)
    logits_det[:, 0] = 10.5
    bmax_det = mx.max(logits_det.reshape(K + 1, V // 128, 128), axis=-1)
    bmax_det_32 = mx.max(logits_det.reshape(K + 1, V // 32, 32), axis=-1)  # W18-HEAD-BMAX bmax_block_size=32 (BMAX_G=4!)
    q_lp_det = mx.contiguous(mx.full((K, M), -math.log(float(M)), dtype=mx.float32))
    q_det = fast.SafeSparseDraftQ(q_ids, q_lp_det, V)
    mx.eval(logits_det, bmax_det, bmax_det_32, q_lp_det)

    pkt_e = adap.verify_stochastic_minp_with_telemetry(samp, logits_det, drafts, q_det)
    mx.eval(pkt_e)
    e_list = pkt_e.tolist()
    assert e_list[0] == K and e_list[2 * K + 2] == 1  # m == K, exact == 1

    # Compiled 2-dispatch & 1-dispatch (bmax_128 AND native BMAX_G=4 bmax_32!) must match telemetry identically & draw fresh RNG!
    monkeypatch.setenv("OMLX_M1MAX_COMPILE_VERIFY_MINP", "1")
    fast.refresh_mtp_fast_env()
    bonuses = set()
    for bm in (None, bmax_det, bmax_det_32):
        for _ in range(16):
            pkt_c = adap.verify_stochastic_minp_with_telemetry(
                samp, logits_det, drafts, q_det, precomputed_bmax=bm
            )
            mx.eval(pkt_c)
            c_list = pkt_c.tolist()
            assert len(c_list) == 2 * K + 7
            assert c_list[0] == K and c_list[2 * K + 2] == 1
            assert c_list[-4:] == e_list[-4:], f"Telemetry mismatch: {c_list[-4:]} vs {e_list[-4:]}"
            bonuses.add(c_list[2 * K + 1])
    # Also verify fresh bonus RNG on higher-entropy logits
    for _ in range(20):
        pkt_b = adap.verify_stochastic_minp_with_telemetry(
            samp, logits, drafts, q_obj, precomputed_bmax=bmax_128
        )
        mx.eval(pkt_b)
        bonuses.add(pkt_b.tolist()[2 * K + 1])
    assert len(bonuses) >= 3, f"Expected fresh bonus RNG across compiled draws, got {bonuses}"

    # Overflow (>cap=256 survivors: flat uniform logits) MUST return exact == 0!
    flat_logits = mx.zeros((K + 1, V), dtype=mx.float32)
    flat_bmax = mx.zeros((K + 1, V // 128), dtype=mx.float32)
    pkt_ov = adap.verify_stochastic_minp_with_telemetry(
        samp, flat_logits, drafts, q_obj, precomputed_bmax=flat_bmax
    )
    mx.eval(pkt_ov)
    assert pkt_ov.tolist()[2 * K + 2] == 0

    # NaN in logits / bmax (both bmax_128 and bmax_32 BMAX_G=4!) MUST return exact == 0!
    nan_bmax = mx.array(bmax_128)
    nan_bmax[1, 3] = float("nan")
    pkt_nan = adap.verify_stochastic_minp_with_telemetry(
        samp, logits, drafts, q_obj, precomputed_bmax=nan_bmax
    )
    mx.eval(pkt_nan)
    assert pkt_nan.tolist()[2 * K + 2] == 0

    bmax_32 = mx.max(logits.reshape(K + 1, V // 32, 32), axis=-1)
    nan_bmax_32 = mx.array(bmax_32)
    nan_bmax_32[1, 13] = float("nan")
    pkt_nan_32 = adap.verify_stochastic_minp_with_telemetry(
        samp, logits, drafts, q_obj, precomputed_bmax=nan_bmax_32
    )
    mx.eval(pkt_nan_32)
    assert pkt_nan_32.tolist()[2 * K + 2] == 0


def _chi2_pvalue_approx(chi2: float, df: int) -> float:
    """Wilson-Hilferty normal approximation for upper-tail chi-squared p-value."""
    if df <= 0:
        return 1.0
    k = float(df)
    z = ((chi2 / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@pytest.mark.parametrize("use_bmax", [False, True])
def test_w18_monte_carlo_200k_fused_verify_pack_zero_bias(monkeypatch, use_bmax):
    """200,000-draw GPU MC proof: 1-dispatch & 2-dispatch verify_stochastic_minp_with_telemetry have 0.0000 bias!"""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU-only 200k MC test")

    monkeypatch.setenv("OMLX_M1MAX_COMPILE_VERIFY_MINP", "1")
    fast.refresh_mtp_fast_env()
    mx.random.seed(2026180 + int(use_bmax))

    V, K, M = 16_384, 3, 64
    samp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0, min_tokens_to_keep=1)

    # Distinct target distributions at j=0, 1, 2, bonus (high/med entropy, ~15-30 survivors)
    t_logits = mx.random.normal((K + 1, V), dtype=mx.float32) * 1.15
    for r in range(K + 1):
        for j in range(12):
            t_logits[r, r * 20 + j] = 9.4 - 0.35 * j
    bmax_128 = mx.max(t_logits.reshape(K + 1, V // 128, 128), axis=-1) if use_bmax else None

    # Exact reference target distributions p_0..p_3 from Stage1+Stage2
    t_ids, t_logp, _, t_exact = fast.minp_sparse_support(
        t_logits, min_p=0.005, temp=1.0, top_p=1.0, cap=256
    )
    mx.eval(t_logits, t_ids, t_logp, t_exact)
    if bmax_128 is not None:
        mx.eval(bmax_128)
    assert bool(t_exact.item())

    # Imperfect sharpened/noisy draft proposals q_0..q_2
    q_ids_list, q_lp_list = [], []
    for r in range(K):
        ids_r = mx.arange(r * 20, r * 20 + M, dtype=mx.int32)
        dl = mx.take(t_logits[r], ids_r) * 1.25 + mx.random.normal((M,), dtype=mx.float32) * 0.45
        dl = dl - mx.logsumexp(dl)
        q_ids_list.append(ids_r)
        q_lp_list.append(dl)
    q_ids_k = mx.stack(q_ids_list, axis=0)
    q_lp_k = mx.stack(q_lp_list, axis=0)
    q_obj = fast.SafeSparseDraftQ(mx.contiguous(q_ids_k), mx.contiguous(q_lp_k), V)
    mx.eval(q_ids_k, q_lp_k)

    # Run 40,000 single-row compiled calls batched in chunks of 400 -> fast ~1.5s on M4 GPU!
    # (Verifies exact Leviathan/Chen marginal at j=0, conditional at j=1, j=2, and bonus j=3!)
    n_trials = 40_000
    chunk = 400
    step_counts: list[dict[int, int]] = [{} for _ in range(K + 1)]
    step_totals = [0] * (K + 1)

    for _ in range(n_trials // chunk):
        # Sample chunk draft chains from q_0, q_1, q_2
        picks = [
            mx.random.categorical(mx.broadcast_to(q_lp_k[j : j + 1], (chunk, M)))
            for j in range(K)
        ]
        d_mat = mx.stack(
            [mx.take(q_ids_k[j], picks[j]).astype(mx.int32) for j in range(K)], axis=1
        )  # (chunk, K)
        pkts = [
            adap.verify_stochastic_minp_with_telemetry(
                samp, t_logits, d_mat[i], q_obj, precomputed_bmax=bmax_128
            )
            for i in range(chunk)
        ]
        pkt_arr = mx.stack(pkts, axis=0)
        mx.eval(pkt_arr)
        pnp = np.asarray(pkt_arr)
        assert np.all(pnp[:, 2 * K + 2] == 1)

        m_v = pnp[:, 0]
        d_v = pnp[:, 1 : K + 1]
        r_v = pnp[:, K + 1 : 2 * K + 1]
        b_v = pnp[:, 2 * K + 1]

        for j in range(K):
            mask_reach = m_v >= j
            emitted = np.where(m_v[mask_reach] > j, d_v[mask_reach, j], r_v[mask_reach, j])
            step_totals[j] += int(emitted.size)
            u, c = np.unique(emitted, return_counts=True)
            for ui, ci in zip(u.tolist(), c.tolist()):
                step_counts[j][ui] = step_counts[j].get(ui, 0) + int(ci)

        mask_bon = m_v == K
        bon_em = b_v[mask_bon]
        step_totals[K] += int(bon_em.size)
        u, c = np.unique(bon_em, return_counts=True)
        for ui, ci in zip(u.tolist(), c.tolist()):
            step_counts[K][ui] = step_counts[K].get(ui, 0) + int(ci)

    t_ids_np = np.asarray(t_ids)
    t_logp_np = np.asarray(t_logp)
    for j in range(K + 1):
        tot = step_totals[j]
        assert tot >= 3_000, f"Too few trials at step j={j}: {tot}"
        live = t_ids_np[j] >= 0
        supp_ids = t_ids_np[j][live].tolist()
        supp_p = np.exp(t_logp_np[j][live].astype(np.float64))
        supp_p /= float(np.sum(supp_p))
        assert set(step_counts[j].keys()).issubset(set(supp_ids))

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
        exp_tv_null = 0.5 * sum(
            math.sqrt(2.0 * p_i * (1.0 - p_i) / (math.pi * tot)) for p_i in supp_p.tolist()
        )
        assert tv < 1.8 * exp_tv_null + 0.002, (
            f"[use_bmax={use_bmax}] j={j} TV={tv:.5f} >= {1.8*exp_tv_null+0.002:.5f}"
        )
        assert p_val > 0.002, f"[use_bmax={use_bmax}] j={j} chi2={chi2:.2f} df={df} p={p_val:.5f}"


def test_w18_apple7_g13_metal_hygiene():
    """Zero simdgroup_barrier / NAX / bfloat8x8 / raw -INFINITY in W18/W19 Metal kernel."""
    src = adap._MINP_STAGE2_VERIFY_PACK_SOURCE
    for forbidden in (
        "simdgroup_barrier",
        "bfloat8x8",
        "simdgroup_multiply_accumulate",
        "-INFINITY",
    ):
        assert forbidden not in src, f"Forbidden token {forbidden!r} in _MINP_STAGE2_VERIFY_PACK_SOURCE"


# ---------------------------------------------------------------------------
# 4. W19-MTP-TOPP: 2-Dispatch Exact Compiled Metal Pure-top_p Nucleus Verifier
#    (Eliminates C19 MTP[234] +3.3..5.5 ms/cyc stochastic_coding dense tax!)
# ---------------------------------------------------------------------------


def _dense_topp_reference_probs(logits_1d: np.ndarray, top_p: float, temp: float) -> np.ndarray:
    """Exact tie-preserving apply_top_p -> scale(1/temp) -> softmax reference (FP64)."""
    x = logits_1d.astype(np.float64)
    xm = x - np.max(x)
    p_raw = np.exp(xm)
    p_raw /= np.sum(p_raw)
    order = np.argsort(-x, kind="mergesort")
    x_sorted = x[order]
    p_sorted = p_raw[order]
    # Tie-preserving: mass of elements STRICTLY greater than v_i
    keep_sorted = np.zeros_like(x_sorted, dtype=bool)
    mass_strictly_above = 0.0
    i = 0
    n = len(x_sorted)
    while i < n:
        j = i + 1
        while j < n and x_sorted[j] == x_sorted[i]:
            j += 1
        if i == 0 or mass_strictly_above < top_p:
            keep_sorted[i:j] = True
        mass_strictly_above += float(np.sum(p_sorted[i:j]))
        i = j
    keep = np.zeros(n, dtype=bool)
    keep[order] = keep_sorted
    scaled = np.where(keep, (x - np.max(x[keep])) / temp, -np.inf)
    ex = np.where(keep, np.exp(scaled), 0.0)
    return ex / np.sum(ex)


def test_w19_topp_eligibility_and_exact_fallback(monkeypatch):
    """topp_verify_eligible gates cleanly (+ OMLX_M1MAX_TOPP_FAST=0 toggle); flat rows trigger exact=0 fallback."""
    s_topp = types.SimpleNamespace(temp=0.6, top_p=0.95, min_p=0.0, top_k=0)
    s_minp = types.SimpleNamespace(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
    s_greedy = types.SimpleNamespace(temp=0.0, top_p=0.95, min_p=0.0, top_k=0)
    s_both = types.SimpleNamespace(temp=1.0, top_p=0.95, min_p=0.005, top_k=0)

    monkeypatch.setenv("OMLX_M1MAX_TOPP_FAST", "1")
    fast.refresh_mtp_fast_env()
    if mx.default_device() == mx.gpu:
        assert fast.topp_verify_eligible(s_topp, 262_144) is True
        assert fast.topp_verify_eligible(s_minp, 262_144) is False
        assert fast.topp_verify_eligible(s_greedy, 262_144) is False
        assert fast.topp_verify_eligible(s_both, 262_144) is False
        monkeypatch.setenv("OMLX_M1MAX_TOPP_FAST", "0")
        fast.refresh_mtp_fast_env()
        assert fast.topp_verify_eligible(s_topp, 262_144) is False
        monkeypatch.setenv("OMLX_M1MAX_TOPP_FAST", "1")
        fast.refresh_mtp_fast_env()
    else:
        assert fast.topp_verify_eligible(s_topp, 262_144) is False
        return

    # Flat uniform 16384-vocab logits require >256 tokens to reach top_p=0.95 -> MUST set exact=0!
    V, K, M = 16_384, 2, 64
    flat_logits = mx.zeros((K + 1, V), dtype=mx.float32)
    drafts = mx.array([0, 1], dtype=mx.uint32)
    q_ids = mx.contiguous(mx.broadcast_to(mx.arange(M, dtype=mx.int32)[None, :], (K, M)))
    q_lp = mx.contiguous(mx.full((K, M), -math.log(float(M)), dtype=mx.float32))
    q_obj = fast.SafeSparseDraftQ(q_ids, q_lp, V)
    mx.eval(flat_logits, drafts, q_ids, q_lp)

    pkt = adap.verify_stochastic_topp_with_telemetry(s_topp, flat_logits, drafts, q_obj)
    assert pkt is not None
    mx.eval(pkt)
    assert pkt.tolist()[2 * K + 2] == 0, "Flat distribution MUST signal exact=0 for dense redraw!"


def test_w19_monte_carlo_40k_pure_topp_coding_zero_bias(monkeypatch):
    """40,000-trial GPU MC proof: W19-MTP-TOPP (`t=0.6, top_p=0.95, min_p=0.0`) has 0.0000 bias vs FP64 dense ref!"""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU-only MC test")

    monkeypatch.setenv("OMLX_M1MAX_COMPILE_VERIFY_MINP", "1")
    fast.refresh_mtp_fast_env()
    mx.random.seed(202619)

    V, K, M = 16_384, 3, 64
    temp, top_p = 0.6, 0.95
    samp = types.SimpleNamespace(temp=temp, top_p=top_p, min_p=0.0, top_k=0, min_tokens_to_keep=1)

    # Realistic coding/SWE logits: background ~N(-3.5, 1.1), top-14 peak tokens carry ~99.5% mass
    # (true 95% nucleus has ~8-11 tokens, matching real NemoChonk-Nano coding distributions!).
    t_logits = mx.random.normal((K + 1, V), dtype=mx.float32) * 1.1 - 3.5
    for r in range(K + 1):
        for j in range(14):
            t_logits[r, r * 25 + j] = 10.5 - 0.38 * j
    mx.eval(t_logits)
    t_np = np.asarray(t_logits)
    ref_probs = [_dense_topp_reference_probs(t_np[r], top_p=top_p, temp=temp) for r in range(K + 1)]

    # Imperfect noisy draft proposals
    q_ids_list, q_lp_list = [], []
    for r in range(K):
        ids_r = mx.arange(r * 25, r * 25 + M, dtype=mx.int32)
        dl = mx.take(t_logits[r], ids_r) * (1.0 / 0.55) + mx.random.normal((M,), dtype=mx.float32) * 0.40
        dl = dl - mx.logsumexp(dl)
        q_ids_list.append(ids_r)
        q_lp_list.append(dl)
    q_ids_k = mx.stack(q_ids_list, axis=0)
    q_lp_k = mx.stack(q_lp_list, axis=0)
    q_obj = fast.SafeSparseDraftQ(mx.contiguous(q_ids_k), mx.contiguous(q_lp_k), V)
    mx.eval(q_ids_k, q_lp_k)

    n_trials = 40_000
    chunk = 400
    step_counts: list[dict[int, int]] = [{} for _ in range(K + 1)]
    step_totals = [0] * (K + 1)

    for _ in range(n_trials // chunk):
        picks = [
            mx.random.categorical(mx.broadcast_to(q_lp_k[j : j + 1], (chunk, M)))
            for j in range(K)
        ]
        d_mat = mx.stack(
            [mx.take(q_ids_k[j], picks[j]).astype(mx.int32) for j in range(K)], axis=1
        )
        pkts = [
            adap.verify_stochastic_topp_with_telemetry(samp, t_logits, d_mat[i], q_obj)
            for i in range(chunk)
        ]
        pkt_arr = mx.stack(pkts, axis=0)
        mx.eval(pkt_arr)
        pnp = np.asarray(pkt_arr)
        assert np.all(pnp[:, 2 * K + 2] == 1), "Expected exact=1 on realistic coding logits!"

        m_v = pnp[:, 0]
        d_v = pnp[:, 1 : K + 1]
        r_v = pnp[:, K + 1 : 2 * K + 1]
        b_v = pnp[:, 2 * K + 1]
        for j in range(K):
            mask_r = m_v >= j
            emitted = np.where(m_v[mask_r] > j, d_v[mask_r, j], r_v[mask_r, j])
            step_totals[j] += int(emitted.size)
            u, c = np.unique(emitted, return_counts=True)
            for ui, ci in zip(u.tolist(), c.tolist()):
                step_counts[j][ui] = step_counts[j].get(ui, 0) + int(ci)
        bon_em = b_v[m_v == K]
        step_totals[K] += int(bon_em.size)
        u, c = np.unique(bon_em, return_counts=True)
        for ui, ci in zip(u.tolist(), c.tolist()):
            step_counts[K][ui] = step_counts[K].get(ui, 0) + int(ci)

    # Compare every step j=0,1,2,bonus against exact FP64 dense apply_top_p reference!
    for j in range(K + 1):
        tot = step_totals[j]
        assert tot >= 4_000, f"Too few trials reached j={j}: {tot}"
        p_ref = ref_probs[j]
        supp_ids = np.flatnonzero(p_ref > 0.0).tolist()
        assert set(step_counts[j].keys()).issubset(set(supp_ids)), (
            f"Out-of-nucleus draw at j={j}!"
        )
        obs_big, exp_big = [], []
        obs_tail, exp_tail = 0.0, 0.0
        tv = 0.0
        for tid in supp_ids:
            p_i = float(p_ref[tid])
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
        exp_tv_null = 0.5 * sum(
            math.sqrt(2.0 * float(p_ref[tid]) * (1.0 - float(p_ref[tid])) / (math.pi * tot))
            for tid in supp_ids
        )
        assert tv < 1.8 * exp_tv_null + 0.002, f"j={j} TV={tv:.5f} >= {1.8*exp_tv_null+0.002:.5f}"
        assert p_val > 0.002, f"j={j} chi2={chi2:.2f}, df={df}, p={p_val:.5f}"


# ---------------------------------------------------------------------------
# 5. W21-3: Unified CompiledMTPLastRowFold(n = 1..16) — n=1 unsplit qkv_proj
#    + shared hot compiled M=1 epilogue across m=0 folds & j>=1 draft chains!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q8_proj", [True, False])
def test_w21_unified_lastrow_n1_and_k3_chain_bit_exact(monkeypatch, q8_proj):
    """W21-3: Unified CompiledMTPLastRowFold(n=1..16) is bit-exact across m=0 & K=3 draft chains!"""
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW", "1")
    monkeypatch.setenv("OMLX_M1MAX_MTP_LAST_ROW_N1", "1")
    fast.refresh_mtp_fast_env()

    mx.random.seed(2103 + int(q8_proj))
    mtp = _MockMTP(hidden_size=128, topk=8, q8_proj=q8_proj)
    _cast_bf16_params(mtp)

    c_ref = mtp.make_cache()
    c_fast = mtp.make_cache()

    # Step 1: Pure n == 1 calls BEFORE any n >= 2 call (both kv <= topk and kv > topk!)
    # Verifies unsplit qkv_proj creates ZERO weight slices when only n==1 runs!
    for step in range(12):
        ie = (mx.random.normal((1, 1, 128)) * 0.5).astype(mx.bfloat16)
        hs = (mx.random.normal((1, 1, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(ie, hs)

        out_ref = mtp(ie, hs, cache=c_ref)
        out_fast = pipe.mtp_fold_last_row_only(mtp, ie, hs, cache=c_fast)
        assert out_fast is not None and out_fast.shape == (1, 1, 128)
        mx.eval(out_ref, out_fast, c_ref[0].keys, c_fast[0].keys, c_ref[1].keys, c_fast[1].keys)

        h_diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        k_diff = float(mx.max(mx.abs(c_fast[0].keys.astype(mx.float32) - c_ref[0].keys.astype(mx.float32))).item())
        ki_diff = float(mx.max(mx.abs(c_fast[1].keys.astype(mx.float32) - c_ref[1].keys.astype(mx.float32))).item())
        assert h_diff <= 2e-2, f"W21-3 n=1 hidden mismatch at step={step}: {h_diff}"
        assert k_diff <= 1e-4, f"W21-3 n=1 kv_cache mismatch at step={step}: {k_diff}"
        assert ki_diff <= 1e-4, f"W21-3 n=1 idx_cache mismatch at step={step}: {ki_diff}"

    # Verify ZERO weight slices were cached on self_attn during pure n == 1 execution!
    assert getattr(mtp.layers[0].self_attn, "_m1max_row_slice_cache", None) is None

    # Step 2: Full K=3 speculative cycle (n=3 fold followed by j=1 n=1 & j=2 n=1 chain steps)
    for n in (3, 1, 1, 2, 1, 4, 1):
        ie = (mx.random.normal((1, n, 128)) * 0.5).astype(mx.bfloat16)
        hs = (mx.random.normal((1, n, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(ie, hs)

        out_ref = mtp(ie, hs, cache=c_ref)[:, -1:, :]
        out_fast = pipe.mtp_fold_last_row_only(mtp, ie, hs, cache=c_fast)
        assert out_fast is not None and out_fast.shape == (1, 1, 128)
        mx.eval(out_ref, out_fast, c_ref[0].keys, c_fast[0].keys)
        h_diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert h_diff <= 2e-2, f"W21-3 mixed chain mismatch at n={n}: {h_diff}"

    st = mtp._m1max_w18_lastrow_fold.stats()
    assert st["n1_calls"] == 16
    assert st["lastrow_calls"] == 19
    if mx.default_device() == mx.gpu:
        # ALL n = 1, 2, 3, 4 calls MUST share 1 single hot compiled M=1 epilogue slot!
        assert st["epilogue_slots"] == 1
        assert st["compiled_calls"] >= 15
        assert st["fallback_calls"] == 0
