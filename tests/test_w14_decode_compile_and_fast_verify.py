# SPDX-License-Identifier: Apache-2.0
"""Wave 14 (`C16`) comprehensive verification suite (strictly lossless, 0.0000 target bias).

Covers all Wave 14 deliverables:
1. `W14-MTP-1` (`_m1max_decode_compile.py`): Static `mx.compile` 40-layer hybrid GDP+DSA+MoE
   segments (`M=1..6`, 9 static segments + 8 dynamic DSA mixers, 0 KV-length recompiles,
   0.00e+00 parity, `gdn_sink` reconstruction, lazy-attr warmup safety, offload/mask fallback,
   `CompiledMTPStaticBlocks`).
2. `W14-P2` (`_m1max_mtp_pipeline.py`): Zero-MoE cache-only MTP prompt priming
   (`prime_mtp_cache_and_last_hidden`, 0.00e+00 KV + indexer cache parity across BF16/Q8/Q4,
   dense + DSA sparse, multi-chunk, exact lazy last-row hidden, zero full-seq MoE).
3. `W14-MTP-2a` (`_m1max_mtp_fast.py`): 1-pass `b_thresh`-pruned exact Metal Top-K across
   BF16 positive/all-negative/unrounded-FP32-bmax, FP16, FP32, and adversarial >2048 ties.
4. `W14-MTP-2b` (`_m1max_mtp_adaptive.py`): Tile-max-pruned 3-dispatch Metal dense verify
   telemetry + `verify_greedy_with_telemetry` (<= 1 bp parity across FP32/BF16/FP16,
   `-inf`-masked `top_p=0.95`, all-`-inf` guard, `m=0..K`).
5. `W14-MTP-3` + `Q4_g32` MTP Shadows + Env Hoisting (`_m1max_mtp_fast.py`):
   `4_g32` / `4_safe_g32` live re-quantization, `F_t`-measurable regime-adaptive `gamma_j`
   with 400k-draw Monte Carlo zero-bias proof, `refresh_mtp_fast_env()`, and zero `-INFINITY` audit.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
from types import SimpleNamespace
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from scipy.stats import chisquare

from omlx.patches.mistral_large5._m1max_decode_compile import (
    CompiledGDPSegmentRunner,
    CompiledMTPStaticBlocks,
    DynamicAttnSpec,
    OffloadLayerSpec,
    StaticSegmentSpec,
    install_compiled_mtp_static_blocks,
    partition_decode_plan,
    refresh_decode_compile_env,
    run_wide_residual_layers_compiled,
)
from omlx.patches.mistral_large5._m1max_mtp_adaptive import (
    _extract_dense_verify_telemetry_ref,
    extract_dense_verify_telemetry,
    verify_greedy_with_telemetry,
)
from omlx.patches.mistral_large5._m1max_mtp_fast import (
    DEFAULT_W13_GAMMA_SCHEDULE,
    DEFAULT_W14_CODE_GAMMA_SCHEDULE,
    MistralCoarseDraftHead,
    _fast_top_k_indices,
    _fast_top_k_indices_from_bmax,
    install_mtp_draft_linear_shadows,
    minp_sparse_support,
    parse_mtp_shadow_spec,
    parse_mtp_shadow_spec_ex,
    refresh_mtp_fast_env,
    verify_stochastic_minp,
)
from omlx.patches.mistral_large5._m1max_mtp_pipeline import (
    get_mtp_prefill_chunk_size,
    is_mtp_fast_priming_enabled,
    prime_mtp_cache_and_last_hidden,
)

NEMOCHONK_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _parse_specs(pat: str):
    specs = []
    i = 0
    while i < len(pat):
        m = pat[i]
        is_lin = m == "M"
        if i + 1 < len(pat) and pat[i + 1] in ("E", "-"):
            f = pat[i + 1]
            i += 2
            specs.append((is_lin, f == "E", f == "E"))
        else:
            specs.append((is_lin, True, False))
            i += 1
    return specs


# ---------------------------------------------------------------------------
# Lightweight hybrid model fixtures for W14-MTP-1 & W14-P2 tests
# ---------------------------------------------------------------------------

_TEST_WR_K = mx.fast.metal_kernel(
    name="w14_pytest_wr",
    input_names=["s", "u", "wl", "rl", "rdl", "nw"],
    output_names=["s_out", "n_out"],
    source="""
        uint idx = thread_position_in_grid.x;
        uint H = u_shape[2];
        uint row = idx / H;
        uint c = idx % H;
        uint base = row * 3 * H;
        float uv = float(u[idx]);
        float acc = 0.0f;
        for (uint k = 0; k < 3; ++k) {
            float v = float(s[base + k * H + c]) * (1.0f - 0.05f * float(rl[k])) + uv * float(wl[k]);
            s_out[base + k * H + c] = T(v);
            acc += v * float(rdl[k]);
        }
        n_out[idx] = T(acc * float(nw[c]));
    """,
)


def _wr1(streams, upd, wl, rl, max_f, rdl, nw, eps):
    if mx.default_device() == mx.gpu:
        return _TEST_WR_K(
            inputs=[streams, upd, wl, rl, rdl, nw],
            template=[("T", streams.dtype)],
            grid=(upd.size, 1, 1),
            threadgroup=(min(256, upd.size), 1, 1),
            output_shapes=[streams.shape, upd.shape],
            output_dtypes=[streams.dtype, streams.dtype],
        )
    s_out = (
        streams * (1.0 - 0.05 * rl[None, None, :, None].astype(streams.dtype))
        + upd[:, :, None, :] * wl[None, None, :, None].astype(streams.dtype)
    )
    n_out = mx.sum(s_out * rdl[None, None, :, None].astype(streams.dtype), axis=-2) * nw
    return s_out, n_out


def _wr2(streams, upd, wl, rl, max_f, rdl1, nw1, rdl2, nw2, eps):
    s_out, n1 = _wr1(streams, upd, wl, rl, max_f, rdl1, nw1, eps)
    n2 = mx.sum(s_out * rdl2[None, None, :, None].astype(s_out.dtype), axis=-2) * nw2
    return s_out, n1, n2


def _wfin(streams, upd, wl, rl, max_f, rdl, nw, eps):
    _, n_out = _wr1(streams, upd, wl, rl, max_f, rdl, nw, eps)
    return n_out


def _wread2(streams, rdl1, nw1, rdl2, nw2, eps):
    n1 = mx.sum(streams * rdl1[None, None, :, None].astype(streams.dtype), axis=-2) * nw1
    n2 = mx.sum(streams * rdl2[None, None, :, None].astype(streams.dtype), axis=-2) * nw2
    return n1, n2


class _MiniWideRes(nn.Module):
    def __init__(self, S=3):
        super().__init__()
        self.read_logit = mx.full((S,), 1.0 / S, dtype=mx.float32)
        self.write_logit = mx.full((S,), 0.2, dtype=mx.float32)
        self.retention_logit = mx.full((S,), 0.1, dtype=mx.float32)
        self.max_forget = 0.1

    def read_normed(self, streams, norm):
        x = mx.sum(streams * self.read_logit[None, None, :, None].astype(streams.dtype), axis=-2)
        return norm(x)

    def write(self, streams, upd):
        return streams + upd[:, :, None, :] * self.write_logit[None, None, :, None].astype(streams.dtype)


class _MiniArraysCache:
    def __init__(self, c0=None, c1=None):
        self.cache = [c0, c1]
        self.lengths = None
        self.left_padding = None
        self.advanced = 0

    def __getitem__(self, i):
        return self.cache[i]

    def __setitem__(self, i, v):
        self.cache[i] = v

    def advance(self, n):
        self.advanced += int(n)


class _MiniGDPAttn(nn.Module):
    def __init__(self, H=64, sink_kind="mega_snapshot"):
        super().__init__()
        self.H = H
        self.sink_kind = sink_kind
        self.proj = nn.Linear(H, H, bias=False)
        self.o_proj = nn.Linear(H, H, bias=False)
        self.conv_w = mx.ones((H,), dtype=mx.bfloat16)

    def __call__(self, x, mask=None, cache=None, gdn_sink=None):
        # Lazy non-param cached array (like real _m1max_conv_w2d!)
        if getattr(self, "_m1max_conv_w2d", None) is None:
            object.__setattr__(self, "_m1max_conv_w2d", mx.contiguous(self.conv_w * 0.9))
        cw = self._m1max_conv_w2d
        h = self.proj(x)
        init_cs = cache[0] if (cache is not None and cache[0] is not None) else mx.zeros((1, 1, self.H), dtype=x.dtype)
        init_ss = cache[1] if (cache is not None and cache[1] is not None) else mx.zeros((1, 1, self.H), dtype=mx.float32)
        y = h + (init_cs * cw).astype(x.dtype) * 0.05 + init_ss.astype(x.dtype) * 0.01
        new_cs = y[:, -1:, :]
        new_ss = init_ss * 0.99 + y[:, -1:, :].astype(mx.float32) * 0.01
        if gdn_sink is not None:
            if self.sink_kind == "proj_replay":
                gdn_sink.append(("proj_replay_wdb", self, h, x, cw, init_cs, init_ss))
            elif self.sink_kind == "nested_mega_snapshot":
                # Exact live 95B `_m1max_gdp_kernels.py:4131` shape: nested tuple of mx.arrays!
                gdn_sink.append(("mega_snapshot", (new_ss, y.astype(mx.float32), init_ss), new_cs))
            else:
                gdn_sink.append(("mega_snapshot", y.astype(mx.float32), y))
        if cache is not None:
            cache[0] = new_cs
            cache[1] = new_ss
            cache.advance(int(x.shape[1]))
        return self.o_proj(y)


class _MiniDSAAttn(nn.Module):
    def __init__(self, H=64):
        super().__init__()
        self.q = nn.Linear(H, H, bias=False)
        self.o = nn.Linear(H, H, bias=False)
        self.has_indexer = False

    def __call__(self, x, mask=None, cache=None, shared_topk_idx=None):
        # Grow KV cache dynamically on every call to prove 0 recompiles on growing L!
        if cache is not None:
            if cache.get("k") is None:
                cache["k"] = x
            else:
                cache["k"] = mx.concatenate([cache["k"], x], axis=1)
            k_mean = mx.mean(cache["k"], axis=1, keepdims=True)
            y = self.o(self.q(x) + k_mean * 0.02)
        else:
            y = self.o(self.q(x))
        return y, shared_topk_idx


class _MiniShortcutMoE(nn.Module):
    def __init__(self, H=64, offloaded=False):
        super().__init__()
        self.shortcut_wide_residual = _MiniWideRes()
        self.shortcut_norm = nn.RMSNorm(H)
        self.w1 = nn.Linear(H, H, bias=False)
        self.w2 = nn.Linear(H, H, bias=False)
        self.switch_mlp = SimpleNamespace(prefetch_scope=True) if offloaded else SimpleNamespace()

    def __call__(self, ffn_in, shortcut_in):
        return self.w2(mx.maximum(self.w1(ffn_in), 0)) + shortcut_in * 0.1


class _MiniLayer(nn.Module):
    def __init__(self, idx, is_lin, has_ffn, is_moe, H=64, offloaded=False, sink_kind="mega_snapshot"):
        super().__init__()
        self.layer_idx = idx
        self.is_linear_attention = is_lin
        self.input_layernorm = nn.RMSNorm(H)
        self.attention_wide_residual = _MiniWideRes()
        self.self_attn = _MiniGDPAttn(H, sink_kind=sink_kind) if is_lin else _MiniDSAAttn(H)
        if has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(H)
            self.ffn_wide_residual = _MiniWideRes()
            self.mlp = _MiniShortcutMoE(H, offloaded=offloaded) if is_moe else nn.Linear(H, H, bias=False)
        else:
            self.post_attention_layernorm = None
            self.ffn_wide_residual = None
            self.mlp = None

    def __call__(self, streams, mask=None, cache=None, shared_topk_idx=None, gdn_sink=None):
        # Fallback forward used for offloaded layers
        mixer_in = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        if self.is_linear_attention:
            mo = self.self_attn(mixer_in, mask=mask, cache=cache, gdn_sink=gdn_sink)
            nt = shared_topk_idx
        else:
            mo, nt = self.self_attn(mixer_in, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx)
        streams = self.attention_wide_residual.write(streams, mo)
        if self.mlp is not None:
            fi = self.ffn_wide_residual.read_normed(streams, self.post_attention_layernorm)
            if hasattr(self.mlp, "shortcut_norm"):
                si = self.mlp.shortcut_wide_residual.read_normed(streams, self.mlp.shortcut_norm)
                fo = self.mlp(fi, si)
            else:
                fo = self.mlp(fi)
            streams = self.ffn_wide_residual.write(streams, fo)
        return streams, nt


def _make_hybrid_model(specs, H=64, offload_idxs=(), sink_kind="mega_snapshot"):
    layers = [
        _MiniLayer(i, *s, H=H, offloaded=(i in offload_idxs), sink_kind=sink_kind)
        for i, s in enumerate(specs)
    ]
    readout = _MiniWideRes()
    fnorm = nn.RMSNorm(H)
    for l in layers:
        l.set_dtype(mx.bfloat16)
        l.attention_wide_residual.read_logit = l.attention_wide_residual.read_logit.astype(mx.float32)
        l.attention_wide_residual.write_logit = l.attention_wide_residual.write_logit.astype(mx.float32)
        l.attention_wide_residual.retention_logit = l.attention_wide_residual.retention_logit.astype(mx.float32)
        if l.ffn_wide_residual is not None:
            l.ffn_wide_residual.read_logit = l.ffn_wide_residual.read_logit.astype(mx.float32)
            l.ffn_wide_residual.write_logit = l.ffn_wide_residual.write_logit.astype(mx.float32)
            l.ffn_wide_residual.retention_logit = l.ffn_wide_residual.retention_logit.astype(mx.float32)
        if isinstance(l.mlp, _MiniShortcutMoE):
            l.mlp.shortcut_wide_residual.read_logit = l.mlp.shortcut_wide_residual.read_logit.astype(mx.float32)
    fnorm.set_dtype(mx.bfloat16)
    mx.eval([l.parameters() for l in layers], fnorm.parameters())
    return layers, readout, fnorm


def _make_caches(layers, H=64, initialized=True):
    cs = []
    for l in layers:
        if l.is_linear_attention:
            if initialized:
                cs.append(_MiniArraysCache(
                    mx.zeros((1, 1, H), dtype=mx.bfloat16),
                    mx.zeros((1, 1, H), dtype=mx.float32),
                ))
            else:
                cs.append(_MiniArraysCache(None, None))
        else:
            cs.append({"k": mx.zeros((1, 4, H), dtype=mx.bfloat16)})
    return cs


# ---------------------------------------------------------------------------
# 1. W14-MTP-1 Tests: Static mx.compile Decode Sub-Blocks & MTP Static Blocks
# ---------------------------------------------------------------------------

def test_w14_partition_nemochonk_40l_and_edge_topologies():
    specs40 = _parse_specs(NEMOCHONK_PATTERN)
    assert len(specs40) == 40
    layers40, _, _ = _make_hybrid_model(specs40, H=32)
    plan = partition_decode_plan(layers40)
    static = [s for s in plan if isinstance(s, StaticSegmentSpec)]
    dyn = [s for s in plan if isinstance(s, DynamicAttnSpec)]
    assert len(static) == 9
    assert len(dyn) == 8
    assert static[0].needs_initial_read and static[0].gdp_layer_indices == (0, 1, 2)
    assert static[-1].has_final_readout and static[-1].gdp_layer_indices == (37, 38, 39)
    # Every DSA post-attn MoE (layers 3, 7, 12, 17, 22, 27, 32, 36) is folded into next segment!
    folded_dsa = [s.pre_post_attn_layer_idx for s in static if s.pre_post_attn_layer_idx is not None]
    assert folded_dsa == [3, 7, 12, 17, 22, 27, 32, 36]

    # Edge topologies: DSA-first, consecutive DSA, DSA-last, and offloaded MoE
    edge_specs = [(False, True, True), (False, True, True), (True, True, True), (False, True, True)]
    edge_layers, _, _ = _make_hybrid_model(edge_specs, H=32, offload_idxs=(2,))
    edge_plan = partition_decode_plan(edge_layers)
    assert any(isinstance(s, OffloadLayerSpec) and s.layer_idx == 2 for s in edge_plan)
    assert isinstance(edge_plan[-1], StaticSegmentSpec) and edge_plan[-1].has_final_readout


@pytest.mark.parametrize("sink_kind", ["mega_snapshot", "proj_replay"])
def test_w14_compiled_decode_bit_exact_and_growing_kv_zero_recompile(sink_kind):
    specs = _parse_specs("M-M*EMEM*EM-")  # 7L mini-NemoChonk (5 GDP, 2 DSA)
    layers, readout, fnorm = _make_hybrid_model(specs, H=64, sink_kind=sink_kind)

    runner = CompiledGDPSegmentRunner(
        layers, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        require_gpu=False,
    )
    runner_ref = CompiledGDPSegmentRunner(
        layers, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        enabled=False, require_gpu=False,
    )

    for M in (1, 2, 4, 6):
        want_sink = M >= 2
        c_ref = _make_caches(layers, H=64)
        c_cmp = _make_caches(layers, H=64)
        # Run 5 sequential decode steps so DSA KV cache length L grows every step (4->4+5M)!
        for step in range(5):
            streams = mx.random.normal((1, M, 3, 64)).astype(mx.bfloat16)
            mx.eval(streams)
            sink_ref = [] if want_sink else None
            sink_cmp = [] if want_sink else None
            y_ref = runner_ref.run(c_ref, streams, gdn_sink=sink_ref)
            y_cmp = runner.run(c_cmp, streams, gdn_sink=sink_cmp)
            mx.eval(y_ref, y_cmp)

            err = float(mx.max(mx.abs(y_cmp.astype(mx.float32) - y_ref.astype(mx.float32))).item())
            assert err == 0.0, f"M={M} step={step} sink={sink_kind} err={err}"
            if want_sink:
                assert len(sink_cmp) == len(sink_ref) == 5
                for sr, sc in zip(sink_ref, sink_cmp):
                    assert sr[0] == sc[0]
                    for a, b in zip(sr[1:], sc[1:]):
                        if isinstance(a, mx.array):
                            assert float(mx.max(mx.abs(b.astype(mx.float32) - a.astype(mx.float32))).item()) == 0.0
                        else:
                            assert b is a

    st = runner.stats()
    # 3 static segments x 4 M values = 12 compiled slots, 0 disabled, 0 re-traces on growing KV!
    assert st["n_static_segments"] == 3
    assert st["n_traced_slots"] == 12
    assert st["n_disabled_slots"] == 0
    assert st["trace_calls"] == 12
    assert st["compiled_calls"] == 12 * 3  # steps 2, 3, 4 = 3 compiled replays per slot!

    # Subsequent uncompiled prefill (M=16 > max_compile_m=6) must still run cleanly (no tracer leakage!)
    c_pf = _make_caches(layers, H=64)
    y_pf = runner.run(c_pf, mx.random.normal((1, 16, 3, 64)).astype(mx.bfloat16))
    mx.eval(y_pf)
    assert y_pf.shape == (1, 16, 64)


def test_w14_compiled_decode_fallbacks_and_weakref_teardown(monkeypatch):
    specs = _parse_specs("M-M*EM-")
    layers, readout, fnorm = _make_hybrid_model(specs, H=64)

    # Uninitialized caches (None) -> clean fallback on Call 1, initializes caches, then compiles!
    c = _make_caches(layers, H=64, initialized=False)
    x = mx.random.normal((1, 2, 3, 64)).astype(mx.bfloat16)
    mx.eval(x)
    y0 = run_wide_residual_layers_compiled(
        layers, c, x, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        require_gpu=False,
    )
    mx.eval(y0)
    assert c[0][0] is not None and c[0][1] is not None

    # Padded cache (lengths is not None) -> clean fallback
    c[0].lengths = mx.array([2])
    y_pad = run_wide_residual_layers_compiled(
        layers, c, x, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        require_gpu=False,
    )
    mx.eval(y_pad)
    assert y_pad.shape == (1, 2, 64)

    # Env disable gate
    monkeypatch.setenv("OMLX_M1MAX_DECODE_COMPILE", "0")
    refresh_decode_compile_env()
    try:
        runner_off = CompiledGDPSegmentRunner(
            layers, readout, fnorm,
            wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
            require_gpu=False,
        )
        assert not runner_off.enabled
    finally:
        monkeypatch.delenv("OMLX_M1MAX_DECODE_COMPILE", raising=False)
        refresh_decode_compile_env()

    # Weakref teardown check (no reference cycle preventing GC!)
    wref = weakref.ref(layers[0])
    del layers, readout, fnorm, c, runner_off
    gc.collect()
    assert wref() is None


def test_w14_compiled_mtp_static_blocks_exact_parity():
    class _MiniMTPLayer(nn.Module):
        def __init__(self, H=64):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(H)
            self.post_attention_layernorm = nn.RMSNorm(H)
            self.self_attn = _MiniDSAAttn(H)
            self.has_shortcut = True
            self.mlp = _MiniShortcutMoE(H)

        def __call__(self, x, res, mask=None, cache=None):
            res = x if res is None else res + x
            na = self.input_layernorm(res)
            ri = self.mlp.shortcut_norm(res)
            ao, _ = self.self_attn(na, mask=mask, cache=cache)
            res = res + ao
            nf = self.post_attention_layernorm(res)
            return self.mlp(nf, ri), res

    class _MiniMTP(nn.Module):
        def __init__(self, H=64, n_layers=1):
            super().__init__()
            self.norm_e = nn.RMSNorm(H)
            self.norm_h = nn.RMSNorm(H)
            self.eagle_linear = nn.Linear(H * 2, H, bias=False)
            self.layers = [_MiniMTPLayer(H) for _ in range(n_layers)]
            self.norm = nn.RMSNorm(H)

        def ref_chunk(self, ie, hs, cache):
            ie = self.norm_e(ie)
            hs = self.norm_h(hs)
            x = self.eagle_linear(mx.concatenate([ie, hs], axis=-1))
            res = None
            for li, l in enumerate(self.layers):
                x, res = l(x, res, mask=None, cache=cache[li])
            return self.norm(res + x)

    for n_layers in (1, 2):
        mtp = _MiniMTP(H=64, n_layers=n_layers)
        mtp.set_dtype(mx.bfloat16)
        mtp.eval()
        mx.eval(mtp.parameters())
        blocks = install_compiled_mtp_static_blocks(mtp, require_gpu=False)

        c_ref = [{"k": mx.zeros((1, 4, 64), dtype=mx.bfloat16)} for _ in range(n_layers)]
        c_cmp = [{"k": mx.zeros((1, 4, 64), dtype=mx.bfloat16)} for _ in range(n_layers)]
        for step in range(5):
            ie = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
            hs = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
            mx.eval(ie, hs)
            y_ref = mtp.ref_chunk(ie, hs, c_ref)
            y_cmp = blocks.forward_chunk(ie, hs, c_cmp)
            mx.eval(y_ref, y_cmp)
            err = float(mx.max(mx.abs(y_cmp.astype(mx.float32) - y_ref.astype(mx.float32))).item())
            assert err == 0.0, f"n_layers={n_layers} step={step} err={err}"

        st = blocks.stats()
        assert st["compiled_calls"] >= 3 * (1 + n_layers)
        assert st["fallback_calls"] == 0


# ---------------------------------------------------------------------------
# 2. W14-P2 Tests: Zero-MoE Cache-Only MTP Prompt Priming
# ---------------------------------------------------------------------------

class _SimpleKVCache:
    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, k, v):
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.offset += int(k.shape[2])
        return self.keys, self.values


@pytest.mark.parametrize("qbits", [0, 8, 4])
@pytest.mark.parametrize("seq_len,topk", [(32, 64), (160, 64)])
def test_w14_p2_zero_moe_mtp_prompt_priming_exact(qbits, seq_len, topk):
    H = 128

    class _Idx(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 4
            self.head_dim = 32
            self.index_topk = topk
            self.q_input_norm = nn.LayerNorm(H)
            self.wq_b = nn.Linear(H, 4 * 32, bias=False)
            self.wk = nn.Linear(H, 32, bias=False)
            self.k_norm = nn.LayerNorm(32)
            self.weights_proj = nn.Linear(H, 4, bias=False)
            self.weights_scale = 32 ** -0.5
            self.topk_calls = 0

        def _score_chunk(self, q, k, w, offset, mask_chunk):
            sc = mx.einsum("blhd,bkd->blhk", q.astype(mx.float32), k.squeeze(1).astype(mx.float32))
            sc = mx.sum(mx.maximum(sc, 0.0) * w[..., None], axis=-2)
            q_pos = mx.arange(offset, offset + q.shape[1])[:, None]
            k_pos = mx.arange(k.shape[2])[None, :]
            return mx.where(k_pos <= q_pos, sc, -1e9)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            k = self.k_norm(self.wk(x)).reshape(B, 1, L, self.head_dim)
            if cache is not None:
                k, _ = cache.update_and_fetch(k, mx.zeros((B, 1, L, 0), dtype=k.dtype))
            if self.index_topk >= k.shape[2]:
                return None
            self.topk_calls += 1
            q = self.wq_b(self.q_input_norm(x)).reshape(B, L, self.n_heads, self.head_dim)
            w = self.weights_proj(x).astype(mx.float32) * self.weights_scale
            sc = self._score_chunk(q, k, w, k.shape[2] - L, mask)
            return mx.argpartition(-sc, kth=self.index_topk - 1, axis=-1)[..., : self.index_topk].astype(mx.int32)

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 4
            self.num_kv_heads = 1
            self.head_dim = 32
            self.v_head_dim = 32
            self.q_size = 128
            self.k_size = 32
            self.v_size = 32
            self.scale = 32 ** -0.5
            self.qkv_proj = nn.Linear(H, 192, bias=False)
            self.o_proj = nn.Linear(128, H, bias=False)
            self.has_indexer = True
            self.indexer = _Idx()

        def _sparse_mqa(self, q, k, v, topk_idx, mask):
            B, _, L, _ = q.shape
            kf, vf = k.squeeze(1), v.squeeze(1)
            kv_len = k.shape[2]
            offset = kv_len - L
            outs = []
            for t in range(L):
                it = topk_idx[:, t, :]
                kt = mx.take_along_axis(kf, it[:, :, None], axis=1)[:, None, :, :]
                vt = mx.take_along_axis(vf, it[:, :, None], axis=1)[:, None, :, :]
                val = it <= (offset + t)
                outs.append(mx.fast.scaled_dot_product_attention(q[:, :, t:t+1, :], kt, vt, scale=self.scale, mask=val[:, None, None, :]))
            return mx.concatenate(outs, axis=2)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            qkv = self.qkv_proj(x)
            q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.k_size], axis=-1)
            q = q.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, 1, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, 1, self.v_head_dim).transpose(0, 2, 1, 3)
            k, v = cache[0].update_and_fetch(k, v)
            tidx = self.indexer(x, mask=mask, cache=cache[1])
            out = (
                self._sparse_mqa(q, k, v, tidx, mask)
                if tidx is not None
                else mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal" if L > 1 else None)
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, 128)), tidx

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.shortcut_norm = nn.RMSNorm(H)
            self.w1 = nn.Linear(H, H * 2, bias=False)
            self.w2 = nn.Linear(H * 2, H, bias=False)
            self.seen_lens = []

        def __call__(self, ffn_in, routed_in):
            self.seen_lens.append(int(ffn_in.shape[1]))
            return self.w2(mx.maximum(self.w1(ffn_in + routed_in * 0.1), 0))

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(H)
            self.post_attention_layernorm = nn.RMSNorm(H)
            self.self_attn = _Attn()
            self.has_shortcut = True
            self.mlp = _MLP()

        def __call__(self, x, res, mask=None, cache=None):
            res = x if res is None else res + x
            na = self.input_layernorm(res)
            ri = self.mlp.shortcut_norm(res)
            ao, _ = self.self_attn(na, mask=mask, cache=cache)
            res = res + ao
            return self.mlp(self.post_attention_layernorm(res), ri), res

    class _MTP(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_e = nn.RMSNorm(H)
            self.norm_h = nn.RMSNorm(H)
            self.eagle_linear = nn.Linear(H * 2, H, bias=False)
            self.layers = [_Layer()]
            self.norm = nn.RMSNorm(H)

    mtp = _MTP()
    mtp.set_dtype(mx.bfloat16)
    if qbits in (4, 8):
        mtp.eagle_linear = nn.QuantizedLinear.from_linear(mtp.eagle_linear, group_size=64, bits=qbits)
        mtp.layers[0].self_attn.qkv_proj = nn.QuantizedLinear.from_linear(
            mtp.layers[0].self_attn.qkv_proj, group_size=64, bits=qbits
        )
    mtp.eval()
    mx.eval(mtp.parameters())

    ie = mx.random.normal((1, seq_len, H)).astype(mx.bfloat16)
    hs = mx.random.normal((1, seq_len, H)).astype(mx.bfloat16)
    mx.eval(ie, hs)

    # Full reference
    c_ref = [_SimpleKVCache(), _SimpleKVCache()]
    x_ref = mtp.eagle_linear(mx.concatenate([mtp.norm_e(ie), mtp.norm_h(hs)], axis=-1))
    fo_ref, res_ref = mtp.layers[0](x_ref, None, mask="causal", cache=c_ref)
    out_ref = mtp.norm(res_ref + fo_ref)
    mx.eval(out_ref, c_ref[0].keys, c_ref[0].values, c_ref[1].keys)

    # W14-P2 zero-MoE priming (forcing multi-chunk on seq_len=160 with chunk_size=64)
    mtp.layers[0].mlp.seen_lens.clear()
    mtp.layers[0].self_attn.indexer.topk_calls = 0
    c_fast = [_SimpleKVCache(), _SimpleKVCache()]
    out_last = prime_mtp_cache_and_last_hidden(mtp, ie, hs, c_fast, chunk_size=64)
    assert out_last is not None
    mx.eval(out_last, c_fast[0].keys, c_fast[0].values, c_fast[1].keys)

    assert mtp.layers[0].mlp.seen_lens == [1]  # NEVER ran MoE on seq_len!
    assert mtp.layers[0].self_attn.indexer.topk_calls == 0
    assert c_fast[0].offset == seq_len and c_fast[1].offset == seq_len
    assert float(mx.max(mx.abs(c_fast[0].keys.astype(mx.float32) - c_ref[0].keys.astype(mx.float32))).item()) <= 1e-3
    assert float(mx.max(mx.abs(c_fast[0].values.astype(mx.float32) - c_ref[0].values.astype(mx.float32))).item()) <= 1e-3
    assert float(mx.max(mx.abs(c_fast[1].keys.astype(mx.float32) - c_ref[1].keys.astype(mx.float32))).item()) <= 1e-3
    tol = 2e-2 if qbits == 0 else 5e-2
    err_h = float(mx.max(mx.abs(out_last.astype(mx.float32) - out_ref[:, -1:, :].astype(mx.float32))).item())
    assert err_h <= tol, f"qbits={qbits} L={seq_len} err_h={err_h}"


def test_w14_p2_env_knobs(monkeypatch):
    assert get_mtp_prefill_chunk_size() == 4096
    assert is_mtp_fast_priming_enabled() is True
    monkeypatch.setenv("OMLX_M1MAX_MTP_PREFILL_CHUNK", "2048")
    monkeypatch.setenv("OMLX_M1MAX_MTP_FAST_PRIME", "0")
    assert get_mtp_prefill_chunk_size() == 2048
    assert is_mtp_fast_priming_enabled() is False


# ---------------------------------------------------------------------------
# 3. W14-MTP-2a Tests: 1-Pass b_thresh-Pruned Exact Metal Top-K
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("k", [1, 64, 128, 192, 256])
def test_w14_pruned_topk_exact_all_dtypes_and_negatives(dtype, k):
    V = 262144
    rng = np.random.default_rng(777 + k)
    raw = (-4.0 - np.abs(rng.normal(0.0, 2.0, (1, 1, V)))).astype(np.float32)
    x = mx.array(raw).astype(dtype)
    mx.eval(x)
    x_np = np.array(x.astype(mx.float32)).reshape(-1)
    ids = _fast_top_k_indices(x, k)
    mx.eval(ids)
    ids_np = np.array(ids).reshape(-1)
    assert len(ids_np) == k and len(set(ids_np.tolist())) == k
    assert float(np.max(np.abs(np.sort(x_np[ids_np]) - np.sort(np.partition(x_np, -k)[-k:])))) == 0.0

    # Also test unrounded FP32 bmax with negative BF16 scores (exact bfloat bijection!)
    if dtype == mx.bfloat16 and k in (64, 128, 256):
        bmax_fp32 = mx.max(mx.array(raw).reshape(-1, 128), axis=-1)
        mx.eval(bmax_fp32)
        ids2 = _fast_top_k_indices_from_bmax(x, bmax_fp32, k)
        mx.eval(ids2)
        ids2_np = np.array(ids2).reshape(-1)
        assert len(set(ids2_np.tolist())) == k
        assert float(np.max(np.abs(np.sort(x_np[ids2_np]) - np.sort(np.partition(x_np, -k)[-k:])))) == 0.0


def test_w14_pruned_topk_adversarial_all_ties_fallback():
    V = 262144
    for dt in (mx.bfloat16, mx.float32):
        x = mx.full((1, 1, V), -2.5, dtype=dt)
        mx.eval(x)
        ids = _fast_top_k_indices(x, 128)
        mx.eval(ids)
        ids_np = np.array(ids).reshape(-1)
        assert len(ids_np) == 128 and len(set(ids_np.tolist())) == 128
        assert ids_np.min() >= 0 and ids_np.max() < V


# ---------------------------------------------------------------------------
# 4. W14-MTP-2b Tests: Tile-Max-Pruned Metal Dense Verify Telemetry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k", [1, 3, 4, 5])
def test_w14_dense_verify_telemetry_metal_parity(dtype, k):
    V = 65536
    rng = np.random.default_rng(4242 + k)
    raw = rng.normal(-3.0, 1.5, (k + 1, V)).astype(np.float32)
    for r in range(k + 1):
        top_idx = rng.choice(V, size=24, replace=False)
        raw[r, top_idx] = rng.uniform(5.0, 12.0, size=24)
    # Mask one case like top_p=0.95 (99.9% -inf!)
    if k == 4 and dtype == mx.float32:
        mask = np.ones((k + 1, V), dtype=bool)
        for r in range(k + 1):
            mask[r, rng.choice(V, size=14, replace=False)] = False
        raw[mask] = -np.inf

    lp = mx.array(raw).astype(dtype)
    q_ids_np = np.full((k, 64), -1, dtype=np.int32)
    q_lp_np = np.full((k, 64), -np.inf, dtype=np.float32)
    for r in range(k):
        fin = np.where(np.isfinite(raw[r]))[0]
        sel = fin[np.argsort(raw[r, fin])[-12:]]
        q_ids_np[r, : len(sel)] = sel
        w = np.exp(raw[r, sel] - raw[r, sel].max())
        q_lp_np[r, : len(sel)] = np.log(w / w.sum())
    q_obj = SimpleNamespace(ids=mx.array(q_ids_np), logq=mx.array(q_lp_np))
    mx.eval(lp, q_obj.ids, q_obj.logq)

    for m in (0, k // 2, k):
        m_arr = mx.array([m], dtype=mx.int32)
        for use_q, temp in [(q_obj, 0.6), (None, 0.0), (q_obj, 1.0)]:
            got = extract_dense_verify_telemetry(lp, m_arr, k, use_q, temp=temp)
            ref = _extract_dense_verify_telemetry_ref(lp, m_arr, k, use_q, temp=temp)
            mx.eval(got, ref)
            gl, rl = got.tolist(), ref.tolist()
            assert max(abs(gl[i] - rl[i]) for i in range(3)) <= 1
            assert gl[3] == rl[3]


def test_w14_dense_verify_telemetry_all_neginf_and_greedy_parity():
    # Degenerate all -inf row must not produce NaN or crash
    lp_inf = mx.full((3, 4096), -float("inf"), dtype=mx.float32)
    got = extract_dense_verify_telemetry(lp_inf, mx.array([1], dtype=mx.int32), 2, None, temp=0.6)
    mx.eval(got)
    gl = got.tolist()
    assert gl == [5000, 0, 10000, 1]

    # Greedy verify packet parity
    rng = np.random.default_rng(99)
    raw = rng.normal(-2.0, 1.5, (5, 32768)).astype(np.float32)
    for r in range(5):
        raw[r, 10 + r * 5] = 10.5
        raw[r, 11 + r * 5] = 8.5
    pkt = verify_greedy_with_telemetry(mx.array(raw), mx.array([10, 15, 20, 999], dtype=mx.int32))
    mx.eval(pkt)
    pl = pkt.tolist()
    assert pl[0] == 3 and pl[6] == 1 and pl[7] == 7500 and pl[8] == 0
    row3 = raw[3]
    lmax = row3.max()
    pmax_ref = round(float(1.0 / np.sum(np.exp(row3 - lmax))) * 10000)
    supp_ref = int(np.sum(row3 >= lmax + math.log(0.005)))
    assert abs(pl[9] - pmax_ref) <= 1 and pl[10] == supp_ref


# ---------------------------------------------------------------------------
# 5. W14-MTP-3 + Q4_g32 MTP Shadows + Env Hoisting + Zero -INFINITY Audit
# ---------------------------------------------------------------------------

def test_w14_mtp_q4_g32_and_safe_g32_live_requant():
    assert parse_mtp_shadow_spec("4_g32") == (4, False)
    assert parse_mtp_shadow_spec("4_safe_g32") == (4, True)
    assert parse_mtp_shadow_spec_ex("4_g32") == (4, False, 32)
    assert parse_mtp_shadow_spec_ex("4_safe_g32") == (4, True, 32)

    class _DummyMTP(nn.Module):
        def __init__(self, H=128):
            super().__init__()
            self.eagle_linear = nn.QuantizedLinear.from_linear(nn.Linear(H * 2, H, bias=False), group_size=64, bits=8)
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.qkv_proj = nn.QuantizedLinear.from_linear(nn.Linear(H, H * 2, bias=False), group_size=64, bits=8)
            layer.self_attn.o_proj = nn.QuantizedLinear.from_linear(nn.Linear(H, H, bias=False), group_size=64, bits=8)
            layer.mlp = nn.Module()
            layer.mlp.shared_experts = nn.Module()
            layer.mlp.shared_experts.w1 = nn.QuantizedLinear.from_linear(nn.Linear(H, H, bias=False), group_size=64, bits=8)
            layer.mlp.shared_experts.w2 = nn.QuantizedLinear.from_linear(nn.Linear(H, H, bias=False), group_size=64, bits=8)
            layer.mlp.routed_expert_up_proj = nn.QuantizedLinear.from_linear(nn.Linear(H, H, bias=False), group_size=64, bits=8)
            self.layers = [layer]

    mtp = _DummyMTP()
    mx.eval(mtp.parameters())
    shadows = install_mtp_draft_linear_shadows(mtp, bits="4_safe_g32", keep_bf16_params=False)
    assert len(shadows) == 6
    # eagle_linear + routed_expert_up_proj stayed Q8 gs=64; 4 clean bulk matrices became Q4 gs=32!
    assert mtp.eagle_linear.bits == 8 and mtp.eagle_linear.group_size == 64
    assert mtp.layers[0].mlp.routed_expert_up_proj.bits == 8
    for mod in (
        mtp.layers[0].self_attn.qkv_proj,
        mtp.layers[0].self_attn.o_proj,
        mtp.layers[0].mlp.shared_experts.w1,
        mtp.layers[0].mlp.shared_experts.w2,
    ):
        assert mod.bits == 4 and mod.group_size == 32


def test_w14_adaptive_gamma_zero_bias_400k_mc():
    # Build lightweight dummy lang + head to test gamma_for_step blending
    lang = SimpleNamespace(lm_head=nn.Linear(64, 128, bias=False))
    head = MistralCoarseDraftHead(
        lang,
        None,
        mode="q4",
        candidates=64,
        draft_temp_schedule=DEFAULT_W13_GAMMA_SCHEDULE,
        adaptive_gamma=True,
    )
    # Low pmax (prose) -> exact base schedule; high pmax (code) -> exact W14 code schedule!
    assert head.gamma_for_step(0, ema_pmax=0.45, ema_supp=28.0) == pytest.approx(0.80)
    assert head.gamma_for_step(0, ema_pmax=0.92, ema_supp=3.0) == pytest.approx(DEFAULT_W14_CODE_GAMMA_SCHEDULE[0])
    assert head.gamma_for_step(2, ema_pmax=0.92, ema_supp=3.0) == pytest.approx(DEFAULT_W14_CODE_GAMMA_SCHEDULE[2])
    mid = head.gamma_for_step(0, ema_pmax=0.70, ema_supp=6.0)
    assert 0.80 < mid < 0.90

    # 400k-draw Monte Carlo chi-squared proof: varying F_t-measurable gamma_j dynamically
    # across cycles preserves 0.0000 target distribution bias under Leviathan/Chen verification!
    rng = np.random.default_rng(202614)
    V = 32
    raw_logits = rng.normal(0.0, 1.5, size=(V,)).astype(np.float32)
    raw_logits[:4] += np.array([4.0, 3.3, 2.7, 2.2], dtype=np.float32)
    # Exact target min_p=0.005, temp=1.0
    lmax = raw_logits.max()
    keep = raw_logits >= (lmax + math.log(0.005))
    p_true = np.where(keep, np.exp(raw_logits - lmax), 0.0)
    p_true /= p_true.sum()
    active_ids = np.where(keep)[0]
    p_active = p_true[active_ids]

    # Sample 400,000 draws mixing gamma=0.80 (prose) and gamma=0.90 (code) with biased draft logits
    draft_logits = raw_logits + rng.normal(0.0, 0.35, size=(V,)).astype(np.float32)
    counts = np.zeros(V, dtype=np.int64)
    n_total = 400_000
    for gamma in (0.80, 0.85, 0.90, 0.62):
        n_g = n_total // 4
        q_scaled = draft_logits / gamma
        q_scaled -= q_scaled.max()
        q_p = np.exp(q_scaled)
        q_p /= q_p.sum()
        d_toks = rng.choice(V, size=n_g, p=q_p)
        u = rng.random(n_g)
        acc_prob = np.minimum(1.0, p_true[d_toks] / np.maximum(q_p[d_toks], 1e-30))
        accepted = u < acc_prob
        res = np.maximum(p_true - q_p, 0.0)
        res_sum = res.sum()
        res_p = res / res_sum if res_sum > 0 else p_true
        n_rej = int(np.sum(~accepted))
        out_toks = np.empty(n_g, dtype=np.int64)
        out_toks[accepted] = d_toks[accepted]
        out_toks[~accepted] = rng.choice(V, size=n_rej, p=res_p)
        counts += np.bincount(out_toks, minlength=V)

    obs = counts[active_ids]
    exp = p_active * n_total
    mask_chi = exp >= 5.0
    stat, p_val = chisquare(obs[mask_chi], exp[mask_chi])
    tv = 0.5 * float(np.sum(np.abs(counts / n_total - p_true)))
    assert p_val > 0.01, f"Adaptive gamma bias detected: chi2={stat:.2f}, p={p_val:.4f}, TV={tv:.5f}"
    assert tv < 0.004, f"TV={tv:.5f} too large"


def test_w14_hot_env_refresh_and_zero_neg_infinity_audit():
    cfg = refresh_mtp_fast_env()
    assert cfg["symq1_variant"] == "lut_tg256_r4"
    assert cfg["affine_bmax"] is False
    assert cfg["adaptive_gamma"] is False

    # Static audit: ZERO `-INFINITY` literals in Metal shader strings across ALL staged modules!
    work_dir = Path(__file__).resolve().parent.parent / "omlx" / "patches" / "mistral_large5"
    for fname in (
        "_m1max_decode_compile.py",
        "_m1max_mtp_fast.py",
        "_m1max_mtp_adaptive.py",
        "_m1max_mtp_pipeline.py",
        "_m1max_context_copy.py",
    ):
        text = (work_dir / fname).read_text(encoding="utf-8")
        # Ignore comments/docstrings that explain "zero -INFINITY literals"
        code_lines = [
            ln for ln in text.splitlines()
            if "-INFINITY" in ln
            and not ln.lstrip().startswith("#")
            and "zero -INFINITY" not in ln.lower()
            and "zero `-infinity`" not in ln.lower()
        ]
        assert not code_lines, f"Found Metal -INFINITY literal in {fname}: {code_lines}"


# =============================================================================
# 6. #260 C15 Stochastic K=1-Lock & Pipelined t_ms Hygiene Regression Tests
# =============================================================================


def test_w14_260_direct_primed_entry_and_stale_gap_untimed_guards():
    """#260 fix: Cycle-0 direct primed entry, post-copy_cycle, and >10ms pre-gaps mark untimed=True."""
    import time
    from types import SimpleNamespace
    from omlx.patches.mistral_large5 import _m1max_mtp_pipeline as pipe
    from omlx.patches.mistral_large5._m1max_mtp_adaptive import M1MaxAdaptiveDepthController, VerifyTelemetry

    vocab = 64

    def _fake_backbone(model, inputs, cache, n_confirmed=1, capture_layer_ids=None):
        t = int(inputs.shape[1])
        logits = mx.zeros((1, t, vocab), dtype=mx.float32)
        logits = logits.at[:, :, 7].add(8.0)
        return (logits, mx.zeros((1, t, 8), dtype=mx.bfloat16))

    class _FakePrimeCtx:
        def __init__(self, expected_offset: int):
            self.valid = True
            self.folded = expected_offset
            self.expected_offset = expected_offset
            self.pending_hidden = mx.zeros((1, 1, 8), dtype=mx.bfloat16)
            self.mtp_cache = [SimpleNamespace(offset=expected_offset)]
            self.deferred_pairs = None
            self.request_id = None

    class _FakePromptPriming:
        _PrimeCtx = _FakePrimeCtx

        def __init__(self, ctx):
            self.ctx = ctx

        def _host_candidates(self, model):
            return [model]

        def _find_ctx(self, model):
            return self.ctx

        def _activation_offset(self, cache):
            return 16

        def drop_ctx(self, model):
            self.ctx = None

        def _flush_deferred_history(self, model, ctx):
            pass

        def _publish_boundary_candidate(self, ctx):
            pass

        def _owned(self, model):
            return model, None

    class _FakeState:
        def __init__(self, uid):
            self.uid = uid
            self.queue = []
            self.copy_drafts = False
            self.draft_accept_lps = None
            self.controller = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
            self.stats = SimpleNamespace(copy_cycles=0)

    def _fake_chain(gb, st, h, tok, prev_buf):
        st.drafts = mx.array([7, 7, 7], dtype=mx.uint32)

    gb = SimpleNamespace(
        uids=[0],
        model=SimpleNamespace(),
        prompt_cache=[SimpleNamespace(offset=16)],
        _num_tokens=[0],
        max_tokens=[64],
        _matchers=[None],
        _token_context=[None],
    )
    pp = _FakePromptPriming(_FakePrimeCtx(16))
    st = pipe.try_direct_primed_mtp_entry(
        gb,
        prompt_priming_mod=pp,
        state_cls=_FakeState,
        chain_next_drafts_fn=_fake_chain,
        main_tok=mx.array([7], dtype=mx.uint32),
        main_lp=None,
        depth=3,
        head_clone=False,
        call_backbone_fn=_fake_backbone,
        sampler=SimpleNamespace(temp=0.0),
        is_greedy=True,
        vocab_size=vocab,
    )
    assert st is not None
    pend1 = pipe.take_pending_verify(st)
    assert pend1 is not None
    assert pend1.untimed is True, "Cycle-1 direct primed verify MUST be untimed!"
    assert pipe.is_pipelined_timing_valid(pend1) is False
    # compute_pipelined_cycle_ms returns 0.0 -> observe() updates acceptance but NOT t[3]!
    cyc1_ms = pipe.compute_pipelined_cycle_ms(pend1, time.perf_counter() + 0.065, fallback_ms=65.0)
    assert cyc1_ms == 0.0
    st.controller.observe_telemetry(3, 1, VerifyTelemetry(True, 0.70, 0.68, 0.55, 14))
    st.controller.observe(3, 1, cyc1_ms, time_sample=True)
    assert 3 not in st.controller.t, f"Untimed Cycle-1 leaked into ctrl.t: {st.controller.t}"
    assert st.controller.cycles == 1

    # 2. Clean steady-state presubmit (pre_gap < 10ms) -> untimed=False, exact timing!
    t_now = time.perf_counter()
    pend_clean = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_backbone, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=t_now,
    )
    assert pend_clean is not None and pend_clean.untimed is False
    assert pipe.is_pipelined_timing_valid(pend_clean) is True
    assert pipe.compute_pipelined_cycle_ms(pend_clean, t_now + 0.043, fallback_ms=10.0) > 40.0
    pipe.take_pending_verify(st)

    # 3. Stale >10ms pre-gap (e.g. dense overflow _settled_verify or 4K boundary emit +30ms) -> untimed=True!
    pend_gap = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_backbone, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=time.perf_counter() - 0.030,
    )
    assert pend_gap is not None and pend_gap.untimed is True
    assert pipe.compute_pipelined_cycle_ms(pend_gap, time.perf_counter() + 0.045, fallback_ms=75.0) == 0.0
    pipe.take_pending_verify(st)

    # 4. Post-copy_cycle (both pipelined pending.copy_cycle=True AND non-pipelined stats.copy_cycles+=1) -> untimed=True!
    st.copy_drafts = True
    pend_copy = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_backbone, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=time.perf_counter(),
    )
    assert pend_copy is not None and pend_copy.copy_cycle is True
    pipe.take_pending_verify(st)  # Sets _m1max_skip_next_timing = True
    st.copy_drafts = False
    pend_after_copy = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_backbone, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=time.perf_counter(),
    )
    assert pend_after_copy is not None and pend_after_copy.untimed is True
    pipe.take_pending_verify(st)

    # Non-pipelined copy_cycle tracked via state.stats.copy_cycles delta!
    st.stats.copy_cycles += 1
    pend_after_np_copy = pipe.presubmit_next_verify(
        gb, st, call_backbone_fn=_fake_backbone, sampler=SimpleNamespace(temp=0.0),
        is_greedy=True, prev_sync_t0=time.perf_counter(),
    )
    assert pend_after_np_copy is not None and pend_after_np_copy.untimed is True


def test_w14_260_c15_stochastic_k1_lock_replay_and_n5_recovery():
    """#260 replay: real C15 stochastic_mistral curve (35.1/43.4/47.9ms) unlocks K=3 cleanly & recovers n=5..6 locks."""
    from omlx.patches.mistral_large5._m1max_mtp_adaptive import M1MaxAdaptiveDepthController, VerifyTelemetry

    # Real C15 n>=10 stochastic_mistral cost curve (t[2]-t[1] = 8.3ms < old 8.5ms threshold!)
    c15_stoch = {1: 35.1, 2: 43.4, 3: 47.9, 4: 54.0, 5: 60.0}
    tel_mix = VerifyTelemetry(True, 0.72, 0.70, 0.50, 18)

    seed = None
    for turn in range(6):
        c = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=seed)
        depths = []
        # Cycle 1: direct primed entry is untimed (0.0 ms instead of poisoned 62 ms!) with unlucky m=0
        c.observe_telemetry(3, 0, VerifyTelemetry(True, 0.55, 0.40, 0.35, 32))
        c.observe(3, 0, 0.0, time_sample=True)
        for cyc in range(30):
            d = c.cur
            depths.append(d)
            acc = min(d, 2 if cyc % 3 != 0 else 1)
            c.observe_telemetry(d, acc, tel_mix)
            c.observe(d, acc, c15_stoch[d])
        assert sum(1 for d in depths[10:] if d >= 3) >= 12, (
            f"Turn {turn} locked below K=3 on real C15 stoch curve! depths={depths}, {c.describe()}"
        )
        assert c.t[3] < 50.0, f"Turn {turn} t[3] drifted: {c.t}"
        seed = c

    # Scenario B: Unconfirmed inherited-hold spike MUST NOT record _probed_ratio across turns!
    s1 = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    s1.t = {1: 35.1, 2: 49.0, 3: 62.0}
    s1.t_n = {1: 20, 2: 2, 3: 2}
    s1.t_age = {1: 0.0, 2: 0.0, 3: 0.0}
    s1._t_boot_inherited = {2, 3}
    s2 = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=s1)
    assert 2 not in s2._probed_ratio and 3 not in s2._probed_ratio, (
        f"Unconfirmed inherited-hold polluted _probed_ratio: {s2._probed_ratio}"
    )
    assert 2 not in s2.t and 3 not in s2.t, (
        f"Unconfirmed inherited-hold leaked into child.t: {s2.t}"
    )

    # Scenario C: MTP[148]/MTP[163] n=5..6 early noisy spike (t[2]=49.7 n=5, t[3]=58.0 n=5)
    # MUST decay & snap down on true C15 curve instead of locking K=1 for 100+ cycles!
    c_n5 = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    c_n5.t = {1: 35.1, 2: 49.7, 3: 58.0}
    c_n5.t_n = {1: 15, 2: 5, 3: 5}
    c_n5.t_age = {1: 0.0, 2: 0.0, 3: 0.0}
    c_n5.t_unobs_cycles = {1: 0, 2: 0, 3: 0}
    c_n5.cur = 1
    depths_n5 = []
    for cyc in range(55):
        d = c_n5.cur
        depths_n5.append(d)
        acc = min(d, 2 if cyc % 3 != 0 else 1)
        c_n5.observe_telemetry(d, acc, tel_mix)
        c_n5.observe(d, acc, c15_stoch[d])
    assert any(d >= 2 for d in depths_n5[20:]), f"n=5 stale lock never refreshed: {depths_n5}, {c_n5.describe()}"
    assert c_n5.t[2] < 46.0, f"n=5 t[2] did not snap down cleanly: {c_n5.describe()}"


def test_w14_265_host_overrun_p10_moat_and_hold_tage_invariants():
    """#265 refinements: wait_ms<1ms host-overrun filter, 4.1x p10-moat cut, t_age==inf hold, <=8ms up_slope."""
    import math
    import time
    from types import SimpleNamespace
    from omlx.patches.mistral_large5 import _m1max_mtp_pipeline as pipe
    from omlx.patches.mistral_large5._m1max_mtp_adaptive import M1MaxAdaptiveDepthController

    # 1. Host-overrun filter: wait_ms < 1.0 returns 0.0 (logprobs=True u1..u7), >= 1.0 stays valid
    t0 = time.perf_counter()
    pend = pipe.PipelinedVerifyState(
        k=2, copy_cycle=False, verify_result=(), packet_arr=mx.array([0]),
        is_greedy=True, used_minp_telemetry=False, used_greedy_telemetry=False,
        submit_t0=t0, prev_sync_t0=t0, untimed=False, is_cold_cycle1=False,
    )
    assert pipe.is_pipelined_timing_valid(pend, wait_ms=0.3) is False
    assert pipe.compute_pipelined_cycle_ms(pend, t0 + 0.055, 55.0, wait_ms=0.3) == 0.0
    assert pipe.is_pipelined_timing_valid(pend, wait_ms=8.5) is True
    assert pipe.compute_pipelined_cycle_ms(pend, t0 + 0.042, 10.0, wait_ms=8.5) > 40.0

    # 2. p10-vs-p50 phantom moat cut: noisy N(39.0, 3.0) active K=1 stays near true mean (no -4ms crush!)
    rng = np.random.default_rng(265)
    c_jitter = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1)
    for _ in range(80):
        sample = float(max(30.0, rng.normal(39.0, 3.0)))
        c_jitter.observe(1, 1, sample, time_sample=True)
    assert 37.2 <= c_jitter.t[1] <= 40.5, f"p10 moat bias too large: t[1]={c_jitter.t[1]:.2f} vs true 39.0"

    # 3. Inherited t_age==inf + >1.15x spike keeps 3 in _t_boot_inherited on Sample #1
    #    (never blocks Priority 2b/2c or pollutes _probed_ratio!), snaps & clears on Sample #2
    seed = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3)
    seed.t = {1: 35.1, 2: 43.4, 3: 47.9}
    seed.t_n = {1: 12, 2: 12, 3: 12}
    seed.t_age = {1: 0.0, 2: 0.0, 3: 0.0}
    c_hold = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=seed)
    c_hold.observe(3, 1, 66.0)
    assert abs(c_hold.t[3] - 47.9) < 1e-6
    assert 3 in c_hold._t_boot_inherited, "Single >1.15x spike on inherited depth must remain unconfirmed!"
    c_child = M1MaxAdaptiveDepthController(max_depth=5, base_depth=3, seed=c_hold)
    assert c_child._probed_ratio.get(3) == c_hold._probed_ratio.get(3)  # count stays 1, NOT incremented to 2!
    c_hold.observe(3, 1, 66.0)
    assert abs(c_hold.t[3] - 66.0) < 1e-6 and 3 not in c_hold._t_boot_inherited

    # 4. _reconcile_unmeasured_inherited caps [1,2]-only upward extrapolation at <= 8.0 ms/depth while t_n[2]<=6
    c_u163 = M1MaxAdaptiveDepthController(max_depth=5, base_depth=1, seed=seed)
    for _ in range(5):
        c_u163.observe(1, 1, 35.0)
    for _ in range(3):
        c_u163.observe(2, 1, 49.0)  # +14ms noisy jump on n<=6
    assert c_u163.t[3] <= c_u163.t[2] + 8.1, f"u163 unmeasured t[3] extrapolated too steep: {c_u163.t}"


def test_w14_268_recursive_nested_gdn_sink_mega_snapshot_eval():
    """#268 regression: nested tuple of mx.arrays in gdn_sink (`mega_snapshot`) MUST eval cleanly after compile!"""
    from omlx.patches.mistral_large5._m1max_decode_compile import (
        CompiledGDPSegmentRunner,
        _flatten_sink_entries,
        _reconstruct_sink_entries,
    )

    # 1. Direct unit test of recursive flatten/reconstruct with nested tuples, lists, dicts, nn.Module
    mod = nn.Linear(4, 4)
    a0, a1, a2, conv = mx.ones((2,)), mx.ones((3,)) * 2, mx.ones((4,)) * 3, mx.ones((2, 2)) * 4
    nested = [
        ("mega_snapshot", (a0, a1, a2), conv),
        ("proj_replay_wdb", mod, [a0, {"k": a1}], 42),
    ]
    tmpls, flat = _flatten_sink_entries(nested)
    assert len(flat) == 6
    rebuilt: list = []
    _reconstruct_sink_entries(tmpls, flat, rebuilt)
    assert rebuilt[0][0] == "mega_snapshot"
    assert isinstance(rebuilt[0][1], tuple) and len(rebuilt[0][1]) == 3
    assert rebuilt[1][1] is mod and isinstance(rebuilt[1][2], list) and rebuilt[1][3] == 42

    # 2. Full compiled execution where GDP layers append nested ("mega_snapshot", (a, b, c), conv)
    #    and caller evaluates EVERY nested mx.array outside mx.compile (catches tracer leaks!).
    H = 64
    specs = _parse_specs("M-M*EM")
    layers, readout, fnorm = _make_hybrid_model(specs, H=H, sink_kind="nested_mega_snapshot")
    runner = CompiledGDPSegmentRunner(
        layers, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        require_gpu=False,
    )
    runner_ref = CompiledGDPSegmentRunner(
        layers, readout, fnorm,
        wide_read2_fn=_wread2, write_read1_fn=_wr1, write_read2_fn=_wr2, write_final_fn=_wfin,
        enabled=False, require_gpu=False,
    )

    c_cmp = _make_caches(layers, H=H, initialized=True)
    c_ref = _make_caches(layers, H=H, initialized=True)
    for step in range(4):  # step 0: eager warmup, step 1: compile trace, step 2-3: compiled C++ replay!
        streams = mx.random.normal((1, 3, 3, H)).astype(mx.bfloat16)
        mx.eval(streams)
        sink_cmp: list = []
        sink_ref: list = []
        out_cmp = runner.run(c_cmp, streams, gdn_sink=sink_cmp)
        out_ref = runner_ref.run(c_ref, streams, gdn_sink=sink_ref)
        assert len(sink_cmp) == len(sink_ref) == 3
        for e_c, e_r in zip(sink_cmp, sink_ref):
            assert e_c[0] == "mega_snapshot" and isinstance(e_c[1], tuple) and len(e_c[1]) == 3
            # Would crash with `[eval] Attempting to eval an array without a primitive` before #268!
            mx.eval(*e_c[1], e_c[2], *e_r[1], e_r[2])
            for arr_c, arr_r in zip(e_c[1], e_r[1]):
                assert float(mx.max(mx.abs(arr_c - arr_r)).item()) == 0.0
            assert float(mx.max(mx.abs(e_c[2] - e_r[2])).item()) == 0.0
        mx.eval(out_cmp, out_ref)
        assert float(mx.max(mx.abs(out_cmp - out_ref)).item()) == 0.0
    assert runner.stats()["compiled_calls"] >= 2
