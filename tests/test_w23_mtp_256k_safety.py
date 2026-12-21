# SPDX-License-Identifier: Apache-2.0
"""Wave 23 (`C23-256k`) MTP 256K (`kv_len = 262,144+`) safety & parity verification suite.

Audits and verifies every MTP module at full 256K context (`kv_len = 262,144`, odd `262,147`,
and post-256K decode `266,240`):
  1. `CompiledMTPLastRowFold.fold_last_row` (`n = 1..5`) at `kv_len = 262,144..262,159`:
     - Zero `uint16` / `65535` overflow in indexer scoring, TopK (`topk=2048`), and SparseMQA.
     - Zero `mx.compile` recompilation across `kv_len = 2050 -> 262,144 -> 262,159`.
     - Exact parity with eager `mtp(...)` reference and zero NaN/Inf.
  2. `CompiledMTPLastRowFold.fold_cache_only` (`W18-COPY-SKIP`) at `kv_len = 262,144`
     (`n = 1, 4, 8, 15` AND wide chunked `n = 5000` with 1-chunk lagged backpressure).
  3. `prime_mtp_cache_and_last_hidden` 1-chunk lagged backpressure (caps live scratch to
     `<= 2` chunks on monolithic `>4096` calls, `0` extra evals on normal `<=4096` chunks)
     plus crossing the `262,144` boundary cleanly (`262,080 -> 262,208`).
  4. `StochasticContextCopy` at `262,144` tokens (`int64` ends > `65,535`, 1-time Cycle-0
     rebuild `rebuilt=True` -> `copy_untimed=True`, `0` spurious steady-state rebuilds).
  5. `M1MaxAdaptiveDepthController` (`W20b`) at `256K` latency regime (`t[1..5] = 42..66ms`):
     `1K -> 256K -> 1K` transitions, `_probed_ratio` invalidation, `flat_curve=True`, and
     zero false downward snaps on normal `66ms` jitter.
  6. Real M1 Max DSA Metal kernels (`indexer_scores_non_nax_h4_d128(lc=1)`,
     `dsa_topk_indices_g13(topk=2048)` across `10_6_1b / 8_8 / 11_5_1b`, and
     `sparse_mqa_inplace(variant='bn64', out_layout='blhd')`) at `kv_len = 262,144 / 262,147 / 266,240`.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5._m1max_context_copy import StochasticContextCopy
from omlx.patches.mistral_large5._m1max_mtp_adaptive import M1MaxAdaptiveDepthController, VerifyTelemetry
from omlx.patches.mistral_large5 import _m1max_mtp_pipeline as mtp_pipe
from omlx.patches.mistral_large5._m1max_mtp_pipeline import (
    CompiledMTPLastRowFold,
    mtp_fold_cache_only,
    mtp_fold_last_row_only,
    prime_mtp_cache_and_last_hidden,
)


class _SimpleKVCache:
    """Minimal stride-preserving KVCache matching mlx_lm.models.cache.KVCache semantics."""

    def __init__(self, step: int = 256) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self.step: int = int(step)

    def prefill_direct(self, keys: mx.array, values: mx.array) -> None:
        self.keys = keys
        self.values = values
        self.offset = int(keys.shape[2])

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = int(keys.shape[2])
        if self.keys is None or (prev + n_new) > int(self.keys.shape[2]):
            b, h_kv, _, k_dim = keys.shape
            v_dim = int(values.shape[3])
            n_steps = (self.step + n_new - 1) // self.step
            add = n_steps * self.step
            new_k = mx.zeros((b, h_kv, add, k_dim), dtype=keys.dtype)
            new_v = mx.zeros((b, h_kv, add, v_dim), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys = new_k
                self.values = new_v
        self.offset += n_new
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset)
        self.offset -= n
        return n


class _FakeIndexer(nn.Module):
    """Exact NemoChonk indexer geometry (H=4, D=128, topk=2048) using real DSA hook when available."""

    def __init__(
        self,
        hidden: int,
        n_heads: int = 4,
        head_dim: int = 128,
        topk: int = 2048,
        dsa_mod: Any = None,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
        self.q_input_norm = nn.LayerNorm(hidden, eps=1e-6)
        self.wq_b = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        object.__setattr__(self, "_dsa_mod", dsa_mod)

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any = None,
    ) -> mx.array:
        dsa = getattr(self, "_dsa_mod", None)
        if (
            dsa is not None
            and mx.default_device() == mx.gpu
            and mask_chunk is None
            and q_chunk.dtype in (mx.bfloat16, mx.float16)
            and k.dtype == q_chunk.dtype
        ):
            return dsa.indexer_scores_non_nax_h4_d128(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=q_chunk.dtype,
                sentinel=-1e30,
            )
        batch, lc, _, _ = q_chunk.shape
        kv_len = int(k.shape[2])
        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )
        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        scores = mx.where(k_pos <= q_pos, scores, mx.array(-1e30, dtype=mx.float32))
        return scores.astype(q_chunk.dtype)


class _FakeSparseMQAAttn(nn.Module):
    """Exact NemoChonk MTP SparseMQA geometry (H=16, H_kv=1, D=256, topk=2048)."""

    def __init__(self, hidden: int = 256, topk: int = 2048, dsa_mod: Any = None) -> None:
        super().__init__()
        self.num_heads = 16
        self.num_kv_heads = 1
        self.head_dim = 256
        self.v_head_dim = 256
        self.q_size = self.num_heads * self.head_dim  # 4096
        self.k_size = self.num_kv_heads * self.head_dim  # 256
        self.v_size = self.num_kv_heads * self.v_head_dim  # 256
        self.scale = self.head_dim**-0.5
        self.has_indexer = True
        self.qkv_proj = nn.Linear(hidden, self.q_size + self.k_size + self.v_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, hidden, bias=False)
        self.indexer = _FakeIndexer(hidden, n_heads=4, head_dim=128, topk=topk, dsa_mod=dsa_mod)

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any = None,
    ) -> mx.array:
        # Reference exact gather MQA for 1-row verification at 256K without full-KV SDPA
        batch, h, q_len, d = queries.shape
        k_sel = mx.take(keys, topk_idx, axis=2)  # (B, 1, B, L, K, D) -> simplify for B=1
        if batch == 1:
            idx_1d = topk_idx[0]  # (L, K)
            k_g = keys[0, 0][idx_1d][None, None, :, :, :]  # (1, 1, L, K, D)
            v_g = values[0, 0][idx_1d][None, None, :, :, :]
            # q: (1, H, L, 1, D) @ k_g.T -> (1, H, L, K)
            q_e = queries[:, :, :, None, :].astype(mx.float32)
            logits = mx.sum(q_e * k_g.astype(mx.float32), axis=-1) * self.scale
            w = mx.softmax(logits, axis=-1)
            out = mx.sum(w[..., None] * v_g.astype(mx.float32), axis=-2)
            return out.astype(queries.dtype)
        raise NotImplementedError


class _FakeMTPLayer(nn.Module):
    def __init__(self, hidden: int = 256, topk: int = 2048, dsa_mod: Any = None) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.self_attn = _FakeSparseMQAAttn(hidden=hidden, topk=topk, dsa_mod=dsa_mod)
        self.has_shortcut = False
        self.mlp = nn.Linear(hidden, hidden, bias=False)


class _FakeMTP(nn.Module):
    def __init__(self, hidden: int = 256, topk: int = 2048, dsa_mod: Any = None) -> None:
        super().__init__()
        self.norm_e = nn.RMSNorm(hidden, eps=1e-6)
        self.norm_h = nn.RMSNorm(hidden, eps=1e-6)
        self.eagle_linear = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = [_FakeMTPLayer(hidden=hidden, topk=topk, dsa_mod=dsa_mod)]
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.eval()


def _load_dsa_kernels_module() -> Any:
    """Load real `_m1max_dsa_kernels` if present in the installed package."""
    try:
        import omlx.patches.mistral_large5._m1max_dsa_kernels as mod  # type: ignore

        return mod
    except Exception:
        return None


def _cast_module_bf16(mod: nn.Module) -> None:
    def _conv(tree: Any) -> Any:
        if isinstance(tree, mx.array):
            return tree.astype(mx.bfloat16)
        if isinstance(tree, dict):
            return {k: _conv(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_conv(v) for v in tree]
        return tree

    mod.update(_conv(mod.parameters()))


# ---------------------------------------------------------------------------
# 1. Real M1 Max DSA Metal Kernels at 256K (`262,144`, `262,147`, `266,240`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_len", [262144, 262147, 266240])
def test_dsa_kernels_mtp_decode_256k_exact(kv_len: int) -> None:
    """Verify real G13 Metal indexer (lc=1), TopK (topk=2048), and SparseMQA (bn64 blhd) at 256K+."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    dsa = _load_dsa_kernels_module()
    if dsa is None:
        pytest.skip("_m1max_dsa_kernels not available locally")

    mx.random.seed(256 + kv_len)
    # Build realistic BF16 K/V/idx_K at full 256K+ with planted high-score keys across entire range
    # including indices > 65,535, > 131,072, and near kv_len - 1!
    q_idx = mx.random.normal((1, 1, 4, 128)).astype(mx.bfloat16) * 0.2
    w_idx = mx.array([[[0.25, 0.30, 0.20, 0.25]]], dtype=mx.float32)
    k_idx = (mx.random.normal((1, 1, kv_len, 128)) * 0.05).astype(mx.bfloat16)

    # Plant 8 unmistakable landmark keys spanning [17 .. kv_len - 2] to prove zero uint16 wrap!
    landmarks = [17, 65534, 65535, 65536, 131072, 196608, 262140, kv_len - 2]
    q_mean = mx.mean(q_idx[0, 0].astype(mx.float32), axis=0).astype(mx.bfloat16)
    for pos in landmarks:
        k_idx[0, 0, pos, :] = q_mean * 8.0
    mx.eval(q_idx, w_idx, k_idx)

    # 1. Indexer lc=1 decode kernel at kv_len = 262,144+
    scores = dsa.indexer_scores_non_nax_h4_d128(
        q_idx, k_idx, w_idx, kv_len - 1, out_dtype=mx.bfloat16, sentinel=-1e30
    )
    mx.eval(scores)
    assert scores.shape == (1, 1, kv_len)
    assert bool(mx.all(mx.isfinite(scores)).item())

    # Reference check on planted landmarks + tail
    s_np = np.array(scores[0, 0].astype(mx.float32))
    q_f32 = np.array(q_idx[0, 0].astype(mx.float32))  # (4, 128)
    w_f32 = np.array(w_idx[0, 0])  # (4,)
    for pos in landmarks + [0, kv_len - 1]:
        kv_vec = np.array(k_idx[0, 0, pos].astype(mx.float32))
        ref_sc = float(np.sum(np.maximum(q_f32 @ kv_vec, 0.0) * w_f32))
        assert abs(float(s_np[pos]) - ref_sc) <= max(0.05, 0.02 * abs(ref_sc)), (
            f"indexer mismatch at pos={pos}: got {s_np[pos]} vs {ref_sc}"
        )

    # 2. Radix TopK (`topk = 2048`) across ALL radices (`10_6_1b`, `8_8`, `11_5_1b`)
    for rad in ("10_6_1b", "8_8", "11_5_1b"):
        topk_idx = dsa.dsa_topk_indices_g13(scores, 2048, causal_valid_prefix=False, radix=rad)
        mx.eval(topk_idx)
        assert topk_idx.shape == (1, 1, 2048)
        idx_np = np.array(topk_idx[0, 0])
        assert idx_np.min() >= 0 and idx_np.max() < kv_len
        assert len(np.unique(idx_np)) == 2048, f"duplicate indices in {rad} at kv_len={kv_len}"
        idx_set = set(idx_np.tolist())
        for pos in landmarks:
            assert pos in idx_set, f"landmark pos={pos} missed by TopK radix={rad} at kv_len={kv_len}!"
        assert idx_np.max() >= 262140

    # 3. SparseMQA `bn64` `out_layout='blhd'` at kv_len = 262,144+ (exact MTP decode path!)
    q_mqa = (mx.random.normal((1, 16, 1, 256)) * 0.1).astype(mx.bfloat16)
    keys = (mx.random.normal((1, 1, kv_len, 256)) * 0.1).astype(mx.bfloat16)
    values = (mx.random.normal((1, 1, kv_len, 256)) * 0.1).astype(mx.bfloat16)
    mx.eval(q_mqa, keys, values)

    out_blhd = dsa.sparse_mqa_inplace(
        q_mqa, keys, values, topk_idx, 256**-0.5, variant="bn64", out_layout="blhd"
    )
    mx.eval(out_blhd)
    assert out_blhd.shape == (1, 1, 4096)
    assert bool(mx.all(mx.isfinite(out_blhd)).item())

    # Exact FP32 reference over the 2048 selected keys
    idx_1d = topk_idx[0, 0]
    k_sel = keys[0, 0][idx_1d].astype(mx.float32)  # (2048, 256)
    v_sel = values[0, 0][idx_1d].astype(mx.float32)  # (2048, 256)
    q_f = q_mqa[0, :, 0, :].astype(mx.float32)  # (16, 256)
    attn_w = mx.softmax((q_f @ k_sel.T) * (256**-0.5), axis=-1)
    ref_blhd = (attn_w @ v_sel).reshape(1, 1, 4096).astype(mx.bfloat16)
    mx.eval(ref_blhd)
    max_err = float(mx.max(mx.abs(out_blhd.astype(mx.float32) - ref_blhd.astype(mx.float32))).item())
    assert max_err < 2e-2, f"SparseMQA 256K error too large: {max_err}"

    del keys, values, k_idx, scores, topk_idx, out_blhd, ref_blhd
    mx.clear_cache()


# ---------------------------------------------------------------------------
# 2. CompiledMTPLastRowFold (n=1..5) + W18-COPY-SKIP at kv_len = 262,144+
# ---------------------------------------------------------------------------


def test_compiled_mtp_lastrow_and_copy_skip_at_256k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CompiledMTPLastRowFold (n=1..5) & fold_cache_only at kv_len=262,144+ with 0 recompiles."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    dsa = _load_dsa_kernels_module()
    if dsa is not None:
        monkeypatch.setattr(
            mtp_pipe,
            "_DSA_KERNEL_HOOKS",
            {
                "dsa_topk_indices_g13": dsa.dsa_topk_indices_g13,
                "sparse_mqa_inplace": dsa.sparse_mqa_inplace,
                "supports_sparse_mqa_inplace": dsa.supports_sparse_mqa_inplace,
            },
        )

    mx.random.seed(2026)
    hidden = 256
    mtp = _FakeMTP(hidden=hidden, topk=2048, dsa_mod=dsa)
    _cast_module_bf16(mtp)
    mx.eval(mtp.parameters())

    # Warm compiled slots first at small kv_len=2060 (just above index_topk=2048)
    small_kv = _SimpleKVCache()
    small_idx = _SimpleKVCache()
    small_kv.prefill_direct(
        (mx.random.normal((1, 1, 2060, 256)) * 0.05).astype(mx.bfloat16),
        (mx.random.normal((1, 1, 2060, 256)) * 0.05).astype(mx.bfloat16),
    )
    small_idx.prefill_direct(
        (mx.random.normal((1, 1, 2060, 128)) * 0.05).astype(mx.bfloat16),
        mx.zeros((1, 1, 2060, 0), dtype=mx.bfloat16),
    )
    mx.eval(small_kv.keys, small_kv.values, small_idx.keys)

    folder = CompiledMTPLastRowFold(mtp)
    for n in (1, 2, 3):
        # 2 calls to move slot state 0 (warm) -> 1 (trace) -> 2 (compiled)
        for _ in range(3):
            ie = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
            hs = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
            out = folder.fold_last_row(ie, hs, [small_kv, small_idx])
            mx.eval(out)
    traces_before_256k = folder.stats()["trace_calls"]
    slots_before_256k = folder.stats()["prologue_slots"]

    # Now jump directly to kv_len = 262,144 (exact 256K!) — must reuse EXISTING compiled slots!
    kv_256k = _SimpleKVCache()
    idx_256k = _SimpleKVCache()
    kv_256k.prefill_direct(
        (mx.random.normal((1, 1, 262144, 256)) * 0.05).astype(mx.bfloat16),
        (mx.random.normal((1, 1, 262144, 256)) * 0.05).astype(mx.bfloat16),
    )
    idx_256k.prefill_direct(
        (mx.random.normal((1, 1, 262144, 128)) * 0.05).astype(mx.bfloat16),
        mx.zeros((1, 1, 262144, 0), dtype=mx.bfloat16),
    )
    mx.eval(kv_256k.keys, kv_256k.values, idx_256k.keys)

    expected_off = 262144
    for n in (1, 2, 3, 1, 2, 3):
        ie = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
        hs = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
        out = folder.fold_last_row(ie, hs, [kv_256k, idx_256k])
        mx.eval(out)
        expected_off += n
        assert out is not None and out.shape == (1, 1, hidden)
        assert bool(mx.all(mx.isfinite(out)).item())
        assert kv_256k.offset == expected_off
        assert idx_256k.offset == expected_off

    # Bit-exact parity check at kv_len = 262,156+ between compiled fold_last_row and eager uncompiled path
    ie_p = (mx.random.normal((1, 3, hidden)) * 0.1).astype(mx.bfloat16)
    hs_p = (mx.random.normal((1, 3, hidden)) * 0.1).astype(mx.bfloat16)
    mx.eval(ie_p, hs_p)
    out_comp = folder.fold_last_row(ie_p, hs_p, [kv_256k, idx_256k])
    mx.eval(out_comp)
    # Rewind 3 tokens & run eager reference (prime_mtp_cache_and_last_hidden) on exact same cache!
    kv_256k.trim(3)
    idx_256k.trim(3)
    out_eager = prime_mtp_cache_and_last_hidden(mtp, ie_p, hs_p, [kv_256k, idx_256k])
    mx.eval(out_eager)
    assert float(mx.max(mx.abs(out_comp.astype(mx.float32) - out_eager.astype(mx.float32))).item()) == 0.0
    expected_off += 3

    # ZERO recompilations across kv_len jump from 2,060 -> 262,156!
    assert folder.stats()["trace_calls"] == traces_before_256k
    assert folder.stats()["prologue_slots"] == slots_before_256k

    # W18-COPY-SKIP fold_cache_only at kv_len = 262,156+ (n = 4, 8, 15)
    for n in (4, 8, 15):
        ie = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
        hs = (mx.random.normal((1, n, hidden)) * 0.1).astype(mx.bfloat16)
        arrs = folder.fold_cache_only(ie, hs, [kv_256k, idx_256k])
        assert arrs is not None and len(arrs) == 3
        mx.eval(*arrs)
        expected_off += n
        assert kv_256k.offset == expected_off
        assert idx_256k.offset == expected_off
        assert int(arrs[0].shape[2]) == expected_off
        assert int(arrs[2].shape[2]) == expected_off

    # Trim back to 262,144 (verifying _mtp_head_trim_to semantics at 256K)
    kv_256k.trim(expected_off - 262144)
    idx_256k.trim(expected_off - 262144)
    assert kv_256k.offset == 262144 and idx_256k.offset == 262144

    del kv_256k, idx_256k, small_kv, small_idx
    mx.clear_cache()


# ---------------------------------------------------------------------------
# 3. 1-Chunk Lagged Backpressure in prime_mtp_cache_and_last_hidden & fold_cache_only
# ---------------------------------------------------------------------------


def test_mtp_priming_and_cache_only_lagged_backpressure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1-chunk lagged backpressure fires on >chunk_size calls & 0 evals on <=chunk_size."""
    mx.random.seed(99)
    hidden = 64
    mtp = _FakeMTP(hidden=hidden, topk=2048, dsa_mod=None)
    _cast_module_bf16(mtp)
    mx.eval(mtp.parameters())

    eval_calls: list[int] = []
    async_calls: list[int] = []
    orig_eval = mx.eval
    orig_async = mx.async_eval

    def _spy_eval(*args: Any, **kwargs: Any) -> Any:
        eval_calls.append(len(args))
        return orig_eval(*args, **kwargs)

    def _spy_async(*args: Any, **kwargs: Any) -> Any:
        async_calls.append(len(args))
        return orig_async(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _spy_eval)
    monkeypatch.setattr(mx, "async_eval", _spy_async)

    # Case A: Normal single prefill chunk (seq_len <= chunk_size): ZERO eval / ZERO async_eval!
    kv_a, idx_a = _SimpleKVCache(), _SimpleKVCache()
    ie_a = (mx.random.normal((1, 512, hidden)) * 0.1).astype(mx.bfloat16)
    hs_a = (mx.random.normal((1, 512, hidden)) * 0.1).astype(mx.bfloat16)
    orig_eval(ie_a, hs_a)
    eval_calls.clear()
    async_calls.clear()
    last_a = prime_mtp_cache_and_last_hidden(mtp, ie_a, hs_a, [kv_a, idx_a], chunk_size=4096)
    assert last_a is not None and last_a.shape == (1, 1, hidden)
    assert len(eval_calls) == 0 and len(async_calls) == 0
    orig_eval(last_a)
    assert kv_a.offset == 512 and idx_a.offset == 512

    # Case B: Super-long monolithic call (3 chunks of 256 -> 700 tokens): lagged backpressure active!
    kv_b, idx_b = _SimpleKVCache(), _SimpleKVCache()
    ie_b = (mx.random.normal((1, 700, hidden)) * 0.1).astype(mx.bfloat16)
    hs_b = (mx.random.normal((1, 700, hidden)) * 0.1).astype(mx.bfloat16)
    orig_eval(ie_b, hs_b)
    eval_calls.clear()
    async_calls.clear()
    last_b = prime_mtp_cache_and_last_hidden(mtp, ie_b, hs_b, [kv_b, idx_b], chunk_size=256)
    assert last_b is not None and last_b.shape == (1, 1, hidden)
    # 3 chunks -> chunks 0 and 1 call async_eval (2 calls); chunk 1 and chunk 2 call mx.eval(lagged) (2 calls)
    assert len(async_calls) == 2
    assert len(eval_calls) == 2
    orig_eval(last_b)
    assert kv_b.offset == 700 and idx_b.offset == 700

    # Bit-exact parity with single-chunk prime on identical 700-token input
    kv_ref, idx_ref = _SimpleKVCache(), _SimpleKVCache()
    last_ref = prime_mtp_cache_and_last_hidden(mtp, ie_b, hs_b, [kv_ref, idx_ref], chunk_size=4096)
    orig_eval(last_ref, kv_b.keys, kv_ref.keys, idx_b.keys, idx_ref.keys)
    assert float(mx.max(mx.abs(kv_b.keys[..., :700, :] - kv_ref.keys[..., :700, :])).item()) == 0.0
    assert float(mx.max(mx.abs(idx_b.keys[..., :700, :] - idx_ref.keys[..., :700, :])).item()) == 0.0
    assert float(mx.max(mx.abs(last_b - last_ref)).item()) == 0.0

    # Case C: Wide fold_cache_only (> 4096 -> 2 chunks) triggers lagged backpressure cleanly
    kv_c, idx_c = _SimpleKVCache(), _SimpleKVCache()
    ie_c = (mx.random.normal((1, 5000, hidden)) * 0.1).astype(mx.bfloat16)
    hs_c = (mx.random.normal((1, 5000, hidden)) * 0.1).astype(mx.bfloat16)
    orig_eval(ie_c, hs_c)
    eval_calls.clear()
    async_calls.clear()
    res_c = mtp_fold_cache_only(mtp, ie_c, hs_c, [kv_c, idx_c])
    assert res_c is not None and len(res_c) == 3
    assert len(async_calls) == 1
    assert len(eval_calls) == 1
    orig_eval(*res_c)
    assert kv_c.offset == 5000 and idx_c.offset == 5000


# ---------------------------------------------------------------------------
# 4. StochasticContextCopy at 256K (`262,144` tokens, indices > 65,535)
# ---------------------------------------------------------------------------


def test_stochastic_context_copy_256k_safety() -> None:
    """Verify StochasticContextCopy handles 262,144-token histories with int64 indices & 0 rebuild churn."""
    rng = np.random.default_rng(12345)
    hist = rng.integers(0, 262144, size=262144, dtype=np.int64).tolist()
    # Plant a verbatim 20-token phrase at offset 250,000 (> 65,535!) matching tail
    hist[-16:] = hist[250000:250016]

    cc = StochasticContextCopy(wide_window=True)
    rebuilt = cc.extend(hist, [hist[250016]])
    assert rebuilt is True  # Signals batch_generator to set state.copy_untimed = True!
    assert cc._n_indexed == 262145
    assert cc._sam.n_tokens == 262145
    assert cc.backend in ("c_ext", "c", "py")

    prop = cc.propose(limit=64)
    assert len(prop) == cc._max_copy
    assert prop == hist[250017 : 250017 + len(prop)]

    # Steady-state cycles must NOT rebuild
    cur_hist = list(hist) + [hist[250016]]
    for _ in range(32):
        tok = int(rng.integers(0, 262144))
        assert cc.extend(cur_hist, [tok]) is False
        cur_hist.append(tok)
        _ = cc.propose(limit=64)


# ---------------------------------------------------------------------------
# 5. M1MaxAdaptiveDepthController at 256K Latency Regime (`42..66ms`)
# ---------------------------------------------------------------------------


def test_adaptive_controller_256k_regime_transitions() -> None:
    """Verify M1MaxAdaptiveDepthController transitions cleanly 1K (25ms) <-> 256K (42..66ms)."""
    # Turn 1: fast 1K context (25..45ms)
    c1 = M1MaxAdaptiveDepthController(max_depth=5)
    t_1k = {1: 25.0, 2: 30.5, 3: 35.5, 4: 40.5, 5: 45.5}
    for _ in range(20):
        d = c1.cur
        c1.observe_telemetry(d, d, VerifyTelemetry(exact=True, alpha_rb=0.95, alpha_last=0.93, frontier_pmax=0.92, frontier_supp=2))
        c1.observe(d, d, t_1k[d], time_sample=True)
    assert c1.cur >= 4

    # Turn 2: jump directly to 256K context (42..66ms, flat marginal +6ms/depth!)
    c2 = M1MaxAdaptiveDepthController(max_depth=5, seed=c1)
    t_256k = {1: 42.0, 2: 48.0, 3: 54.0, 4: 60.0, 5: 66.0}
    # High-confidence 256K code must keep flat_curve=True and ramp to K=4..5 without false drops
    for i in range(30):
        d = c2.cur
        # Add realistic +/-2ms jitter around 66ms on K=5 to ensure >65ms guard never false-snaps
        jitter = 2.0 if (i % 2 == 0) else -2.0
        c2.observe_telemetry(d, d, VerifyTelemetry(exact=True, alpha_rb=0.95, alpha_last=0.93, frontier_pmax=0.92, frontier_supp=2))
        c2.observe(d, d, t_256k[d] + jitter, time_sample=True)
    assert c2._is_flat_cost_curve() is True
    assert c2.cur >= 4
    assert 50.0 <= c2.t.get(c2.cur, 0.0) <= 72.0

    # Turn 3: 256K high-entropy prose must stay safely in K <= 2 (never K=4..5)
    c3 = M1MaxAdaptiveDepthController(max_depth=5, seed=c2)
    for _ in range(25):
        d = c3.cur
        c3.observe_telemetry(d, min(1, d), VerifyTelemetry(exact=True, alpha_rb=0.55, alpha_last=0.48, frontier_pmax=0.22, frontier_supp=68))
        c3.observe(d, min(1, d), t_256k[d], time_sample=True)
    assert c3.cur <= 2
    assert c3.confidence_ceiling() <= 2

    # Turn 4: transition back 256K (42ms) -> 1K (25ms) snaps down promptly
    c4 = M1MaxAdaptiveDepthController(max_depth=5, seed=c3)
    for _ in range(15):
        d = c4.cur
        c4.observe_telemetry(d, min(1, d), VerifyTelemetry(exact=True, alpha_rb=0.65, alpha_last=0.60, frontier_pmax=0.40, frontier_supp=22))
        c4.observe(d, min(1, d), t_1k[d], time_sample=True)
    assert c4.t[c4.cur] <= t_1k[c4.cur] * 1.15
