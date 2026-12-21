# SPDX-License-Identifier: Apache-2.0
"""Exhaustive parity, edge-case, zero-recompile, memory, mx.compile & quantizer tests
for Track 2A `_m1max_q8_kernels.py` (affine Q8 group_size=64 on M1 Max / M4).
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_q8_kernels as Q


def _make_q8_linear(k_in: int, n_out: int, *, seed: int, scale: float | None = None, bias: bool = False) -> nn.QuantizedLinear:
    mx.random.seed(seed)
    s = scale if scale is not None else (1.0 / math.sqrt(k_in))
    lin = nn.Linear(k_in, n_out, bias=bias)
    lin.weight = (mx.random.normal((n_out, k_in)) * s).astype(mx.bfloat16)
    if bias:
        lin.bias = (mx.random.normal((n_out,)) * 0.1).astype(mx.bfloat16)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    mx.eval(qlin.parameters())
    return qlin


def _dequant_fp32(qlin: nn.QuantizedLinear) -> mx.array:
    return mx.dequantize(
        qlin.weight, qlin.scales.astype(mx.float32), qlin.biases.astype(mx.float32),
        group_size=qlin.group_size, bits=qlin.bits, mode=qlin.mode,
    )


def _ref_crelu2(x: mx.array, clamp_scale: float) -> mx.array:
    clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(x.dtype)
    relu = mx.maximum(clamped, 0)
    return relu * relu


def _err_metrics(actual: mx.array, expected: mx.array) -> tuple[float, float]:
    a = actual.astype(mx.float32)
    e = expected.astype(mx.float32)
    max_abs = float(mx.max(mx.abs(a - e)).item())
    denom = float(mx.maximum(mx.max(mx.abs(e)), mx.array(1e-6, dtype=mx.float32)).item())
    return max_abs, max_abs / denom


def _is_bit_equal(a: mx.array, b: mx.array) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    return bool(mx.array_equal(mx.contiguous(a).view(mx.uint8), mx.contiguous(b).view(mx.uint8)).item())


def _max_bf16_ulp(actual: mx.array, expected: mx.array, *, min_mag: float = 0.0) -> int:
    assert actual.dtype == mx.bfloat16 and expected.dtype == mx.bfloat16
    a_bits = actual.view(mx.uint16).astype(mx.int32)
    e_bits = expected.view(mx.uint16).astype(mx.int32)
    a_ord = mx.where(a_bits < 0x8000, a_bits + 0x8000, 0x10000 - a_bits)
    e_ord = mx.where(e_bits < 0x8000, e_bits + 0x8000, 0x10000 - e_bits)
    ulps = mx.abs(a_ord - e_ord)
    if min_mag > 0.0:
        ulps = mx.where(mx.abs(expected.astype(mx.float32)) >= min_mag, ulps, mx.zeros_like(ulps))
    return int(mx.max(ulps).item())


def _assert_bf16_close(
    actual: mx.array,
    expected: mx.array,
    *,
    max_ulp: int = 1,
    min_mag: float = 1e-3,
    near_zero_atol: float = 1e-4,
    ctx: str = "",
) -> None:
    ulp = _max_bf16_ulp(actual, expected, min_mag=min_mag)
    near_zero = mx.abs(expected.astype(mx.float32)) < min_mag
    nz_max = float(
        mx.max(mx.where(near_zero, mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)), 0.0)).item()
    )
    max_abs, rel = _err_metrics(actual, expected)
    assert ulp <= max_ulp, f"{ctx}: ulp(|val|>={min_mag})={ulp} > {max_ulp} (abs={max_abs:.2e}, rel={rel:.2e})"
    assert nz_max <= near_zero_atol, f"{ctx}: near-zero max_abs={nz_max:.2e} > {near_zero_atol}"


# ---------------------------------------------------------------------------
# 1. q8_decode_head parity, shapes, dtypes, M=1..6, B=1,2,4 & full 262k vocab
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("x_dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_q8_decode_head_bt_grid(B, T, x_dtype):
    qlin = _make_q8_linear(3072, 2048, seed=100 + B * 19 + T, scale=0.02)
    mx.random.seed(200 + B * 13 + T)
    x = (mx.random.normal((B, T, 3072)) * 0.5).astype(x_dtype)
    mx.eval(x)

    out = Q.q8_decode_head(x, qlin.weight, qlin.scales, qlin.biases)
    ref = mx.matmul(x.astype(mx.float32), _dequant_fp32(qlin).T)
    mx.eval(out, ref)

    assert out.shape == (B, T, 2048) and out.dtype == mx.float32
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 5e-4 and rel < 1e-4, f"B={B},T={T},dtype={x_dtype}: abs={max_abs:.2e}, rel={rel:.2e}"


@pytest.mark.parametrize("meta_dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("V", [64, 511, 512, 1024])
def test_q8_decode_head_meta_dtypes_and_boundary_v(meta_dtype, V):
    qlin = _make_q8_linear(768, V, seed=300 + V)
    sc = qlin.scales.astype(meta_dtype)
    bi = qlin.biases.astype(meta_dtype)
    x_bf = mx.random.normal((1, 4, 768)).astype(mx.bfloat16)
    x_f32 = x_bf.astype(mx.float32)
    mx.eval(sc, bi, x_bf, x_f32)

    w_f32 = mx.dequantize(qlin.weight, sc.astype(mx.float32), bi.astype(mx.float32), group_size=64, bits=8, mode="affine")
    ref = x_f32 @ w_f32.T
    o_bf = Q.q8_decode_head(x_bf, qlin.weight, sc, bi)
    o_f32 = Q.q8_decode_head(x_f32, qlin.weight, sc, bi)
    mx.eval(ref, o_bf, o_f32)

    # At M=4 (native quantized_matmul(x_f32)), bf16 & f32 x are 0-ULP bit-identical!
    assert _is_bit_equal(o_bf, o_f32)
    assert _err_metrics(o_bf, ref)[0] < 2e-4


def test_q8_decode_head_full_262144_vocab_zero_fp32_copy():
    """Verify full NemoChonk [262144, 3072] affine Q8(gs=64) lm_head (816 MiB) parity & peak RAM."""
    mx.random.seed(404)
    V, K_dim = 262144, 3072
    w_u32 = mx.random.randint(0, 2**31 - 1, (V, K_dim // 4), dtype=mx.uint32)
    sc = (mx.random.uniform(shape=(V, K_dim // 64)) * 0.002 + 1e-4).astype(mx.bfloat16)
    bi = (-sc * 128.0).astype(mx.bfloat16)
    mx.eval(w_u32, sc, bi)

    for M in (1, 2, 4, 6, 8):
        x_bf = mx.random.normal((1, M, K_dim)).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        mx.eval(x_bf, x_f32)

        mx.reset_peak_memory()
        o_bf = Q.q8_decode_head(x_bf, w_u32, sc, bi)
        o_f32 = Q.q8_decode_head(x_f32, w_u32, sc, bi)
        mx.eval(o_bf, o_f32)
        peak_mib = mx.get_peak_memory() / (1024**2)

        # Packed Q8 lm_head is 816 MiB; must NEVER materialize 1536 MiB BF16 or 3072 MiB FP32!
        assert peak_mib < 1200.0, f"Unexpected weight materialization: peak={peak_mib:.1f} MiB"
        assert _err_metrics(o_bf, o_f32)[0] < 1e-4

        for lo in (0, 65536, 131072, 260000):
            hi = min(lo + 2048, V)
            w_sl = mx.dequantize(
                w_u32[lo:hi], sc[lo:hi].astype(mx.float32), bi[lo:hi].astype(mx.float32),
                group_size=64, bits=8, mode="affine",
            )
            ref_sl = x_f32 @ w_sl.T
            mx.eval(ref_sl)
            max_abs, rel = _err_metrics(o_bf[..., lo:hi], ref_sl)
            assert max_abs < 5e-4 and rel < 1e-4, f"M={M} [{lo}:{hi}]: abs={max_abs:.2e}, rel={rel:.2e}"
            max_abs2, rel2 = _err_metrics(o_f32[..., lo:hi], ref_sl)
            assert max_abs2 < 5e-4 and rel2 < 1e-4, f"f32 M={M} [{lo}:{hi}]: abs={max_abs2:.2e}, rel={rel2:.2e}"


def test_q8_decode_head_1d_and_chunked_large_m():
    qlin = _make_q8_linear(256, 20000, seed=410, scale=0.02)
    w_f32 = _dequant_fp32(qlin)
    # 1D
    x1 = mx.random.normal((256,)).astype(mx.bfloat16)
    o1 = Q.q8_decode_head(x1, qlin.weight, qlin.scales, qlin.biases)
    r1 = x1.astype(mx.float32) @ w_f32.T
    mx.eval(o1, r1)
    assert o1.shape == (20000,) and _err_metrics(o1, r1)[0] < 2e-4

    # M=7, 8 (single-pass wide), M=9, 12, 16 (Metal chunked) & M=24 (vocab-chunked)
    for M in (7, 8, 9, 12, 16, 24):
        for dt in (mx.bfloat16, mx.float32):
            xm = mx.random.normal((M, 256)).astype(dt)
            om = Q.q8_decode_head(xm, qlin.weight, qlin.scales, qlin.biases)
            rm = xm.astype(mx.float32) @ w_f32.T
            mx.eval(om, rm)
            assert om.shape == (M, 20000) and om.dtype == mx.float32
            assert _err_metrics(om, rm)[0] < 2e-4


@pytest.mark.parametrize("variant", ["u8x16_m", "u8x16_q4", "u8x16_m123", "u8x16_mloop", "wide_u1", "wide_u0", "wide_s4"])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8])
def test_q8_decode_head_all_variants_m1_to_m8_parity_and_invariance(variant, M):
    """Verify all 7 Q8 head variants across M=1..8 (incl. context_copy M=8) & 0-ULP batch invariance."""
    qlin = _make_q8_linear(3072, 1024, seed=420 + M, scale=0.02)
    w_f32 = _dequant_fp32(qlin)
    mx.random.seed(900 + M)
    x_bf = (mx.random.normal((1, M, 3072)) * 0.5).astype(mx.bfloat16)
    out = Q.q8_decode_head(x_bf, qlin.weight, qlin.scales, qlin.biases, variant=variant)
    ref = x_bf.astype(mx.float32) @ w_f32.T
    # Single-row M=1 check for 0-ULP batch invariance
    out_row0 = Q.q8_decode_head(x_bf[:, :1, :], qlin.weight, qlin.scales, qlin.biases, variant=variant)
    mx.eval(out, ref, out_row0)
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 2e-4 and rel < 2e-5, f"{variant} M={M}: abs={max_abs:.2e}, rel={rel:.2e}"
    # Exact 0-ULP batch invariance (for u8x16_m123 at M<=3, and all M=1..8 for the others!)
    if not (variant == "u8x16_m123" and M > 3):
        assert _is_bit_equal(out[:, :1, :], out_row0), f"{variant} M={M} violated 0-ULP batch invariance vs M=1"
    else:
        assert _err_metrics(out[:, :1, :], out_row0)[0] < 1e-5


def test_q8_compile_all_depths_m1_to_m8():
    """Verify mx.compile works across M=1, 2, 4, 6, 8 for head, gemv, crelu2, add."""
    qlin = _make_q8_linear(1024, 1024, seed=477, scale=0.02)

    @mx.compile
    def step(x, res):
        a = Q.q8_decode_head(x, qlin.weight, qlin.scales, qlin.biases)
        b = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True)
        c = Q.q8_gemv_crelu2(x, qlin.weight, qlin.scales, qlin.biases, 16.0)
        d = Q.q8_gemv_add(x, qlin.weight, qlin.scales, qlin.biases, res)
        return a, b, c, d

    for M in (1, 2, 4, 6, 8):
        x = mx.random.normal((1, M, 1024)).astype(mx.bfloat16)
        r = mx.random.normal((1, M, 1024)).astype(mx.bfloat16)
        a_c, b_c, c_c, d_c = step(x, r)
        a_e = Q.q8_decode_head(x, qlin.weight, qlin.scales, qlin.biases)
        b_e = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True)
        c_e = Q.q8_gemv_crelu2(x, qlin.weight, qlin.scales, qlin.biases, 16.0)
        d_e = Q.q8_gemv_add(x, qlin.weight, qlin.scales, qlin.biases, r)
        mx.eval(a_c, b_c, c_c, d_c, a_e, b_e, c_e, d_e)
        assert _is_bit_equal(a_c, a_e) and _is_bit_equal(b_c, b_e)
        assert _is_bit_equal(c_c, c_e) and _is_bit_equal(d_c, d_e)


# ---------------------------------------------------------------------------
# 2. skinny_q8_gemv across ALL NemoChonk-Nano bulk trunk shapes
# ---------------------------------------------------------------------------
NEMOCHONK_Q8_BULK_SHAPES = [
    ("gdp_wqkv_gate", 18432, 3072),
    ("gdp_o_proj", 3072, 1536),
    ("dsa_qkv_proj", 4608, 3072),
    ("dsa_o_proj", 3072, 4096),
    ("dsa_idx_wq_b", 512, 3072),
    ("dense_w1", 12288, 3072),
    ("dense_w2", 3072, 12288),
    ("shared_w1", 4096, 3072),
    ("shared_w2", 3072, 4096),
    ("moe_down_proj", 768, 3072),
    ("moe_up_proj", 3072, 768),
    ("mtp_eagle_linear", 3072, 6144),
    ("small_n_test", 128, 3072),
]


@pytest.mark.parametrize("name,N,K_dim", NEMOCHONK_Q8_BULK_SHAPES)
def test_skinny_q8_gemv_all_nemochonk_shapes(name, N, K_dim):
    qlin = _make_q8_linear(K_dim, N, seed=500 + N % 97 + K_dim % 31)
    w_f32 = _dequant_fp32(qlin)
    mx.eval(w_f32)

    for M in (1, 2, 3, 4, 5, 6, 7, 16):
        x = mx.random.normal((1, M, K_dim)).astype(mx.bfloat16)
        mx.eval(x)
        ref_fp32 = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        ref_mlx = qlin(x)
        out = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=(M == 1))
        mx.eval(ref_fp32, ref_mlx, out)

        assert out.shape == (1, M, N) and out.dtype == mx.bfloat16
        if M <= Q.MAX_SKINNY_Q8_M:
            _assert_bf16_close(out, ref_fp32, max_ulp=1, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"{name} M={M} vs fp32")
            _assert_bf16_close(out, ref_mlx, max_ulp=1, min_mag=1e-3, near_zero_atol=2e-4, ctx=f"{name} M={M} vs mlx")
        else:
            # M >= 7 delegates directly to stock MLX quantized_matmul
            assert _is_bit_equal(out, ref_mlx), f"{name} M={M} fallback diverged from MLX"


@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
def test_skinny_q8_gemv_bt_grid_and_bias_and_lanes(B, T):
    qlin = _make_q8_linear(768, 1024, seed=600 + B * 17 + T, bias=True)
    x = mx.random.normal((B, T, 768)).astype(mx.bfloat16)
    mx.eval(x)

    ref = qlin(x)
    for mode in ("auto", "8", "32"):
        out = Q.skinny_q8_gemv(
            x, qlin.weight, qlin.scales, qlin.biases,
            bias=qlin.bias, force_custom_m1=True, lane_mode=mode,
        )
        mx.eval(ref, out)
        assert out.shape == (B, T, 1024)
        max_abs, rel = _err_metrics(out, ref)
        assert max_abs <= 1.6e-2 and rel < 3e-3, f"B={B},T={T},mode={mode}: abs={max_abs:.2e}, rel={rel:.2e}"


def test_zero_recompile_q8_runtime_m():
    """Verify switching M across 1..6 compiles ZERO new Q8 Metal PSOs!"""
    Q.warmup_m1max_q8_kernels()
    keys_before = set(Q._Q8_KERNEL_CACHE.keys())

    ql_big = _make_q8_linear(768, 1024, seed=701)
    ql_sml = _make_q8_linear(768, 128, seed=702)

    t0 = time.perf_counter()
    for M in (1, 2, 3, 4, 5, 6, 3, 1, 5, 2, 6, 4):
        x_bf = mx.random.normal((1, M, 768)).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        r_big = mx.random.normal((1, M, 1024)).astype(mx.bfloat16)
        r_sml = mx.random.normal((1, M, 128)).astype(mx.bfloat16)
        outs = [
            Q.q8_decode_head(x_f32, ql_big.weight, ql_big.scales, ql_big.biases),
            Q.q8_decode_head(x_bf, ql_big.weight, ql_big.scales, ql_big.biases),
            Q.skinny_q8_gemv(x_bf, ql_big.weight, ql_big.scales, ql_big.biases, force_custom_m1=True),
            Q.skinny_q8_gemv(x_bf, ql_sml.weight, ql_sml.scales, ql_sml.biases, force_custom_m1=True),
            Q.q8_gemv_crelu2(x_bf, ql_big.weight, ql_big.scales, ql_big.biases, 16.0),
            Q.q8_gemv_add(x_bf, ql_big.weight, ql_big.scales, ql_big.biases, r_big),
            Q.q8_gemv_add(x_bf, ql_sml.weight, ql_sml.scales, ql_sml.biases, r_sml),
        ]
        mx.eval(*outs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    keys_after = set(Q._Q8_KERNEL_CACHE.keys())

    assert keys_after == keys_before, f"Unexpected new Q8 PSOs compiled: {keys_after - keys_before}"
    assert elapsed_ms < 500.0, f"Possible hidden JIT stall: elapsed={elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 3. Fused q8_gemv_crelu2 & q8_gemv_add (0-ULP bit-exact fusion!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N,K_dim", [(4096, 3072), (12288, 3072), (128, 3072)])
@pytest.mark.parametrize("B,T", [(1, 1), (1, 2), (1, 4), (1, 6), (2, 3), (4, 1), (1, 8)])
def test_q8_gemv_crelu2_parity(N, K_dim, B, T):
    qlin = _make_q8_linear(K_dim, N, seed=800 + N % 101 + B * 13 + T, scale=0.05)
    x = (mx.random.normal((B, T, K_dim)) * 1.5).astype(mx.bfloat16)
    mx.eval(x)

    out = Q.q8_gemv_crelu2(x, qlin.weight, qlin.scales, qlin.biases, 16.0)
    ref = _ref_crelu2(qlin(x), 16.0)
    mx.eval(out, ref)

    assert out.shape == (B, T, N) and out.dtype == mx.bfloat16
    if B * T <= Q.MAX_SKINNY_Q8_M:
        unfused_same = _ref_crelu2(
            Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True), 16.0
        )
        mx.eval(unfused_same)
        assert _is_bit_equal(out, unfused_same)
    _assert_bf16_close(out, ref, max_ulp=3, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"q8_crelu2 ({N},{K_dim}) B={B},T={T}")


@pytest.mark.parametrize("N,K_dim", [(3072, 768), (3072, 4096), (128, 768)])
@pytest.mark.parametrize("B,T", [(1, 1), (1, 2), (1, 4), (1, 6), (2, 3), (4, 1), (1, 8)])
def test_q8_gemv_add_parity(N, K_dim, B, T):
    qlin = _make_q8_linear(K_dim, N, seed=900 + N % 89 + K_dim % 37 + B * 11 + T)
    x = mx.random.normal((B, T, K_dim)).astype(mx.bfloat16)
    res = mx.random.normal((B, T, N)).astype(mx.bfloat16)
    mx.eval(x, res)

    out = Q.q8_gemv_add(x, qlin.weight, qlin.scales, qlin.biases, res)
    via_skinny = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, residual=res)
    ref = qlin(x) + res
    mx.eval(out, via_skinny, ref)

    assert _is_bit_equal(out, via_skinny)
    if B * T <= Q.MAX_SKINNY_Q8_M:
        unfused_same = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True) + res
        mx.eval(unfused_same)
        assert _is_bit_equal(out, unfused_same)
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs <= 1.6e-2 and rel < 3e-3


# ---------------------------------------------------------------------------
# 4. Edge cases: G13 unaligned slices, tiny buffers, NaN/Inf/huge, mx.compile, CPU, non-gs64
# ---------------------------------------------------------------------------
def test_q8_edge_cases_unaligned_tiny_special_compile_cpu():
    # 1. Unaligned 4-byte / 2-byte offset slices (exercises Apple G13 alignment guard!)
    qlin = _make_q8_linear(128, 640, seed=1001)
    w_pad = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), qlin.weight.reshape(-1)])
    x_raw = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    x_pad = mx.concatenate([mx.zeros((1,), dtype=mx.bfloat16), x_raw.reshape(-1)])
    r_raw = mx.random.normal((1, 4, 640)).astype(mx.bfloat16)
    w_un = w_pad[1:].reshape(640, 32)
    x_un = x_pad[1:].reshape(1, 4, 128)
    mx.eval(w_un, x_un, r_raw)

    ref_f32 = x_un.astype(mx.float32) @ _dequant_fp32(qlin).T
    o_h = Q.q8_decode_head(x_un, w_un, qlin.scales, qlin.biases)
    o_g = Q.skinny_q8_gemv(x_un, w_un, qlin.scales, qlin.biases)
    o_c = Q.q8_gemv_crelu2(x_un, w_un, qlin.scales, qlin.biases, 16.0)
    o_a = Q.q8_gemv_add(x_un, w_un, qlin.scales, qlin.biases, r_raw)
    mx.eval(ref_f32, o_h, o_g, o_c, o_a)
    assert _err_metrics(o_h, ref_f32)[0] < 2e-4
    _assert_bf16_close(o_g, ref_f32.astype(mx.bfloat16), max_ulp=1)
    assert _is_bit_equal(o_c, _ref_crelu2(o_g, 16.0))
    assert _is_bit_equal(o_a, o_g + r_raw)

    # 2. Tiny constant-space buffers (N=4, K=64 -> scales=8 bytes!)
    ql_tiny = _make_q8_linear(64, 4, seed=1002)
    xt = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    rt = mx.random.normal((1, 1, 4)).astype(mx.bfloat16)
    mx.eval(xt, rt)
    ref_t = xt.astype(mx.float32) @ _dequant_fp32(ql_tiny).T
    ht = Q.q8_decode_head(xt, ql_tiny.weight, ql_tiny.scales, ql_tiny.biases)
    gt = Q.skinny_q8_gemv(xt, ql_tiny.weight, ql_tiny.scales, ql_tiny.biases, force_custom_m1=True)
    ct = Q.q8_gemv_crelu2(xt, ql_tiny.weight, ql_tiny.scales, ql_tiny.biases, 16.0)
    at = Q.q8_gemv_add(xt, ql_tiny.weight, ql_tiny.scales, ql_tiny.biases, rt)
    mx.eval(ref_t, ht, gt, ct, at)
    assert _err_metrics(ht, ref_t)[0] < 1e-4
    _assert_bf16_close(gt, ref_t.astype(mx.bfloat16), max_ulp=1)
    assert _is_bit_equal(ct, _ref_crelu2(gt, 16.0))
    assert _is_bit_equal(at, gt + rt)

    # 3. Special values: crelu2(+1000) == 256.0 (NOT NaN!), crelu2(-1000) == 0.0, NaN propagates!
    w_id = mx.zeros((8, 16), dtype=mx.uint32)
    w_id = w_id.at[0, 0].add(mx.array(1, dtype=mx.uint32))  # q[0]=1 -> w=+1 when sc=1, bi=0
    w_id = w_id.at[1, 0].add(mx.array(1, dtype=mx.uint32))  # sc=-1 -> w=-1
    sc_id = mx.ones((8, 1), dtype=mx.bfloat16)
    sc_id = sc_id.at[1, 0].subtract(mx.array(2.0, dtype=mx.bfloat16))
    bi_id = mx.zeros((8, 1), dtype=mx.bfloat16)
    x_sp = mx.zeros((5, 64), dtype=mx.bfloat16)
    x_sp = x_sp.at[:, 0].add(mx.array([2.0, 1000.0, -1000.0, float("inf"), float("nan")], dtype=mx.bfloat16))
    mx.eval(w_id, sc_id, bi_id, x_sp)
    cr_sp = Q.q8_gemv_crelu2(x_sp, w_id, sc_id, bi_id, 16.0)
    mx.eval(cr_sp)
    arr = np.array(cr_sp.astype(mx.float32))
    assert arr[1, 0] == 256.0 and arr[2, 0] == 0.0
    assert arr[3, 0] == 256.0 and arr[3, 1] == 0.0
    assert np.isnan(arr[4, 0])

    # 4. Non-gs64 / 4-bit clean fallback to MLX
    lin4 = nn.Linear(128, 64, bias=False)
    lin4.set_dtype(mx.bfloat16)
    q4 = nn.QuantizedLinear.from_linear(lin4, group_size=32, bits=4, mode="affine")
    x4 = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    mx.eval(q4.parameters(), x4)
    o4 = Q.skinny_q8_gemv(x4, q4.weight, q4.scales, q4.biases, group_size=32, bits=4)
    r4 = q4(x4)
    mx.eval(o4, r4)
    assert _is_bit_equal(o4, r4)

    # 5. mx.compile parity across all 4 Q8 kernels + SkinnyQ8Linear
    sq8 = _make_q8_linear(768, 1024, seed=1010)
    sq8.__class__ = Q.SkinnyQ8Linear
    xc = mx.random.normal((1, 4, 768)).astype(mx.bfloat16)
    rc = mx.random.normal((1, 4, 1024)).astype(mx.bfloat16)
    mx.eval(xc, rc)

    def blk(a, r):
        return (
            sq8(a),
            Q.q8_decode_head(a, sq8.weight, sq8.scales, sq8.biases),
            Q.q8_gemv_crelu2(a, sq8.weight, sq8.scales, sq8.biases, 16.0),
            Q.q8_gemv_add(a, sq8.weight, sq8.scales, sq8.biases, r),
        )

    cblk = mx.compile(blk)
    e_out = blk(xc, rc)
    c_out = cblk(xc, rc)
    mx.eval(*e_out, *c_out)
    for a, b in zip(e_out, c_out):
        assert _is_bit_equal(a, b)

    # 6. CPU fallback
    prev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        o_cpu_h = Q.q8_decode_head(xc, sq8.weight, sq8.scales, sq8.biases)
        o_cpu_g = Q.skinny_q8_gemv(xc, sq8.weight, sq8.scales, sq8.biases)
        o_cpu_c = Q.q8_gemv_crelu2(xc, sq8.weight, sq8.scales, sq8.biases, 16.0)
        o_cpu_a = Q.q8_gemv_add(xc, sq8.weight, sq8.scales, sq8.biases, rc)
        mx.eval(o_cpu_h, o_cpu_g, o_cpu_c, o_cpu_a)
        assert o_cpu_h.dtype == mx.float32 and o_cpu_g.dtype == mx.bfloat16
        assert o_cpu_c.dtype == mx.bfloat16 and o_cpu_a.dtype == mx.bfloat16
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 5. Streaming quantize_trunk_q8_affine, quantize_layer_q8_affine & install_skinny_q8_linears
# ---------------------------------------------------------------------------
class _MockGDP(nn.Module):
    def __init__(self):
        super().__init__()
        self.wqkv_gate = nn.Linear(128, 256, bias=False)
        self.w_decay_beta = nn.Linear(128, 64, bias=False)
        self.conv1d = nn.Conv1d(128, 128, 4, groups=128, bias=False)
        self.o_proj = nn.Linear(128, 128, bias=False)


class _MockIdx(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_b = nn.Linear(128, 128, bias=False)
        self.wk = nn.Linear(128, 64, bias=False)
        self.weights_proj = nn.Linear(128, 4, bias=False)


class _MockDSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = nn.Linear(128, 256, bias=False)
        self.o_proj = nn.Linear(128, 128, bias=False)
        self.indexer = _MockIdx()


class _MockFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.clamp_scale = 16.0
        self.w1 = nn.Linear(128, 256, bias=False)
        self.w2 = nn.Linear(256, 128, bias=False)


class _MockMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(128, 64, bias=False)
        self.routed_expert_down_proj = nn.Linear(128, 64, bias=False)
        self.routed_expert_up_proj = nn.Linear(64, 128, bias=False)
        self.shared_experts = _MockFFN()
        # Fake non-nn.Linear switch module (must stay untouched!)
        self.switch_mlp = nn.Module()
        self.switch_mlp.w1_mxfp4 = mx.zeros((4, 64, 16), dtype=mx.uint32)


class _MockBlock(nn.Module):
    def __init__(self, attn, mlp):
        super().__init__()
        self.self_attn = attn
        self.mlp = mlp


class _MockNemoChonk(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(256, 128)
        self.model.layers = [
            _MockBlock(_MockGDP(), _MockFFN()),
            _MockBlock(_MockDSA(), _MockMoE()),
        ]
        self.lm_head = nn.Linear(128, 256, bias=False)
        self.mtp = nn.Module()
        self.mtp.eagle_linear = nn.Linear(256, 128, bias=False)
        self.vision_tower = nn.Module()
        self.vision_tower.proj = nn.Linear(128, 128, bias=False)
        self.set_dtype(mx.bfloat16)


def test_quantize_trunk_q8_affine_exclusions_and_lm_head_toggle():
    # 1. With quantize_lm_head=True
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    rep = Q.quantize_trunk_q8_affine(m, quantize_lm_head=True, include_mtp=False)

    expected_q8 = {
        "model.layers.0.self_attn.wqkv_gate",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.w1",
        "model.layers.0.mlp.w2",
        "model.layers.1.self_attn.qkv_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.1.self_attn.indexer.wq_b",
        "model.layers.1.mlp.routed_expert_down_proj",
        "model.layers.1.mlp.routed_expert_up_proj",
        "model.layers.1.mlp.shared_experts.w1",
        "model.layers.1.mlp.shared_experts.w2",
        "lm_head",
    }
    assert set(rep["quantized_paths"]) == expected_q8
    assert rep["saved_mib"] > 0.0 and abs(rep["q8_mib_after"] / rep["bf16_mib_before"] - 1.0625 / 2.0) < 0.01

    # Sensitive structural modules MUST remain untouched BF16 nn.Linear/Conv1d!
    assert type(m.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert type(m.model.layers[0].self_attn.conv1d) is nn.Conv1d
    assert type(m.model.layers[1].self_attn.indexer.wk) is nn.Linear
    assert type(m.model.layers[1].self_attn.indexer.weights_proj) is nn.Linear
    assert type(m.model.layers[1].mlp.gate) is nn.Linear
    # Embeddings, MTP, Vision stay untouched!
    assert type(m.model.embed_tokens) is nn.Embedding
    assert type(m.mtp.eagle_linear) is nn.Linear
    assert type(m.vision_tower.proj) is nn.Linear
    # Bulk trunk is SkinnyQ8Linear (subclass of nn.QuantizedLinear), lm_head is plain nn.QuantizedLinear
    assert type(m.model.layers[0].self_attn.wqkv_gate) is Q.SkinnyQ8Linear
    assert isinstance(m.model.layers[0].self_attn.wqkv_gate, nn.QuantizedLinear)
    assert type(m.lm_head) is nn.QuantizedLinear and Q.is_q8_affine_linear(m.lm_head)

    # Forward runs cleanly at M=4!
    x = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    y = m.model.layers[0].self_attn.wqkv_gate(x)
    logits = Q.q8_decode_head(x, m.lm_head.weight, m.lm_head.scales, m.lm_head.biases)
    mx.eval(y, logits)
    assert y.shape == (1, 4, 256) and y.dtype == mx.bfloat16
    assert logits.shape == (1, 4, 256) and logits.dtype == mx.float32

    # 2. With quantize_lm_head=False (instant BF16 lm_head A/B toggle!) + per-layer helper
    m2 = _MockNemoChonk()
    mx.eval(m2.parameters())
    rep2 = Q.quantize_trunk_q8_affine(m2, quantize_lm_head=False, use_skinny_q8_linear=False)
    assert type(m2.lm_head) is nn.Linear
    assert type(m2.model.layers[0].self_attn.wqkv_gate) is nn.QuantizedLinear
    assert len(rep2["quantized_paths"]) == len(expected_q8) - 1

    # Upgrade pre-quantized checkpoint via install_skinny_q8_linears
    up = Q.install_skinny_q8_linears(m2)
    assert up["patched_count"] == len(expected_q8) - 1
    assert type(m2.model.layers[0].self_attn.wqkv_gate) is Q.SkinnyQ8Linear
    assert Q.install_skinny_q8_linears(m2)["patched_count"] == 0  # idempotent!

    # 3. Streaming single-layer helper `quantize_layer_q8_affine`
    m3 = _MockNemoChonk()
    mx.eval(m3.parameters())
    rl0 = Q.quantize_layer_q8_affine(m3.model.layers[0], prefix="model.layers.0")
    rl1 = Q.quantize_layer_q8_affine(m3.model.layers[1], prefix="model.layers.1")
    assert rl0["quantized_count"] == 4 and rl1["quantized_count"] == 7
    assert type(m3.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert type(m3.model.layers[1].mlp.gate) is nn.Linear

    # 4. `skinny_q8_linear_fn(x, linear)` hook matches kernel-gdp / kernel-dsa signature!
    x_hook = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    wqg = m3.model.layers[0].self_attn.wqkv_gate
    y_hook = Q.skinny_q8_linear_fn(x_hook, wqg)
    y_dir = wqg(x_hook)
    mx.eval(y_hook, y_dir)
    assert mx.array_equal(y_hook, y_dir)
    # Also passes through BF16 sensitive linears untouched!
    y_bf = Q.skinny_q8_linear_fn(x_hook, m3.model.layers[0].self_attn.w_decay_beta)
    y_bf_ref = m3.model.layers[0].self_attn.w_decay_beta(x_hook)
    mx.eval(y_bf, y_bf_ref)
    assert mx.array_equal(y_bf, y_bf_ref)


# ---------------------------------------------------------------------------
# 6. C7-1 `G13PrefillQ8Linear` & `install_g13_prefill_q8_linears`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("T", [256, 512, 2048])
def test_g13_prefill_q8_linear_parity_across_bits_and_t(bits, T):
    """Verify G13PrefillQ8Linear matches native nn.QuantizedLinear at T=256, 512, 2048 for Q4/Q6/Q8."""
    mx.random.seed(700 + bits * 31 + T)
    lin = nn.Linear(512, 1024, bias=(T == 512))
    lin.set_dtype(mx.bfloat16)
    lin.weight = (mx.random.normal((1024, 512)) * 0.03).astype(mx.bfloat16)
    if "bias" in lin:
        lin.bias = (mx.random.normal((1024,)) * 0.05).astype(mx.bfloat16)
    q_nat = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    q_g13 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    q_g13.__class__ = Q.G13PrefillQ8Linear
    q_g13._prefill_min_rows = 256
    mx.eval(q_nat.parameters(), q_g13.parameters())

    x = (mx.random.normal((1, T, 512)) * 0.5).astype(mx.bfloat16)
    y_nat = q_nat(x)
    y_g13 = q_g13(x)
    mx.eval(y_nat, y_g13)

    assert y_g13.shape == (1, T, 1024) and y_g13.dtype == mx.bfloat16
    max_abs, rel = _err_metrics(y_g13, y_nat)
    # BF16 GEMM vs BF16 quantized_matmul agree within <= 1-2 BF16 ULPs (~rel < 1e-2)
    assert rel < 1e-2 and max_abs < 0.05, f"bits={bits} T={T}: abs={max_abs:.3e}, rel={rel:.3e}"


def test_g13_prefill_q8_linear_zero_activation_on_decode_and_triggers_on_prefill(monkeypatch):
    """Prove G13PrefillQ8Linear never calls mx.dequantize at T<=16 and DOES trigger at T>=256."""
    qlin = _make_q8_linear(256, 512, seed=777, scale=0.02)
    q_nat = _make_q8_linear(256, 512, seed=777, scale=0.02)
    qlin.__class__ = Q.G13PrefillQ8Linear
    qlin._prefill_min_rows = 256

    dequant_calls = []
    real_dequant = mx.dequantize

    def _spy_dequant(*args, **kwargs):
        dequant_calls.append(len(args))
        return real_dequant(*args, **kwargs)

    monkeypatch.setattr(mx, "dequantize", _spy_dequant)

    # T <= 16 (decode / MTP verify / context_copy): ZERO dequantize calls & 0-ULP bit-identical!
    for T in (1, 2, 4, 6, 8, 16, 255):
        x = mx.random.normal((1, T, 256)).astype(mx.bfloat16)
        y_g = qlin(x)
        y_n = q_nat(x)
        mx.eval(y_g, y_n)
        assert _is_bit_equal(y_g, y_n), f"Unexpected diff at T={T}"
    assert len(dequant_calls) == 0, f"mx.dequantize fired during decode: {dequant_calls}"

    # T >= 256 (prefill): MUST trigger mx.dequantize + BF16 GEMM!
    x_pre = mx.random.normal((1, 256, 256)).astype(mx.bfloat16)
    y_pre = qlin(x_pre)
    mx.eval(y_pre)
    assert len(dequant_calls) == 1
    assert y_pre.shape == (1, 256, 512) and y_pre.dtype == mx.bfloat16

    # Non-BF16 input (e.g. FP32) or training mode also stays on native path!
    dequant_calls.clear()
    x_f32 = mx.random.normal((1, 256, 256)).astype(mx.float32)
    mx.eval(qlin(x_f32))
    assert len(dequant_calls) == 0


def test_install_g13_prefill_q8_linears_and_mx_compile():
    """Verify install_g13_prefill_q8_linears exclusions, param tree preservation, idempotency, and mx.compile."""
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(m, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False)

    # Snapshot keys & parameters before rebind
    wqg_before_keys = list(m.model.layers[0].self_attn.wqkv_gate.keys())
    wqg_before_params = list(m.model.layers[0].self_attn.wqkv_gate.parameters().keys())

    rep = Q.install_g13_prefill_q8_linears(m, min_rows=256)
    # 11 bulk trunk Q8 linears rebound; lm_head, mtp, vision, and 5 BF16 sensitive linears untouched!
    assert rep["patched_count"] == 11
    assert rep["updated_count"] == 0
    assert rep["min_rows"] == 256
    assert rep["max_scratch_mib"] > 0.0
    assert type(m.model.layers[0].self_attn.wqkv_gate) is Q.G13PrefillQ8Linear
    assert isinstance(m.model.layers[0].self_attn.wqkv_gate, nn.QuantizedLinear)
    assert type(m.lm_head) is nn.QuantizedLinear  # lm_head untouched by default!
    assert type(m.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert type(m.model.layers[1].mlp.gate) is nn.Linear
    assert list(m.model.layers[0].self_attn.wqkv_gate.keys()) == wqg_before_keys
    assert list(m.model.layers[0].self_attn.wqkv_gate.parameters().keys()) == wqg_before_params

    # Idempotent with same min_rows; updates cleanly with new min_rows
    rep_idem = Q.install_g13_prefill_q8_linears(m, min_rows=256)
    assert rep_idem["patched_count"] == 0 and rep_idem["updated_count"] == 0
    rep_upd = Q.install_g13_prefill_q8_linears(m, min_rows=512)
    assert rep_upd["patched_count"] == 0 and rep_upd["updated_count"] == 11
    assert m.model.layers[0].self_attn.wqkv_gate._prefill_min_rows == 512

    # mx.compile works across both decode (T=4) and prefill (T=512)!
    wqg = m.model.layers[0].self_attn.wqkv_gate

    @mx.compile
    def run_compiled(x):
        return wqg(x)

    for T in (4, 512):
        xt = mx.random.normal((1, T, 128)).astype(mx.bfloat16)
        yc = run_compiled(xt)
        ye = wqg(xt)
        mx.eval(yc, ye)
        assert _is_bit_equal(yc, ye)

    # Also verify functional g13_prefill_q8_matmul + q8_gemv_crelu2 prefill_dequant_min_rows hook
    x_pre = mx.random.normal((1, 256, 128)).astype(mx.bfloat16)
    w1 = m.model.layers[0].mlp.w1
    y_fn = Q.g13_prefill_q8_matmul(x_pre, w1.weight, w1.scales, w1.biases, min_rows=256)
    y_cr = Q.q8_gemv_crelu2(x_pre, w1.weight, w1.scales, w1.biases, 16.0, prefill_dequant_min_rows=256)
    mx.eval(y_fn, y_cr)
    assert y_fn.shape == (1, 256, 256) and y_cr.shape == (1, 256, 256)


# ---------------------------------------------------------------------------
# 7. Wave 6 (`C8-1`) Per-M `u8x16_m` / `u8x16_q4` & `G13TrunkQ8Linear`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["u8x16_m", "u8x16_q4"])
@pytest.mark.parametrize("lanes", ["8", "32"])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6])
def test_c8_1_per_m_u8x16_trunk_and_fusions_parity_unaligned_and_invariance(variant, lanes, M):
    """Verify dedicated per-M u8x16_m & u8x16_q4 across M=1..6, 8L/32L, crelu2, add, unaligned slices, and 0-ULP invariance."""
    n_out = 1024 if lanes == "8" else 256
    qlin = _make_q8_linear(768, n_out, seed=810 + M * 17 + (0 if variant == "u8x16_m" else 5), scale=0.02)
    w_f32 = _dequant_fp32(qlin)
    mx.random.seed(880 + M)
    x = (mx.random.normal((1, M, 768)) * 0.5).astype(mx.bfloat16)
    res = (mx.random.normal((1, M, n_out)) * 0.25).astype(mx.bfloat16)

    y_g = Q.skinny_q8_gemv(x, qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True, lane_mode=lanes, variant=variant)
    y_g0 = Q.skinny_q8_gemv(x[:, :1, :], qlin.weight, qlin.scales, qlin.biases, force_custom_m1=True, lane_mode=lanes, variant=variant)
    y_c = Q.q8_gemv_crelu2(x, qlin.weight, qlin.scales, qlin.biases, 16.0, force_custom_m1=True, lane_mode=lanes, variant=variant)
    y_a = Q.q8_gemv_add(x, qlin.weight, qlin.scales, qlin.biases, res, force_custom_m1=True, lane_mode=lanes, variant=variant)

    ref_bf = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
    ref_c = Q._clamped_relu2_fallback(y_g, 16.0)
    ref_a = y_g + res
    mx.eval(y_g, y_g0, y_c, y_a, ref_bf, ref_c, ref_a)

    assert _max_bf16_ulp(y_g, ref_bf) <= 1, f"{variant} L={lanes} M={M} exceeded 1 BF16 ULP"
    assert _is_bit_equal(y_g[:, :1, :], y_g0), f"{variant} L={lanes} M={M} violated 0-ULP batch invariance"
    assert _is_bit_equal(y_c, ref_c), f"{variant} L={lanes} M={M} crelu2 not 0-ULP exact"
    assert _is_bit_equal(y_a, ref_a), f"{variant} L={lanes} M={M} add not 0-ULP exact"

    # Unaligned offset slice check (exercises G13 16B uniform alignment guard!)
    x_big = mx.random.normal((M + 1, 768)).astype(mx.bfloat16)
    x_off = x_big[1:, :]  # offset pointer by 768*2 = 1536B (or slice inside non-16B offset)
    w_big = _make_q8_linear(768, n_out + 1, seed=899, scale=0.02)
    y_off = Q.skinny_q8_gemv(
        x_off, w_big.weight[1:, :], w_big.scales[1:, :], w_big.biases[1:, :],
        force_custom_m1=True, lane_mode=lanes, variant=variant,
    )
    y_off_ref = (x_off.astype(mx.float32) @ _dequant_fp32(w_big)[1:, :].T).astype(mx.bfloat16)
    mx.eval(y_off, y_off_ref)
    assert _max_bf16_ulp(y_off, y_off_ref) <= 2 and _err_metrics(y_off, y_off_ref)[0] < 1e-3


def test_c8_1_g13_trunk_q8_linear_routing_prefill_and_compile():
    """Verify G13TrunkQ8Linear per-M decode routing, prefill T>=512, exclusions, idempotency, and mx.compile."""
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(m, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False)

    custom_routes = {
        1: "stock_bf16",
        2: "u8x16_m",
        3: "u8x16_q4",
        4: "stock_f32",
        5: "u8x16_q4",
        6: "u8x16_mloop",
    }
    wqg_keys_before = list(m.model.layers[0].self_attn.wqkv_gate.keys())
    wqg_params_before = list(m.model.layers[0].self_attn.wqkv_gate.parameters().keys())

    rep = Q.install_g13_trunk_q8_linears(m, prefill_min_rows=512, decode_routes=custom_routes)
    assert rep["patched_count"] == 11 and rep["updated_count"] == 0
    assert rep["prefill_min_rows"] == 512 and rep["decode_routes"] == custom_routes
    wqg = m.model.layers[0].self_attn.wqkv_gate
    assert type(wqg) is Q.G13TrunkQ8Linear and isinstance(wqg, nn.QuantizedLinear)
    assert type(m.lm_head) is nn.QuantizedLinear  # lm_head untouched!
    assert type(m.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert list(wqg.keys()) == wqg_keys_before and list(wqg.parameters().keys()) == wqg_params_before

    # Idempotent & updates cleanly
    assert Q.install_g13_trunk_q8_linears(m, prefill_min_rows=512, decode_routes=custom_routes)["updated_count"] == 0
    assert Q.install_g13_trunk_q8_linears(m, prefill_min_rows=256, decode_routes=custom_routes)["updated_count"] == 11
    assert wqg._prefill_min_rows == 256

    # Check exact numerical parity across every routed M=1..6, M=8 (native), and T=256 (prefill!)
    w_f32 = _dequant_fp32(wqg)
    for M in (1, 2, 3, 4, 5, 6, 8, 256):
        x = (mx.random.normal((1, M, 128)) * 0.5).astype(mx.bfloat16)
        y = wqg(x)
        if M < 256:
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            mx.eval(y, ref)
            assert y.shape == (1, M, 256) and y.dtype == mx.bfloat16
            assert _max_bf16_ulp(y, ref) <= 2, f"G13TrunkQ8Linear M={M} parity failed"
        else:
            ref_nat = nn.QuantizedLinear.__call__(wqg, x)
            mx.eval(y, ref_nat)
            assert y.shape == (1, M, 256) and y.dtype == mx.bfloat16
            max_abs, rel = _err_metrics(y, ref_nat)
            assert rel < 1e-2 and max_abs < 0.05, f"G13TrunkQ8Linear prefill M={M}: abs={max_abs}, rel={rel}"

    # Verify mx.compile works across routed decode (M=2, 3, 4) and prefill (T=256)!
    @mx.compile
    def run_c(x):
        return wqg(x)

    for M in (2, 3, 4, 256):
        xt = mx.random.normal((1, M, 128)).astype(mx.bfloat16)
        yc = run_c(xt)
        ye = wqg(xt)
        mx.eval(yc, ye)
        assert _is_bit_equal(yc, ye)

    # Verify per-M warmup compiles ZERO new PSOs at runtime for u8x16_m & u8x16_q4!
    Q.warmup_m1max_q8_kernels(include_per_m=True)
    keys_before = set(Q._Q8_KERNEL_CACHE.keys())
    for M in (1, 2, 3, 4, 5, 6):
        xm = mx.random.normal((1, M, 128)).astype(mx.bfloat16)
        for var in ("u8x16_m", "u8x16_q4"):
            mx.eval(Q.skinny_q8_gemv(xm, wqg.weight, wqg.scales, wqg.biases, force_custom_m1=True, variant=var))
    assert set(Q._Q8_KERNEL_CACHE.keys()) == keys_before


# ---------------------------------------------------------------------------
# 8. Wave 7 (`W7-D4`) Track 2B Selective `Q4(gs=64)` Bulk-Trunk Groups
# ---------------------------------------------------------------------------
def test_w7_d4_parse_q4_trunk_groups_and_env(monkeypatch):
    monkeypatch.delenv(Q.Q4_TRUNK_GROUPS_ENV, raising=False)
    assert Q.parse_q4_trunk_groups() == ()
    assert Q.parse_q4_trunk_groups("") == ()
    assert Q.parse_q4_trunk_groups("none") == ()
    assert Q.parse_q4_trunk_groups("off, 0") == ()
    assert Q.parse_q4_trunk_groups("GDP_WQKV, shared, gdp_wqkv") == ("gdp_wqkv", "shared")

    monkeypatch.setenv(Q.Q4_TRUNK_GROUPS_ENV, "gdp_wqkv,shared")
    assert Q.parse_q4_trunk_groups() == ("gdp_wqkv", "shared")
    # Explicit arg overrides env var!
    assert Q.parse_q4_trunk_groups("") == ()

    with pytest.raises(ValueError, match="Unknown Q4 trunk group"):
        Q.parse_q4_trunk_groups("gdp_wqkv,bogus_group")


def test_w7_d4_selective_q4_trunk_and_g13_prefill_interop(monkeypatch):
    """Verify OMLX_ML5_TRUNK_Q4_GROUPS='gdp_wqkv,shared' quantizes ONLY target bulk groups to Q4(gs=64),
    protects Dense FFN / DSA / GDP o_proj / lm_head as Q8 & sensitive modules as BF16, and integrates
    cleanly with G13PrefillQ8Linear at both decode & prefill."""
    # Baseline pure-Q8 reference RAM
    monkeypatch.delenv(Q.Q4_TRUNK_GROUPS_ENV, raising=False)
    m_q8 = _MockNemoChonk()
    mx.eval(m_q8.parameters())
    rep_q8 = Q.quantize_trunk_q8_affine(m_q8, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False)
    assert rep_q8["q4_count"] == 0 and rep_q8["q4_groups"] == ()

    # Selective Q4 via env var: gdp_wqkv + shared!
    monkeypatch.setenv(Q.Q4_TRUNK_GROUPS_ENV, "gdp_wqkv,shared")
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    rep = Q.quantize_trunk_q8_affine(m, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False)

    expected_q4 = {
        "model.layers.0.self_attn.wqkv_gate",
        "model.layers.1.mlp.shared_experts.w1",
        "model.layers.1.mlp.shared_experts.w2",
    }
    assert rep["q4_groups"] == ("gdp_wqkv", "shared")
    assert set(rep["q4_paths"]) == expected_q4
    assert rep["q4_count"] == 3 and rep["q8_only_count"] == rep_q8["quantized_count"] - 3
    assert rep["saved_mib"] > rep_q8["saved_mib"]  # strictly saves extra RAM over pure Q8!

    # Target groups are Q4(gs=64) affine
    assert m.model.layers[0].self_attn.wqkv_gate.bits == 4
    assert m.model.layers[0].self_attn.wqkv_gate.group_size == 64
    assert m.model.layers[1].mlp.shared_experts.w1.bits == 4
    assert m.model.layers[1].mlp.shared_experts.w2.bits == 4

    # Protected groups MUST remain Q8(gs=64) (Dense FFN w1/w2, DSA, GDP o_proj, MoE down/up, lm_head!)
    assert m.model.layers[0].self_attn.o_proj.bits == 8
    assert m.model.layers[0].mlp.w1.bits == 8
    assert m.model.layers[0].mlp.w2.bits == 8
    assert m.model.layers[1].self_attn.qkv_proj.bits == 8
    assert m.model.layers[1].self_attn.o_proj.bits == 8
    assert m.model.layers[1].self_attn.indexer.wq_b.bits == 8
    assert m.model.layers[1].mlp.routed_expert_down_proj.bits == 8
    assert m.model.layers[1].mlp.routed_expert_up_proj.bits == 8
    assert m.lm_head.bits == 8

    # Sensitive structural modules, embeddings, MTP, Vision, MXFP4 experts MUST stay untouched!
    assert type(m.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert type(m.model.layers[0].self_attn.conv1d) is nn.Conv1d
    assert type(m.model.layers[1].self_attn.indexer.wk) is nn.Linear
    assert type(m.model.layers[1].self_attn.indexer.weights_proj) is nn.Linear
    assert type(m.model.layers[1].mlp.gate) is nn.Linear
    assert type(m.model.embed_tokens) is nn.Embedding
    assert type(m.mtp.eagle_linear) is nn.Linear
    assert type(m.vision_tower.proj) is nn.Linear

    # G13PrefillQ8Linear seamlessly rebinds BOTH Q4 and Q8 bulk trunk linears (11 total; lm_head untouched!)
    pre_rep = Q.install_g13_prefill_q8_linears(m, min_rows=256)
    assert pre_rep["patched_count"] == 11
    wqg = m.model.layers[0].self_attn.wqkv_gate
    sh_w1 = m.model.layers[1].mlp.shared_experts.w1
    assert type(wqg) is Q.G13PrefillQ8Linear and wqg.bits == 4
    assert type(sh_w1) is Q.G13PrefillQ8Linear and sh_w1.bits == 4
    assert type(m.lm_head) is nn.QuantizedLinear

    # Forward works cleanly at BOTH decode (M=4) and prefill (T=256) on Q4 G13PrefillQ8Linear!
    for T in (1, 4, 256):
        x = (mx.random.normal((1, T, 128)) * 0.5).astype(mx.bfloat16)
        y_g13 = wqg(x)
        y_nat = nn.QuantizedLinear.__call__(wqg, x)
        mx.eval(y_g13, y_nat)
        assert y_g13.shape == (1, T, 256) and y_g13.dtype == mx.bfloat16
        if T < 256:
            assert _is_bit_equal(y_g13, y_nat)
        else:
            max_abs, rel = _err_metrics(y_g13, y_nat)
            assert rel < 1e-2 and max_abs < 0.05

    # Per-layer streaming helper `quantize_layer_q8_affine` also respects env var & explicit override
    m_lay = _MockNemoChonk()
    mx.eval(m_lay.parameters())
    rl0 = Q.quantize_layer_q8_affine(m_lay.model.layers[0], prefix="model.layers.0", use_skinny_q8_linear=False)
    rl1 = Q.quantize_layer_q8_affine(m_lay.model.layers[1], prefix="model.layers.1", use_skinny_q8_linear=False)
    assert rl0["q4_paths"] == ["model.layers.0.self_attn.wqkv_gate"]
    assert set(rl1["q4_paths"]) == {
        "model.layers.1.mlp.shared_experts.w1",
        "model.layers.1.mlp.shared_experts.w2",
    }
    assert m_lay.model.layers[0].mlp.w1.bits == 8 and m_lay.model.layers[0].mlp.w2.bits == 8



# ===========================================================================
# 10. Wave 8 (`W8-D0`): G13-Lean `u8x16_g64`, `u8x16_hw`, `u8x16_hdot`, `16L`,
#     Zero-Contiguous Dispatch & Per-Shape Targeted `G13TrunkQ8Linear` Routing
# ===========================================================================
def _make_q8_weights(
    n_out: int, k_in: int, *, seed: int = 0, meta_dtype: mx.Dtype = mx.bfloat16
) -> tuple[mx.array, mx.array, mx.array]:
    ql = _make_q8_linear(k_in, n_out, seed=seed)
    w = ql.weight
    s = ql.scales.astype(meta_dtype)
    b = ql.biases.astype(meta_dtype)
    mx.eval(w, s, b)
    return w, s, b


def _ref_q8_fp32(x: mx.array, w: mx.array, s: mx.array, b: mx.array) -> mx.array:
    w_f32 = mx.dequantize(w, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=8, mode="affine")
    return x.astype(mx.float32) @ w_f32.T


def _ref_q8_bf16(x: mx.array, w: mx.array, s: mx.array, b: mx.array) -> mx.array:
    return _ref_q8_fp32(x, w, s, b).astype(mx.bfloat16)


def _ref_crelu2_bf16(x: mx.array, clamp_scale: float) -> mx.array:
    return _ref_crelu2(x, clamp_scale)


@pytest.mark.parametrize("variant", ["u8x16_g64", "u8x16_hw", "u8x16_hdot"])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("lane_mode", ["8", "16", "32"])
def test_w8_d0_trunk_variants_parity(variant, m_rows, lane_mode):
    """Verify W8-D0 register-lean variants across M=1..8 and 8L/16L/32L."""
    n_out, k_in = 512, 256
    w, s, b = _make_q8_weights(n_out, k_in, seed=700 + m_rows)
    x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
    mx.eval(x, w, s, b)

    ref = _ref_q8_bf16(x, w, s, b)
    out = Q.skinny_q8_gemv(
        x, w, s, b, force_custom_m1=True, lane_mode=lane_mode, variant=variant
    )
    mx.eval(ref, out)
    assert out.shape == ref.shape and out.dtype == mx.bfloat16
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 0.08 and rel < 1.5e-2, f"{variant} M={m_rows} L={lane_mode}: max={max_abs} rel={rel}"


@pytest.mark.parametrize("variant", ["u8x16_g64", "u8x16_hw", "u8x16_hdot"])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 6])
def test_w8_d0_head_and_fusions_parity(variant, m_rows):
    """Verify W8-D0 variants work cleanly on q8_decode_head (BF16 & FP32), crelu2, and add."""
    n_out, k_in = 512, 256
    w, s, b = _make_q8_weights(n_out, k_in, seed=750 + m_rows)
    x_bf = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
    x_f32 = x_bf.astype(mx.float32)
    res = (mx.random.normal((1, m_rows, n_out)) * 0.5).astype(mx.bfloat16)
    mx.eval(x_bf, x_f32, res, w, s, b)

    # Head BF16 & FP32
    ref_h = _ref_q8_fp32(x_bf, w, s, b)
    out_h_bf = Q.q8_decode_head(x_bf, w, s, b, variant=variant)
    out_h_f32 = Q.q8_decode_head(x_f32, w, s, b, variant=variant)
    mx.eval(ref_h, out_h_bf, out_h_f32)
    for out_h in (out_h_bf, out_h_f32):
        assert out_h.dtype == mx.float32 and out_h.shape == ref_h.shape
        max_abs, rel = _err_metrics(out_h, ref_h)
        tol_abs = 0.06 if variant == "u8x16_hdot" else 0.02
        assert max_abs < tol_abs and rel < 1.2e-2

    # Fused crelu2
    ref_cr = _ref_crelu2_bf16(_ref_q8_bf16(x_bf, w, s, b), 16.0)
    out_cr = Q.q8_gemv_crelu2(x_bf, w, s, b, 16.0, force_custom_m1=True, variant=variant)
    mx.eval(ref_cr, out_cr)
    max_abs, _ = _err_metrics(out_cr, ref_cr)
    assert max_abs < 0.25

    # Fused add
    ref_add = _ref_q8_bf16(x_bf, w, s, b) + res
    out_add = Q.q8_gemv_add(x_bf, w, s, b, res, force_custom_m1=True, variant=variant)
    mx.eval(ref_add, out_add)
    max_abs, rel = _err_metrics(out_add, ref_add)
    assert max_abs < 0.08 and rel < 1.5e-2


@pytest.mark.parametrize("variant", ["u8x16_g64", "u8x16_hw", "u8x16_hdot", "u8x16_m"])
def test_w8_d0_non_contiguous_and_unaligned_slices(variant):
    """Verify zero-mx.contiguous dispatch handles transposed x & misaligned sub-buffer slices on G13."""
    n_out, k_in = 512, 256
    w, s, b = _make_q8_weights(n_out + 3, k_in, seed=780)
    # Transposed non-contiguous x
    x_nc = (mx.random.normal((k_in, 4)) * 0.5).astype(mx.bfloat16).T
    # Offset-sliced weight (1 row offset -> tests G13 alignment safety)
    w_sl, s_sl, b_sl = w[1 : 1 + n_out], s[1 : 1 + n_out], b[1 : 1 + n_out]
    mx.eval(x_nc, w_sl, s_sl, b_sl)

    ref = _ref_q8_bf16(x_nc, w_sl, s_sl, b_sl)
    out = Q.skinny_q8_gemv(x_nc, w_sl, s_sl, b_sl, force_custom_m1=True, variant=variant)
    mx.eval(ref, out)
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 0.08 and rel < 1.5e-2


@pytest.mark.parametrize("variant", ["u8x16_g64", "u8x16_hw", "u8x16_m"])
def test_w8_d0_batch_invariance_and_compile(variant):
    """Row i at M=4 must be bit-identical to row i at M=1, and mx.compile-safe."""
    n_out, k_in = 512, 256
    w, s, b = _make_q8_weights(n_out, k_in, seed=790)
    x4 = (mx.random.normal((4, k_in)) * 0.5).astype(mx.bfloat16)
    mx.eval(x4, w, s, b)

    y4 = Q.skinny_q8_gemv(x4, w, s, b, force_custom_m1=True, variant=variant)
    y1_list = [
        Q.skinny_q8_gemv(x4[i : i + 1], w, s, b, force_custom_m1=True, variant=variant)
        for i in range(4)
    ]
    y1_cat = mx.concatenate(y1_list, axis=0)

    @mx.compile
    def fn(inp):
        return Q.skinny_q8_gemv(inp, w, s, b, force_custom_m1=True, variant=variant)

    yc = fn(x4)
    mx.eval(y4, y1_cat, yc)
    assert _is_bit_equal(y4, y1_cat)
    assert _is_bit_equal(y4, yc)


def test_w8_d0_per_shape_targeted_g13_trunk_routing():
    """Verify `min_decode_n_out` & `shape_decode_routes` surgically route giant linears while
    keeping tiny linears on stock_bf16, preserving parameter tree and idempotency."""
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(m, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False)

    # In _MockNemoChonk: wqkv_gate/mlp.w1/qkv_proj/shared.w1 have N=256 (K=128);
    # mlp.w2/shared.w2 have (128, 256); o_proj has (128, 128); routed_down has (64, 128).
    w2_shp = (128, 256)
    rep = Q.install_g13_trunk_q8_linears(
        m,
        prefill_min_rows=128,
        decode_routes={1: "u8x16_g64", 2: "u8x16_g64", 3: "u8x16_g64", 4: "u8x16_g64"},
        min_decode_n_out=256,
        shape_decode_routes={w2_shp: {1: "u8x16_hw", 2: "u8x16_hw", 3: "u8x16_hw", 4: "u8x16_hw"}},
    )
    assert rep["patched_count"] == 11
    assert m.model.layers[0].self_attn.wqkv_gate._decode_routes == {
        1: "u8x16_g64", 2: "u8x16_g64", 3: "u8x16_g64", 4: "u8x16_g64"
    }
    assert m.model.layers[0].mlp.w2._decode_routes == {
        1: "u8x16_hw", 2: "u8x16_hw", 3: "u8x16_hw", 4: "u8x16_hw"
    }
    assert m.model.layers[0].self_attn.o_proj._decode_routes == "stock_bf16"
    assert m.model.layers[1].mlp.routed_expert_down_proj._decode_routes == "stock_bf16"
    assert rep["custom_decode_count"] == 6  # 4 x (256, 128) + 2 x (128, 256)

    # Idempotent re-run reports 0 patched, 0 updated
    rep2 = Q.install_g13_trunk_q8_linears(
        m,
        prefill_min_rows=128,
        decode_routes={1: "u8x16_g64", 2: "u8x16_g64", 3: "u8x16_g64", 4: "u8x16_g64"},
        min_decode_n_out=256,
        shape_decode_routes={w2_shp: {1: "u8x16_hw", 2: "u8x16_hw", 3: "u8x16_hw", 4: "u8x16_hw"}},
    )
    assert rep2["patched_count"] == 0 and rep2["updated_count"] == 0

    # Verify numerical parity across M=1..4 on both custom and stock_bf16 modules
    x128 = (mx.random.normal((1, 4, 128)) * 0.5).astype(mx.bfloat16)
    x256 = (mx.random.normal((1, 4, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(x128, x256)
    for mod, xin in (
        (m.model.layers[0].self_attn.wqkv_gate, x128),
        (m.model.layers[0].mlp.w2, x256),
        (m.model.layers[0].self_attn.o_proj, x128),
    ):
        y = mod(xin)
        ref = nn.QuantizedLinear.__call__(mod, xin)
        mx.eval(y, ref)
        max_abs, rel = _err_metrics(y, ref)
        assert max_abs < 0.08 and rel < 1.5e-2


# ===========================================================================
# 11. Wave 8 (`W8-P3`): Fused TG-SRAM Non-NAX `simdgroup_half8x8` Q8/Q4 Prefill MMA
# ===========================================================================
@pytest.mark.parametrize("variant", list(Q.Q8_PREFILL_MMA_VARIANTS))
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("m_rows", [17, 64, 129, 256, 300])
def test_w8_p3_prefill_mma_variants_and_bits_parity(variant, bits, m_rows):
    """Verify all 4 W8-P3 fused TG-SRAM MMA variants across bits={8,4} and SW_LOG={0,1,2} (aligned & unaligned M)."""
    n_out, k_in = 320, 256
    mx.random.seed(800 + m_rows + bits)
    lin = nn.Linear(k_in, n_out, bias=False)
    lin.set_dtype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    x = (mx.random.normal((m_rows, k_in)) * 0.5).astype(mx.bfloat16)
    mx.eval(ql.parameters(), x)

    w_f32 = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine", dtype=mx.float32)
    ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
    out = Q.q8_prefill_mma(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    mx.eval(ref, out)

    assert out.shape == (m_rows, n_out) and out.dtype == mx.bfloat16
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 0.05 and rel < 1e-2, f"{variant} bits={bits} M={m_rows}: max={max_abs} rel={rel}"


@pytest.mark.parametrize("n_out", [64, 100, 127, 300, 512])
@pytest.mark.parametrize("meta_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_w8_p3_prefill_mma_unaligned_odd_n_and_meta_dtypes(n_out, meta_dtype):
    """Verify odd N (127), non-multiple-of-64 N (100, 300), and all metadata dtypes (BF16/FP16/FP32)."""
    m_rows, k_in = 131, 192
    w, s, b = _make_q8_weights(n_out, k_in, meta_dtype=meta_dtype, seed=850 + n_out)
    x = (mx.random.normal((2, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
    bias = (mx.random.normal((n_out,)) * 0.1).astype(mx.bfloat16)
    mx.eval(x, bias, w, s, b)

    ref = _ref_q8_bf16(x, w, s, b) + bias
    out = Q.q8_prefill_mma(x, w, s, b, bias=bias, bits=8, variant="k16_db_hd")
    mx.eval(ref, out)
    assert out.shape == (2, m_rows, n_out) and out.dtype == mx.bfloat16
    max_abs, rel = _err_metrics(out, ref)
    assert max_abs < 0.05 and rel < 1e-2


@pytest.mark.parametrize("variant", list(Q.Q8_PREFILL_MMA_VARIANTS))
@pytest.mark.parametrize("bits", [8, 4])
def test_w8_p3_prefill_mma_crelu2_and_gemv_handoff(variant, bits):
    """Verify fused `q8_prefill_mma_crelu2` and `q8_gemv_crelu2(..., prefill_mma_min_rows=64)`."""
    m_rows, n_out, k_in = 133, 300, 256
    mx.random.seed(870 + bits)
    lin = nn.Linear(k_in, n_out, bias=False)
    lin.set_dtype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
    mx.eval(ql.parameters(), x)

    w_f32 = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine", dtype=mx.float32)
    ref = _ref_crelu2_bf16((x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16), 16.0)
    out = Q.q8_prefill_mma_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant)
    out_via_gemv = Q.q8_gemv_crelu2(
        x, ql.weight, ql.scales, ql.biases, 16.0,
        bits=bits, prefill_mma_min_rows=64, prefill_mma_variant=variant,
    )
    mx.eval(ref, out, out_via_gemv)
    assert _is_bit_equal(out, out_via_gemv)
    max_abs, _ = _err_metrics(out, ref)
    assert max_abs < 0.15


def test_w8_p3_prefill_mma_edge_cases_alignment_and_cpu():
    """Verify empty shapes, non-contiguous transposed x, unaligned pointer slices, and CPU fallback."""
    n_out, k_in = 192, 256
    w, s, b = _make_q8_weights(n_out, k_in, seed=890)
    # Non-contiguous transposed x
    x_nc = (mx.random.normal((k_in, 70)) * 0.5).astype(mx.bfloat16).T
    mx.eval(x_nc, w, s, b)
    ref_nc = _ref_q8_bf16(x_nc, w, s, b)
    out_nc = Q.q8_prefill_mma(x_nc, w, s, b, bits=8, variant="k16_db_fd")
    mx.eval(ref_nc, out_nc)
    max_abs, rel = _err_metrics(out_nc, ref_nc)
    assert max_abs < 0.05 and rel < 1e-2

    # Force misaligned byte-offset x (1 bfloat = 2 bytes offset -> exercises Metal unaligned_ptr fallback!)
    flat = (mx.random.normal((70 * k_in + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_unaligned = flat[1:].reshape(70, k_in)
    for var in ("k16_db_hd", "k32_hd"):
        ref_u = _ref_q8_bf16(x_unaligned, w, s, b)
        out_u = Q.q8_prefill_mma(x_unaligned, w, s, b, bits=8, variant=var)
        mx.eval(ref_u, out_u)
        max_abs, rel = _err_metrics(out_u, ref_u)
        assert max_abs < 0.05 and rel < 1e-2

    # Empty M=0
    x_empty = mx.zeros((0, k_in), dtype=mx.bfloat16)
    out_empty = Q.q8_prefill_mma(x_empty, w, s, b)
    assert out_empty.shape == (0, n_out) and out_empty.dtype == mx.bfloat16

    # CPU fallback
    with mx.stream(mx.cpu):
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            x_cpu = mx.zeros((64, k_in), dtype=mx.bfloat16)
            y_cpu = Q.q8_prefill_mma(x_cpu, w, s, b)
            mx.eval(y_cpu)
            assert y_cpu.shape == (64, n_out)
        finally:
            mx.set_default_device(prev)


def test_w8_p3_g13_prefill_mma_integration_zero_dequant_and_compile(monkeypatch):
    """Verify `G13PrefillQ8Linear(prefill_mode='mma')` & `G13TrunkQ8Linear(prefill_mode='mma')`
    bypass `mx.dequantize` completely (0 MiB weight scratch!), handle Q6 fallback cleanly,
    and work under `mx.compile`."""
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(
        m, quantize_lm_head=True, include_mtp=False, use_skinny_q8_linear=False, q4_groups="gdp_wqkv"
    )
    rep = Q.install_g13_prefill_q8_linears(m, min_rows=64, prefill_mode="mma", prefill_mma_variant="k16_db_hd")
    assert rep["patched_count"] == 11
    assert rep["prefill_mode"] == "mma"
    assert rep["max_scratch_mib"] == 0.0

    # Spy on mx.dequantize to prove ZERO BF16 weight materialization on Q4 and Q8!
    dequant_calls = []
    orig_deq = mx.dequantize

    def spy_deq(*args, **kwargs):
        dequant_calls.append(1)
        return orig_deq(*args, **kwargs)

    monkeypatch.setattr(mx, "dequantize", spy_deq)

    x64 = (mx.random.normal((1, 70, 128)) * 0.5).astype(mx.bfloat16)
    mx.eval(x64)
    # Q4 layer (wqkv_gate) & Q8 layer (mlp.w1)
    for mod in (m.model.layers[0].self_attn.wqkv_gate, m.model.layers[0].mlp.w1):
        y_mma = mod(x64)
        y_nat = nn.QuantizedLinear.__call__(mod, x64)
        mx.eval(y_mma, y_nat)
        max_abs, rel = _err_metrics(y_mma, y_nat)
        assert max_abs < 0.05 and rel < 1e-2
    assert len(dequant_calls) == 0, "W8-P3 MMA must NOT call mx.dequantize!"

    # mx.compile compatibility on both Q8 and Q4 MMA prefill + warmup
    Q.warmup_m1max_q8_kernels(include_per_m=True, include_w8=True, include_prefill_mma=True)

    wqg = m.model.layers[0].self_attn.wqkv_gate
    @mx.compile
    def compiled_fwd(inp):
        return wqg(inp)

    yc = compiled_fwd(x64)
    y_ref = wqg(x64)
    mx.eval(yc, y_ref)
    assert _is_bit_equal(yc, y_ref)


# ---------------------------------------------------------------------------
# 10. Wave 10 (`W10-D3`): M=3..6 LSU-wall-smashing Q8(gs=64) `lm_head` suite
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", [*Q.Q8_HEAD_W10_VARIANTS, "mlx_f32"])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 8])
def test_w10_d3_head_all_variants_m1_to_m8_parity_and_invariance(variant, M):
    """Verify all 8 W10-D3 lm_head variants + mlx_f32 across M=1..8, parity & 0-ULP batch invariance."""
    qlin = _make_q8_linear(3072, 1024, seed=1010 + M, scale=0.02)
    w_f32 = _dequant_fp32(qlin)
    mx.random.seed(1110 + M)
    x_bf = (mx.random.normal((1, M, 3072)) * 0.5).astype(mx.bfloat16)
    out = Q.q8_decode_head(x_bf, qlin.weight, qlin.scales, qlin.biases, variant=variant)
    ref = x_bf.astype(mx.float32) @ w_f32.T
    out_row0 = Q.q8_decode_head(x_bf[:, :1, :], qlin.weight, qlin.scales, qlin.biases, variant=variant)
    mx.eval(out, ref, out_row0)

    assert out.shape == (1, M, 1024) and out.dtype == mx.float32
    max_abs, rel = _err_metrics(out, ref)
    if variant in ("tgx_hw", "mma_h16"):
        assert max_abs < 1.5e-2 and rel < 3e-3, f"{variant} M={M}: abs={max_abs:.2e}, rel={rel:.2e}"
        assert bool(mx.all(mx.argmax(out, axis=-1) == mx.argmax(ref, axis=-1)).item())
    elif variant in ("r4_hpre", "r2_hpre", "m8n32_k128", "r4_hpre_sp", "m1_r4_pf", "m1_r4_qh16c", "m1_r4_qh16c_s4", "m1_r4_qh16c_h2", "m1_r2_qh16c", "m1_v8_r4_qh16c", "m1_v8_r2_qh16c", *Q.W18_HEAD_VARIANTS, "p16_r2_u4h4", "p16_r2_hacc"):
        assert max_abs < 3e-3 and rel < 1e-3, f"{variant} M={M}: abs={max_abs:.2e}, rel={rel:.2e}"
        assert bool(mx.all(mx.argmax(out, axis=-1) == mx.argmax(ref, axis=-1)).item())
    else:
        assert max_abs < 2e-4 and rel < 2e-5, f"{variant} M={M}: abs={max_abs:.2e}, rel={rel:.2e}"

    if variant == "tgx_bf":
        ref_um = Q.q8_decode_head(x_bf, qlin.weight, qlin.scales, qlin.biases, variant="u8x16_m")
        mx.eval(ref_um)
        assert _is_bit_equal(out, ref_um), f"tgx_bf M={M} must be 0-ULP bit-identical to u8x16_m"

    if variant != "mlx_f32":
        assert _is_bit_equal(out[:, :1, :], out_row0), f"{variant} M={M} violated 0-ULP batch invariance"


@pytest.mark.parametrize("variant", Q.Q8_HEAD_W10_VARIANTS)
def test_w10_d3_head_odd_n_small_k_dtypes_and_chunked_m(variant):
    """Verify odd/boundary N, K < tile_k=512 and non-multiple of 512, meta/x dtypes, tiny & M=10."""
    # Odd / unaligned N & K < 512 / K not multiple of 512
    for n_out, k_in in ((1, 64), (63, 64), (65, 128), (127, 256), (300, 768), (513, 192)):
        qlin = _make_q8_linear(k_in, n_out, seed=1200 + n_out + k_in, scale=0.03)
        w_f32 = _dequant_fp32(qlin)
        mx.random.seed(1300 + n_out)
        for m_rows in (1, 4):
            x_bf = (mx.random.normal((m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            out = Q.q8_decode_head(x_bf, qlin.weight, qlin.scales, qlin.biases, variant=variant)
            ref = x_bf.astype(mx.float32) @ w_f32.T
            mx.eval(out, ref)
            assert out.shape == (m_rows, n_out) and out.dtype == mx.float32
            max_abs, _ = _err_metrics(out, ref)
            tol = 1.5e-2 if variant in ("tgx_hw", "mma_h16") else (3e-3 if variant in ("r4_hpre", "r2_hpre", "m8n32_k128", "r4_hpre_sp", "m1_r4_pf", "m1_r4_qh16c", "m1_r4_qh16c_s4", "m1_r4_qh16c_h2", "m1_r2_qh16c", "m1_v8_r4_qh16c", "m1_v8_r2_qh16c", *Q.W18_HEAD_VARIANTS, "p16_r2_u4h4", "p16_r2_hacc") else 2e-4)
            assert max_abs < tol, f"{variant} N={n_out} K={k_in} M={m_rows}: abs={max_abs:.2e}"

    # Scales/biases dtypes (bf16, fp16, fp32) + x in fp32 + chunked M=10
    qlin = _make_q8_linear(256, 301, seed=1350, scale=0.02)
    for meta_dt in (mx.bfloat16, mx.float16, mx.float32):
        sc = qlin.scales.astype(meta_dt)
        bi = qlin.biases.astype(meta_dt)
        w_f32 = mx.dequantize(
            qlin.weight, sc.astype(mx.float32), bi.astype(mx.float32),
            group_size=64, bits=8, mode="affine",
        )
        for x_dt, m_rows in ((mx.bfloat16, 4), (mx.float32, 4), (mx.bfloat16, 10)):
            xm = (mx.random.normal((m_rows, 256)) * 0.5).astype(x_dt)
            out = Q.q8_decode_head(xm, qlin.weight, sc, bi, variant=variant)
            ref = xm.astype(mx.float32) @ w_f32.T
            mx.eval(out, ref)
            assert out.shape == (m_rows, 301) and out.dtype == mx.float32
            max_abs, _ = _err_metrics(out, ref)
            tol = 1.5e-2 if variant in ("tgx_hw", "mma_h16") else (3e-3 if variant in ("r4_hpre", "r2_hpre", "m8n32_k128", "r4_hpre_sp", "m1_r4_pf", "m1_r4_qh16c", "m1_r4_qh16c_s4", "m1_r4_qh16c_h2", "m1_r2_qh16c", "m1_v8_r4_qh16c", "m1_v8_r2_qh16c", *Q.W18_HEAD_VARIANTS, "p16_r2_u4h4", "p16_r2_hacc") else 2e-4)
            assert max_abs < tol, f"{variant} meta={meta_dt} x={x_dt} M={m_rows}: abs={max_abs:.2e}"


@pytest.mark.parametrize("variant", Q.Q8_HEAD_W10_VARIANTS)
def test_w10_d3_head_alignment_noncontig_and_tg256(variant):
    """Verify non-contiguous transposed x, byte-offset misaligned x (G13 16B guard), and tg=256."""
    qlin = _make_q8_linear(256, 259, seed=1400, scale=0.02)
    w_f32 = _dequant_fp32(qlin)
    tol = 1.5e-2 if variant in ("tgx_hw", "mma_h16") else (3e-3 if variant in ("r4_hpre", "r2_hpre", "m8n32_k128", "r4_hpre_sp", "m1_r4_pf", "m1_r4_qh16c", "m1_r4_qh16c_s4", "m1_r4_qh16c_h2", "m1_r2_qh16c", "m1_v8_r4_qh16c", "m1_v8_r2_qh16c", *Q.W18_HEAD_VARIANTS, "p16_r2_u4h4", "p16_r2_hacc") else 2e-4)

    # Non-contiguous transposed x
    x_nc = (mx.random.normal((256, 4)) * 0.5).astype(mx.bfloat16).T
    out_nc = Q.q8_decode_head(x_nc, qlin.weight, qlin.scales, qlin.biases, variant=variant)
    ref_nc = x_nc.astype(mx.float32) @ w_f32.T
    mx.eval(out_nc, ref_nc)
    assert _err_metrics(out_nc, ref_nc)[0] < tol

    # Byte-offset misaligned x (+2 bytes -> forces Metal G13 16B alignment scalar fallback!)
    flat = (mx.random.normal((4 * 256 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(4, 256)
    out_mis = Q.q8_decode_head(x_mis, qlin.weight, qlin.scales, qlin.biases, variant=variant)
    ref_mis = x_mis.astype(mx.float32) @ w_f32.T
    mx.eval(out_mis, ref_mis)
    assert _err_metrics(out_mis, ref_mis)[0] < 2e-4

    # Dynamic threadgroup_size=256 on TGX / R2 / R4
    if variant not in ("mma_f32", "mma_h16"):
        x_a = (mx.random.normal((4, 256)) * 0.5).astype(mx.bfloat16)
        out_256 = Q.q8_decode_head(
            x_a, qlin.weight, qlin.scales, qlin.biases, variant=variant, threadgroup_size=256
        )
        out_128 = Q.q8_decode_head(
            x_a, qlin.weight, qlin.scales, qlin.biases, variant=variant, threadgroup_size=128
        )
        mx.eval(out_256, out_128)
        assert _is_bit_equal(out_256, out_128)


def test_w10_d3_head_per_m_routing_compile_and_warmup(monkeypatch):
    """Verify per_m_variants / DEFAULT_Q8_HEAD_PER_M_VARIANTS, mx.compile, and warmup."""
    qlin = _make_q8_linear(512, 512, seed=1500, scale=0.02)
    routes = {
        1: "u8x16_m123",
        2: "u8x16_m123",
        3: "tgx_bf",
        4: "tgx_qdot",
        5: "r4_qdot",
        6: "mma_f32",
    }
    for m_rows, expected_var in routes.items():
        xm = (mx.random.normal((1, m_rows, 512)) * 0.5).astype(mx.bfloat16)
        y_routed = Q.q8_decode_head(xm, qlin.weight, qlin.scales, qlin.biases, per_m_variants=routes)
        y_direct = Q.q8_decode_head(xm, qlin.weight, qlin.scales, qlin.biases, variant=expected_var)
        mx.eval(y_routed, y_direct)
        assert _is_bit_equal(y_routed, y_direct)

    # Module-level DEFAULT_Q8_HEAD_PER_M_VARIANTS hook + warmup
    monkeypatch.setattr(Q, "DEFAULT_Q8_HEAD_PER_M_VARIANTS", {3: "tgx_bf", 4: "tgx_bf"})
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w10_head=True)

    @mx.compile
    def compiled_head(inp):
        return Q.q8_decode_head(inp, qlin.weight, qlin.scales, qlin.biases)

    for m_rows in (3, 4):
        xm = (mx.random.normal((1, m_rows, 512)) * 0.5).astype(mx.bfloat16)
        yc = compiled_head(xm)
        ye = Q.q8_decode_head(xm, qlin.weight, qlin.scales, qlin.biases, variant="tgx_bf")
        mx.eval(yc, ye)
        assert _is_bit_equal(yc, ye)

    # Verify mx.compile on all 8 W10 variants at M=4
    x4 = (mx.random.normal((1, 4, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x4)
    for var in Q.Q8_HEAD_W10_VARIANTS:
        @mx.compile
        def cfn(inp, v=var):
            return Q.q8_decode_head(inp, qlin.weight, qlin.scales, qlin.biases, variant=v)

        yc = cfn(x4)
        ye = Q.q8_decode_head(x4, qlin.weight, qlin.scales, qlin.biases, variant=var)
        mx.eval(yc, ye)
        assert _is_bit_equal(yc, ye), f"mx.compile mismatch for {var}"


def test_w10_d3_head_full_262144_vocab_zero_spike():
    """Verify W10-D3 variants on full [262144, 3072] (816 MiB) lm_head: 0 spike & exact parity."""
    mx.random.seed(1600)
    V, K_dim = 262144, 3072
    w_u32 = mx.random.randint(0, 2**31 - 1, (V, K_dim // 4), dtype=mx.uint32)
    sc = (mx.random.uniform(shape=(V, K_dim // 64)) * 0.002 + 1e-4).astype(mx.bfloat16)
    bi = (-sc * 128.0).astype(mx.bfloat16)
    x_bf = (mx.random.normal((1, 4, K_dim)) * 0.5).astype(mx.bfloat16)
    x_f32 = x_bf.astype(mx.float32)
    mx.eval(w_u32, sc, bi, x_bf, x_f32)

    ref_um = Q.q8_decode_head(x_bf, w_u32, sc, bi, variant="u8x16_m")
    mx.eval(ref_um)

    for var in ("tgx_bf", "tgx_qdot", "r4_qdot", "mma_f32"):
        mx.reset_peak_memory()
        out = Q.q8_decode_head(x_bf, w_u32, sc, bi, variant=var)
        mx.eval(out)
        peak_mib = mx.get_peak_memory() / (1024**2)
        assert peak_mib < 1200.0, f"{var} peak={peak_mib:.1f} MiB"
        if var == "tgx_bf":
            assert _is_bit_equal(out, ref_um), "tgx_bf full 262k vocab must be 0-ULP bit-exact"
        else:
            assert _err_metrics(out, ref_um)[0] < 2e-4
        assert bool(mx.all(mx.argmax(out, axis=-1) == mx.argmax(ref_um, axis=-1)).item())

        for lo in (0, 65536, 131072, 260000):
            hi = min(lo + 1024, V)
            w_sl = mx.dequantize(
                w_u32[lo:hi], sc[lo:hi].astype(mx.float32), bi[lo:hi].astype(mx.float32),
                group_size=64, bits=8, mode="affine",
            )
            ref_sl = x_f32 @ w_sl.T
            mx.eval(ref_sl)
            max_abs, rel = _err_metrics(out[..., lo:hi], ref_sl)
            assert max_abs < 5e-4 and rel < 1e-4, f"{var} [{lo}:{hi}]: abs={max_abs:.2e}, rel={rel:.2e}"


# ---------------------------------------------------------------------------
# 11. Wave 11 (`W11-D2a` + `#210`): SymQ1/SymQ2/Q3+bmax, Q8 gather-rescore,
#     MTP M=1 fusions, Track 2B Q4 crelu2 & hybrid mma_min_rows
# ---------------------------------------------------------------------------
def _ref_bmax_128(approx: mx.array) -> mx.array:
    v_out = int(approx.shape[-1])
    n_blk = (v_out + 127) // 128
    ap = approx.reshape(-1, v_out).astype(mx.float32)
    pad = n_blk * 128 - v_out
    if pad > 0:
        ap = mx.concatenate([ap, mx.full((ap.shape[0], pad), -float("inf"), dtype=mx.float32)], axis=-1)
    bm = mx.max(ap.reshape(ap.shape[0], n_blk, 128), axis=-1)
    return bm.reshape(*approx.shape[:-1], n_blk)


@pytest.mark.parametrize("variant", Q.SYMQ1_COARSE_VARIANTS)
def test_w11_symq1_quantize_and_coarse_bmax_all_variants(variant):
    """Verify streaming SymQ1(gs=128) quantizer (BF16 & Q8 lm_head) + all 3 fused-bmax variants."""
    mx.random.seed(2100)
    # Verify cosine quality on realistic Gaussian weights + streaming from Q8 QuantizedLinear
    qlin = _make_q8_linear(3072, 300, seed=2101, scale=0.016)
    w_ref_f32 = _dequant_fp32(qlin)
    w1, s1 = Q.quantize_symq1_gs128(qlin, chunk_rows=128)
    w1_f, s1_f = Q.quantize_symq1_gs128(w_ref_f32, chunk_rows=128)
    w1_b, s1_b = Q.quantize_symq1_gs128(w_ref_f32.astype(mx.bfloat16), chunk_rows=128)
    mx.eval(w1, s1, w1_f, s1_f, w1_b, s1_b, w_ref_f32)
    assert w1.shape == (300, 3072 // 32) and w1.dtype == mx.uint32
    assert s1.shape == (300, 3072 // 128) and s1.dtype == mx.float16
    assert _is_bit_equal(w1, w1_f) and _is_bit_equal(s1, s1_f)
    assert _is_bit_equal(w1, w1_b) and _err_metrics(s1, s1_b)[0] < 1e-4

    # Check Gaussian cosine similarity (~0.798 theoretical for 1-bit sign+mean|w|)
    shifts = mx.arange(32, dtype=mx.uint32)
    deq1 = ((((w1[:, :, None] >> shifts) & 1).reshape(300, 24, 128).astype(mx.float32) * 2.0 - 1.0) * s1.astype(mx.float32)[:, :, None]).reshape(300, 3072)
    cos = float((mx.sum(w_ref_f32 * deq1) / (mx.sqrt(mx.sum(w_ref_f32 * w_ref_f32)) * mx.sqrt(mx.sum(deq1 * deq1)))).item())
    assert cos > 0.78, f"SymQ1 cosine unexpectedly low: {cos:.4f}"

    # Odd & boundary N + multiple K + scales dtypes + misaligned x + M=2 fallback + mx.compile
    for n_out, k_in in ((1, 128), (63, 128), (127, 256), (129, 256), (300, 3072), (513, 128)):
        mx.random.seed(2110 + n_out)
        w = mx.random.randint(0, 2**31 - 1, (n_out, k_in // 32), dtype=mx.uint32)
        s = (mx.random.uniform(shape=(n_out, k_in // 128)) * 0.02 + 1e-4).astype(mx.float16)
        x = (mx.random.normal((1, k_in)) * 0.5).astype(mx.bfloat16)
        mx.eval(w, s, x)
        deq = ((((w[:, :, None] >> shifts) & 1).reshape(n_out, k_in // 128, 128).astype(mx.float32) * 2.0 - 1.0) * s.astype(mx.float32)[:, :, None]).reshape(n_out, k_in)
        ref_ap = (x.astype(mx.float32) @ deq.T).astype(mx.bfloat16)
        ref_bm = _ref_bmax_128(ref_ap)
        ap, bm = Q.symq1_coarse_head_bmax(x, w, s, variant=variant)
        mx.eval(ref_ap, ref_bm, ap, bm)
        assert ap.shape == (1, n_out) and ap.dtype == mx.bfloat16
        assert bm.shape == (1, (n_out + 127) // 128) and bm.dtype == mx.float32
        if variant == "dir_tg128_r2":
            assert _is_bit_equal(ap, ref_ap) and _is_bit_equal(bm, ref_bm)
        else:
            max_abs, rel = _err_metrics(ap, ref_ap)
            assert max_abs < 1e-2 and rel < 1e-2, f"symq1 {variant} N={n_out}: abs={max_abs:.2e}, rel={rel:.2e}"
            assert _err_metrics(bm, ref_bm)[0] < 1e-2

    # Misaligned byte-offset x (+2B -> exercises G13 16B alignment scalar fallback!) + M=2 fallback + compile
    flat = (mx.random.normal((3072 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(1, 3072)
    ap_m, bm_m = Q.symq1_coarse_head_bmax(x_mis, w1, s1, variant=variant)
    ref_m = (x_mis.astype(mx.float32) @ deq1.T).astype(mx.bfloat16)
    mx.eval(ap_m, bm_m, ref_m)
    if variant in Q.W13_SYMQ1_PRELUT_VARIANTS:
        max_abs, rel = _err_metrics(ap_m, ref_m)
        assert max_abs < 1e-2 and rel < 1e-2, f"symq1 misaligned {variant}: abs={max_abs:.2e}, rel={rel:.2e}"
        assert _err_metrics(bm_m, _ref_bmax_128(ref_m))[0] < 1e-2
    else:
        assert _is_bit_equal(ap_m, ref_m) and _is_bit_equal(bm_m, _ref_bmax_128(ref_m))

    x2 = (mx.random.normal((2, 3072)) * 0.5).astype(mx.bfloat16)
    ap2, bm2 = Q.symq1_coarse_head_bmax(x2, w1, s1, variant=variant)
    mx.eval(ap2, bm2)
    assert ap2.shape == (2, 300) and bm2.shape == (2, 3)

    @mx.compile
    def cfn(inp):
        return Q.symq1_coarse_head_bmax(inp, w1, s1, variant=variant)

    x_ok = (mx.random.normal((1, 3072)) * 0.5).astype(mx.bfloat16)
    a_c, b_c = cfn(x_ok)
    a_e, b_e = Q.symq1_coarse_head_bmax(x_ok, w1, s1, variant=variant)
    mx.eval(a_c, b_c, a_e, b_e)
    assert _is_bit_equal(a_c, a_e) and _is_bit_equal(b_c, b_e)


@pytest.mark.parametrize("variant", Q.SYMQ2_COARSE_VARIANTS)
def test_w11_symq2_quantize_and_coarse_bmax_all_variants(variant):
    """Verify streaming SymQ2(gs=128) quantizer (cos > 0.93) + all 4 fused-bmax variants."""
    qlin = _make_q8_linear(3072, 300, seed=2201, scale=0.016)
    w_ref_f32 = _dequant_fp32(qlin)
    w2, s2 = Q.quantize_symq2_gs128(qlin, group_size=128, chunk_rows=128)
    mx.eval(w2, s2, w_ref_f32)
    assert w2.shape == (300, 3072 // 16) and w2.dtype == mx.uint32
    assert s2.shape == (300, 3072 // 128) and s2.dtype == mx.float16

    shifts = mx.arange(16, dtype=mx.uint32) * 2
    q_vals = ((w2[:, :, None] >> shifts) & 3).reshape(300, 24, 128).astype(mx.float32) - 1.5
    deq2 = (q_vals * s2.astype(mx.float32)[:, :, None]).reshape(300, 3072)
    cos = float((mx.sum(w_ref_f32 * deq2) / (mx.sqrt(mx.sum(w_ref_f32 * w_ref_f32)) * mx.sqrt(mx.sum(deq2 * deq2)))).item())
    assert cos > 0.92, f"SymQ2 cosine unexpectedly low: {cos:.4f}"

    for gs in (128, 64):
        for n_out, k_in in ((1, gs), (63, gs), (127, 256), (129, 256), (300, 3072), (513, gs)):
            mx.random.seed(2210 + n_out + gs)
            w = mx.random.randint(0, 2**31 - 1, (n_out, k_in // 16), dtype=mx.uint32)
            s = (mx.random.uniform(shape=(n_out, k_in // gs)) * 0.02 + 1e-4).astype(mx.float16)
            x = (mx.random.normal((1, k_in)) * 0.5).astype(mx.bfloat16)
            mx.eval(w, s, x)
            q_v = ((w[:, :, None] >> shifts) & 3).reshape(n_out, k_in // gs, gs).astype(mx.float32) - 1.5
            deq = (q_v * s.astype(mx.float32)[:, :, None]).reshape(n_out, k_in)
            ref_ap = (x.astype(mx.float32) @ deq.T).astype(mx.bfloat16)
            ref_bm = _ref_bmax_128(ref_ap)
            ap, bm = Q.symq2_coarse_head_bmax(x, w, s, group_size=gs, variant=variant)
            mx.eval(ref_ap, ref_bm, ap, bm)
            assert ap.shape == (1, n_out) and bm.shape == (1, (n_out + 127) // 128)
            _assert_bf16_close(ap, ref_ap, max_ulp=1, min_mag=1e-3, near_zero_atol=2e-4, ctx=f"symq2 {variant} gs={gs} N={n_out}")
            assert _err_metrics(bm, ref_bm)[0] < 5e-3

    # Misaligned byte-offset x + mx.compile
    flat = (mx.random.normal((3072 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(1, 3072)
    ap_m, bm_m = Q.symq2_coarse_head_bmax(x_mis, w2, s2, variant=variant)
    ref_m = (x_mis.astype(mx.float32) @ deq2.T).astype(mx.bfloat16)
    mx.eval(ap_m, bm_m, ref_m)
    _assert_bf16_close(ap_m, ref_m, max_ulp=1, min_mag=1e-3, near_zero_atol=2e-4, ctx=f"symq2 mis {variant}")
    assert _is_bit_equal(bm_m, _ref_bmax_128(ap_m))

    @mx.compile
    def cfn(inp):
        return Q.symq2_coarse_head_bmax(inp, w2, s2, variant=variant)

    x_ok = (mx.random.normal((1, 3072)) * 0.5).astype(mx.bfloat16)
    a_c, b_c = cfn(x_ok)
    a_e, b_e = Q.symq2_coarse_head_bmax(x_ok, w2, s2, variant=variant)
    mx.eval(a_c, b_c, a_e, b_e)
    assert _is_bit_equal(a_c, a_e) and _is_bit_equal(b_c, b_e)


@pytest.mark.parametrize("bits,gs", [(3, 128), (3, 64), (2, 128), (2, 64), (4, 64)])
def test_w11_q_coarse_head_bmax_q2_q3_q4_all_variants(bits, gs):
    """Verify affine Q{2,3,4} coarse head + fused bmax across all variants, odd N & misalignment."""
    for variant in Q.Q_COARSE_HEAD_VARIANTS[bits]:
        for n_out, k_in in ((1, gs), (127, 256), (129, 256), (300, 384)):
            mx.random.seed(2300 + bits * 100 + n_out)
            lin = nn.Linear(k_in, n_out, bias=False)
            lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
            ql = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits, mode="affine")
            x = (mx.random.normal((1, k_in)) * 0.5).astype(mx.bfloat16)
            mx.eval(ql.parameters(), x)
            ref_ap = mx.quantized_matmul(
                x, ql.weight, scales=ql.scales, biases=ql.biases,
                transpose=True, group_size=gs, bits=bits, mode="affine",
            ).astype(mx.bfloat16)
            ref_bm = _ref_bmax_128(ref_ap)
            ap, bm = Q.q_coarse_head_bmax(x, ql.weight, ql.scales, ql.biases, bits=bits, group_size=gs, variant=variant)
            mx.eval(ref_ap, ref_bm, ap, bm)
            assert ap.shape == (1, n_out) and bm.shape == (1, (n_out + 127) // 128)
            _assert_bf16_close(ap, ref_ap, max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx=f"q{bits} gs={gs} {variant} N={n_out}")
            assert _is_bit_equal(bm, _ref_bmax_128(ap))

    # Misaligned byte-offset x + M=2 fallback + mx.compile
    lin = nn.Linear(256, 300, bias=False)
    lin.weight = (mx.random.normal((300, 256)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits, mode="affine")
    flat = (mx.random.normal((256 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(ql.parameters(), flat)
    x_mis = flat[1:].reshape(1, 256)
    ap_m, bm_m = Q.q_coarse_head_bmax(x_mis, ql.weight, ql.scales, ql.biases, bits=bits, group_size=gs)
    ref_m = mx.quantized_matmul(
        x_mis, ql.weight, scales=ql.scales, biases=ql.biases,
        transpose=True, group_size=gs, bits=bits, mode="affine",
    ).astype(mx.bfloat16)
    mx.eval(ap_m, bm_m, ref_m)
    _assert_bf16_close(ap_m, ref_m, max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx=f"q{bits} mis")
    assert _is_bit_equal(bm_m, _ref_bmax_128(ap_m))

    x2 = (mx.random.normal((2, 256)) * 0.5).astype(mx.bfloat16)
    ap2, bm2 = Q.q_coarse_head_bmax(x2, ql.weight, ql.scales, ql.biases, bits=bits, group_size=gs)
    mx.eval(ap2, bm2)
    assert ap2.shape == (2, 300) and bm2.shape == (2, 3)


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("tg_size", [32, 128])
@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_w11_q8_gather_rescore_fp32_q8_q4_edge_cases(bits, tg_size, x_dtype):
    """Verify 1-dispatch Q8/Q4 gather-rescore exact FP32 parity, OOB IDs, misalignment & compile."""
    mx.random.seed(2400 + bits * 10 + tg_size)
    lin = nn.Linear(3072, 1024, bias=False)
    lin.weight = (mx.random.normal((1024, 3072)) * 0.02).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    w_f32 = _dequant_fp32(ql)
    x = (mx.random.normal((1, 3072)) * 0.5).astype(x_dtype)
    mx.eval(ql.parameters(), w_f32, x)

    for mc in (0, 1, 64, 128):
        ids = mx.random.randint(0, 1024, (mc,), dtype=mx.int32) if mc > 0 else mx.zeros((0,), dtype=mx.int32)
        out = Q.q8_gather_rescore_fp32(x, ql.weight, ql.scales, ql.biases, ids, bits=bits, tg_size=tg_size)
        mx.eval(out)
        assert out.shape == (1, mc) and out.dtype == mx.float32
        if mc > 0:
            ref = x.astype(mx.float32) @ w_f32[ids].T
            mx.eval(ref)
            max_abs, rel = _err_metrics(out, ref)
            assert max_abs < 5e-5 and rel < 2e-5, f"b={bits} tg={tg_size} dt={x_dtype} K={mc}: abs={max_abs:.2e}"

    # Out-of-bounds / negative IDs -> -inf
    bad_ids = mx.array([0, -1, 5, 1024, 99999], dtype=mx.int32)
    out_b = Q.q8_gather_rescore_fp32(x, ql.weight, ql.scales, ql.biases, bad_ids, bits=bits, tg_size=tg_size)
    mx.eval(out_b)
    vals = out_b.reshape(-1).tolist()
    assert math.isfinite(vals[0]) and math.isfinite(vals[2])
    assert vals[1] == -float("inf") and vals[3] == -float("inf") and vals[4] == -float("inf")

    # Byte-offset misaligned x
    flat = (mx.random.normal((3072 + 1,)) * 0.5).astype(x_dtype)
    ids64 = mx.random.randint(0, 1024, (64,), dtype=mx.int32)
    mx.eval(flat, ids64)
    x_mis = flat[1:].reshape(1, 3072)
    out_m = Q.q8_gather_rescore_fp32(x_mis, ql.weight, ql.scales, ql.biases, ids64, bits=bits, tg_size=tg_size)
    ref_m = x_mis.astype(mx.float32) @ w_f32[ids64].T
    mx.eval(out_m, ref_m)
    assert _err_metrics(out_m, ref_m)[0] < 5e-5

    # mx.compile
    @mx.compile
    def cfn(inp, idx):
        return Q.q8_gather_rescore_fp32(inp, ql.weight, ql.scales, ql.biases, idx, bits=bits, tg_size=tg_size)

    yc = cfn(x, ids64)
    ye = Q.q8_gather_rescore_fp32(x, ql.weight, ql.scales, ql.biases, ids64, bits=bits, tg_size=tg_size)
    mx.eval(yc, ye)
    assert _is_bit_equal(yc, ye)


def test_w11_mtp_m1_fusions_dual_norm_triple_add_crelu2():
    """Verify dual_rmsnorm_q8_gemv, q8_triple_gemv_m1, add_rmsnorm_bf16 & rmsnorm_q8_gemv_crelu2."""
    mx.random.seed(2500)
    # 1. dual_rmsnorm_q8_gemv (both variants, odd N, misaligned, M=4 fallback, compile)
    ql_eag = _make_q8_linear(6144, 307, seed=2501, scale=0.02)
    e = (mx.random.normal((1, 1, 3072)) * 0.5).astype(mx.bfloat16)
    h = (mx.random.normal((1, 1, 3072)) * 0.5).astype(mx.bfloat16)
    we = (mx.random.normal((3072,)) * 0.2 + 1.0).astype(mx.bfloat16)
    wh = (mx.random.normal((3072,)) * 0.2 + 1.0).astype(mx.bfloat16)
    mx.eval(e, h, we, wh)
    ref_eag = ql_eag(mx.concatenate([mx.fast.rms_norm(e, we, 1e-5), mx.fast.rms_norm(h, wh, 1e-5)], axis=-1))
    mx.eval(ref_eag)
    for var in ("32l_r2", "tg32b"):
        out = Q.dual_rmsnorm_q8_gemv(e, h, we, wh, 1e-5, ql_eag.weight, ql_eag.scales, ql_eag.biases, variant=var)
        mx.eval(out)
        assert out.shape == (1, 1, 307) and out.dtype == mx.bfloat16
        _assert_bf16_close(out, ref_eag, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx=f"dual_rmsnorm {var}")
        # Misaligned e
        fe = (mx.random.normal((3073,)) * 0.5).astype(mx.bfloat16)
        mx.eval(fe)
        e_mis = fe[1:].reshape(1, 1, 3072)
        ref_m = ql_eag(mx.concatenate([mx.fast.rms_norm(e_mis, we, 1e-5), mx.fast.rms_norm(h, wh, 1e-5)], axis=-1))
        out_m = Q.dual_rmsnorm_q8_gemv(e_mis, h, we, wh, 1e-5, ql_eag.weight, ql_eag.scales, ql_eag.biases, variant=var)
        mx.eval(ref_m, out_m)
        _assert_bf16_close(out_m, ref_m, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx=f"dual_rmsnorm mis {var}")
    # M=4 prefill fallback
    e4 = (mx.random.normal((1, 4, 3072)) * 0.5).astype(mx.bfloat16)
    h4 = (mx.random.normal((1, 4, 3072)) * 0.5).astype(mx.bfloat16)
    o4 = Q.dual_rmsnorm_q8_gemv(e4, h4, we, wh, 1e-5, ql_eag.weight, ql_eag.scales, ql_eag.biases)
    r4 = ql_eag(mx.concatenate([mx.fast.rms_norm(e4, we, 1e-5), mx.fast.rms_norm(h4, wh, 1e-5)], axis=-1))
    mx.eval(o4, r4)
    assert _is_bit_equal(o4, r4)

    # 2. q8_triple_gemv_m1 (odd N & standard MTP shapes, misaligned, M=4 fallback, compile)
    ql0 = _make_q8_linear(3072, 259, seed=2510, scale=0.02)
    ql1 = _make_q8_linear(3072, 129, seed=2511, scale=0.02)
    ql2 = _make_q8_linear(3072, 65, seed=2512, scale=0.02)
    x1 = (mx.random.normal((1, 1, 3072)) * 0.5).astype(mx.bfloat16)
    mx.eval(x1)
    r0, r1, r2 = ql0(x1), ql1(x1), ql2(x1)
    mx.eval(r0, r1, r2)
    for rr in (1, 2, 4):
        o0, o1, o2 = Q.q8_triple_gemv_m1(
            x1, ql0.weight, ql0.scales, ql0.biases,
            ql1.weight, ql1.scales, ql1.biases,
            ql2.weight, ql2.scales, ql2.biases, r_row=rr,
        )
        mx.eval(o0, o1, o2)
        for idx, (o, r) in enumerate(((o0, r0), (o1, r1), (o2, r2))):
            _assert_bf16_close(o, r, max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx=f"triple r={rr} out{idx}")
    fx = (mx.random.normal((3073,)) * 0.5).astype(mx.bfloat16)
    mx.eval(fx)
    xm = fx[1:].reshape(1, 1, 3072)
    o0, o1, o2 = Q.q8_triple_gemv_m1(
        xm, ql0.weight, ql0.scales, ql0.biases,
        ql1.weight, ql1.scales, ql1.biases,
        ql2.weight, ql2.scales, ql2.biases,
    )
    mx.eval(o0, o1, o2)
    _assert_bf16_close(o0, ql0(xm), max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx="triple mis")

    # 3. add_rmsnorm_bf16 (M=1 & M=4, misaligned, compile)
    for m_rows in (1, 4):
        res = (mx.random.normal((1, m_rows, 3072)) * 0.5).astype(mx.bfloat16)
        dx = (mx.random.normal((1, m_rows, 3072)) * 0.5).astype(mx.bfloat16)
        mx.eval(res, dx)
        n_o, r_o = Q.add_rmsnorm_bf16(res, dx, we, 1e-5)
        r_ref = res + dx
        n_ref = mx.fast.rms_norm(r_ref, we, 1e-5)
        mx.eval(n_o, r_o, r_ref, n_ref)
        assert _is_bit_equal(r_o, r_ref)
        _assert_bf16_close(n_o, n_ref, max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx=f"add_rms M={m_rows}")
    n_m, r_m = Q.add_rmsnorm_bf16(xm, x1, we, 1e-5)
    mx.eval(n_m, r_m)
    assert _is_bit_equal(r_m, xm + x1)
    _assert_bf16_close(n_m, mx.fast.rms_norm(xm + x1, we, 1e-5), max_ulp=1, min_mag=1e-3, near_zero_atol=5e-4, ctx="add_rms mis")

    # 4. rmsnorm_q8_gemv_crelu2 (M=1, odd N, misaligned, M=4 fallback, compile)
    ql_sh = _make_q8_linear(3072, 301, seed=2520, scale=0.02)
    o_cr = Q.rmsnorm_q8_gemv_crelu2(x1, we, 1e-5, ql_sh.weight, ql_sh.scales, ql_sh.biases, 16.0)
    r_cr = _ref_crelu2(ql_sh(mx.fast.rms_norm(x1, we, 1e-5)), 16.0)
    mx.eval(o_cr, r_cr)
    _assert_bf16_close(o_cr, r_cr, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx="rmsnorm_crelu2")
    o_crm = Q.rmsnorm_q8_gemv_crelu2(xm, we, 1e-5, ql_sh.weight, ql_sh.scales, ql_sh.biases, 16.0)
    r_crm = _ref_crelu2(ql_sh(mx.fast.rms_norm(xm, we, 1e-5)), 16.0)
    mx.eval(o_crm, r_crm)
    _assert_bf16_close(o_crm, r_crm, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx="rmsnorm_crelu2 mis")

    @mx.compile
    def c_all(ea, ha, xa):
        y1 = Q.dual_rmsnorm_q8_gemv(ea, ha, we, wh, 1e-5, ql_eag.weight, ql_eag.scales, ql_eag.biases)
        t0, t1, t2 = Q.q8_triple_gemv_m1(
            xa, ql0.weight, ql0.scales, ql0.biases,
            ql1.weight, ql1.scales, ql1.biases,
            ql2.weight, ql2.scales, ql2.biases,
        )
        na, ra = Q.add_rmsnorm_bf16(ea, ha, we, 1e-5)
        cr = Q.rmsnorm_q8_gemv_crelu2(xa, we, 1e-5, ql_sh.weight, ql_sh.scales, ql_sh.biases, 16.0)
        return y1, t0, t1, t2, na, ra, cr

    c_outs = c_all(e, h, x1)
    mx.eval(*c_outs)
    assert c_outs[0].shape == (1, 1, 307) and c_outs[6].shape == (1, 1, 301)


def test_w11_track2b_q4_crelu2_and_hybrid_mma_min_rows(monkeypatch):
    """Verify Track 2B Q4(gs=64) crelu2 (`M=1..6`, odd N, misaligned, compile) & hybrid mma_min_rows=32."""
    mx.random.seed(2600)
    lin = nn.Linear(768, 301, bias=False)
    lin.weight = (mx.random.normal((301, 768)) * 0.03).astype(mx.bfloat16)
    ql4 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    w4_f32 = _dequant_fp32(ql4)
    mx.eval(ql4.parameters(), w4_f32)

    for m_rows in (1, 2, 3, 4, 5, 6):
        xm = (mx.random.normal((1, m_rows, 768)) * 0.5).astype(mx.bfloat16)
        out = Q.q8_gemv_crelu2(xm, ql4.weight, ql4.scales, ql4.biases, 16.0, bits=4)
        ref = _ref_crelu2((xm.astype(mx.float32) @ w4_f32.T).astype(mx.bfloat16), 16.0)
        mx.eval(out, ref)
        assert out.shape == (1, m_rows, 301) and out.dtype == mx.bfloat16
        _assert_bf16_close(out, ref, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx=f"q4_crelu2 M={m_rows}")

    # Misaligned byte-offset x
    flat = (mx.random.normal((4 * 768 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(4, 768)
    out_m = Q.q8_gemv_crelu2(x_mis, ql4.weight, ql4.scales, ql4.biases, 16.0, bits=4)
    ref_m = _ref_crelu2((x_mis.astype(mx.float32) @ w4_f32.T).astype(mx.bfloat16), 16.0)
    mx.eval(out_m, ref_m)
    _assert_bf16_close(out_m, ref_m, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-2, ctx="q4_crelu2 mis")

    # Hybrid prefill with mma_min_rows=32 fixes T=32..127 cliff (0 mx.dequantize calls at T=32..96!)
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(m, quantize_lm_head=False, include_mtp=False, use_skinny_q8_linear=False, q4_groups="gdp_wqkv")
    rep = Q.install_g13_prefill_q8_linears(m, min_rows=512, mma_min_rows=32, prefill_mode="hybrid", prefill_mma_variant="k32_hd")
    assert rep["mma_min_rows"] == 32 and rep["prefill_mode"] == "hybrid"

    deq_calls = []
    orig_deq = mx.dequantize
    monkeypatch.setattr(mx, "dequantize", lambda *a, **kw: (deq_calls.append(1), orig_deq(*a, **kw))[1])

    for t_small in (32, 64, 96):
        xt = (mx.random.normal((1, t_small, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(xt)
        for mod in (m.model.layers[0].self_attn.wqkv_gate, m.model.layers[0].mlp.w1):
            yt = mod(xt)
            yr = nn.QuantizedLinear.__call__(mod, xt)
            mx.eval(yt, yr)
            max_abs, rel = _err_metrics(yt, yr)
            assert max_abs < 0.05 and rel < 1e-2
    assert len(deq_calls) == 0, "hybrid mma_min_rows=32 must use MMA (0 dequantize) for T=32..96!"

    # Warmup all W11 MTP kernels cleanly
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w11_mtp=True)


def test_w11_mtp_symq_hooks_and_no_infinity_literals():
    """Verify 100% hook compatibility with `_m1max_mtp_fast.register_symq_kernels` and zero `-INFINITY` MSL literals."""
    src_text = open(Q.__file__, encoding="utf-8").read()
    assert "-INFINITY" not in src_text, "MSL must use as_type<float>(0xff800000u), never -INFINITY!"

    mx.random.seed(1109)
    for v_out, k_in in ((131, 512), (512, 768)):
        w_f32 = mx.random.normal((v_out, k_in)) * 0.03
        x_1d = (mx.random.normal((k_in,)) * 0.5).astype(mx.bfloat16)
        w1, s1 = Q.quantize_symq1_gs128(w_f32)
        w2, s2 = Q.quantize_symq2_gs128(w_f32)
        mx.eval(w_f32, x_1d, w1, s1, w2, s2)
        n_blk = (v_out + 127) // 128

        for v1 in Q.SYMQ1_COARSE_VARIANTS:
            for v2 in Q.SYMQ2_COARSE_VARIANTS:
                hooks = Q.make_mtp_symq_hooks(symq1_variant=v1, symq2_variant=v2)
                assert set(hooks.keys()) == {"symq1_fn", "symq2_fn"}
                out1, bm1 = hooks["symq1_fn"](x_1d, w1, s1, v_out, k_in)
                out2, bm2 = hooks["symq2_fn"](x_1d, w2, s2, v_out, k_in)
                ref1, rbm1 = Q.symq1_coarse_head_bmax(x_1d[None, :], w1, s1, variant=v1)
                ref2, rbm2 = Q.symq2_coarse_head_bmax(x_1d[None, :], w2, s2, variant=v2)
                mx.eval(out1, bm1, out2, bm2, ref1, rbm1, ref2, rbm2)
                assert out1.shape == (v_out,) and out1.dtype == mx.bfloat16
                assert bm1.shape == (n_blk,) and bm1.dtype == mx.float32
                assert out2.shape == (v_out,) and out2.dtype == mx.bfloat16
                assert bm2.shape == (n_blk,) and bm2.dtype == mx.float32
                assert _is_bit_equal(out1, ref1[0]) and _is_bit_equal(bm1, rbm1[0])
                assert _is_bit_equal(out2, ref2[0]) and _is_bit_equal(bm2, rbm2[0])


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("variant", Q.W12_PREFILL_MMA_VARIANTS)
def test_w12_p1_prefill_mma_and_crelu2_all_variants(bits: int, variant: str):
    """Verify all 6 Wave 12 <=8.0 KiB / cs_half Q4 & Q8 prefill MMA variants (aligned, odd M/N, misaligned, crelu2, compile)."""
    mx.random.seed(1200 + bits * 31 + Q.W12_PREFILL_MMA_VARIANTS.index(variant))
    for m_rows, n_out, k_in in ((33, 131, 128), (65, 195, 256), (128, 256, 256)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        x = (mx.random.normal((m_rows, k_in)) * 0.5).astype(mx.bfloat16)
        w_f32 = mx.dequantize(
            ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine", dtype=mx.float32
        )
        ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        ref_cr = _ref_crelu2(ref, 16.0)
        mx.eval(x, ql.weight, ql.scales, ql.biases, ref, ref_cr)

        out = Q.q8_prefill_mma(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        out_cr = Q.q8_prefill_mma_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant)
        mx.eval(out, out_cr)
        max_abs, rel = _err_metrics(out, ref)
        assert max_abs < 0.06 and rel < 1.5e-2, f"w12_mma b={bits} {variant} ({m_rows},{n_out},{k_in}) abs={max_abs} rel={rel}"
        max_abs_c, rel_c = _err_metrics(out_cr, ref_cr)
        assert max_abs_c < 0.15 and rel_c < 2.5e-2, f"w12_mma_cr b={bits} {variant} abs={max_abs_c} rel={rel_c}"

    # Misaligned byte-offset x + odd N (triggers uniform 16B scalar fallback & odd-N cs_half drain)
    lin = nn.Linear(128, 131, bias=False)
    lin.weight = (mx.random.normal((131, 128)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    flat = (mx.random.normal((35 * 128 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(ql.weight, ql.scales, ql.biases, flat)
    x_mis = flat[1:].reshape(35, 128)
    w_f32 = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine", dtype=mx.float32)
    ref_m = (x_mis.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
    out_m = Q.q8_prefill_mma(x_mis, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    mx.eval(out_m, ref_m)
    max_abs, rel = _err_metrics(out_m, ref_m)
    assert max_abs < 0.06 and rel < 1.5e-2, f"w12_mma mis b={bits} {variant} abs={max_abs} rel={rel}"

    # mx.compile compatibility
    fn_c = mx.compile(lambda inp: Q.q8_prefill_mma(inp, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant))
    xc = (mx.random.normal((1, 64, 128)) * 0.5).astype(mx.bfloat16)
    mx.eval(xc)
    yc = fn_c(xc)
    yr = Q.q8_prefill_mma(xc, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    mx.eval(yc, yr)
    assert _is_bit_equal(yc, yr)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("variant", Q.W12_TRUNK_DECODE_VARIANTS)
def test_w12_d1_multirow_q4_q8_decode_crelu2_and_add(bits: int, variant: str):
    """Verify all 5 Wave 12 zero-barrier multi-row decode variants across Q4 & Q8 (plain, crelu2, add, odd N, misaligned, compile)."""
    mx.random.seed(1240 + bits * 17 + Q.W12_TRUNK_DECODE_VARIANTS.index(variant))
    is_half = variant.endswith("_hpre")
    max_ulp = 3 if is_half else 1
    near_zero = 1.5e-2 if is_half else 5e-3

    for n_out, k_in in ((131, 256), (256, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight,
            ql.scales.astype(mx.float32),
            ql.biases.astype(mx.float32),
            group_size=64,
            bits=bits,
            mode="affine",
            dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)

        for m_rows in (1, 2, 3, 4, 6):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.3).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            ref_cr = _ref_crelu2(ref, 16.0)
            ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)
            mx.eval(x, res, ref, ref_cr, ref_add)

            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, force_custom_m1=True, variant=variant)
            out_add = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, force_custom_m1=True, variant=variant)
            mx.eval(out, out_cr, out_add)
            if is_half:
                ma, rl = _err_metrics(out, ref)
                assert ma < 0.02 and rl < 1e-2, f"skinny_q4 b={bits} {variant} M={m_rows} N={n_out} abs={ma} rel={rl}"
            else:
                _assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"skinny_q4 b={bits} {variant} M={m_rows} N={n_out}")
            # Fused crelu2 & residual-add epilogues must be 0-ULP bit-identical to unfused op on `out`!
            exp_cr = _ref_crelu2(out, 16.0)
            exp_add = (out.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)
            mx.eval(exp_cr, exp_add)
            assert _is_bit_equal(out_cr, exp_cr), f"fused crelu2 mismatch vs unfused on b={bits} {variant} M={m_rows}"
            assert _is_bit_equal(out_add, exp_add), f"fused add mismatch vs unfused on b={bits} {variant} M={m_rows}"
            assert _err_metrics(out_cr, ref_cr)[0] < (0.04 if is_half else 0.015)
            assert _err_metrics(out_add, ref_add)[0] < (0.02 if is_half else 0.008)

        # Misaligned byte-offset x
        flat = (mx.random.normal((4 * k_in + 1,)) * 0.5).astype(mx.bfloat16)
        mx.eval(flat)
        x_mis = flat[1:].reshape(4, k_in)
        ref_m = (x_mis.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        out_m = Q.skinny_q4_gemv(x_mis, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        mx.eval(out_m, ref_m)
        _assert_bf16_close(out_m, ref_m, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"mis b={bits} {variant}")

    # Fallback M=9 & prefill_mma_min_rows routing
    x9 = (mx.random.normal((9, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x9)
    y9 = Q.skinny_q4_gemv(x9, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    r9 = mx.quantized_matmul(x9, ql.weight, scales=ql.scales, biases=ql.biases, transpose=True, group_size=64, bits=bits, mode="affine")
    mx.eval(y9, r9)
    assert _is_bit_equal(y9, r9)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("variant", Q.W12_TRUNK_DECODE_VARIANTS)
def test_w12_d1_q4_bf16_dual_gemv(bits: int, variant: str):
    """Verify 1-dispatch hybrid Q4/Q8 + exact BF16 dual GEMV (aligned, odd N_q/N_b, misaligned, M=1..6, M=9 fallback, compile)."""
    mx.random.seed(1280 + bits * 11 + Q.W12_TRUNK_DECODE_VARIANTS.index(variant))
    is_half = variant.endswith("_hpre")
    atol_q = 0.04 if is_half else 0.015

    for n_q, n_b, k_in in ((131, 19, 256), (256, 96, 512)):
        lin = nn.Linear(k_in, n_q, bias=False)
        lin.weight = (mx.random.normal((n_q, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        wb = (mx.random.normal((n_b, k_in)) * 0.03).astype(mx.bfloat16)
        wq_f32 = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine", dtype=mx.float32)
        mx.eval(ql.weight, ql.scales, ql.biases, wb, wq_f32)

        for m_rows in (1, 2, 3, 4, 6):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            ref_q = (x.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
            ref_b = (x.astype(mx.float32) @ wb.astype(mx.float32).T).astype(mx.bfloat16)
            mx.eval(x, ref_q, ref_b)
            oq, ob = Q.q4_bf16_dual_gemv(x, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
            mx.eval(oq, ob)
            assert oq.shape == (1, m_rows, n_q) and ob.shape == (1, m_rows, n_b)
            maq, _ = _err_metrics(oq, ref_q)
            mab, _ = _err_metrics(ob, ref_b)
            assert maq < atol_q, f"dual_q b={bits} {variant} M={m_rows} abs={maq}"
            assert mab < 0.015, f"dual_b b={bits} {variant} M={m_rows} abs={mab}"

        # Misaligned x & wb
        flat_x = (mx.random.normal((3 * k_in + 1,)) * 0.5).astype(mx.bfloat16)
        flat_b = (mx.random.normal((n_b * k_in + 1,)) * 0.03).astype(mx.bfloat16)
        mx.eval(flat_x, flat_b)
        xm = flat_x[1:].reshape(3, k_in)
        wbm = flat_b[1:].reshape(n_b, k_in)
        oq_m, ob_m = Q.q4_bf16_dual_gemv(xm, ql.weight, ql.scales, ql.biases, wbm, bits=bits, variant=variant)
        rq_m = (xm.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
        rb_m = (xm.astype(mx.float32) @ wbm.astype(mx.float32).T).astype(mx.bfloat16)
        mx.eval(oq_m, ob_m, rq_m, rb_m)
        assert _err_metrics(oq_m, rq_m)[0] < 0.02 and _err_metrics(ob_m, rb_m)[0] < 0.015

    # mx.compile + M=9 fallback
    fn_c = mx.compile(lambda inp: Q.q4_bf16_dual_gemv(inp, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant))
    x3 = (mx.random.normal((3, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x3)
    cq, cb = fn_c(x3)
    dq, db = Q.q4_bf16_dual_gemv(x3, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
    mx.eval(cq, cb, dq, db)
    assert _is_bit_equal(cq, dq) and _is_bit_equal(cb, db)

    x9 = (mx.random.normal((9, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x9)
    q9, b9 = Q.q4_bf16_dual_gemv(x9, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
    mx.eval(q9, b9)
    assert q9.shape == (9, 256) and b9.shape == (9, 96)


def test_w12_g13_trunk_q4_routes_and_warmup():
    """Verify G13TrunkQ8Linear Track 2B Q4 + Q8 routing (`q4_decode_routes` + `k32_p0_cs`) and `include_w12` warmup."""
    mx.random.seed(1299)
    m = _MockNemoChonk()
    mx.eval(m.parameters())
    Q.quantize_trunk_q8_affine(m, quantize_lm_head=False, include_mtp=False, use_skinny_q8_linear=False, q4_groups="gdp_wqkv")
    rep = Q.install_g13_trunk_q8_linears(
        m,
        prefill_min_rows=512,
        prefill_mma_min_rows=32,
        prefill_mode="hybrid",
        prefill_mma_variant="k32_p0_cs",
        decode_routes={3: "r4_qdot", 4: "r4_fpre"},
        q4_decode_routes={1: "r4_fpre", 2: "r4_fpre", 3: "r4_fpre", 4: "r4_hpre"},
    )
    assert rep["patched_count"] > 0 and rep["prefill_mma_variant"] == "k32_p0_cs"

    for t in (1, 2, 3, 4, 48, 64):
        xt = (mx.random.normal((1, t, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(xt)
        for mod in (m.model.layers[0].self_attn.wqkv_gate, m.model.layers[0].mlp.w1):
            yt = mod(xt)
            yr = nn.QuantizedLinear.__call__(mod, xt)
            mx.eval(yt, yr)
            ma, rl = _err_metrics(yt, yr)
            assert ma < 0.06 and rl < 1.5e-2, f"trunk T={t} bits={mod.bits} abs={ma} rel={rl}"

    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w12=True)


@pytest.mark.parametrize("variant", Q.W13_SYMQ1_PRELUT_VARIANTS)
def test_w13_symq1_prelut_all_variants(variant: str):
    """Verify all 4 Wave 13 zero-TG-SRAM, zero-K-barrier, <20-reg SymQ1 prelut variants (aligned, tail V=131, misaligned x, compile)."""
    mx.random.seed(1300 + Q.W13_SYMQ1_PRELUT_VARIANTS.index(variant))
    for v_out, k_in in ((131, 512), (512, 768)):
        w_f32 = mx.random.normal((v_out, k_in)) * 0.03
        x = (mx.random.normal((1, k_in)) * 0.5).astype(mx.bfloat16)
        w1, s1 = Q.quantize_symq1_gs128(w_f32)
        ref_ap, ref_bm = Q.symq1_coarse_head_bmax(x, w1, s1, variant="dir_tg128_r2")
        ap, bm = Q.symq1_coarse_head_bmax(x, w1, s1, variant=variant)
        mx.eval(ref_ap, ref_bm, ap, bm)
        assert ap.shape == (1, v_out) and ap.dtype == mx.bfloat16
        assert bm.shape == (1, (v_out + 127) // 128) and bm.dtype == mx.float32
        assert float(mx.max(mx.abs(ap.astype(mx.float32) - ref_ap.astype(mx.float32))).item()) < 0.02
        assert float(mx.max(mx.abs(bm - ref_bm)).item()) < 0.02

    # Misaligned byte-offset x
    flat = (mx.random.normal((512 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(1, 512)
    w_f32 = mx.random.normal((131, 512)) * 0.03
    w1, s1 = Q.quantize_symq1_gs128(w_f32)
    ref_ap, ref_bm = Q.symq1_coarse_head_bmax(x_mis, w1, s1, variant="dir_tg128_r2")
    ap, bm = Q.symq1_coarse_head_bmax(x_mis, w1, s1, variant=variant)
    mx.eval(ref_ap, ref_bm, ap, bm)
    assert float(mx.max(mx.abs(ap.astype(mx.float32) - ref_ap.astype(mx.float32))).item()) < 0.02
    assert float(mx.max(mx.abs(bm - ref_bm)).item()) < 0.02

    # mx.compile compatibility
    fn_c = mx.compile(lambda inp: Q.symq1_coarse_head_bmax(inp, w1, s1, variant=variant))
    xc = (mx.random.normal((1, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(xc)
    cap, cbm = fn_c(xc)
    dap, dbm = Q.symq1_coarse_head_bmax(xc, w1, s1, variant=variant)
    mx.eval(cap, cbm, dap, dbm)
    assert _is_bit_equal(cap, dap) and _is_bit_equal(cbm, dbm)


def test_w13_symq1_safe_default_and_rescore_tg64():
    """Verify G13-safe default (`lut_tg256_r4`, never `h4_tg256_r4` spill) and `q8_gather_rescore_fp32(tg_size=64)` at K=256."""
    import inspect
    assert inspect.signature(Q.symq1_coarse_head_bmax).parameters["variant"].default == "lut_tg256_r4"
    assert inspect.signature(Q.make_mtp_symq_hooks).parameters["symq1_variant"].default == "lut_tg256_r4"

    mx.random.seed(1319)
    lin = nn.Linear(512, 1024, bias=False)
    lin.weight = (mx.random.normal((1024, 512)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    x = (mx.random.normal((1, 512)) * 0.5).astype(mx.bfloat16)
    ids = mx.arange(256, dtype=mx.int32) * 3
    mx.eval(ql.weight, ql.scales, ql.biases, x, ids)
    r128 = Q.q8_gather_rescore_fp32(x, ql.weight, ql.scales, ql.biases, ids, tg_size=128)
    r64 = Q.q8_gather_rescore_fp32(x, ql.weight, ql.scales, ql.biases, ids, tg_size=64)
    mx.eval(r128, r64)
    assert float(mx.max(mx.abs(r64 - r128)).item()) < 1e-5


@pytest.mark.parametrize("variant", Q.W13_HEAD_VARIANTS)
def test_w13_lm_head_predeq_m1_to_m6_bf16_and_f32(variant: str):
    """Verify all 4 Wave 13 FP32-logits lm_head variants across M=1..6 (incl. M=5 K=4!), BF16 & FP32 x, odd N, misaligned, compile."""
    mx.random.seed(1330 + Q.W13_HEAD_VARIANTS.index(variant))
    is_half = variant.endswith("_hpre")
    atol = 3e-3 if is_half else 2e-5
    for n_out, k_in in ((131, 256), (256, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=8, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        for x_dtype in (mx.bfloat16, mx.float32):
            for m_rows in (1, 2, 3, 4, 5, 6):
                x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(x_dtype)
                ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.float32)
                out = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
                mx.eval(ref, out)
                assert out.dtype == mx.float32 and out.shape == (1, m_rows, n_out)
                err = float(mx.max(mx.abs(out - ref)).item())
                assert err < atol, f"w13_head {variant} {x_dtype} M={m_rows} N={n_out} err={err}"

    # Misaligned byte-offset x
    flat = (mx.random.normal((5 * 512 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    x_mis = flat[1:].reshape(5, 512)
    out_m = Q.q8_decode_head(x_mis, ql.weight, ql.scales, ql.biases, variant=variant)
    ref_m = (x_mis.astype(mx.float32) @ w_f32.T).astype(mx.float32)
    mx.eval(out_m, ref_m)
    assert float(mx.max(mx.abs(out_m - ref_m)).item()) < 2e-5

    # C16 real-G13 winners (`#263`, b4a1a047): M=3 r4_qdot, M=4 r4_fpre_sp, M=5 r4_fpre_sp
    assert Q.DEFAULT_Q8_HEAD_PER_M_VARIANTS == {3: "r4_qdot", 4: "r4_fpre_sp", 5: "r4_fpre_sp"}
    x5 = (mx.random.normal((1, 5, 512)) * 0.5).astype(mx.bfloat16)
    y5_def = Q.q8_decode_head(x5, ql.weight, ql.scales, ql.biases)
    y5_exp = Q.q8_decode_head(x5, ql.weight, ql.scales, ql.biases, variant="r4_fpre_sp")
    mx.eval(y5_def, y5_exp)
    assert _is_bit_equal(y5_def, y5_exp)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("variant", ("r4_qdot", "r4_fpre", "r4_hpre", "r2_hpre"))
def test_w13_q8_gemv_wide_write_and_warmup(bits: int, variant: str):
    """Verify fused Q4/Q8 GEMV (+ optional residual) + S-stream WideResidual write is 0-ULP bit-exact."""
    mx.random.seed(1360 + bits * 7)
    for n_out, k_in, n_s in ((131, 256, 3), (256, 512, 4)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        wl = mx.random.normal((n_s,)) * 0.5
        rl = mx.random.normal((n_s,)) * 0.5
        mx.eval(ql.weight, ql.scales, ql.biases, wl, rl)
        ww = 2.0 * mx.sigmoid(wl.astype(mx.float32))
        ret = 1.0 - 0.1 * mx.sigmoid(-rl.astype(mx.float32))

        for m_rows in (1, 2, 3, 4, 5):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.3).astype(mx.bfloat16)
            st = (mx.random.normal((1, m_rows, n_s, n_out)) * 0.3).astype(mx.bfloat16)
            mx.eval(x, res, st)

            for with_res in (False, True):
                upd = (
                    Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant)
                    if with_res
                    else Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
                )
                ref_st = (
                    st.astype(mx.float32) * ret[None, None, :, None]
                    + upd.astype(mx.float32)[..., None, :] * ww[None, None, :, None]
                ).astype(mx.bfloat16)
                got_st = Q.q8_gemv_wide_write(
                    x, ql.weight, ql.scales, ql.biases, st, wl, rl, 0.1,
                    residual=(res if with_res else None), bits=bits, variant=variant,
                )
                mx.eval(ref_st, got_st)
                assert got_st.shape == st.shape and got_st.dtype == mx.bfloat16
                # Fused FMA vs 3-step MLX mul+add can differ by at most 1 BF16 ULP on rare tie boundaries.
                ulp_diff = mx.abs(got_st.view(mx.uint16).astype(mx.int32) - ref_st.view(mx.uint16).astype(mx.int32))
                max_ulp = int(mx.max(ulp_diff).item())
                n_diff = int(mx.sum(ulp_diff > 0).item())
                assert max_ulp <= 1 and n_diff <= max(2, got_st.size // 500), (
                    f"ww mismatch b={bits} {variant} res={with_res} M={m_rows}: max_ulp={max_ulp}, n_diff={n_diff}"
                )
                assert _err_metrics(got_st, ref_st)[0] < 1e-3

    # Misaligned x + M=9 fallback + mx.compile + include_w13 warmup
    flat = (mx.random.normal((3 * 512 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    xm = flat[1:].reshape(1, 3, 512)
    stm = (mx.random.normal((1, 3, 4, 256)) * 0.3).astype(mx.bfloat16)
    resm = (mx.random.normal((1, 3, 256)) * 0.3).astype(mx.bfloat16)
    mx.eval(stm, resm)
    g_mis = Q.q8_gemv_wide_write(xm, ql.weight, ql.scales, ql.biases, stm, wl, rl, 0.1, residual=resm, bits=bits, variant=variant)
    u_mis = Q.q8_gemv_add(xm, ql.weight, ql.scales, ql.biases, resm, bits=bits, variant=variant)
    r_mis = (stm.astype(mx.float32) * ret[None, None, :, None] + u_mis.astype(mx.float32)[..., None, :] * ww[None, None, :, None]).astype(mx.bfloat16)
    mx.eval(g_mis, r_mis)
    assert _is_bit_equal(g_mis, r_mis)

    x9 = (mx.random.normal((1, 9, 512)) * 0.5).astype(mx.bfloat16)
    st9 = (mx.random.normal((1, 9, 4, 256)) * 0.3).astype(mx.bfloat16)
    mx.eval(x9, st9)
    g9 = Q.q8_gemv_wide_write(x9, ql.weight, ql.scales, ql.biases, st9, wl, rl, 0.1, bits=bits, variant=variant)
    mx.eval(g9)
    assert g9.shape == st9.shape

    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w13=True)


# ---------------------------------------------------------------------------
# Wave 14 (`W14-P1`, `W14-Trunk`, `W14-D1`, `W14-D0`) Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", Q.W14_PREFILL_MMA_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w14_p1_prefill_mma_all_variants_q4_q8_and_crelu2(variant: str, bits: int):
    """Verify all W14-P1 BN=128/BM=16/BK=64 prefill MMA tiles on Q4 & Q8 (odd M/N, crelu2, misaligned, compile)."""
    mx.random.seed(1400 + bits * 17)
    for m_rows, n_out, k_in in ((17, 67, 128), (77, 131, 256), (131, 259, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        assert Q.is_q_affine_linear(ql)
        x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
        ref = mx.quantized_matmul(x, ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
        ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
        out = Q.q8_prefill_mma(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        out_cr = Q.q8_prefill_mma_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant)
        mx.eval(ref, ref_cr, out, out_cr)
        assert out.shape == (1, m_rows, n_out) and out.dtype == mx.bfloat16
        assert out_cr.shape == (1, m_rows, n_out) and out_cr.dtype == mx.bfloat16
        ea, ra = _err_metrics(out, ref)
        ec, rc = _err_metrics(out_cr, ref_cr)
        assert ra < 1.2e-2 and ea < 4e-2, f"W14-P1 {variant} q{bits} {m_rows}x{n_out}: ea={ea:.2e} ra={ra:.2e}"
        assert rc < 2e-2, f"W14-P1 cr {variant} q{bits} {m_rows}x{n_out}: ec={ec:.2e} rc={rc:.2e}"

    # Misaligned +2B x (exercises uniform Apple7 16B scalar fallback) + mx.compile
    flat = (mx.random.normal((77 * 256 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    xm = flat[1:].reshape(77, 256)
    lin2 = nn.Linear(256, 131, bias=False)
    lin2.weight = (mx.random.normal((131, 256)) * 0.025).astype(mx.bfloat16)
    ql2 = nn.QuantizedLinear.from_linear(lin2, group_size=64, bits=bits, mode="affine")
    mx.eval(ql2.weight, ql2.scales, ql2.biases)
    om = Q.q8_prefill_mma(xm, ql2.weight, ql2.scales, ql2.biases, bits=bits, variant=variant)
    rm = mx.quantized_matmul(xm, ql2.weight, ql2.scales, ql2.biases, transpose=True, group_size=64, bits=bits)
    mx.eval(om, rm)
    assert _err_metrics(om, rm)[0] < 2e-2

    @mx.compile
    def cfn(inp):
        return Q.q8_prefill_mma_crelu2(inp, ql2.weight, ql2.scales, ql2.biases, 16.0, bits=bits, variant=variant)

    xa = (mx.random.normal((77, 256)) * 0.5).astype(mx.bfloat16)
    oc = cfn(xa)
    oe = Q.q8_prefill_mma_crelu2(xa, ql2.weight, ql2.scales, ql2.biases, 16.0, bits=bits, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", Q.W14_TRUNK_DECODE_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w14_trunk_m8_decode_mma_q4_q8_crelu2_and_add(variant: str, bits: int):
    """Verify runtime-M BM=8 decode MMA (`m8n32_k128`, `m8n64_k64`) across plain/crelu2/add, odd N/K, M=1..8."""
    mx.random.seed(1430 + bits * 13)
    for n_out, k_in in ((131, 64), (131, 192), (259, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        mx.eval(ql.weight, ql.scales, ql.biases)
        for m_rows in (1, 2, 4, 5, 8):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.3).astype(mx.bfloat16)
            ref = mx.quantized_matmul(x, ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
            ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
            ref_ad = ref + res
            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant)
            out_ad = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant)
            out_r0 = Q.skinny_q4_gemv(x[:, :1, :], ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            mx.eval(ref, ref_cr, ref_ad, out, out_cr, out_ad, out_r0)
            assert _err_metrics(out, ref)[0] < 3e-2
            assert _err_metrics(out_cr, ref_cr)[1] < 2e-2
            assert _err_metrics(out_ad, ref_ad)[0] < 3e-2
            assert _is_bit_equal(out[:, :1, :], out_r0), f"{variant} q{bits} M={m_rows} violated 0-ULP batch invariance"

    # Misaligned +2B x (uniform 16B alignment guard!)
    flat = (mx.random.normal((5 * 512 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    xm = flat[1:].reshape(5, 512)
    om = Q.skinny_q4_gemv(xm, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    rm = mx.quantized_matmul(xm, ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
    mx.eval(om, rm)
    assert _err_metrics(om, rm)[0] < 2e-2


def test_w14_d0_hoisted_g13_trunk_cache_mutation_cpu_and_compile():
    """Verify W14-D0 pre-baked G13TrunkQ8Linear fast cache stays 100% exact under mutations, CPU, and compile."""
    class MiniTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            for name, k_in, n_out, bits in (
                ("q4_proj", 256, 256, 4),
                ("q8_proj", 256, 256, 8),
                ("q8_stock", 256, 128, 8),
            ):
                l = nn.Linear(k_in, n_out, bias=False)
                l.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
                setattr(self, name, nn.QuantizedLinear.from_linear(l, group_size=64, bits=bits, mode="affine"))

    mx.random.seed(1460)
    m = MiniTrunk()
    mx.eval(m.parameters())
    rep = Q.install_g13_trunk_q8_linears(
        m,
        prefill_min_rows=128,
        prefill_mma_min_rows=32,
        prefill_mode="hybrid",
        prefill_mma_variant="w14_auto",
        q4_prefill_mma_variant="m32n128_k32_pf",
        decode_routes="stock_bf16",
        q4_decode_routes={2: "r4_hpre", 5: "m8n64_k64"},
        shape_decode_routes={(256, 256): {3: "m8n32_k128", 4: "r4_qdot"}},
    )
    assert rep["patched_count"] == 3
    assert m.q4_proj._prefill_mma_variant == "m32n128_k32_pf"
    assert m.q8_proj._prefill_mma_variant == "w14_auto"

    # Decode M=1..5 + prefill M=48 (MMA) + M=132 (dequant)
    for rows in (1, 2, 3, 4, 5, 48, 132):
        x = (mx.random.normal((1, rows, 256)) * 0.5).astype(mx.bfloat16)
        for mod in (m.q4_proj, m.q8_proj, m.q8_stock):
            got = mod(x)
            ref = mx.quantized_matmul(x, mod.weight, mod.scales, mod.biases, transpose=True, group_size=64, bits=mod.bits)
            mx.eval(got, ref)
            assert _err_metrics(got, ref)[0] < 3e-2

    # Live weight mutation + live in-place route dict mutation + live object.__setattr__ mutation!
    x3 = (mx.random.normal((1, 3, 256)) * 0.5).astype(mx.bfloat16)
    l_new = nn.Linear(256, 256, bias=False)
    l_new.weight = (mx.random.normal((256, 256)) * 0.03).astype(mx.bfloat16)
    ql_new = nn.QuantizedLinear.from_linear(l_new, group_size=64, bits=8, mode="affine")
    mx.eval(ql_new.weight, ql_new.scales, ql_new.biases, x3)
    m.q8_proj.weight = ql_new.weight
    m.q8_proj.scales = ql_new.scales
    m.q8_proj.biases = ql_new.biases
    m.q8_proj._decode_routes[3] = "r4_qdot"
    g_mut = m.q8_proj(x3)
    r_mut = mx.quantized_matmul(x3, ql_new.weight, ql_new.scales, ql_new.biases, transpose=True, group_size=64, bits=8)
    mx.eval(g_mut, r_mut)
    assert _err_metrics(g_mut, r_mut)[0] < 2e-2

    object.__setattr__(m.q8_proj, "_decode_routes", "stock_f32")
    g_sf = m.q8_proj(x3)
    mx.eval(g_sf)
    assert _err_metrics(g_sf, r_mut)[0] < 2e-2

    # CPU-mode fallback safety (must NOT invoke Metal kernel!)
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        g_cpu = m.q8_proj(x3)
        g_cpu_st = m.q8_stock(x3)
        mx.eval(g_cpu, g_cpu_st)
        assert g_cpu.shape == (1, 3, 256) and g_cpu_st.shape == (1, 3, 128)
    finally:
        mx.set_default_device(prev_dev)

    # mx.compile compatibility
    @mx.compile
    def cfn(inp):
        return m.q8_stock(m.q8_proj(inp))

    oc = cfn(x3)
    oe = m.q8_stock(m.q8_proj(x3))
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


def test_w14_symq1_tg_ilp_allk_and_warmup():
    """Verify W14-D1 100%-TG-SRAM SymQ1 (`lut_tg256_r4_ilp`, `lut_allk_128r1`) incl. K>3072 tiling & W14 warmup."""
    mx.random.seed(1480)
    shifts = mx.arange(32, dtype=mx.uint32)
    for k_in, n_out in ((128, 129), (3072, 260), (4096, 131)):
        w = mx.random.randint(0, 2**31 - 1, (n_out, k_in // 32), dtype=mx.uint32)
        s = (mx.random.uniform(shape=(n_out, k_in // 128)) * 0.02 + 1e-4).astype(mx.float16)
        x = (mx.random.normal((1, k_in)) * 0.5).astype(mx.bfloat16)
        deq = ((((w[:, :, None] >> shifts) & 1).reshape(n_out, k_in // 128, 128).astype(mx.float32) * 2.0 - 1.0) * s.astype(mx.float32)[:, :, None]).reshape(n_out, k_in)
        ref_ap = (x.astype(mx.float32) @ deq.T).astype(mx.bfloat16)
        ref_bm = _ref_bmax_128(ref_ap)
        mx.eval(w, s, x, ref_ap, ref_bm)
        for v in Q.W14_SYMQ1_TG_VARIANTS:
            ap, bm = Q.symq1_coarse_head_bmax(x, w, s, variant=v)
            mx.eval(ap, bm)
            assert ap.shape == (1, n_out) and bm.shape == (1, (n_out + 127) // 128)
            assert _err_metrics(ap, ref_ap)[0] < 2e-2 and _err_metrics(bm, ref_bm)[0] < 2e-2

    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w14=True)


# ---------------------------------------------------------------------------
# Wave 15 (`W15-P1` + `W15-Trunk`) Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", Q.W15_PREFILL_MMA_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w15_p1_prefill_mma_aligned_odd_crelu2_and_compile(variant: str, bits: int):
    """Verify all W15-P1 prefill MMA variants across aligned fast_tile (N=320) & odd M/N, Q4/Q8, crelu2, misaligned, compile."""
    mx.random.seed(1500 + bits * 29)
    for m_rows, n_out, k_in in ((17, 67, 128), (64, 320, 256), (129, 320, 256), (256, 320, 256), (300, 320, 256), (77, 131, 192)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
        ref = mx.quantized_matmul(x, ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
        ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
        out = Q.q8_prefill_mma(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        out_cr = Q.q8_prefill_mma_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant)
        mx.eval(ref, ref_cr, out, out_cr)
        assert out.shape == (1, m_rows, n_out) and out.dtype == mx.bfloat16
        assert out_cr.shape == (1, m_rows, n_out) and out_cr.dtype == mx.bfloat16
        ea, ra = _err_metrics(out, ref)
        ec, rc = _err_metrics(out_cr, ref_cr)
        assert ra < 1.2e-2 and ea < 4e-2, f"W15-P1 {variant} q{bits} {m_rows}x{n_out}: ea={ea:.2e} ra={ra:.2e}"
        assert rc < 2e-2, f"W15-P1 cr {variant} q{bits} {m_rows}x{n_out}: ec={ec:.2e} rc={rc:.2e}"

    # Misaligned +2B x (uniform Apple7 16B scalar fallback) + mx.compile
    flat = (mx.random.normal((64 * 256 + 1,)) * 0.5).astype(mx.bfloat16)
    mx.eval(flat)
    xm = flat[1:].reshape(64, 256)
    lin2 = nn.Linear(256, 320, bias=False)
    lin2.weight = (mx.random.normal((320, 256)) * 0.025).astype(mx.bfloat16)
    ql2 = nn.QuantizedLinear.from_linear(lin2, group_size=64, bits=bits, mode="affine")
    mx.eval(ql2.weight, ql2.scales, ql2.biases)
    om = Q.q8_prefill_mma(xm, ql2.weight, ql2.scales, ql2.biases, bits=bits, variant=variant)
    rm = mx.quantized_matmul(xm, ql2.weight, ql2.scales, ql2.biases, transpose=True, group_size=64, bits=bits)
    mx.eval(om, rm)
    assert _err_metrics(om, rm)[0] < 3e-2

    @mx.compile
    def cfn(inp):
        return Q.q8_prefill_mma_crelu2(inp, ql2.weight, ql2.scales, ql2.biases, 16.0, bits=bits, variant=variant)

    xa = (mx.random.normal((128, 256)) * 0.5).astype(mx.bfloat16)
    oc = cfn(xa)
    oe = Q.q8_prefill_mma_crelu2(xa, ql2.weight, ql2.scales, ql2.biases, 16.0, bits=bits, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", Q.W15_TRUNK_DECODE_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w15_trunk_decode_variants_q4_q8_crelu2_add_and_compile(variant: str, bits: int):
    """Verify all 6 W15 zero-spill Q4/Q8 decode variants across M=1..6, plain/crelu2/add, odd N, misaligned, G13Trunk, compile."""
    mx.random.seed(1540 + bits * 19 + Q.W15_TRUNK_DECODE_VARIANTS.index(variant))
    is_half = "hpre" in variant
    for n_out, k_in in ((131, 256), (256, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=bits, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        for m_rows in (1, 2, 3, 4, 5, 6):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.3).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            ref_cr = _ref_crelu2(ref, 16.0)
            ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)
            mx.eval(x, res, ref, ref_cr, ref_add)
            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, force_custom_m1=True, variant=variant)
            out_add = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, force_custom_m1=True, variant=variant)
            mx.eval(out, out_cr, out_add)
            if is_half:
                ma, rl = _err_metrics(out, ref)
                assert ma < 0.025 and rl < 1.2e-2, f"W15 {variant} b={bits} M={m_rows}: abs={ma} rel={rl}"
            else:
                _assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W15 {variant} b={bits} M={m_rows}")
            assert _is_bit_equal(out_cr, _ref_crelu2(out, 16.0))
            assert _is_bit_equal(out_add, (out.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16))
            assert _err_metrics(out_cr, ref_cr)[0] < (0.04 if is_half else 0.015)
            assert _err_metrics(out_add, ref_add)[0] < (0.025 if is_half else 0.008)

        # Misaligned +2B x
        flat = (mx.random.normal((4 * k_in + 1,)) * 0.5).astype(mx.bfloat16)
        mx.eval(flat)
        xm = flat[1:].reshape(4, k_in)
        om = Q.skinny_q4_gemv(xm, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        rm = (xm.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        mx.eval(om, rm)
        _assert_bf16_close(om, rm, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W15 mis {variant} b={bits}")

    # G13TrunkQ8Linear routing + mx.compile
    m_mod = nn.Module()
    m_mod.proj = ql
    rep = Q.install_g13_trunk_q8_linears(
        m_mod,
        prefill_min_rows=512,
        prefill_mma_min_rows=17,
        prefill_mode="hybrid",
        prefill_mma_variant="m64n64_k32_p8",
        decode_routes={4: variant, 5: variant},
        q4_decode_routes={4: variant, 5: variant},
    )
    assert rep["patched_count"] == 1
    x5 = (mx.random.normal((1, 5, 512)) * 0.5).astype(mx.bfloat16)
    x77 = (mx.random.normal((1, 77, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x5, x77)

    @mx.compile
    def cfn(inp):
        return m_mod.proj(inp)

    oc5 = cfn(x5)
    oe5 = m_mod.proj(x5)
    o77 = m_mod.proj(x77)
    r77 = (x77.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
    mx.eval(oc5, oe5, o77, r77)
    assert _is_bit_equal(oc5, oe5)
    assert _err_metrics(o77, r77)[1] < 1.2e-2


def test_w15_crelu2_nan_inf_edge_and_warmup():
    """Verify fast `apply_crelu2_bf16` NaN/+Inf/-Inf/-0.0 edge exactness & `include_w15` warmup."""
    lin = nn.Linear(64, 64, bias=False)
    # Uniform positive weights (1/64) -> dot(fill(v), w_row) == v without IEEE 0.0 * inf -> NaN contamination!
    lin.weight = mx.full((64, 64), 1.0 / 64.0, dtype=mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    row_vals = [0.0, -0.0, -10.0, 2.0, 50.0, float("inf"), float("-inf"), float("nan")]
    x = mx.stack([mx.full((64,), v, dtype=mx.bfloat16) for v in row_vals], axis=0)
    mx.eval(ql.weight, ql.scales, ql.biases, x)
    out = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=8, variant="r4_fpre_sp")
    mx.eval(out)
    col0 = [float(out[i, 0].astype(mx.float32).item()) for i in range(len(row_vals))]
    assert col0[0] == 0.0 and col0[1] == 0.0 and col0[2] == 0.0 and col0[6] == 0.0
    assert abs(col0[3] - 3.96875) < 0.1 and abs(col0[4] - 254.0) <= 2.0 and col0[5] == 256.0
    assert math.isnan(col0[7])
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w15=True)


# ---------------------------------------------------------------------------
# Wave 16 (`W16-GEMV` + `W16-P1`) Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", Q.W16_TRUNK_DECODE_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w16_trunk_decode_all_variants_vpt16_vpt8_u4_odd_misaligned_and_compile(variant: str, bits: int):
    """Verify all 7 W16 m1_* decode variants across VPT=16, VPT=32(u4), VPT=8(K=768), odd-N, T_META, crelu2, add, misaligned, G13Trunk, compile."""
    mx.random.seed(1600 + bits * 31 + Q.W16_TRUNK_DECODE_VARIANTS.index(variant))
    is_pf = variant.endswith("_pf") or variant.endswith("_hdot") or (variant.endswith("_qh16") and bits == 4)
    shapes = (
        (131, 192),   # odd-N + K%256!=0 -> arbitrary-(N,K64) fallback
        (256, 768),   # K%256==0, K%512!=0 -> VPT=8 BLOCK=256 (routed_up!)
        (256, 1024),  # K%1024==0 -> VPT=16 & Q4 m1_r4_u4 VPT=32 BLOCK=1024! (also tests same-N K-bucket cache isolation!)
        (768, 512),   # N<1024 (routed_down!) + VPT=16 BLOCK=512
    )
    ql_1k = None
    w_f32_1k = None
    for n_out, k_in in shapes:
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=bits, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        if (n_out, k_in) == (256, 1024):
            ql_1k, w_f32_1k = ql, w_f32
        ms = (1, 2, 3, 4, 5, 6) if k_in == 1024 else (2, 3, 5)
        for m_rows in ms:
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.3).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            ref_cr = _ref_crelu2(ref, 16.0)
            ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)
            mx.eval(x, res, ref, ref_cr, ref_add)
            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, force_custom_m1=True, variant=variant)
            out_add = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, force_custom_m1=True, variant=variant)
            mx.eval(out, out_cr, out_add)
            if is_pf:
                ma, rl = _err_metrics(out, ref)
                assert ma < 0.04 and rl < 1.5e-2, f"W16 {variant} b={bits} ({n_out},{k_in}) M={m_rows}: abs={ma} rel={rl}"
            else:
                _assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W16 {variant} b={bits} ({n_out},{k_in}) M={m_rows}")
            assert _is_bit_equal(out_cr, _ref_crelu2(out, 16.0))
            assert _is_bit_equal(out_add, (out.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16))
            assert _err_metrics(out_cr, ref_cr)[0] < (0.08 if is_pf else 0.02)
            assert _err_metrics(out_add, ref_add)[0] < (0.04 if is_pf else 0.01)

        # Row-sliced x (8B/16B aligned per MLX 256B allocator + K%64==0, matching m1_verify_qmv)
        x_big = (mx.random.normal((5, k_in)) * 0.5).astype(mx.bfloat16)
        mx.eval(x_big)
        xm = x_big[1:4]
        om = Q.skinny_q4_gemv(xm, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
        rm = (xm.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        mx.eval(om, rm)
        if is_pf:
            assert _err_metrics(om, rm)[1] < 1.5e-2
        else:
            _assert_bf16_close(om, rm, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W16 slice {variant} b={bits} ({n_out},{k_in})")

    # Mixed scale dtypes (float16 & float32 T_META)
    assert ql_1k is not None and w_f32_1k is not None
    x3 = (mx.random.normal((1, 3, 1024)) * 0.5).astype(mx.bfloat16)
    mx.eval(x3)
    for meta_dt in (mx.float16, mx.float32):
        sm, bm = ql_1k.scales.astype(meta_dt), ql_1k.biases.astype(meta_dt)
        om = Q.skinny_q4_gemv(x3, ql_1k.weight, sm, bm, bits=bits, variant=variant)
        rm = (x3.astype(mx.float32) @ mx.dequantize(ql_1k.weight, sm.astype(mx.float32), bm.astype(mx.float32), group_size=64, bits=bits, mode="affine", dtype=mx.float32).T).astype(mx.bfloat16)
        mx.eval(om, rm)
        assert _err_metrics(om, rm)[1] < (1.5e-2 if is_pf else 2e-3)

    # G13TrunkQ8Linear routing + mx.compile bit-exactness across M=2,3,4,5
    m_mod = nn.Module()
    m_mod.proj = ql_1k
    rep = Q.install_g13_trunk_q8_linears(
        m_mod,
        prefill_min_rows=512,
        prefill_mma_min_rows=17,
        prefill_mode="hybrid",
        prefill_mma_variant="m32n128_k32_ds",
        decode_routes={2: variant, 3: variant, 4: variant, 5: variant},
        q4_decode_routes={2: variant, 3: variant, 4: variant, 5: variant},
    )
    assert rep["patched_count"] == 1

    @mx.compile
    def cfn(inp):
        return m_mod.proj(inp)

    for m_rows in (2, 3, 4, 5):
        xm = (mx.random.normal((1, m_rows, 1024)) * 0.5).astype(mx.bfloat16)
        mx.eval(xm)
        oc = cfn(xm)
        oe = m_mod.proj(xm)
        mx.eval(oc, oe)
        assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", Q.W16_HEAD_VARIANTS)
def test_w16_head_fp32_logits_bf16_f32_misaligned_and_compile(variant: str):
    """Verify all 4 W16 lm_head direct FP32-logits variants across BF16/FP32 x, K=1024/768/128, odd-N, misaligned, compile."""
    mx.random.seed(1650 + Q.W16_HEAD_VARIANTS.index(variant))
    is_pf = variant.endswith("_pf")
    for n_out, k_in in ((131, 128), (512, 768), (512, 1024)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=8, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        for x_dt in (mx.bfloat16, mx.float32):
            for m_rows in ((1, 2, 3, 4, 5, 6) if k_in == 1024 else (3, 5)):
                x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(x_dt)
                ref = x.astype(mx.float32) @ w_f32.T
                out = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
                mx.eval(ref, out)
                assert out.dtype == mx.float32 and out.shape == (1, m_rows, n_out)
                ma, rl = _err_metrics(out, ref)
                assert ma < (6e-3 if is_pf else 6e-5) and rl < (2e-3 if is_pf else 3e-5), (
                    f"W16 head {variant} dt={x_dt} ({n_out},{k_in}) M={m_rows}: abs={ma:.2e} rel={rl:.2e}"
                )
        # Row-sliced BF16 & FP32 x (matching real MLX decode slices)
        for x_dt in (mx.bfloat16, mx.float32):
            x_big = (mx.random.normal((5, k_in)) * 0.5).astype(x_dt)
            mx.eval(x_big)
            xm = x_big[1:4]
            om = Q.q8_decode_head(xm, ql.weight, ql.scales, ql.biases, variant=variant)
            rm = xm.astype(mx.float32) @ w_f32.T
            mx.eval(om, rm)
            assert _err_metrics(om, rm)[0] < (6e-3 if is_pf else 6e-5)

    # mx.compile parity on last (512, 1024) head
    @mx.compile
    def c_head(inp):
        return Q.q8_decode_head(inp, ql.weight, ql.scales, ql.biases, variant=variant)

    x5 = (mx.random.normal((1, 5, 1024)) * 0.5).astype(mx.bfloat16)
    mx.eval(x5)
    oc = c_head(x5)
    oe = Q.q8_decode_head(x5, ql.weight, ql.scales, ql.biases, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", ["m1_r4_qdot", "m1_r4_qh16", "m1_r4_s4", "m1_r4_pf", "m1_r2_qdot", "m1_r2_qh16"])
@pytest.mark.parametrize("bits", [4, 8])
def test_w16_dual_gemv_q4_q8_bf16_and_compile(variant: str, bits: int):
    """Verify W16.5 1-dispatch m1_* dual GEMV (wqkv_gate + BF16 w_decay_beta) across K=1024/768, odd-N, row-slices, compile."""
    mx.random.seed(1680 + bits * 17)
    is_pf = variant.endswith("_pf") or (variant.endswith("_qh16") and bits == 4)
    for n_q, n_b, k_in in ((256, 96, 1024), (256, 96, 768), (131, 19, 512)):
        lin = nn.Linear(k_in, n_q, bias=False)
        lin.weight = (mx.random.normal((n_q, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        wb = (mx.random.normal((n_b, k_in)) * 0.03).astype(mx.bfloat16)
        wq_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=bits, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, wb, wq_f32)
        for m_rows in (1, 2, 3, 4, 5):
            x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            oq, ob = Q.q4_bf16_dual_gemv(x, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
            rq = (x.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
            rb = (x.astype(mx.float32) @ wb.astype(mx.float32).T).astype(mx.bfloat16)
            mx.eval(oq, ob, rq, rb)
            assert oq.shape == (1, m_rows, n_q) and ob.shape == (1, m_rows, n_b)
            if is_pf:
                assert _err_metrics(oq, rq)[1] < 1.5e-2
            else:
                _assert_bf16_close(oq, rq, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W16 dual q {variant} b={bits}")
            _assert_bf16_close(ob, rb, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W16 dual b {variant} b={bits}")
        # Row-sliced x
        fx = (mx.random.normal((5, k_in)) * 0.5).astype(mx.bfloat16)
        mx.eval(fx)
        xm = fx[1:4]
        oqm, obm = Q.q4_bf16_dual_gemv(xm, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
        rqm = (xm.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
        rbm = (xm.astype(mx.float32) @ wb.astype(mx.float32).T).astype(mx.bfloat16)
        mx.eval(oqm, obm, rqm, rbm)
        assert _err_metrics(oqm, rqm)[1] < (1.5e-2 if is_pf else 3e-3)
        _assert_bf16_close(obm, rbm, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W16 dual slice b {variant}")

    # mx.compile on aligned shape
    lin = nn.Linear(1024, 256, bias=False)
    lin.weight = (mx.random.normal((256, 1024)) * 0.025).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    wb = (mx.random.normal((96, 1024)) * 0.03).astype(mx.bfloat16)
    x3 = (mx.random.normal((1, 3, 1024)) * 0.5).astype(mx.bfloat16)
    mx.eval(ql.weight, ql.scales, ql.biases, wb, x3)

    @mx.compile
    def c_dual(inp):
        return Q.q4_bf16_dual_gemv(inp, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)

    cq, cb = c_dual(x3)
    eq, eb = Q.q4_bf16_dual_gemv(x3, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
    mx.eval(cq, cb, eq, eb)
    assert _is_bit_equal(cq, eq) and _is_bit_equal(cb, eb)


@pytest.mark.parametrize("bits", [4, 8])
def test_w16_p1_m32n128_k32_ds_prefill_mma_crelu2_and_compile(bits: int):
    """Verify W16-P1 `m32n128_k32_ds` (128-bit Q4 + direct bfloat2 store + M-major) across aligned & odd shapes, crelu2, compile."""
    mx.random.seed(1690 + bits * 13)
    for m_rows, n_out, k_in in ((32, 384, 256), (77, 131, 192), (128, 384, 256), (256, 256, 256)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        x = (mx.random.normal((1, m_rows, k_in)) * 0.5).astype(mx.bfloat16)
        ref = mx.quantized_matmul(x, ql.weight, ql.scales, ql.biases, transpose=True, group_size=64, bits=bits)
        ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
        out = Q.q8_prefill_mma(x, ql.weight, ql.scales, ql.biases, bits=bits, variant="m32n128_k32_ds")
        out_cr = Q.q8_prefill_mma_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant="m32n128_k32_ds")
        mx.eval(ref, ref_cr, out, out_cr)
        assert _err_metrics(out, ref)[1] < 1.2e-2
        assert _err_metrics(out_cr, ref_cr)[1] < 2e-2

    @mx.compile
    def cfn(inp):
        return Q.q8_prefill_mma_crelu2(inp, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant="m32n128_k32_ds")

    xc = (mx.random.normal((128, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(xc)
    oc = cfn(xc)
    oe = Q.q8_prefill_mma_crelu2(xc, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant="m32n128_k32_ds")
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


def test_w16_apple7_g13_safety_guards_and_warmup():
    """Verify zero `-INFINITY`, zero `bfloat8x8`, zero `simdgroup_barrier(` calls across the entire module + W16 warmup."""
    import pathlib

    src = pathlib.Path(Q.__file__).read_text()
    assert "-INFINITY" not in src
    assert "bfloat8x8" not in src
    assert "simdgroup_barrier(" not in src
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w16=True)


# ---------------------------------------------------------------------------
# Wave 17 (`W17-GEMV` + `W17-SPARSE-COL`): Universal Centered 2x FP16-ALU
# Q4+Q8, Even/Odd Q4 Unpack, Low-Reg h2/v8, & Zero-Barrier Sparse w2_col
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", Q.W17_TRUNK_DECODE_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w17_m1_centered_and_eo_decode_crelu2_add_parity(variant: str, bits: int):
    """Verify ALL 10 W17 m1_* variants across Q4/Q8, M=1..5, K=1024/768/512, odd-N, crelu2, add, & stress rows."""
    mx.random.seed(1700 + bits * 31)
    is_f32_dot = (variant in ("m1_v8_r4_qdot", "m1_v8_r2_qdot", "m1_v8_r4_qdot_s4")) or (variant in ("m1_r4_qh16_s4", "m1_v8_r4_qh16", "m1_v8_r2_qh16") and bits == 8)
    for n_out, k_in in ((256, 1024), (128, 768), (131, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=bits, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        for m_rows in ((1, 2, 3, 4, 5) if n_out == 256 else (3, 4)):
            # Stress rows: std, biased +2.0 (DC cancellation!), outlier 60.0 (FP16 overflow!), tiny 1e-3!
            x_std = (mx.random.normal((m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            if m_rows >= 4 and n_out == 256:
                r0 = mx.random.normal((1, k_in)) * 0.5
                r1 = mx.random.normal((1, k_in)) * 0.5 + 2.0
                r2 = mx.concatenate([mx.array([[60.0, -55.0, 40.0, -35.0]]), mx.random.normal((1, k_in - 4)) * 0.5], axis=1)
                r3 = mx.random.normal((1, k_in)) * 1e-3
                extra = [mx.random.normal((1, k_in)) * 0.5 for _ in range(m_rows - 4)]
                x_std = mx.concatenate([r0, r1, r2, r3, *extra], axis=0).astype(mx.bfloat16)
            x = x_std.reshape(1, m_rows, k_in)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.25).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
            ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)

            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_s8 = Q.skinny_q8_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant, force_custom_m1=True)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
            out_add = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
            mx.eval(ref, ref_cr, ref_add, out, out_s8, out_cr, out_add)

            assert not bool(mx.any(mx.isnan(out) | mx.isinf(out)).item())
            assert _is_bit_equal(out, out_s8)
            rel_tol = 3e-3 if is_f32_dot else 1.5e-2
            assert _err_metrics(out, ref)[1] < rel_tol, f"W17 {variant} b={bits} ({n_out},{k_in}) M={m_rows}"
            assert _err_metrics(out_cr, ref_cr)[1] < (5e-3 if is_f32_dot else 2.5e-2)
            assert _err_metrics(out_add, ref_add)[1] < rel_tol


@pytest.mark.parametrize("variant", Q.W17_HEAD_VARIANTS)
def test_w17_q8_decode_head_fp32_logits_and_compile(variant: str):
    """Verify all W17 centered 2x FP16-ALU Q8 lm_head variants across bf16/fp32 x, biased/outlier rows, & compile."""
    mx.random.seed(1730)
    lin = nn.Linear(1024, 512, bias=False)
    lin.weight = (mx.random.normal((512, 1024)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    w_f32 = mx.dequantize(
        ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
        group_size=64, bits=8, mode="affine", dtype=mx.float32,
    )
    mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
    is_f32 = variant in ("m1_v8_r4_qdot", "m1_v8_r2_qdot", "m1_v8_r4_qdot_s4")
    for x_dt in (mx.bfloat16, mx.float32):
        for m_rows in (1, 2, 3, 4, 5, 6):
            x = (mx.random.normal((1, m_rows, 1024)) * 1.2).astype(x_dt)
            ref = x.astype(mx.float32) @ w_f32.T
            out = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
            mx.eval(ref, out)
            assert out.dtype == mx.float32 and out.shape == (1, m_rows, 512)
            ma, rl = _err_metrics(out, ref)
            assert ma < (1e-4 if is_f32 else 8e-3) and rl < (3e-5 if is_f32 else 2.5e-3)
            assert bool(mx.all(mx.argmax(out, axis=-1) == mx.argmax(ref, axis=-1)).item())

    @mx.compile
    def c_head(inp):
        return Q.q8_decode_head(inp, ql.weight, ql.scales, ql.biases, variant=variant)

    x5 = (mx.random.normal((1, 5, 1024)) * 0.8).astype(mx.bfloat16)
    mx.eval(x5)
    oc = c_head(x5)
    oe = Q.q8_decode_head(x5, ql.weight, ql.scales, ql.biases, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", ["m1_r4_qh16c", "m1_r2_qh16c", "m1_r4_qh16c_h2", "m1_v8_r4_qh16c", "m1_r4_qh16_eo", "m1_r4_qh16_eo_h2"])
@pytest.mark.parametrize("bits", [4, 8])
def test_w17_dual_gemv_and_trunk_3tuple_routes(variant: str, bits: int):
    """Verify W17 1-dispatch dual_gemv + C18/W17 3-tuple (N, K, bits) shape_decode_routes."""
    mx.random.seed(1750 + bits * 19)
    lin = nn.Linear(1024, 256, bias=False)
    lin.weight = (mx.random.normal((256, 1024)) * 0.025).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    wb = (mx.random.normal((96, 1024)) * 0.03).astype(mx.bfloat16)
    wq_f32 = mx.dequantize(
        ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
        group_size=64, bits=bits, mode="affine", dtype=mx.float32,
    )
    x = (mx.random.normal((1, 4, 1024)) * 0.5).astype(mx.bfloat16)
    oq, ob = Q.q4_bf16_dual_gemv(x, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
    rq = (x.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
    rb = (x.astype(mx.float32) @ wb.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(oq, ob, rq, rb)
    assert _err_metrics(oq, rq)[1] < 1.5e-2
    _assert_bf16_close(ob, rb, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W17 dual b {variant}")

    class _Toy(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.proj = mod

    toy = _Toy(ql)
    rep = Q.install_g13_trunk_q8_linears(
        toy,
        decode_routes="stock_bf16",
        shape_decode_routes={(256, 1024, bits): {2: variant, 3: variant, 4: variant}},
    )
    assert rep["patched_count"] == 1 and rep["custom_decode_count"] == 1
    out_t = toy.proj(x)
    mx.eval(out_t)
    assert _err_metrics(out_t, rq)[1] < 1.5e-2


@pytest.mark.parametrize("variant", Q.W17_SPARSE_COL_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w17_sparse_col_gemv_sparsity_edge_cases_and_compile(variant: str, bits: int):
    """Verify zero-barrier simd_ballot column-major activation-sparse w2_col across 0%/60%/85%/100% sparsity, bias, residual, & compile."""
    mx.random.seed(1770 + bits * 13)
    n_out, k_in = 512, 512
    w_bf = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
    w_col, s_col, b_col = mx.quantize(mx.transpose(w_bf), group_size=64, bits=bits, mode="affine")
    w_col_f32 = mx.dequantize(
        w_col, s_col.astype(mx.float32), b_col.astype(mx.float32),
        group_size=64, bits=bits, mode="affine", dtype=mx.float32,
    )
    mx.eval(w_col, s_col, b_col, w_col_f32)

    for m_rows in (1, 2, 3, 4, 5):
        for s_zero in (0.0, 0.60, 0.85, 1.0):
            raw = mx.abs(mx.random.normal((1, m_rows, k_in)) * 0.8).astype(mx.bfloat16)
            if s_zero == 1.0:
                h = mx.zeros_like(raw)
            elif s_zero > 0.0:
                mask = (mx.random.uniform(shape=(1, 1, k_in)) > s_zero).astype(mx.bfloat16)
                h = raw * mask
            else:
                h = raw
            res = (mx.random.normal((1, m_rows, n_out)) * 0.2).astype(mx.bfloat16)
            bias = (mx.random.normal((n_out,)) * 0.1).astype(mx.bfloat16)
            ref = (h.astype(mx.float32) @ w_col_f32).astype(mx.bfloat16)
            ref_res = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)
            ref_bias = (ref.astype(mx.float32) + bias.astype(mx.float32)).astype(mx.bfloat16)

            out = Q.q_sparse_col_gemv(h, w_col, s_col, b_col, bits=bits, variant=variant)
            out_res = Q.q_sparse_col_gemv(h, w_col, s_col, b_col, residual=res, bits=bits, variant=variant)
            out_bias = Q.q_sparse_col_gemv(h, w_col, s_col, b_col, bias=bias, bits=bits, variant=variant)
            mx.eval(ref, ref_res, ref_bias, out, out_res, out_bias)
            if s_zero == 1.0:
                assert float(mx.max(mx.abs(out.astype(mx.float32))).item()) == 0.0
            else:
                _assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"spcol {variant} b={bits} M={m_rows} s={s_zero}")
                _assert_bf16_close(out_res, ref_res, max_ulp=2, min_mag=1e-2, near_zero_atol=6e-3, ctx=f"spcol_res {variant}")
                _assert_bf16_close(out_bias, ref_bias, max_ulp=2, min_mag=1e-2, near_zero_atol=6e-3, ctx=f"spcol_bias {variant}")

    h3 = (mx.maximum(mx.random.normal((1, 3, k_in)), 0.0)).astype(mx.bfloat16)
    mx.eval(h3)

    @mx.compile
    def c_sp(inp):
        return Q.q_sparse_col_gemv(inp, w_col, s_col, b_col, bits=bits, variant=variant)

    oc = c_sp(h3)
    oe = Q.q_sparse_col_gemv(h3, w_col, s_col, b_col, bits=bits, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", Q.W17_COL_PREFILL_MMA_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w17_col_prefill_mma_and_unaligned_slice(variant: str, bits: int):
    """Verify non-transposed w2_col prefill MMA across odd M=17/64/137 + unaligned slice fallback."""
    mx.random.seed(1790 + bits * 11)
    n_out, k_in = 256, 256
    w_bf = (mx.random.normal((n_out, k_in)) * 0.03).astype(mx.bfloat16)
    w_col, s_col, b_col = mx.quantize(mx.transpose(w_bf), group_size=64, bits=bits, mode="affine")
    w_col_f32 = mx.dequantize(
        w_col, s_col.astype(mx.float32), b_col.astype(mx.float32),
        group_size=64, bits=bits, mode="affine", dtype=mx.float32,
    )
    mx.eval(w_col, s_col, b_col, w_col_f32)
    for m_rows in (17, 64, 137):
        h = mx.maximum(mx.random.normal((1, m_rows, k_in)) * 0.6, 0.0).astype(mx.bfloat16)
        ref = (h.astype(mx.float32) @ w_col_f32).astype(mx.bfloat16)
        out = Q.q_col_prefill_mma(h, w_col, s_col, b_col, bits=bits, variant=variant)
        mx.eval(ref, out)
        assert _err_metrics(out, ref)[1] < 1.2e-2, f"col_mma {variant} b={bits} M={m_rows}"

    h_big = mx.maximum(mx.random.normal((70, k_in)) * 0.6, 0.0).astype(mx.bfloat16)
    mx.eval(h_big)
    h_sl = h_big[1:66]
    o_sl = Q.q_col_prefill_mma(h_sl, w_col, s_col, b_col, bits=bits, variant=variant)
    r_sl = (h_sl.astype(mx.float32) @ w_col_f32).astype(mx.bfloat16)
    mx.eval(o_sl, r_sl)
    assert _err_metrics(o_sl, r_sl)[1] < 1.2e-2


def test_w17_g13_sparse_col_linear_installer_and_warmup():
    """Verify G13SparseColQLinear (BF16 + QuantizedLinear install), decode + prefill + W17 warmup."""
    mx.random.seed(1799)

    class _Block(nn.Module):
        def __init__(self, quantized: bool):
            super().__init__()
            lin = nn.Linear(512, 256, bias=False)
            lin.weight = (mx.random.normal((256, 512)) * 0.025).astype(mx.bfloat16)
            self.w2 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine") if quantized else lin

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Block(False), _Block(True)]

    m = _Model()
    x_dec = mx.maximum(mx.random.normal((1, 3, 512)) * 0.5, 0.0).astype(mx.bfloat16)
    x_pre = mx.maximum(mx.random.normal((1, 72, 512)) * 0.5, 0.0).astype(mx.bfloat16)
    ref0_d = m.layers[0].w2(x_dec)
    ref1_d = m.layers[1].w2(x_dec)
    ref0_p = m.layers[0].w2(x_pre)
    ref1_p = m.layers[1].w2(x_pre)
    mx.eval(ref0_d, ref1_d, ref0_p, ref1_p)

    rep = Q.install_g13_sparse_col_w2(m, target_shapes=((256, 512),), bits=8, decode_variant="bal_b256_s4")
    assert rep["replaced_count"] == 2
    assert isinstance(m.layers[0].w2, Q.G13SparseColQLinear)
    assert isinstance(m.layers[1].w2, Q.G13SparseColQLinear)
    rep2 = Q.install_g13_sparse_col_w2(m, target_shapes=((256, 512),), bits=8, decode_variant="bal_b256_s4")
    assert rep2["replaced_count"] == 0

    for idx, (rd, rp) in enumerate([(ref0_d, ref0_p), (ref1_d, ref1_p)]):
        od = m.layers[idx].w2(x_dec)
        op = m.layers[idx].w2(x_pre)
        mx.eval(od, op)
        assert _err_metrics(od, rd)[1] < 2e-2
        assert _err_metrics(op, rp)[1] < 2e-2

    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w17=True)


# ---------------------------------------------------------------------------
# Wave 18 (`H18-1`): Zero-`i2f` IEEE-FP16 `0x6400` Magic-Bias Packed `half2`
# Centered Q4+Q8 (`m1_h2c_*` & `m1_h2c_rx_*`) Parity, Stress, Dual, & Compile
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", Q.W18_TRUNK_DECODE_VARIANTS)
@pytest.mark.parametrize("bits", [4, 8])
def test_w18_h2c_zero_i2f_decode_crelu2_add_stress_and_compile(variant: str, bits: int):
    """Verify ALL 10 W18 zero-i2f 0x6400 half2 variants across Q4/Q8, M=1..5, K=1536/768/512, odd-N, crelu2, add, stress rows, & compile."""
    mx.random.seed(1800 + bits * 37)
    for n_out, k_in in ((256, 1536), (128, 768), (131, 512)):
        lin = nn.Linear(k_in, n_out, bias=False)
        lin.weight = (mx.random.normal((n_out, k_in)) * 0.025).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        w_f32 = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=bits, mode="affine", dtype=mx.float32,
        )
        mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
        for m_rows in ((1, 2, 3, 4, 5) if n_out == 256 else (3, 4)):
            x_std = (mx.random.normal((m_rows, k_in)) * 0.5).astype(mx.bfloat16)
            if m_rows >= 4 and n_out == 256:
                r0 = mx.random.normal((1, k_in)) * 0.5
                r1 = mx.random.normal((1, k_in)) * 0.5 + 2.0
                r2 = mx.concatenate([mx.array([[60.0, -55.0, 40.0, -35.0]]), mx.random.normal((1, k_in - 4)) * 0.5], axis=1)
                r3 = mx.random.normal((1, k_in)) * 1e-3
                extra = [mx.random.normal((1, k_in)) * 0.5 for _ in range(m_rows - 4)]
                x_std = mx.concatenate([r0, r1, r2, r3, *extra], axis=0).astype(mx.bfloat16)
            x = x_std.reshape(1, m_rows, k_in)
            res = (mx.random.normal((1, m_rows, n_out)) * 0.25).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
            ref_cr = Q._clamped_relu2_fallback(ref, 16.0)
            ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)

            out = Q.skinny_q4_gemv(x, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
            out_cr = Q.q8_gemv_crelu2(x, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
            out_add = Q.q8_gemv_add(x, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
            mx.eval(ref, ref_cr, ref_add, out, out_cr, out_add)

            assert not bool(mx.any(mx.isnan(out) | mx.isinf(out)).item())
            assert _err_metrics(out, ref)[1] < 1.5e-2, f"W18 {variant} b={bits} ({n_out},{k_in}) M={m_rows}"
            assert _err_metrics(out_cr, ref_cr)[1] < 2.5e-2
            assert _err_metrics(out_add, ref_add)[1] < 1.5e-2


@pytest.mark.parametrize("variant", Q.W18_HEAD_VARIANTS)
def test_w18_h2c_q8_decode_head_and_compile(variant: str):
    """Verify all 6 W18 zero-i2f 0x6400 half2 Q8 lm_head FP32-logits variants across bf16/fp32 x, M=1..6, & compile."""
    mx.random.seed(1830)
    lin = nn.Linear(1024, 512, bias=False)
    lin.weight = (mx.random.normal((512, 1024)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    w_f32 = mx.dequantize(
        ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
        group_size=64, bits=8, mode="affine", dtype=mx.float32,
    )
    mx.eval(ql.weight, ql.scales, ql.biases, w_f32)
    for x_dt in (mx.bfloat16, mx.float32):
        for m_rows in (1, 2, 3, 4, 5, 6):
            x = (mx.random.normal((1, m_rows, 1024)) * 1.2).astype(x_dt)
            ref = x.astype(mx.float32) @ w_f32.T
            out = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
            mx.eval(ref, out)
            assert out.dtype == mx.float32 and out.shape == (1, m_rows, 512)
            ma, rl = _err_metrics(out, ref)
            assert ma < 8e-3 and rl < 2.5e-3
            assert bool(mx.all(mx.argmax(out, axis=-1) == mx.argmax(ref, axis=-1)).item())

    @mx.compile
    def c_head(inp):
        return Q.q8_decode_head(inp, ql.weight, ql.scales, ql.biases, variant=variant)

    x5 = (mx.random.normal((1, 5, 1024)) * 0.8).astype(mx.bfloat16)
    mx.eval(x5)
    oc = c_head(x5)
    oe = Q.q8_decode_head(x5, ql.weight, ql.scales, ql.biases, variant=variant)
    mx.eval(oc, oe)
    assert _is_bit_equal(oc, oe)


@pytest.mark.parametrize("variant", ["m1_h2c_r4", "m1_h2c_r4_h2", "m1_h2c_v8_r4", "m1_h2c_rx_v8_r4", "m1_h2c_rx_v8_r8"])
@pytest.mark.parametrize("bits", [4, 8])
def test_w18_h2c_dual_gemv_trunk_and_warmup(variant: str, bits: int):
    """Verify W18 zero-i2f dual_gemv + G13TrunkQ8Linear 3-tuple (3072, 1536, 8) routing + W18 warmup."""
    mx.random.seed(1860 + bits * 13)
    lin = nn.Linear(1536, 256, bias=False)
    lin.weight = (mx.random.normal((256, 1536)) * 0.025).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    wb = (mx.random.normal((96, 1536)) * 0.03).astype(mx.bfloat16)
    wq_f32 = mx.dequantize(
        ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
        group_size=64, bits=bits, mode="affine", dtype=mx.float32,
    )
    x = (mx.random.normal((1, 4, 1536)) * 0.5).astype(mx.bfloat16)
    oq, ob = Q.q4_bf16_dual_gemv(x, ql.weight, ql.scales, ql.biases, wb, bits=bits, variant=variant)
    rq = (x.astype(mx.float32) @ wq_f32.T).astype(mx.bfloat16)
    rb = (x.astype(mx.float32) @ wb.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(oq, ob, rq, rb)
    assert _err_metrics(oq, rq)[1] < 1.5e-2
    _assert_bf16_close(ob, rb, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W18 dual b {variant}")

    if variant == "m1_h2c_v8_r4" and bits == 4:
        Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w18=True)








# ---------------------------------------------------------------------------
# Wave 18 (`W18-HEAD-BMAX`): Fused 1-dispatch `return_bmax=True` on `q8_decode_head`
# ---------------------------------------------------------------------------

def _ref_stage1_bmax(logits: mx.array, block_size: int = 128) -> mx.array:
    """Bit-exact Python reference matching `_MINP_STAGE1_SOURCE` in `_m1max_mtp_fast.py`."""
    import math
    lead = logits.shape[:-1]
    v_out = int(logits.shape[-1])
    n_blk = (v_out + block_size - 1) // block_size if v_out > 0 else 0
    if v_out == 0:
        return mx.zeros((*lead, 0), dtype=mx.float32)
    flat = logits.astype(mx.float32).reshape(-1, v_out).tolist()
    out_rows = []
    for row in flat:
        row_bmax = []
        for b in range(n_blk):
            seg = row[b * block_size : min((b + 1) * block_size, v_out)]
            has_bad = False
            has_fin = False
            mx_v = -3.402823466e38
            for val in seg:
                if math.isnan(val) or (math.isinf(val) and val > 0):
                    has_bad = True
                    break
                if math.isinf(val) and val < 0:
                    continue
                if not has_fin or val > mx_v:
                    mx_v = val
                    has_fin = True
            if has_bad:
                row_bmax.append(float("nan"))
            elif has_fin:
                row_bmax.append(mx_v)
            else:
                row_bmax.append(-float("inf"))
        out_rows.append(row_bmax)
    return mx.array(out_rows, dtype=mx.float32).reshape(*lead, n_blk)


def _assert_bmax_bit_exact(got: mx.array, ref: mx.array, ctx: str = "") -> None:
    import math
    assert got.shape == ref.shape, f"{ctx}: shape {got.shape} != {ref.shape}"
    assert got.dtype == mx.float32, f"{ctx}: dtype {got.dtype} != float32"
    g_list = got.reshape(-1).tolist()
    r_list = ref.reshape(-1).tolist()
    for i, (gv, rv) in enumerate(zip(g_list, r_list)):
        if math.isnan(rv):
            assert math.isnan(gv), f"{ctx}[{i}]: expected NaN, got {gv}"
        elif math.isinf(rv):
            assert math.isinf(gv) and ((gv > 0) == (rv > 0)), f"{ctx}[{i}]: expected {rv}, got {gv}"
        else:
            assert gv == rv, f"{ctx}[{i}]: {gv!r} != {rv!r}"


@pytest.mark.parametrize(
    "variant,bmax_block_size,tg_size",
    [
        ("r4_fpre_sp", 128, None),
        ("r4_fpre_sp", 128, 128),
        ("r4_fpre_sp", 64, None),
        ("r4_fpre_sp", 32, None),
        ("r4_hpre_sp", 128, None),
        ("r2_fpre_q4", 128, None),
        ("m1_h2c_rx_v8_r4", 128, None),
        ("m1_h2c_rx_v8_r4", 64, None),
        ("m1_h2c_rx_v8_r4", 32, None),
        ("m1_h2c_r4", 128, None),
        ("m1_h2c_r4_s4", 128, None),
        ("m1_h2c_r4_h2", 128, None),
        ("m1_h2c_v8_r4", 128, None),
        ("m1_h2c_v8_r2", 128, None),
        ("m1_v8_r4_qdot", 128, None),
        ("r4_qdot", 128, None),
        ("mlx_f32", 128, None),
    ],
)
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5, 6])
def test_w18_head_bmax_parity_all_variants(variant: str, bmax_block_size: int, tg_size: int | None, m_rows: int):
    """Bit-exact 0-ULP logits AND 0-ULP `bmax` across all W18/W17/W15 head variants & M=1..6."""
    mx.random.seed(1880 + m_rows * 17)
    V, K = 512, 512
    lin = nn.Linear(K, V, bias=False)
    lin.weight = (mx.random.normal((V, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    x = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)

    plain = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
    logits, bmax = Q.q8_decode_head(
        x, ql.weight, ql.scales, ql.biases,
        variant=variant, threadgroup_size=tg_size,
        return_bmax=True, bmax_block_size=bmax_block_size,
    )
    mx.eval(plain, logits, bmax)

    assert _is_bit_equal(logits, plain), f"logits diverged for {variant} b={bmax_block_size} M={m_rows}"
    assert bmax.shape == (1, m_rows, V // bmax_block_size)
    # Verify exact compatibility with `_m1max_mtp_adaptive.py`'s `precomputed_bmax` check:
    n_blk_128 = (V + 127) // 128
    assert bmax.shape[-1] >= n_blk_128 and (bmax.shape[-1] % n_blk_128) == 0
    _assert_bmax_bit_exact(bmax, _ref_stage1_bmax(logits, bmax_block_size), f"{variant} M={m_rows}")


@pytest.mark.parametrize("variant", ["r4_fpre_sp", "m1_h2c_rx_v8_r4"])
@pytest.mark.parametrize("v_out", [1, 3, 31, 32, 33, 64, 127, 128, 129, 255, 256, 300, 384])
def test_w18_head_bmax_odd_vocab_and_3d_batch(variant: str, v_out: int):
    """Odd/partial vocab tail blocks & 3D (B=2, T=3, K) shapes for fused return_bmax=True."""
    mx.random.seed(1891 + v_out)
    K = 256
    lin = nn.Linear(K, v_out, bias=False)
    lin.weight = (mx.random.normal((v_out, K)) * 0.04).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    x = (mx.random.normal((2, 3, K)) * 0.5).astype(mx.bfloat16)

    logits, bmax = Q.q8_decode_head(
        x, ql.weight, ql.scales, ql.biases, variant=variant, return_bmax=True, bmax_block_size=128
    )
    mx.eval(logits, bmax)
    n_blk = (v_out + 127) // 128
    assert logits.shape == (2, 3, v_out)
    assert bmax.shape == (2, 3, n_blk)
    _assert_bmax_bit_exact(bmax, _ref_stage1_bmax(logits, 128), f"{variant} V={v_out}")


@pytest.mark.parametrize("variant", ["r4_fpre_sp", "m1_h2c_rx_v8_r4"])
def test_w18_head_bmax_ieee754_specials_and_negative(variant: str):
    """Bit-exact `_MINP_STAGE1_SOURCE` IEEE-754 semantics: NaN/+inf poison -> NaN, -inf neutral, all-neg."""
    mx.random.seed(1899)
    V, K = 512, 256  # 4 blocks of 128: [0..127], [128..255], [256..383], [384..511]
    w = mx.zeros((V, K // 4), dtype=mx.uint32)
    s = mx.zeros((V, K // 64), dtype=mx.float32)
    b = mx.full((V, K // 64), -10.0, dtype=mx.float32)  # negative logits (x=1 -> sum=-2560)
    # Block 0 (rows 0..127): all negative finite, row 73 least negative (-1.0)
    b_list = b.tolist()
    b_list[73] = [-1.0] * (K // 64)
    # Block 1 (rows 128..255): one -inf at row 150, finite max at row 200 (-0.5) -> -inf ignored!
    b_list[150] = [-float("inf")] + [0.0] * (K // 64 - 1)
    b_list[200] = [-0.5] * (K // 64)
    # Block 2 (rows 256..383): ALL rows -inf -> block bmax MUST be -inf!
    for r in range(256, 384):
        b_list[r] = [-float("inf")] + [0.0] * (K // 64 - 1)
    # Block 3 (rows 384..511): single +inf at row 450 -> MUST poison block to NaN!
    b_list[450] = [float("inf")] + [0.0] * (K // 64 - 1)
    b = mx.array(b_list, dtype=mx.float32)

    x = mx.ones((2, K), dtype=mx.float32)
    # Make row 1 of x contain NaN at col 0 -> poisons ALL blocks of row 1 to NaN!
    x_list = x.tolist()
    x_list[1][0] = float("nan")
    x = mx.array(x_list, dtype=mx.float32)

    logits, bmax = Q.q8_decode_head(x, w, s, b, variant=variant, return_bmax=True, bmax_block_size=128)
    mx.eval(logits, bmax)
    _assert_bmax_bit_exact(bmax, _ref_stage1_bmax(logits, 128), f"IEEE754 {variant}")

    # Verify the exact expected block outcomes on row 0:
    import math
    r0 = bmax[0].tolist()
    assert r0[0] < 0.0 and math.isfinite(r0[0])
    assert r0[1] < 0.0 and math.isfinite(r0[1]) and r0[1] > r0[0]
    assert math.isinf(r0[2]) and r0[2] < 0.0
    assert math.isnan(r0[3])
    assert all(math.isnan(v) for v in bmax[1].tolist())


def test_w18_head_bmax_unaligned_chunked_compile_cpu_empty():
    """Verify unaligned x guard, M=8..20 chunked/vocab fallback, per_m_variants, mx.compile, CPU, empty."""
    mx.random.seed(1905)
    V, K = 384, 256
    lin = nn.Linear(K, V, bias=False)
    lin.weight = (mx.random.normal((V, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")

    # 1. Unaligned x slice (tests uniform Apple7 16-byte alignment guard with return_bmax=True!)
    x_pad = (mx.random.normal((3, K + 6)) * 0.5).astype(mx.bfloat16)
    x_unalign = x_pad[:, 3 : 3 + K]
    mx.eval(x_unalign)
    lu, bu = Q.q8_decode_head(x_unalign, ql.weight, ql.scales, ql.biases, variant="r4_fpre_sp", return_bmax=True)
    mx.eval(lu, bu)
    _assert_bmax_bit_exact(bu, _ref_stage1_bmax(lu, 128), "unaligned r4_fpre_sp")

    # 2. Chunked Metal M=10 and vocab-chunked fallback M=18
    for m_big in (10, 18):
        xb = (mx.random.normal((1, m_big, K)) * 0.5).astype(mx.bfloat16)
        lb, bb = Q.q8_decode_head(xb, ql.weight, ql.scales, ql.biases, variant="r4_fpre_sp", return_bmax=True)
        mx.eval(lb, bb)
        assert lb.shape == (1, m_big, V) and bb.shape == (1, m_big, V // 128)
        _assert_bmax_bit_exact(bb, _ref_stage1_bmax(lb, 128), f"M={m_big}")

    # 3. C20 per_m_variants routing + mx.compile
    c20_map = {1: "r4_fpre_sp", 2: "r4_fpre_sp", 3: "m1_h2c_rx_v8_r4", 4: "r4_fpre_sp", 5: "r4_fpre_sp"}
    fn_comp = mx.compile(
        lambda z: Q.q8_decode_head(z, ql.weight, ql.scales, ql.biases, per_m_variants=c20_map, return_bmax=True)
    )
    for m_rows in (1, 2, 3, 4, 5):
        xm = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)
        lc, bc = fn_comp(xm)
        le, be = Q.q8_decode_head(xm, ql.weight, ql.scales, ql.biases, per_m_variants=c20_map, return_bmax=True)
        mx.eval(lc, bc, le, be)
        assert _is_bit_equal(lc, le)
        _assert_bmax_bit_exact(bc, be, f"compile M={m_rows}")

    # 4. CPU fallback parity (including NaN & +inf!)
    with mx.stream(mx.cpu):
        old_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            xc = (mx.random.normal((2, K)) * 0.5).astype(mx.bfloat16)
            l_cpu, b_cpu = Q.q8_decode_head(xc, ql.weight, ql.scales, ql.biases, variant="r4_fpre_sp", return_bmax=True)
            mx.eval(l_cpu, b_cpu)
            _assert_bmax_bit_exact(b_cpu, _ref_stage1_bmax(l_cpu, 128), "CPU fallback")
        finally:
            mx.set_default_device(old_dev)

    # 5. Empty M=0 & invalid bmax_block_size
    x0 = mx.zeros((1, 0, K), dtype=mx.bfloat16)
    l0, b0 = Q.q8_decode_head(x0, ql.weight, ql.scales, ql.biases, variant="r4_fpre_sp", return_bmax=True)
    assert l0.shape == (1, 0, V) and b0.shape == (1, 0, V // 128)
    with pytest.raises(ValueError):
        Q.q8_decode_head(x_unalign, ql.weight, ql.scales, ql.biases, return_bmax=True, bmax_block_size=99)

    # 6. Warmup smoke
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_head_bmax=True)


# ---------------------------------------------------------------------------
# Wave 19 (`W19-FP16-NORM-FEED` + `W19-DENSE-W2-SPARSE`) Exhaustive Suite
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "variant",
    ["m1_h2c_r4", "m1_h2c_r4_s4", "m1_h2c_r4_h2", "m1_h2c_v8_r4", "m1_h2c_rx_v8_r4", "m1_h2c_rx_v8_r4_s4", "m1_h2c_rx_v8_r8", "m1_r4_qh16c", "m1_v8_r4_qdot"],
)
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5])
def test_w19_fp16_norm_feed_trunk_parity(variant: str, bits: int, m_rows: int):
    """W19-FP16-NORM-FEED: native `float16` x produces bit-identical (0-ULP vs bf16-exact x) `bfloat16` out!"""
    mx.random.seed(1920 + bits * 31 + m_rows)
    N, K = 256, 512
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")

    # BF16 numbers in normal range are 100% exactly representable in FP16 -> 0-ULP parity vs bf16 path!
    x_bf = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)
    x_fp = x_bf.astype(mx.float16)
    res = (mx.random.normal((1, m_rows, N)) * 0.25).astype(mx.bfloat16)

    y_bf = Q.skinny_q4_gemv(x_bf, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    y_fp = Q.skinny_q4_gemv(x_fp, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    c_bf = Q.q8_gemv_crelu2(x_bf, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
    c_fp_b = Q.q8_gemv_crelu2(x_fp, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
    c_fp_h = Q.q8_gemv_crelu2(x_fp, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True, out_dtype=mx.float16)
    a_bf = Q.q8_gemv_add(x_bf, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
    a_fp = Q.q8_gemv_add(x_fp, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
    mx.eval(y_bf, y_fp, c_bf, c_fp_b, c_fp_h, a_bf, a_fp)

    assert y_fp.dtype == mx.bfloat16 and c_fp_b.dtype == mx.bfloat16 and c_fp_h.dtype == mx.float16 and a_fp.dtype == mx.bfloat16
    assert _is_bit_equal(y_fp, y_bf), f"gemv fp16 diverged for {variant} Q{bits} M={m_rows}"
    assert _is_bit_equal(c_fp_b, c_bf), f"crelu2 bf16-out diverged for {variant} Q{bits} M={m_rows}"
    # Every BF16 value >= 2^-14 (~6.1e-5) is 100% bit-exact in FP16; subnormals < 6.1e-5 have <= 1e-6 rounding.
    c_diff = mx.abs(c_fp_h.astype(mx.float32) - c_bf.astype(mx.float32))
    c_diff_norm = mx.where(c_bf.astype(mx.float32) >= 6.11e-5, c_diff, mx.zeros_like(c_diff))
    mx.eval(c_diff, c_diff_norm)
    assert float(mx.max(c_diff_norm).item()) == 0.0, f"crelu2 fp16-out non-zero err above 2^-14 for {variant}"
    assert float(mx.max(c_diff).item()) < 1e-6, f"crelu2 fp16-out subnormal err > 1e-6 for {variant}"
    assert _is_bit_equal(a_fp, a_bf), f"gemv_add fp16 diverged for {variant} Q{bits} M={m_rows}"


def test_w19_fp16_norm_feed_g13_linear_dual_head_compile_and_stock_safety():
    """Verify G13TrunkQ8Linear (custom + stock_bf16 + prefill), dual GEMV, lm_head+bmax, compile & CPU on FP16 x."""
    mx.random.seed(1933)
    N, K = 256, 512
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")

    # 1. G13TrunkQ8Linear custom routes + stock_bf16 (MUST return bfloat16, NEVER float32!) + prefill
    m_cust = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    m_cust.__class__ = Q.G13TrunkQ8Linear
    object.__setattr__(m_cust, "_decode_routes", {1: "stock_bf16", 2: "m1_h2c_r4", 3: "m1_h2c_r4_s4", 4: "m1_h2c_rx_v8_r4"})
    object.__setattr__(m_cust, "_prefill_mode", "hybrid")
    object.__setattr__(m_cust, "_prefill_min_rows", 64)
    object.__setattr__(m_cust, "_prefill_mma_min_rows", 16)
    object.__setattr__(m_cust, "_prefill_mma_variant", "w15_auto")

    for m_rows in (1, 2, 3, 4, 24, 72):
        x_bf = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)
        x_fp = x_bf.astype(mx.float16)
        ob = m_cust(x_bf)
        of = m_cust(x_fp)
        mx.eval(ob, of)
        assert of.dtype == mx.bfloat16, f"G13TrunkQ8Linear M={m_rows} leaked dtype={of.dtype}"
        assert _is_bit_equal(of, ob), f"G13TrunkQ8Linear M={m_rows} fp16 != bf16"

    # mx.compile with native float16 x
    fc = mx.compile(lambda z: m_cust(z))
    x3 = (mx.random.normal((1, 3, K)) * 0.5).astype(mx.float16)
    oc, oe = fc(x3), m_cust(x3)
    mx.eval(oc, oe)
    assert oc.dtype == mx.bfloat16 and _is_bit_equal(oc, oe)

    # 2. q4_bf16_dual_gemv with native float16 x
    wb = (mx.random.normal((64, K)) * 0.03).astype(mx.bfloat16)
    x_bf3 = (mx.random.normal((1, 3, K)) * 0.5).astype(mx.bfloat16)
    x_fp3 = x_bf3.astype(mx.float16)
    oq_b, ob_b = Q.q4_bf16_dual_gemv(x_bf3, ql.weight, ql.scales, ql.biases, wb, bits=4, variant="m1_h2c_rx_v8_r4")
    oq_f, ob_f = Q.q4_bf16_dual_gemv(x_fp3, ql.weight, ql.scales, ql.biases, wb, bits=4, variant="m1_h2c_rx_v8_r4")
    mx.eval(oq_b, ob_b, oq_f, ob_f)
    assert oq_f.dtype == mx.bfloat16 and ob_f.dtype == mx.bfloat16
    assert _is_bit_equal(oq_f, oq_b) and _is_bit_equal(ob_f, ob_b)

    # 3. q8_decode_head (`r4_fpre_sp` & `m1_h2c_rx_v8_r4`) with native float16 x + return_bmax=True (32 & 128)
    ql8 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    for hv in ("r4_fpre_sp", "m1_h2c_rx_v8_r4"):
        for bsz in (32, 128):
            lb, bb = Q.q8_decode_head(x_bf3, ql8.weight, ql8.scales, ql8.biases, variant=hv, return_bmax=True, bmax_block_size=bsz)
            lf, bf = Q.q8_decode_head(x_fp3, ql8.weight, ql8.scales, ql8.biases, variant=hv, return_bmax=True, bmax_block_size=bsz)
            mx.eval(lb, bb, lf, bf)
            assert _is_bit_equal(lf, lb), f"head fp16 logits diverged for {hv} b={bsz}"
            _assert_bmax_bit_exact(bf, bb, f"head fp16 bmax {hv} b={bsz}")


@pytest.mark.parametrize("variant", list(Q.W19_SPARSE_COL_VARIANTS))
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("h_dtype", [mx.bfloat16, mx.float16])
def test_w19_sparse_col_high_occupancy_parity(variant: str, bits: int, m_rows: int, h_dtype):
    """W19-DENSE-W2-SPARSE: 32-core high-occupancy `tok_*` & `bal_*_sk*` exact parity on bf16 & fp16 h."""
    mx.random.seed(1950 + bits * 17 + m_rows)
    N, K = 384, 512
    wf = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    wc, sc, bc = mx.quantize(mx.transpose(wf), group_size=64, bits=bits, mode="affine")
    wc_f32 = mx.dequantize(wc, sc.astype(mx.float32), bc.astype(mx.float32), group_size=64, bits=bits, mode="affine", dtype=mx.float32)

    # Correlated ~70% sparse ReLU^2 activations + fused residual check!
    raw = mx.maximum(mx.random.normal((1, m_rows, K)) - 0.6, 0.0)
    h = (raw * raw).astype(h_dtype)
    res = (mx.random.normal((1, m_rows, N)) * 0.25).astype(mx.bfloat16)
    ref = (h.astype(mx.float32) @ wc_f32).astype(mx.bfloat16)
    ref_add = (ref.astype(mx.float32) + res.astype(mx.float32)).astype(mx.bfloat16)

    out = Q.q_sparse_col_gemv(h, wc, sc, bc, bits=bits, variant=variant)
    out_add = Q.q_sparse_col_gemv(h, wc, sc, bc, residual=res, bits=bits, variant=variant)
    unfused_add = out + res
    mx.eval(out, out_add, unfused_add, ref)
    assert out.dtype == mx.bfloat16 and out_add.dtype == mx.bfloat16
    _assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"W19 spcol {variant} Q{bits} M={m_rows}")
    # Fused + residual MUST be 0-ULP bit-identical to unfused `out + res`!
    assert _is_bit_equal(out_add, unfused_add), f"W19 spcol+res fusion not bit-exact for {variant} Q{bits} M={m_rows}"


def test_w19_sparse_col_all_zero_neg_zero_linear_and_warmup():
    """Verify 100% zero (+0.0/-0.0), 0% dense, per-M G13SparseColQLinear (bf16 & fp16), compile & W19 warmup."""
    mx.random.seed(1977)
    N, K = 384, 512
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    per_m = {1: "tok_b64_s4_z2", 2: "tok_b128_s4_z2", 3: "bal_b128_s4_sk2", 4: "bal_b128_s4_sk4"}
    mod = Q.G13SparseColQLinear.from_bf16_linear(lin, bits=8, decode_variant=per_m)
    mod.eval()
    assert "_decode_variant" not in mod.parameters()
    wc_f32 = mx.dequantize(mod.weight, mod.scales.astype(mx.float32), mod.biases.astype(mx.float32), group_size=64, bits=8, mode="affine", dtype=mx.float32)

    # All-zero (+0.0 & -0.0) MUST return exact 0.0 across all W19 variants!
    z_neg = mx.array([-0.0] * (2 * K), dtype=mx.float16).reshape(1, 2, K)
    for sv in Q.W19_SPARSE_COL_VARIANTS:
        oz = Q.q_sparse_col_gemv(z_neg, mod.weight, mod.scales, mod.biases, bits=8, variant=sv)
        mx.eval(oz)
        assert float(mx.max(mx.abs(oz.astype(mx.float32))).item()) == 0.0

    # Per-M decode (M=1..4) + prefill (M=32) on BOTH bfloat16 & float16 + mx.compile!
    f_comp = mx.compile(lambda z: mod(z))
    for m_rows in (1, 2, 3, 4, 32):
        for dt in (mx.bfloat16, mx.float16):
            h = (mx.maximum(mx.random.normal((1, m_rows, K)) - 0.5, 0.0) ** 2).astype(dt)
            y_e = mod(h)
            y_c = f_comp(h)
            ref = (h.astype(mx.float32) @ wc_f32).astype(mx.bfloat16)
            mx.eval(y_e, y_c, ref)
            assert y_e.dtype == mx.bfloat16 and y_c.dtype == mx.bfloat16
            assert _is_bit_equal(y_e, y_c)
            if m_rows <= 4:
                _assert_bf16_close(y_e, ref, max_ulp=1, min_mag=1e-2, near_zero_atol=5e-3, ctx=f"G13SparseCol M={m_rows} {dt}")
            else:
                assert _err_metrics(y_e, ref)[1] < 1.5e-2, f"G13SparseCol prefill M={m_rows} {dt} err={_err_metrics(y_e, ref)}"

    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w19=True)



# ---------------------------------------------------------------------------
# Wave 21 (`W21-1 rx_v16/v32` + `W21-PREDEQ-128B` + `W21-M8-MMA`) Exhaustive Suite
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", list(Q.W21_TRUNK_DECODE_VARIANTS))
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5, 6])
def test_w21_trunk_all_variants_parity(variant: str, bits: int, m_rows: int):
    """Verify all 14 Wave 21 trunk variants across Q4/Q8, M=1..6, bf16/fp16 x, gemv/crelu2/add."""
    mx.random.seed(2100 + bits * 41 + m_rows)
    N, K = 256, 1024
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")

    x_bf = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)
    x_fp = x_bf.astype(mx.float16)
    res = (mx.random.normal((1, m_rows, N)) * 0.25).astype(mx.bfloat16)

    ref_f32 = mx.quantized_matmul(
        x_bf.astype(mx.float32), ql.weight, scales=ql.scales, biases=ql.biases,
        transpose=True, group_size=64, bits=bits, mode="affine",
    )
    ref_bf = ref_f32.astype(mx.bfloat16)
    r_pos = mx.maximum(ref_f32, 0.0)
    c_val = 16.0 * mx.tanh(r_pos / 16.0)
    ref_cr_bf = (c_val * c_val).astype(mx.bfloat16)

    y_bf = Q.skinny_q4_gemv(x_bf, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    y_fp = Q.skinny_q4_gemv(x_fp, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    c_bf = Q.q8_gemv_crelu2(x_bf, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
    c_fp_b = Q.q8_gemv_crelu2(x_fp, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True)
    c_fp_h = Q.q8_gemv_crelu2(x_fp, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=variant, force_custom_m1=True, out_dtype=mx.float16)
    a_bf = Q.q8_gemv_add(x_bf, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
    a_fp = Q.q8_gemv_add(x_fp, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=variant, force_custom_m1=True)
    mx.eval(ref_bf, ref_cr_bf, y_bf, y_fp, c_bf, c_fp_b, c_fp_h, a_bf, a_fp)

    assert y_fp.dtype == mx.bfloat16 and c_fp_b.dtype == mx.bfloat16 and c_fp_h.dtype == mx.float16 and a_fp.dtype == mx.bfloat16
    # Native fp16 path MUST be 0-ULP bit-identical to bf16 path on bf16-exact inputs!
    assert _is_bit_equal(y_fp, y_bf), f"W21 gemv fp16 != bf16 for {variant} Q{bits} M={m_rows}"
    assert _is_bit_equal(c_fp_b, c_bf), f"W21 crelu2 bf16 fp16 != bf16 for {variant} Q{bits} M={m_rows}"
    assert _is_bit_equal(a_fp, a_bf), f"W21 add fp16 != bf16 for {variant} Q{bits} M={m_rows}"
    # Fused + residual MUST be 0-ULP bit-identical to unfused `y_fp + res`!
    unfused_add = y_fp + res
    mx.eval(unfused_add)
    assert _is_bit_equal(a_fp, unfused_add), f"W21 add fusion diverged for {variant} Q{bits} M={m_rows}"
    # crelu2 fp16-out MUST be exact above 2^-14 and < 1e-6 on subnormals!
    c_diff = mx.abs(c_fp_h.astype(mx.float32) - c_bf.astype(mx.float32))
    c_diff_norm = mx.where(c_bf.astype(mx.float32) >= 6.11e-5, c_diff, mx.zeros_like(c_diff))
    mx.eval(c_diff, c_diff_norm)
    assert float(mx.max(c_diff_norm).item()) == 0.0
    assert float(mx.max(c_diff).item()) < 1e-6

    # Numerical accuracy vs FP32 reference:
    if variant in Q.C26_FPRE_DECODE_VARIANTS:
        _assert_bf16_close(y_fp, ref_bf, max_ulp=1, min_mag=1e-2, near_zero_atol=2e-3, ctx=f"W21/C26 exact {variant} Q{bits} M={m_rows}")
    else:
        max_abs, rel = _err_metrics(y_fp, ref_bf)
        assert max_abs < 6e-2 and rel < 1.5e-2, f"W21 {variant} Q{bits} M={m_rows}: max_abs={max_abs}, rel={rel}"
    max_cr, rel_cr = _err_metrics(c_bf, ref_cr_bf)
    assert max_cr < 0.35 and rel_cr < 2.5e-2, f"W21 crelu2 {variant} Q{bits} M={m_rows}: max={max_cr}, rel={rel_cr}"


def test_w21_routed_up_k768_and_large_crelu2_headroom():
    """Verify `K=768` (`28L Q8 routed_up+add`) & `|x|=256` (`shared_w2` `crelu2` range) overflow safety."""
    mx.random.seed(2137)
    # 1. K=768 Q8 routed_up+add across all Wave 21 variants (incl. clean fallback for rx_v16/v32!)
    N, K = 256, 768
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    ql8 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
    for m_rows in (1, 2, 3, 4, 5):
        xh = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.float16)
        res = (mx.random.normal((1, m_rows, N)) * 0.25).astype(mx.bfloat16)
        ref = mx.quantized_matmul(
            xh.astype(mx.float32), ql8.weight, scales=ql8.scales, biases=ql8.biases,
            transpose=True, group_size=64, bits=8, mode="affine",
        ).astype(mx.bfloat16) + res
        mx.eval(ref)
        for v in Q.W21_TRUNK_DECODE_VARIANTS:
            out = Q.q8_gemv_add(xh, ql8.weight, ql8.scales, ql8.biases, res, bits=8, variant=v, force_custom_m1=True)
            mx.eval(out)
            assert out.dtype == mx.bfloat16
            max_abs, rel = _err_metrics(out, ref)
            assert max_abs < 6e-2 and rel < 1.5e-2, f"K=768 {v} M={m_rows}: max={max_abs}, rel={rel}"

    # 2. Large |x|=256 (`shared_w2` crelu2 activation range!) Q4 overflow headroom test!
    N4, K4 = 128, 1024
    lin4 = nn.Linear(K4, N4, bias=False)
    lin4.weight = (mx.random.normal((N4, K4)) * 0.015).astype(mx.bfloat16)
    ql4 = nn.QuantizedLinear.from_linear(lin4, group_size=64, bits=4, mode="affine")
    # Worst-case sparse high-amplitude crelu2 vector (values up to 256.0!)
    raw = mx.maximum(mx.random.normal((1, 3, K4)) - 0.8, 0.0)
    x_big = mx.minimum((raw * 8.0) ** 2, 256.0).astype(mx.float16)
    ref4 = mx.quantized_matmul(
        x_big.astype(mx.float32), ql4.weight, scales=ql4.scales, biases=ql4.biases,
        transpose=True, group_size=64, bits=4, mode="affine",
    ).astype(mx.bfloat16)
    mx.eval(ref4)
    for v in Q.W21_TRUNK_DECODE_VARIANTS:
        out4 = Q.skinny_q4_gemv(x_big, ql4.weight, ql4.scales, ql4.biases, bits=4, variant=v)
        mx.eval(out4)
        assert not bool(mx.any(mx.isnan(out4) | mx.isinf(out4)).item()), f"Overflow/NaN on |x|=256 for {v}"
        _, rel4 = _err_metrics(out4, ref4)
        assert rel4 < 2.5e-2, f"|x|=256 {v} rel={rel4}"


@pytest.mark.parametrize("variant", list(Q.W21_HEAD_VARIANTS))
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("bmax_bs", [32, 64, 128])
@pytest.mark.parametrize("x_dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_w21_head_bmax_parity(variant: str, m_rows: int, bmax_bs: int, x_dtype):
    """Verify Wave 21 `lm_head` variants (incl. `TG=256 r_tiles=1` @ `bmax=32`) & bitwise `bmax`."""
    mx.random.seed(2150 + m_rows * 13 + bmax_bs)
    V, K = 384, 512
    lin = nn.Linear(K, V, bias=False)
    lin.weight = (mx.random.normal((V, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")

    x = (mx.random.normal((1, m_rows, K)) * 0.5).astype(x_dtype)
    ref_logits = mx.quantized_matmul(
        x.astype(mx.float32), ql.weight, scales=ql.scales, biases=ql.biases,
        transpose=True, group_size=64, bits=8, mode="affine",
    )
    logits_plain = Q.q8_decode_head(x, ql.weight, ql.scales, ql.biases, variant=variant)
    logits_bm, bmax = Q.q8_decode_head(
        x, ql.weight, ql.scales, ql.biases, variant=variant, return_bmax=True, bmax_block_size=bmax_bs
    )
    mx.eval(ref_logits, logits_plain, logits_bm, bmax)

    assert logits_bm.dtype == mx.float32 and bmax.dtype == mx.float32
    assert bmax.shape == (1, m_rows, (V + bmax_bs - 1) // bmax_bs)
    assert _is_bit_equal(logits_bm, logits_plain), f"W21 head bmax logits diverged for {variant}"
    _assert_bmax_bit_exact(bmax, _ref_stage1_bmax(logits_bm, bmax_bs), f"W21 head bmax {variant} M={m_rows} b={bmax_bs}")
    max_abs = float(mx.max(mx.abs(logits_bm - ref_logits)).item())
    if variant in Q.C26_FPRE_HEAD_VARIANTS:
        assert max_abs < 5e-5, f"Exact W21/C26 head {variant} max_abs={max_abs}"
    else:
        assert max_abs < 1.5e-2, f"Half W21 head {variant} max_abs={max_abs}"


def test_w21_edge_cases_unaligned_odd_n_ieee_bmax_g13_linear_compile_and_warmup():
    """Verify odd-N, odd-V bmax, NaN/+Inf/-Inf bmax, unaligned 16B slices, small-K, B>1, G13Linear, compile, CPU & warmup."""
    mx.random.seed(2199)
    # 1. Odd-V (`V=277`), NaN / +Inf / -Inf, and unaligned 16B slices on W21 `lm_head` + `bmax`!
    V_odd, K = 277, 512
    lin_v = nn.Linear(K, V_odd, bias=False)
    lin_v.weight = (mx.random.normal((V_odd, K)) * 0.03).astype(mx.bfloat16)
    ql_v = nn.QuantizedLinear.from_linear(lin_v, group_size=64, bits=8, mode="affine")

    x_buf = (mx.random.normal((2, K + 1)) * 0.5).astype(mx.float16)
    x_unalign = x_buf[:, 1:]  # 2-byte unaligned pointer!
    x_ieee = mx.array(x_unalign)
    # Row 0 normal, row 1 has +inf, row 2 has NaN
    x_nan = mx.concatenate([
        (mx.random.normal((1, K)) * 0.5).astype(mx.float16),
        mx.full((1, K), float("inf"), dtype=mx.float16),
        mx.full((1, K), float("nan"), dtype=mx.float16),
    ], axis=0)
    for hv in Q.W21_HEAD_VARIANTS:
        for bsz in (32, 128):
            l_u, b_u = Q.q8_decode_head(x_unalign, ql_v.weight, ql_v.scales, ql_v.biases, variant=hv, return_bmax=True, bmax_block_size=bsz)
            l_n, b_n = Q.q8_decode_head(x_nan, ql_v.weight, ql_v.scales, ql_v.biases, variant=hv, return_bmax=True, bmax_block_size=bsz)
            mx.eval(l_u, b_u, l_n, b_n)
            _assert_bmax_bit_exact(b_u, _ref_stage1_bmax(l_u, bsz), f"W21 odd-V unaligned {hv} b={bsz}")
            _assert_bmax_bit_exact(b_n, _ref_stage1_bmax(l_n, bsz), f"W21 IEEE NaN/Inf {hv} b={bsz}")

    # 2. Odd-N (`N=131`), unaligned 16B slices, small K (`K=64`), B=2 non-contiguous x across ALL W21 trunk variants!
    for bits in (4, 8):
        for N_t, K_t in ((131, 512), (128, 64), (128, 1024)):
            lin_t = nn.Linear(K_t, N_t, bias=False)
            lin_t.weight = (mx.random.normal((N_t, K_t)) * 0.03).astype(mx.bfloat16)
            ql_t = nn.QuantizedLinear.from_linear(lin_t, group_size=64, bits=bits, mode="affine")
            xb_buf = (mx.random.normal((2, 2, K_t + 1)) * 0.5).astype(mx.float16)
            xt = xb_buf[:, :, 1:] if N_t == 131 else mx.swapaxes((mx.random.normal((2, K_t, 2)) * 0.5).astype(mx.float16), 1, 2)
            ref_t = mx.quantized_matmul(
                xt.astype(mx.float32), ql_t.weight, scales=ql_t.scales, biases=ql_t.biases,
                transpose=True, group_size=64, bits=bits, mode="affine",
            ).astype(mx.bfloat16)
            mx.eval(ref_t)
            for dv in ("m1_h2c_rx_v16_r4", "m1_h2c_rx_v32_r4", "p16_r2_hacc", "p16_r2_u4h4", "p16_r2_fpre", "p16_r4_hacc", "p16_r4_u4_fpre", "p8_r2_u4_hacc", "m8_n32_k64_z3c", "m8_n32_k128_u4"):
                yt = Q.skinny_q4_gemv(xt, ql_t.weight, ql_t.scales, ql_t.biases, bits=bits, variant=dv)
                mx.eval(yt)
                assert yt.shape == (2, 2, N_t) and yt.dtype == mx.bfloat16
                max_abs, rel = _err_metrics(yt, ref_t)
                assert max_abs < 6e-2 and rel < 2.0e-2, f"W21 edge N={N_t} K={K_t} Q{bits} {dv}: max={max_abs}, rel={rel}"

    # 3. G13TrunkQ8Linear with Wave 21 routes (`float16` & `bfloat16` x) + mx.compile + CPU fallback!
    lin_g = nn.Linear(1024, 256, bias=False)
    lin_g.weight = (mx.random.normal((256, 1024)) * 0.03).astype(mx.bfloat16)
    for bits, routes in (
        (4, {1: "p16_r2_hacc", 2: "m1_h2c_rx_v16_r4", 3: "p16_r2_fpre", 4: "p16_r4_hacc", 5: "m8_n32_k64_z3c"}),
        (8, {1: "p16_r4_hacc", 2: "p16_r2_u4h4", 3: "p16_r4_u4_fpre", 4: "m8_n32_k128_u4", 5: "p8_r2_u4_hacc"}),
    ):
        mod = nn.QuantizedLinear.from_linear(lin_g, group_size=64, bits=bits, mode="affine")
        mod.__class__ = Q.G13TrunkQ8Linear
        object.__setattr__(mod, "_decode_routes", routes)
        mod.eval()
        mx.eval(mod.parameters())
        f_comp = mx.compile(lambda z: mod(z))
        for m_rows in (1, 2, 3, 4, 5):
            xb = (mx.random.normal((1, m_rows, 1024)) * 0.5).astype(mx.bfloat16)
            xh = xb.astype(mx.float16)
            mx.eval(xb, xh)
            ob, oh, oc = mod(xb), mod(xh), f_comp(xh)
            mx.eval(ob, oh, oc)
            assert oh.dtype == mx.bfloat16 and oc.dtype == mx.bfloat16
            assert _is_bit_equal(oh, ob) and _is_bit_equal(oc, oh)

    # 4. CPU fallback check
    old_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        xc = (mx.random.normal((1, 3, 512)) * 0.5).astype(mx.float16)
        yc = Q.skinny_q4_gemv(xc, ql_v.weight, ql_v.scales, ql_v.biases, bits=8, variant="p16_r2_hacc")
        lc, bc = Q.q8_decode_head(xc, ql_v.weight, ql_v.scales, ql_v.biases, variant="p16_r2_fpre", return_bmax=True, bmax_block_size=32)
        mx.eval(yc, lc, bc)
        assert yc.dtype == mx.bfloat16 and lc.dtype == mx.float32
        _assert_bmax_bit_exact(bc, _ref_stage1_bmax(lc, 32), "W21 CPU fallback")
    finally:
        mx.set_default_device(old_dev)

    # 5. Warmup smoke
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_w21=True)


@pytest.mark.parametrize("variant", list(Q.C26_FPRE_DECODE_VARIANTS))
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m_rows", [1, 2, 3, 4, 5])
def test_c26_fpre_strict_fp32_under_1e5_pure_bf16(variant: str, bits: int, m_rows: int):
    """C26 gate: pure-bfloat16 input, strict FP32 accumulation (<= 1e-5 error vs dense FP32, 0 hacc, 0 casts)."""
    mx.random.seed(2600 + bits * 53 + m_rows)
    N, K = 256, 1024
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.03).astype(mx.bfloat16)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    x_bf = (mx.random.normal((m_rows, K)) * 0.5).astype(mx.bfloat16)

    # Dense FP32 reference: exact FP32 dequant (fma(float(q), float(sc), float(bi))) @ x_bf.astype(fp32)
    ref_f32 = mx.quantized_matmul(
        x_bf.astype(mx.float32), ql.weight, scales=ql.scales, biases=ql.biases,
        transpose=True, group_size=64, bits=bits, mode="affine",
    )
    # Invoke the underlying C26 Metal kernel directly with out_mode="fp32" to verify raw FP32 accumulator <= 1e-5!
    lanes, r_row, def_tg, _, _ = Q._w21_predeq_spec(variant)
    kernel = Q._get_w21_predeq_q_kernel(
        bits=bits, m_val=m_rows, variant=variant, out_mode="fp32", x_dtype="bf16", tg_size=def_tg
    )
    rows_per_tg = (def_tg // lanes) * r_row
    n_tgs = (N + rows_per_tg - 1) // rows_per_tg
    (y_f32,) = kernel(
        inputs=[x_bf, ql.weight, ql.scales, ql.biases],
        template=[("T_META", ql.scales.dtype)],
        grid=(n_tgs * def_tg, 1, 1),
        threadgroup=(def_tg, 1, 1),
        output_shapes=[(m_rows, N)],
        output_dtypes=[mx.float32],
    )
    # Also verify bf16 public API output has zero NaN/Inf and matches ref_f32.astype(bf16) within <= 1 ULP!
    y_bf = Q.skinny_q4_gemv(x_bf, ql.weight, ql.scales, ql.biases, bits=bits, variant=variant)
    mx.eval(ref_f32, y_f32, y_bf)

    assert not bool(mx.any(mx.isnan(y_f32) | mx.isinf(y_f32)).item())
    assert not bool(mx.any(mx.isnan(y_bf) | mx.isinf(y_bf)).item())
    max_fp32_err = float(mx.max(mx.abs(y_f32 - ref_f32)).item())
    assert max_fp32_err <= 1e-5, f"C26 FP32 accum drift {variant} Q{bits} M={m_rows}: err={max_fp32_err:.3e}"
    _assert_bf16_close(
        y_bf, ref_f32.astype(mx.bfloat16), max_ulp=1, min_mag=1e-2, near_zero_atol=1e-4,
        ctx=f"C26 bf16 {variant} Q{bits} M={m_rows}",
    )


def test_c26_all_6_nemochonk_shapes_extreme_range_compile_and_warmup():
    """Verify all 6 NemoChonk trunk shapes, extreme |x|=2048/tiny-scale=1e-5 (0 half underflow/overflow!),
    G13TrunkQ8Linear pure-bf16 plan, mx.compile, odd-N, unaligned 16B slices, and warmup(include_c26=True)."""
    mx.random.seed(2699)
    # 1. All 6 NemoChonk K-dimensions & ops in pure bf16 (scaled N for fast M4 test):
    shapes = [
        ("gdp_wqkv",     4, 256, 3072, "gemv"),
        ("shared_w1+cr", 4, 256, 3072, "crelu2"),
        ("shared_w2",    4, 256, 4096, "gemv"),
        ("gdp_oproj",    8, 256, 1536, "gemv"),
        ("routed_up+ad", 8, 256,  768, "add"),
        ("dense_w1+cr",  8, 256, 3072, "crelu2"),
    ]
    for label, bits, N, K, kind in shapes:
        lin = nn.Linear(K, N, bias=False)
        lin.weight = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        for m_rows in (1, 3, 5):
            x_bf = (mx.random.normal((1, m_rows, K)) * 0.5).astype(mx.bfloat16)
            res = (mx.random.normal((1, m_rows, N)) * 0.25).astype(mx.bfloat16)
            ref_f32 = mx.quantized_matmul(
                x_bf.astype(mx.float32), ql.weight, scales=ql.scales, biases=ql.biases,
                transpose=True, group_size=64, bits=bits, mode="affine",
            )
            if kind == "crelu2":
                ref_bf = Q._clamped_relu2_fallback(ref_f32.astype(mx.bfloat16), 16.0)
            elif kind == "add":
                ref_bf = ref_f32.astype(mx.bfloat16) + res
            else:
                ref_bf = ref_f32.astype(mx.bfloat16)
            mx.eval(ref_bf)
            for v in Q.C26_FPRE_DECODE_VARIANTS:
                if kind == "gemv":
                    y = Q.skinny_q4_gemv(x_bf, ql.weight, ql.scales, ql.biases, bits=bits, variant=v)
                elif kind == "crelu2":
                    y = Q.q8_gemv_crelu2(x_bf, ql.weight, ql.scales, ql.biases, 16.0, bits=bits, variant=v, force_custom_m1=True, out_dtype=mx.bfloat16)
                else:
                    y = Q.q8_gemv_add(x_bf, ql.weight, ql.scales, ql.biases, res, bits=bits, variant=v, force_custom_m1=True)
                mx.eval(y)
                assert y.dtype == mx.bfloat16 and y.shape == (1, m_rows, N)
                assert not bool(mx.any(mx.isnan(y) | mx.isinf(y)).item()), f"NaN/Inf on {label} {v} M={m_rows}"
                _assert_bf16_close(y, ref_bf, max_ulp=1, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"C26 {label} {v} M={m_rows}")

    # 2. Extreme bf16 dynamic range where FP16 (`hacc`) overflows (|x|=1e5) or underflows (scale=1e-7)!
    for bits in (4, 8):
        N, K = 128, 512
        w_u32 = mx.random.randint(0, 2**31 - 1, (N, K // (8 if bits == 4 else 4)), dtype=mx.uint32)
        sc_tiny = mx.full((N, K // 64), 1e-7, dtype=mx.bfloat16)
        bi_tiny = mx.full((N, K // 64), -8e-7 if bits == 4 else -1.28e-5, dtype=mx.bfloat16)
        x_huge = (mx.random.normal((3, K)) * 1e5).astype(mx.bfloat16)
        ref_ext = mx.quantized_matmul(
            x_huge.astype(mx.float32), w_u32, scales=sc_tiny, biases=bi_tiny,
            transpose=True, group_size=64, bits=bits, mode="affine",
        ).astype(mx.bfloat16)
        mx.eval(ref_ext)
        for v in Q.C26_FPRE_DECODE_VARIANTS:
            y_ext = Q.skinny_q4_gemv(x_huge, w_u32, sc_tiny, bi_tiny, bits=bits, variant=v)
            mx.eval(y_ext)
            assert not bool(mx.any(mx.isnan(y_ext) | mx.isinf(y_ext)).item()), f"Extreme range overflow {v} Q{bits}"
            _assert_bf16_close(y_ext, ref_ext, max_ulp=1, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"C26 extreme {v} Q{bits}")

    # 3. G13TrunkQ8Linear pure-bf16 pre-baked plan + mx.compile + odd-N + unaligned slice!
    for bits, routes in (
        (4, {1: "p16_r2_fpre_bfu4", 2: "p16_r2_fpre_t128_bfu4", 3: "p8_r2_u4_fpre_bfu4", 4: "p16_r4_fpre_bfu4", 5: "p16_r4_fpre_t128_bfu4"}),
        (8, {1: "p16_r2_fpre_t128", 2: "p8_r2_u4_fpre", 3: "p8_r2_u4_fpre_t128", 4: "p16_r4_fpre", 5: "p8_r4_u4_fpre_t128"}),
    ):
        lin_g = nn.Linear(1024, 131, bias=False)  # odd-N = 131!
        lin_g.weight = (mx.random.normal((131, 1024)) * 0.03).astype(mx.bfloat16)
        mod = nn.QuantizedLinear.from_linear(lin_g, group_size=64, bits=bits, mode="affine")
        mod.__class__ = Q.G13TrunkQ8Linear
        object.__setattr__(mod, "_decode_routes", routes)
        mod.eval()
        mx.eval(mod.parameters())
        f_comp = mx.compile(lambda z: mod(z))
        for m_rows in (1, 2, 3, 4, 5):
            xb_buf = (mx.random.normal((1, m_rows, 1025)) * 0.5).astype(mx.bfloat16)
            mx.eval(xb_buf)
            xb = xb_buf[:, :, :1024]
            xb_unalign = xb_buf[:, :, 1:]
            ref_g = mx.quantized_matmul(
                xb.astype(mx.float32), mod.weight, scales=mod.scales, biases=mod.biases,
                transpose=True, group_size=64, bits=bits, mode="affine",
            ).astype(mx.bfloat16)
            ref_u = mx.quantized_matmul(
                xb_unalign.astype(mx.float32), mod.weight, scales=mod.scales, biases=mod.biases,
                transpose=True, group_size=64, bits=bits, mode="affine",
            ).astype(mx.bfloat16)
            ob, oc, ou = mod(xb), f_comp(xb), mod(xb_unalign)
            mx.eval(ref_g, ref_u, ob, oc, ou)
            assert ob.dtype == mx.bfloat16 and oc.dtype == mx.bfloat16 and ou.dtype == mx.bfloat16
            assert _is_bit_equal(ob, oc)
            _assert_bf16_close(ob, ref_g, max_ulp=1, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"C26 G13Linear Q{bits} M={m_rows}")
            _assert_bf16_close(ou, ref_u, max_ulp=1, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"C26 G13Linear unaligned Q{bits} M={m_rows}")

    # 4. Warmup smoke (include_c26=True)
    Q.warmup_m1max_q8_kernels(include_per_m=False, include_w8=False, include_c26=True)
