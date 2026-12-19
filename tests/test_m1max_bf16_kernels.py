# SPDX-License-Identifier: Apache-2.0
"""Exhaustive parity, edge-case, zero-recompile, memory & mx.compile test suite
for `_m1max_bf16_kernels.py` against reference `omlx/patches/mistral_large5/` math.
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_bf16_kernels as K

# ---------------------------------------------------------------------------
# Reference implementations verbatim from omlx/patches/mistral_large5/kernels.py
# ---------------------------------------------------------------------------
_REF_WIDE_WRITE_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    if (tid < S && S <= 8) {
        const float mf = max_forget[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= N || col >= D) return;

    const float u = float(update[row * D + col]);
    const uint base = row * S * D + col;
    if (S <= 8) {
        for (uint s = 0; s < S; ++s) {
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
        }
    } else {
        const float mf = max_forget[0];
        for (uint s = 0; s < S; ++s) {
            float w = 2.0f / (1.0f + exp(-write_logit[s]));
            float ret = 1.0f - mf / (1.0f + exp(retention_logit[s]));
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w, x * ret));
        }
    }
"""

_REF_WIDE_READ_RMS_1P_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        float rl = read_logit[s];
        factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
    }

    const uint base = row * S * D;
    float m_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) sg_sums[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out[out_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""

_REF_WIDE_READ2_RMS_1P_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float m1_buf[16];
    float m2_buf[16];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        m1_buf[k] = c1;
        m2_buf[k] = c2;
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) { sg1[tid >> 5] = s1; sg2[tid >> 5] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg1[0];
    float inv2 = sg2[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out1[out_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
    }
"""

_REF_K_WW = mx.fast.metal_kernel(
    "ref_ml5_wide_write",
    ["streams", "update", "write_logit", "retention_logit", "max_forget"],
    ["out"],
    _REF_WIDE_WRITE_SOURCE,
)
_REF_K_WR1 = mx.fast.metal_kernel(
    "ref_ml5_wide_read1",
    ["streams", "read_logit", "weight", "eps"],
    ["out"],
    _REF_WIDE_READ_RMS_1P_SOURCE,
)
_REF_K_WR2 = mx.fast.metal_kernel(
    "ref_ml5_wide_read2",
    ["streams", "read_logit1", "weight1", "read_logit2", "weight2", "eps"],
    ["out1", "out2"],
    _REF_WIDE_READ2_RMS_1P_SOURCE,
)


def ref_ml5_wide_write(streams, update, write_logit, retention_logit, max_forget):
    b, t, s, d = streams.shape
    n = b * t
    tg_x = min(256, d)
    grid_x = ((d + tg_x - 1) // tg_x) * tg_x
    (out,) = _REF_K_WW(
        inputs=[
            mx.contiguous(streams.reshape(n, s, d)),
            mx.contiguous(update.reshape(n, d)),
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([float(max_forget)], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(grid_x, n, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n, s, d)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(b, t, s, d)


def ref_ml5_wide_read_rms(streams, read_logit, weight, eps):
    b, t, s, d = streams.shape
    n = b * t
    (out,) = _REF_K_WR1(
        inputs=[
            mx.contiguous(streams.reshape(n, s, d)),
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([float(eps)], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, d)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(b, t, d)


def ref_ml5_wide_read2_rms(streams, rl1, w1, rl2, w2, eps):
    b, t, s, d = streams.shape
    n = b * t
    o1, o2 = _REF_K_WR2(
        inputs=[
            mx.contiguous(streams.reshape(n, s, d)),
            mx.contiguous(rl1.astype(mx.float32)),
            mx.contiguous(w1),
            mx.contiguous(rl2.astype(mx.float32)),
            mx.contiguous(w2),
            mx.array([float(eps)], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, d), (n, d)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    return o1.reshape(b, t, d), o2.reshape(b, t, d)


def ref_clamped_relu2_mlx(x: mx.array, clamp_scale: float) -> mx.array:
    clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(x.dtype)
    relu = mx.maximum(clamped, 0)
    return relu * relu


def err_metrics(actual: mx.array, expected: mx.array) -> tuple[float, float]:
    a = actual.astype(mx.float32)
    e = expected.astype(mx.float32)
    diff = mx.abs(a - e)
    max_abs = mx.max(diff).item()
    denom = mx.maximum(mx.max(mx.abs(e)), mx.array(1e-6, dtype=mx.float32)).item()
    rel = max_abs / denom
    return max_abs, rel


def max_bf16_ulp(actual: mx.array, expected: mx.array, *, min_mag: float = 0.0) -> int:
    """Max BF16 ULP distance across elements with |expected| >= min_mag."""
    assert actual.dtype == mx.bfloat16 and expected.dtype == mx.bfloat16
    a_bits = actual.view(mx.uint16).astype(mx.int32)
    e_bits = expected.view(mx.uint16).astype(mx.int32)
    a_ord = mx.where(a_bits < 0x8000, a_bits + 0x8000, 0x10000 - a_bits)
    e_ord = mx.where(e_bits < 0x8000, e_bits + 0x8000, 0x10000 - e_bits)
    ulps = mx.abs(a_ord - e_ord)
    if min_mag > 0.0:
        mask = mx.abs(expected.astype(mx.float32)) >= min_mag
        ulps = mx.where(mask, ulps, mx.zeros_like(ulps))
    return int(mx.max(ulps).item())


def assert_bf16_close(
    actual: mx.array,
    expected: mx.array,
    *,
    max_ulp: int = 1,
    min_mag: float = 1e-3,
    near_zero_atol: float = 1e-4,
    ctx: str = "",
) -> None:
    """Assert strict BF16 parity: <= max_ulp for |expected| >= min_mag, and <= near_zero_atol near 0."""
    ulp = max_bf16_ulp(actual, expected, min_mag=min_mag)
    near_zero = mx.abs(expected.astype(mx.float32)) < min_mag
    nz_diff = mx.where(
        near_zero,
        mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)),
        mx.array(0.0, dtype=mx.float32),
    )
    nz_max = float(mx.max(nz_diff).item())
    max_abs, rel = err_metrics(actual, expected)
    assert ulp <= max_ulp, f"{ctx}: ulp(|val|>={min_mag})={ulp} > {max_ulp} (max_abs={max_abs:.2e}, rel={rel:.2e})"
    assert nz_max <= near_zero_atol, f"{ctx}: near-zero max_abs={nz_max:.2e} > {near_zero_atol}"


def is_bit_equal(a: mx.array, b: mx.array) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    return bool(mx.array_equal(mx.contiguous(a).view(mx.uint8), mx.contiguous(b).view(mx.uint8)).item())


# ---------------------------------------------------------------------------
# 1. H1 — bf16_decode_head parity, shapes, dtypes, M=1..6, B=1,2,4 & full vocab
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("x_dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_bf16_decode_head_bt_grid(B, T, x_dtype):
    mx.random.seed(100 + B * 17 + T)
    V, K_dim = 2048, 3072
    W = (mx.random.normal((V, K_dim)) * 0.02).astype(mx.bfloat16)
    x = (mx.random.normal((B, T, K_dim)) * 0.5).astype(x_dtype)
    mx.eval(W, x)

    out = K.bf16_decode_head(x, W)
    ref = mx.matmul(x.astype(mx.float32), W.astype(mx.float32).T)
    mx.eval(out, ref)

    assert out.shape == (B, T, V)
    assert out.dtype == mx.float32
    max_abs, rel = err_metrics(out, ref)
    assert max_abs < 5e-4, f"B={B}, T={T}, dtype={x_dtype}: max_abs={max_abs:.2e}"
    assert rel < 1e-4, f"B={B}, T={T}, dtype={x_dtype}: rel={rel:.2e}"


@pytest.mark.parametrize("V", [4, 96, 128, 511, 512, 513, 4096])
@pytest.mark.parametrize("M", [1, 2, 4, 6])
def test_bf16_decode_head_small_and_boundary_v(V, M):
    mx.random.seed(200 + V + M)
    W = (mx.random.normal((V, 768)) * 0.02).astype(mx.bfloat16)
    x_f32 = mx.random.normal((M, 768)).astype(mx.float32)
    x_bf = x_f32.astype(mx.bfloat16)
    mx.eval(W, x_f32, x_bf)

    for x in (x_f32, x_bf):
        out = K.bf16_decode_head(x, W)
        ref = x.astype(mx.float32) @ W.astype(mx.float32).T
        mx.eval(out, ref)
        max_abs, rel = err_metrics(out, ref)
        assert max_abs < 2e-4 and rel < 1e-4


def test_bf16_decode_head_1d_and_2d_and_large_m_chunked():
    mx.random.seed(301)
    W = (mx.random.normal((20000, 256)) * 0.02).astype(mx.bfloat16)
    # 1D
    x1 = mx.random.normal((256,)).astype(mx.bfloat16)
    o1 = K.bf16_decode_head(x1, W)
    r1 = x1.astype(mx.float32) @ W.astype(mx.float32).T
    mx.eval(o1, r1)
    assert o1.shape == (20000,) and err_metrics(o1, r1)[0] < 1e-4

    # M=9 (7..12 Metal chunked path) and M=16 (>12 vocab-chunked path)
    for M in (7, 9, 12, 16, 24):
        xm = mx.random.normal((M, 256)).astype(mx.float32)
        om = K.bf16_decode_head(xm, W)
        rm = xm @ W.astype(mx.float32).T
        mx.eval(om, rm)
        assert om.shape == (M, 20000) and om.dtype == mx.float32
        assert err_metrics(om, rm)[0] < 1e-4


def test_bf16_decode_head_full_262144_vocab_no_fp32_copy():
    """Verify full NemoChonk [262144, 3072] lm_head parity AND no 3.07 GiB spike."""
    mx.random.seed(404)
    V, K_dim = 262144, 3072
    W = (mx.random.normal((V, K_dim)) * 0.02).astype(mx.bfloat16)
    mx.eval(W)

    for M in (1, 2, 4, 6):
        x_bf = mx.random.normal((1, M, K_dim)).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        mx.eval(x_bf, x_f32)

        mx.reset_peak_memory()
        out_f32x = K.bf16_decode_head(x_f32, W)
        out_bfx = K.bf16_decode_head(x_bf, W)
        mx.eval(out_f32x, out_bfx)
        peak_mib = mx.get_peak_memory() / (1024**2)

        # W is 1536 MiB + outputs ~6 MiB. Must stay far below 4608 MiB (FP32 copy)!
        assert peak_mib < 2100.0, f"Unexpected FP32 weight materialization: peak={peak_mib:.1f} MiB"
        # BF16-x and FP32-x (of same BF16 values) must be bit-identical!
        assert is_bit_equal(out_f32x, out_bfx)

        # Verify against exact FP32 math on sampled slices (avoid allocating 3.07 GiB in test)
        for lo in (0, 65536, 131072, 260000):
            hi = min(lo + 2048, V)
            ref_slice = x_f32 @ W[lo:hi].astype(mx.float32).T
            mx.eval(ref_slice)
            max_abs, rel = err_metrics(out_f32x[..., lo:hi], ref_slice)
            assert max_abs < 1e-4 and rel < 1e-4, f"M={M} slice [{lo}:{hi}]: abs={max_abs}, rel={rel}"


# ---------------------------------------------------------------------------
# 2. H1b — skinny_bf16_gemv across ALL NemoChonk-Nano BF16 trunk shapes
# ---------------------------------------------------------------------------
NEMOCHONK_TRUNK_SHAPES = [
    ("gdp_wqkv_gate", 18432, 3072),
    ("gdp_6way_fused", 18528, 3072),
    ("gdp_w_decay_beta", 96, 3072),
    ("gdp_o_proj", 3072, 1536),
    ("dsa_qkv_proj", 4608, 3072),
    ("dsa_o_proj", 3072, 4096),
    ("dsa_idx_wq_b", 512, 3072),
    ("dsa_idx_wk", 128, 3072),
    ("dsa_idx_weights", 4, 3072),
    ("dense_w1", 12288, 3072),
    ("dense_w2", 3072, 12288),
    ("shared_w1", 4096, 3072),
    ("shared_w2", 3072, 4096),
    ("moe_gate", 512, 3072),
    ("moe_down_proj", 768, 3072),
    ("moe_up_proj", 3072, 768),
    ("mtp_eagle_linear", 3072, 6144),
]


@pytest.mark.parametrize("name,N,K_dim", NEMOCHONK_TRUNK_SHAPES)
def test_skinny_bf16_gemv_all_nemochonk_shapes(name, N, K_dim):
    mx.random.seed(500 + N % 97 + K_dim % 31)
    W = (mx.random.normal((N, K_dim)) * (1.0 / math.sqrt(K_dim))).astype(mx.bfloat16)
    mx.eval(W)

    for M in (1, 2, 3, 4, 5, 6, 7, 16):
        x = mx.random.normal((1, M, K_dim)).astype(mx.bfloat16)
        mx.eval(x)
        ref_fp32 = (x.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)
        out = K.skinny_bf16_gemv(x, W, force_custom_m1=(M == 1))
        mx.eval(ref_fp32, out)

        assert out.shape == (1, M, N) and out.dtype == mx.bfloat16
        assert_bf16_close(out, ref_fp32, max_ulp=1, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"{name} M={M}")


@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
def test_skinny_bf16_gemv_bt_grid_and_bias(B, T):
    mx.random.seed(600 + B * 13 + T)
    N, K_dim = 1024, 768
    W = (mx.random.normal((N, K_dim)) * 0.02).astype(mx.bfloat16)
    bias = (mx.random.normal((N,)) * 0.1).astype(mx.bfloat16)
    x = mx.random.normal((B, T, K_dim)).astype(mx.bfloat16)
    mx.eval(W, bias, x)

    out = K.skinny_bf16_gemv(x, W)
    out_b = K.skinny_bf16_gemv(x, W, bias=bias)
    ref = (x.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)
    ref_b = ref + bias
    mx.eval(out, out_b, ref, ref_b)

    assert out.shape == (B, T, N)
    assert_bf16_close(out, ref, max_ulp=1, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"B={B},T={T}")
    assert out_b.shape == (B, T, N)
    assert_bf16_close(out_b, ref_b, max_ulp=1, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"bias B={B},T={T}")


def test_skinny_bf16_gemv_lane_modes_and_m1_dispatch():
    mx.random.seed(701)
    W = (mx.random.normal((1024, 3072)) * 0.02).astype(mx.bfloat16)
    x1 = mx.random.normal((1, 1, 3072)).astype(mx.bfloat16)
    x4 = mx.random.normal((1, 4, 3072)).astype(mx.bfloat16)
    mx.eval(W, x1, x4)

    ref1 = (x1.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)
    ref4 = (x4.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)

    for mode in ("auto", "8", "32"):
        o1_mlx = K.skinny_bf16_gemv(x1, W, use_custom_m1=False, lane_mode=mode)
        o1_cus = K.skinny_bf16_gemv(x1, W, use_custom_m1=True, lane_mode=mode)
        o4 = K.skinny_bf16_gemv(x4, W, lane_mode=mode)
        mx.eval(ref1, ref4, o1_mlx, o1_cus, o4)
        assert_bf16_close(o1_mlx, ref1, max_ulp=1, ctx=f"m1_mlx {mode}")
        assert_bf16_close(o1_cus, ref1, max_ulp=1, ctx=f"m1_cus {mode}")
        assert_bf16_close(o4, ref4, max_ulp=1, ctx=f"m4 {mode}")


def test_zero_recompile_runtime_m():
    """Verify switching M across 1..6 compiles ZERO new Metal kernels!"""
    K.warmup_m1max_bf16_kernels()
    keys_before = set(K._KERNEL_CACHE.keys())

    W = (mx.random.normal((1024, 768)) * 0.02).astype(mx.bfloat16)
    W_s = (mx.random.normal((128, 768)) * 0.02).astype(mx.bfloat16)
    mx.eval(W, W_s)

    t0 = time.perf_counter()
    for M in (1, 2, 3, 4, 5, 6, 3, 1, 5, 2, 6, 4):
        x_bf = mx.random.normal((1, M, 768)).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        outs = [
            K.bf16_decode_head(x_f32, W),
            K.bf16_decode_head(x_bf, W),
            K.skinny_bf16_gemv(x_bf, W, force_custom_m1=True),
            K.skinny_bf16_gemv(x_bf, W_s, force_custom_m1=True),
            K.bf16_gemv_crelu2(x_bf, W, 16.0),
        ]
        mx.eval(*outs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    keys_after = set(K._KERNEL_CACHE.keys())

    assert keys_after == keys_before, f"Unexpected new kernels compiled: {keys_after - keys_before}"
    # 60 tiny dispatches with 0 JIT should finish well under 500 ms (vs 2000+ ms if recompiling)
    assert elapsed_ms < 500.0, f"Possible hidden JIT stall: elapsed={elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 3. Fused bf16_gemv_crelu2 parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N,K_dim", [(4096, 3072), (12288, 3072), (96, 3072)])
@pytest.mark.parametrize("B,T", [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 2), (2, 3), (4, 1), (1, 8), (4, 2)])
def test_bf16_gemv_crelu2_parity(N, K_dim, B, T):
    mx.random.seed(800 + N % 113 + B * 19 + T)
    W = (mx.random.normal((N, K_dim)) * 0.05).astype(mx.bfloat16)
    x = (mx.random.normal((B, T, K_dim)) * 1.5).astype(mx.bfloat16)
    mx.eval(W, x)

    out = K.bf16_gemv_crelu2(x, W, clamp_scale=16.0)
    proj_ref = (x.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)
    ref = ref_clamped_relu2_mlx(proj_ref, 16.0)
    mx.eval(out, ref)

    assert out.shape == (B, T, N) and out.dtype == mx.bfloat16
    # 1. Exact 0-ULP fusion check against unfused skinny_bf16_gemv + ref_clamped_relu2_mlx
    if B * T <= K.MAX_SKINNY_M:
        unfused_same = ref_clamped_relu2_mlx(K.skinny_bf16_gemv(x, W, force_custom_m1=True), 16.0)
        mx.eval(unfused_same)
        assert is_bit_equal(out, unfused_same), f"crelu2 fusion not 0-ULP bit-exact for ({N},{K_dim}) B={B},T={T}"
    # 2. End-to-end check against FP32 matmul ground truth: squaring a 1-ULP midpoint
    # tie-break across a power-of-2 boundary yields <= 3 BF16 ULPs in r^2.
    assert_bf16_close(
        out, ref, max_ulp=3, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"crelu2 ({N},{K_dim}) B={B},T={T}"
    )
    _, rel = err_metrics(out, ref)
    assert rel < 1.5e-2


def test_bf16_gemv_crelu2_exact_integers_and_clamp_scales():
    """Exact representable inputs -> 0-ULP bit-identical parity!"""
    W = mx.zeros((64, 64), dtype=mx.bfloat16)
    W = W.at[0, 0].add(mx.array(1.0, dtype=mx.bfloat16))
    W = W.at[1, 0].add(mx.array(-1.0, dtype=mx.bfloat16))
    W = W.at[2, 0].add(mx.array(8.0, dtype=mx.bfloat16))
    W = W.at[3, 0].add(mx.array(100.0, dtype=mx.bfloat16))  # saturates tanh
    x = mx.zeros((1, 4, 64), dtype=mx.bfloat16)
    x = x.at[0, :, 0].add(mx.array([2.0, -3.0, 0.0, 20.0], dtype=mx.bfloat16))
    mx.eval(W, x)

    for sc in (8.0, 16.0, 32.0):
        out = K.bf16_gemv_crelu2(x, W, clamp_scale=sc)
        ref = ref_clamped_relu2_mlx((x.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16), sc)
        mx.eval(out, ref)
        assert is_bit_equal(out, ref), f"scale={sc} mismatch: out={out[0,:,:4]} ref={ref[0,:,:4]}"


# ---------------------------------------------------------------------------
# 4. Fused WideResidual write + next-branch read-normed (1-out & 2-out)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6, 16])
@pytest.mark.parametrize("D", [127, 256, 768, 3072, 4096])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_wide_write_and_read_normed_bit_exact(B, T, D, dtype):
    mx.random.seed(900 + B * 31 + T * 7 + D)
    S = 3
    streams = mx.random.normal((B, T, S, D)).astype(dtype)
    update = mx.random.normal((B, T, D)).astype(dtype)
    w_logit = mx.random.normal((S,)).astype(mx.float32)
    r_logit = mx.random.normal((S,)).astype(mx.float32)
    rd_logit = mx.random.normal((S,)).astype(mx.float32)
    nw = (1.0 + 0.1 * mx.random.normal((D,))).astype(dtype)
    mx.eval(streams, update, w_logit, r_logit, rd_logit, nw)

    s_ref = ref_ml5_wide_write(streams, update, w_logit, r_logit, 0.1)
    y_ref = ref_ml5_wide_read_rms(s_ref, rd_logit, nw, 1e-5)
    s_got, y_got = K.wide_write_and_read_normed(
        streams, update, w_logit, r_logit, 0.1, rd_logit, nw, 1e-5
    )
    mx.eval(s_ref, y_ref, s_got, y_got)

    assert is_bit_equal(s_got, s_ref), "new_streams not 0-ULP bit-identical!"
    assert is_bit_equal(y_got, y_ref), "next_normed not 0-ULP bit-identical!"


@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 4, 6])
@pytest.mark.parametrize("S", [1, 3, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_wide_write_and_read2_normed_bit_exact(B, T, S, dtype):
    mx.random.seed(1000 + B * 23 + T * 5 + S)
    D = 3072
    streams = mx.random.normal((B, T, S, D)).astype(dtype)
    update = mx.random.normal((B, T, D)).astype(dtype)
    w_logit = mx.random.normal((S,)).astype(mx.float32)
    r_logit = mx.random.normal((S,)).astype(mx.float32)
    rd1 = mx.random.normal((S,)).astype(mx.float32)
    rd2 = mx.random.normal((S,)).astype(mx.float32)
    nw1 = (1.0 + 0.1 * mx.random.normal((D,))).astype(dtype)
    nw2 = (1.0 + 0.1 * mx.random.normal((D,))).astype(dtype)
    mx.eval(streams, update, w_logit, r_logit, rd1, rd2, nw1, nw2)

    s_ref = ref_ml5_wide_write(streams, update, w_logit, r_logit, 0.1)
    y1_ref, y2_ref = ref_ml5_wide_read2_rms(s_ref, rd1, nw1, rd2, nw2, 1e-5)
    s_got, y1_got, y2_got = K.wide_write_and_read2_normed(
        streams, update, w_logit, r_logit, 0.1, rd1, nw1, rd2, nw2, 1e-5
    )
    mx.eval(s_ref, y1_ref, y2_ref, s_got, y1_got, y2_got)

    assert is_bit_equal(s_got, s_ref)
    assert is_bit_equal(y1_got, y1_ref)
    assert is_bit_equal(y2_got, y2_ref)


def test_wide_residual_broadcast_noncontig_and_large_d_fallback():
    mx.random.seed(1101)
    # Layer-0 broadcast streams [B, T, 1, D] -> broadcast to [B, T, 3, D]
    h = mx.random.normal((2, 4, 3072)).astype(mx.bfloat16)
    streams_bc = mx.broadcast_to(mx.expand_dims(h, axis=-2), (2, 4, 3, 3072))
    update = mx.random.normal((2, 4, 3072)).astype(mx.bfloat16)
    wl = mx.random.normal((3,)).astype(mx.float32)
    rl = mx.random.normal((3,)).astype(mx.float32)
    rdl = mx.random.normal((3,)).astype(mx.float32)
    nw = (1.0 + 0.1 * mx.random.normal((3072,))).astype(mx.bfloat16)
    mx.eval(h, update, wl, rl, rdl, nw)

    s_ref = ref_ml5_wide_write(streams_bc, update, wl, rl, 0.1)
    y_ref = ref_ml5_wide_read_rms(s_ref, rdl, nw, 1e-5)
    s_got, y_got = K.wide_write_and_read_normed(streams_bc, update, wl, rl, 0.1, rdl, nw, 1e-5)
    mx.eval(s_ref, y_ref, s_got, y_got)
    assert is_bit_equal(s_got, s_ref) and is_bit_equal(y_got, y_ref)

    # D > 4096 fallback (D=5120)
    s_big = mx.random.normal((1, 3, 3, 5120)).astype(mx.bfloat16)
    u_big = mx.random.normal((1, 3, 5120)).astype(mx.bfloat16)
    nw_big = mx.ones((5120,), dtype=mx.bfloat16)
    s_out, y_out = K.wide_write_and_read_normed(s_big, u_big, wl, rl, 0.1, rdl, nw_big, 1e-5)
    s_ref_fb = K._wide_write_fallback(s_big, u_big, wl, rl, 0.1)
    y_ref_fb = K._wide_read_rms_fallback(s_ref_fb, rdl, nw_big, 1e-5)
    mx.eval(s_out, y_out, s_ref_fb, y_ref_fb)
    assert is_bit_equal(s_out, s_ref_fb) and is_bit_equal(y_out, y_ref_fb)


def test_wide_residual_72_layer_chain_bit_exact():
    """Simulate all 72 NemoChonk WideResidual boundaries chained (28 read2 + 44 read1) -> 0-ULP exact."""
    mx.random.seed(1199)
    D, S = 3072, 3
    streams = mx.random.normal((1, 4, S, D)).astype(mx.bfloat16)
    update = mx.random.normal((1, 4, D)).astype(mx.bfloat16)
    wl = mx.random.normal((S,)).astype(mx.float32)
    rl = mx.random.normal((S,)).astype(mx.float32)
    rd1 = mx.random.normal((S,)).astype(mx.float32)
    rd2 = mx.random.normal((S,)).astype(mx.float32)
    nw1 = (1.0 + 0.1 * mx.random.normal((D,))).astype(mx.bfloat16)
    nw2 = (1.0 + 0.1 * mx.random.normal((D,))).astype(mx.bfloat16)
    mx.eval(streams, update, wl, rl, rd1, rd2, nw1, nw2)

    st_ref, u_ref = streams, update
    st_fus, u_fus = streams, update
    for i in range(72):
        st_ref = ref_ml5_wide_write(st_ref, u_ref, wl, rl, 0.1)
        if i < 28:
            u_ref, sc_ref = ref_ml5_wide_read2_rms(st_ref, rd1, nw1, rd2, nw2, 1e-5)
            st_fus, u_fus, sc_fus = K.wide_write_and_read2_normed(
                st_fus, u_fus, wl, rl, 0.1, rd1, nw1, rd2, nw2, 1e-5
            )
        else:
            u_ref = ref_ml5_wide_read_rms(st_ref, rd1, nw1, 1e-5)
            st_fus, u_fus = K.wide_write_and_read_normed(
                st_fus, u_fus, wl, rl, 0.1, rd1, nw1, 1e-5
            )
    mx.eval(st_ref, u_ref, st_fus, u_fus, sc_ref, sc_fus)
    assert is_bit_equal(st_fus, st_ref)
    assert is_bit_equal(u_fus, u_ref)
    assert is_bit_equal(sc_fus, sc_ref)


# ---------------------------------------------------------------------------
# 5. Edge Cases: odd-K, non-contiguous, NaN/Inf/huge/denormal, zero-size, mx.compile, CPU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K_odd", [1, 3, 7, 8, 9, 13, 31, 33, 63, 65, 127, 769, 3073])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6])
def test_odd_k_all_gemv_kernels(K_odd, M):
    mx.random.seed(1200 + K_odd * 7 + M)
    N = 128 if K_odd < 500 else 640  # exercises both 32-lane and 8-lane paths!
    W = (mx.random.normal((N, K_odd)) * 0.05).astype(mx.bfloat16)
    x_bf = mx.random.normal((1, M, K_odd)).astype(mx.bfloat16)
    x_f32 = mx.random.normal((1, M, K_odd)).astype(mx.float32)
    mx.eval(W, x_bf, x_f32)

    # bf16_decode_head (FP32 x and BF16 x)
    h_f32 = K.bf16_decode_head(x_f32, W)
    h_f32_ref = x_f32 @ W.astype(mx.float32).T
    h_bf = K.bf16_decode_head(x_bf, W)
    h_bf_ref = x_bf.astype(mx.float32) @ W.astype(mx.float32).T

    # skinny_bf16_gemv
    g = K.skinny_bf16_gemv(x_bf, W, force_custom_m1=True)
    g_ref = h_bf_ref.astype(mx.bfloat16)

    # bf16_gemv_crelu2
    c = K.bf16_gemv_crelu2(x_bf, W, 16.0)
    c_ref = ref_clamped_relu2_mlx(g_ref, 16.0)
    mx.eval(h_f32, h_f32_ref, h_bf, h_bf_ref, g, g_ref, c, c_ref)

    assert err_metrics(h_f32, h_f32_ref)[0] < 2e-4
    assert err_metrics(h_bf, h_bf_ref)[0] < 2e-4
    assert_bf16_close(g, g_ref, max_ulp=1, ctx=f"oddK={K_odd} M={M}")
    assert is_bit_equal(c, ref_clamped_relu2_mlx(g, 16.0))
    assert_bf16_close(c, c_ref, max_ulp=3, min_mag=1e-2, near_zero_atol=1e-3, ctx=f"oddK_cr={K_odd} M={M}")


def test_tiny_constant_address_space_buffers():
    """Explicitly test 1x1 and 1x8 tiny buffers that MLX binds in `constant` address space."""
    for N, K_dim in [(1, 1), (1, 8), (4, 8), (8, 8)]:
        W = (mx.random.normal((N, K_dim)) * 0.2).astype(mx.bfloat16)
        x_bf = mx.random.normal((1, 1, K_dim)).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        mx.eval(W, x_bf, x_f32)
        ref = x_f32 @ W.astype(mx.float32).T
        h1 = K.bf16_decode_head(x_f32, W)
        h2 = K.bf16_decode_head(x_bf, W)
        g = K.skinny_bf16_gemv(x_bf, W, force_custom_m1=True)
        c = K.bf16_gemv_crelu2(x_bf, W, 16.0)
        mx.eval(ref, h1, h2, g, c)
        assert err_metrics(h1, ref)[0] < 1e-5
        assert err_metrics(h2, ref)[0] < 1e-5
        assert_bf16_close(g, ref.astype(mx.bfloat16), max_ulp=1)
        assert_bf16_close(c, ref_clamped_relu2_mlx(ref.astype(mx.bfloat16), 16.0), max_ulp=2, min_mag=1e-2)


def test_non_contiguous_and_unaligned_inputs():
    mx.random.seed(1301)
    # Transposed weight, strided x, reversed x, unaligned 2-byte offset slice
    W_base = (mx.random.normal((512, 1024)) * 0.02).astype(mx.bfloat16)
    W_t = W_base.T  # [1024, 512], non-contiguous!
    x_base = mx.random.normal((2, 8, 512)).astype(mx.bfloat16)
    x_strided = x_base[:, ::4, :]  # [2, 2, 512] -> M=4, non-contiguous!
    x_rev = x_base[0:1, 5:1:-1, :]  # [1, 4, 512], negative stride!
    flat = mx.random.normal((1 + 640 * 128,)).astype(mx.bfloat16) * 0.02
    W_unaligned = flat[1:].reshape(640, 128)
    x_flat = mx.random.normal((1 + 4 * 128,)).astype(mx.bfloat16)
    x_unaligned = x_flat[1:].reshape(1, 4, 128)
    mx.eval(W_base, x_base, flat, x_flat)

    for x_in, W_in in [(x_strided, W_t), (x_rev, W_t), (x_unaligned, W_unaligned)]:
        ref_f32 = x_in.astype(mx.float32) @ W_in.astype(mx.float32).T
        ref_bf = ref_f32.astype(mx.bfloat16)
        ref_cr = ref_clamped_relu2_mlx(ref_bf, 16.0)

        o_head = K.bf16_decode_head(x_in, W_in)
        o_gemv = K.skinny_bf16_gemv(x_in, W_in)
        o_cr = K.bf16_gemv_crelu2(x_in, W_in, 16.0)
        mx.eval(ref_f32, ref_bf, ref_cr, o_head, o_gemv, o_cr)

        assert err_metrics(o_head, ref_f32)[0] < 2e-4
        assert_bf16_close(o_gemv, ref_bf, max_ulp=1)
        assert_bf16_close(o_cr, ref_cr, max_ulp=2, min_mag=1e-2, near_zero_atol=1e-3)


def test_nan_inf_huge_and_denormal_edge_cases():
    """Verify IEEE-754 special values across all 4 kernels (incl. crelu2 tanh overflow fix!)."""
    K_dim = 64
    N = 16
    W = mx.zeros((N, K_dim), dtype=mx.bfloat16)
    # Row 0: +1 at col 0 (echoes x[0])
    # Row 1: -1 at col 0 (negates x[0])
    # Row 2: 1e-38 denormal weight
    # Row 3: 1000.0 huge weight (tests crelu2 saturation -> 256.0, NOT NaN!)
    # Row 4: -1000.0 huge negative weight (tests crelu2 -> 0.0)
    # Row 5: +inf weight
    # Row 6: NaN weight
    W = W.at[0, 0].add(mx.array(1.0, dtype=mx.bfloat16))
    W = W.at[1, 0].add(mx.array(-1.0, dtype=mx.bfloat16))
    W = W.at[2, 0].add(mx.array(1e-38, dtype=mx.bfloat16))
    W = W.at[3, 0].add(mx.array(1000.0, dtype=mx.bfloat16))
    W = W.at[4, 0].add(mx.array(-1000.0, dtype=mx.bfloat16))
    W = W.at[5, 0].add(mx.array(float("inf"), dtype=mx.bfloat16))
    W = W.at[6, 0].add(mx.array(float("nan"), dtype=mx.bfloat16))

    # M=6 rows: normal, +huge, -huge, denormal, +inf, NaN
    x_vals = [2.0, 1000.0, -1000.0, 1e-38, float("inf"), float("nan")]
    x = mx.zeros((6, K_dim), dtype=mx.bfloat16)
    x = x.at[:, 0].add(mx.array(x_vals, dtype=mx.bfloat16))
    mx.eval(W, x)

    # 1. bf16_decode_head
    head_out = K.bf16_decode_head(x, W)
    mx.eval(head_out)
    h = np.array(head_out)
    assert np.isfinite(h[0, 0]) and abs(h[0, 0] - 2.0) < 1e-6
    assert np.isfinite(h[0, 2])  # denormal * 2.0 -> finite (0 or tiny)
    assert np.isinf(h[4, 0]) and h[4, 0] > 0  # +inf * 1 -> +inf
    assert np.isinf(h[4, 1]) and h[4, 1] < 0  # +inf * -1 -> -inf
    assert np.isnan(h[5, 0])  # NaN propagates!
    assert np.isnan(h[0, 6])  # NaN weight propagates!

    # 2. skinny_bf16_gemv
    gemv_out = K.skinny_bf16_gemv(x, W)
    mx.eval(gemv_out)
    g = np.array(gemv_out.astype(mx.float32))
    assert g[0, 0] == 2.0 and g[0, 1] == -2.0
    assert np.isfinite(g[3, 0]) and np.isfinite(g[3, 2])  # denormal safe
    assert np.isinf(g[4, 0]) and g[4, 0] > 0
    assert np.isnan(g[5, 0]) and np.isnan(g[0, 6])

    # 3. bf16_gemv_crelu2 — CRITICAL: huge finite & +inf must saturate to 256.0, NEVER NaN!
    cr_out = K.bf16_gemv_crelu2(x, W, clamp_scale=16.0)
    mx.eval(cr_out)
    c = np.array(cr_out.astype(mx.float32))
    assert c[0, 3] == 256.0, f"crelu2(2*1000) should saturate to 256.0, got {c[0, 3]}"
    assert c[1, 0] == 256.0, f"crelu2(1000) should saturate to 256.0, got {c[1, 0]}"
    assert c[2, 0] == 0.0, f"crelu2(-1000) should be 0.0, got {c[2, 0]}"
    assert c[0, 4] == 0.0, f"crelu2(-2000) should be 0.0, got {c[0, 4]}"
    assert c[4, 0] == 256.0, f"crelu2(+inf) should saturate to 256.0, got {c[4, 0]}"
    assert c[4, 1] == 0.0, f"crelu2(-inf) should be 0.0, got {c[4, 1]}"
    assert c[3, 0] == 0.0 and c[3, 2] == 0.0  # denormals square cleanly to 0
    assert np.isnan(c[5, 0]) and np.isnan(c[0, 6])  # NaN propagates cleanly!

    # 4. WideResidual NaN & denormal parity
    streams = mx.full((1, 2, 3, 256), 1e-38, dtype=mx.bfloat16)
    update = mx.zeros((1, 2, 256), dtype=mx.bfloat16)
    update = update.at[0, 1, 0].add(mx.array(float("nan"), dtype=mx.bfloat16))
    wl = mx.zeros((3,), dtype=mx.float32)
    nw = mx.ones((256,), dtype=mx.bfloat16)
    s_got, y_got = K.wide_write_and_read_normed(streams, update, wl, wl, 0.1, wl, nw, 1e-5)
    s_ref = ref_ml5_wide_write(streams, update, wl, wl, 0.1)
    y_ref = ref_ml5_wide_read_rms(s_ref, wl, nw, 1e-5)
    mx.eval(s_got, y_got, s_ref, y_ref)
    assert np.all(np.isfinite(np.array(y_got[0, 0].astype(mx.float32))))  # denormal row finite!
    assert np.all(np.isnan(np.array(y_got[0, 1].astype(mx.float32))))  # NaN propagates identically!
    assert np.all(np.isnan(np.array(y_ref[0, 1].astype(mx.float32))))


def test_zero_size_tensors():
    W = mx.zeros((64, 128), dtype=mx.bfloat16)
    x0 = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
    assert K.bf16_decode_head(x0, W).shape == (1, 0, 64)
    assert K.skinny_bf16_gemv(x0, W).shape == (1, 0, 64)
    assert K.bf16_gemv_crelu2(x0, W, 16.0).shape == (1, 0, 64)

    Wk0 = mx.zeros((64, 0), dtype=mx.bfloat16)
    xk0 = mx.zeros((1, 2, 0), dtype=mx.bfloat16)
    assert K.bf16_decode_head(xk0, Wk0).shape == (1, 2, 64)
    assert K.skinny_bf16_gemv(xk0, Wk0).shape == (1, 2, 64)
    assert K.bf16_gemv_crelu2(xk0, Wk0, 16.0).shape == (1, 2, 64)

    s0 = mx.zeros((1, 0, 3, 256), dtype=mx.bfloat16)
    u0 = mx.zeros((1, 0, 256), dtype=mx.bfloat16)
    lg = mx.zeros((3,), dtype=mx.float32)
    nw = mx.ones((256,), dtype=mx.bfloat16)
    so, yo = K.wide_write_and_read_normed(s0, u0, lg, lg, 0.1, lg, nw, 1e-5)
    assert so.shape == (1, 0, 3, 256) and yo.shape == (1, 0, 256)
    so2, y1, y2 = K.wide_write_and_read2_normed(s0, u0, lg, lg, 0.1, lg, nw, lg, nw, 1e-5)
    assert so2.shape == (1, 0, 3, 256) and y1.shape == (1, 0, 256) and y2.shape == (1, 0, 256)


def test_mx_compile_and_skinny_linear_module():
    """Verify EVERY kernel traces and runs cleanly inside mx.compile!"""
    mx.random.seed(1401)
    lin = K.SkinnyBF16Linear(768, 1024, bias=False)
    lin.set_dtype(mx.bfloat16)
    W_cr = (mx.random.normal((1024, 768)) * 0.02).astype(mx.bfloat16)
    W_head = (mx.random.normal((2048, 768)) * 0.02).astype(mx.bfloat16)
    wl = mx.random.normal((3,)).astype(mx.float32)
    rl = mx.random.normal((3,)).astype(mx.float32)
    rd1 = mx.random.normal((3,)).astype(mx.float32)
    rd2 = mx.random.normal((3,)).astype(mx.float32)
    nw1 = (1.0 + 0.1 * mx.random.normal((768,))).astype(mx.bfloat16)
    nw2 = (1.0 + 0.1 * mx.random.normal((768,))).astype(mx.bfloat16)
    mx.eval(lin.parameters(), W_cr, W_head, wl, rl, rd1, rd2, nw1, nw2)

    def block(streams, update):
        s1, h1 = K.wide_write_and_read_normed(streams, update, wl, rl, 0.1, rd1, nw1, 1e-5)
        y_lin = lin(h1)
        y_cr = K.bf16_gemv_crelu2(h1, W_cr, 16.0)
        s2, n1, n2 = K.wide_write_and_read2_normed(s1, h1, wl, rl, 0.1, rd1, nw1, rd2, nw2, 1e-5)
        logits = K.bf16_decode_head(n1, W_head)
        return s2, y_lin, y_cr, n2, logits

    compiled_block = mx.compile(block)
    for M in (1, 2, 4, 6):
        streams = mx.random.normal((1, M, 3, 768)).astype(mx.bfloat16)
        update = mx.random.normal((1, M, 768)).astype(mx.bfloat16)
        mx.eval(streams, update)

        eager_out = block(streams, update)
        comp_out = compiled_block(streams, update)
        mx.eval(*eager_out, *comp_out)
        for a, b in zip(eager_out, comp_out):
            assert is_bit_equal(a, b), f"mx.compile diverged at M={M}!"


def test_cpu_fallback_correctness():
    """Verify clean execution when default device is mx.cpu."""
    prev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        W = (mx.random.normal((64, 128)) * 0.02).astype(mx.bfloat16)
        x = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
        h = K.bf16_decode_head(x, W)
        g = K.skinny_bf16_gemv(x, W)
        c = K.bf16_gemv_crelu2(x, W, 16.0)
        s = mx.random.normal((1, 4, 3, 128)).astype(mx.bfloat16)
        u = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
        lg = mx.zeros((3,), dtype=mx.float32)
        nw = mx.ones((128,), dtype=mx.bfloat16)
        so, yo = K.wide_write_and_read_normed(s, u, lg, lg, 0.1, lg, nw, 1e-5)
        so2, y1, y2 = K.wide_write_and_read2_normed(s, u, lg, lg, 0.1, lg, nw, lg, nw, 1e-5)
        mx.eval(h, g, c, so, yo, so2, y1, y2)
        assert h.dtype == mx.float32 and g.dtype == mx.bfloat16 and c.dtype == mx.bfloat16
        assert so.shape == s.shape and yo.shape == u.shape
        assert so2.shape == s.shape and y1.shape == u.shape and y2.shape == u.shape
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 6. W3-3 — Fused bf16_gemv_add (+ residual epilogue) & moe_weighted_sum_rms_norm
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N,K_dim", [(3072, 768), (3072, 4096), (128, 768), (3072, 769)])
@pytest.mark.parametrize("B,T", [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 2), (2, 3), (4, 1), (1, 8), (4, 2)])
def test_bf16_gemv_add_parity_and_bit_exact_fusion(N, K_dim, B, T):
    mx.random.seed(1500 + N % 89 + K_dim % 37 + B * 17 + T)
    W = (mx.random.normal((N, K_dim)) * (1.0 / math.sqrt(K_dim))).astype(mx.bfloat16)
    x = mx.random.normal((B, T, K_dim)).astype(mx.bfloat16)
    residual = mx.random.normal((B, T, N)).astype(mx.bfloat16)
    mx.eval(W, x, residual)

    out_add = K.bf16_gemv_add(x, W, residual)
    out_via_skinny = K.skinny_bf16_gemv(x, W, residual=residual)
    proj_ref = (x.astype(mx.float32) @ W.astype(mx.float32).T).astype(mx.bfloat16)
    ref_fp32 = proj_ref + residual
    mx.eval(out_add, out_via_skinny, ref_fp32)

    assert out_add.shape == (B, T, N) and out_add.dtype == mx.bfloat16
    assert is_bit_equal(out_add, out_via_skinny)
    # 0-ULP exact fusion against unfused skinny_bf16_gemv + residual
    if B * T <= K.MAX_SKINNY_M:
        unfused_same = K.skinny_bf16_gemv(x, W, force_custom_m1=True) + residual
        mx.eval(unfused_same)
        assert is_bit_equal(out_add, unfused_same)
    # Check end-to-end against FP32 matmul + residual (note: subtracting near-opposite
    # residual amplifies a 1-ULP projection tie-break in relative ULP near 0, so check max_abs & rel!)
    max_abs, rel = err_metrics(out_add, ref_fp32)
    assert max_abs <= 1.6e-2 and rel < 3e-3, f"gemv_add ({N},{K_dim}) B={B},T={T}: max_abs={max_abs:.2e}, rel={rel:.2e}"


def test_bf16_gemv_add_edge_cases_and_compile():
    mx.random.seed(1555)
    # Unaligned 2-byte offset slice (Apple G13 guard), tiny buffer, NaN/Inf, mx.compile
    flat_w = mx.random.normal((1 + 640 * 128,)).astype(mx.bfloat16) * 0.05
    flat_x = mx.random.normal((1 + 4 * 128,)).astype(mx.bfloat16)
    flat_r = mx.random.normal((1 + 4 * 640,)).astype(mx.bfloat16)
    W_u = flat_w[1:].reshape(640, 128)
    x_u = flat_x[1:].reshape(1, 4, 128)
    r_u = flat_r[1:].reshape(1, 4, 640)
    mx.eval(W_u, x_u, r_u)

    got = K.bf16_gemv_add(x_u, W_u, r_u)
    ref = (x_u.astype(mx.float32) @ W_u.astype(mx.float32).T).astype(mx.bfloat16) + r_u
    mx.eval(got, ref)
    assert_bf16_close(got, ref, max_ulp=1, ctx="unaligned gemv_add")

    # Tiny constant-space buffer (1x8)
    Wt = mx.ones((4, 8), dtype=mx.bfloat16)
    xt = mx.ones((1, 1, 8), dtype=mx.bfloat16)
    rt = mx.full((1, 1, 4), 3.0, dtype=mx.bfloat16)
    ot = K.bf16_gemv_add(xt, Wt, rt)
    mx.eval(ot)
    assert is_bit_equal(ot, mx.full((1, 1, 4), 11.0, dtype=mx.bfloat16))

    # mx.compile parity
    c_fn = mx.compile(lambda a, b, c: K.bf16_gemv_add(a, b, c))
    W_c = (mx.random.normal((3072, 768)) * 0.02).astype(mx.bfloat16)
    x_c = mx.random.normal((1, 4, 768)).astype(mx.bfloat16)
    r_c = mx.random.normal((1, 4, 3072)).astype(mx.bfloat16)
    mx.eval(W_c, x_c, r_c)
    e1 = K.bf16_gemv_add(x_c, W_c, r_c)
    e2 = c_fn(x_c, W_c, r_c)
    mx.eval(e1, e2)
    assert is_bit_equal(e1, e2)


@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6, 16, 64])
@pytest.mark.parametrize("top_k", [4, 8, 10])
@pytest.mark.parametrize("D", [127, 768, 3072])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_moe_weighted_sum_rms_norm_unsorted_and_sorted(B, T, top_k, D, dtype):
    mx.random.seed(1600 + B * 29 + T * 7 + top_k + D)
    y_5d = mx.random.normal((B, T, top_k, 1, D)).astype(dtype)
    scores = (mx.random.uniform(shape=(B, T, top_k)) * 0.5).astype(mx.float32)
    nw = (1.0 + 0.1 * mx.random.normal((D,))).astype(dtype)
    mx.eval(y_5d, scores, nw)

    # Exact FP32 weighted sum (matching quant_fast.moe_weighted_sum & Mistral PyTorch) + mx.fast.rms_norm
    routed_ref = mx.sum(y_5d.squeeze(-2).astype(mx.float32) * scores[..., None].astype(mx.float32), axis=-2).astype(dtype)
    ref = mx.fast.rms_norm(routed_ref, nw, 1e-5)

    # 1. Unsorted 5D & 4D
    got_5d = K.moe_weighted_sum_rms_norm(y_5d, scores, nw, 1e-5)
    got_4d = K.moe_weighted_sum_rms_norm(y_5d.squeeze(-2), scores, nw, 1e-5)

    # 2. Sorted via _gather_sort / inv_order permutation
    n_slots = B * T * top_k
    perm = mx.argsort(mx.random.uniform(shape=(n_slots,)))
    inv_order = mx.argsort(perm)
    y_sorted = y_5d.reshape(n_slots, 1, D)[perm]
    got_sorted = K.moe_weighted_sum_rms_norm(y_sorted, scores, nw, 1e-5, inv_order=inv_order)
    mx.eval(ref, got_5d, got_4d, got_sorted)

    assert got_5d.shape == (B, T, D) and got_5d.dtype == dtype
    assert is_bit_equal(got_5d, got_4d)
    assert is_bit_equal(got_5d, got_sorted)
    if dtype == mx.bfloat16:
        # A 1-in-100k FP32 rounding tie-break (~6e-8) across a BF16 midpoint in `routed`
        # scales by inv_rms * weight -> <= 3 BF16 ULPs (all float32 tests verify < 1e-5!).
        assert_bf16_close(got_5d, ref, max_ulp=3, min_mag=1e-3, near_zero_atol=1e-4, ctx=f"moe_wsum B={B},T={T},k={top_k},D={D}")
        _, rel = err_metrics(got_5d, ref)
        assert rel < 5e-3, f"moe_wsum rel={rel:.2e}"
    else:
        max_abs, rel = err_metrics(got_5d, ref)
        assert max_abs < 1e-5 and rel < 1e-5


def test_moe_weighted_sum_rms_norm_edge_cases_and_compile():
    mx.random.seed(1699)
    # Zero-size, D > 4096 fallback, CPU fallback, mx.compile
    y0 = mx.zeros((1, 0, 10, 768), dtype=mx.bfloat16)
    s0 = mx.zeros((1, 0, 10), dtype=mx.float32)
    nw = mx.ones((768,), dtype=mx.bfloat16)
    assert K.moe_weighted_sum_rms_norm(y0, s0, nw, 1e-5).shape == (1, 0, 768)

    y_big = mx.random.normal((1, 2, 10, 5120)).astype(mx.bfloat16)
    s_big = mx.random.uniform(shape=(1, 2, 10)).astype(mx.float32)
    nw_big = mx.ones((5120,), dtype=mx.bfloat16)
    o_big = K.moe_weighted_sum_rms_norm(y_big, s_big, nw_big, 1e-5)
    r_big = mx.fast.rms_norm(
        mx.sum(y_big.astype(mx.float32) * s_big[..., None].astype(mx.float32), axis=-2).astype(mx.bfloat16),
        nw_big,
        1e-5,
    )
    mx.eval(o_big, r_big)
    assert is_bit_equal(o_big, r_big)

    # Full W3-3 MoE FFN tail inside mx.compile: wsum+norm -> up_proj+shared_out
    W_up = (mx.random.normal((3072, 768)) * 0.02).astype(mx.bfloat16)
    y_e = mx.random.normal((1, 4, 10, 1, 768)).astype(mx.bfloat16)
    sc = mx.random.uniform(shape=(1, 4, 10)).astype(mx.float32)
    shared = mx.random.normal((1, 4, 3072)).astype(mx.bfloat16)
    mx.eval(W_up, y_e, sc, shared)

    def tail(ye, s, sh):
        normed = K.moe_weighted_sum_rms_norm(ye, s, nw, 1e-5)
        return K.bf16_gemv_add(normed, W_up, sh)

    c_tail = mx.compile(tail)
    e_out = tail(y_e, sc, shared)
    c_out = c_tail(y_e, sc, shared)
    mx.eval(e_out, c_out)
    assert is_bit_equal(e_out, c_out)


# ---------------------------------------------------------------------------
# 7. W3-1 — install_skinny_bf16_linears fusion-safe full-trunk coverage test
# ---------------------------------------------------------------------------
class _MockGDPAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.wqkv_gate = nn.Linear(64, 128, bias=False)
        self.w_decay_beta = nn.Linear(64, 16, bias=False)
        self.o_proj = nn.Linear(64, 64, bias=False)


class _MockIndexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_b = nn.Linear(64, 64, bias=False)
        self.wk = nn.Linear(64, 32, bias=False)
        self.weights_proj = nn.Linear(64, 4, bias=False)


class _MockDSAAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = nn.Linear(64, 128, bias=False)
        self.o_proj = nn.Linear(64, 64, bias=False)
        self.indexer = _MockIndexer()


class _MockClampedFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.clamp_scale = 16.0
        self.w1 = nn.Linear(64, 128, bias=False)
        self.w2 = nn.Linear(128, 64, bias=False)


class _MockLatentMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(64, 32, bias=False)
        self.routed_expert_down_proj = nn.Linear(64, 32, bias=False)
        self.routed_expert_up_proj = nn.Linear(32, 64, bias=False)
        self.shared_experts = _MockClampedFFN()


class _MockLayer(nn.Module):
    def __init__(self, attn, mlp):
        super().__init__()
        self.self_attn = attn
        self.mlp = mlp


class _MockLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = [
            _MockLayer(_MockGDPAttn(), _MockClampedFFN()),
            _MockLayer(_MockDSAAttn(), _MockLatentMoE()),
        ]
        self.lm_head = nn.Linear(64, 256, bias=False)
        self.mtp = nn.Module()
        self.mtp.eagle_linear = nn.Linear(128, 64, bias=False)
        self.vision_tower = nn.Module()
        self.vision_tower.proj = nn.Linear(64, 64, bias=False)
        self.set_dtype(mx.bfloat16)


def test_install_skinny_bf16_linears_fusion_safe_and_full():
    # 1. Default fusion-safe mode: patches all non-GDP/non-fused BF16 trunk linears,
    #    leaves GDP/DSA external-fused & crelu2 w1 as plain `type(m) is nn.Linear`!
    m1 = _MockLM()
    mx.eval(m1.parameters())
    params_before = sorted(k for k, _ in nn.utils.tree_flatten(m1.parameters()))

    report = K.install_skinny_bf16_linears(m1)
    params_after = sorted(k for k, _ in nn.utils.tree_flatten(m1.parameters()))
    assert params_before == params_after  # exact parameter tree preserved!

    patched = set(report["patched_paths"])
    expected_patched = {
        "model.layers.0.mlp.w2",
        "model.layers.1.self_attn.o_proj",
        "model.layers.1.self_attn.indexer.wq_b",
        "model.layers.1.mlp.gate",
        "model.layers.1.mlp.routed_expert_down_proj",
        "model.layers.1.mlp.routed_expert_up_proj",
        "model.layers.1.mlp.shared_experts.w2",
    }
    assert patched == expected_patched
    # External fused projections keep exact `type(mod) is nn.Linear`!
    assert type(m1.model.layers[0].self_attn.wqkv_gate) is nn.Linear
    assert type(m1.model.layers[0].self_attn.w_decay_beta) is nn.Linear
    assert type(m1.model.layers[0].self_attn.o_proj) is nn.Linear
    assert type(m1.model.layers[1].self_attn.qkv_proj) is nn.Linear
    assert type(m1.model.layers[1].self_attn.indexer.wk) is nn.Linear
    assert type(m1.model.layers[1].self_attn.indexer.weights_proj) is nn.Linear
    # crelu2 w1, lm_head, mtp, vision stay untouched!
    assert type(m1.model.layers[0].mlp.w1) is nn.Linear
    assert type(m1.model.layers[1].mlp.shared_experts.w1) is nn.Linear
    assert type(m1.lm_head) is nn.Linear
    assert type(m1.mtp.eagle_linear) is nn.Linear
    assert type(m1.vision_tower.proj) is nn.Linear
    # Patched linears are still isinstance(..., nn.Linear) and run cleanly at M=4!
    assert isinstance(m1.model.layers[1].self_attn.o_proj, nn.Linear)
    assert K.is_plain_bf16_linear(m1.model.layers[1].self_attn.o_proj)
    x = mx.random.normal((1, 4, 64)).astype(mx.bfloat16)
    y = m1.model.layers[1].self_attn.o_proj(x)
    ref = (x.astype(mx.float32) @ m1.model.layers[1].self_attn.o_proj.weight.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(y, ref)
    assert_bf16_close(y, ref, max_ulp=1)

    # Idempotent second call patches 0 additional modules
    report2 = K.install_skinny_bf16_linears(m1)
    assert report2["patched_count"] == 0

    # 2. Standalone mode (`skip_external_fused=False`): also covers GDP + DSA qkv/wk/wp!
    m2 = _MockLM()
    mx.eval(m2.parameters())
    rep_all = K.install_skinny_bf16_linears(m2, skip_external_fused=False)
    assert rep_all["patched_count"] == len(expected_patched) + 6
    assert type(m2.model.layers[0].self_attn.wqkv_gate) is K.SkinnyBF16Linear
    assert type(m2.model.layers[1].self_attn.qkv_proj) is K.SkinnyBF16Linear
    assert type(m2.lm_head) is nn.Linear  # still never touches lm_head!
