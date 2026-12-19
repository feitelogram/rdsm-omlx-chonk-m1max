# SPDX-License-Identifier: Apache-2.0
"""M1 Max (applegpu_g13s, zero-NAX) 128-bit `vec8` Cross-Layer WideResidual Fusion Kernels.

Targets NemoChonk-Nano's 40 decoder layers (3-stream wide residual, `D=3072`):
1. `wide_write_and_read2_normed_v8`: Fuses layer `i`'s end-of-layer `wide_write` with
   layer `i+1`'s MoE `wide_read2_rms_norm` (`28` inter-layer boundaries/cycle!).
2. `wide_write_and_read_normed_v8`: Fuses `wide_write` + single `wide_read_rms_norm`
   (`32` intra-layer `attn_write + ffn_read` + `11` inter-layer non-MoE boundaries = `43`/cycle!).
3. `wide_write_and_final_norm_v8`: Fuses Layer 39's final `wide_write` + `wide_residual_readout`
   + `model.norm` WITHOUT writing the dead `out_streams` back to DRAM (`1` boundary/cycle!).
4. `run_wide_residual_layers_fused(...)`: Drop-in cross-layer orchestrator for
   `MistralLarge5Model.__call__` eliminating **40 Metal dispatches & 40 3-stream DRAM
   round-trips/cycle** (plus accelerating all 32 intra-layer boundaries by `1.4x`!).

All kernels use 128-bit `vec<T_IO, 8>` coalesced loads/stores (`384` threads = `12` SGs ×
`1` `vec8`/thread -> ZERO inner loop for `D=3072`!), 64-bit (`size_t`) indexing, pure FP32
accumulators, ZERO NAX instructions, and ZERO `-INFINITY` fast-math hazards.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Callable, Optional

import mlx.core as mx

_WIDERES_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""


def _as_f32(x: mx.array) -> mx.array:
    return x if x.dtype == mx.float32 else x.astype(mx.float32)


_as_contig_f32 = _as_f32


@lru_cache(maxsize=32)
def _cached_f32_pair(a: float, b: float) -> mx.array:
    return mx.array([float(a), float(b)], dtype=mx.float32)


_TEMPLATE_CACHE: dict[mx.Dtype, list[tuple[str, Any]]] = {}
_READ1_TEMPLATE_CACHE: dict[tuple[mx.Dtype, mx.Dtype], list[tuple[str, Any]]] = {}
_READ2_TEMPLATE_CACHE: dict[tuple[mx.Dtype, mx.Dtype, mx.Dtype], list[tuple[str, Any]]] = {}


def _get_io_template(dt: mx.Dtype) -> list[tuple[str, Any]]:
    t = _TEMPLATE_CACHE.get(dt)
    if t is None:
        t = [("T_IO", dt)]
        _TEMPLATE_CACHE[dt] = t
    return t


def _get_read1_template(dt: mx.Dtype, dt1: mx.Dtype) -> list[tuple[str, Any]]:
    key = (dt, dt1)
    t = _READ1_TEMPLATE_CACHE.get(key)
    if t is None:
        t = [("T_IO", dt), ("T_OUT1", dt1)]
        _READ1_TEMPLATE_CACHE[key] = t
    return t


def _get_read2_template(
    dt: mx.Dtype, dt1: mx.Dtype, dt2: mx.Dtype
) -> list[tuple[str, Any]]:
    key = (dt, dt1, dt2)
    t = _READ2_TEMPLATE_CACHE.get(key)
    if t is None:
        t = [("T_IO", dt), ("T_OUT1", dt1), ("T_OUT2", dt2)]
        _READ2_TEMPLATE_CACHE[key] = t
    return t


def _choose_vec8_tg(hidden: int) -> int:
    """Choose threadgroup width (multiple of 32) so every thread owns 1..2 `vec8`s (<=16 elems)."""
    d8 = hidden // 8
    if d8 <= 384:
        # D=3072 -> d8=384 -> tg=384 (12 SGs, EXACTLY 1 vec8/thread, ZERO loop!)
        return max(32, ((d8 + 31) // 32) * 32)
    # D=4096 -> d8=512 -> tg=256 (8 SGs, 2 vec8s/thread)
    return 256


# ---------------------------------------------------------------------------
# 1. 128-bit `vec8` Fused WideResidual Write + Dual Read-Normed (28 MoE boundaries)
# ---------------------------------------------------------------------------

_WR_WRITE_READ2_V8_SOURCE = """
    // 128-bit vec<T_IO, 8> fused WideResidual write + dual read-normed (mixer + MoE shortcut).
    // Grid: (TG, N, 1), Threadgroup: (TG, 1, 1); requires D % 8 == 0, D <= 4096, S <= 8,
    // and TG >= ceil(D / 16) (so each thread handles <= 2 vec8s -> only 32 fp32 regs!).
    // Wave 16 (`W16-GDP`): For NemoChonk S=3, D=3072, TG=384 (12 SGs, 1 vec8/thread):
    //   - ZERO loop, -16 live FP32 regs, and ONLY 1 BARRIER TOTAL (eliminates Barrier #1 via
    //     per-SG simd_broadcast of logits & Barrier #3 via all-SG simd_sum of sg1/sg2 ->
    //     cuts 216 -> 72 full-TG barriers/cycle, 1.20x-1.22x faster at T=1..5, 0-ULP bit-exact!).
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint nsg  = (tg + 31u) >> 5;
    const uint row  = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0], S = streams_shape[1], D = streams_shape[2];
    if (row >= N) return;

    const float mf  = params[0];
    const float eps = params[1];
    const uint D8 = D >> 3;
    const size_t base8 = (size_t)row * S * D8;
    const size_t ub8   = (size_t)row * D8;
    const size_t Ds8   = (size_t)D8;
    const device vec<T_IO, 8>* s8 = (const device vec<T_IO, 8>*)streams;
    const device vec<T_IO, 8>* u8 = (const device vec<T_IO, 8>*)update;
    device vec<T_IO, 8>* os8 = (device vec<T_IO, 8>*)out_streams;
    device vec<T_OUT1, 8>* o18 = (device vec<T_OUT1, 8>*)out1;
    device vec<T_OUT2, 8>* o28 = (device vec<T_OUT2, 8>*)out2;
    const device vec<T_IO, 8>* nw18 = (const device vec<T_IO, 8>*)weight1;
    const device vec<T_IO, 8>* nw28 = (const device vec<T_IO, 8>*)weight2;

    threadgroup float sg1[16], sg2[16];

    if (S == 3u && D8 == tg) {
        float wl_l = 0.0f, rl_l = 0.0f, f1_l = 0.0f, f2_l = 0.0f;
        if (lane < 3u) {
            wl_l = 2.0f / (1.0f + exp(-write_logit[lane]));
            rl_l = 1.0f - mf / (1.0f + exp(retention_logit[lane]));
            f1_l = float(T_IO(1.0f / (1.0f + exp(-read_logit1[lane]))));
            f2_l = float(T_IO(1.0f / (1.0f + exp(-read_logit2[lane]))));
        }
        const float4 w0(simd_broadcast(wl_l, 0)), w1(simd_broadcast(wl_l, 1)), w2(simd_broadcast(wl_l, 2));
        const float4 r0(simd_broadcast(rl_l, 0)), r1(simd_broadcast(rl_l, 1)), r2(simd_broadcast(rl_l, 2));
        const float4 a0(simd_broadcast(f1_l, 0)), a1(simd_broadcast(f1_l, 1)), a2(simd_broadcast(f1_l, 2));
        const float4 b0(simd_broadcast(f2_l, 0)), b1(simd_broadcast(f2_l, 1)), b2(simd_broadcast(f2_l, 2));

        vec<T_IO, 8> uv  = u8[ub8 + tid];
        vec<T_IO, 8> sv0 = s8[base8 + tid];
        vec<T_IO, 8> sv1 = s8[base8 + Ds8 + tid];
        vec<T_IO, 8> sv2 = s8[base8 + 2 * Ds8 + tid];

        float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
        float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));

        float4 x0l = fma(ul, w0, float4(float(sv0[0]), float(sv0[1]), float(sv0[2]), float(sv0[3])) * r0);
        float4 x0h = fma(uh, w0, float4(float(sv0[4]), float(sv0[5]), float(sv0[6]), float(sv0[7])) * r0);
        vec<T_IO, 8> o0(T_IO(x0l.x), T_IO(x0l.y), T_IO(x0l.z), T_IO(x0l.w),
                        T_IO(x0h.x), T_IO(x0h.y), T_IO(x0h.z), T_IO(x0h.w));
        os8[base8 + tid] = o0;

        float4 x1l = fma(ul, w1, float4(float(sv1[0]), float(sv1[1]), float(sv1[2]), float(sv1[3])) * r1);
        float4 x1h = fma(uh, w1, float4(float(sv1[4]), float(sv1[5]), float(sv1[6]), float(sv1[7])) * r1);
        vec<T_IO, 8> o1(T_IO(x1l.x), T_IO(x1l.y), T_IO(x1l.z), T_IO(x1l.w),
                        T_IO(x1h.x), T_IO(x1h.y), T_IO(x1h.z), T_IO(x1h.w));
        os8[base8 + Ds8 + tid] = o1;

        float4 x2l = fma(ul, w2, float4(float(sv2[0]), float(sv2[1]), float(sv2[2]), float(sv2[3])) * r2);
        float4 x2h = fma(uh, w2, float4(float(sv2[4]), float(sv2[5]), float(sv2[6]), float(sv2[7])) * r2);
        vec<T_IO, 8> o2(T_IO(x2l.x), T_IO(x2l.y), T_IO(x2l.z), T_IO(x2l.w),
                        T_IO(x2h.x), T_IO(x2h.y), T_IO(x2h.z), T_IO(x2h.w));
        os8[base8 + 2 * Ds8 + tid] = o2;

        float4 f0l = float4(float(o0[0]), float(o0[1]), float(o0[2]), float(o0[3]));
        float4 f0h = float4(float(o0[4]), float(o0[5]), float(o0[6]), float(o0[7]));
        float4 f1l = float4(float(o1[0]), float(o1[1]), float(o1[2]), float(o1[3]));
        float4 f1h = float4(float(o1[4]), float(o1[5]), float(o1[6]), float(o1[7]));
        float4 f2l = float4(float(o2[0]), float(o2[1]), float(o2[2]), float(o2[3]));
        float4 f2h = float4(float(o2[4]), float(o2[5]), float(o2[6]), float(o2[7]));

        float4 c1l = fma(a2, f2l, fma(a1, f1l, a0 * f0l));
        float4 c1h = fma(a2, f2h, fma(a1, f1h, a0 * f0h));
        c1l = float4(float(T_IO(c1l.x)), float(T_IO(c1l.y)), float(T_IO(c1l.z)), float(T_IO(c1l.w)));
        c1h = float4(float(T_IO(c1h.x)), float(T_IO(c1h.y)), float(T_IO(c1h.z)), float(T_IO(c1h.w)));
        float sq1 = dot(c1l, c1l) + dot(c1h, c1h);

        float4 c2l = fma(b2, f2l, fma(b1, f1l, b0 * f0l));
        float4 c2h = fma(b2, f2h, fma(b1, f1h, b0 * f0h));
        c2l = float4(float(T_IO(c2l.x)), float(T_IO(c2l.y)), float(T_IO(c2l.z)), float(T_IO(c2l.w)));
        c2h = float4(float(T_IO(c2h.x)), float(T_IO(c2h.y)), float(T_IO(c2h.z)), float(T_IO(c2h.w)));
        float sq2 = dot(c2l, c2l) + dot(c2h, c2h);

        float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
        if (lane == 0u) { sg1[sg] = s1; sg2[sg] = s2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float t1 = simd_sum((lane < nsg) ? sg1[lane] : 0.0f);
        float t2 = simd_sum((lane < nsg) ? sg2[lane] : 0.0f);
        const float4 inv1(rsqrt(t1 / float(D) + eps));
        const float4 inv2(rsqrt(t2 / float(D) + eps));

        vec<T_IO, 8> wv1 = nw18[tid];
        float4 r1l = c1l * inv1 * float4(float(wv1[0]), float(wv1[1]), float(wv1[2]), float(wv1[3]));
        float4 r1h = c1h * inv1 * float4(float(wv1[4]), float(wv1[5]), float(wv1[6]), float(wv1[7]));
        o18[ub8 + tid] = vec<T_OUT1, 8>(T_OUT1(r1l.x), T_OUT1(r1l.y), T_OUT1(r1l.z), T_OUT1(r1l.w),
                                        T_OUT1(r1h.x), T_OUT1(r1h.y), T_OUT1(r1h.z), T_OUT1(r1h.w));

        vec<T_IO, 8> wv2 = nw28[tid];
        float4 r2l = c2l * inv2 * float4(float(wv2[0]), float(wv2[1]), float(wv2[2]), float(wv2[3]));
        float4 r2h = c2h * inv2 * float4(float(wv2[4]), float(wv2[5]), float(wv2[6]), float(wv2[7]));
        o28[ub8 + tid] = vec<T_OUT2, 8>(T_OUT2(r2l.x), T_OUT2(r2l.y), T_OUT2(r2l.z), T_OUT2(r2l.w),
                                        T_OUT2(r2h.x), T_OUT2(r2h.y), T_OUT2(r2h.z), T_OUT2(r2h.w));
        return;
    }

    threadgroup float w_sh[8], ret_sh[8], f1_sh[8], f2_sh[8];
    if (tid < S) {
        w_sh[tid]   = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
        f1_sh[tid]  = float(T_IO(1.0f / (1.0f + exp(-read_logit1[tid]))));
        f2_sh[tid]  = float(T_IO(1.0f / (1.0f + exp(-read_logit2[tid]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 m1_lo[2], m1_hi[2];
    float4 m2_lo[2], m2_hi[2];
    float sq1 = 0.0f, sq2 = 0.0f;

    uint k = 0;
    if (S == 3u) {
        const float4 w0(w_sh[0]), w1(w_sh[1]), w2(w_sh[2]);
        const float4 r0(ret_sh[0]), r1(ret_sh[1]), r2(ret_sh[2]);
        const float4 a0(f1_sh[0]), a1(f1_sh[1]), a2(f1_sh[2]);
        const float4 b0(f2_sh[0]), b1(f2_sh[1]), b2(f2_sh[2]);
        for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
            vec<T_IO, 8> uv  = u8[ub8 + c8];
            vec<T_IO, 8> sv0 = s8[base8 + c8];
            vec<T_IO, 8> sv1 = s8[base8 + Ds8 + c8];
            vec<T_IO, 8> sv2 = s8[base8 + 2 * Ds8 + c8];

            float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
            float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));

            float4 x0l = fma(ul, w0, float4(float(sv0[0]), float(sv0[1]), float(sv0[2]), float(sv0[3])) * r0);
            float4 x0h = fma(uh, w0, float4(float(sv0[4]), float(sv0[5]), float(sv0[6]), float(sv0[7])) * r0);
            vec<T_IO, 8> o0(T_IO(x0l.x), T_IO(x0l.y), T_IO(x0l.z), T_IO(x0l.w),
                            T_IO(x0h.x), T_IO(x0h.y), T_IO(x0h.z), T_IO(x0h.w));
            os8[base8 + c8] = o0;

            float4 x1l = fma(ul, w1, float4(float(sv1[0]), float(sv1[1]), float(sv1[2]), float(sv1[3])) * r1);
            float4 x1h = fma(uh, w1, float4(float(sv1[4]), float(sv1[5]), float(sv1[6]), float(sv1[7])) * r1);
            vec<T_IO, 8> o1(T_IO(x1l.x), T_IO(x1l.y), T_IO(x1l.z), T_IO(x1l.w),
                            T_IO(x1h.x), T_IO(x1h.y), T_IO(x1h.z), T_IO(x1h.w));
            os8[base8 + Ds8 + c8] = o1;

            float4 x2l = fma(ul, w2, float4(float(sv2[0]), float(sv2[1]), float(sv2[2]), float(sv2[3])) * r2);
            float4 x2h = fma(uh, w2, float4(float(sv2[4]), float(sv2[5]), float(sv2[6]), float(sv2[7])) * r2);
            vec<T_IO, 8> o2(T_IO(x2l.x), T_IO(x2l.y), T_IO(x2l.z), T_IO(x2l.w),
                            T_IO(x2h.x), T_IO(x2h.y), T_IO(x2h.z), T_IO(x2h.w));
            os8[base8 + 2 * Ds8 + c8] = o2;

            float4 f0l = float4(float(o0[0]), float(o0[1]), float(o0[2]), float(o0[3]));
            float4 f0h = float4(float(o0[4]), float(o0[5]), float(o0[6]), float(o0[7]));
            float4 f1l = float4(float(o1[0]), float(o1[1]), float(o1[2]), float(o1[3]));
            float4 f1h = float4(float(o1[4]), float(o1[5]), float(o1[6]), float(o1[7]));
            float4 f2l = float4(float(o2[0]), float(o2[1]), float(o2[2]), float(o2[3]));
            float4 f2h = float4(float(o2[4]), float(o2[5]), float(o2[6]), float(o2[7]));

            float4 c1l = fma(a2, f2l, fma(a1, f1l, a0 * f0l));
            float4 c1h = fma(a2, f2h, fma(a1, f1h, a0 * f0h));
            c1l = float4(float(T_IO(c1l.x)), float(T_IO(c1l.y)), float(T_IO(c1l.z)), float(T_IO(c1l.w)));
            c1h = float4(float(T_IO(c1h.x)), float(T_IO(c1h.y)), float(T_IO(c1h.z)), float(T_IO(c1h.w)));
            m1_lo[k] = c1l; m1_hi[k] = c1h;
            sq1 += dot(c1l, c1l) + dot(c1h, c1h);

            float4 c2l = fma(b2, f2l, fma(b1, f1l, b0 * f0l));
            float4 c2h = fma(b2, f2h, fma(b1, f1h, b0 * f0h));
            c2l = float4(float(T_IO(c2l.x)), float(T_IO(c2l.y)), float(T_IO(c2l.z)), float(T_IO(c2l.w)));
            c2h = float4(float(T_IO(c2h.x)), float(T_IO(c2h.y)), float(T_IO(c2h.z)), float(T_IO(c2h.w)));
            m2_lo[k] = c2l; m2_hi[k] = c2h;
            sq2 += dot(c2l, c2l) + dot(c2h, c2h);
        }
    } else {
        for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
            vec<T_IO, 8> uv = u8[ub8 + c8];
            float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
            float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));
            float4 m1l(0.0f), m1h(0.0f), m2l(0.0f), m2h(0.0f);
            for (uint s = 0; s < S; ++s) {
                size_t off = base8 + (size_t)s * Ds8 + c8;
                vec<T_IO, 8> sv = s8[off];
                float4 xl = fma(ul, float4(w_sh[s]), float4(float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])) * ret_sh[s]);
                float4 xh = fma(uh, float4(w_sh[s]), float4(float(sv[4]), float(sv[5]), float(sv[6]), float(sv[7])) * ret_sh[s]);
                vec<T_IO, 8> xo(T_IO(xl.x), T_IO(xl.y), T_IO(xl.z), T_IO(xl.w),
                                T_IO(xh.x), T_IO(xh.y), T_IO(xh.z), T_IO(xh.w));
                os8[off] = xo;
                float4 fl = float4(float(xo[0]), float(xo[1]), float(xo[2]), float(xo[3]));
                float4 fh = float4(float(xo[4]), float(xo[5]), float(xo[6]), float(xo[7]));
                m1l = fma(float4(f1_sh[s]), fl, m1l);
                m1h = fma(float4(f1_sh[s]), fh, m1h);
                m2l = fma(float4(f2_sh[s]), fl, m2l);
                m2h = fma(float4(f2_sh[s]), fh, m2h);
            }
            m1l = float4(float(T_IO(m1l.x)), float(T_IO(m1l.y)), float(T_IO(m1l.z)), float(T_IO(m1l.w)));
            m1h = float4(float(T_IO(m1h.x)), float(T_IO(m1h.y)), float(T_IO(m1h.z)), float(T_IO(m1h.w)));
            m2l = float4(float(T_IO(m2l.x)), float(T_IO(m2l.y)), float(T_IO(m2l.z)), float(T_IO(m2l.w)));
            m2h = float4(float(T_IO(m2h.x)), float(T_IO(m2h.y)), float(T_IO(m2h.z)), float(T_IO(m2h.w)));
            m1_lo[k] = m1l; m1_hi[k] = m1h;
            m2_lo[k] = m2l; m2_hi[k] = m2h;
            sq1 += dot(m1l, m1l) + dot(m1h, m1h);
            sq2 += dot(m2l, m2l) + dot(m2h, m2h);
        }
    }

    float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
    if (lane == 0u) { sg1[sg] = s1; sg2[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t1 = simd_sum((lane < nsg) ? sg1[lane] : 0.0f);
    float t2 = simd_sum((lane < nsg) ? sg2[lane] : 0.0f);
    const float4 inv1(rsqrt(t1 / float(D) + eps));
    const float4 inv2(rsqrt(t2 / float(D) + eps));

    k = 0;
    for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
        vec<T_IO, 8> wv1 = nw18[c8];
        float4 r1l = m1_lo[k] * inv1 * float4(float(wv1[0]), float(wv1[1]), float(wv1[2]), float(wv1[3]));
        float4 r1h = m1_hi[k] * inv1 * float4(float(wv1[4]), float(wv1[5]), float(wv1[6]), float(wv1[7]));
        o18[ub8 + c8] = vec<T_OUT1, 8>(T_OUT1(r1l.x), T_OUT1(r1l.y), T_OUT1(r1l.z), T_OUT1(r1l.w),
                                       T_OUT1(r1h.x), T_OUT1(r1h.y), T_OUT1(r1h.z), T_OUT1(r1h.w));

        vec<T_IO, 8> wv2 = nw28[c8];
        float4 r2l = m2_lo[k] * inv2 * float4(float(wv2[0]), float(wv2[1]), float(wv2[2]), float(wv2[3]));
        float4 r2h = m2_hi[k] * inv2 * float4(float(wv2[4]), float(wv2[5]), float(wv2[6]), float(wv2[7]));
        o28[ub8 + c8] = vec<T_OUT2, 8>(T_OUT2(r2l.x), T_OUT2(r2l.y), T_OUT2(r2l.z), T_OUT2(r2l.w),
                                       T_OUT2(r2h.x), T_OUT2(r2h.y), T_OUT2(r2h.z), T_OUT2(r2h.w));
    }
"""


# ---------------------------------------------------------------------------
# 2. 128-bit `vec8` Fused WideResidual Write + Single Read-Normed
#    (32 intra-layer + 11 inter-layer non-MoE + 1 final readout skipping streams write!)
# ---------------------------------------------------------------------------

_WR_WRITE_READ1_V8_SOURCE = """
    // 128-bit vec<T_IO, 8> fused WideResidual write + single read-normed.
    // Template WRITE_STREAMS=true writes `out_streams` (intra-layer & inter-layer);
    // WRITE_STREAMS=false skips writing dead `out_streams` on Layer 39 final readout!
    // Wave 16 (`W16-GDP`): 1-barrier `simd_broadcast` + zero-loop S=3, D8==tg fastpath!
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint nsg  = (tg + 31u) >> 5;
    const uint row  = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0], S = streams_shape[1], D = streams_shape[2];
    if (row >= N) return;

    const float mf  = params[0];
    const float eps = params[1];
    const uint D8 = D >> 3;
    const size_t base8 = (size_t)row * S * D8;
    const size_t ub8   = (size_t)row * D8;
    const size_t Ds8   = (size_t)D8;
    const device vec<T_IO, 8>* s8 = (const device vec<T_IO, 8>*)streams;
    const device vec<T_IO, 8>* u8 = (const device vec<T_IO, 8>*)update;
    device vec<T_OUT1, 8>* o18 = (device vec<T_OUT1, 8>*)out1;
    const device vec<T_IO, 8>* nw18 = (const device vec<T_IO, 8>*)weight1;
__OUT_STREAMS_PTR__

    threadgroup float sg1[16];

    if (S == 3u && D8 == tg) {
        const uint c8 = tid;
        float wl_l = 0.0f, rl_l = 0.0f, f1_l = 0.0f;
        if (lane < 3u) {
            wl_l = 2.0f / (1.0f + exp(-write_logit[lane]));
            rl_l = 1.0f - mf / (1.0f + exp(retention_logit[lane]));
            f1_l = float(T_IO(1.0f / (1.0f + exp(-read_logit[lane]))));
        }
        const float4 w0(simd_broadcast(wl_l, 0)), w1(simd_broadcast(wl_l, 1)), w2(simd_broadcast(wl_l, 2));
        const float4 r0(simd_broadcast(rl_l, 0)), r1(simd_broadcast(rl_l, 1)), r2(simd_broadcast(rl_l, 2));
        const float4 a0(simd_broadcast(f1_l, 0)), a1(simd_broadcast(f1_l, 1)), a2(simd_broadcast(f1_l, 2));

        vec<T_IO, 8> uv  = u8[ub8 + c8];
        vec<T_IO, 8> sv0 = s8[base8 + c8];
        vec<T_IO, 8> sv1 = s8[base8 + Ds8 + c8];
        vec<T_IO, 8> sv2 = s8[base8 + 2 * Ds8 + c8];

        float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
        float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));

        float4 x0l = fma(ul, w0, float4(float(sv0[0]), float(sv0[1]), float(sv0[2]), float(sv0[3])) * r0);
        float4 x0h = fma(uh, w0, float4(float(sv0[4]), float(sv0[5]), float(sv0[6]), float(sv0[7])) * r0);
        vec<T_IO, 8> o0(T_IO(x0l.x), T_IO(x0l.y), T_IO(x0l.z), T_IO(x0l.w),
                        T_IO(x0h.x), T_IO(x0h.y), T_IO(x0h.z), T_IO(x0h.w));

        float4 x1l = fma(ul, w1, float4(float(sv1[0]), float(sv1[1]), float(sv1[2]), float(sv1[3])) * r1);
        float4 x1h = fma(uh, w1, float4(float(sv1[4]), float(sv1[5]), float(sv1[6]), float(sv1[7])) * r1);
        vec<T_IO, 8> o1(T_IO(x1l.x), T_IO(x1l.y), T_IO(x1l.z), T_IO(x1l.w),
                        T_IO(x1h.x), T_IO(x1h.y), T_IO(x1h.z), T_IO(x1h.w));

        float4 x2l = fma(ul, w2, float4(float(sv2[0]), float(sv2[1]), float(sv2[2]), float(sv2[3])) * r2);
        float4 x2h = fma(uh, w2, float4(float(sv2[4]), float(sv2[5]), float(sv2[6]), float(sv2[7])) * r2);
        vec<T_IO, 8> o2(T_IO(x2l.x), T_IO(x2l.y), T_IO(x2l.z), T_IO(x2l.w),
                        T_IO(x2h.x), T_IO(x2h.y), T_IO(x2h.z), T_IO(x2h.w));
__STORE_S3__

        float4 f0l = float4(float(o0[0]), float(o0[1]), float(o0[2]), float(o0[3]));
        float4 f0h = float4(float(o0[4]), float(o0[5]), float(o0[6]), float(o0[7]));
        float4 f1l = float4(float(o1[0]), float(o1[1]), float(o1[2]), float(o1[3]));
        float4 f1h = float4(float(o1[4]), float(o1[5]), float(o1[6]), float(o1[7]));
        float4 f2l = float4(float(o2[0]), float(o2[1]), float(o2[2]), float(o2[3]));
        float4 f2h = float4(float(o2[4]), float(o2[5]), float(o2[6]), float(o2[7]));

        float4 c1l = fma(a2, f2l, fma(a1, f1l, a0 * f0l));
        float4 c1h = fma(a2, f2h, fma(a1, f1h, a0 * f0h));
        c1l = float4(float(T_IO(c1l.x)), float(T_IO(c1l.y)), float(T_IO(c1l.z)), float(T_IO(c1l.w)));
        c1h = float4(float(T_IO(c1h.x)), float(T_IO(c1h.y)), float(T_IO(c1h.z)), float(T_IO(c1h.w)));
        float sq1 = dot(c1l, c1l) + dot(c1h, c1h);

        float s1 = simd_sum(sq1);
        if (lane == 0u) sg1[sg] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float t1 = simd_sum((lane < nsg) ? sg1[lane] : 0.0f);
        const float4 inv1(rsqrt(t1 / float(D) + eps));
        vec<T_IO, 8> wv1 = nw18[c8];
        float4 r1l = c1l * inv1 * float4(float(wv1[0]), float(wv1[1]), float(wv1[2]), float(wv1[3]));
        float4 r1h = c1h * inv1 * float4(float(wv1[4]), float(wv1[5]), float(wv1[6]), float(wv1[7]));
        o18[ub8 + c8] = vec<T_OUT1, 8>(T_OUT1(r1l.x), T_OUT1(r1l.y), T_OUT1(r1l.z), T_OUT1(r1l.w),
                                       T_OUT1(r1h.x), T_OUT1(r1h.y), T_OUT1(r1h.z), T_OUT1(r1h.w));
        return;
    }

    threadgroup float w_sh[8], ret_sh[8], f1_sh[8];
    if (tid < S) {
        w_sh[tid]   = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
        f1_sh[tid]  = float(T_IO(1.0f / (1.0f + exp(-read_logit[tid]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 m1_lo[2], m1_hi[2];
    float sq1 = 0.0f;

    uint k = 0;
    if (S == 3u) {
        const float4 w0(w_sh[0]), w1(w_sh[1]), w2(w_sh[2]);
        const float4 r0(ret_sh[0]), r1(ret_sh[1]), r2(ret_sh[2]);
        const float4 a0(f1_sh[0]), a1(f1_sh[1]), a2(f1_sh[2]);
        for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
            vec<T_IO, 8> uv  = u8[ub8 + c8];
            vec<T_IO, 8> sv0 = s8[base8 + c8];
            vec<T_IO, 8> sv1 = s8[base8 + Ds8 + c8];
            vec<T_IO, 8> sv2 = s8[base8 + 2 * Ds8 + c8];

            float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
            float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));

            float4 x0l = fma(ul, w0, float4(float(sv0[0]), float(sv0[1]), float(sv0[2]), float(sv0[3])) * r0);
            float4 x0h = fma(uh, w0, float4(float(sv0[4]), float(sv0[5]), float(sv0[6]), float(sv0[7])) * r0);
            vec<T_IO, 8> o0(T_IO(x0l.x), T_IO(x0l.y), T_IO(x0l.z), T_IO(x0l.w),
                            T_IO(x0h.x), T_IO(x0h.y), T_IO(x0h.z), T_IO(x0h.w));

            float4 x1l = fma(ul, w1, float4(float(sv1[0]), float(sv1[1]), float(sv1[2]), float(sv1[3])) * r1);
            float4 x1h = fma(uh, w1, float4(float(sv1[4]), float(sv1[5]), float(sv1[6]), float(sv1[7])) * r1);
            vec<T_IO, 8> o1(T_IO(x1l.x), T_IO(x1l.y), T_IO(x1l.z), T_IO(x1l.w),
                            T_IO(x1h.x), T_IO(x1h.y), T_IO(x1h.z), T_IO(x1h.w));

            float4 x2l = fma(ul, w2, float4(float(sv2[0]), float(sv2[1]), float(sv2[2]), float(sv2[3])) * r2);
            float4 x2h = fma(uh, w2, float4(float(sv2[4]), float(sv2[5]), float(sv2[6]), float(sv2[7])) * r2);
            vec<T_IO, 8> o2(T_IO(x2l.x), T_IO(x2l.y), T_IO(x2l.z), T_IO(x2l.w),
                            T_IO(x2h.x), T_IO(x2h.y), T_IO(x2h.z), T_IO(x2h.w));
__STORE_S3__

            float4 f0l = float4(float(o0[0]), float(o0[1]), float(o0[2]), float(o0[3]));
            float4 f0h = float4(float(o0[4]), float(o0[5]), float(o0[6]), float(o0[7]));
            float4 f1l = float4(float(o1[0]), float(o1[1]), float(o1[2]), float(o1[3]));
            float4 f1h = float4(float(o1[4]), float(o1[5]), float(o1[6]), float(o1[7]));
            float4 f2l = float4(float(o2[0]), float(o2[1]), float(o2[2]), float(o2[3]));
            float4 f2h = float4(float(o2[4]), float(o2[5]), float(o2[6]), float(o2[7]));

            float4 c1l = fma(a2, f2l, fma(a1, f1l, a0 * f0l));
            float4 c1h = fma(a2, f2h, fma(a1, f1h, a0 * f0h));
            c1l = float4(float(T_IO(c1l.x)), float(T_IO(c1l.y)), float(T_IO(c1l.z)), float(T_IO(c1l.w)));
            c1h = float4(float(T_IO(c1h.x)), float(T_IO(c1h.y)), float(T_IO(c1h.z)), float(T_IO(c1h.w)));
            m1_lo[k] = c1l; m1_hi[k] = c1h;
            sq1 += dot(c1l, c1l) + dot(c1h, c1h);
        }
    } else {
        for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
            vec<T_IO, 8> uv = u8[ub8 + c8];
            float4 ul = float4(float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3]));
            float4 uh = float4(float(uv[4]), float(uv[5]), float(uv[6]), float(uv[7]));
            float4 m1l(0.0f), m1h(0.0f);
            for (uint s = 0; s < S; ++s) {
                size_t off = base8 + (size_t)s * Ds8 + c8;
                vec<T_IO, 8> sv = s8[off];
                float4 xl = fma(ul, float4(w_sh[s]), float4(float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])) * ret_sh[s]);
                float4 xh = fma(uh, float4(w_sh[s]), float4(float(sv[4]), float(sv[5]), float(sv[6]), float(sv[7])) * ret_sh[s]);
                vec<T_IO, 8> xo(T_IO(xl.x), T_IO(xl.y), T_IO(xl.z), T_IO(xl.w),
                                T_IO(xh.x), T_IO(xh.y), T_IO(xh.z), T_IO(xh.w));
__STORE_SN__
                float4 fl = float4(float(xo[0]), float(xo[1]), float(xo[2]), float(xo[3]));
                float4 fh = float4(float(xo[4]), float(xo[5]), float(xo[6]), float(xo[7]));
                m1l = fma(float4(f1_sh[s]), fl, m1l);
                m1h = fma(float4(f1_sh[s]), fh, m1h);
            }
            m1l = float4(float(T_IO(m1l.x)), float(T_IO(m1l.y)), float(T_IO(m1l.z)), float(T_IO(m1l.w)));
            m1h = float4(float(T_IO(m1h.x)), float(T_IO(m1h.y)), float(T_IO(m1h.z)), float(T_IO(m1h.w)));
            m1_lo[k] = m1l; m1_hi[k] = m1h;
            sq1 += dot(m1l, m1l) + dot(m1h, m1h);
        }
    }

    float s1 = simd_sum(sq1);
    if (lane == 0u) sg1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t1 = simd_sum((lane < nsg) ? sg1[lane] : 0.0f);
    const float4 inv1(rsqrt(t1 / float(D) + eps));

    k = 0;
    for (uint c8 = tid; c8 < D8; c8 += tg, ++k) {
        vec<T_IO, 8> wv1 = nw18[c8];
        float4 r1l = m1_lo[k] * inv1 * float4(float(wv1[0]), float(wv1[1]), float(wv1[2]), float(wv1[3]));
        float4 r1h = m1_hi[k] * inv1 * float4(float(wv1[4]), float(wv1[5]), float(wv1[6]), float(wv1[7]));
        o18[ub8 + c8] = vec<T_OUT1, 8>(T_OUT1(r1l.x), T_OUT1(r1l.y), T_OUT1(r1l.z), T_OUT1(r1l.w),
                                       T_OUT1(r1h.x), T_OUT1(r1h.y), T_OUT1(r1h.z), T_OUT1(r1h.w));
    }
"""

_WR_WRITE_READ1_WITH_STREAMS_SOURCE = (
    _WR_WRITE_READ1_V8_SOURCE.replace(
        "__OUT_STREAMS_PTR__",
        "    device vec<T_IO, 8>* os8 = (device vec<T_IO, 8>*)out_streams;",
    )
    .replace(
        "__STORE_S3__",
        "            os8[base8 + c8] = o0;\n"
        "            os8[base8 + Ds8 + c8] = o1;\n"
        "            os8[base8 + 2 * Ds8 + c8] = o2;",
    )
    .replace("__STORE_SN__", "                os8[off] = xo;")
)

_WR_WRITE_FINAL_SOURCE = (
    _WR_WRITE_READ1_V8_SOURCE.replace("__OUT_STREAMS_PTR__", "")
    .replace("__STORE_S3__", "")
    .replace("__STORE_SN__", "")
)


@lru_cache(maxsize=2)
def _get_wr_write_read2_v8_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_wr_write_read2_v8",
        input_names=[
            "streams",
            "update",
            "write_logit",
            "retention_logit",
            "read_logit1",
            "weight1",
            "read_logit2",
            "weight2",
            "params",
        ],
        output_names=["out_streams", "out1", "out2"],
        source=_WR_WRITE_READ2_V8_SOURCE,
        header=_WIDERES_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _get_wr_write_read1_v8_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_wr_write_read1_v8",
        input_names=[
            "streams",
            "update",
            "write_logit",
            "retention_logit",
            "read_logit",
            "weight1",
            "params",
        ],
        output_names=["out_streams", "out1"],
        source=_WR_WRITE_READ1_WITH_STREAMS_SOURCE,
        header=_WIDERES_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _get_wr_write_final_v8_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_wr_write_final_v8",
        input_names=[
            "streams",
            "update",
            "write_logit",
            "retention_logit",
            "read_logit",
            "weight1",
            "params",
        ],
        output_names=["out1"],
        source=_WR_WRITE_FINAL_SOURCE,
        header=_WIDERES_HEADER,
        ensure_row_contiguous=True,
    )


def _wide_write_fallback(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
    retention = 1.0 - float(max_forget) * mx.sigmoid(-retention_logit.astype(mx.float32))
    out = (
        streams.astype(mx.float32) * retention[:, None]
        + update.astype(mx.float32)[..., None, :] * write_w[:, None]
    )
    return out.astype(streams.dtype)


def _wide_read_rms_fallback(
    streams: mx.array,
    read_logit: mx.array,
    weight: mx.array,
    eps: float,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
    mix = mx.sum(
        streams.astype(mx.float32) * factors.astype(mx.float32)[:, None],
        axis=-2,
    ).astype(streams.dtype)
    mix_f = mix.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(mix_f * mix_f, axis=-1, keepdims=True) + float(eps))
    return (mix_f * inv * weight.astype(mx.float32)).astype(
        streams.dtype if out_dtype is None else out_dtype
    )


def wide_write_and_read2_normed_v8(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit1: mx.array,
    norm_weight1: mx.array,
    read_logit2: mx.array,
    norm_weight2: mx.array,
    eps: float,
    *,
    out1_dtype: mx.Dtype | None = None,
    out2_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """128-bit `vec8` fused WideResidual write + next-layer dual read-normed (28 MoE boundaries).

    Wave 19 (`W19-FP16-NORM-FEED`) ready: optional `out1_dtype` / `out2_dtype` (e.g. `mx.float16`)
    emits native `half` directly from the RMSNorm epilogue with 0 extra dispatches while keeping
    `streams` in `T_IO` (`bfloat16`). Default `None` preserves `streams.dtype` (0 overhead).
    """
    orig_shape = streams.shape
    lead_shape = orig_shape[:-2]
    num_streams, hidden = orig_shape[-2], orig_shape[-1]
    h_shape = (*lead_shape, hidden)
    num_rows = 1
    for d in lead_shape:
        num_rows *= d
    dt = streams.dtype
    dt1 = dt if out1_dtype is None else out1_dtype
    dt2 = dt if out2_dtype is None else out2_dtype
    if num_rows == 0 or hidden == 0:
        return (
            mx.zeros(orig_shape, dtype=dt),
            mx.zeros(h_shape, dtype=dt1),
            mx.zeros(h_shape, dtype=dt2),
        )

    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 4096
        or (hidden & 7) != 0
        or update.dtype != dt
        or norm_weight1.dtype != dt
        or norm_weight2.dtype != dt
        or dt not in (mx.bfloat16, mx.float16)
        or dt1 not in (mx.bfloat16, mx.float16)
        or dt2 not in (mx.bfloat16, mx.float16)
    ):
        ns = _wide_write_fallback(streams, update, write_logit, retention_logit, max_forget)
        n1 = _wide_read_rms_fallback(ns, read_logit1, norm_weight1, eps, out_dtype=dt1)
        n2 = _wide_read_rms_fallback(ns, read_logit2, norm_weight2, eps, out_dtype=dt2)
        return ns, n1, n2

    tg = _choose_vec8_tg(hidden)
    out_s, out1, out2 = _get_wr_write_read2_v8_kernel()(
        inputs=[
            streams.reshape(num_rows, num_streams, hidden),
            update.reshape(num_rows, hidden),
            _as_f32(write_logit),
            _as_f32(retention_logit),
            _as_f32(read_logit1),
            norm_weight1,
            _as_f32(read_logit2),
            norm_weight2,
            _cached_f32_pair(max_forget, eps),
        ],
        template=_get_read2_template(dt, dt1, dt2),
        grid=(tg, num_rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (num_rows, num_streams, hidden),
            (num_rows, hidden),
            (num_rows, hidden),
        ],
        output_dtypes=[dt, dt1, dt2],
    )
    return out_s.reshape(orig_shape), out1.reshape(h_shape), out2.reshape(h_shape)


def wide_write_and_read_normed_v8(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float,
    *,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """128-bit `vec8` fused WideResidual write + next-branch single read-normed.

    Optional `out_dtype` (`mx.float16` / `mx.bfloat16`) emits native `half` directly for
    `W19-FP16-NORM-FEED` with 0 extra dispatches while keeping `streams` in `T_IO`.
    """
    orig_shape = streams.shape
    lead_shape = orig_shape[:-2]
    num_streams, hidden = orig_shape[-2], orig_shape[-1]
    h_shape = (*lead_shape, hidden)
    num_rows = 1
    for d in lead_shape:
        num_rows *= d
    dt = streams.dtype
    dt1 = dt if out_dtype is None else out_dtype
    if num_rows == 0 or hidden == 0:
        return (
            mx.zeros(orig_shape, dtype=dt),
            mx.zeros(h_shape, dtype=dt1),
        )

    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 4096
        or (hidden & 7) != 0
        or update.dtype != dt
        or norm_weight.dtype != dt
        or dt not in (mx.bfloat16, mx.float16)
        or dt1 not in (mx.bfloat16, mx.float16)
    ):
        ns = _wide_write_fallback(streams, update, write_logit, retention_logit, max_forget)
        n1 = _wide_read_rms_fallback(ns, read_logit, norm_weight, eps, out_dtype=dt1)
        return ns, n1

    tg = _choose_vec8_tg(hidden)
    out_s, out1 = _get_wr_write_read1_v8_kernel()(
        inputs=[
            streams.reshape(num_rows, num_streams, hidden),
            update.reshape(num_rows, hidden),
            _as_f32(write_logit),
            _as_f32(retention_logit),
            _as_f32(read_logit),
            norm_weight,
            _cached_f32_pair(max_forget, eps),
        ],
        template=_get_read1_template(dt, dt1),
        grid=(tg, num_rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden), (num_rows, hidden)],
        output_dtypes=[dt, dt1],
    )
    return out_s.reshape(orig_shape), out1.reshape(h_shape)


def wide_write_and_final_norm_v8(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """128-bit `vec8` fused final-layer WideResidual write + readout + RMSNorm (0 streams write!)."""
    orig_shape = streams.shape
    lead_shape = orig_shape[:-2]
    num_streams, hidden = orig_shape[-2], orig_shape[-1]
    h_shape = (*lead_shape, hidden)
    num_rows = 1
    for d in lead_shape:
        num_rows *= d
    dt = streams.dtype
    dt1 = dt if out_dtype is None else out_dtype
    if num_rows == 0 or hidden == 0:
        return mx.zeros(h_shape, dtype=dt1)

    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 4096
        or (hidden & 7) != 0
        or update.dtype != dt
        or norm_weight.dtype != dt
        or dt not in (mx.bfloat16, mx.float16)
        or dt1 not in (mx.bfloat16, mx.float16)
    ):
        ns = _wide_write_fallback(streams, update, write_logit, retention_logit, max_forget)
        return _wide_read_rms_fallback(ns, read_logit, norm_weight, eps, out_dtype=dt1)

    tg = _choose_vec8_tg(hidden)
    (out1,) = _get_wr_write_final_v8_kernel()(
        inputs=[
            streams.reshape(num_rows, num_streams, hidden),
            update.reshape(num_rows, hidden),
            _as_f32(write_logit),
            _as_f32(retention_logit),
            _as_f32(read_logit),
            norm_weight,
            _cached_f32_pair(max_forget, eps),
        ],
        template=_get_read1_template(dt, dt1),
        grid=(tg, num_rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(num_rows, hidden)],
        output_dtypes=[dt1],
    )
    return out1.reshape(h_shape)


# ---------------------------------------------------------------------------
# 3. Drop-In Cross-Layer Orchestrator for `MistralLarge5Model.__call__`
# ---------------------------------------------------------------------------

def _is_shortcut_moe(layer: Any) -> bool:
    mlp = getattr(layer, "mlp", None)
    return (
        mlp is not None
        and getattr(mlp, "shortcut_wide_residual", None) is not None
        and getattr(mlp, "shortcut_norm", None) is not None
    )


def _has_moe_prefetch_offload(layer: Any) -> bool:
    mlp = getattr(layer, "mlp", None)
    sw = getattr(mlp, "switch_mlp", None) if mlp is not None else None
    return sw is not None and hasattr(sw, "prefetch_scope")


def _get_or_build_wr_fast_plan(
    layers: list[Any],
    wide_residual_readout: Any,
    final_norm: Any,
    dt: mx.Dtype,
) -> tuple[Any, ...] | None:
    """Build & cache a zero-overhead 40-layer WideResidual execution plan on `layers[0]`.

    Returns `None` if any layer has MoE NVMe offload (`prefetch_scope`) or mismatched
    norm-weight dtype (so caller cleanly falls back to the general dynamic path).
    """
    n_layers = len(layers)
    l0 = layers[0]
    last_l = layers[-1]
    fn_w = final_norm.weight
    cached = getattr(l0, "_m1max_wr_fast_plan", None)
    if (
        cached is not None
        and cached[0] == n_layers
        and cached[1] is last_l
        and cached[2] is wide_residual_readout
        and cached[3] is final_norm
        and cached[4] is fn_w
        and cached[5] == dt
    ):
        # Verify no layer dynamically attached MoE offload switch_mlp.prefetch_scope
        for sw in cached[6]:
            if hasattr(sw, "prefetch_scope"):
                return None
        return cached[7]

    if fn_w.dtype != dt:
        return None
    switch_mlps: list[Any] = []
    for lyr in layers:
        mlp = getattr(lyr, "mlp", None)
        if mlp is not None:
            sw = getattr(mlp, "switch_mlp", None)
            if sw is not None:
                if hasattr(sw, "prefetch_scope"):
                    return None
                switch_mlps.append(sw)

    # Pre-resolve every layer's static references, FP32 logits, and (max_forget, eps) pairs once!
    entries: list[tuple[Any, ...]] = []
    l0_shortcut = _is_shortcut_moe(l0)
    for i, lyr in enumerate(layers):
        is_lin = bool(lyr.is_linear_attention)
        mlp = lyr.mlp
        has_mlp = mlp is not None
        is_sc = _is_shortcut_moe(lyr) if has_mlp else False
        awr = lyr.attention_wide_residual
        if has_mlp:
            fwr = lyr.ffn_wide_residual
            pln = lyr.post_attention_layernorm
            if pln.weight.dtype != dt:
                return None
            intra = (
                _as_f32(awr.write_logit),
                _as_f32(awr.retention_logit),
                _as_f32(fwr.read_logit),
                pln.weight,
                _cached_f32_pair(awr.max_forget, pln.eps),
            )
            end_wr = fwr
        else:
            intra = None
            end_wr = awr

        ew_w = _as_f32(end_wr.write_logit)
        ew_r = _as_f32(end_wr.retention_logit)
        if i + 1 < n_layers:
            nxt = layers[i + 1]
            nxt_sc = _is_shortcut_moe(nxt)
            nxt_in = nxt.input_layernorm
            if nxt_in.weight.dtype != dt:
                return None
            if nxt_sc:
                if nxt.mlp.shortcut_norm.weight.dtype != dt:
                    return None
                inter = (
                    2,
                    ew_w,
                    ew_r,
                    _as_f32(nxt.attention_wide_residual.read_logit),
                    nxt_in.weight,
                    _as_f32(nxt.mlp.shortcut_wide_residual.read_logit),
                    nxt.mlp.shortcut_norm.weight,
                    _cached_f32_pair(end_wr.max_forget, nxt_in.eps),
                )
            else:
                inter = (
                    1,
                    ew_w,
                    ew_r,
                    _as_f32(nxt.attention_wide_residual.read_logit),
                    nxt_in.weight,
                    _cached_f32_pair(end_wr.max_forget, nxt_in.eps),
                )
        else:
            inter = (
                0,
                ew_w,
                ew_r,
                _as_f32(wide_residual_readout.read_logit),
                fn_w,
                _cached_f32_pair(end_wr.max_forget, final_norm.eps),
            )
        entries.append((lyr.self_attn, is_lin, mlp, is_sc, intra, inter))

    plan = (l0_shortcut, tuple(entries))
    try:
        object.__setattr__(
            l0,
            "_m1max_wr_fast_plan",
            (n_layers, last_l, wide_residual_readout, final_norm, fn_w, dt, tuple(switch_mlps), plan),
        )
    except Exception:
        pass
    return plan


def _prefill_bp_stride_default() -> int:
    raw = os.getenv("OMLX_M1MAX_PREFILL_BP_STRIDE")
    if raw is None:
        return 1
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return 1


def run_wide_residual_layers_fused(
    layers: list[Any],
    layer_caches: list[Any],
    streams: mx.array,
    wide_residual_readout: Any,
    final_norm: Any,
    *,
    ssm_mask: Any | None = None,
    fa_mask: Any | None = None,
    gdn_sink: list[Any] | None = None,
    prefill_backpressure: bool = False,
    prefill_backpressure_stride: int | None = None,
    wide_read2_fn: Optional[Callable[..., tuple[mx.array, mx.array]]] = None,
    write_read1_fn: Callable[..., tuple[mx.array, mx.array]] = wide_write_and_read_normed_v8,
    write_read2_fn: Callable[..., tuple[mx.array, mx.array, mx.array]] = wide_write_and_read2_normed_v8,
    write_final_fn: Callable[..., mx.array] = wide_write_and_final_norm_v8,
) -> mx.array:
    """Drop-in cross-layer fused forward across all 40 NemoChonk decoder layers + final readout.

    Eliminates **40 Metal dispatches & 40 full 3-stream DRAM round-trips per cycle**:
    - 28 inter-layer boundaries into Shortcut-MoE -> `write_read2_fn` (`wide_write_and_read2_normed_v8`)
    - 11 inter-layer boundaries into Dense/Attn-only -> `write_read1_fn` (`wide_write_and_read_normed_v8`)
    - 1 final Layer-39 -> `wide_residual_readout + final_norm` -> `write_final_fn` (skips dead `streams` write!)
    - Also upgrades all 32 intra-layer `attn_write + ffn_read` calls to 128-bit `vec8`!
    - Wave 14: hoists device checks, shapes, kernels, templates, FP32 logits & layer metadata
      ONCE per 40-layer forward (0 per-layer `mx.contiguous`/attr-chasing/stream-reshape overhead!).
    - Preserves `prefill_backpressure` (`lagged`/`async_eval`), `gdn_sink`, `shared_topk`,
      and automatically delegates any layer with active MoE disk-offload `prefetch_scope`
      back to `layer(...)` cleanly!
    """
    n_layers = len(layers)
    if n_layers == 0:
        return wide_residual_readout.read_normed(streams, final_norm)

    # Wave 14 zero-overhead hoisted GPU fast path (100% equivalent to default v8 kernels!)
    orig_shape = streams.shape
    num_streams = orig_shape[-2]
    hidden = orig_shape[-1]
    dt = streams.dtype
    if (
        write_read1_fn is wide_write_and_read_normed_v8
        and write_read2_fn is wide_write_and_read2_normed_v8
        and write_final_fn is wide_write_and_final_norm_v8
        and num_streams <= 8
        and 0 < hidden <= 4096
        and (hidden & 7) == 0
        and dt in (mx.bfloat16, mx.float16)
        and mx.default_device() == mx.gpu
    ):
        lead_shape = orig_shape[:-2]
        num_rows = 1
        for d in lead_shape:
            num_rows *= d
        if num_rows > 0:
            plan = _get_or_build_wr_fast_plan(layers, wide_residual_readout, final_norm, dt)
            if plan is not None:
                l0_shortcut, entries = plan
                h_shape = (*lead_shape, hidden)
                tg = _choose_vec8_tg(hidden)
                grid = (tg, num_rows, 1)
                tgrp = (tg, 1, 1)
                tmpl_r1 = _get_read1_template(dt, dt)
                tmpl_r2 = _get_read2_template(dt, dt, dt)
                s_flat_shape = (num_rows, num_streams, hidden)
                h_flat_shape = (num_rows, hidden)
                shapes_r1 = [s_flat_shape, h_flat_shape]
                shapes_r2 = [s_flat_shape, h_flat_shape, h_flat_shape]
                shapes_rf = [h_flat_shape]
                dtypes_r1 = [dt, dt]
                dtypes_r2 = [dt, dt, dt]
                dtypes_rf = [dt]
                k_r1 = _get_wr_write_read1_v8_kernel()
                k_r2 = _get_wr_write_read2_v8_kernel()
                k_rf = _get_wr_write_final_v8_kernel()

                l0 = layers[0]
                if l0_shortcut:
                    if wide_read2_fn is not None:
                        pre_mixer_in, pre_shortcut_in = wide_read2_fn(
                            streams,
                            l0.attention_wide_residual.read_logit,
                            l0.input_layernorm.weight,
                            l0.mlp.shortcut_wide_residual.read_logit,
                            l0.mlp.shortcut_norm.weight,
                            l0.input_layernorm.eps,
                        )
                    else:
                        pre_mixer_in = l0.attention_wide_residual.read_normed(
                            streams, l0.input_layernorm
                        )
                        pre_shortcut_in = l0.mlp.shortcut_wide_residual.read_normed(
                            streams, l0.mlp.shortcut_norm
                        )
                else:
                    pre_mixer_in = l0.attention_wide_residual.read_normed(
                        streams, l0.input_layernorm
                    )
                    pre_shortcut_in = None

                # Keep streams flat [num_rows, S, D] across all 40 layers (0 inter-layer reshapes!)
                s_flat = streams.reshape(s_flat_shape)
                shared_topk: mx.array | None = None
                lagged: mx.array | None = None
                bp_stride = (
                    max(1, int(prefill_backpressure_stride))
                    if prefill_backpressure_stride is not None
                    else (_prefill_bp_stride_default() if prefill_backpressure else 1)
                )

                for layer_idx, ((self_attn, is_lin, mlp, is_sc, intra, inter), layer_cache) in enumerate(
                    zip(entries, layer_caches)
                ):
                    if is_lin:
                        mixer_out = self_attn(
                            pre_mixer_in, mask=ssm_mask, cache=layer_cache, gdn_sink=gdn_sink
                        )
                    else:
                        mixer_out, shared_topk = self_attn(
                            pre_mixer_in,
                            mask=fa_mask,
                            cache=layer_cache,
                            shared_topk_idx=shared_topk,
                        )

                    if intra is not None:
                        if mixer_out.dtype != dt:
                            mixer_out = mixer_out.astype(dt)
                        s_flat, ffn_flat = k_r1(
                            inputs=[
                                s_flat,
                                mixer_out.reshape(h_flat_shape),
                                intra[0],
                                intra[1],
                                intra[2],
                                intra[3],
                                intra[4],
                            ],
                            template=tmpl_r1,
                            grid=grid,
                            threadgroup=tgrp,
                            output_shapes=shapes_r1,
                            output_dtypes=dtypes_r1,
                        )
                        ffn_in = ffn_flat.reshape(h_shape)
                        end_update = mlp(ffn_in, pre_shortcut_in) if is_sc else mlp(ffn_in)
                    else:
                        end_update = mixer_out

                    if end_update.dtype != dt:
                        end_update = end_update.astype(dt)
                    u_flat = end_update.reshape(h_flat_shape)
                    kind = inter[0]
                    if kind == 2:
                        s_flat, pm_flat, ps_flat = k_r2(
                            inputs=[
                                s_flat,
                                u_flat,
                                inter[1],
                                inter[2],
                                inter[3],
                                inter[4],
                                inter[5],
                                inter[6],
                                inter[7],
                            ],
                            template=tmpl_r2,
                            grid=grid,
                            threadgroup=tgrp,
                            output_shapes=shapes_r2,
                            output_dtypes=dtypes_r2,
                        )
                        pre_mixer_in = pm_flat.reshape(h_shape)
                        pre_shortcut_in = ps_flat.reshape(h_shape)
                        if prefill_backpressure and ((layer_idx + 1) % bp_stride == 0):
                            mx.async_eval(s_flat, pre_mixer_in, pre_shortcut_in)
                            if lagged is not None:
                                mx.eval(lagged)
                            lagged = s_flat
                    elif kind == 1:
                        s_flat, pm_flat = k_r1(
                            inputs=[
                                s_flat,
                                u_flat,
                                inter[1],
                                inter[2],
                                inter[3],
                                inter[4],
                                inter[5],
                            ],
                            template=tmpl_r1,
                            grid=grid,
                            threadgroup=tgrp,
                            output_shapes=shapes_r1,
                            output_dtypes=dtypes_r1,
                        )
                        pre_mixer_in = pm_flat.reshape(h_shape)
                        pre_shortcut_in = None
                        if prefill_backpressure and ((layer_idx + 1) % bp_stride == 0):
                            mx.async_eval(s_flat, pre_mixer_in)
                            if lagged is not None:
                                mx.eval(lagged)
                            lagged = s_flat
                    else:
                        (out_flat,) = k_rf(
                            inputs=[
                                s_flat,
                                u_flat,
                                inter[1],
                                inter[2],
                                inter[3],
                                inter[4],
                                inter[5],
                            ],
                            template=tmpl_r1,
                            grid=grid,
                            threadgroup=tgrp,
                            output_shapes=shapes_rf,
                            output_dtypes=dtypes_rf,
                        )
                        if lagged is not None:
                            mx.eval(lagged)
                        return out_flat.reshape(h_shape)

                if lagged is not None:
                    mx.eval(lagged)
                return wide_residual_readout.read_normed(s_flat.reshape(orig_shape), final_norm)

    shared_topk = None
    lagged = None

    # Pre-read Layer 0 inputs (or let Layer 0 run directly if offloaded)
    pre_mixer_in: mx.array | None = None
    pre_shortcut_in: mx.array | None = None
    if not _has_moe_prefetch_offload(layers[0]):
        l0 = layers[0]
        if _is_shortcut_moe(l0):
            if wide_read2_fn is not None:
                pre_mixer_in, pre_shortcut_in = wide_read2_fn(
                    streams,
                    l0.attention_wide_residual.read_logit,
                    l0.input_layernorm.weight,
                    l0.mlp.shortcut_wide_residual.read_logit,
                    l0.mlp.shortcut_norm.weight,
                    l0.input_layernorm.eps,
                )
            else:
                pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)
                pre_shortcut_in = l0.mlp.shortcut_wide_residual.read_normed(
                    streams, l0.mlp.shortcut_norm
                )
        else:
            pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)

    for i, (layer, layer_cache) in enumerate(zip(layers, layer_caches)):
        mask = ssm_mask if layer.is_linear_attention else fa_mask

        # Fallback path if MoE NVMe offload is active on this layer
        if _has_moe_prefetch_offload(layer):
            streams, shared_topk = layer(
                streams,
                mask=mask,
                cache=layer_cache,
                shared_topk_idx=shared_topk,
                gdn_sink=gdn_sink,
            )
            pre_mixer_in = None
            pre_shortcut_in = None
            if prefill_backpressure:
                to_async = [t for t in (streams, pre_mixer_in, pre_shortcut_in) if t is not None]
                mx.async_eval(*to_async)
                if lagged is not None:
                    mx.eval(lagged)
                lagged = streams
            # If next layer is non-offloaded, prepare its pre-reads cleanly
            if i + 1 < n_layers and not _has_moe_prefetch_offload(layers[i + 1]):
                ln = layers[i + 1]
                if _is_shortcut_moe(ln):
                    if wide_read2_fn is not None:
                        pre_mixer_in, pre_shortcut_in = wide_read2_fn(
                            streams,
                            ln.attention_wide_residual.read_logit,
                            ln.input_layernorm.weight,
                            ln.mlp.shortcut_wide_residual.read_logit,
                            ln.mlp.shortcut_norm.weight,
                            ln.input_layernorm.eps,
                        )
                    else:
                        pre_mixer_in = ln.attention_wide_residual.read_normed(
                            streams, ln.input_layernorm
                        )
                        pre_shortcut_in = ln.mlp.shortcut_wide_residual.read_normed(
                            streams, ln.mlp.shortcut_norm
                        )
                else:
                    pre_mixer_in = ln.attention_wide_residual.read_normed(
                        streams, ln.input_layernorm
                    )
            continue

        assert pre_mixer_in is not None
        if layer.is_linear_attention:
            mixer_out = layer.self_attn(
                pre_mixer_in, mask=mask, cache=layer_cache, gdn_sink=gdn_sink
            )
        else:
            mixer_out, shared_topk = layer.self_attn(
                pre_mixer_in,
                mask=mask,
                cache=layer_cache,
                shared_topk_idx=shared_topk,
            )

        if layer.mlp is not None:
            streams, ffn_in = write_read1_fn(
                streams,
                mixer_out,
                layer.attention_wide_residual.write_logit,
                layer.attention_wide_residual.retention_logit,
                layer.attention_wide_residual.max_forget,
                layer.ffn_wide_residual.read_logit,
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.eps,
            )
            if _is_shortcut_moe(layer):
                assert pre_shortcut_in is not None
                end_update = layer.mlp(ffn_in, pre_shortcut_in)
            else:
                end_update = layer.mlp(ffn_in)
            end_wr = layer.ffn_wide_residual
        else:
            end_update = mixer_out
            end_wr = layer.attention_wide_residual

        # Cross-layer boundary fusion: fuse end_wr.write(streams, end_update) with next read!
        if i + 1 < n_layers:
            nxt = layers[i + 1]
            if _has_moe_prefetch_offload(nxt):
                streams = end_wr.write(streams, end_update)
                pre_mixer_in = None
                pre_shortcut_in = None
            elif _is_shortcut_moe(nxt):
                streams, pre_mixer_in, pre_shortcut_in = write_read2_fn(
                    streams,
                    end_update,
                    end_wr.write_logit,
                    end_wr.retention_logit,
                    end_wr.max_forget,
                    nxt.attention_wide_residual.read_logit,
                    nxt.input_layernorm.weight,
                    nxt.mlp.shortcut_wide_residual.read_logit,
                    nxt.mlp.shortcut_norm.weight,
                    nxt.input_layernorm.eps,
                )
            else:
                streams, pre_mixer_in = write_read1_fn(
                    streams,
                    end_update,
                    end_wr.write_logit,
                    end_wr.retention_logit,
                    end_wr.max_forget,
                    nxt.attention_wide_residual.read_logit,
                    nxt.input_layernorm.weight,
                    nxt.input_layernorm.eps,
                )
                pre_shortcut_in = None
            if prefill_backpressure:
                to_async = [t for t in (streams, pre_mixer_in, pre_shortcut_in) if t is not None]
                mx.async_eval(*to_async)
                if lagged is not None:
                    mx.eval(lagged)
                lagged = streams
        else:
            # Final Layer (Layer 39): fuse write + final wide_residual_readout + final_norm!
            final_out = write_final_fn(
                streams,
                end_update,
                end_wr.write_logit,
                end_wr.retention_logit,
                end_wr.max_forget,
                wide_residual_readout.read_logit,
                final_norm.weight,
                final_norm.eps,
            )
            if lagged is not None:
                mx.eval(lagged)
            return final_out

    if lagged is not None:
        mx.eval(lagged)
    return wide_residual_readout.read_normed(streams, final_norm)


def warmup_m1max_wideres_kernels(
    dtypes: tuple[mx.Dtype, ...] = (mx.bfloat16,),
    hidden_size: int = 3072,
    num_streams: int = 3,
) -> None:
    """Pre-compile 128-bit vec8 WideResidual PSOs once at load (zero runtime compile stutter)."""
    if mx.default_device() != mx.gpu:
        return
    to_eval: list[mx.array] = []
    lg = mx.zeros((num_streams,), dtype=mx.float32)
    for dt in dtypes:
        s = mx.zeros((1, 2, num_streams, hidden_size), dtype=dt)
        u = mx.zeros((1, 2, hidden_size), dtype=dt)
        nw = mx.ones((hidden_size,), dtype=dt)
        to_eval.extend(wide_write_and_read_normed_v8(s, u, lg, lg, 0.1, lg, nw, 1e-5))
        to_eval.extend(wide_write_and_read2_normed_v8(s, u, lg, lg, 0.1, lg, nw, lg, nw, 1e-5))
        to_eval.append(wide_write_and_final_norm_v8(s, u, lg, lg, 0.1, lg, nw, 1e-5))
    mx.eval(*to_eval)
