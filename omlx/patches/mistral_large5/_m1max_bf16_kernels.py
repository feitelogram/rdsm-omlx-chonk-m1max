# SPDX-License-Identifier: Apache-2.0
"""Strictly-lossless M1 Max (applegpu_g13s) BF16 GEMV & trunk fusion Metal kernels.

Designed for Mistral Large 5 (NemoChonk-Nano 95B-A7B) on non-NAX Apple Silicon
(tested on M4 and architected for M1 Max 400 GB/s DRAM / 32 GPU cores):

1. H1  `bf16_decode_head(x, weight)`:
   - Fused BF16-weight -> FP32-accum -> FP32-logits GEMV for M=1..6 (runtime M,
     zero per-M recompilation!). Accepts BF16, FP32, or FP16 `x` without ever
     materializing a 3.07 GiB FP32 copy of `lm_head.weight [262144, 3072]`.
   - For 7 <= M <= 12 uses 2 chunked Metal calls (still 0 extra weight RAM);
     for M > 12 uses vocab-chunked FP32 matmul (<= 200 MiB temp, never 3.07 GiB).

2. H1b `skinny_bf16_gemv(x, weight)`:
   - Unified zero-recompile runtime-M (M=1..6) BF16 GEMV defeating M1 Max's
     108 GB/s steel_gemm cliff at M=2..6 across all 6.85 GB of BF16 trunk linears
     (GDP wqkv_gate/6-way fused/o_proj, DSA Q/K/V/O/indexer, Shared/Dense FFN,
     MoE router & latent projections, MTP eagle_linear).
   - Smart M=1 dispatch (defaults to MLX where MLX matches/beats custom; configurable)
     and clean MLX fallback for M >= 7.
   - Automatic 8-lane (large N >= 512) vs 32-lane (small N < 512, keeps all 32 M1 Max
     cores busy) and alignment-safe scalar fallback for odd/non-multiple-of-8 K.

3. `bf16_gemv_crelu2(x, weight, clamp_scale=16.0)`:
   - Fused BF16 GEMV + tanh-clamped squared ReLU in registers for M=1..6
     (`shared_experts.w1` [4096, 3072] & `dense_ffn.w1` [12288, 3072]).
   - Uses `metal::precise::tanh` + NaN propagation (fixing fast-math `tanh(>=62.5) -> NaN`
     while matching exact BF16 intermediate rounding of `clamped_relu2`).

4. Fused WideResidual Write + Next-Branch Read-Normed:
   - `wide_write_and_read_normed(...)` (32 intra-layer + 12 inter-layer/final boundaries)
   - `wide_write_and_read2_normed(...)` (28 inter-layer boundaries into Shortcut-MoE)
   - 0-ULP bit-identical to sequential `wide_write` + `wide_read_rms_norm` /
     `wide_read2_rms_norm`, eliminating up to 72 dispatches & DRAM round-trips/step.

All kernels use ZERO NAX instructions, 64-bit (`size_t`) buffer indexing, pure FP32
accumulation, and are `mx.compile`-safe.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# Tunable dispatch policy constants (overrideable after M1 Max profiling)
# ---------------------------------------------------------------------------
MAX_SKINNY_M: int = 6
SMALL_N_32LANE_THRESHOLD: int = 512
DEFAULT_TG_8LANE: int = 64
DEFAULT_TG_32LANE: int = 128
DECODE_HEAD_CHUNK_M_LIMIT: int = 12
DECODE_HEAD_VOCAB_CHUNK: int = 16384

# At M=1 on M1 Max, stock MLX hits ~314 GB/s vs ~310 GB/s for custom 8-lane on
# large BF16 trunk linears, so default M=1 uses MLX unless overridden.
DEFAULT_USE_CUSTOM_M1_GEMV: bool = False
# For fused crelu2 & residual-add, M=1 eliminates an extra kernel launch + DRAM round-trip.
DEFAULT_USE_CUSTOM_M1_CRELU2: bool = True
DEFAULT_USE_CUSTOM_M1_ADD: bool = True

# ---------------------------------------------------------------------------
# Shared Metal header (zero NAX, Apple7+/Metal 3.1+ safe)
# ---------------------------------------------------------------------------
_BF16_HEADER = """
struct bf16x8 {
    metal::vec<bfloat, 4> lo;
    metal::vec<bfloat, 4> hi;
};

inline float reduce_8lane(float v) {
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline bfloat apply_crelu2_bf16(float acc, float sc) {
    float z = float(bfloat(acc));
    float clamped = float(bfloat(sc * metal::precise::tanh(z / sc)));
    bool is_nan = (as_type<uint>(clamped) & 0x7fffffffu) > 0x7f800000u;
    float r = is_nan ? clamped : (clamped > 0.0f ? clamped : 0.0f);
    return bfloat(r * r);
}
"""


# ---------------------------------------------------------------------------
# Code generators for unified zero-recompile runtime-M (1..6) Metal kernels
# ---------------------------------------------------------------------------
def _make_runtime_m_vec8_source(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
) -> str:
    """Build a single runtime-M (1..6) vectorized (K % 8 == 0) Metal kernel.

    Uses uniform `switch (M)` outside the K-loop:
    - 1 Metal PSO compiled once for ALL M in 1..6 (zero per-depth JIT stalls)
    - Zero branches inside the hot K-loop
    - Pure scalar register accumulators `acc0..acc5` (zero stack/array spills)
    - Tightly scoped activation loads so `a` registers are reused across `m`
    """
    assert lanes in (8, 32)
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask = lanes - 1
    row_shift = 3 if lanes == 8 else 5
    reduce_fn = "reduce_8lane" if lanes == 8 else "simd_sum"

    def _emit_store(m_idx: int) -> str:
        idx = "row" if m_idx == 0 else f"size_t({m_idx}) * size_t(N) + size_t(row)"
        dst = f"out[{idx}]"
        if out_mode == "fp32":
            return f"{dst} = acc{m_idx};"
        if out_mode == "bf16":
            return f"{dst} = bfloat(acc{m_idx});"
        if out_mode == "bf16_add":
            return f"{dst} = bfloat(float(bfloat(acc{m_idx})) + float(residual[{idx}]));"
        return f"{dst} = apply_crelu2_bf16(acc{m_idx}, sc);"

    cases: list[str] = []
    for m_val in range(1, MAX_SKINNY_M + 1):
        case_hdr = f"case {m_val}:" if m_val < MAX_SKINNY_M else "default:"
        acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
        if x_is_fp32:
            ptrs = "\n".join(
                f"            const device float4* x{i} = xv + size_t({i}) * x_stride;"
                for i in range(1, m_val)
            )
            dots_lines = [
                "                size_t p2 = size_t(p) * 2;",
                "                acc0 += dot(xv[p2], wl) + dot(xv[p2 + 1], wh);",
            ] + [
                f"                acc{i} += dot(x{i}[p2], wl) + dot(x{i}[p2 + 1], wh);"
                for i in range(1, m_val)
            ]
        else:
            ptrs = "\n".join(
                f"            const device bf16x8* x{i} = xv + size_t({i}) * size_t(K8);"
                for i in range(1, m_val)
            )
            dots_lines = [
                "                { bf16x8 a = xv[p]; acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }",
            ] + [
                f"                {{ bf16x8 a = x{i}[p]; acc{i} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
                for i in range(1, m_val)
            ]

        reduces = "\n".join(f"            acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
        stores = "\n".join(f"                {_emit_store(i)}" for i in range(m_val))
        cases.append(
            f"""        {case_hdr} {{
            float {acc_decl};
{ptrs}
            for (uint p = lane; p < K8; p += {lanes}u) {{
                bf16x8 w = wv[p];
                float4 wl = float4(w.lo);
                float4 wh = float4(w.hi);
{chr(10).join(dots_lines)}
            }}
{reduces}
            if (lane == 0) {{
{stores}
            }}
            break;
        }}"""
        )

    x_ptr_decl = (
        "    const device float4* xv = (const device float4*)x;\n"
        "    const size_t x_stride = size_t(K8) * 2;"
        if x_is_fp32
        else "    const device bf16x8* xv = (const device bf16x8*)x;"
    )
    sc_decl = "    const float sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    unaligned_store = (
        "acc" if out_mode == "fp32"
        else (
            "bfloat(acc)" if out_mode == "bf16"
            else (
                "bfloat(float(bfloat(acc)) + float(residual[oidx]))"
                if out_mode == "bf16_add"
                else "apply_crelu2_bf16(acc, sc)"
            )
        )
    )

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K8 = weight_shape[1] >> 3;
    const uint M = x_shape[0];
    if (row >= N) return;

{sc_decl}
    // Apple G13 (M1 Max) silently truncates unaligned 8/16-byte vector pointer casts;
    // uniform branch has 0 overhead on aligned buffers and preserves bit-exactness on offset slices.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = weight_shape[1];
        const size_t w_base = size_t(row) * size_t(K);
        for (uint m = 0; m < M; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint k = lane; k < K; k += {lanes}u) {{
                acc = fma(float(x[x_base + k]), float(weight[w_base + k]), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device bf16x8* wv = (const device bf16x8*)weight + size_t(row) * size_t(K8);
{x_ptr_decl}
    switch (M) {{
{chr(10).join(cases)}
    }}
"""


def _make_runtime_m_scalar_source(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
) -> str:
    """Address-space-agnostic scalar runtime-M (1..6) kernel for K % 8 != 0 or tiny buffers.

    Indexes `x` and `weight` directly (no `const device T*` pointer casts) so it
    compiles cleanly even when MLX binds tiny (<= 16 byte) inputs in `constant`
    address space.
    """
    del x_is_fp32  # direct indexing works for both float and bfloat inputs
    assert lanes in (8, 32)
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask = lanes - 1
    row_shift = 3 if lanes == 8 else 5
    reduce_fn = "reduce_8lane" if lanes == 8 else "simd_sum"

    def _emit_store(m_idx: int) -> str:
        idx = "row" if m_idx == 0 else f"size_t({m_idx}) * size_t(N) + size_t(row)"
        dst = f"out[{idx}]"
        if out_mode == "fp32":
            return f"{dst} = acc{m_idx};"
        if out_mode == "bf16":
            return f"{dst} = bfloat(acc{m_idx});"
        if out_mode == "bf16_add":
            return f"{dst} = bfloat(float(bfloat(acc{m_idx})) + float(residual[{idx}]));"
        return f"{dst} = apply_crelu2_bf16(acc{m_idx}, sc);"

    cases: list[str] = []
    for m_val in range(1, MAX_SKINNY_M + 1):
        case_hdr = f"case {m_val}:" if m_val < MAX_SKINNY_M else "default:"
        acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
        fmas = [
            "                acc0 = fma(float(x[k]), wf, acc0);",
        ] + [
            f"                acc{i} = fma(float(x[size_t({i}) * size_t(K) + k]), wf, acc{i});"
            for i in range(1, m_val)
        ]
        reduces = "\n".join(f"            acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
        stores = "\n".join(f"                {_emit_store(i)}" for i in range(m_val))
        cases.append(
            f"""        {case_hdr} {{
            float {acc_decl};
            for (uint k = lane; k < K; k += {lanes}u) {{
                float wf = float(weight[w_base + k]);
{chr(10).join(fmas)}
            }}
{reduces}
            if (lane == 0) {{
{stores}
            }}
            break;
        }}"""
        )

    sc_decl = "    const float sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K = weight_shape[1];
    const uint M = x_shape[0];
    if (row >= N) return;

    const size_t w_base = size_t(row) * size_t(K);
{sc_decl}
    switch (M) {{
{chr(10).join(cases)}
    }}
"""


# ---------------------------------------------------------------------------
# Standalone safe clamped_relu2 Metal kernel (used for M >= 7 fallback)
# ---------------------------------------------------------------------------
_CLAMPED_RELU2_SAFE_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = x_shape[0];
    if (idx >= total) return;

    const float sc = clamp_scale[0];
    float xv = float(x[idx]);
    float clamped = float(T_IO(sc * metal::precise::tanh(xv / sc)));
    bool is_nan = (as_type<uint>(clamped) & 0x7fffffffu) > 0x7f800000u;
    float r = is_nan ? clamped : (clamped > 0.0f ? clamped : 0.0f);
    out[idx] = T_IO(r * r);
"""


# ---------------------------------------------------------------------------
# Fused WideResidual Write + Next-Branch Read-Normed (1-branch & 2-branch)
# ---------------------------------------------------------------------------
_WR_WRITE_AND_READ_NORMED_1PASS_SOURCE = """
    // Single-pass register-cached fused WideResidual write + next-branch read-normed.
    // Bit-identical to wide_write(...) followed by wide_read_rms_norm(...).
    // Grid: (256, N, 1), Threadgroup: (256, 1, 1); requires S <= 8 and D <= 4096.
    // params = [max_forget, eps]
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    threadgroup float r_sh[8];
    if (tid < S) {
        const float mf = params[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
        r_sh[tid] = float(T_IO(1.0f / (1.0f + exp(-read_logit[tid]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t base = size_t(row) * size_t(S) * size_t(D);
    const size_t u_base = size_t(row) * size_t(D);
    const size_t Ds = size_t(D);
    float m_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    if (S == 3) {
        const float w0 = w_sh[0], w1 = w_sh[1], w2 = w_sh[2];
        const float rt0 = ret_sh[0], rt1 = ret_sh[1], rt2 = ret_sh[2];
        const float r0 = r_sh[0], r1 = r_sh[1], r2 = r_sh[2];
        for (uint col = tid; col < D; col += 256, ++k) {
            const float u = float(update[u_base + col]);
            const T_IO x0 = T_IO(fma(u, w0, float(streams[base + col]) * rt0));
            const T_IO x1 = T_IO(fma(u, w1, float(streams[base + Ds + col]) * rt1));
            const T_IO x2 = T_IO(fma(u, w2, float(streams[base + 2 * Ds + col]) * rt2));
            out_streams[base + col] = x0;
            out_streams[base + Ds + col] = x1;
            out_streams[base + 2 * Ds + col] = x2;
            float mix = fma(r0, float(x0), 0.0f);
            mix = fma(r1, float(x1), mix);
            mix = fma(r2, float(x2), mix);
            const float m_cast = float(T_IO(mix));
            m_buf[k] = m_cast;
            sum_sq = fma(m_cast, m_cast, sum_sq);
        }
    } else {
        for (uint col = tid; col < D; col += 256, ++k) {
            const float u = float(update[u_base + col]);
            float mix = 0.0f;
            for (uint s = 0; s < S; ++s) {
                const size_t off = base + size_t(s) * Ds + col;
                const T_IO x_new_t = T_IO(fma(u, w_sh[s], float(streams[off]) * ret_sh[s]));
                out_streams[off] = x_new_t;
                mix = fma(r_sh[s], float(x_new_t), mix);
            }
            const float m_cast = float(T_IO(mix));
            m_buf[k] = m_cast;
            sum_sq = fma(m_cast, m_cast, sum_sq);
        }
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + params[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out_normed[u_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""

_WR_WRITE_AND_READ2_NORMED_1PASS_SOURCE = """
    // Single-pass register-cached fused WideResidual write + next-layer dual read-normed.
    // Bit-identical to wide_write(...) followed by wide_read2_rms_norm(...).
    // Grid: (256, N, 1), Threadgroup: (256, 1, 1); requires S <= 8 and D <= 4096.
    // params = [max_forget, eps]
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    threadgroup float f1_sh[8];
    threadgroup float f2_sh[8];
    if (tid < S) {
        const float mf = params[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
        f1_sh[tid] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[tid]))));
        f2_sh[tid] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[tid]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t base = size_t(row) * size_t(S) * size_t(D);
    const size_t u_base = size_t(row) * size_t(D);
    const size_t Ds = size_t(D);
    float m1_buf[16];
    float m2_buf[16];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    uint k = 0;
    if (S == 3) {
        const float w0 = w_sh[0], w1 = w_sh[1], w2 = w_sh[2];
        const float rt0 = ret_sh[0], rt1 = ret_sh[1], rt2 = ret_sh[2];
        const float a0 = f1_sh[0], a1 = f1_sh[1], a2 = f1_sh[2];
        const float b0 = f2_sh[0], b1 = f2_sh[1], b2 = f2_sh[2];
        for (uint col = tid; col < D; col += 256, ++k) {
            const float u = float(update[u_base + col]);
            const T_IO x0 = T_IO(fma(u, w0, float(streams[base + col]) * rt0));
            const T_IO x1 = T_IO(fma(u, w1, float(streams[base + Ds + col]) * rt1));
            const T_IO x2 = T_IO(fma(u, w2, float(streams[base + 2 * Ds + col]) * rt2));
            out_streams[base + col] = x0;
            out_streams[base + Ds + col] = x1;
            out_streams[base + 2 * Ds + col] = x2;
            const float fx0 = float(x0), fx1 = float(x1), fx2 = float(x2);
            float m1 = fma(a2, fx2, fma(a1, fx1, fma(a0, fx0, 0.0f)));
            float m2 = fma(b2, fx2, fma(b1, fx1, fma(b0, fx0, 0.0f)));
            const float c1 = float(T_IO(m1));
            const float c2 = float(T_IO(m2));
            m1_buf[k] = c1;
            m2_buf[k] = c2;
            sum_sq1 = fma(c1, c1, sum_sq1);
            sum_sq2 = fma(c2, c2, sum_sq2);
        }
    } else {
        for (uint col = tid; col < D; col += 256, ++k) {
            const float u = float(update[u_base + col]);
            float m1 = 0.0f;
            float m2 = 0.0f;
            for (uint s = 0; s < S; ++s) {
                const size_t off = base + size_t(s) * Ds + col;
                const T_IO x_new_t = T_IO(fma(u, w_sh[s], float(streams[off]) * ret_sh[s]));
                out_streams[off] = x_new_t;
                const float xv = float(x_new_t);
                m1 = fma(f1_sh[s], xv, m1);
                m2 = fma(f2_sh[s], xv, m2);
            }
            const float c1 = float(T_IO(m1));
            const float c2 = float(T_IO(m2));
            m1_buf[k] = c1;
            m2_buf[k] = c2;
            sum_sq1 = fma(c1, c1, sum_sq1);
            sum_sq2 = fma(c2, c2, sum_sq2);
        }
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + params[1]);
        sg2[0] = rsqrt(tot2 / float(D) + params[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv1 = sg1[0];
    const float inv2 = sg2[0];

    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out1[u_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
        out2[u_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
    }
"""


# ---------------------------------------------------------------------------
# W3-3: Fused MoE Weighted Sum + Routed Expert RMSNorm (`top_k <= 16, D <= 4096`)
# ---------------------------------------------------------------------------
def _make_moe_wsum_rmsnorm_source(*, has_inv_order: bool) -> str:
    if has_inv_order:
        load_idx = """
    threadgroup uint idx_sh[16];
    if (tid < K_TOP) {
        s_sh[tid] = scores[s_base + tid];
        idx_sh[tid] = inv_order[s_base + tid];
    }"""
        y_off_e = "size_t(idx_sh[e]) * Ds + col"
        unroll_body = """        const size_t o0 = size_t(idx_sh[0]) * Ds, o1 = size_t(idx_sh[1]) * Ds;
        const size_t o2 = size_t(idx_sh[2]) * Ds, o3 = size_t(idx_sh[3]) * Ds;
        const size_t o4 = size_t(idx_sh[4]) * Ds, o5 = size_t(idx_sh[5]) * Ds;
        const size_t o6 = size_t(idx_sh[6]) * Ds, o7 = size_t(idx_sh[7]) * Ds;
        const size_t o8 = size_t(idx_sh[8]) * Ds, o9 = size_t(idx_sh[9]) * Ds;
        for (uint col = tid; col < D; col += 256, ++k) {
            float acc = float(y[o0 + col]) * s0;
            acc = fma(float(y[o1 + col]), s1, acc);
            acc = fma(float(y[o2 + col]), s2, acc);
            acc = fma(float(y[o3 + col]), s3, acc);
            acc = fma(float(y[o4 + col]), s4, acc);
            acc = fma(float(y[o5 + col]), s5, acc);
            acc = fma(float(y[o6 + col]), s6, acc);
            acc = fma(float(y[o7 + col]), s7, acc);
            acc = fma(float(y[o8 + col]), s8, acc);
            acc = fma(float(y[o9 + col]), s9, acc);
            const float r_cast = float(T_IO(acc));
            v_buf[k] = r_cast;
            sum_sq = fma(r_cast, r_cast, sum_sq);
        }"""
    else:
        load_idx = """
    if (tid < K_TOP) {
        s_sh[tid] = scores[s_base + tid];
    }"""
        y_off_e = "y_base + size_t(e) * Ds + col"
        unroll_body = """        for (uint col = tid; col < D; col += 256, ++k) {
            float acc = float(y[y_base + col]) * s0;
            acc = fma(float(y[y_base + Ds + col]), s1, acc);
            acc = fma(float(y[y_base + 2 * Ds + col]), s2, acc);
            acc = fma(float(y[y_base + 3 * Ds + col]), s3, acc);
            acc = fma(float(y[y_base + 4 * Ds + col]), s4, acc);
            acc = fma(float(y[y_base + 5 * Ds + col]), s5, acc);
            acc = fma(float(y[y_base + 6 * Ds + col]), s6, acc);
            acc = fma(float(y[y_base + 7 * Ds + col]), s7, acc);
            acc = fma(float(y[y_base + 8 * Ds + col]), s8, acc);
            acc = fma(float(y[y_base + 9 * Ds + col]), s9, acc);
            const float r_cast = float(T_IO(acc));
            v_buf[k] = r_cast;
            sum_sq = fma(r_cast, r_cast, sum_sq);
        }"""

    y_base_decl = (
        ""
        if has_inv_order
        else "    const size_t y_base = size_t(row) * size_t(K_TOP) * Ds;\n"
    )
    d_expr = "y_shape[1]" if has_inv_order else "y_shape[2]"
    return f"""
    // Single-TG register-cached fused MoE weighted sum (exact FP32 accum, matching
    // quant_fast.moe_weighted_sum) + RMSNorm (matching mx.fast.rms_norm rounding).
    // Grid: (256, N, 1), Threadgroup: (256, 1, 1); requires top_k <= 16 and D <= 4096.
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = scores_shape[0];
    const uint K_TOP = scores_shape[1];
    const uint D = {d_expr};
    if (row >= N) return;

    const size_t s_base = size_t(row) * size_t(K_TOP);
    threadgroup float s_sh[16];{load_idx}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t Ds = size_t(D);
{y_base_decl}    float v_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    if (K_TOP == 10) {{
        const float s0 = s_sh[0], s1 = s_sh[1], s2 = s_sh[2], s3 = s_sh[3], s4 = s_sh[4];
        const float s5 = s_sh[5], s6 = s_sh[6], s7 = s_sh[7], s8 = s_sh[8], s9 = s_sh[9];
{unroll_body}
    }} else {{
        for (uint col = tid; col < D; col += 256, ++k) {{
            float acc = 0.0f;
            for (uint e = 0; e < K_TOP; ++e) {{
                acc = fma(float(y[{y_off_e}]), s_sh[e], acc);
            }}
            const float r_cast = float(T_IO(acc));
            v_buf[k] = r_cast;
            sum_sq = fma(r_cast, r_cast, sum_sq);
        }}
    }}

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {{
        sg_sums[tid >> 5] = sg_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) {{
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    const size_t out_base = size_t(row) * Ds;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {{
        out[out_base + col] = T_IO(float(T_IO(v_buf[k] * inv_rms)) * float(weight[col]));
    }}
"""


# ---------------------------------------------------------------------------
# Kernel & tiny constant caches (compiled once per kernel kind, NEVER per M!)
# ---------------------------------------------------------------------------
_KERNEL_CACHE: dict[str, Any] = {}
_F32_SCALAR_CACHE: dict[float, mx.array] = {}
_F32_PAIR_CACHE: dict[tuple[float, float], mx.array] = {}


def _cached_f32_scalar(val: float) -> mx.array:
    key = float(val)
    arr = _F32_SCALAR_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        _F32_SCALAR_CACHE[key] = arr
    return arr


def _cached_f32_pair(a: float, b: float) -> mx.array:
    key = (float(a), float(b))
    arr = _F32_PAIR_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1]], dtype=mx.float32)
        _F32_PAIR_CACHE[key] = arr
    return arr


def _as_contig_f32(arr: mx.array) -> mx.array:
    if arr.dtype != mx.float32:
        arr = arr.astype(mx.float32)
    return mx.contiguous(arr)


def _get_cached_kernel(
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    header: str = "",
) -> Any:
    k = _KERNEL_CACHE.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            source=source,
            header=header,
        )
        _KERNEL_CACHE[name] = k
    return k


def _get_bf16_gemv_kernel(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,
    vectorized: bool,
) -> Any:
    x_tag = "f32" if x_is_fp32 else "bf16"
    v_tag = "vec8" if vectorized else "scalar"
    name = f"m1max_bf16_gemv_l{lanes}_{x_tag}_{out_mode}_{v_tag}"
    k = _KERNEL_CACHE.get(name)
    if k is not None:
        return k

    inputs = ["x", "weight"]
    if out_mode == "crelu2_bf16":
        inputs.append("clamp_scale")
    elif out_mode == "bf16_add":
        inputs.append("residual")
    source = (
        _make_runtime_m_vec8_source(lanes=lanes, x_is_fp32=x_is_fp32, out_mode=out_mode)
        if vectorized
        else _make_runtime_m_scalar_source(lanes=lanes, x_is_fp32=x_is_fp32, out_mode=out_mode)
    )
    return _get_cached_kernel(name, inputs, ["out"], source, header=_BF16_HEADER)


def _get_moe_wsum_rmsnorm_kernel(*, has_inv_order: bool) -> Any:
    name = "m1max_moe_wsum_rmsnorm_sorted" if has_inv_order else "m1max_moe_wsum_rmsnorm"
    inputs = (
        ["y", "inv_order", "scores", "weight", "eps"]
        if has_inv_order
        else ["y", "scores", "weight", "eps"]
    )
    return _get_cached_kernel(
        name,
        inputs,
        ["out"],
        _make_moe_wsum_rmsnorm_source(has_inv_order=has_inv_order),
    )


def _get_clamped_relu2_safe_kernel() -> Any:
    return _get_cached_kernel(
        "m1max_clamped_relu2_safe",
        ["x", "clamp_scale"],
        ["out"],
        _CLAMPED_RELU2_SAFE_SOURCE,
    )


def _get_wr_write_and_read_normed_kernel() -> Any:
    """Return cached Metal kernel fusing wide_write + wide_read_rms_norm (D <= 4096)."""
    return _get_cached_kernel(
        "m1max_wr_write_and_read_normed_1p",
        [
            "streams",
            "update",
            "write_logit",
            "retention_logit",
            "read_logit",
            "weight",
            "params",
        ],
        ["out_streams", "out_normed"],
        _WR_WRITE_AND_READ_NORMED_1PASS_SOURCE,
    )


def _get_wr_write_and_read2_normed_kernel() -> Any:
    """Return cached Metal kernel fusing wide_write + wide_read2_rms_norm (D <= 4096)."""
    return _get_cached_kernel(
        "m1max_wr_write_and_read2_normed_1p",
        [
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
        ["out_streams", "out1", "out2"],
        _WR_WRITE_AND_READ2_NORMED_1PASS_SOURCE,
    )


# ---------------------------------------------------------------------------
# Internal dispatch helpers
# ---------------------------------------------------------------------------
def _choose_lanes_and_tg(
    n_out: int, lane_mode: str = "auto", threadgroup_size: int | None = None
) -> tuple[int, int]:
    if lane_mode == "8":
        lanes = 8
    elif lane_mode == "32":
        lanes = 32
    elif lane_mode == "auto":
        lanes = 32 if n_out < SMALL_N_32LANE_THRESHOLD else 8
    else:
        raise ValueError(f"Unsupported lane_mode={lane_mode!r}; expected 'auto', '8', or '32'")
    tg = threadgroup_size if threadgroup_size is not None else (
        DEFAULT_TG_32LANE if lanes == 32 else DEFAULT_TG_8LANE
    )
    return lanes, tg


def _pad_grid_x(total_threads: int, tg: int) -> int:
    return ((total_threads + tg - 1) // tg) * tg


def should_use_custom_m1(n_out: int, k_in: int) -> bool:
    """Policy hook deciding whether M=1 skinny_bf16_gemv uses custom Metal vs MLX."""
    del n_out, k_in
    return DEFAULT_USE_CUSTOM_M1_GEMV


def clamped_relu2_safe(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Tanh-clamped squared ReLU using precise tanh and NaN propagation."""
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be > 0, got {clamp_scale}")
    total = x.size
    if total == 0 or mx.default_device() != mx.gpu:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(x.dtype)
        relu = mx.maximum(clamped, 0)
        return relu * relu
    kernel = _get_clamped_relu2_safe_kernel()
    tg = 256
    grid_x = _pad_grid_x(total, tg)
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(-1)),
            _cached_f32_scalar(clamp_scale),
        ],
        template=[("T_IO", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


# ---------------------------------------------------------------------------
# 1. H1 — Fused BF16-weight -> FP32-logits Decode Head (`bf16_decode_head`)
# ---------------------------------------------------------------------------
def _bf16_decode_head_metal(
    x_2d: mx.array,
    weight: mx.array,
    *,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
) -> mx.array:
    m_rows, k_in = x_2d.shape
    v_out = weight.shape[0]
    x_is_fp32 = x_2d.dtype == mx.float32
    vectorized = (k_in % 8 == 0) and (x_2d.nbytes > 64) and (weight.nbytes > 64)
    lanes, tg = _choose_lanes_and_tg(v_out, lane_mode=lane_mode, threadgroup_size=threadgroup_size)
    kernel = _get_bf16_gemv_kernel(
        lanes=lanes,
        x_is_fp32=x_is_fp32,
        out_mode="fp32",
        vectorized=vectorized,
    )
    (out,) = kernel(
        inputs=[mx.contiguous(x_2d), mx.contiguous(weight)],
        grid=(_pad_grid_x(v_out * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, v_out)],
        output_dtypes=[mx.float32],
    )
    return out


def _vocab_chunked_fp32_head(x_2d: mx.array, weight: mx.array) -> mx.array:
    """Memory-safe FP32 logits fallback that never materializes a 3.07 GiB weight copy."""
    x_f32 = x_2d.astype(mx.float32)
    v_out = weight.shape[0]
    if v_out <= DECODE_HEAD_VOCAB_CHUNK:
        return mx.matmul(x_f32, weight.astype(mx.float32).T)
    chunks: list[mx.array] = []
    for start in range(0, v_out, DECODE_HEAD_VOCAB_CHUNK):
        end = min(start + DECODE_HEAD_VOCAB_CHUNK, v_out)
        chunks.append(mx.matmul(x_f32, weight[start:end].astype(mx.float32).T))
    return mx.concatenate(chunks, axis=-1)


def bf16_decode_head(
    x: mx.array,
    weight: mx.array,
    *,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
) -> mx.array:
    """Project hidden states against BF16 `lm_head.weight` into FP32 logits.

    Supports `M = 1..6` in a single zero-recompile Metal dispatch (accepting
    BF16, FP32, or FP16 `x`) with zero FP32 weight materialization (-3.07 GiB
    RAM on NemoChonk `vocab=262144, dim=3072`).

    For `7 <= M <= 12`, executes chunked Metal calls of <= 6 rows (still zero
    extra weight memory). For `M > 12`, uses vocab-chunked FP32 matmul.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [V, K], got shape {weight.shape}")
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible shapes for bf16_decode_head: x={x.shape}, weight={weight.shape}"
        )

    lead_shape = x.shape[:-1]
    v_out, k_in = weight.shape
    out_shape = (*lead_shape, v_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or v_out == 0:
        return mx.zeros(out_shape, dtype=mx.float32)
    if k_in == 0:
        return mx.zeros(out_shape, dtype=mx.float32)

    x_2d = x.reshape(m_rows, k_in)
    if mx.default_device() != mx.gpu or weight.dtype != mx.bfloat16:
        return _vocab_chunked_fp32_head(x_2d, weight).reshape(out_shape)

    # Keep BF16 or FP32 directly (lossless); promote any other dtype (e.g. FP16) to FP32.
    if x_2d.dtype not in (mx.bfloat16, mx.float32):
        x_2d = x_2d.astype(mx.float32)

    if 1 <= m_rows <= MAX_SKINNY_M:
        out_2d = _bf16_decode_head_metal(
            x_2d, weight, lane_mode=lane_mode, threadgroup_size=threadgroup_size
        )
        return out_2d.reshape(out_shape)

    if m_rows <= DECODE_HEAD_CHUNK_M_LIMIT:
        parts = [
            _bf16_decode_head_metal(
                x_2d[s : min(s + MAX_SKINNY_M, m_rows)],
                weight,
                lane_mode=lane_mode,
                threadgroup_size=threadgroup_size,
            )
            for s in range(0, m_rows, MAX_SKINNY_M)
        ]
        return mx.concatenate(parts, axis=0).reshape(out_shape)

    return _vocab_chunked_fp32_head(x_2d, weight).reshape(out_shape)


# ---------------------------------------------------------------------------
# 2. H1b — Unified Zero-Recompile Runtime-M Skinny BF16 GEMV (`M=1..6`)
# ---------------------------------------------------------------------------
def skinny_bf16_gemv(
    x: mx.array,
    weight: mx.array,
    *,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
    force_custom_m1: bool = False,
    use_custom_m1: bool | None = None,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
) -> mx.array:
    """Unified zero-recompile runtime-M BF16 GEMV for M=2..6 (smart M=1, MLX M>=7).

    Defeats M1 Max's 2.8x steel_gemm bandwidth cliff (314 -> 108 GB/s) on BF16
    trunk linears during MTP verification (`M=2..6`) and small-batch decode
    (`B=2..6, T=1`) with pure FP32 accumulation and BF16 output.

    Optional `residual` (`+ shared_out` epilogue for `routed_expert_up_proj`)
    fuses the elementwise BF16 residual add directly in registers at `M=1..6`!
    """
    if residual is not None and bias is None:
        return bf16_gemv_add(
            x,
            weight,
            residual,
            force_custom_m1=(
                DEFAULT_USE_CUSTOM_M1_ADD
                if (use_custom_m1 is None and not force_custom_m1)
                else (True if force_custom_m1 else bool(use_custom_m1))
            ),
            lane_mode=lane_mode,
            threadgroup_size=threadgroup_size,
        )

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {weight.shape}")
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible shapes for skinny_bf16_gemv: x={x.shape}, weight={weight.shape}"
        )

    lead_shape = x.shape[:-1]
    n_out, k_in = weight.shape
    out_shape = (*lead_shape, n_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if k_in == 0:
        out = mx.zeros(out_shape, dtype=x.dtype)
        if bias is not None:
            out = out + bias
        return (out + residual) if residual is not None else out

    # Fallback to stock MLX for non-GPU, non-BF16, or M >= 7
    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
        or m_rows > MAX_SKINNY_M
    ):
        out = mx.matmul(x, weight.T)
        if bias is not None:
            out = out + bias
        return (out + residual) if residual is not None else out

    # Smart M=1 dispatch
    if m_rows == 1:
        custom_m1 = (
            True
            if force_custom_m1
            else (should_use_custom_m1(n_out, k_in) if use_custom_m1 is None else bool(use_custom_m1))
        )
        if not custom_m1:
            out = mx.matmul(x, weight.T)
            if bias is not None:
                out = out + bias
            return (out + residual) if residual is not None else out

    x_2d = mx.contiguous(x.reshape(m_rows, k_in))
    w_2d = mx.contiguous(weight)
    vectorized = (k_in % 8 == 0) and (x_2d.nbytes > 64) and (w_2d.nbytes > 64)
    lanes, tg = _choose_lanes_and_tg(n_out, lane_mode=lane_mode, threadgroup_size=threadgroup_size)
    kernel = _get_bf16_gemv_kernel(
        lanes=lanes,
        x_is_fp32=False,
        out_mode="bf16",
        vectorized=vectorized,
    )
    (out_2d,) = kernel(
        inputs=[x_2d, w_2d],
        grid=(_pad_grid_x(n_out * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    out = out_2d.reshape(out_shape)
    if bias is not None:
        out = out + bias
    return (out + residual) if residual is not None else out


def bf16_gemv_add(
    x: mx.array,
    weight: mx.array,
    residual: mx.array,
    *,
    force_custom_m1: bool = DEFAULT_USE_CUSTOM_M1_ADD,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
) -> mx.array:
    """W3-3 Fused BF16 GEMV + residual add (`x @ weight.T + residual`) for M=1..6.

    Designed for `routed_expert_up_proj [3072, 768] + shared_out` across all 28 MoE
    layers (+ MTP), eliminating 28 elementwise-add dispatches & DRAM round-trips per
    step while keeping `M=2..6` off M1 Max's 108 GB/s steel_gemm cliff.
    0-ULP bit-identical to `skinny_bf16_gemv(x, weight, force_custom_m1=True) + residual`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {weight.shape}")
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible shapes for bf16_gemv_add: x={x.shape}, weight={weight.shape}"
        )

    lead_shape = x.shape[:-1]
    n_out, k_in = weight.shape
    out_shape = (*lead_shape, n_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if k_in == 0:
        return mx.zeros(out_shape, dtype=x.dtype) + residual

    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
        or residual.dtype != mx.bfloat16
        or residual.shape != out_shape
        or m_rows > MAX_SKINNY_M
        or (m_rows == 1 and not force_custom_m1)
    ):
        return mx.matmul(x, weight.T) + residual

    x_2d = mx.contiguous(x.reshape(m_rows, k_in))
    w_2d = mx.contiguous(weight)
    r_2d = mx.contiguous(residual.reshape(m_rows, n_out))
    vectorized = (k_in % 8 == 0) and (x_2d.nbytes > 64) and (w_2d.nbytes > 64)
    lanes, tg = _choose_lanes_and_tg(n_out, lane_mode=lane_mode, threadgroup_size=threadgroup_size)
    kernel = _get_bf16_gemv_kernel(
        lanes=lanes,
        x_is_fp32=False,
        out_mode="bf16_add",
        vectorized=vectorized,
    )
    (out_2d,) = kernel(
        inputs=[x_2d, w_2d, r_2d],
        grid=(_pad_grid_x(n_out * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 3. Fused BF16 GEMV + Clamped ReLU^2 (`shared_experts.w1` & `dense_ffn.w1`)
# ---------------------------------------------------------------------------
def bf16_gemv_crelu2(
    x: mx.array,
    weight: mx.array,
    clamp_scale: float = 16.0,
    *,
    force_custom_m1: bool = DEFAULT_USE_CUSTOM_M1_CRELU2,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
) -> mx.array:
    """Fused BF16 GEMV + tanh-clamped squared ReLU in registers (`M=1..6`).

    Computes `clamped_relu2(x @ weight.T, clamp_scale)` in a single Metal pass
    for `1 <= M <= 6` (including `M=1` by default to eliminate the separate
    activation launch and intermediate DRAM round-trip). Falls back cleanly to
    `clamped_relu2_safe(mx.matmul(x, weight.T), clamp_scale)` for `M >= 7`.
    """
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be > 0, got {clamp_scale}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {weight.shape}")
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible shapes for bf16_gemv_crelu2: x={x.shape}, weight={weight.shape}"
        )

    lead_shape = x.shape[:-1]
    n_out, k_in = weight.shape
    out_shape = (*lead_shape, n_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if k_in == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
        or m_rows > MAX_SKINNY_M
        or (m_rows == 1 and not force_custom_m1)
    ):
        return clamped_relu2_safe(mx.matmul(x, weight.T), clamp_scale)

    x_2d = mx.contiguous(x.reshape(m_rows, k_in))
    w_2d = mx.contiguous(weight)
    vectorized = (k_in % 8 == 0) and (x_2d.nbytes > 64) and (w_2d.nbytes > 64)
    lanes, tg = _choose_lanes_and_tg(n_out, lane_mode=lane_mode, threadgroup_size=threadgroup_size)
    kernel = _get_bf16_gemv_kernel(
        lanes=lanes,
        x_is_fp32=False,
        out_mode="crelu2_bf16",
        vectorized=vectorized,
    )
    (out_2d,) = kernel(
        inputs=[x_2d, w_2d, _cached_f32_scalar(clamp_scale)],
        grid=(_pad_grid_x(n_out * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 4. Fused WideResidual Write + Next-Branch Read-Normed (1-out & 2-out)
# ---------------------------------------------------------------------------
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
        streams.astype(mx.float32) * retention[None, None, :, None]
        + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
    )
    return out.astype(streams.dtype)


def _wide_read_rms_fallback(
    streams: mx.array,
    read_logit: mx.array,
    weight: mx.array,
    eps: float,
) -> mx.array:
    factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
    mix = mx.sum(
        streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
        axis=-2,
    ).astype(streams.dtype)
    return mx.fast.rms_norm(mix, weight, eps)


def wide_write_and_read_normed(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused WideResidual write + next-branch read-normed in a single Metal dispatch.

    Args:
        streams: `[B, T, S, D]` residual streams tensor.
        update: `[B, T, D]` branch update tensor.
        write_logit: `[S]` write gate logits.
        retention_logit: `[S]` retention logits.
        max_forget: scalar retention max_forget (`0.1` on NemoChonk).
        read_logit: `[S]` next-branch read gate logits.
        norm_weight: `[D]` next-branch RMSNorm weight.
        eps: RMSNorm epsilon.

    Returns:
        `(new_streams, next_normed)` with shapes `([B, T, S, D], [B, T, D])`,
        0-ULP bit-identical to `wide_write(...)` + `wide_read_rms_norm(...)`.
    """
    orig_shape = streams.shape
    if streams.ndim != 4 or update.ndim != 3:
        raise ValueError(
            f"Expected streams [B, T, S, D] and update [B, T, D], got {streams.shape} & {update.shape}"
        )
    batch, seq_len, num_streams, hidden = orig_shape
    if update.shape != (batch, seq_len, hidden):
        raise ValueError(
            f"Update shape {update.shape} does not match streams shape {orig_shape}"
        )

    num_rows = batch * seq_len
    if num_rows == 0 or hidden == 0:
        return (
            mx.zeros(orig_shape, dtype=streams.dtype),
            mx.zeros((batch, seq_len, hidden), dtype=streams.dtype),
        )

    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 4096
        or update.dtype != streams.dtype
        or norm_weight.dtype != streams.dtype
    ):
        new_streams = _wide_write_fallback(
            streams, update, write_logit, retention_logit, max_forget
        )
        next_normed = _wide_read_rms_fallback(new_streams, read_logit, norm_weight, eps)
        return new_streams, next_normed

    kernel = _get_wr_write_and_read_normed_kernel()
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    out_streams, out_normed = kernel(
        inputs=[
            flat_s,
            flat_u,
            _as_contig_f32(write_logit),
            _as_contig_f32(retention_logit),
            _as_contig_f32(read_logit),
            mx.contiguous(norm_weight),
            _cached_f32_pair(max_forget, eps),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    return out_streams.reshape(orig_shape), out_normed.reshape(batch, seq_len, hidden)


def wide_write_and_read2_normed(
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
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused WideResidual write + next-layer dual read-normed (mixer + MoE shortcut).

    Fuses end-of-layer `wide_write` with start-of-next-MoE-layer `wide_read2_rms_norm`
    in a single Metal dispatch (eliminating 28 additional dispatches/step across
    NemoChonk's inter-layer boundaries).

    Returns:
        `(new_streams, next_normed1, next_normed2)` — 0-ULP bit-identical to
        `wide_write(...)` followed by `wide_read2_rms_norm(...)`.
    """
    orig_shape = streams.shape
    if streams.ndim != 4 or update.ndim != 3:
        raise ValueError(
            f"Expected streams [B, T, S, D] and update [B, T, D], got {streams.shape} & {update.shape}"
        )
    batch, seq_len, num_streams, hidden = orig_shape
    if update.shape != (batch, seq_len, hidden):
        raise ValueError(
            f"Update shape {update.shape} does not match streams shape {orig_shape}"
        )

    num_rows = batch * seq_len
    if num_rows == 0 or hidden == 0:
        empty_h = mx.zeros((batch, seq_len, hidden), dtype=streams.dtype)
        return mx.zeros(orig_shape, dtype=streams.dtype), empty_h, empty_h

    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 4096
        or update.dtype != streams.dtype
        or norm_weight1.dtype != streams.dtype
        or norm_weight2.dtype != streams.dtype
    ):
        new_streams = _wide_write_fallback(
            streams, update, write_logit, retention_logit, max_forget
        )
        n1 = _wide_read_rms_fallback(new_streams, read_logit1, norm_weight1, eps)
        n2 = _wide_read_rms_fallback(new_streams, read_logit2, norm_weight2, eps)
        return new_streams, n1, n2

    kernel = _get_wr_write_and_read2_normed_kernel()
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    out_streams, out1, out2 = kernel(
        inputs=[
            flat_s,
            flat_u,
            _as_contig_f32(write_logit),
            _as_contig_f32(retention_logit),
            _as_contig_f32(read_logit1),
            mx.contiguous(norm_weight1),
            _as_contig_f32(read_logit2),
            mx.contiguous(norm_weight2),
            _cached_f32_pair(max_forget, eps),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (num_rows, num_streams, hidden),
            (num_rows, hidden),
            (num_rows, hidden),
        ],
        output_dtypes=[streams.dtype, streams.dtype, streams.dtype],
    )
    h_shape = (batch, seq_len, hidden)
    return out_streams.reshape(orig_shape), out1.reshape(h_shape), out2.reshape(h_shape)


# ---------------------------------------------------------------------------
# 5. W3-3 Fused MoE Weighted Sum + Routed Expert RMSNorm (`D=768, top_k=10`)
# ---------------------------------------------------------------------------
def moe_weighted_sum_rms_norm(
    y: mx.array,
    scores: mx.array,
    norm_weight: mx.array,
    eps: float = 1e-5,
    *,
    inv_order: mx.array | None = None,
) -> mx.array:
    """W3-3 Fused `moe_weighted_sum` + `routed_expert_norm` in ONE 256-thread TG.

    Replaces `mx.sum(y.squeeze(-2) * scores[..., None].astype(y.dtype), axis=-2)`
    followed by `mx.fast.rms_norm(routed_out, norm_weight, eps)` across all 28 MoE
    layers (+ MTP), keeping `routed_out` (`D=768`, 3 elems/thread) in registers!

    Args:
        y: Expert `w2` outputs.
            - Unsorted (`inv_order=None`): `[..., top_k, 1, D]` or `[..., top_k, D]`.
            - Sorted (`inv_order` provided): `[N * top_k, 1, D]` or `[N * top_k, D]`.
        scores: Routing weights `[..., top_k]` (float32 or `y.dtype`).
        norm_weight: RMSNorm weight `[D]` (`y.dtype`).
        eps: RMSNorm epsilon (`1e-5`).
        inv_order: Optional `[N * top_k]` gather-sort inverse permutation (`uint32`/`int32`).

    Returns:
        Normalized routed output of shape `(*scores.shape[:-1], D)` and dtype `y.dtype`.
    """
    lead_shape = scores.shape[:-1]
    top_k = scores.shape[-1]
    hidden = y.shape[-1]
    out_shape = (*lead_shape, hidden)

    num_rows = 1
    for d in lead_shape:
        num_rows *= d
    if num_rows == 0 or hidden == 0:
        return mx.zeros(out_shape, dtype=y.dtype)

    if (
        mx.default_device() != mx.gpu
        or top_k == 0
        or top_k > 16
        or hidden > 4096
        or norm_weight.dtype != y.dtype
    ):
        if inv_order is not None:
            y_flat = y.reshape(num_rows * top_k, hidden)[inv_order].reshape(num_rows, top_k, hidden)
        else:
            y_flat = y.reshape(num_rows, top_k, hidden)
        s_flat = scores.reshape(num_rows, top_k, 1).astype(mx.float32)
        routed = mx.sum(y_flat.astype(mx.float32) * s_flat, axis=-2).astype(y.dtype)
        return mx.fast.rms_norm(routed, norm_weight, eps).reshape(out_shape)

    scores_2d = _as_contig_f32(scores.reshape(num_rows, top_k))
    w_1d = mx.contiguous(norm_weight)
    eps_arr = _cached_f32_scalar(eps)

    if inv_order is not None:
        y_2d = mx.contiguous(y.reshape(num_rows * top_k, hidden))
        inv_1d = inv_order.reshape(-1)
        if inv_1d.dtype != mx.uint32:
            inv_1d = inv_1d.astype(mx.uint32)
        inv_1d = mx.contiguous(inv_1d)
        kernel = _get_moe_wsum_rmsnorm_kernel(has_inv_order=True)
        (out_2d,) = kernel(
            inputs=[y_2d, inv_1d, scores_2d, w_1d, eps_arr],
            template=[("T_IO", y.dtype)],
            grid=(256, num_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_rows, hidden)],
            output_dtypes=[y.dtype],
        )
    else:
        y_3d = mx.contiguous(y.reshape(num_rows, top_k, hidden))
        kernel = _get_moe_wsum_rmsnorm_kernel(has_inv_order=False)
        (out_2d,) = kernel(
            inputs=[y_3d, scores_2d, w_1d, eps_arr],
            template=[("T_IO", y.dtype)],
            grid=(256, num_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_rows, hidden)],
            output_dtypes=[y.dtype],
        )
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 6. Drop-in nn.Linear helpers, W3-1 full-trunk installer & PSO warmup
# ---------------------------------------------------------------------------
# Wave 14 (`W14-D0`): hoisted module-level constants for zero-alloc hot dispatch
_MX_GPU = mx.gpu
_MX_BF16 = mx.bfloat16
_MX_F32 = mx.float32
_OUT_DT_BF16: list[Any] = [mx.bfloat16]
_OUT_DT_F32: list[Any] = [mx.float32]
_EMPTY_TPL: list[Any] = []


class SkinnyBF16Linear(nn.Linear):
    """Drop-in `nn.Linear` subclass dispatching M=2..6 BF16 calls to `skinny_bf16_gemv`.

    Preserves exact `nn.Linear` parameter tree (`weight`, optional `bias`) and
    `isinstance(..., nn.Linear)` checks for seamless safetensors loading and
    `mx.compile` compatibility.
    """

    def __call__(self, x: mx.array) -> mx.array:
        w = dict.__getitem__(self, "weight")
        if (
            not self.training
            and x.dtype == _MX_BF16
            and w.dtype == _MX_BF16
            and mx.default_device() == _MX_GPU
        ):
            return skinny_bf16_gemv(x, w, bias=dict.get(self, "bias"))
        bias = dict.get(self, "bias")
        out = x @ w.T
        return (out + bias) if bias is not None else out


def is_plain_bf16_linear(mod: Any) -> bool:
    """Return True if `mod` is a bias-free BF16 `nn.Linear` or `SkinnyBF16Linear`."""
    return (
        type(mod) in (nn.Linear, SkinnyBF16Linear)
        and "bias" not in mod
        and hasattr(mod, "weight")
        and mod.weight.dtype == mx.bfloat16
    )


def linear_bf16(linear: nn.Module, x: mx.array) -> mx.array:
    """Functional helper: use `skinny_bf16_gemv` if `linear` is a BF16 `nn.Linear`."""
    if (
        type(linear) in (nn.Linear, SkinnyBF16Linear)
        and not linear.training
        and x.dtype == mx.bfloat16
        and linear.weight.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    ):
        bias = linear["bias"] if "bias" in linear else None
        return skinny_bf16_gemv(x, linear.weight, bias=bias)
    return linear(x)


_ALWAYS_SKIP_PATH_TOKENS = (
    "lm_head",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "mm_projector",
)


def install_skinny_bf16_linears(
    model: nn.Module,
    *,
    include_mtp: bool = False,
    skip_external_fused: bool = True,
    skip_crelu2_w1: bool = True,
    skip_moe_gate_down: bool = False,
    skip_paths: set[str] | None = None,
) -> dict[str, Any]:
    """W3-1: Guarantee 100% `skinny_bf16_gemv` coverage across BF16 trunk `nn.Linear`s.

    Performs an in-place zero-copy `__class__ = SkinnyBF16Linear` upgrade on all
    eligible BF16 `nn.Linear` modules in `model` so ZERO trunk weights (e.g., DSA
    `o_proj`/`wq_b`, Dense `w2`, MoE `shared_experts.w2`/`gate`/`down`/`up` =
    1,512 MiB) fall onto M1 Max's 108 GB/s `steel_gemm` cliff at `M=2..6`!

    Fusion-safe by default (`skip_external_fused=True`, `skip_crelu2_w1=True`):
    keeps `type(m) is nn.Linear` intact on modules consumed by external zero-copy
    fusions (`gdp.{wqkv_gate,w_decay_beta,o_proj}`, `dsa.{qkv_proj,indexer.wk,
    indexer.weights_proj}`, and `ClampedReLU2FeedForward.w1`). Set
    `skip_external_fused=False` if running standalone without GDP/DSA fusions.

    Returns an audit dict with `patched_count`, `patched_mib`, `patched_paths`,
    `skipped_external_fused`, `skipped_crelu2_w1`, and `skipped_other`.
    """
    modules_by_path: dict[str, nn.Module] = dict(model.named_modules())
    extra_skip = skip_paths or set()

    patched_paths: list[str] = []
    skipped_external: list[str] = []
    skipped_w1: list[str] = []
    skipped_other: list[str] = []
    patched_bytes = 0

    for path, mod in modules_by_path.items():
        if not path or type(mod) is not nn.Linear:
            continue
        if not hasattr(mod, "weight") or mod.weight.dtype != mx.bfloat16:
            skipped_other.append(path)
            continue

        parts = path.split(".")
        if path in extra_skip or any(tok in parts for tok in _ALWAYS_SKIP_PATH_TOKENS):
            skipped_other.append(path)
            continue
        if not include_mtp and "mtp" in parts:
            skipped_other.append(path)
            continue

        parent_path = ".".join(parts[:-1])
        leaf = parts[-1]
        parent = modules_by_path.get(parent_path)

        # Skip ClampedReLU2FeedForward.w1 (uses fused bf16_gemv_crelu2!)
        if skip_crelu2_w1 and leaf == "w1" and parent is not None and hasattr(parent, "clamp_scale"):
            skipped_w1.append(path)
            continue

        # Skip external zero-copy fused projections that check `type(mod) is nn.Linear`
        if skip_external_fused and parent is not None:
            is_gdp_attn = hasattr(parent, "wqkv_gate") and hasattr(parent, "w_decay_beta")
            if is_gdp_attn and leaf in ("wqkv_gate", "w_decay_beta", "o_proj"):
                skipped_external.append(path)
                continue
            is_dsa_attn = hasattr(parent, "qkv_proj") and hasattr(parent, "indexer")
            if is_dsa_attn and leaf == "qkv_proj":
                skipped_external.append(path)
                continue
            is_dsa_indexer = hasattr(parent, "wq_b") and hasattr(parent, "wk") and hasattr(parent, "weights_proj")
            if is_dsa_indexer and leaf in ("wk", "weights_proj"):
                skipped_external.append(path)
                continue

        if skip_moe_gate_down and parent is not None:
            is_latent_moe = hasattr(parent, "gate") and hasattr(parent, "routed_expert_down_proj")
            if is_latent_moe and leaf in ("gate", "routed_expert_down_proj"):
                skipped_external.append(path)
                continue

        mod.__class__ = SkinnyBF16Linear
        patched_paths.append(path)
        patched_bytes += mod.weight.nbytes

    return {
        "patched_count": len(patched_paths),
        "patched_mib": patched_bytes / (1024**2),
        "patched_paths": patched_paths,
        "skipped_external_fused": skipped_external,
        "skipped_crelu2_w1": skipped_w1,
        "skipped_other": skipped_other,
    }


def warmup_m1max_bf16_kernels() -> None:
    """Pre-compile all runtime-M Metal PSOs once at load time (zero decode JIT stalls)."""
    if mx.default_device() != mx.gpu:
        return
    x_bf = mx.zeros((2, 64), dtype=mx.bfloat16)
    x_f32 = mx.zeros((2, 64), dtype=mx.float32)
    w_big = mx.zeros((512, 64), dtype=mx.bfloat16)
    w_sml = mx.zeros((64, 64), dtype=mx.bfloat16)
    res_big = mx.zeros((2, 512), dtype=mx.bfloat16)
    res_sml = mx.zeros((2, 64), dtype=mx.bfloat16)
    outs = [
        bf16_decode_head(x_f32, w_big),
        bf16_decode_head(x_bf, w_big),
        skinny_bf16_gemv(x_bf, w_big),
        skinny_bf16_gemv(x_bf, w_sml),
        bf16_gemv_crelu2(x_bf, w_big, 16.0),
        bf16_gemv_add(x_bf, w_big, res_big),
        bf16_gemv_add(x_bf, w_sml, res_sml),
    ]
    s = mx.zeros((1, 2, 3, 256), dtype=mx.bfloat16)
    u = mx.zeros((1, 2, 256), dtype=mx.bfloat16)
    lg = mx.zeros((3,), dtype=mx.float32)
    nw = mx.ones((256,), dtype=mx.bfloat16)
    outs.extend(wide_write_and_read_normed(s, u, lg, lg, 0.1, lg, nw, 1e-5))
    outs.extend(wide_write_and_read2_normed(s, u, lg, lg, 0.1, lg, nw, lg, nw, 1e-5))
    y_moe = mx.zeros((1, 2, 10, 768), dtype=mx.bfloat16)
    sc_moe = mx.ones((1, 2, 10), dtype=mx.float32)
    nw_moe = mx.ones((768,), dtype=mx.bfloat16)
    inv_moe = mx.arange(20, dtype=mx.uint32)
    outs.append(moe_weighted_sum_rms_norm(y_moe, sc_moe, nw_moe, 1e-5))
    outs.append(moe_weighted_sum_rms_norm(y_moe.reshape(20, 768), sc_moe, nw_moe, 1e-5, inv_order=inv_moe))
    mx.eval(*outs)


__all__ = [
    "DEFAULT_TG_32LANE",
    "DEFAULT_TG_8LANE",
    "DEFAULT_USE_CUSTOM_M1_ADD",
    "DEFAULT_USE_CUSTOM_M1_CRELU2",
    "DEFAULT_USE_CUSTOM_M1_GEMV",
    "DECODE_HEAD_CHUNK_M_LIMIT",
    "DECODE_HEAD_VOCAB_CHUNK",
    "MAX_SKINNY_M",
    "SMALL_N_32LANE_THRESHOLD",
    "SkinnyBF16Linear",
    "_get_wr_write_and_read2_normed_kernel",
    "_get_wr_write_and_read_normed_kernel",
    "bf16_decode_head",
    "bf16_gemv_add",
    "bf16_gemv_crelu2",
    "clamped_relu2_safe",
    "install_skinny_bf16_linears",
    "is_plain_bf16_linear",
    "linear_bf16",
    "moe_weighted_sum_rms_norm",
    "should_use_custom_m1",
    "skinny_bf16_gemv",
    "warmup_m1max_bf16_kernels",
    "wide_write_and_read2_normed",
    "wide_write_and_read_normed",
]
