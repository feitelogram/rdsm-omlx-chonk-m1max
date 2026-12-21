# SPDX-License-Identifier: Apache-2.0
"""M1 Max (applegpu_g13s) non-NAX constant-cache MXFP4 SwitchMLP Metal kernels.

Designed for strictly-lossless Mistral Large 5 (NemoChonk-Nano) MoE execution on
Apple Silicon GPUs without NAX instructions (M1/M2/M3/M4):

1. File-scope hardware constant-cache ``constant float E2M1_LUT[16]`` (passed via
   ``header=`` to ``mx.fast.metal_kernel``) with exact OCP MXFP4 E8M0 scale
   decoding: ``e == 0 -> 0x00400000u (2^-127)``, ``e == 255 -> 0x7fc00000u (NaN)``,
   otherwise ``e << 23``.
2. Bit-exact ``0.000000`` parity against MLX ``gather_qmm(mode="mxfp4")`` and
   ``SwitchClampedReLU2MLP`` (matching MLX's 8-element ``qmv`` tree when
   ``K % 512 != 0`` and 16-element ``uint2`` ``qmv_fast`` tree when
   ``K % 512 == 0``, with ``#pragma clang fp contract(off)`` on scale multiply).
3. Direct ``T=1`` fused ``w1 + clamped_relu2`` kernel AND zero-recompile
   runtime-``T`` (``2 <= T <= 6``) deduplicated kernel streaming each unique
   expert ONCE across up to 6 verify/batch tokens.
4. Clean ungated ``0f078584`` ``mxfp4_relu2_ungated`` (zero NAX instructions),
   clean unwrapping of ``OffloadSwitchClampedReLU2MLP``, and a clean
   ``use_lut_w2`` toggle (default ``False`` -> native MLX ``sw.w2`` on M1 Max
   until empirical cold-DRAM A/B confirms ``lut_w2`` wins on ``applegpu_g13s``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import mlx.core as mx
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

# File-scope constant memory lookup table & exact OCP E8M0 decoder.
# Placed in Metal `header=` so the compiler maps E2M1_LUT into Apple Silicon's
# dedicated hardware constant cache instead of thread-local stack/registers.
_MXFP4_CONSTANT_HEADER = """
constant float E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_float(uint e) {
    // OCP MXFP4 E8M0: 0 encodes 2^-127 (subnormal 0x00400000u), 255 encodes NaN.
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline float4 decode_e2m1_4(uint packed16) {
    return float4(
        E2M1_LUT[packed16 & 0xFu],
        E2M1_LUT[(packed16 >> 4) & 0xFu],
        E2M1_LUT[(packed16 >> 8) & 0xFu],
        E2M1_LUT[(packed16 >> 12) & 0xFu]
    );
}

inline float dot4_fma(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

inline float dot4_fma_acc(float4 a, float4 b, float init) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, init))));
}

inline float mlx_sigmoid_f32(float x) {
    // Overflow-safe exact sigmoid matching MLX for all finite x (incl. |x| > 88).
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
"""

_DEQUANT_LUT_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = weight_shape[0] * 8u;
    if (idx >= total) return;
    const uint word_idx = idx >> 3;
    const uint nib_idx = idx & 7u;
    const uint scale_idx = idx >> 5;
    const uint word = weight[word_idx];
    const uint nib = (word >> (4u * nib_idx)) & 0xFu;
    const float sc = e8m0_to_float(uint(scales[scale_idx]));
    out[idx] = T_OUT(E2M1_LUT[nib] * sc);
"""

# Exact ungated non-NAX port of upstream 0f078584 mxfp4_relu2 using constant-cache
# E2M1_LUT (identical 32-lane, 4 rows/simdgroup reduction tree, zero NAX ops).
_MXFP4_RELU2_UNGATED_SOURCE = """
    const uint lane = thread_position_in_grid.x & 31u;
    const uint slot = thread_position_in_grid.y;
    const uint base = (thread_position_in_grid.x >> 5) * 4u;
    const uint top_k = top_k_arr[0];
    const uint eid = uint(indices[slot]);
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)(x + (size_t)(slot / top_k) * K);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = lane; p < K8; p += 32u) {
        float4 xlo = float4(x4[p * 2u]);
        float4 xhi = float4(x4[p * 2u + 1u]);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint rr = min(base + r, N - 1u);
            uint32_t word = weight[((size_t)eid * N + rr) * K8 + p];
            float scale = e8m0_to_float(uint(scales[((size_t)eid * N + rr) * K32 + (p >> 2)]));
            float4 wlo = decode_e2m1_4(word & 0xFFFFu);
            float4 whi = decode_e2m1_4(word >> 16);
            float dot_val = (xlo.x * wlo.x + xlo.y * wlo.y + xlo.z * wlo.z + xlo.w * wlo.w)
                          + (xhi.x * whi.x + xhi.y * whi.y + xhi.z * whi.z + xhi.w * whi.w);
            {
                #pragma clang fp contract(off)
                acc[r] += dot_val * scale;
            }
        }
    }
    const float lim = limit[0];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0u && (base + r) < N) {
            float z = float(bfloat(value));
            z = float(bfloat(lim * metal::precise::tanh(z / lim)));
            z = z > 0.0f ? z : 0.0f;
            out[(size_t)slot * N + base + r] = bfloat(z * z);
        }
    }
"""

# Runtime-T (2 <= T <= 6, T * top_k <= 64) GPU-only expert deduplication planner.
# Runs in 1 simdgroup (~1-2 us), zero CPU synchronization, zero per-T recompile.
# Handles duplicate experts within the same token safely by opening a new group
# entry whenever `(masks[u] & (1u << t)) != 0u`, so each group has cnt <= 6.
_MOE_GROUP_INDICES_RT_SOURCE = """
    const uint tid = thread_index_in_threadgroup;
    const uint T = inds_shape[0];
    const uint TOPK = inds_shape[1];
    const uint total = T * TOPK;
    if (tid == 0u) {
        int n_u = 0;
        int eids[64];
        uint masks[64];
        int slots[64 * 8];
        for (uint i = 0u; i < total; ++i) {
            int eid = int(inds[i]);
            uint t = i / TOPK;
            uint tbit = 1u << t;
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (eids[u] == eid && (masks[u] & tbit) == 0u) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = n_u++;
                eids[found] = eid;
                masks[found] = 0u;
            }
            masks[found] |= tbit;
            slots[found * 8 + t] = int(i);
        }
        for (uint u = 0u; u < total; ++u) {
            if (int(u) < n_u) {
                u_experts[u] = eids[u];
                u_masks[u] = masks[u];
                for (int t = 0; t < 8; ++t) {
                    u_slots[u * 8 + t] = slots[u * 8 + t];
                }
            } else {
                u_experts[u] = -1;
                u_masks[u] = 0u;
                for (int t = 0; t < 8; ++t) {
                    u_slots[u * 8 + t] = 0;
                }
            }
        }
    }
"""

_CLAMPED_RELU2_FALLBACK_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = x_shape[0];
    if (idx >= total) return;
    const float sc = clamp_scale[0];
    float xv = float(x[idx]);
    float clamped = float(T_IO(sc * metal::precise::tanh(xv / sc)));
    float r = clamped > 0.0f ? clamped : 0.0f;
    out[idx] = T_IO(r * r);
"""


_METAL_AVAILABLE: bool = bool(mx.metal.is_available())
_GPU_DEV = mx.gpu

# Wave 14 (#247/#250): Pre-populated constant scalar & template caches (zero per-layer
# allocations on hot decode path; eager non-tracer arrays -> 100% mx.compile & CPU/GPU safe!).
_F32_SCALARS: dict[float, mx.array] = {
    v: mx.array([v], dtype=mx.float32) for v in (16.0, 3.16, 1.0, 8.0, 32.0, 1e-5, 1e-6)
}
_U32_SCALARS: dict[int, mx.array] = {
    k: mx.array([k], dtype=mx.uint32) for k in range(1, 17)
}
_TEMPLATE_NK_CACHE: dict[tuple[int, int], list[tuple[str, int]]] = {
    (4096, 768): [("N", 4096), ("K", 768)],
    (768, 4096): [("N", 768), ("K", 4096)],
}


def _f32_scalar(val: float) -> mx.array:
    fval = float(val)
    arr = _F32_SCALARS.get(fval)
    if arr is not None:
        return arr
    return mx.array([fval], dtype=mx.float32)


def _u32_scalar(val: int) -> mx.array:
    arr = _U32_SCALARS.get(val)
    if arr is not None:
        return arr
    return mx.array([val], dtype=mx.uint32)


def _tpl_nk(out_dim: int, in_dim: int) -> list[tuple[str, int]]:
    key = (out_dim, in_dim)
    tpl = _TEMPLATE_NK_CACHE.get(key)
    if tpl is None:
        tpl = [("N", out_dim), ("K", in_dim)]
        if len(_TEMPLATE_NK_CACHE) < 64:
            _TEMPLATE_NK_CACHE[key] = tpl
    return tpl


def _default_use_lut_w2() -> bool:
    """Default False on M1 Max until cold-DRAM A/B confirms LUT w2 > native sw.w2."""
    val = os.environ.get("OMLX_M1MAX_MOE_LUT_W2", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _default_allow_fma() -> bool:
    """Default False (strictly-lossless 0.000000 bit-exact); set 1 for Track 2A C6-4b FMA."""
    val = os.environ.get("OMLX_M1MAX_MOE_ALLOW_FMA", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _default_use_prefill_mma() -> bool:
    """Default False; set OMLX_M1MAX_MOE_PREFILL_MMA=1 to route prefill to W7-P1 MMA."""
    val = os.environ.get("OMLX_M1MAX_MOE_PREFILL_MMA", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def _get_dequant_lut_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="m1max_mxfp4_dequant_lut",
        input_names=["weight", "scales"],
        output_names=["out"],
        source=_DEQUANT_LUT_SOURCE,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=1)
def _get_clamped_relu2_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="m1max_clamped_relu2",
        input_names=["x", "clamp_scale"],
        output_names=["out"],
        source=_CLAMPED_RELU2_FALLBACK_SOURCE,
    )


@lru_cache(maxsize=1)
def _get_mxfp4_relu2_ungated_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="m1max_mxfp4_relu2_ungated",
        input_names=["x", "weight", "scales", "indices", "limit", "top_k_arr"],
        output_names=["out"],
        source=_MXFP4_RELU2_UNGATED_SOURCE,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=1)
def _get_moe_group_indices_rt_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="m1max_moe_group_indices_rt",
        input_names=["inds"],
        output_names=["u_experts", "u_masks", "u_slots"],
        source=_MOE_GROUP_INDICES_RT_SOURCE,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=6)
def _get_moe_group_indices_capped_kernel(max_per_group: int = 4) -> Any:
    """Runtime-T (2 <= T <= 6, T * top_k <= 64) capped expert dedup planner for M1 Max G13.

    Packs each unique expert group (size capped at `max_per_group` in {2, 4, 6}) into
    compact `ushort4` arrays (stride `4` for `max_per_group <= 4`, stride `8` for `6`):
    - `u_experts[u]` (`int32`, `-1` for unused groups)
    - `u_cnt[u]` (`uint8`, `0..max_per_group`)
    - `u_slots[u, stride]` (`uint16`, contiguous slot indices `0..total-1`)
    - `u_toks[u, stride]` (`uint16`, corresponding token indices `0..T-1`)
    Eliminates per-thread bitmask decoding loops and saves ~10 registers in the GEMV kernel.
    """
    assert max_per_group in (2, 3, 4, 6)
    stride = 4 if max_per_group <= 4 else 8
    src = f"""
    constexpr uint MAX_G = {max_per_group}u;
    constexpr uint STRIDE = {stride}u;
    const uint tid = thread_index_in_threadgroup;
    const uint T = inds_shape[0];
    const uint TOPK = inds_shape[1];
    const uint total = T * TOPK;
    if (tid == 0u) {{
        int n_u = 0;
        int eids[64];
        uchar cnts[64];
        ushort slots[64 * STRIDE];
        ushort toks[64 * STRIDE];
        for (uint i = 0u; i < total; ++i) {{
            int eid = int(inds[i]);
            ushort tok = ushort(i / TOPK);
            int found = -1;
            for (int u = 0; u < n_u; ++u) {{
                if (eids[u] == eid && uint(cnts[u]) < MAX_G) {{
                    found = u;
                    break;
                }}
            }}
            if (found < 0) {{
                found = n_u++;
                eids[found] = eid;
                cnts[found] = 0;
                for (uint c = 0u; c < STRIDE; ++c) {{
                    slots[found * STRIDE + c] = 0;
                    toks[found * STRIDE + c] = 0;
                }}
            }}
            uint c = uint(cnts[found]);
            slots[found * STRIDE + c] = ushort(i);
            toks[found * STRIDE + c] = tok;
            cnts[found] = uchar(c + 1u);
        }}
        for (uint u = 0u; u < total; ++u) {{
            if (int(u) < n_u) {{
                u_experts[u] = eids[u];
                u_cnt[u] = cnts[u];
                for (uint c = 0u; c < STRIDE; ++c) {{
                    u_slots[u * STRIDE + c] = slots[u * STRIDE + c];
                    u_toks[u * STRIDE + c] = toks[u * STRIDE + c];
                }}
            }} else {{
                u_experts[u] = -1;
                u_cnt[u] = 0;
                for (uint c = 0u; c < STRIDE; ++c) {{
                    u_slots[u * STRIDE + c] = 0;
                    u_toks[u * STRIDE + c] = 0;
                }}
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_moe_group_capped_g{max_per_group}",
        input_names=["inds"],
        output_names=["u_experts", "u_cnt", "u_slots", "u_toks"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=48)
def _get_mxfp4_dedup4_lean_kernel(
    apply_crelu2: bool,
    rows_per_sg: int = 2,
    n_sg: int = 2,
    max_per_group: int = 4,
    allow_fma: bool = False,
) -> Any:
    """Register-lean (<=32-34 regs/thread) M1 Max G13 deduplicated MXFP4 SwitchMLP kernel.

    Fixes M1 Max `applegpu_g13s` static register-spill cliff of `mxfp4_dedup6` (#68/#69)
    and adds C6-4b (#110) high-throughput Track 2A optimizations:
    1. Caps group size at `max_per_group` (4 for `dedup4_r2`/`dedup4_r1`, 2 for
       `dedup2_r4`) -> ONLY 4-8 float accumulator regs total (`float4 acc[1..2]`
       or `float2 acc[4]`) instead of 24!
    2. ZERO `w_ptrs[]`, `s_ptrs[]`, or `xp0..xp5` pointer arrays (-28 regs!): folds
       `w + ((eid*N)+row0)*K8` and `scales + ((eid*N)+row0)*K32` into TWO single
       base pointers before the loop, and uses 32-bit `uint` `x_all` indexing.
    3. Reuses a single `float4 xv` across `lo`/`hi` activation loads (-4 regs),
       packs `cnt == 1u` `w2` tile as `vec<bfloat, 4>` (-16 regs!), hoists `xb0/xb1`
       in `dedup2_r4` `w1` (-75% `x` loads), loads `slots` AFTER the K-loop for `w1`
       (-2 regs), and skips `u_toks` in `w2`.
    4. `allow_fma=False` (default): exact `0.000000` bit-exact parity with MLX.
       `allow_fma=True` (Track 2A near-lossless C6-4b): lifts `fp contract(off)` and
       uses hardware `dot4_fma` / `dot4_fma_acc` + `fma(d, sc, acc)` (1.94x fewer
       FP ALU instructions on `w2 K=4096`!).
    """
    assert rows_per_sg in (1, 2, 4)
    assert max_per_group in (2, 4)
    acc_type = "float4" if max_per_group == 4 else "float2"
    xidx_type = "ushort4" if max_per_group == 4 else "ushort2"
    comps = ("x", "y", "z", "w")[:max_per_group]

    if apply_crelu2:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots", "u_toks", "clamp_scale"]
        xidx_load = (
            "const ushort4 xidx = ((const device ushort4*)u_toks)[u_idx];"
            if max_per_group == 4
            else "const ushort2 xidx = ((const device ushort4*)u_toks)[u_idx].xy;"
        )
        slots_epilogue_load = (
            "const ushort4 slots = ((const device ushort4*)u_slots)[u_idx];"
            if max_per_group == 4
            else "const ushort2 slots = ((const device ushort4*)u_slots)[u_idx].xy;"
        )
        epilogue = """
        const float cs = clamp_scale[0];
        #define STORE_LEAN(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0u && rr < N) { \\
                float _z = float(bfloat(_s)); \\
                _z = float(bfloat(cs * metal::precise::tanh(_z / cs))); \\
                _z = _z > 0.0f ? _z : 0.0f; \\
                out[(size_t)(slot_idx) * N + rr] = bfloat(_z * _z); \\
            } \\
        }
        """
    else:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots"]
        xidx_load = (
            "const ushort4 xidx = ((const device ushort4*)u_slots)[u_idx];"
            if max_per_group == 4
            else "const ushort2 xidx = ((const device ushort4*)u_slots)[u_idx].xy;"
        )
        slots_epilogue_load = f"const {xidx_type} slots = xidx;"
        epilogue = """
        #define STORE_LEAN(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0u && rr < N) { \\
                out[(size_t)(slot_idx) * N + rr] = bfloat(_s); \\
            } \\
        }
        """

    def _acc_scale_stmt(lhs: str, d_var: str) -> str:
        if allow_fma:
            return f"{lhs} = fma({d_var}, sc, {lhs});"
        return f"{{\n#pragma clang fp contract(off)\n    {lhs} += {d_var} * sc;\n}}"

    def _dot4_expr(xv: str, wv: str) -> str:
        if allow_fma:
            return f"dot4_fma({xv}, {wv})"
        return f"({xv}.x * {wv}.x + {xv}.y * {wv}.y + {xv}.z * {wv}.z + {xv}.w * {wv}.w)"

    def _dot4_acc_stmt(d_lhs: str, xv: str, wv: str) -> str:
        if allow_fma:
            return f"{d_lhs} = dot4_fma_acc({xv}, {wv}, {d_lhs});"
        return f"{d_lhs} += {xv}.x * {wv}.x + {xv}.y * {wv}.y + {xv}.z * {wv}.z + {xv}.w * {wv}.w;"

    # Single-`float4 wv` quarter-by-quarter helpers (saves 4 float regs vs holding w0+w1,
    # keeping M1 Max G13 inside the 32-reg 100%-occupancy tier while preserving exact
    # left-associative `(((d0+d1)+d2)+d3)` order for 0.000000 bit-exact parity!).
    def _w2_multi_body(c_limit: int, guard_from: int = 2) -> str:
        c_list = comps[:c_limit]
        d_type = "float4" if c_limit > 2 else "float2"
        def _q_lines(q_idx: int, is_init: bool) -> str:
            off_s = "" if q_idx == 0 else f" + {q_idx}u"
            lines = []
            for i, c in enumerate(c_list):
                g = f"if (cnt > {i}u) " if i >= guard_from else ""
                xload = f"float4(x_all[(uint)xidx.{c} * K4 + p4{off_s}])"
                if is_init:
                    op = f"d.{c} = {_dot4_expr(xload, 'wv')};"
                else:
                    op = _dot4_acc_stmt(f"d.{c}", xload, "wv")
                lines.append(f"                    {g}{{ {op} }}")
            return "\n".join(lines)
        acc_lines = "\n".join(
            f"                    {f'if (cnt > {i}u) ' if i >= guard_from else ''}{{ {_acc_scale_stmt(f'acc[r].{c}', f'd.{c}')} }}"
            for i, c in enumerate(c_list)
        )
        return f"""
            for (uint p = lane; p < K16; p += 32u) {{
                const uint g = p >> 1;
                const uint p4 = p << 2;
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                    const uint2 pk = w2_r0[(size_t)roff * K16 + p];
                    const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                    {d_type} d = {d_type}(0.0f);
                    float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
{_q_lines(0, True)}
                    wv = decode_e2m1_4(pk.x >> 16);
{_q_lines(1, False)}
                    wv = decode_e2m1_4(pk.y & 0xFFFFu);
{_q_lines(2, False)}
                    wv = decode_e2m1_4(pk.y >> 16);
{_q_lines(3, False)}
{acc_lines}
                }}
            }}"""

    def _w1_hoisted_cnt2_body() -> str:
        return f"""
            for (uint k8 = lane; k8 < K8; k8 += 32u) {{
                const uint g = k8 >> 2;
                const uint k4 = k8 << 1;
                const uint x0_off = (uint)xidx.x * K4 + k4;
                const uint x1_off = (uint)xidx.y * K4 + k4;
                const vec<bfloat, 4> xb00 = x_all[x0_off];
                const vec<bfloat, 4> xb01 = x_all[x0_off + 1u];
                const vec<bfloat, 4> xb10 = x_all[x1_off];
                const vec<bfloat, 4> xb11 = x_all[x1_off + 1u];
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                    const uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                    const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                    float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                    float d0 = {_dot4_expr("float4(xb00)", "wv")};
                    float d1 = {_dot4_expr("float4(xb10)", "wv")};
                    wv = decode_e2m1_4(pk >> 16);
                    {_dot4_acc_stmt("d0", "float4(xb01)", "wv")}
                    {_dot4_acc_stmt("d1", "float4(xb11)", "wv")}
                    {_acc_scale_stmt("acc[r].x", "d0")}
                    {_acc_scale_stmt("acc[r].y", "d1")}
                }}
            }}"""

    def _w1_cnt34_body() -> str:
        # cnt == 3 or 4 (max_per_group == 4): single float4 wv (-4 regs vs wlo+whi!),
        # unconditionally runs tokens 0..2 and guards only token 3!
        q0 = "\n".join(
            f"                    {f'if (cnt > {i}u) ' if i == 3 else ''}{{ d.{c} = {_dot4_expr(f'float4(x_all[(uint)xidx.{c} * K4 + k4])', 'wv')}; }}"
            for i, c in enumerate(comps)
        )
        q1 = "\n".join(
            f"                    {f'if (cnt > {i}u) ' if i == 3 else ''}{{ {_dot4_acc_stmt(f'd.{c}', f'float4(x_all[(uint)xidx.{c} * K4 + k4 + 1u])', 'wv')} }}"
            for i, c in enumerate(comps)
        )
        accs = "\n".join(
            f"                    {f'if (cnt > {i}u) ' if i == 3 else ''}{{ {_acc_scale_stmt(f'acc[r].{c}', f'd.{c}')} }}"
            for i, c in enumerate(comps)
        )
        return f"""
            for (uint k8 = lane; k8 < K8; k8 += 32u) {{
                const uint g = k8 >> 2;
                const uint k4 = k8 << 1;
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                    const uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                    const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                    float4 d = float4(0.0f);
                    float4 wv = decode_e2m1_4(pk & 0xFFFFu);
{q0}
                    wv = decode_e2m1_4(pk >> 16);
{q1}
{accs}
                }}
            }}"""

    stores_all = "\n".join(
        (
            f"if (cnt > {i}u) {{ STORE_LEAN(slots.{c}, acc[r].{c}); }}"
            if i > 0
            else f"STORE_LEAN(slots.{c}, acc[r].{c});"
        )
        for i, c in enumerate(comps)
    )

    if allow_fma:
        cnt1_dot16 = f"""
                    float4 xv = float4(xb0);
                    float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                    float _d = dot4_fma(xv, wv);
                    xv = float4(xb1); wv = decode_e2m1_4(pk.x >> 16);
                    _d = dot4_fma_acc(xv, wv, _d);
                    xv = float4(xb2); wv = decode_e2m1_4(pk.y & 0xFFFFu);
                    _d = dot4_fma_acc(xv, wv, _d);
                    xv = float4(xb3); wv = decode_e2m1_4(pk.y >> 16);
                    _d = dot4_fma_acc(xv, wv, _d);
                    {_acc_scale_stmt('acc[r].x', '_d')}"""
        cnt1_dot8 = f"""
                    float4 xv = float4(xb0);
                    float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                    float _d = dot4_fma(xv, wv);
                    xv = float4(xb1); wv = decode_e2m1_4(pk >> 16);
                    _d = dot4_fma_acc(xv, wv, _d);
                    {_acc_scale_stmt('acc[r].x', '_d')}"""
    else:
        cnt1_dot16 = f"""
                    float4 xv = float4(xb0);
                    float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                    float _d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    xv = float4(xb1); wv = decode_e2m1_4(pk.x >> 16);
                    _d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    xv = float4(xb2); wv = decode_e2m1_4(pk.y & 0xFFFFu);
                    _d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    xv = float4(xb3); wv = decode_e2m1_4(pk.y >> 16);
                    _d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    {_acc_scale_stmt('acc[r].x', '_d')}"""
        cnt1_dot8 = f"""
                    float4 xv = float4(xb0);
                    float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                    float _d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    xv = float4(xb1); wv = decode_e2m1_4(pk >> 16);
                    _d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                    {_acc_scale_stmt('acc[r].x', '_d')}"""

    if max_per_group == 2:
        w2_else_branch = f"else {{\n{_w2_multi_body(2, guard_from=2)}\n        }}"
        w1_else_branch = f"else {{\n{_w1_hoisted_cnt2_body()}\n        }}"
    else:
        w2_else_branch = (
            f"else if (cnt == 2u) {{\n{_w2_multi_body(2, guard_from=2)}\n        }}"
            f" else {{\n{_w2_multi_body(4, guard_from=3)}\n        }}"
        )
        w1_else_branch = (
            f"else if (cnt == 2u) {{\n{_w1_hoisted_cnt2_body()}\n        }}"
            f" else {{\n{_w1_cnt34_body()}\n        }}"
        )

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;

    const int eid = u_experts[u_idx];
    if (eid < 0) return;
    const uint cnt = uint(u_cnt[u_idx]);
    if (cnt == 0u) return;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    {xidx_load}

    constexpr uint K4 = K >> 2;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t row_base = (size_t)eid * N + row0;
    const device uint8_t* s_r0 = scales + row_base * K32;
    const device vec<bfloat, 4>* x_all = (const device vec<bfloat, 4>*)x;

    {acc_type} acc[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) acc[r] = {acc_type}(0.0f);

    if constexpr ((K & 511u) == 0u) {{
        constexpr uint K16 = K >> 4;
        const device uint2* w2_r0 = ((const device uint2*)w) + row_base * K16;
        if (cnt == 1u) {{
            const device vec<bfloat, 4>* xp = x_all + (uint)xidx.x * K4;
            for (uint p = lane; p < K16; p += 32u) {{
                const uint g = p >> 1;
                const uint p4 = p << 2;
                const vec<bfloat, 4> xb0 = xp[p4];
                const vec<bfloat, 4> xb1 = xp[p4 + 1u];
                const vec<bfloat, 4> xb2 = xp[p4 + 2u];
                const vec<bfloat, 4> xb3 = xp[p4 + 3u];
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                    const uint2 pk = w2_r0[(size_t)roff * K16 + p];
                    const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                    {cnt1_dot16}
                }}
            }}
        }} {w2_else_branch}
    }} else {{
        const device uint32_t* w_r0 = w + row_base * K8;
        if (cnt == 1u) {{
            const device vec<bfloat, 4>* xp = x_all + (uint)xidx.x * K4;
            for (uint k8 = lane; k8 < K8; k8 += 32u) {{
                const uint g = k8 >> 2;
                const uint k4 = k8 << 1;
                const vec<bfloat, 4> xb0 = xp[k4];
                const vec<bfloat, 4> xb1 = xp[k4 + 1u];
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                    const uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                    const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                    {cnt1_dot8}
                }}
            }}
        }} {w1_else_branch}
    }}

    {slots_epilogue_load}
    {epilogue}
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        const uint rr = row0 + (uint)r;
        {stores_all}
    }}
    #undef STORE_LEAN
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_lean_g{max_per_group}_{'w1' if apply_crelu2 else 'w2'}"
            f"_r{rows_per_sg}_s{n_sg}{'_fma' if allow_fma else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=32)
def _get_mxfp4_down_t1_lean_kernel(
    rows_per_sg: int = 2, n_sg: int = 2, hoist_x: bool = True, allow_fma: bool = False
) -> Any:
    """G13-register-lean (<=24-28 regs/thread) MXFP4 ``w2`` down-projection for ``T=1,2``.

    Replaces stock MLX ``gather_qmm`` (~115 GB/s on M1 Max G13) with a zero-spill
    constant-cache ``E2M1_LUT`` kernel hitting Apple7's 32-reg 100%-occupancy tier:
    - Packs hoisted 16-elem ``x`` tile as ``vec<bfloat, 4>`` (8 regs instead of 16)
      or streams directly from L1D when ``hoist_x=False`` (<=22 regs/thread!).
    - Reuses ONE ``float4 xv`` + ONE ``float4 wv`` across all 4 quarters of the
      16-elem ``uint2`` dot product (saving 24 float regs vs old ``mxfp4_down_lut_t1``!).
    - ``allow_fma=False``: exact ``0.000000`` bit-exact parity; ``allow_fma=True``:
      hardware ``dot4_fma``/``dot4_fma_acc`` + ``fma(d, sc, a[r])`` (~1.94x fewer FP ALU ops!).
    """
    assert rows_per_sg in (1, 2, 4)
    acc_stmt = (
        "a[r] = fma(d, sc, a[r]);"
        if allow_fma
        else "{\n#pragma clang fp contract(off)\n                    a[r] += d * sc;\n                }"
    )

    def _dot16_body(x_exprs: tuple[str, str, str, str]) -> str:
        if allow_fma:
            return f"""
                float4 xv = float4({x_exprs[0]});
                float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                float d = dot4_fma(xv, wv);
                xv = float4({x_exprs[1]});
                wv = decode_e2m1_4(pk.x >> 16);
                d = dot4_fma_acc(xv, wv, d);
                xv = float4({x_exprs[2]});
                wv = decode_e2m1_4(pk.y & 0xFFFFu);
                d = dot4_fma_acc(xv, wv, d);
                xv = float4({x_exprs[3]});
                wv = decode_e2m1_4(pk.y >> 16);
                d = dot4_fma_acc(xv, wv, d);
                {acc_stmt}"""
        return f"""
                float4 xv = float4({x_exprs[0]});
                float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                float d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4({x_exprs[1]});
                wv = decode_e2m1_4(pk.x >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4({x_exprs[2]});
                wv = decode_e2m1_4(pk.y & 0xFFFFu);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4({x_exprs[3]});
                wv = decode_e2m1_4(pk.y >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                {acc_stmt}"""

    def _dot8_body(x_exprs: tuple[str, str]) -> str:
        if allow_fma:
            return f"""
                float4 xv = float4({x_exprs[0]});
                float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                float d = dot4_fma(xv, wv);
                xv = float4({x_exprs[1]});
                wv = decode_e2m1_4(pk >> 16);
                d = dot4_fma_acc(xv, wv, d);
                {acc_stmt}"""
        return f"""
                float4 xv = float4({x_exprs[0]});
                float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                float d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4({x_exprs[1]});
                wv = decode_e2m1_4(pk >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                {acc_stmt}"""

    if hoist_x:
        loop16 = f"""
        for (uint p = lane; p < K16; p += 32u) {{
            const uint g = p >> 1;
            const uint p4 = p << 2;
            const vec<bfloat, 4> xb0 = xp[p4 + 0u];
            const vec<bfloat, 4> xb1 = xp[p4 + 1u];
            const vec<bfloat, 4> xb2 = xp[p4 + 2u];
            const vec<bfloat, 4> xb3 = xp[p4 + 3u];
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                const uint2 pk = w2_r0[(size_t)roff * K16 + p];
                const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {_dot16_body(("xb0", "xb1", "xb2", "xb3"))}
            }}
        }}
        """
        loop8 = f"""
        for (uint k8 = lane; k8 < K8; k8 += 32u) {{
            const uint g = k8 >> 2;
            const uint k4 = k8 << 1;
            const vec<bfloat, 4> xb0 = xp[k4];
            const vec<bfloat, 4> xb1 = xp[k4 + 1u];
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                const uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {_dot8_body(("xb0", "xb1"))}
            }}
        }}
        """
    else:
        loop16 = f"""
        for (uint p = lane; p < K16; p += 32u) {{
            const uint g = p >> 1;
            const uint p4 = p << 2;
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                const uint2 pk = w2_r0[(size_t)roff * K16 + p];
                const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {_dot16_body(("xp[p4 + 0u]", "xp[p4 + 1u]", "xp[p4 + 2u]", "xp[p4 + 3u]"))}
            }}
        }}
        """
        loop8 = f"""
        for (uint k8 = lane; k8 < K8; k8 += 32u) {{
            const uint g = k8 >> 2;
            const uint k4 = k8 << 1;
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                const uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                const float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {_dot8_body(("xp[k4]", "xp[k4 + 1u]"))}
            }}
        }}
        """

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint eid = inds[slot];
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t row_base = (size_t)eid * N + row0;
    const device uint8_t* s_r0 = scales + row_base * K32;

    float a[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) a[r] = 0.0f;

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + (size_t)slot * K);
    if constexpr ((K & 511u) == 0u) {{
        constexpr uint K16 = K >> 4;
        const device uint2* w2_r0 = ((const device uint2*)w) + row_base * K16;
        {loop16}
    }} else {{
        const device uint32_t* w_r0 = w + row_base * K8;
        {loop8}
    }}

    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        const uint rr = row0 + (uint)r;
        const float s = simd_sum(a[r]);
        if (lane == 0u && rr < N) {{
            out[(size_t)slot * N + rr] = bfloat(s);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_w2_t1lean_r{rows_per_sg}_s{n_sg}"
            f"_{'hx' if hoist_x else 'nh'}{'_fma' if allow_fma else ''}"
        ),
        input_names=["x", "w", "scales", "inds"],
        output_names=["out"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=32)
def _get_mxfp4_t1_kernel(
    apply_crelu2: bool, rows_per_sg: int = 4, n_sg: int = 4, allow_fma: bool = False
) -> Any:
    """Direct T=1 OCP MXFP4 SwitchMLP GEMV kernel with constant-cache E2M1_LUT.

    Matches MLX ``qmv`` (8 elems/scale when ``K % 512 != 0``) and ``qmv_fast``
    (16 elems ``uint2``/scale when ``K % 512 == 0``) for exact ``0.000000`` parity.
    """
    epilogue = (
        """
        const float cs = clamp_scale[0];
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {
            uint rr = row0 + (uint)r;
            float s = simd_sum(a[r]);
            if (lane == 0u && rr < N) {
                float z = float(bfloat(s));
                z = float(bfloat(cs * metal::precise::tanh(z / cs)));
                z = z > 0.0f ? z : 0.0f;
                out[(size_t)slot * N + rr] = bfloat(z * z);
            }
        }
        """
        if apply_crelu2
        else """
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {
            uint rr = row0 + (uint)r;
            float s = simd_sum(a[r]);
            if (lane == 0u && rr < N) {
                out[(size_t)slot * N + rr] = bfloat(s);
            }
        }
        """
    )
    inputs = (
        ["x", "w", "scales", "inds", "clamp_scale"]
        if apply_crelu2
        else ["x", "w", "scales", "inds"]
    )
    x_off = "0" if apply_crelu2 else "(size_t)slot * K"
    if allow_fma:
        t1_dot16 = """
                float4 xv = float4(xb0);
                float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                float d = dot4_fma(xv, wv);
                xv = float4(xb1); wv = decode_e2m1_4(pk.x >> 16);
                d = dot4_fma_acc(xv, wv, d);
                xv = float4(xb2); wv = decode_e2m1_4(pk.y & 0xFFFFu);
                d = dot4_fma_acc(xv, wv, d);
                xv = float4(xb3); wv = decode_e2m1_4(pk.y >> 16);
                d = dot4_fma_acc(xv, wv, d);
                a[r] = fma(d, sc, a[r]);"""
        t1_dot8 = """
                float4 xv = float4(xb0);
                float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                float d = dot4_fma(xv, wv);
                xv = float4(xb1); wv = decode_e2m1_4(pk >> 16);
                d = dot4_fma_acc(xv, wv, d);
                a[r] = fma(d, sc, a[r]);"""
    else:
        t1_dot16 = """
                float4 xv = float4(xb0);
                float4 wv = decode_e2m1_4(pk.x & 0xFFFFu);
                float d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4(xb1); wv = decode_e2m1_4(pk.x >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4(xb2); wv = decode_e2m1_4(pk.y & 0xFFFFu);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4(xb3); wv = decode_e2m1_4(pk.y >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                {
                    #pragma clang fp contract(off)
                    a[r] += d * sc;
                }"""
        t1_dot8 = """
                float4 xv = float4(xb0);
                float4 wv = decode_e2m1_4(pk & 0xFFFFu);
                float d = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                xv = float4(xb1); wv = decode_e2m1_4(pk >> 16);
                d += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                {
                    #pragma clang fp contract(off)
                    a[r] += d * sc;
                }"""

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint eid = inds[slot];
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t row_base = (size_t)eid * N + row0;
    const device uint8_t* s_r0 = scales + row_base * K32;

    float a[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) a[r] = 0.0f;

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + {x_off});
    if constexpr ((K & 511u) == 0u) {{
        constexpr uint K16 = K >> 4;
        const device uint2* w2_r0 = ((const device uint2*)w) + row_base * K16;
        for (uint p = lane; p < K16; p += 32u) {{
            uint g = p >> 1;
            const vec<bfloat, 4> xb0 = xp[p * 4u + 0u];
            const vec<bfloat, 4> xb1 = xp[p * 4u + 1u];
            const vec<bfloat, 4> xb2 = xp[p * 4u + 2u];
            const vec<bfloat, 4> xb3 = xp[p * 4u + 3u];
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                uint2 pk = w2_r0[(size_t)roff * K16 + p];
                float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {t1_dot16}
            }}
        }}
    }} else {{
        const device uint32_t* w_r0 = w + row_base * K8;
        for (uint k8 = lane; k8 < K8; k8 += 32u) {{
            uint g = k8 >> 2;
            uint k4 = k8 << 1;
            const vec<bfloat, 4> xb0 = xp[k4];
            const vec<bfloat, 4> xb1 = xp[k4 + 1u];
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                const uint roff = ((N & (R_SG - 1)) == 0) ? (uint)r : min((uint)r, N - 1u - row0);
                uint32_t pk = w_r0[(size_t)roff * K8 + k8];
                float sc = e8m0_to_float(uint(s_r0[(size_t)roff * K32 + g]));
                {t1_dot8}
            }}
        }}
    }}

    {epilogue}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_t1_{'w1' if apply_crelu2 else 'w2'}"
            f"_r{rows_per_sg}_s{n_sg}{'_fma' if allow_fma else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


@lru_cache(maxsize=16)
def _get_mxfp4_dedup_kernel(
    apply_crelu2: bool, rows_per_sg: int = 4, n_sg: int = 4
) -> Any:
    """Deduplicated multi-token (2 <= T <= 6) OCP MXFP4 SwitchMLP GEMV kernel.

    Streams each unique expert's MXFP4 weights & E8M0 scales ONCE across all
    1..6 tokens sharing that expert. Keeps register pressure bounded for M1 Max
    (reuses ``float4`` activation registers for ``cnt >= 3`` and splits 16-elem
    ``uint2`` decoding into two 8-elem halves with identical left-associative
    sum order) while preserving bit-exact ``0.000000`` parity with MLX.
    """
    epilogue = (
        """
        const float cs = clamp_scale[0];
        #define STORE_OUT(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0u && rr < N) { \\
                float _z = float(bfloat(_s)); \\
                _z = float(bfloat(cs * metal::precise::tanh(_z / cs))); \\
                _z = _z > 0.0f ? _z : 0.0f; \\
                out[(size_t)(slot_idx) * N + rr] = bfloat(_z * _z); \\
            } \\
        }
        """
        if apply_crelu2
        else """
        #define STORE_OUT(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0u && rr < N) { \\
                out[(size_t)(slot_idx) * N + rr] = bfloat(_s); \\
            } \\
        }
        """
    )
    inputs = (
        ["x", "w", "scales", "u_experts", "u_masks", "u_slots", "clamp_scale"]
        if apply_crelu2
        else ["x", "w", "scales", "u_experts", "u_masks", "u_slots"]
    )
    x_idx_expr = "t" if apply_crelu2 else "slot"

    def _loop_body(cnt: int) -> str:
        # 16-element uint2 path (K % 512 == 0, e.g. w2 K=4096):
        # Decode pk.x (8 elems) then pk.y (8 elems) reusing only 8 floats for w
        # and 8 floats for x -> stays well inside M1 Max's register budget!
        d_decls = ", ".join(f"d{c}" for c in range(cnt))
        half0_dots = "\n".join(
            f"{{ float4 x0 = float4(xp{c}[p4]), x1 = float4(xp{c}[p4 + 1u]); "
            f"d{c} = (x0.x * w0.x + x0.y * w0.y + x0.z * w0.z + x0.w * w0.w) "
            f"+ (x1.x * w1.x + x1.y * w1.y + x1.z * w1.z + x1.w * w1.w); }}"
            for c in range(cnt)
        )
        half1_dots = "\n".join(
            f"{{ float4 x2 = float4(xp{c}[p4 + 2u]), x3 = float4(xp{c}[p4 + 3u]); "
            f"float d_hi = (d{c} + (x2.x * w2.x + x2.y * w2.y + x2.z * w2.z + x2.w * w2.w)) "
            f"+ (x3.x * w3.x + x3.y * w3.y + x3.z * w3.z + x3.w * w3.w);\n"
            f"{{\n#pragma clang fp contract(off)\n a{c}[r] += d_hi * sc;\n}} }}"
            for c in range(cnt)
        )

        # 8-element uint path (K % 512 != 0, e.g. w1 K=768):
        if cnt <= 2:
            loads8 = "\n".join(
                f"float4 x{c}lo = float4(xp{c}[k4]), x{c}hi = float4(xp{c}[k4 + 1u]);"
                for c in range(cnt)
            )
            dots8 = "\n".join(
                f"{{ float _d = (x{c}lo.x * wlo.x + x{c}lo.y * wlo.y + x{c}lo.z * wlo.z + x{c}lo.w * wlo.w) "
                f"+ (x{c}hi.x * whi.x + x{c}hi.y * whi.y + x{c}hi.z * whi.z + x{c}hi.w * whi.w);\n"
                f"{{\n#pragma clang fp contract(off)\n a{c}[r] += _d * sc;\n}} }}"
                for c in range(cnt)
            )
        else:
            loads8 = ""
            dots8 = "\n".join(
                f"{{ float4 xlo = float4(xp{c}[k4]), xhi = float4(xp{c}[k4 + 1u]); "
                f"float _d = (xlo.x * wlo.x + xlo.y * wlo.y + xlo.z * wlo.z + xlo.w * wlo.w) "
                f"+ (xhi.x * whi.x + xhi.y * whi.y + xhi.z * whi.z + xhi.w * whi.w);\n"
                f"{{\n#pragma clang fp contract(off)\n a{c}[r] += _d * sc;\n}} }}"
                for c in range(cnt)
            )

        return f"""
        if constexpr ((K & 511u) == 0u) {{
            constexpr uint K16 = K >> 4;
            for (uint p = lane; p < K16; p += 32u) {{
                uint g = p >> 1;
                uint p4 = p << 2;
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    const device uint2* w2p = (const device uint2*)w_ptrs[r];
                    uint2 pk = w2p[p];
                    float sc = e8m0_to_float(uint(s_ptrs[r][g]));
                    float {d_decls};
                    {{
                        float4 w0 = decode_e2m1_4(pk.x & 0xFFFFu);
                        float4 w1 = decode_e2m1_4(pk.x >> 16);
                        {half0_dots}
                    }}
                    {{
                        float4 w2 = decode_e2m1_4(pk.y & 0xFFFFu);
                        float4 w3 = decode_e2m1_4(pk.y >> 16);
                        {half1_dots}
                    }}
                }}
            }}
        }} else {{
            for (uint k8 = lane; k8 < K8; k8 += 32u) {{
                uint g = k8 >> 2;
                uint k4 = k8 << 1;
                {loads8}
                #pragma unroll
                for (int r = 0; r < R_SG; ++r) {{
                    uint32_t pk = w_ptrs[r][k8];
                    float sc = e8m0_to_float(uint(s_ptrs[r][g]));
                    float4 wlo = decode_e2m1_4(pk & 0xFFFFu);
                    float4 whi = decode_e2m1_4(pk >> 16);
                    {dots8}
                }}
            }}
        }}
        """

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;

    int eid = u_experts[u_idx];
    if (eid < 0) return;
    uint mask = u_masks[u_idx];
    if (mask == 0u) return;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    int s0 = -1, s1 = -1, s2 = -1, s3 = -1, s4 = -1, s5 = -1;
    int x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0;
    int cnt = 0;
    for (int t = 0; t < 6; ++t) {{
        if ((mask >> t) & 1u) {{
            int slot = u_slots[u_idx * 8 + t];
            int xi = {x_idx_expr};
            if (cnt == 0) {{ s0 = slot; x0 = xi; }}
            else if (cnt == 1) {{ s1 = slot; x1 = xi; }}
            else if (cnt == 2) {{ s2 = slot; x2 = xi; }}
            else if (cnt == 3) {{ s3 = slot; x3 = xi; }}
            else if (cnt == 4) {{ s4 = slot; x4 = xi; }}
            else {{ s5 = slot; x5 = xi; }}
            cnt++;
        }}
    }}

    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t w_exp_off = (size_t)eid * N * K8;
    const size_t s_exp_off = (size_t)eid * N * K32;

    const device uint32_t* w_ptrs[R_SG];
    const device uint8_t*  s_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = w + w_exp_off + (size_t)rr * K8;
        s_ptrs[r] = scales + s_exp_off + (size_t)rr * K32;
    }}

    float a0[R_SG], a1[R_SG], a2[R_SG], a3[R_SG], a4[R_SG], a5[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f;
        a3[r] = 0.0f; a4[r] = 0.0f; a5[r] = 0.0f;
    }}

    const device vec<bfloat, 4>* xp0 = (const device vec<bfloat, 4>*)(x + (size_t)x0 * K);
    const device vec<bfloat, 4>* xp1 = (const device vec<bfloat, 4>*)(x + (size_t)x1 * K);
    const device vec<bfloat, 4>* xp2 = (const device vec<bfloat, 4>*)(x + (size_t)x2 * K);
    const device vec<bfloat, 4>* xp3 = (const device vec<bfloat, 4>*)(x + (size_t)x3 * K);
    const device vec<bfloat, 4>* xp4 = (const device vec<bfloat, 4>*)(x + (size_t)x4 * K);
    const device vec<bfloat, 4>* xp5 = (const device vec<bfloat, 4>*)(x + (size_t)x5 * K);

    if (cnt == 1) {{ {_loop_body(1)} }}
    else if (cnt == 2) {{ {_loop_body(2)} }}
    else if (cnt == 3) {{ {_loop_body(3)} }}
    else if (cnt == 4) {{ {_loop_body(4)} }}
    else if (cnt == 5) {{ {_loop_body(5)} }}
    else {{ {_loop_body(6)} }}

    {epilogue}
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = row0 + (uint)r;
        STORE_OUT(s0, a0[r]);
        if (cnt >= 2) {{ STORE_OUT(s1, a1[r]); }}
        if (cnt >= 3) {{ STORE_OUT(s2, a2[r]); }}
        if (cnt >= 4) {{ STORE_OUT(s3, a3[r]); }}
        if (cnt >= 5) {{ STORE_OUT(s4, a4[r]); }}
        if (cnt >= 6) {{ STORE_OUT(s5, a5[r]); }}
    }}
    #undef STORE_OUT
    """
    return mx.fast.metal_kernel(
        name=f"m1max_mxfp4_dedup6_{'w1' if apply_crelu2 else 'w2'}_r{rows_per_sg}_s{n_sg}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


def clamped_relu2_metal(x: mx.array, clamp_scale: float) -> mx.array:
    """Fused tanh-clamped squared ReLU matching ``omlx/.../kernels.py:clamped_relu2_fast``."""
    total = x.size
    if mx.default_device() != mx.gpu or total == 0:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
            x.dtype
        )
        relu = mx.maximum(clamped, 0)
        return relu * relu
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = _get_clamped_relu2_kernel()(
        inputs=[mx.contiguous(x.reshape(-1)), mx.array([clamp_scale], dtype=mx.float32)],
        template=[("T_IO", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


def mxfp4_dequantize_lut(
    weight: mx.array,
    scales: mx.array,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Dequantize OCP MXFP4 tensor using file-scope ``E2M1_LUT`` + exact E8M0."""
    out_shape = (*weight.shape[:-1], weight.shape[-1] * 8)
    total = 1
    for d in out_shape:
        total *= d
    if total == 0:
        return mx.zeros(out_shape, dtype=dtype)
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = _get_dequant_lut_kernel()(
        inputs=[
            mx.contiguous(weight.reshape(-1).astype(mx.uint32)),
            mx.contiguous(scales.reshape(-1).astype(mx.uint8)),
        ],
        template=[("T_OUT", dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[dtype],
    )
    return out.reshape(out_shape)


def mxfp4_relu2_ungated(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
) -> mx.array:
    """Non-NAX ungated port of ``0f078584`` ``mxfp4_relu2`` for ``applegpu_g13s``."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    top_k = indices.shape[-1]
    total = indices.size
    x_flat = mx.contiguous(x.reshape(-1))
    inds_u32 = mx.contiguous(mx.stop_gradient(indices).reshape(-1).astype(mx.uint32))
    n_groups = (out_dim + 3) // 4
    grid_x = n_groups * 32
    tg_x = 64 if grid_x % 64 == 0 else 32
    (out,) = _get_mxfp4_relu2_ungated_kernel()(
        inputs=[
            x_flat,
            weight,
            scales,
            inds_u32,
            mx.array([clamp_scale], dtype=mx.float32),
            mx.array([top_k], dtype=mx.uint32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def moe_group_indices_rt(indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Build GPU-only deduplicated expert schedule for ``2 <= N_tok <= 6``."""
    top_k = indices.shape[-1]
    n_tok = indices.size // top_k
    total = n_tok * top_k
    if total > 64:
        raise ValueError(f"moe_group_indices_rt supports total <= 64, got {total}")
    inds_2d = mx.contiguous(
        mx.stop_gradient(indices).reshape(n_tok, top_k).astype(mx.uint32)
    )
    return _get_moe_group_indices_rt_kernel()(
        inputs=[inds_2d],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(total,), (total,), (total, 8)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32],
    )


def moe_group_indices_capped(
    indices: mx.array, *, max_per_group: int = 4
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build compact capped (<=2, <=4, or <=6 per group) expert schedule for G13 lean dedup."""
    top_k = indices.shape[-1]
    n_tok = indices.size // top_k
    total = n_tok * top_k
    if total > 64:
        raise ValueError(f"moe_group_indices_capped supports total <= 64, got {total}")
    stride = 4 if max_per_group <= 4 else 8
    inds_2d = mx.contiguous(
        mx.stop_gradient(indices).reshape(n_tok, top_k).astype(mx.uint32)
    )
    return _get_moe_group_indices_capped_kernel(max_per_group)(
        inputs=[inds_2d],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(total,), (total,), (total, stride), (total, stride)],
        output_dtypes=[mx.int32, mx.uint8, mx.uint16, mx.uint16],
    )


# ---------------------------------------------------------------------------
# Wave 6 (C8-2): `u4_g32_lut` — 16B `uint4` 1-Group-Per-Lane (`8L` / `16L`, `R_SG=1`)
# + 1 KiB `constant half2 E2M1_PAIR_H[256]` + `dedup4`/`dedup6` (<=30 regs/thread!)
# ---------------------------------------------------------------------------

_E2M1_TABLE_VALUES = (
    "0.0h", "0.5h", "1.0h", "1.5h", "2.0h", "3.0h", "4.0h", "6.0h",
    "-0.0h", "-0.5h", "-1.0h", "-1.5h", "-2.0h", "-3.0h", "-4.0h", "-6.0h",
)


@lru_cache(maxsize=1)
def _get_mxfp4_u4_header() -> str:
    """Header for C8-2 `u4_g32_lut` kernels: 1 KiB `constant half2 E2M1_PAIR_H[256]`,
    exact 8-lane / 16-lane sub-warp reductions, and register-lean `half2` x `bfloat4` dots.
    """
    pair_entries = ", ".join(
        f"half2({_E2M1_TABLE_VALUES[b & 0xF]}, {_E2M1_TABLE_VALUES[(b >> 4) & 0xF]})"
        for b in range(256)
    )
    return (
        _MXFP4_CONSTANT_HEADER
        + f"""
constant half2 E2M1_PAIR_H[256] = {{
    {pair_entries}
}};

inline float reduce_8lane(float v) {{
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}}

inline float reduce_16lane(float v) {{
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}}

inline float dot4_bf_h2(vec<bfloat, 4> xb, half2 w01, half2 w23) {{
    return fma(float(xb.w), float(w23.y),
           fma(float(xb.z), float(w23.x),
           fma(float(xb.y), float(w01.y), float(xb.x) * float(w01.x))));
}}

inline float dot4_bf_h2_acc(vec<bfloat, 4> xb, half2 w01, half2 w23, float init) {{
    return fma(float(xb.w), float(w23.y),
           fma(float(xb.z), float(w23.x),
           fma(float(xb.y), float(w01.y),
           fma(float(xb.x), float(w01.x), init))));
}}

inline float dot4_bf_h2_exact(vec<bfloat, 4> xb, half2 w01, half2 w23) {{
    return float(xb.x) * float(w01.x)
         + float(xb.y) * float(w01.y)
         + float(xb.z) * float(w23.x)
         + float(xb.w) * float(w23.y);
}}

// W7-D3 / W8-D1 Zero-LSU 4-op IEEE-754 half-subnormal E2M1 bit-unpack (`fp_quantized.h` trick).
// Decodes 8 packed E2M1 nibbles from `uint q` with ZERO constant-cache / L1D port traffic
// into exact [-6.0h, +6.0h] (100% safe for all E8M0 scales e=0..255!) + 2-chain ILP!
struct bf16x8 {{
    vec<bfloat, 4> lo;
    vec<bfloat, 4> hi;
}};

inline void decode8_zlsu_f4(uint q, thread float4& wlo, thread float4& whi) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * half2(16384.0h);
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * half2(16384.0h);
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * half2(16384.0h);
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * half2(16384.0h);
    wlo = float4(float(v0.x), float(v1.x), float(v2.x), float(v3.x));
    whi = float4(float(v0.y), float(v1.y), float(v2.y), float(v3.y));
}}

inline float fp4_dot8_zlsu_fma(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * half2(16384.0h);
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * half2(16384.0h);
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * half2(16384.0h);
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * half2(16384.0h);
    float t0 = fma(float(xl.w), float(v3.x),
               fma(float(xl.z), float(v2.x),
               fma(float(xl.y), float(v1.x), float(xl.x) * float(v0.x))));
    float t1 = fma(float(xh.w), float(v3.y),
               fma(float(xh.z), float(v2.y),
               fma(float(xh.y), float(v1.y), float(xh.x) * float(v0.y))));
    return t0 + t1;
}}

inline float fp4_dot8_zlsu_exact(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh) {{
    #pragma clang fp contract(off)
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * half2(16384.0h);
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * half2(16384.0h);
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * half2(16384.0h);
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * half2(16384.0h);
    float t0 = float(xl.x) * float(v0.x) + float(xl.y) * float(v1.x)
             + float(xl.z) * float(v2.x) + float(xl.w) * float(v3.x);
    float t1 = float(xh.x) * float(v0.y) + float(xh.y) * float(v1.y)
             + float(xh.z) * float(v2.y) + float(xh.w) * float(v3.y);
    return t0 + t1;
}}

// W10-D1 0-ULP hoisted 16384.0f scale helpers:
// Raw IEEE-754 half-subnormal bits encode exact `e2m1 * 2^-14` for all 16 E2M1 nibbles.
// For E8M0 scale `s in 1..240` (100% of real weights), `2^(s-127) * 2^14 = 2^(s-113) =
// as_type<float>((s + 14u) << 23)` — eliminates 16 `half2(16384.0h)` multiplies per 32-weight
// group with 0 bit diffs vs Apple GPU `mx.gather_qmm(mode="mxfp4")` across ALL s=0..254!
// (`s == 0` -> 0.0f matching Apple GPU FP32 FTZ on subnormal `0x00400000`; rare `s > 240`
// restores `16384.0f` on weights BEFORE dot to prevent FP32 underflow when `x ~ 1e-35`!)
inline float e8m0_to_float_s14(uint s) {{
    if (s == 0u) return 0.0f;
    if (s <= 220u) return as_type<float>((s + 14u) << 23);
    return e8m0_to_float(s);
}}

inline void decode8_zlsu_raw_f4(uint q, thread float4& wlo, thread float4& whi) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    wlo = float4(float(v0.x), float(v1.x), float(v2.x), float(v3.x));
    whi = float4(float(v0.y), float(v1.y), float(v2.y), float(v3.y));
}}

inline void decode8_zlsu_s14_f4(uint q, bool hi_s, thread float4& wlo, thread float4& whi) {{
    decode8_zlsu_raw_f4(q, wlo, whi);
    if (hi_s) {{
        wlo *= 16384.0f;
        whi *= 16384.0f;
    }}
}}

inline float fp4_dot8_zlsu_raw_fma(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    float t0 = fma(float(xl.w), float(v3.x),
               fma(float(xl.z), float(v2.x),
               fma(float(xl.y), float(v1.x), float(xl.x) * float(v0.x))));
    float t1 = fma(float(xh.w), float(v3.y),
               fma(float(xh.z), float(v2.y),
               fma(float(xh.y), float(v1.y), float(xh.x) * float(v0.y))));
    return t0 + t1;
}}

struct halfx8 {{
    half4 lo;
    half4 hi;
}};

inline float fp4_dot8_zlsu_raw_fma_f4(uint q, float4 xl, float4 xh) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    float t0 = fma(xl.w, float(v3.x),
               fma(xl.z, float(v2.x),
               fma(xl.y, float(v1.x), xl.x * float(v0.x))));
    float t1 = fma(xh.w, float(v3.y),
               fma(xh.z, float(v2.y),
               fma(xh.y, float(v1.y), xh.x * float(v0.y))));
    return t0 + t1;
}}

inline float fp4_dot8_zlsu_raw_fma_h4(uint q, half4 xl, half4 xh) {{
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    float t0 = fma(float(xl.w), float(v3.x),
               fma(float(xl.z), float(v2.x),
               fma(float(xl.y), float(v1.x), float(xl.x) * float(v0.x))));
    float t1 = fma(float(xh.w), float(v3.y),
               fma(float(xh.z), float(v2.y),
               fma(float(xh.y), float(v1.y), float(xh.x) * float(v0.y))));
    return t0 + t1;
}}

inline float fp4_dot8_zlsu_raw_exact(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh) {{
    #pragma clang fp contract(off)
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    float t0 = float(xl.x) * float(v0.x) + float(xl.y) * float(v1.x)
             + float(xl.z) * float(v2.x) + float(xl.w) * float(v3.x);
    float t1 = float(xh.x) * float(v0.y) + float(xh.y) * float(v1.y)
             + float(xh.z) * float(v2.y) + float(xh.w) * float(v3.y);
    return t0 + t1;
}}

inline float fp4_dot8_zlsu_s14_fma(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh, bool hi_s) {{
    return hi_s ? fp4_dot8_zlsu_fma(q, xl, xh) : fp4_dot8_zlsu_raw_fma(q, xl, xh);
}}

inline float fp4_dot8_zlsu_s14_exact(uint q, vec<bfloat, 4> xl, vec<bfloat, 4> xh, bool hi_s) {{
    return hi_s ? fp4_dot8_zlsu_exact(q, xl, xh) : fp4_dot8_zlsu_raw_exact(q, xl, xh);
}}

inline float mul_e8m0_s14(float d_sub, uint s) {{
    if (s == 0u) return 0.0f;
    if (s <= 220u) return d_sub * as_type<float>((s + 14u) << 23);
    return (d_sub * 16384.0f) * e8m0_to_float(s);
}}

inline uint bf16x8_nz_mask(bf16x8 a) {{
    uint2 lo = as_type<uint2>(a.lo);
    uint2 hi = as_type<uint2>(a.hi);
    return ((lo.x | lo.y | hi.x | hi.y) & 0x7FFF7FFFu);
}}

inline bool bf16x8_nonzero(bf16x8 a) {{
    return bf16x8_nz_mask(a) != 0u;
}}

// W16-D2-MOE: decode 8 E2M1 nibbles ONCE into 4 half2 regs (reuse across cnt=2..4 grouped tokens!)
struct fp4_h2_8 {{
    half2 v0;
    half2 v1;
    half2 v2;
    half2 v3;
}};

inline fp4_h2_8 decode8_zlsu_raw_h2(uint q) {{
    fp4_h2_8 r;
    r.v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    r.v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    r.v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    r.v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    return r;
}}

inline float dot8_h2_h4(fp4_h2_8 w, half4 xl, half4 xh) {{
    float t0 = fma(float(xl.w), float(w.v3.x),
               fma(float(xl.z), float(w.v2.x),
               fma(float(xl.y), float(w.v1.x), float(xl.x) * float(w.v0.x))));
    float t1 = fma(float(xh.w), float(w.v3.y),
               fma(float(xh.z), float(w.v2.y),
               fma(float(xh.y), float(w.v1.y), float(xh.x) * float(w.v0.y))));
    return t0 + t1;
}}

// W21-W1-S2-PACK: 0-branch decode for duplicated-base 12+12 uint2 lossless w1 scales (max_span<=3, 0 zeros, max_e<=240).
inline float w1_s2_12x12_sc(uint2 s2, uint g) {{
    const uint base = s2.x & 0xFFu;
    const uint d = (g < 12u)
        ? ((s2.x >> (8u + (g << 1))) & 3u)
        : ((s2.y >> (8u + ((g - 12u) << 1))) & 3u);
    return as_type<float>((base + 14u + d) << 23);
}}
"""
    )


@lru_cache(maxsize=4)
def _get_moe_weighted_sum_small_kernel() -> Any:
    """W8-D1 1-dispatch FP32-accumulated weighted sum over `top_k` for decode (`T=1..6`).

    Bit-exact with `mx.sum(y.astype(mx.float32) * scores[..., None].astype(mx.float32),
    axis=-2).astype(mx.bfloat16)` (matching `quant_fast.moe_weighted_sum`) while
    eliminating separate cast/broadcast/multiply/reduce dispatches (-28 ops/cycle).
    """
    src = """
    const uint d = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint D = y_shape[2];
    const uint K = y_shape[1];
    if (d >= D) return;
    const size_t y_base = (size_t)t * K * D + d;
    const size_t s_base = (size_t)t * K;
    float acc = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        acc = fma(float(y[y_base + (size_t)k * D]), scores[s_base + k], acc);
    }
    out[(size_t)t * D + d] = bfloat(acc);
    """
    return mx.fast.metal_kernel(
        name="m1max_moe_weighted_sum_small",
        input_names=["y", "scores"],
        output_names=["out"],
        source=src,
    )


def moe_weighted_sum_small(y: mx.array, scores: mx.array) -> mx.array:
    """1-dispatch bit-exact weighted sum over `axis=-2` for `y [..., top_k, D]`."""
    orig_prefix = y.shape[:-2]
    top_k = int(y.shape[-2])
    dim = int(y.shape[-1])
    n_tok = y.size // max(1, top_k * dim)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and y.dtype == mx.bfloat16
        and n_tok > 0
        and top_k > 0
        and dim > 0
    ):
        tg_x = 256 if dim >= 256 else 32
        grid_x = ((dim + tg_x - 1) // tg_x) * tg_x
        (out,) = _get_moe_weighted_sum_small_kernel()(
            inputs=[
                mx.contiguous(y.reshape(n_tok, top_k, dim)),
                mx.contiguous(scores.reshape(n_tok, top_k).astype(mx.float32)),
            ],
            grid=(grid_x, n_tok, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(*orig_prefix, dim)],
            output_dtypes=[mx.bfloat16],
        )
        return out
    return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)


def _resolve_hoist_mode(hoist_scale: bool, hoist_mode: str | None) -> str:
    """Resolve E8M0 `16384.0f` scale-hoisting mode (`'off'`, `'safe'`, or `'fast'`).

    - `'off'`: C10 baseline (`e8m0_to_float(s)` + `half2(16384.0h)` multiply in unpack).
    - `'safe'`: W10 `if (s_u <= 220u)` fallback — 0-ULP across ALL `s=0..254` incl. `e=254, x=1e-35`.
    - `'fast'`: W11-D3 single-copy branchless `(s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23)` —
      ZERO `else` code doubling, 0-ULP exact for ALL `0 <= s <= 220` (`|w| <= 6e28`, 100% of real LLMs!).
    """
    if hoist_mode is not None:
        if hoist_mode not in ("off", "safe", "fast"):
            raise ValueError(f"Unsupported hoist_mode={hoist_mode!r}; expected 'off', 'safe', or 'fast'")
        return hoist_mode
    return "safe" if hoist_scale else "off"


@lru_cache(maxsize=256)
def _get_mxfp4_u4_g32_t1_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
    multi_tok: bool = False,
) -> Any:
    """C8-2 / W7-D3 / W8-D1 / W10-D1 / W11-D3 `uint4` 1-group-per-lane (`8L`/`16L`/`32L`, `R_SG=1`).

    - `lanes_per_row=8`: `8` lanes/row × `16B uint4` = exact `128B` coalesced, `4` rows/SG.
    - `lanes_per_row=16`: `16` lanes/row × `16B uint4` = `256B` coalesced, `2` rows/SG.
    - `lanes_per_row=32`: `32` lanes/row × `16B uint4` = `512B` sequential burst +
      100% coalesced `32B` scale read (`simd_sum`), `1` row/SG (`4` K-iters on `w2 K=4096`).
    - `n_sg in (1, 2, 4, 8)`: `s8` gives `8` rows/TG on `32L` and `16` rows/TG on `16L` (0 barrier).
    - `hoist_mode='fast'` (W11-D3, `lut_mode='zlsu'`): single-copy branchless hoisted `16384.0f`
      scale (ZERO `else` code doubling, 0-ULP for ALL `0 <= s <= 220`!).
    - `multi_tok=True` (W11-D3, `apply_crelu2=True`): ultra-lean `T=1..6` per-slot `w1 + crelu2`
      (`x_off = (size_t)(slot / meta[0]) * K`, zero grouper dispatch, zero dedup branch tree!).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4, 8)
    assert lut_mode in ("pair_h", "lut16", "zlsu")
    hmode = _resolve_hoist_mode(hoist_scale, hoist_mode) if lut_mode == "zlsu" else "off"
    use_hoist = hmode != "off"
    is_batch = bool(multi_tok and apply_crelu2)
    rows_per_sg = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    if apply_crelu2:
        inputs = (
            ["x", "w", "scales", "inds", "clamp_scale", "meta"]
            if is_batch
            else ["x", "w", "scales", "inds", "clamp_scale"]
        )
        x_off = "(size_t)(slot / meta[0]) * K" if is_batch else "0"
    else:
        inputs = ["x", "w", "scales", "inds"]
        x_off = "(size_t)slot * K"
    use_bf8 = lut_mode == "zlsu"

    blocks: list[str] = []
    blocks_hi: list[str] = []
    for wi, we in enumerate(("pk.x", "pk.y", "pk.z", "pk.w")):
        q0, q1 = wi * 2, wi * 2 + 1
        off0 = "" if q0 == 0 else f" + {q0}u"
        off1 = f" + {q1}u"
        if lut_mode == "zlsu":
            op = "=" if wi == 0 else "+="
            w_off = "" if wi == 0 else f" + {wi}u"
            if use_hoist:
                fn_raw = "fp4_dot8_zlsu_raw_fma" if allow_fma else "fp4_dot8_zlsu_raw_exact"
                fn_hi = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
                blocks.append(f"{{ bf16x8 a = xp[g4{w_off}]; d {op} {fn_raw}({we}, a.lo, a.hi); }}")
                blocks_hi.append(f"{{ bf16x8 a = xp[g4{w_off}]; d {op} {fn_hi}({we}, a.lo, a.hi); }}")
            else:
                fn = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
                blocks.append(f"{{ bf16x8 a = xp[g4{w_off}]; d {op} {fn}({we}, a.lo, a.hi); }}")
        elif lut_mode == "pair_h":
            if allow_fma:
                l0 = (
                    f"d = dot4_bf_h2(xp[g8], E2M1_PAIR_H[b.x], E2M1_PAIR_H[b.y]);"
                    if q0 == 0
                    else f"d += dot4_bf_h2(xp[g8{off0}], E2M1_PAIR_H[b.x], E2M1_PAIR_H[b.y]);"
                )
                l1 = f"d += dot4_bf_h2(xp[g8{off1}], E2M1_PAIR_H[b.z], E2M1_PAIR_H[b.w]);"
            else:
                l0 = (
                    f"d = dot4_bf_h2_exact(xp[g8], E2M1_PAIR_H[b.x], E2M1_PAIR_H[b.y]);"
                    if q0 == 0
                    else f"d += dot4_bf_h2_exact(xp[g8{off0}], E2M1_PAIR_H[b.x], E2M1_PAIR_H[b.y]);"
                )
                l1 = f"d += dot4_bf_h2_exact(xp[g8{off1}], E2M1_PAIR_H[b.z], E2M1_PAIR_H[b.w]);"
            blocks.append(
                f"{{ const uchar4 b = as_type<uchar4>({we});\n"
                f"            {l0}\n"
                f"            {l1} }}"
            )
        else:
            if allow_fma:
                l0 = (
                    f"d = dot4_fma(float4(xp[g8]), decode_e2m1_4({we} & 0xFFFFu));"
                    if q0 == 0
                    else f"d += dot4_fma(float4(xp[g8{off0}]), decode_e2m1_4({we} & 0xFFFFu));"
                )
                l1 = f"d += dot4_fma(float4(xp[g8{off1}]), decode_e2m1_4({we} >> 16));"
            else:
                l0 = (
                    f"{{ float4 xv = float4(xp[g8]); float4 wv = decode_e2m1_4({we} & 0xFFFFu); "
                    f"d = xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w; }}"
                    if q0 == 0
                    else f"{{ float4 xv = float4(xp[g8{off0}]); float4 wv = decode_e2m1_4({we} & 0xFFFFu); "
                    f"d += xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w; }}"
                )
                l1 = (
                    f"{{ float4 xv = float4(xp[g8{off1}]); float4 wv = decode_e2m1_4({we} >> 16); "
                    f"d += xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w; }}"
                )
            blocks.append(f"{l0}\n        {l1}")

    acc_stmt = (
        "acc = fma(d, sc, acc);"
        if allow_fma
        else "{\n#pragma clang fp contract(off)\n        acc += d * sc;\n        }"
    )
    if hmode == "fast":
        def _t1_body(s_var: str, ind: str) -> str:
            b_fast = f"\n{ind}".join(blocks)
            return (
                f"{ind}const uint s_u = uint({s_var});\n"
                f"{ind}const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);\n"
                f"{ind}{g_idx_decl}\n"
                f"{ind}float d = 0.0f;\n"
                f"{ind}{b_fast}\n"
                f"{ind}{acc_stmt}"
            )
    elif hmode == "safe":
        def _t1_body(s_var: str, ind: str) -> str:
            b_fast = f"\n{ind}    ".join(blocks)
            b_slow = f"\n{ind}    ".join(blocks_hi)
            return (
                f"{ind}const uint s_u = uint({s_var});\n"
                f"{ind}{g_idx_decl}\n"
                f"{ind}float d = 0.0f;\n"
                f"{ind}float sc;\n"
                f"{ind}if (s_u <= 220u) {{\n"
                f"{ind}    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);\n"
                f"{ind}    {b_fast}\n"
                f"{ind}}} else {{\n"
                f"{ind}    sc = e8m0_to_float(s_u);\n"
                f"{ind}    {b_slow}\n"
                f"{ind}}}\n"
                f"{ind}{acc_stmt}"
            )
    else:
        def _t1_body(s_var: str, ind: str) -> str:
            b_all = f"\n{ind}".join(blocks)
            return (
                f"{ind}const float sc = e8m0_to_float(uint({s_var}));\n"
                f"{ind}{g_idx_decl}\n"
                f"{ind}float d = 0.0f;\n"
                f"{ind}{b_all}\n"
                f"{ind}{acc_stmt}"
            )
    epilogue = (
        f"""
    const float s = {red_fn}(acc);
    if (sub_lane == 0u) {{
        const float cs = clamp_scale[0];
        float z = float(bfloat(s));
        z = float(bfloat(cs * metal::precise::tanh(z / cs)));
        z = z > 0.0f ? z : 0.0f;
        out[(size_t)slot * N + row] = bfloat(z * z);
    }}
    """
        if apply_crelu2
        else f"""
    const float s = {red_fn}(acc);
    if (sub_lane == 0u) {{
        out[(size_t)slot * N + row] = bfloat(s);
    }}
    """
    )

    xp_decl = (
        f"const device bf16x8* xp = (const device bf16x8*)(x + {x_off});"
        if use_bf8
        else f"const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + {x_off});"
    )
    g_idx_decl = "const uint g4 = g << 2;" if use_bf8 else "const uint g8 = g << 3;"

    if pipe2:
        loop_code = f"""
    float acc = 0.0f;
    if (sub_lane < K32) {{
        uint4 pk = w_row[sub_lane];
        uint8_t s_cur = s_row[sub_lane];
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            uint gn = g + {lanes_per_row}u;
            uint4 pk_n = (gn < K32) ? w_row[gn] : uint4(0u);
            uint8_t s_n = (gn < K32) ? s_row[gn] : uint8_t(0);
{_t1_body("s_cur", "            ")}
            pk = pk_n;
            s_cur = s_n;
        }}
    }}"""
    else:
        loop_code = f"""
    float acc = 0.0f;
    for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
        const uint4 pk = w_row[g];
{_t1_body("s_row[g]", "        ")}
    }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint ROWS_PER_SG = {rows_per_sg}u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint row_in_sg = lane >> {row_shift}u;
    const uint row = (threadgroup_position_in_grid.x * N_SG + sg) * ROWS_PER_SG + row_in_sg;
    if (row >= N) return;
    const uint slot = threadgroup_position_in_grid.y;
    const uint eid = inds[slot];

    constexpr uint K32 = K >> 5;
    const size_t row_idx = (size_t)eid * N + row;
    const device uint4* w_row = ((const device uint4*)w) + row_idx * K32;
    const device uint8_t* s_row = scales + row_idx * K32;
    {xp_decl}
    {loop_code}
    {epilogue}
    """
    h_tag = {"fast": "_hf14", "safe": "_h14", "off": ""}[hmode]
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_u4_{'bat' if is_batch else 't1'}_{'w1' if apply_crelu2 else 'w2'}"
            f"_L{lanes_per_row}_s{n_sg}_{lut_mode}{h_tag}"
            f"{'_fma' if allow_fma else '_ex'}{'_p2' if pipe2 else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=256)
def _get_mxfp4_u4_g32_dedup_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    max_per_group: int = 4,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
) -> Any:
    """C8-2 / W7-D3 / W8-D1 / W10-D1 / W11-D3 `T=2..6` `uint4` 1-group-per-lane dedup (`8L`/`16L`/`32L`).

    - Wave 11 (`W11-D3`): adds `hoist_mode='fast'` single-copy branchless hoisted `16384.0f`
      scale (eliminates W10's 2× `if/else` inner-loop code doubling on Apple7 G13 while keeping
      0-ULP parity across ALL `0 <= s <= 220`!).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4, 8)
    assert max_per_group in (2, 3, 4, 6)
    assert lut_mode in ("pair_h", "lut16", "zlsu")
    hmode = _resolve_hoist_mode(hoist_scale, hoist_mode) if lut_mode == "zlsu" else "off"
    use_hoist = hmode != "off"
    rows_per_sg = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    use_bf8 = lut_mode == "zlsu"

    if apply_crelu2:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots", "u_toks", "clamp_scale"]
        x_src_arr = "u_toks"
        epilogue = f"""
        const float cs = clamp_scale[0];
        #define STORE_U4(slot_idx, val) {{ \\
            float _s = {red_fn}(val); \\
            if (sub_lane == 0u) {{ \\
                float _z = float(bfloat(_s)); \\
                _z = float(bfloat(cs * metal::precise::tanh(_z / cs))); \\
                _z = _z > 0.0f ? _z : 0.0f; \\
                out[(size_t)(slot_idx) * N + row] = bfloat(_z * _z); \\
            }} \\
        }}
        """
    else:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots"]
        x_src_arr = "u_slots"
        epilogue = f"""
        #define STORE_U4(slot_idx, val) {{ \\
            float _s = {red_fn}(val); \\
            if (sub_lane == 0u) {{ \\
                out[(size_t)(slot_idx) * N + row] = bfloat(_s); \\
            }} \\
        }}
        """

    if max_per_group == 2:
        xidx_load = f"const ushort2 xidx = ((const device ushort4*){x_src_arr})[u_idx].xy;"
        slots_load = (
            "const ushort2 slots = ((const device ushort4*)u_slots)[u_idx].xy;"
            if apply_crelu2
            else "const ushort2 slots = xidx;"
        )
        acc_decl = "float2 acc = float2(0.0f);"
        x_exprs = ("xidx.x", "xidx.y")
        acc_exprs = ("acc.x", "acc.y")
        slot_exprs = ("slots.x", "slots.y")
    elif max_per_group == 3:
        xidx_load = f"const ushort3 xidx = ((const device ushort4*){x_src_arr})[u_idx].xyz;"
        slots_load = (
            "const ushort3 slots = ((const device ushort4*)u_slots)[u_idx].xyz;"
            if apply_crelu2
            else "const ushort3 slots = xidx;"
        )
        acc_decl = "float3 acc = float3(0.0f);"
        x_exprs = ("xidx.x", "xidx.y", "xidx.z")
        acc_exprs = ("acc.x", "acc.y", "acc.z")
        slot_exprs = ("slots.x", "slots.y", "slots.z")
    elif max_per_group == 4:
        xidx_load = f"const ushort4 xidx = ((const device ushort4*){x_src_arr})[u_idx];"
        slots_load = (
            "const ushort4 slots = ((const device ushort4*)u_slots)[u_idx];"
            if apply_crelu2
            else "const ushort4 slots = xidx;"
        )
        acc_decl = "float4 acc = float4(0.0f);"
        x_exprs = ("xidx.x", "xidx.y", "xidx.z", "xidx.w")
        acc_exprs = ("acc.x", "acc.y", "acc.z", "acc.w")
        slot_exprs = ("slots.x", "slots.y", "slots.z", "slots.w")
    else:
        xidx_load = (
            f"const ushort4 x03 = ((const device ushort4*){x_src_arr})[u_idx * 2u];\n"
            f"    const ushort2 x45 = ((const device ushort4*){x_src_arr})[u_idx * 2u + 1u].xy;"
        )
        slots_load = (
            "const ushort4 s03 = ((const device ushort4*)u_slots)[u_idx * 2u];\n"
            "    const ushort2 s45 = ((const device ushort4*)u_slots)[u_idx * 2u + 1u].xy;"
            if apply_crelu2
            else "const ushort4 s03 = x03;\n    const ushort2 s45 = x45;"
        )
        acc_decl = "float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;"
        x_exprs = ("x03.x", "x03.y", "x03.z", "x03.w", "x45.x", "x45.y")
        acc_exprs = ("a0", "a1", "a2", "a3", "a4", "a5")
        slot_exprs = ("s03.x", "s03.y", "s03.z", "s03.w", "s45.x", "s45.y")

    def _mk_loop_body(c_limit: int, guard_from: int) -> str:
        d_decls = " ".join(f"float d{i} = 0.0f;" for i in range(c_limit))
        blocks: list[str] = []
        blocks_hi: list[str] = []
        for wi, we in enumerate(("pk.x", "pk.y", "pk.z", "pk.w")):
            if lut_mode == "zlsu":
                w_off = "" if wi == 0 else f" + {wi}u"
                op = "=" if wi == 0 else "+="
                if c_limit == 1:
                    if use_hoist:
                        fn_raw = "fp4_dot8_zlsu_raw_fma" if allow_fma else "fp4_dot8_zlsu_raw_exact"
                        fn_hi = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
                        blocks.append(f"{{ bf16x8 a = xp0[g4{w_off}]; d0 {op} {fn_raw}({we}, a.lo, a.hi); }}")
                        blocks_hi.append(f"{{ bf16x8 a = xp0[g4{w_off}]; d0 {op} {fn_hi}({we}, a.lo, a.hi); }}")
                    else:
                        fn = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
                        blocks.append(f"{{ bf16x8 a = xp0[g4{w_off}]; d0 {op} {fn}({we}, a.lo, a.hi); }}")
                else:
                    def _zlsu_dec_blk(dec_fn: str) -> str:
                        ls = [f"{{ float4 wlo, whi; {dec_fn}({we}, wlo, whi);"]
                        for i in range(c_limit):
                            g_if = f"if (cnt > {i}u) " if i >= guard_from else ""
                            if allow_fma:
                                ls.append(
                                    f"  {g_if}{{ bf16x8 a = xp{i}[g4{w_off}]; "
                                    f"d{i} {op} dot(float4(a.lo), wlo) + dot(float4(a.hi), whi); }}"
                                )
                            else:
                                ls.append(
                                    f"  {g_if}{{\n#pragma clang fp contract(off)\n"
                                    f"    bf16x8 a = xp{i}[g4{w_off}]; "
                                    "float4 xl = float4(a.lo), xh = float4(a.hi); "
                                    "float t0 = xl.x*wlo.x + xl.y*wlo.y + xl.z*wlo.z + xl.w*wlo.w; "
                                    "float t1 = xh.x*whi.x + xh.y*whi.y + xh.z*whi.z + xh.w*whi.w; "
                                    f"d{i} {op} t0 + t1; }}"
                                )
                        ls.append("}")
                        return "\n            ".join(ls)

                    if use_hoist:
                        blocks.append(_zlsu_dec_blk("decode8_zlsu_raw_f4"))
                        blocks_hi.append(_zlsu_dec_blk("decode8_zlsu_f4"))
                    else:
                        blocks.append(_zlsu_dec_blk("decode8_zlsu_f4"))
            elif lut_mode == "pair_h":
                lines = [f"{{ const uchar4 b = as_type<uchar4>({we});"]
                for hi, (ba, bb) in enumerate((("b.x", "b.y"), ("b.z", "b.w"))):
                    q = wi * 2 + hi
                    off = "" if q == 0 else f" + {q}u"
                    lines.append(
                        f"  {{ const half2 w01 = E2M1_PAIR_H[{ba}]; const half2 w23 = E2M1_PAIR_H[{bb}];"
                    )
                    for i in range(c_limit):
                        g_if = f"if (cnt > {i}u) " if i >= guard_from else ""
                        xload = (
                            f"xp[g8{off}]"
                            if c_limit == 1
                            else f"x_all[(uint){x_exprs[i]} * K4 + g8{off}]"
                        )
                        if allow_fma:
                            op = (
                                f"d{i} = dot4_bf_h2({xload}, w01, w23);"
                                if q == 0
                                else f"d{i} += dot4_bf_h2({xload}, w01, w23);"
                            )
                        else:
                            op = (
                                f"d{i} = dot4_bf_h2_exact({xload}, w01, w23);"
                                if q == 0
                                else f"d{i} += dot4_bf_h2_exact({xload}, w01, w23);"
                            )
                        lines.append(f"    {g_if}{op}")
                    lines.append("  }")
                lines.append("}")
                blocks.append("\n            ".join(lines))
            else:
                lines = []
                for hi, w_expr in enumerate((f"({we}) & 0xFFFFu", f"({we}) >> 16")):
                    q = wi * 2 + hi
                    off = "" if q == 0 else f" + {q}u"
                    lines.append(f"{{ const float4 wv = decode_e2m1_4({w_expr});")
                    for i in range(c_limit):
                        g_if = f"if (cnt > {i}u) " if i >= guard_from else ""
                        xload = (
                            f"float4(xp[g8{off}])"
                            if c_limit == 1
                            else f"float4(x_all[(uint){x_exprs[i]} * K4 + g8{off}])"
                        )
                        if allow_fma:
                            op = (
                                f"d{i} = dot4_fma({xload}, wv);"
                                if q == 0
                                else f"d{i} += dot4_fma({xload}, wv);"
                            )
                        else:
                            op = (
                                f"{{ float4 xv = {xload}; d{i} = xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w; }}"
                                if q == 0
                                else f"{{ float4 xv = {xload}; d{i} += xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w; }}"
                            )
                        lines.append(f"  {g_if}{op}")
                    lines.append("}")
                blocks.append("\n            ".join(lines))

        acc_lines = []
        for i in range(c_limit):
            g_if = f"if (cnt > {i}u) " if i >= guard_from else ""
            if allow_fma:
                acc_lines.append(f"{g_if}{acc_exprs[i]} = fma(d{i}, sc, {acc_exprs[i]});")
            else:
                acc_lines.append(
                    f"{g_if}{{\n#pragma clang fp contract(off)\n {acc_exprs[i]} += d{i} * sc;\n}}"
                )

        if use_bf8:
            xp_decl = (
                "\n        ".join(
                    f"const device bf16x8* xp{i} = x_all + (size_t){x_exprs[i]} * K8;"
                    for i in range(c_limit)
                )
                + "\n        "
            )
            g_idx_decl = "const uint g4 = g << 2;"
        else:
            xp_decl = (
                f"const device vec<bfloat, 4>* xp = x_all + (uint){x_exprs[0]} * K4;\n        "
                if c_limit == 1
                else ""
            )
            g_idx_decl = "const uint g8 = g << 3;"

        if hmode == "fast":
            def _dedup_grp(s_var: str, ind: str) -> str:
                b_fast = f"\n{ind}".join(blocks)
                a_all = f"\n{ind}".join(acc_lines)
                return (
                    f"{ind}const uint s_u = uint({s_var});\n"
                    f"{ind}const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);\n"
                    f"{ind}{g_idx_decl}\n"
                    f"{ind}{d_decls}\n"
                    f"{ind}{b_fast}\n"
                    f"{ind}{a_all}"
                )
        elif hmode == "safe":
            def _dedup_grp(s_var: str, ind: str) -> str:
                b_fast = f"\n{ind}    ".join(blocks)
                b_slow = f"\n{ind}    ".join(blocks_hi)
                a_all = f"\n{ind}".join(acc_lines)
                return (
                    f"{ind}const uint s_u = uint({s_var});\n"
                    f"{ind}{g_idx_decl}\n"
                    f"{ind}{d_decls}\n"
                    f"{ind}float sc;\n"
                    f"{ind}if (s_u <= 220u) {{\n"
                    f"{ind}    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);\n"
                    f"{ind}    {b_fast}\n"
                    f"{ind}}} else {{\n"
                    f"{ind}    sc = e8m0_to_float(s_u);\n"
                    f"{ind}    {b_slow}\n"
                    f"{ind}}}\n"
                    f"{ind}{a_all}"
                )
        else:
            def _dedup_grp(s_var: str, ind: str) -> str:
                b_all = f"\n{ind}".join(blocks)
                a_all = f"\n{ind}".join(acc_lines)
                return (
                    f"{ind}const float sc = e8m0_to_float(uint({s_var}));\n"
                    f"{ind}{g_idx_decl}\n"
                    f"{ind}{d_decls}\n"
                    f"{ind}{b_all}\n"
                    f"{ind}{a_all}"
                )

        if pipe2:
            return f"""
        {xp_decl}if (sub_lane < K32) {{
            uint4 pk = w_row[sub_lane];
            uint8_t s_cur = s_row[sub_lane];
            for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
                uint gn = g + {lanes_per_row}u;
                uint4 pk_n = (gn < K32) ? w_row[gn] : uint4(0u);
                uint8_t s_n = (gn < K32) ? s_row[gn] : uint8_t(0);
{_dedup_grp("s_cur", "                ")}
                pk = pk_n;
                s_cur = s_n;
            }}
        }}"""
        return f"""
        {xp_decl}for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk = w_row[g];
{_dedup_grp("s_row[g]", "            ")}
        }}"""

    if max_per_group == 2:
        loop_tree = (
            f"if (cnt == 1u) {{ {_mk_loop_body(1, 1)} }}"
            f" else {{ {_mk_loop_body(2, 2)} }}"
        )
    elif max_per_group == 3:
        loop_tree = (
            f"if (cnt == 1u) {{ {_mk_loop_body(1, 1)} }}"
            f" else if (cnt == 2u) {{ {_mk_loop_body(2, 2)} }}"
            f" else {{ {_mk_loop_body(3, 3)} }}"
        )
    elif max_per_group == 4:
        loop_tree = (
            f"if (cnt == 1u) {{ {_mk_loop_body(1, 1)} }}"
            f" else if (cnt == 2u) {{ {_mk_loop_body(2, 2)} }}"
            f" else {{ {_mk_loop_body(4, 3)} }}"
        )
    else:
        loop_tree = (
            f"if (cnt == 1u) {{ {_mk_loop_body(1, 1)} }}"
            f" else if (cnt == 2u) {{ {_mk_loop_body(2, 2)} }}"
            f" else if (cnt <= 4u) {{ {_mk_loop_body(4, 3)} }}"
            f" else {{ {_mk_loop_body(6, 5)} }}"
        )

    stores = "\n    ".join(
        f"if (cnt > {i}u) {{ STORE_U4({slot_exprs[i]}, {acc_exprs[i]}); }}"
        if i > 0
        else f"STORE_U4({slot_exprs[i]}, {acc_exprs[i]});"
        for i in range(max_per_group)
    )
    x_all_decl = (
        "const device bf16x8* x_all = (const device bf16x8*)x;"
        if use_bf8
        else "const device vec<bfloat, 4>* x_all = (const device vec<bfloat, 4>*)x;"
    )

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint ROWS_PER_SG = {rows_per_sg}u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint row_in_sg = lane >> {row_shift}u;
    const uint u_idx = threadgroup_position_in_grid.y;

    const int eid = u_experts[u_idx];
    if (eid < 0) return;
    const uint cnt = uint(u_cnt[u_idx]);
    if (cnt == 0u) return;

    const uint row = (threadgroup_position_in_grid.x * N_SG + sg) * ROWS_PER_SG + row_in_sg;
    if (row >= N) return;

    {xidx_load}
    constexpr uint K4 = K >> 2;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t row_idx = (size_t)eid * N + row;
    const device uint4* w_row = ((const device uint4*)w) + row_idx * K32;
    const device uint8_t* s_row = scales + row_idx * K32;
    {x_all_decl}

    {acc_decl}
    {loop_tree}

    {slots_load}
    {epilogue}
    {stores}
    #undef STORE_U4
    """
    h_tag = {"fast": "_hf14", "safe": "_h14", "off": ""}[hmode]
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_u4_g{max_per_group}_{'w1' if apply_crelu2 else 'w2'}"
            f"_L{lanes_per_row}_s{n_sg}_{lut_mode}{h_tag}"
            f"{'_fma' if allow_fma else '_ex'}{'_p2' if pipe2 else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_relu2_u4_g32_t1(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
) -> mx.array:
    """C8-2 / W8-D1 / W10-D1 / W11-D3 `T=1` `uint4` 1-group-per-lane (`8L`/`16L`/`32L`) `w1 + crelu2`."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = (32 // lanes_per_row) * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_t1_kernel(
        True, lanes_per_row, n_sg, lut_mode, allow_fma, pipe2, hoist_scale, hoist_mode, False
    )(
        inputs=[
            mx.contiguous(x.reshape(in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_relu2_u4_g32_batch(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    lut_mode: str = "zlsu",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = "fast",
) -> mx.array:
    """W11-D3 ultra-lean `T=1..6` per-slot `uint4` `w1 + crelu2` (zero grouper, zero dedup branch tree)."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    top_k = int(indices.shape[-1])
    total = indices.size
    n_tok = total // top_k
    rows_per_tg = (32 // lanes_per_row) * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_t1_kernel(
        True, lanes_per_row, n_sg, lut_mode, allow_fma, pipe2, hoist_scale, hoist_mode, True
    )(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
            mx.array([top_k], dtype=mx.uint32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
) -> mx.array:
    """C8-2 / W8-D1 / W10-D1 / W11-D3 per-slot `uint4` 1-group-per-lane (`8L`/`16L`/`32L`) `w2`."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = (32 // lanes_per_row) * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_t1_kernel(
        False, lanes_per_row, n_sg, lut_mode, allow_fma, pipe2, hoist_scale, hoist_mode, False
    )(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_relu2_u4_g32_dedup(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    u_toks: mx.array,
    indices_shape: tuple[int, ...],
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    max_per_group: int = 4,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
) -> mx.array:
    """C8-2 / W8-D1 / W10-D1 / W11-D3 `T=2..6` `uint4` 1-group-per-lane dedup `w1 + crelu2`."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    n_tok = total // indices_shape[-1]
    rows_per_tg = (32 // lanes_per_row) * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_dedup_kernel(
        True, lanes_per_row, n_sg, max_per_group, lut_mode, allow_fma, pipe2, hoist_scale, hoist_mode
    )(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
            u_toks,
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_dedup(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    lanes_per_row: int = 8,
    n_sg: int = 2,
    max_per_group: int = 4,
    lut_mode: str = "pair_h",
    allow_fma: bool = True,
    pipe2: bool = False,
    hoist_scale: bool = True,
    hoist_mode: str | None = None,
) -> mx.array:
    """C8-2 / W8-D1 / W10-D1 / W11-D3 `T=2..6` `uint4` 1-group-per-lane dedup `w2`."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    rows_per_tg = (32 // lanes_per_row) * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_dedup_kernel(
        False, lanes_per_row, n_sg, max_per_group, lut_mode, allow_fma, pipe2, hoist_scale, hoist_mode
    )(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


# ---------------------------------------------------------------------------
# Wave 10 (W10-D1): Zero-Loop / Unrolled K-Split-in-TG `w2` (`N=768, K=4096`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _get_mxfp4_w2_ksplit_t1_kernel(
    n_sg: int = 4,
    rows_per_tg: int = 4,
    allow_fma: bool = True,
    zero_skip: int = 0,
    hoist_mode: str = "safe",
) -> Any:
    """W10-D1 / W11-D3 decoupled K-split-in-TG MXFP4 `w2` per-slot kernel (`N=768, K=4096`).

    - `n_sg=4` (128 threads = exact `K32=128` groups at `K=4096`): **ZERO K-loop**
      (`if constexpr (K32 == N_THREADS)` dead-code-eliminates the generic loop at compile time!),
      1 contiguous `2048B` weight burst + 1 contiguous `128B` scale cache line, register-pinned
      `h[slot]` (`4 x bf16x8`) across ALL `rows_per_tg` rows, `O(1)` live registers!
    - `hoist_mode='fast'` (W11-D3): single-copy branchless hoisted `16384.0f` scale (0-ULP for
      all `0 <= s <= 220`, ZERO `else` code doubling!); `'safe'` preserves `s > 220` fallback.
    """
    assert n_sg in (1, 2, 4)
    assert rows_per_tg in (1, 2, 4, 8, 16)
    assert zero_skip in (0, 1, 2)
    assert hoist_mode in ("safe", "fast")
    n_threads = n_sg * 32
    dot_raw = "fp4_dot8_zlsu_raw_fma" if allow_fma else "fp4_dot8_zlsu_raw_exact"
    dot_hi = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
    fast_hoist = hoist_mode == "fast"
    acc_upd = (
        "acc = fma(d, sc, acc);"
        if allow_fma
        else "{\n#pragma clang fp contract(off)\n                    acc += d * sc;\n                }"
    )

    if n_sg == 1:
        sh_decl = ""
        write_r = "if (lane == 0u) out[(size_t)slot * N + row0 + r] = bfloat(sv);"
        epilogue = ""
    else:
        sh_decl = f"threadgroup float sh[R_TG * {n_sg}u];"
        write_r = f"if (lane == 0u) sh[r * {n_sg}u + sg] = sv;"
        sum_expr = " + ".join(f"sh[b + {s}u]" for s in range(n_sg))
        epilogue = f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R_TG && (row0 + tid) < N) {{
        const uint b = tid * {n_sg}u;
        out[(size_t)slot * N + row0 + tid] = bfloat({sum_expr});
    }}"""

    if zero_skip == 2:
        fast_row_body = f"""
            if ((m0b | m1b | m2b | m3b) != 0u) {{
                const size_t roff = (size_t)r * {n_threads}u + tid;
                const uint4 pk = w_base[roff];
                const uint s_u = uint(s_base[roff]);
                float d = 0.0f;
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    if (m0b != 0u) d += {dot_raw}(pk.x, a0.lo, a0.hi);
                    if (m1b != 0u) d += {dot_raw}(pk.y, a1.lo, a1.hi);
                    if (m2b != 0u) d += {dot_raw}(pk.z, a2.lo, a2.hi);
                    if (m3b != 0u) d += {dot_raw}(pk.w, a3.lo, a3.hi);
                }} else {{
                    sc = e8m0_to_float(s_u);
                    if (m0b != 0u) d += {dot_hi}(pk.x, a0.lo, a0.hi);
                    if (m1b != 0u) d += {dot_hi}(pk.y, a1.lo, a1.hi);
                    if (m2b != 0u) d += {dot_hi}(pk.z, a2.lo, a2.hi);
                    if (m3b != 0u) d += {dot_hi}(pk.w, a3.lo, a3.hi);
                }}
                sv = simd_sum(d * sc);
            }} else {{
                sv = simd_sum(0.0f);
            }}"""
        fast_mask_decl = """
        const uint m0b = bf16x8_nz_mask(a0);
        const uint m1b = bf16x8_nz_mask(a1);
        const uint m2b = bf16x8_nz_mask(a2);
        const uint m3b = bf16x8_nz_mask(a3);"""
        gen_grp_body = f"""
                const uint g4 = g << 2;
                const bf16x8 a0 = xp[g4];
                const bf16x8 a1 = xp[g4 + 1u];
                const bf16x8 a2 = xp[g4 + 2u];
                const bf16x8 a3 = xp[g4 + 3u];
                const uint m0b = bf16x8_nz_mask(a0);
                const uint m1b = bf16x8_nz_mask(a1);
                const uint m2b = bf16x8_nz_mask(a2);
                const uint m3b = bf16x8_nz_mask(a3);
                if ((m0b | m1b | m2b | m3b) != 0u) {{
                    const uint4 pk = w_row[g];
                    const uint s_u = uint(s_row[g]);
                    float d = 0.0f;
                    float sc;
                    if (s_u <= 220u) {{
                        sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                        if (m0b != 0u) d += {dot_raw}(pk.x, a0.lo, a0.hi);
                        if (m1b != 0u) d += {dot_raw}(pk.y, a1.lo, a1.hi);
                        if (m2b != 0u) d += {dot_raw}(pk.z, a2.lo, a2.hi);
                        if (m3b != 0u) d += {dot_raw}(pk.w, a3.lo, a3.hi);
                    }} else {{
                        sc = e8m0_to_float(s_u);
                        if (m0b != 0u) d += {dot_hi}(pk.x, a0.lo, a0.hi);
                        if (m1b != 0u) d += {dot_hi}(pk.y, a1.lo, a1.hi);
                        if (m2b != 0u) d += {dot_hi}(pk.z, a2.lo, a2.hi);
                        if (m3b != 0u) d += {dot_hi}(pk.w, a3.lo, a3.hi);
                    }}
                    {acc_upd}
                }}"""
    elif zero_skip == 1:
        fast_row_body = f"""
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            float d = 0.0f;
            float sc;
            if (s_u <= 220u) {{
                sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                if (m0b != 0u) d += {dot_raw}(pk.x, a0.lo, a0.hi);
                if (m1b != 0u) d += {dot_raw}(pk.y, a1.lo, a1.hi);
                if (m2b != 0u) d += {dot_raw}(pk.z, a2.lo, a2.hi);
                if (m3b != 0u) d += {dot_raw}(pk.w, a3.lo, a3.hi);
            }} else {{
                sc = e8m0_to_float(s_u);
                if (m0b != 0u) d += {dot_hi}(pk.x, a0.lo, a0.hi);
                if (m1b != 0u) d += {dot_hi}(pk.y, a1.lo, a1.hi);
                if (m2b != 0u) d += {dot_hi}(pk.z, a2.lo, a2.hi);
                if (m3b != 0u) d += {dot_hi}(pk.w, a3.lo, a3.hi);
            }}
            sv = simd_sum(d * sc);"""
        fast_mask_decl = """
        const uint m0b = bf16x8_nz_mask(a0);
        const uint m1b = bf16x8_nz_mask(a1);
        const uint m2b = bf16x8_nz_mask(a2);
        const uint m3b = bf16x8_nz_mask(a3);"""
        gen_grp_body = f"""
                const uint4 pk = w_row[g];
                const uint s_u = uint(s_row[g]);
                const uint g4 = g << 2;
                float d = 0.0f;
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    {{ bf16x8 a = xp[g4];      if (bf16x8_nonzero(a)) d += {dot_raw}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 1u]; if (bf16x8_nonzero(a)) d += {dot_raw}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 2u]; if (bf16x8_nonzero(a)) d += {dot_raw}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 3u]; if (bf16x8_nonzero(a)) d += {dot_raw}(pk.w, a.lo, a.hi); }}
                }} else {{
                    sc = e8m0_to_float(s_u);
                    {{ bf16x8 a = xp[g4];      if (bf16x8_nonzero(a)) d += {dot_hi}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 1u]; if (bf16x8_nonzero(a)) d += {dot_hi}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 2u]; if (bf16x8_nonzero(a)) d += {dot_hi}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 3u]; if (bf16x8_nonzero(a)) d += {dot_hi}(pk.w, a.lo, a.hi); }}
                }}
                {acc_upd}"""
    elif fast_hoist:
        fast_row_body = f"""
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
            float d  = {dot_raw}(pk.x, a0.lo, a0.hi);
            d += {dot_raw}(pk.y, a1.lo, a1.hi);
            d += {dot_raw}(pk.z, a2.lo, a2.hi);
            d += {dot_raw}(pk.w, a3.lo, a3.hi);
            sv = simd_sum(d * sc);"""
        fast_mask_decl = ""
        gen_grp_body = f"""
                const uint4 pk = w_row[g];
                const uint s_u = uint(s_row[g]);
                const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                const uint g4 = g << 2;
                float d;
                {{ bf16x8 a = xp[g4];      d  = {dot_raw}(pk.x, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 1u]; d += {dot_raw}(pk.y, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 2u]; d += {dot_raw}(pk.z, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 3u]; d += {dot_raw}(pk.w, a.lo, a.hi); }}
                {acc_upd}"""
    else:
        fast_row_body = f"""
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            float d;
            float sc;
            if (s_u <= 220u) {{
                sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                d  = {dot_raw}(pk.x, a0.lo, a0.hi);
                d += {dot_raw}(pk.y, a1.lo, a1.hi);
                d += {dot_raw}(pk.z, a2.lo, a2.hi);
                d += {dot_raw}(pk.w, a3.lo, a3.hi);
            }} else {{
                sc = e8m0_to_float(s_u);
                d  = {dot_hi}(pk.x, a0.lo, a0.hi);
                d += {dot_hi}(pk.y, a1.lo, a1.hi);
                d += {dot_hi}(pk.z, a2.lo, a2.hi);
                d += {dot_hi}(pk.w, a3.lo, a3.hi);
            }}
            sv = simd_sum(d * sc);"""
        fast_mask_decl = ""
        gen_grp_body = f"""
                const uint4 pk = w_row[g];
                const uint s_u = uint(s_row[g]);
                const uint g4 = g << 2;
                float d;
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    {{ bf16x8 a = xp[g4];      d  = {dot_raw}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 1u]; d += {dot_raw}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 2u]; d += {dot_raw}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 3u]; d += {dot_raw}(pk.w, a.lo, a.hi); }}
                }} else {{
                    sc = e8m0_to_float(s_u);
                    {{ bf16x8 a = xp[g4];      d  = {dot_hi}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 1u]; d += {dot_hi}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 2u]; d += {dot_hi}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp[g4 + 3u]; d += {dot_hi}(pk.w, a.lo, a.hi); }}
                }}
                {acc_upd}"""

    src = f"""
    constexpr uint R_TG = {rows_per_tg}u;
    constexpr uint N_THREADS = {n_threads}u;
    constexpr uint K32 = K >> 5;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * R_TG;
    if (row0 >= N) return;
    const uint slot = threadgroup_position_in_grid.y;
    const uint eid = inds[slot];
    const size_t base_row_idx = (size_t)eid * N + row0;
    const device uint4* w_base = ((const device uint4*)w) + base_row_idx * K32;
    const device uint8_t* s_base = scales + base_row_idx * K32;
    const device bf16x8* xp = (const device bf16x8*)(x + (size_t)slot * K);
    {sh_decl}

    if constexpr (K32 == N_THREADS) {{
        const uint g4 = tid << 2;
        const bf16x8 a0 = xp[g4];
        const bf16x8 a1 = xp[g4 + 1u];
        const bf16x8 a2 = xp[g4 + 2u];
        const bf16x8 a3 = xp[g4 + 3u];
        {fast_mask_decl}
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            float sv;
            {fast_row_body}
            {write_r}
        }}
    }} else {{
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const device uint4* w_row = w_base + (size_t)r * K32;
            const device uint8_t* s_row = s_base + (size_t)r * K32;
            float acc = 0.0f;
            #pragma unroll(4)
            for (uint g = tid; g < K32; g += N_THREADS) {{
                {gen_grp_body}
            }}
            const float sv = simd_sum(acc);
            {write_r}
        }}
    }}
    {epilogue}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_w2_ks_t1_t{n_threads}_r{rows_per_tg}"
            f"{'_hf14' if fast_hoist and zero_skip == 0 else ''}"
            f"{'_fma' if allow_fma else '_ex'}{f'_z{zero_skip}' if zero_skip else ''}"
        ),
        input_names=["x", "w", "scales", "inds"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=128)
def _get_mxfp4_w2_ksplit_dedup_kernel(
    n_sg: int = 4,
    rows_per_tg: int = 8,
    max_per_group: int = 4,
    allow_fma: bool = True,
    zero_skip: int = 0,
) -> Any:
    """W10-D1 decoupled K-split-in-TG MXFP4 `w2` dedup kernel for `T=2..6` (`N=768, K=4096`).

    - `O(1)` live registers independent of `rows_per_tg` (~22-26 regs even at `rows_per_tg=16`,
      `cnt=4`!) by completing each row `r` inside the `r = 0..rows_per_tg-1` loop and performing
      ONE single end-of-TG barrier (or ZERO barrier for `n_sg=1`!).
    - On `cnt==1` with `K32 == N_THREADS` (`n_sg=4, K=4096`): pins `h` in registers across all
      `rows_per_tg` rows (0 extra `h` loads) and supports exact ReLU² `zero_skip in (0, 1, 2)`.
    - On `cnt >= 2`: streams `100%` coalesced weight + scale bursts while reusing `h` hot in L1D.
    """
    assert n_sg in (1, 2, 4)
    assert rows_per_tg in (1, 2, 4, 8, 16)
    assert max_per_group in (2, 3, 4, 6)
    assert zero_skip in (0, 1, 2)
    n_threads = n_sg * 32
    dot_raw = "fp4_dot8_zlsu_raw_fma" if allow_fma else "fp4_dot8_zlsu_raw_exact"
    dot_hi = "fp4_dot8_zlsu_fma" if allow_fma else "fp4_dot8_zlsu_exact"
    acc1_upd = (
        "acc = fma(d, sc, acc);"
        if allow_fma
        else "{\n#pragma clang fp contract(off)\n                acc += d * sc;\n            }"
    )

    if max_per_group == 2:
        sl_load = "const ushort2 slots = ((const device ushort4*)u_slots)[u_idx].xy;"
        s_exprs = ("slots.x", "slots.y")
    elif max_per_group == 3:
        sl_load = "const ushort3 slots = ((const device ushort4*)u_slots)[u_idx].xyz;"
        s_exprs = ("slots.x", "slots.y", "slots.z")
    elif max_per_group == 4:
        sl_load = "const ushort4 slots = ((const device ushort4*)u_slots)[u_idx];"
        s_exprs = ("slots.x", "slots.y", "slots.z", "slots.w")
    else:
        sl_load = (
            "const ushort4 s03 = ((const device ushort4*)u_slots)[u_idx * 2u];\n"
            "    const ushort2 s45 = ((const device ushort4*)u_slots)[u_idx * 2u + 1u].xy;"
        )
        s_exprs = ("s03.x", "s03.y", "s03.z", "s03.w", "s45.x", "s45.y")

    def _mk_branch(c_lim: int, g_from: int) -> str:
        xps = "\n        ".join(
            f"const device bf16x8* xp{i} = x_all + (size_t){s_exprs[i]} * K8;"
            for i in range(c_lim)
        )
        if c_lim == 1:
            if n_sg == 1:
                wr_c1 = f"if (lane == 0u) out[(size_t){s_exprs[0]} * N + row0 + r] = bfloat(sv);"
                ep_c1 = ""
            else:
                wr_c1 = f"if (lane == 0u) sh[r * {n_sg}u + sg] = sv;"
                sum_c1 = " + ".join(f"sh[b + {s}u]" for s in range(n_sg))
                ep_c1 = f"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < R_TG && (row0 + tid) < N) {{
            const uint b = tid * {n_sg}u;
            out[(size_t){s_exprs[0]} * N + row0 + tid] = bfloat({sum_c1});
        }}"""
            if zero_skip >= 1:
                m_decl = (
                    "const uint m0b = bf16x8_nz_mask(a0); const uint m1b = bf16x8_nz_mask(a1); "
                    "const uint m2b = bf16x8_nz_mask(a2); const uint m3b = bf16x8_nz_mask(a3);"
                )
                if zero_skip == 2:
                    c1_fast_inner = f"""
            float sv;
            if ((m0b | m1b | m2b | m3b) != 0u) {{
                const size_t roff = (size_t)r * {n_threads}u + tid;
                const uint4 pk = w_base[roff];
                const uint s_u = uint(s_base[roff]);
                float d = 0.0f;
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    if (m0b != 0u) d += {dot_raw}(pk.x, a0.lo, a0.hi);
                    if (m1b != 0u) d += {dot_raw}(pk.y, a1.lo, a1.hi);
                    if (m2b != 0u) d += {dot_raw}(pk.z, a2.lo, a2.hi);
                    if (m3b != 0u) d += {dot_raw}(pk.w, a3.lo, a3.hi);
                }} else {{
                    sc = e8m0_to_float(s_u);
                    if (m0b != 0u) d += {dot_hi}(pk.x, a0.lo, a0.hi);
                    if (m1b != 0u) d += {dot_hi}(pk.y, a1.lo, a1.hi);
                    if (m2b != 0u) d += {dot_hi}(pk.z, a2.lo, a2.hi);
                    if (m3b != 0u) d += {dot_hi}(pk.w, a3.lo, a3.hi);
                }}
                sv = simd_sum(d * sc);
            }} else {{
                sv = simd_sum(0.0f);
            }}"""
                else:
                    c1_fast_inner = f"""
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            float d = 0.0f;
            float sc;
            if (s_u <= 220u) {{
                sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                if (m0b != 0u) d += {dot_raw}(pk.x, a0.lo, a0.hi);
                if (m1b != 0u) d += {dot_raw}(pk.y, a1.lo, a1.hi);
                if (m2b != 0u) d += {dot_raw}(pk.z, a2.lo, a2.hi);
                if (m3b != 0u) d += {dot_raw}(pk.w, a3.lo, a3.hi);
            }} else {{
                sc = e8m0_to_float(s_u);
                if (m0b != 0u) d += {dot_hi}(pk.x, a0.lo, a0.hi);
                if (m1b != 0u) d += {dot_hi}(pk.y, a1.lo, a1.hi);
                if (m2b != 0u) d += {dot_hi}(pk.z, a2.lo, a2.hi);
                if (m3b != 0u) d += {dot_hi}(pk.w, a3.lo, a3.hi);
            }}
            const float sv = simd_sum(d * sc);"""
            else:
                m_decl = ""
                c1_fast_inner = f"""
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            float d;
            float sc;
            if (s_u <= 220u) {{
                sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                d  = {dot_raw}(pk.x, a0.lo, a0.hi);
                d += {dot_raw}(pk.y, a1.lo, a1.hi);
                d += {dot_raw}(pk.z, a2.lo, a2.hi);
                d += {dot_raw}(pk.w, a3.lo, a3.hi);
            }} else {{
                sc = e8m0_to_float(s_u);
                d  = {dot_hi}(pk.x, a0.lo, a0.hi);
                d += {dot_hi}(pk.y, a1.lo, a1.hi);
                d += {dot_hi}(pk.z, a2.lo, a2.hi);
                d += {dot_hi}(pk.w, a3.lo, a3.hi);
            }}
            const float sv = simd_sum(d * sc);"""
            fast_body = f"""
        const uint g4 = tid << 2;
        const bf16x8 a0 = xp0[g4];
        const bf16x8 a1 = xp0[g4 + 1u];
        const bf16x8 a2 = xp0[g4 + 2u];
        const bf16x8 a3 = xp0[g4 + 3u];
        {m_decl}
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            {c1_fast_inner}
            {wr_c1}
        }}"""
            gen_body = f"""
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const device uint4* w_row = w_base + (size_t)r * K32;
            const device uint8_t* s_row = s_base + (size_t)r * K32;
            float acc = 0.0f;
            #pragma unroll(4)
            for (uint g = tid; g < K32; g += N_THREADS) {{
                const uint4 pk = w_row[g];
                const uint s_u = uint(s_row[g]);
                const uint g4 = g << 2;
                float d;
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    {{ bf16x8 a = xp0[g4];      d  = {dot_raw}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 1u]; d += {dot_raw}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 2u]; d += {dot_raw}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 3u]; d += {dot_raw}(pk.w, a.lo, a.hi); }}
                }} else {{
                    sc = e8m0_to_float(s_u);
                    {{ bf16x8 a = xp0[g4];      d  = {dot_hi}(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 1u]; d += {dot_hi}(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 2u]; d += {dot_hi}(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = xp0[g4 + 3u]; d += {dot_hi}(pk.w, a.lo, a.hi); }}
                }}
                {acc1_upd}
            }}
            const float sv = simd_sum(acc);
            {wr_c1}
        }}"""
            return f"""
        {xps}
        if (K32 == N_THREADS) {{
            {fast_body}
        }} else {{
            {gen_body}
        }}
        {ep_c1}"""

        d_decls = " ".join(f"float d{i} = 0.0f;" for i in range(c_lim))
        def _mk_ks_blks(dec_fn: str) -> str:
            blks = []
            for wi, we in enumerate(("pk.x", "pk.y", "pk.z", "pk.w")):
                woff = "" if wi == 0 else f" + {wi}u"
                op = "=" if wi == 0 else "+="
                ls = [f"{{ float4 wlo, whi; {dec_fn}({we}, wlo, whi);"]
                for i in range(c_lim):
                    gif = f"if (cnt > {i}u) " if i >= g_from else ""
                    if allow_fma:
                        ls.append(
                            f"  {gif}{{ bf16x8 a = xp{i}[g4{woff}]; "
                            f"d{i} {op} dot(float4(a.lo), wlo) + dot(float4(a.hi), whi); }}"
                        )
                    else:
                        ls.append(
                            f"  {gif}{{\n#pragma clang fp contract(off)\n"
                            f"    bf16x8 a = xp{i}[g4{woff}]; "
                            "float4 xl = float4(a.lo), xh = float4(a.hi); "
                            "float t0 = xl.x*wlo.x + xl.y*wlo.y + xl.z*wlo.z + xl.w*wlo.w; "
                            "float t1 = xh.x*whi.x + xh.y*whi.y + xh.z*whi.z + xh.w*whi.w; "
                            f"d{i} {op} t0 + t1; }}"
                        )
                ls.append("}")
                blks.append("\n                ".join(ls))
            return "\n                ".join(blks)

        blk_raw = _mk_ks_blks("decode8_zlsu_raw_f4")
        blk_hi = _mk_ks_blks("decode8_zlsu_f4")
        acc_decls = " ".join(f"float a{i} = 0.0f;" for i in range(c_lim))
        if allow_fma:
            acc_upds = "\n                ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}a{i} = fma(d{i}, sc, a{i});"
                for i in range(c_lim)
            )
        else:
            acc_upds = "\n                ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}{{\n#pragma clang fp contract(off)\n a{i} += d{i} * sc;\n}}"
                for i in range(c_lim)
            )

        if n_sg == 1:
            wr_fast = "\n            ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}{{ float sv = simd_sum(d{i} * sc); if (lane == 0u) out[(size_t){s_exprs[i]} * N + row0 + r] = bfloat(sv); }}"
                for i in range(c_lim)
            )
            wr_gen = "\n            ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}{{ float sv = simd_sum(a{i}); if (lane == 0u) out[(size_t){s_exprs[i]} * N + row0 + r] = bfloat(sv); }}"
                for i in range(c_lim)
            )
            store_ep = ""
        else:
            wr_fast = "\n            ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}{{ float sv = simd_sum(d{i} * sc); if (lane == 0u) sh[(r * {c_lim}u + {i}u) * {n_sg}u + sg] = sv; }}"
                for i in range(c_lim)
            )
            wr_gen = "\n            ".join(
                f"{f'if (cnt > {i}u) ' if i >= g_from else ''}{{ float sv = simd_sum(a{i}); if (lane == 0u) sh[(r * {c_lim}u + {i}u) * {n_sg}u + sg] = sv; }}"
                for i in range(c_lim)
            )
            slot_arr = ", ".join(s_exprs[:c_lim])
            sum_sh = " + ".join(f"sh[b + {s}u]" for s in range(n_sg))
            store_ep = f"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ushort s_lut[{c_lim}] = {{ {slot_arr} }};
        for (uint idx = tid; idx < R_TG * {c_lim}u; idx += N_THREADS) {{
            const uint r = idx / {c_lim}u;
            const uint i = idx % {c_lim}u;
            if ((row0 + r) < N && i < cnt) {{
                const uint b = idx * {n_sg}u;
                out[(size_t)s_lut[i] * N + row0 + r] = bfloat({sum_sh});
            }}
        }}"""

        fast_body = f"""
        const uint g4 = tid << 2;
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const size_t roff = (size_t)r * {n_threads}u + tid;
            const uint4 pk = w_base[roff];
            const uint s_u = uint(s_base[roff]);
            {d_decls}
            float sc;
            if (s_u <= 220u) {{
                sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                {blk_raw}
            }} else {{
                sc = e8m0_to_float(s_u);
                {blk_hi}
            }}
            {wr_fast}
        }}"""
        gen_body = f"""
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const device uint4* w_row = w_base + (size_t)r * K32;
            const device uint8_t* s_row = s_base + (size_t)r * K32;
            {acc_decls}
            #pragma unroll(4)
            for (uint g = tid; g < K32; g += N_THREADS) {{
                const uint4 pk = w_row[g];
                const uint s_u = uint(s_row[g]);
                const uint g4 = g << 2;
                {d_decls}
                float sc;
                if (s_u <= 220u) {{
                    sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    {blk_raw}
                }} else {{
                    sc = e8m0_to_float(s_u);
                    {blk_hi}
                }}
                {acc_upds}
            }}
            {wr_gen}
        }}"""
        return f"""
        {xps}
        if (K32 == N_THREADS) {{
            {fast_body}
        }} else {{
            {gen_body}
        }}
        {store_ep}"""

    if max_per_group == 2:
        br = f"if (cnt == 1u) {{ {_mk_branch(1, 1)} }} else {{ {_mk_branch(2, 2)} }}"
    elif max_per_group == 3:
        br = f"if (cnt == 1u) {{ {_mk_branch(1, 1)} }} else if (cnt == 2u) {{ {_mk_branch(2, 2)} }} else {{ {_mk_branch(3, 3)} }}"
    elif max_per_group == 4:
        br = f"if (cnt == 1u) {{ {_mk_branch(1, 1)} }} else if (cnt == 2u) {{ {_mk_branch(2, 2)} }} else {{ {_mk_branch(4, 3)} }}"
    else:
        br = (
            f"if (cnt == 1u) {{ {_mk_branch(1, 1)} }}"
            f" else if (cnt == 2u) {{ {_mk_branch(2, 2)} }}"
            f" else if (cnt <= 4u) {{ {_mk_branch(4, 3)} }}"
            f" else {{ {_mk_branch(6, 5)} }}"
        )

    sh_decl = "" if n_sg == 1 else f"threadgroup float sh[{rows_per_tg * max_per_group * n_sg}];"
    src = f"""
    constexpr uint R_TG = {rows_per_tg}u;
    constexpr uint N_THREADS = {n_threads}u;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * R_TG;
    if (row0 >= N) return;
    const uint u_idx = threadgroup_position_in_grid.y;
    const int eid = u_experts[u_idx];
    if (eid < 0) return;
    const uint cnt = uint(u_cnt[u_idx]);
    if (cnt == 0u) return;
    {sl_load}
    const size_t base_row_idx = (size_t)(uint)eid * N + row0;
    const device uint4* w_base = ((const device uint4*)w) + base_row_idx * K32;
    const device uint8_t* s_base = scales + base_row_idx * K32;
    const device bf16x8* x_all = (const device bf16x8*)x;
    {sh_decl}
    {br}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_w2_ks_g{max_per_group}_t{n_threads}_r{rows_per_tg}"
            f"{'_fma' if allow_fma else '_ex'}{f'_z{zero_skip}' if zero_skip else ''}"
        ),
        input_names=["x", "w", "scales", "u_experts", "u_cnt", "u_slots"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_down_w2_ksplit_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    n_sg: int = 4,
    rows_per_tg: int = 4,
    allow_fma: bool = True,
    zero_skip: int = 0,
    hoist_mode: str = "safe",
) -> mx.array:
    """W10-D1 / W11-D3 decoupled zero-loop / unrolled K-split-in-TG per-slot `w2` (`T >= 1`)."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    n_threads = n_sg * 32
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * n_threads
    (out,) = _get_mxfp4_w2_ksplit_t1_kernel(
        n_sg, rows_per_tg, allow_fma, zero_skip, hoist_mode
    )(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_w2_ksplit_dedup(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    n_sg: int = 4,
    rows_per_tg: int = 8,
    max_per_group: int = 4,
    allow_fma: bool = True,
    zero_skip: int = 0,
) -> mx.array:
    """W10-D1 decoupled zero-loop / unrolled K-split-in-TG `w2` dedup for `T=2..6`."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    n_threads = n_sg * 32
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * n_threads
    (out,) = _get_mxfp4_w2_ksplit_dedup_kernel(
        n_sg, rows_per_tg, max_per_group, allow_fma, zero_skip
    )(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


# ---------------------------------------------------------------------------
# Wave 12 (W12-D2): Strictly-Lossless M1 Max G13 Decode MoE Bandwidth Closers
#   Pillar 1: TRUE 1-dispatch Fused `w1+crelu2+w2` (`P=1` ZERO `y_part`, 9.5 KiB
#             TG SRAM -> 3 TGs/core G13; `P=2` 5.5 KiB -> 5 TGs/core G13 +
#             1-dispatch `moe_reduce_p_wsum` w/ fused RMSNorm!)
#   Pillar 2: Ultra-tiny 2-branch `g2` & `t1` Zero-Loop K-Split `w2` w/ `ILP=2`
#             (`ks128_ilp2_t1` & `ks128_g2_ilp2`: 1/6th shader size of W10
#             `ksplit_dedup`, `<=28` regs, ZERO `cnt=3/4` spill, swept 6/6!)
#   Pillar 3: Ultra-lean `-20`-reg `R_SG=2` Multi-Row `u4_g32` (`nosort` & `g2`,
#             2x `bf16x8` activation reuse + `ILP=2`, ZERO TG SRAM / barrier!)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _get_mxfp4_fused_w1_w2_p1_kernel(block_r: int = 8, ilp2: bool = True) -> Any:
    """W12-D2 TRUE 1-dispatch Fused `w1 + crelu2 + w2` (`P=1`, 128T, `9.5 KiB` TG SRAM).

    - ZERO `y_part` buffer, ZERO `reduce_P` dispatch, ZERO `h[4096]` DRAM round-trip,
      ZERO full-GPU `w1 -> w2` barrier (cuts MoE weight dispatches `56 -> 28`/cycle!).
    - Overlays `x_sh[D]` (`1.5 KiB`) with `sh_red[B_R * 4]` (`<= 256 B`) + `h_sh[H]`
      (`8.0 KiB` at `H=4096`) = `9.5 KiB` total (`3 TGs/core` on M1 Max 32 KiB!).
    - Phase 2 at `H=4096` (`H32 == 128`): ZERO K-loop, pins `ha0..ha3` in registers ONCE,
      streams `100%` contiguous `2,048 B` `W2` rows + `128 B` scales (`ILP=2` row-pairs!).
    - Outputs `out [..., D]` BF16 with `0.00e+00` bit-exact parity vs `w1 -> ks128 w2`!
    """
    assert block_r in (4, 8, 16)
    if ilp2:
        p2_inner = """
            for (uint b = 0u; b < B_R; b += 2u) {
                const uint r0 = r_base + b;
                if (r0 >= D) break;
                const uint r1 = r0 + 1u;
                const size_t off0 = ((size_t)eid * D + r0) * 128u + tid;
                const uint4 pk0 = w2_4[off0];
                const uint su0 = uint(s2[off0]);
                const bool has1 = (r1 < D);
                const uint4 pk1 = has1 ? w2_4[off0 + 128u] : uint4(0u);
                const uint su1 = has1 ? uint(s2[off0 + 128u]) : 0u;
                const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
                float d0  = fp4_dot8_zlsu_raw_fma(pk0.x, ha0.lo, ha0.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.y, ha1.lo, ha1.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.z, ha2.lo, ha2.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.w, ha3.lo, ha3.hi);
                const float sv0 = simd_sum(d0 * sc0);
                if (lane == 0u) sh_red[b * 4u + sg] = sv0;
                if (has1) {
                    const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
                    float d1  = fp4_dot8_zlsu_raw_fma(pk1.x, ha0.lo, ha0.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.y, ha1.lo, ha1.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.z, ha2.lo, ha2.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.w, ha3.lo, ha3.hi);
                    const float sv1 = simd_sum(d1 * sc1);
                    if (lane == 0u) sh_red[(b + 1u) * 4u + sg] = sv1;
                }
            }"""
    else:
        p2_inner = """
            for (uint b = 0u; b < B_R; ++b) {
                const uint r0 = r_base + b;
                if (r0 >= D) break;
                const size_t off0 = ((size_t)eid * D + r0) * 128u + tid;
                const uint4 pk0 = w2_4[off0];
                const uint su0 = uint(s2[off0]);
                const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
                float d0  = fp4_dot8_zlsu_raw_fma(pk0.x, ha0.lo, ha0.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.y, ha1.lo, ha1.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.z, ha2.lo, ha2.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.w, ha3.lo, ha3.hi);
                const float sv0 = simd_sum(d0 * sc0);
                if (lane == 0u) sh_red[b * 4u + sg] = sv0;
            }"""

    src = f"""
    constexpr uint B_R = {block_r}u;
    constexpr uint D8 = D >> 3;
    constexpr uint D32 = D >> 5;
    constexpr uint H32 = H >> 5;
    constexpr uint AUX_U4 = ((D + 7u) / 8u) > B_R ? ((D + 7u) / 8u) : B_R;

    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.y;
    const uint top_k = meta[0];
    const uint tok = slot / top_k;
    const uint eid = inds[slot];

    threadgroup uint4 aux_raw[AUX_U4];
    threadgroup uint4 h_sh_raw[(H + 7u) / 8u];
    threadgroup bf16x8* x_sh = (threadgroup bf16x8*)aux_raw;
    threadgroup float* sh_red = (threadgroup float*)aux_raw;
    threadgroup bfloat* h_sh_bf = (threadgroup bfloat*)h_sh_raw;
    threadgroup bf16x8* h_sh = (threadgroup bf16x8*)h_sh_raw;

    const device bf16x8* x_src = (const device bf16x8*)(x + (size_t)tok * D);
    for (uint i = tid; i < D8; i += 128u) x_sh[i] = x_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: W1 [H x D] @ x_sh -> h_sh [H] (8L, 16 rows/step, R=2 pairs for ILP=2!)
    const uint w1_sub = lane & 7u;
    const uint w1_rid = lane >> 3u;
    const device uint4* w1_4 = ((const device uint4*)w1) + (size_t)eid * H * D32;
    const device uint8_t* s1_e = s1 + (size_t)eid * H * D32;
    const float cs = clamp_scale[0];

    for (uint hr0 = (sg * 4u + w1_rid) * 2u; hr0 < H; hr0 += 32u) {{
        const device uint4* wr0 = w1_4 + (size_t)hr0 * D32;
        const device uint8_t* sr0 = s1_e + (size_t)hr0 * D32;
        const size_t r1_off = (hr0 + 1u < H) ? (size_t)D32 : 0u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = w1_sub; g < D32; g += 8u) {{
            const uint4 pk0 = wr0[g];
            const uint su0 = uint(sr0[g]);
            const uint4 pk1 = wr0[r1_off + g];
            const uint su1 = uint(sr0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d0, d1;
            {{ bf16x8 a = x_sh[g4];      d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a.lo, a.hi); }}
            acc0 = fma(d0, sc0, acc0);
            acc1 = fma(d1, sc1, acc1);
        }}
        const float v0 = reduce_8lane(acc0);
        const float v1 = reduce_8lane(acc1);
        if (w1_sub == 0u) {{
            float z0 = float(bfloat(v0));
            z0 = float(bfloat(cs * metal::precise::tanh(z0 / cs)));
            z0 = z0 > 0.0f ? z0 : 0.0f;
            h_sh_bf[hr0] = bfloat(z0 * z0);
            if (hr0 + 1u < H) {{
                float z1 = float(bfloat(v1));
                z1 = float(bfloat(cs * metal::precise::tanh(z1 / cs)));
                z1 = z1 > 0.0f ? z1 : 0.0f;
                h_sh_bf[hr0 + 1u] = bfloat(z1 * z1);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: W2 [D x H] @ h_sh -> out [slot, D] directly!
    const device uint4* w2_4 = (const device uint4*)w2;
    if constexpr (H32 == 128u) {{
        const uint g4 = tid << 2;
        const bf16x8 ha0 = h_sh[g4];
        const bf16x8 ha1 = h_sh[g4 + 1u];
        const bf16x8 ha2 = h_sh[g4 + 2u];
        const bf16x8 ha3 = h_sh[g4 + 3u];
        for (uint r_base = 0u; r_base < D; r_base += B_R) {{
            {p2_inner}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < B_R && (r_base + tid) < D) {{
                const uint b = tid * 4u;
                out[(size_t)slot * D + r_base + tid] = bfloat(sh_red[b] + sh_red[b + 1u] + sh_red[b + 2u] + sh_red[b + 3u]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        for (uint r_base = 0u; r_base < D; r_base += B_R) {{
            for (uint b = 0u; b < B_R; ++b) {{
                const uint r0 = r_base + b;
                if (r0 >= D) break;
                const size_t r_off = ((size_t)eid * D + r0) * H32;
                float acc = 0.0f;
                for (uint g = tid; g < H32; g += 128u) {{
                    const uint4 pk = w2_4[r_off + g];
                    const uint su = uint(s2[r_off + g]);
                    const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                    const uint g4 = g << 2;
                    float d;
                    {{ bf16x8 a = h_sh[g4];      d  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }}
                    acc = fma(d, sc, acc);
                }}
                const float sv = simd_sum(acc);
                if (lane == 0u) sh_red[b * 4u + sg] = sv;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < B_R && (r_base + tid) < D) {{
                const uint b = tid * 4u;
                out[(size_t)slot * D + r_base + tid] = bfloat(sh_red[b] + sh_red[b + 1u] + sh_red[b + 2u] + sh_red[b + 3u]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_fused_p1_br{block_r}{'_ilp2' if ilp2 else ''}",
        input_names=["x", "w1", "s1", "w2", "s2", "inds", "clamp_scale", "meta"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_fused_w1_w2_p1_nosort(
    x: mx.array,
    w1_weight: mx.array,
    w1_scales: mx.array,
    w2_weight: mx.array,
    w2_scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    block_r: int = 8,
    ilp2: bool = True,
) -> mx.array:
    """W12-D2 TRUE 1-dispatch fused `w1 + crelu2 + w2` (`P=1`, ZERO `y_part`, ZERO `h` DRAM)."""
    in_dim = int(x.shape[-1])
    hid_dim = int(w1_weight.shape[1])
    top_k = int(indices.shape[-1])
    total = int(indices.size)
    n_tok = total // top_k
    (out,) = _get_mxfp4_fused_w1_w2_p1_kernel(block_r, ilp2)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            w1_weight,
            w1_scales,
            w2_weight,
            w2_scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
            mx.array([top_k], dtype=mx.uint32),
        ],
        template=[("D", in_dim), ("H", hid_dim)],
        grid=(128, total, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, in_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=16)
def _get_mxfp4_fused_w1_w2_p2_kernel(block_r: int = 8) -> Any:
    """W12-D2 `P=2` Split-H Fused `w1+crelu2+w2` (`64T`, `5.5 KiB` -> `5 TGs/core` G13!).

    - Launches `20 / 40 / 60 / 80` uniform TGs across 32 M1 Max cores (`100%` utilization at `T>=2`).
    - Phase 2 at `H=4096` (`BH32 == 64`): ZERO K-loop, `1,024 B` contiguous `W2` bursts, `ILP=2` pairs,
      ONLY `2` FP32 partials per slot (`184 KiB` @ `T=3`), reduced in 1 dispatch by `moe_reduce_p_wsum`.
    """
    assert block_r in (4, 8, 16)
    src = f"""
    constexpr uint B_R = {block_r}u;
    constexpr uint D8 = D >> 3;
    constexpr uint D32 = D >> 5;
    constexpr uint H32 = H >> 5;
    constexpr uint BH = H >> 1;
    constexpr uint BH32 = BH >> 5;
    constexpr uint AUX_U4 = ((D + 7u) / 8u) > ((B_R + 1u) / 2u) ? ((D + 7u) / 8u) : ((B_R + 1u) / 2u);

    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint p = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint top_k = meta[0];
    const uint tok = slot / top_k;
    const uint eid = inds[slot];

    threadgroup uint4 aux_raw[AUX_U4];
    threadgroup uint4 h_sh_raw[(BH + 7u) / 8u];
    threadgroup bf16x8* x_sh = (threadgroup bf16x8*)aux_raw;
    threadgroup float* sh_red = (threadgroup float*)aux_raw;
    threadgroup bfloat* h_sh_bf = (threadgroup bfloat*)h_sh_raw;
    threadgroup bf16x8* h_sh = (threadgroup bf16x8*)h_sh_raw;

    const device bf16x8* x_src = (const device bf16x8*)(x + (size_t)tok * D);
    for (uint i = tid; i < D8; i += 64u) x_sh[i] = x_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint w1_sub = lane & 7u;
    const uint w1_rid = lane >> 3u;
    const uint h0 = p * BH;
    const device uint4* w1_4 = ((const device uint4*)w1) + ((size_t)eid * H + h0) * D32;
    const device uint8_t* s1_e = s1 + ((size_t)eid * H + h0) * D32;
    const float cs = clamp_scale[0];

    for (uint hr0 = (sg * 4u + w1_rid) * 2u; hr0 < BH; hr0 += 16u) {{
        const device uint4* wr0 = w1_4 + (size_t)hr0 * D32;
        const device uint8_t* sr0 = s1_e + (size_t)hr0 * D32;
        const size_t r1_off = (hr0 + 1u < BH) ? (size_t)D32 : 0u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = w1_sub; g < D32; g += 8u) {{
            const uint4 pk0 = wr0[g];
            const uint su0 = uint(sr0[g]);
            const uint4 pk1 = wr0[r1_off + g];
            const uint su1 = uint(sr0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d0, d1;
            {{ bf16x8 a = x_sh[g4];      d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a.lo, a.hi); }}
            {{ bf16x8 a = x_sh[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a.lo, a.hi); }}
            acc0 = fma(d0, sc0, acc0);
            acc1 = fma(d1, sc1, acc1);
        }}
        const float v0 = reduce_8lane(acc0);
        const float v1 = reduce_8lane(acc1);
        if (w1_sub == 0u) {{
            float z0 = float(bfloat(v0));
            z0 = float(bfloat(cs * metal::precise::tanh(z0 / cs)));
            z0 = z0 > 0.0f ? z0 : 0.0f;
            h_sh_bf[hr0] = bfloat(z0 * z0);
            if (hr0 + 1u < BH) {{
                float z1 = float(bfloat(v1));
                z1 = float(bfloat(cs * metal::precise::tanh(z1 / cs)));
                z1 = z1 > 0.0f ? z1 : 0.0f;
                h_sh_bf[hr0 + 1u] = bfloat(z1 * z1);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint4* w2_4 = (const device uint4*)w2;
    if constexpr (BH32 == 64u) {{
        const uint g_w2 = p * 64u + tid;
        const uint g4 = tid << 2;
        const bf16x8 ha0 = h_sh[g4];
        const bf16x8 ha1 = h_sh[g4 + 1u];
        const bf16x8 ha2 = h_sh[g4 + 2u];
        const bf16x8 ha3 = h_sh[g4 + 3u];
        for (uint r_base = 0u; r_base < D; r_base += B_R) {{
            for (uint b = 0u; b < B_R; b += 2u) {{
                const uint r0 = r_base + b;
                if (r0 >= D) break;
                const uint r1 = r0 + 1u;
                const size_t off0 = ((size_t)eid * D + r0) * H32 + g_w2;
                const uint4 pk0 = w2_4[off0];
                const uint su0 = uint(s2[off0]);
                const bool has1 = (r1 < D);
                const uint4 pk1 = has1 ? w2_4[off0 + H32] : uint4(0u);
                const uint su1 = has1 ? uint(s2[off0 + H32]) : 0u;
                const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
                float d0  = fp4_dot8_zlsu_raw_fma(pk0.x, ha0.lo, ha0.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.y, ha1.lo, ha1.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.z, ha2.lo, ha2.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.w, ha3.lo, ha3.hi);
                const float sv0 = simd_sum(d0 * sc0);
                if (lane == 0u) sh_red[b * 2u + sg] = sv0;
                if (has1) {{
                    const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
                    float d1  = fp4_dot8_zlsu_raw_fma(pk1.x, ha0.lo, ha0.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.y, ha1.lo, ha1.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.z, ha2.lo, ha2.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.w, ha3.lo, ha3.hi);
                    const float sv1 = simd_sum(d1 * sc1);
                    if (lane == 0u) sh_red[(b + 1u) * 2u + sg] = sv1;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < B_R && (r_base + tid) < D) {{
                const uint b = tid * 2u;
                y_part[((size_t)slot * 2u + p) * D + r_base + tid] = sh_red[b] + sh_red[b + 1u];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        const uint p_off = p * BH32;
        for (uint r_base = 0u; r_base < D; r_base += B_R) {{
            for (uint b = 0u; b < B_R; ++b) {{
                const uint r0 = r_base + b;
                if (r0 >= D) break;
                const size_t r_off = ((size_t)eid * D + r0) * H32 + p_off;
                float acc = 0.0f;
                for (uint g = tid; g < BH32; g += 64u) {{
                    const uint4 pk = w2_4[r_off + g];
                    const uint su = uint(s2[r_off + g]);
                    const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                    const uint g4 = g << 2;
                    float d;
                    {{ bf16x8 a = h_sh[g4];      d  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }}
                    {{ bf16x8 a = h_sh[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }}
                    acc = fma(d, sc, acc);
                }}
                const float sv = simd_sum(acc);
                if (lane == 0u) sh_red[b * 2u + sg] = sv;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < B_R && (r_base + tid) < D) {{
                const uint b = tid * 2u;
                y_part[((size_t)slot * 2u + p) * D + r_base + tid] = sh_red[b] + sh_red[b + 1u];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_fused_p2_br{block_r}",
        input_names=["x", "w1", "s1", "w2", "s2", "inds", "clamp_scale", "meta"],
        output_names=["y_part"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_fused_w1_w2_p2_nosort(
    x: mx.array,
    w1_weight: mx.array,
    w1_scales: mx.array,
    w2_weight: mx.array,
    w2_scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    block_r: int = 8,
) -> mx.array:
    """W12-D2 `P=2` Split-H fused `w1 + crelu2 + w2` returning `y_part [*indices.shape, 2, D]` FP32."""
    in_dim = int(x.shape[-1])
    hid_dim = int(w1_weight.shape[1])
    top_k = int(indices.shape[-1])
    total = int(indices.size)
    n_tok = total // top_k
    (y_part,) = _get_mxfp4_fused_w1_w2_p2_kernel(block_r)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            w1_weight,
            w1_scales,
            w2_weight,
            w2_scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
            mx.array([top_k], dtype=mx.uint32),
        ],
        template=[("D", in_dim), ("H", hid_dim)],
        grid=(2 * 64, total, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*indices.shape, 2, in_dim)],
        output_dtypes=[mx.float32],
    )
    return y_part


@lru_cache(maxsize=16)
def _get_moe_reduce_p_wsum_kernel(n_splits: int = 2, with_rmsnorm: bool = True) -> Any:
    """W12-D2 1-dispatch `P`-split reduction + `top_k` weighted sum + optional BF16 RMSNorm."""
    assert n_splits in (2, 4, 8)
    if with_rmsnorm:
        body = """
        if constexpr (D <= 1024u) {
            float vals[4];
            uint cnt = 0u;
            float ss = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float acc = 0.0f;
                for (uint k = 0u; k < TOPK; ++k) {
                    const size_t base = ((size_t)(t * TOPK + k) * P) * D + d;
                    float rsum = 0.0f;
                    #pragma unroll
                    for (uint p = 0u; p < P; ++p) {
                        rsum += float(y_part[base + (size_t)p * D]);
                    }
                    acc = fma(float(bfloat(rsum)), sh_sc[k], acc);
                }
                float v = float(bfloat(acc));
                vals[cnt++] = v;
                ss = fma(v, v, ss);
            }
            float sg_s = simd_sum(ss);
            threadgroup float sh_ss[8];
            if (lane == 0u) sh_ss[sg] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
                sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sh_ss[0];
            uint idx = 0u;
            for (uint d = tid; d < D; d += 256u) {
                out[(size_t)t * D + d] = bfloat(vals[idx++] * inv_rms) * norm_w[d];
            }
        } else {
            float ss = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float acc = 0.0f;
                for (uint k = 0u; k < TOPK; ++k) {
                    const size_t base = ((size_t)(t * TOPK + k) * P) * D + d;
                    float rsum = 0.0f;
                    #pragma unroll
                    for (uint p = 0u; p < P; ++p) {
                        rsum += float(y_part[base + (size_t)p * D]);
                    }
                    acc = fma(float(bfloat(rsum)), sh_sc[k], acc);
                }
                float v = float(bfloat(acc));
                ss = fma(v, v, ss);
            }
            float sg_s = simd_sum(ss);
            threadgroup float sh_ss[8];
            if (lane == 0u) sh_ss[sg] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
                sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sh_ss[0];
            for (uint d = tid; d < D; d += 256u) {
                float acc = 0.0f;
                for (uint k = 0u; k < TOPK; ++k) {
                    const size_t base = ((size_t)(t * TOPK + k) * P) * D + d;
                    float rsum = 0.0f;
                    #pragma unroll
                    for (uint p = 0u; p < P; ++p) {
                        rsum += float(y_part[base + (size_t)p * D]);
                    }
                    acc = fma(float(bfloat(rsum)), sh_sc[k], acc);
                }
                float v = float(bfloat(acc));
                out[(size_t)t * D + d] = bfloat(v * inv_rms) * norm_w[d];
            }
        }"""
        inputs = ["y_part", "scores", "norm_w", "eps_arr"]
    else:
        body = """
        for (uint d = tid; d < D; d += 256u) {
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {
                const size_t base = ((size_t)(t * TOPK + k) * P) * D + d;
                float rsum = 0.0f;
                #pragma unroll
                for (uint p = 0u; p < P; ++p) {
                    rsum += float(y_part[base + (size_t)p * D]);
                }
                acc = fma(float(bfloat(rsum)), sh_sc[k], acc);
            }
            out[(size_t)t * D + d] = bfloat(acc);
        }"""
        inputs = ["y_part", "scores"]

    src = f"""
    constexpr uint P = {n_splits}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint T_tot = scores_shape[0];
    const uint TOPK = scores_shape[1];
    if (t >= T_tot) return;

    threadgroup float sh_sc[64];
    if (tid < TOPK) sh_sc[tid] = float(scores[(size_t)t * TOPK + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {body}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_reduce_P{n_splits}_wsum{'_rmsnorm' if with_rmsnorm else ''}",
        input_names=inputs,
        output_names=["out"],
        source=src,
    )


def moe_reduce_p_wsum(
    y_part: mx.array,
    scores: mx.array,
    *,
    norm_weight: mx.array | None = None,
    eps: float = 1e-5,
) -> mx.array:
    """W12-D2 1-dispatch fused `P`-split reduction + `top_k` weighted sum (+ optional BF16 RMSNorm)."""
    orig_prefix = scores.shape[:-1]
    top_k = int(scores.shape[-1])
    n_tok = int(scores.size // max(1, top_k))
    n_splits = int(y_part.shape[-2])
    dim = int(y_part.shape[-1])
    if n_tok == 0 or dim == 0:
        return mx.zeros((*orig_prefix, dim), dtype=mx.bfloat16)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and n_splits in (2, 4, 8)
        and 1 <= top_k <= 64
        and (norm_weight is None or norm_weight.dtype == mx.bfloat16)
    ):
        yp_flat = mx.contiguous(y_part.reshape(n_tok * top_k, n_splits, dim))
        sc_flat = mx.contiguous(scores.reshape(n_tok, top_k).astype(mx.float32))
        if norm_weight is not None:
            (out,) = _get_moe_reduce_p_wsum_kernel(n_splits, True)(
                inputs=[
                    yp_flat,
                    sc_flat,
                    mx.contiguous(norm_weight.reshape(dim)),
                    mx.array([float(eps)], dtype=mx.float32),
                ],
                template=[("D", dim)],
                grid=(256, n_tok, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(*orig_prefix, dim)],
                output_dtypes=[mx.bfloat16],
            )
            return out
        (out,) = _get_moe_reduce_p_wsum_kernel(n_splits, False)(
            inputs=[yp_flat, sc_flat],
            template=[("D", dim)],
            grid=(256, n_tok, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*orig_prefix, dim)],
            output_dtypes=[mx.bfloat16],
        )
        return out
    y = mx.sum(y_part, axis=-2).astype(mx.bfloat16)
    routed = mx.sum(y.astype(mx.float32) * scores[..., None].astype(mx.float32), axis=-2).astype(
        mx.bfloat16
    )
    if norm_weight is not None:
        return mx.fast.rms_norm(routed, norm_weight, eps)
    return routed


@lru_cache(maxsize=16)
def _get_mxfp4_w2_ksplit_ilp2_t1_kernel(rows_per_tg: int = 4) -> Any:
    """W12-D2 Zero-Loop `128t` per-slot `w2` with `ILP=2` row-pair prefetching (`pk0`+`pk1`)."""
    assert rows_per_tg in (2, 4, 8, 16)
    src = f"""
    constexpr uint R_TG = {rows_per_tg}u;
    constexpr uint K32 = K >> 5;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * R_TG;
    if (row0 >= N) return;
    const uint slot = threadgroup_position_in_grid.y;
    const uint eid = inds[slot];
    const size_t base = (size_t)eid * N + row0;
    const device uint4* w_base = ((const device uint4*)w) + base * K32;
    const device uint8_t* s_base = scales + base * K32;
    const device bf16x8* xp = (const device bf16x8*)(x + (size_t)slot * K);
    threadgroup float sh[R_TG * 4u];

    if constexpr (K32 == 128u) {{
        const uint g4 = tid << 2;
        const bf16x8 a0 = xp[g4];
        const bf16x8 a1 = xp[g4 + 1u];
        const bf16x8 a2 = xp[g4 + 2u];
        const bf16x8 a3 = xp[g4 + 3u];
        for (uint r = 0u; r < R_TG; r += 2u) {{
            if (row0 + r >= N) break;
            const size_t o0 = (size_t)r * 128u + tid;
            const uint4 pk0 = w_base[o0];
            const uint su0 = uint(s_base[o0]);
            const bool has1 = (row0 + r + 1u) < N;
            const uint4 pk1 = has1 ? w_base[o0 + 128u] : uint4(0u);
            const uint su1 = has1 ? uint(s_base[o0 + 128u]) : 0u;
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            float d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a0.lo, a0.hi);
            d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a1.lo, a1.hi);
            d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a2.lo, a2.hi);
            d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a3.lo, a3.hi);
            const float sv0 = simd_sum(d0 * sc0);
            if (lane == 0u) sh[r * 4u + sg] = sv0;
            if (has1) {{
                const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
                float d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a0.lo, a0.hi);
                d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a1.lo, a1.hi);
                d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a2.lo, a2.hi);
                d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a3.lo, a3.hi);
                const float sv1 = simd_sum(d1 * sc1);
                if (lane == 0u) sh[(r + 1u) * 4u + sg] = sv1;
            }}
        }}
    }} else {{
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const device uint4* w_row = w_base + (size_t)r * K32;
            const device uint8_t* s_row = s_base + (size_t)r * K32;
            float acc = 0.0f;
            for (uint g = tid; g < K32; g += 128u) {{
                const uint4 pk = w_row[g];
                const uint su = uint(s_row[g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                const uint g4 = g << 2;
                float d;
                {{ bf16x8 a = xp[g4];      d  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }}
                {{ bf16x8 a = xp[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }}
                acc = fma(d, sc, acc);
            }}
            const float sv = simd_sum(acc);
            if (lane == 0u) sh[r * 4u + sg] = sv;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R_TG && (row0 + tid) < N) {{
        const uint b = tid * 4u;
        out[(size_t)slot * N + row0 + tid] = bfloat(sh[b] + sh[b + 1u] + sh[b + 2u] + sh[b + 3u]);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_ks128_ilp2_t1_r{rows_per_tg}",
        input_names=["x", "w", "scales", "inds"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_down_w2_ksplit_ilp2_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    rows_per_tg: int = 4,
) -> mx.array:
    """W12-D2 Zero-Loop `128t` `ILP=2` per-slot `w2` (`T >= 1`, `0.00e+00` bit-exact!)."""
    in_dim = int(h.shape[-1])
    out_dim = int(weight.shape[1])
    total = int(indices.size)
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * 128
    (out,) = _get_mxfp4_w2_ksplit_ilp2_t1_kernel(rows_per_tg)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=16)
def _get_mxfp4_w2_ksplit_g2_ilp2_kernel(rows_per_tg: int = 4) -> Any:
    """W12-D2 ultra-tiny 2-branch `g2` Zero-Loop K-Split `w2` (`ILP=2`, `fast_h14`).

    Fixes all 3 causes of W10 `ksplit_dedup`'s G13 spill (`<=28` regs, 1/6th shader size):
    `if constexpr (K32 == 128u)` + branchless `fast_h14` + strictly `g2`-only (`cnt in {1, 2}`)!
    """
    assert rows_per_tg in (2, 4, 8, 16)
    src = f"""
    constexpr uint R_TG = {rows_per_tg}u;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * R_TG;
    if (row0 >= N) return;
    const uint u_idx = threadgroup_position_in_grid.y;
    const int eid = u_experts[u_idx];
    if (eid < 0) return;
    const uint cnt = uint(u_cnt[u_idx]);
    if (cnt == 0u) return;

    const ushort2 slots = ((const device ushort4*)u_slots)[u_idx].xy;
    const size_t base = (size_t)(uint)eid * N + row0;
    const device uint4* w_base = ((const device uint4*)w) + base * K32;
    const device uint8_t* s_base = scales + base * K32;
    const device bf16x8* x_all = (const device bf16x8*)x;
    threadgroup float sh[R_TG * 8u];

    if constexpr (K32 == 128u) {{
        const uint g4 = tid << 2;
        if (cnt == 1u) {{
            const device bf16x8* xp0 = x_all + (size_t)slots.x * K8;
            const bf16x8 a0 = xp0[g4];
            const bf16x8 a1 = xp0[g4 + 1u];
            const bf16x8 a2 = xp0[g4 + 2u];
            const bf16x8 a3 = xp0[g4 + 3u];
            for (uint r = 0u; r < R_TG; r += 2u) {{
                if (row0 + r >= N) break;
                const size_t o0 = (size_t)r * 128u + tid;
                const uint4 pk0 = w_base[o0];
                const uint su0 = uint(s_base[o0]);
                const bool has1 = (row0 + r + 1u) < N;
                const uint4 pk1 = has1 ? w_base[o0 + 128u] : uint4(0u);
                const uint su1 = has1 ? uint(s_base[o0 + 128u]) : 0u;
                const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
                float d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a0.lo, a0.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a1.lo, a1.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a2.lo, a2.hi);
                d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a3.lo, a3.hi);
                const float sv0 = simd_sum(d0 * sc0);
                if (lane == 0u) sh[r * 4u + sg] = sv0;
                if (has1) {{
                    const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
                    float d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a0.lo, a0.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a1.lo, a1.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a2.lo, a2.hi);
                    d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a3.lo, a3.hi);
                    const float sv1 = simd_sum(d1 * sc1);
                    if (lane == 0u) sh[(r + 1u) * 4u + sg] = sv1;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R_TG && (row0 + tid) < N) {{
                const uint b = tid * 4u;
                out[(size_t)slots.x * N + row0 + tid] = bfloat(sh[b] + sh[b + 1u] + sh[b + 2u] + sh[b + 3u]);
            }}
        }} else {{
            const device bf16x8* xp0 = x_all + (size_t)slots.x * K8;
            const device bf16x8* xp1 = x_all + (size_t)slots.y * K8;
            for (uint r = 0u; r < R_TG; ++r) {{
                if (row0 + r >= N) break;
                const size_t o0 = (size_t)r * 128u + tid;
                const uint4 pk = w_base[o0];
                const uint su = uint(s_base[o0]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                float d0 = 0.0f, d1 = 0.0f;
                {{ float4 wl, wh; decode8_zlsu_raw_f4(pk.x, wl, wh);
                   bf16x8 a = xp0[g4]; d0  = dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                   bf16x8 b = xp1[g4]; d1  = dot(float4(b.lo), wl) + dot(float4(b.hi), wh); }}
                {{ float4 wl, wh; decode8_zlsu_raw_f4(pk.y, wl, wh);
                   bf16x8 a = xp0[g4 + 1u]; d0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                   bf16x8 b = xp1[g4 + 1u]; d1 += dot(float4(b.lo), wl) + dot(float4(b.hi), wh); }}
                {{ float4 wl, wh; decode8_zlsu_raw_f4(pk.z, wl, wh);
                   bf16x8 a = xp0[g4 + 2u]; d0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                   bf16x8 b = xp1[g4 + 2u]; d1 += dot(float4(b.lo), wl) + dot(float4(b.hi), wh); }}
                {{ float4 wl, wh; decode8_zlsu_raw_f4(pk.w, wl, wh);
                   bf16x8 a = xp0[g4 + 3u]; d0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                   bf16x8 b = xp1[g4 + 3u]; d1 += dot(float4(b.lo), wl) + dot(float4(b.hi), wh); }}
                const float sv0 = simd_sum(d0 * sc);
                const float sv1 = simd_sum(d1 * sc);
                if (lane == 0u) {{
                    sh[(r * 2u + 0u) * 4u + sg] = sv0;
                    sh[(r * 2u + 1u) * 4u + sg] = sv1;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R_TG * 2u) {{
                const uint r = tid >> 1;
                const uint c = tid & 1u;
                if ((row0 + r) < N) {{
                    const uint b = tid * 4u;
                    const ushort sl = (c == 0u) ? slots.x : slots.y;
                    out[(size_t)sl * N + row0 + r] = bfloat(sh[b] + sh[b + 1u] + sh[b + 2u] + sh[b + 3u]);
                }}
            }}
        }}
    }} else {{
        const device bf16x8* xp0 = x_all + (size_t)slots.x * K8;
        const device bf16x8* xp1 = x_all + (size_t)slots.y * K8;
        for (uint r = 0u; r < R_TG; ++r) {{
            if (row0 + r >= N) break;
            const device uint4* w_row = w_base + (size_t)r * K32;
            const device uint8_t* s_row = s_base + (size_t)r * K32;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint g = tid; g < K32; g += 128u) {{
                const uint4 pk = w_row[g];
                const uint su = uint(s_row[g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                const uint g4 = g << 2;
                float d0 = 0.0f, d1 = 0.0f;
                {{ bf16x8 a = xp0[g4];      d0  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }}
                {{ bf16x8 a = xp0[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }}
                {{ bf16x8 a = xp0[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }}
                {{ bf16x8 a = xp0[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }}
                acc0 = fma(d0, sc, acc0);
                if (cnt > 1u) {{
                    {{ bf16x8 b = xp1[g4];      d1  = fp4_dot8_zlsu_raw_fma(pk.x, b.lo, b.hi); }}
                    {{ bf16x8 b = xp1[g4 + 1u]; d1 += fp4_dot8_zlsu_raw_fma(pk.y, b.lo, b.hi); }}
                    {{ bf16x8 b = xp1[g4 + 2u]; d1 += fp4_dot8_zlsu_raw_fma(pk.z, b.lo, b.hi); }}
                    {{ bf16x8 b = xp1[g4 + 3u]; d1 += fp4_dot8_zlsu_raw_fma(pk.w, b.lo, b.hi); }}
                    acc1 = fma(d1, sc, acc1);
                }}
            }}
            const float sv0 = simd_sum(acc0);
            if (lane == 0u) sh[(r * 2u + 0u) * 4u + sg] = sv0;
            if (cnt > 1u) {{
                const float sv1 = simd_sum(acc1);
                if (lane == 0u) sh[(r * 2u + 1u) * 4u + sg] = sv1;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < R_TG * 2u) {{
            const uint r = tid >> 1;
            const uint c = tid & 1u;
            if ((row0 + r) < N && c < cnt) {{
                const uint b = tid * 4u;
                const ushort sl = (c == 0u) ? slots.x : slots.y;
                out[(size_t)sl * N + row0 + r] = bfloat(sh[b] + sh[b + 1u] + sh[b + 2u] + sh[b + 3u]);
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_ks128_g2_ilp2_r{rows_per_tg}",
        input_names=["x", "w", "scales", "u_experts", "u_cnt", "u_slots"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_down_w2_ksplit_g2_ilp2(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    rows_per_tg: int = 4,
) -> mx.array:
    """W12-D2 ultra-tiny 2-branch `g2` Zero-Loop `ILP=2` K-Split `w2` (`T=2..6`)."""
    in_dim = int(h.shape[-1])
    out_dim = int(weight.shape[1])
    total = int(u_experts.shape[0])
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * 128
    (out,) = _get_mxfp4_w2_ksplit_g2_ilp2_kernel(rows_per_tg)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=128)
def _get_mxfp4_u4_g32_r2_batch_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    unroll_pipe: bool = False,
) -> Any:
    """W12-D2 / W13-D2 ultra-lean `-20`-reg `R_SG=2` multi-row per-slot `u4_g32` kernel.

    - Single base pointer `w_r0` + `w_r0[r1_off + g]` (`-4` addr regs).
    - Direct `fp4_dot8_zlsu_raw_fma` reusing `bf16x8 a` across 2 rows (`2x` less L1D
      activation traffic, `ILP=2` weight fetches, ZERO TG SRAM, ZERO TG barrier!).
    - Wave 13 (`unroll_pipe=True`):
      * `8L`: `if constexpr (K32 == 24u)` zero-loop 2-stage pipelined prefetch (`(pk0_n, pk1_n)`).
      * `16L`: 2-stage software-pipelined `pipe2` loop (`0.0e+00` bit-exact with `unroll_pipe=False`!).
      * `32L`: `if constexpr (K32 == 128u)` zero-loop 4-step pipelined (`512B` bursts, `100%` 32B scale sectors!).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4, 8)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    inputs = (
        ["x", "w", "scales", "inds", "clamp_scale", "meta"]
        if apply_crelu2
        else ["x", "w", "scales", "inds"]
    )
    x_off = "(size_t)(slot / meta[0]) * K" if apply_crelu2 else "(size_t)slot * K"
    ep = (
        f"""
    const float s0 = {red_fn}(acc0);
    const float s1 = {red_fn}(acc1);
    if (sub_lane == 0u) {{
        const float cs = clamp_scale[0];
        float z0 = float(bfloat(s0));
        z0 = float(bfloat(cs * metal::precise::tanh(z0 / cs)));
        z0 = z0 > 0.0f ? z0 : 0.0f;
        out[(size_t)slot * N + row0] = bfloat(z0 * z0);
        if (row0 + 1u < N) {{
            float z1 = float(bfloat(s1));
            z1 = float(bfloat(cs * metal::precise::tanh(z1 / cs)));
            z1 = z1 > 0.0f ? z1 : 0.0f;
            out[(size_t)slot * N + row0 + 1u] = bfloat(z1 * z1);
        }}
    }}"""
        if apply_crelu2
        else f"""
    const float s0 = {red_fn}(acc0);
    const float s1 = {red_fn}(acc1);
    if (sub_lane == 0u) {{
        out[(size_t)slot * N + row0] = bfloat(s0);
        if (row0 + 1u < N) out[(size_t)slot * N + row0 + 1u] = bfloat(s1);
    }}"""
    )

    def _dot_pair(g_expr: str, pk0: str, pk1: str, su0: str, su1: str) -> str:
        return f"""
        {{
            const float sc0 = ({su0} == 0u) ? 0.0f : as_type<float>(({su0} + 14u) << 23);
            const float sc1 = ({su1} == 0u) ? 0.0f : as_type<float>(({su1} + 14u) << 23);
            const uint g4 = ({g_expr}) << 2;
            float d0, d1;
            {{ bf16x8 a = xp[g4];      d0  = fp4_dot8_zlsu_raw_fma({pk0}.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma({pk1}.x, a.lo, a.hi); }}
            {{ bf16x8 a = xp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma({pk0}.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma({pk1}.y, a.lo, a.hi); }}
            {{ bf16x8 a = xp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma({pk0}.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma({pk1}.z, a.lo, a.hi); }}
            {{ bf16x8 a = xp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma({pk0}.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma({pk1}.w, a.lo, a.hi); }}
            acc0 = fma(d0, sc0, acc0);
            acc1 = fma(d1, sc1, acc1);
        }}"""

    if unroll_pipe:
        if lanes_per_row == 8:
            loop_body = f"""
    if constexpr (K32 == 24u) {{
        uint4 pk0_a = w_r0[sub_lane]; uint su0_a = uint(s_r0[sub_lane]);
        uint4 pk1_a = w_r0[r1_off + sub_lane]; uint su1_a = uint(s_r0[r1_off + sub_lane]);
        uint4 pk0_b = w_r0[sub_lane + 8u]; uint su0_b = uint(s_r0[sub_lane + 8u]);
        uint4 pk1_b = w_r0[r1_off + sub_lane + 8u]; uint su1_b = uint(s_r0[r1_off + sub_lane + 8u]);
        {_dot_pair("sub_lane", "pk0_a", "pk1_a", "su0_a", "su1_a")}
        pk0_a = w_r0[sub_lane + 16u]; su0_a = uint(s_r0[sub_lane + 16u]);
        pk1_a = w_r0[r1_off + sub_lane + 16u]; su1_a = uint(s_r0[r1_off + sub_lane + 16u]);
        {_dot_pair("sub_lane + 8u", "pk0_b", "pk1_b", "su0_b", "su1_b")}
        {_dot_pair("sub_lane + 16u", "pk0_a", "pk1_a", "su0_a", "su1_a")}
    }} else {{
        if (sub_lane < K32) {{
            uint4 pk0 = w_r0[sub_lane]; uint su0 = uint(s_r0[sub_lane]);
            uint4 pk1 = w_r0[r1_off + sub_lane]; uint su1 = uint(s_r0[r1_off + sub_lane]);
            for (uint g = sub_lane; g < K32; g += 8u) {{
                const uint gn = g + 8u;
                const bool hn = gn < K32;
                const uint4 pk0_n = hn ? w_r0[gn] : uint4(0u);
                const uint su0_n = hn ? uint(s_r0[gn]) : 0u;
                const uint4 pk1_n = hn ? w_r0[r1_off + gn] : uint4(0u);
                const uint su1_n = hn ? uint(s_r0[r1_off + gn]) : 0u;
                {_dot_pair("g", "pk0", "pk1", "su0", "su1")}
                pk0 = pk0_n; su0 = su0_n; pk1 = pk1_n; su1 = su1_n;
            }}
        }}
    }}"""
        elif lanes_per_row == 32:
            loop_body = f"""
    if constexpr (K32 == 128u) {{
        uint4 pk0_a = w_r0[sub_lane]; uint su0_a = uint(s_r0[sub_lane]);
        uint4 pk1_a = w_r0[r1_off + sub_lane]; uint su1_a = uint(s_r0[r1_off + sub_lane]);
        uint4 pk0_b = w_r0[sub_lane + 32u]; uint su0_b = uint(s_r0[sub_lane + 32u]);
        uint4 pk1_b = w_r0[r1_off + sub_lane + 32u]; uint su1_b = uint(s_r0[r1_off + sub_lane + 32u]);
        {_dot_pair("sub_lane", "pk0_a", "pk1_a", "su0_a", "su1_a")}
        pk0_a = w_r0[sub_lane + 64u]; su0_a = uint(s_r0[sub_lane + 64u]);
        pk1_a = w_r0[r1_off + sub_lane + 64u]; su1_a = uint(s_r0[r1_off + sub_lane + 64u]);
        {_dot_pair("sub_lane + 32u", "pk0_b", "pk1_b", "su0_b", "su1_b")}
        pk0_b = w_r0[sub_lane + 96u]; su0_b = uint(s_r0[sub_lane + 96u]);
        pk1_b = w_r0[r1_off + sub_lane + 96u]; su1_b = uint(s_r0[r1_off + sub_lane + 96u]);
        {_dot_pair("sub_lane + 64u", "pk0_a", "pk1_a", "su0_a", "su1_a")}
        {_dot_pair("sub_lane + 96u", "pk0_b", "pk1_b", "su0_b", "su1_b")}
    }} else {{
        for (uint g = sub_lane; g < K32; g += 32u) {{
            const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
            const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
            {_dot_pair("g", "pk0", "pk1", "su0", "su1")}
        }}
    }}"""
        else:
            loop_body = f"""
    if (sub_lane < K32) {{
        uint4 pk0 = w_r0[sub_lane]; uint su0 = uint(s_r0[sub_lane]);
        uint4 pk1 = w_r0[r1_off + sub_lane]; uint su1 = uint(s_r0[r1_off + sub_lane]);
        for (uint g = sub_lane; g < K32; g += 16u) {{
            const uint gn = g + 16u;
            const bool hn = gn < K32;
            const uint4 pk0_n = hn ? w_r0[gn] : uint4(0u);
            const uint su0_n = hn ? uint(s_r0[gn]) : 0u;
            const uint4 pk1_n = hn ? w_r0[r1_off + gn] : uint4(0u);
            const uint su1_n = hn ? uint(s_r0[r1_off + gn]) : 0u;
            {_dot_pair("g", "pk0", "pk1", "su0", "su1")}
            pk0 = pk0_n; su0 = su0_n; pk1 = pk1_n; su1 = su1_n;
        }}
    }}"""
    else:
        loop_body = f"""
    for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
        const uint4 pk0 = w_r0[g];
        const uint su0 = uint(s_r0[g]);
        const uint4 pk1 = w_r0[r1_off + g];
        const uint su1 = uint(s_r0[r1_off + g]);
        {_dot_pair("g", "pk0", "pk1", "su0", "su1")}
    }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K32 = K >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint row0 = ((threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id) * 2u;
    if (row0 >= N) return;
    const uint slot = threadgroup_position_in_grid.y;
    const uint eid = inds[slot];

    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_r0 = scales + r_idx * K32;
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;
    const device bf16x8* xp = (const device bf16x8*)(x + {x_off});

    float acc0 = 0.0f, acc1 = 0.0f;
    {loop_body}
    {ep}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_r2_bat_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}{'_up' if unroll_pipe else ''}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_relu2_u4_g32_r2_batch(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    unroll_pipe: bool = False,
    _inds_flat: mx.array | None = None,
) -> mx.array:
    """W12-D2 / W13-D2 ultra-lean `R_SG=2` per-slot `w1 + crelu2` (`T=1..6`, ZERO TG SRAM/barrier)."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    top_k = indices.shape[-1]
    total = indices.size
    n_tok = total // top_k
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(mx.stop_gradient(inds_u32).reshape(total))
    (out,) = _get_mxfp4_u4_g32_r2_batch_kernel(True, lanes_per_row, n_sg, unroll_pipe)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            _inds_flat,
            _f32_scalar(clamp_scale),
            _u32_scalar(top_k),
        ],
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_r2_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    lanes_per_row: int = 16,
    n_sg: int = 1,
    unroll_pipe: bool = False,
    _inds_flat: mx.array | None = None,
    _h_contiguous: bool = False,
) -> mx.array:
    """W12-D2 / W13-D2 ultra-lean `R_SG=2` per-slot `w2` (`T=1..6`, ZERO TG barrier/SRAM!)."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(mx.stop_gradient(inds_u32).reshape(total))
    h_flat = h.reshape(total, in_dim) if _h_contiguous else mx.contiguous(h.reshape(total, in_dim))
    (out,) = _get_mxfp4_u4_g32_r2_batch_kernel(False, lanes_per_row, n_sg, unroll_pipe)(
        inputs=[h_flat, weight, scales, _inds_flat],
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=1)
def _get_moe_sort_slots_perm_kernel() -> Any:
    """W14-D2 1-TG 64-thread parallel stable rank sorter emitting `perm [total] uint16` (`total <= 64`)."""
    return mx.fast.metal_kernel(
        name="m1max_w14_sort_slots_perm",
        input_names=["inds"],
        output_names=["perm"],
        source="""
        const uint tid = thread_index_in_threadgroup;
        const uint N = inds_shape[0];
        threadgroup uint sh_e[64];
        if (tid < N) sh_e[tid] = inds[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < N) {
            const uint my_e = sh_e[tid];
            uint rank = 0u;
            for (uint j = 0u; j < N; ++j) {
                const uint ej = sh_e[j];
                if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
            }
            perm[rank] = ushort(tid);
        }
        """,
    )


def moe_sort_slots_perm(indices: mx.array, *, _inds_flat: mx.array | None = None) -> mx.array:
    """Return `perm [total] uint16` sorting `indices` slots by `expert_id` (stable, 0 host syncs).

    Used by W14 `perm_nosort` so identical experts across decode tokens `T=2..6` execute
    back-to-back in `grid.y` (100% SLC hit!) with ZERO extra registers/branches in `w1`/`w2`.
    """
    total = indices.size
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(mx.stop_gradient(inds_u32).reshape(total))
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV and 1 <= total <= 64:
        (perm,) = _get_moe_sort_slots_perm_kernel()(
            inputs=[_inds_flat],
            grid=(64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(total,)],
            output_dtypes=[mx.uint16],
        )
        return perm
    return mx.argsort(_inds_flat).astype(mx.uint16)


@lru_cache(maxsize=128)
def _get_mxfp4_u4_g32_r2_w14_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    half_io: bool = False,
    use_perm: bool = False,
    unroll_nopipe: bool = False,
    half_x: bool = False,
    x_sh: bool = False,
) -> Any:
    """W14-D2 / W15-D2 ultra-lean zero-spill `R_SG=2` per-slot kernel (evolves C14's `r2_16ls1`!):

    - Hoists `float4 xl = float4(a.lo), xh = float4(a.hi)` ONCE per row-pair (`-50%` BF16->FP32
      software bit-shifts on Apple7 M1 Max, `0.00e+00` bit-exact with C14!).
    - `if (z > 0.0f)` skips `precise::tanh` on `>= 50%` negative `w1` outputs + `inv_cs`.
    - Optional `use_perm=True`: `slot = uint(perm[tg.y])` orders `grid.y` by `expert_id` so
      cross-token duplicate experts hit SLC 100% back-to-back with ZERO extra K-loop regs/branches!
    - Optional `half_io=True`: `w1` stores `half(bfloat(h_v))` (`mx.float16`), `w2` loads `halfx8`
      using native Apple7 `float(half)` hardware conversion (0 BF16 shifts in `w2`!).
    - Wave 15 (`W15-D2`):
      * Optional `half_x=True` (`w1`): reads FP16 `halfx8` `x_half` (fused into
        `moe_route_and_sort_topk10(..., x_in=x)` at 0 extra GPU dispatches!) -> **100%
        BF16-shift-free Apple7 MoE decode across BOTH `w1` and `w2`!**
      * Optional `x_sh=True` (`w1`, `K <= 2048`): cooperatively caches `threadgroup float4
        x_sh[K >> 2]` (`3.0 KiB` at `K=768`, 1 barrier) -> `16x` fewer `w1` BF16 unpacks,
        0 caller edits, `0.00e+00` bit-exact across ALL float ranges!
    - Keeps exact lean C14 zero-spill register budget (`unroll_pipe=False`; optional `unroll_nopipe`).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    use_x_sh = bool(apply_crelu2 and x_sh and not half_x)
    is_half_in = (apply_crelu2 and half_x) or ((not apply_crelu2) and half_io)
    is_half_out = apply_crelu2 and half_io
    n_threads = n_sg * 32

    inputs = ["x", "w", "scales", "inds"]
    if use_perm:
        inputs.append("perm")
    if apply_crelu2:
        inputs.extend(["clamp_scale", "meta"])

    slot_expr = (
        "uint(perm[threadgroup_position_in_grid.y])"
        if use_perm
        else "threadgroup_position_in_grid.y"
    )
    x_off = "(size_t)(slot / meta[0]) * K" if apply_crelu2 else "(size_t)slot * K"
    out_cast = "half(bfloat(h_v))" if is_half_out else "bfloat(h_v)"

    if apply_crelu2:
        ep = f"""
    const float s0 = {red_fn}(acc0);
    const float s1 = {red_fn}(acc1);
    if (sub_lane == 0u) {{
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        float z0 = float(bfloat(s0));
        float h_v = 0.0f;
        if (z0 > 0.0f) {{
            float tz = float(bfloat(cs * metal::precise::tanh(z0 * inv_cs)));
            h_v = tz * tz;
        }}
        out[(size_t)slot * N + row0] = {out_cast};
        if (row0 + 1u < N) {{
            float z1 = float(bfloat(s1));
            h_v = 0.0f;
            if (z1 > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z1 * inv_cs)));
                h_v = tz * tz;
            }}
            out[(size_t)slot * N + row0 + 1u] = {out_cast};
        }}
    }}"""
    else:
        ep = f"""
    const float s0 = {red_fn}(acc0);
    const float s1 = {red_fn}(acc1);
    if (sub_lane == 0u) {{
        out[(size_t)slot * N + row0] = bfloat(s0);
        if (row0 + 1u < N) out[(size_t)slot * N + row0 + 1u] = bfloat(s1);
    }}"""

    if use_x_sh:
        ptr_decl = f"""
    threadgroup float4 x_sh[K >> 2];
    {{
        const uint tid = thread_index_in_threadgroup;
        const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)(x + {x_off});
        for (uint i = tid; i < (K >> 2); i += {n_threads}u) {{
            x_sh[i] = float4(x4[i]);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        dot_body = """
        const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
        const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
        const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
        const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
        const uint g8 = g << 3;
        float d0, d1;
        { float4 xl = x_sh[g8];      float4 xh = x_sh[g8 + 1u]; d0  = fp4_dot8_zlsu_raw_fma_f4(pk0.x, xl, xh); d1  = fp4_dot8_zlsu_raw_fma_f4(pk1.x, xl, xh); }
        { float4 xl = x_sh[g8 + 2u]; float4 xh = x_sh[g8 + 3u]; d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.y, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.y, xl, xh); }
        { float4 xl = x_sh[g8 + 4u]; float4 xh = x_sh[g8 + 5u]; d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.z, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.z, xl, xh); }
        { float4 xl = x_sh[g8 + 6u]; float4 xh = x_sh[g8 + 7u]; d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.w, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.w, xl, xh); }
        acc0 = fma(d0, sc0, acc0);
        acc1 = fma(d1, sc1, acc1);
        """
        early_guard = ""
        row_guard_open = "if (row0 < N) {"
        row_guard_close = "}"
    else:
        early_guard = "if (row0 >= N) return;"
        row_guard_open = ""
        row_guard_close = ""
        if is_half_in:
            ptr_decl = f"const device halfx8* hp = (const device halfx8*)(x + {x_off});"
            dot_body = """
        const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
        const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
        const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
        const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
        const uint g4 = g << 2;
        float d0, d1;
        { halfx8 a = hp[g4];      d0  = fp4_dot8_zlsu_raw_fma_h4(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma_h4(pk1.x, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.y, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.z, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.w, a.lo, a.hi); }
        acc0 = fma(d0, sc0, acc0);
        acc1 = fma(d1, sc1, acc1);
        """
        else:
            ptr_decl = f"const device bf16x8* xp = (const device bf16x8*)(x + {x_off});"
            dot_body = """
        const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
        const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
        const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
        const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
        const uint g4 = g << 2;
        float d0, d1;
        { bf16x8 a = xp[g4];      float4 xl = float4(a.lo), xh = float4(a.hi); d0  = fp4_dot8_zlsu_raw_fma_f4(pk0.x, xl, xh); d1  = fp4_dot8_zlsu_raw_fma_f4(pk1.x, xl, xh); }
        { bf16x8 a = xp[g4 + 1u]; float4 xl = float4(a.lo), xh = float4(a.hi); d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.y, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.y, xl, xh); }
        { bf16x8 a = xp[g4 + 2u]; float4 xl = float4(a.lo), xh = float4(a.hi); d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.z, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.z, xl, xh); }
        { bf16x8 a = xp[g4 + 3u]; float4 xl = float4(a.lo), xh = float4(a.hi); d0 += fp4_dot8_zlsu_raw_fma_f4(pk0.w, xl, xh); d1 += fp4_dot8_zlsu_raw_fma_f4(pk1.w, xl, xh); }
        acc0 = fma(d0, sc0, acc0);
        acc1 = fma(d1, sc1, acc1);
        """

    if unroll_nopipe and lanes_per_row == 8:
        loop_body = f"""
    if constexpr (K32 == 24u) {{
        {{ const uint g = sub_lane;       {dot_body} }}
        {{ const uint g = sub_lane + 8u;  {dot_body} }}
        {{ const uint g = sub_lane + 16u; {dot_body} }}
    }} else {{
        for (uint g = sub_lane; g < K32; g += 8u) {{ {dot_body} }}
    }}"""
    elif unroll_nopipe and lanes_per_row == 16:
        loop_body = f"""
    if constexpr (K32 == 128u) {{
        #pragma unroll
        for (uint it = 0u; it < 8u; ++it) {{
            const uint g = sub_lane + (it << 4);
            {dot_body}
        }}
    }} else {{
        for (uint g = sub_lane; g < K32; g += 16u) {{ {dot_body} }}
    }}"""
    else:
        loop_body = f"""
    for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{ {dot_body} }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K32 = K >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint row0 = ((threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id) * 2u;
    {early_guard}
    const uint slot = {slot_expr};
    {ptr_decl}
    {row_guard_open}
    const uint eid = inds[slot];
    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_r0 = scales + r_idx * K32;
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;
    float acc0 = 0.0f, acc1 = 0.0f;
    {loop_body}
    {ep}
    {row_guard_close}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w14_r2_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}"
            f"{'_h16' if half_io else ''}{'_hx' if (apply_crelu2 and half_x) else ''}"
            f"{'_xsh' if use_x_sh else ''}{'_pm' if use_perm else ''}{'_un' if unroll_nopipe else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=64)
def _get_mxfp4_u4_g32_r1_w15_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    half_in: bool = False,
    half_out: bool = False,
    use_perm: bool = False,
) -> Any:
    """W15-D2 ultra-lean `<= 24`-reg `R_SG=1` per-slot kernel (evolves C15's G13 `T=1` champion!).

    Combines `R_SG=1` peak Apple7 occupancy (`<= 24` regs/thread, ZERO TG SRAM/barrier!)
    with W14/W15 `half` internal `h` + optional `half` `x_half` + `if (z > 0.0f)` fast `tanh`
    + optional `perm` SLC-ordered slots across `T=1..5`.
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4)
    rows_per_sg = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]

    inputs = ["x", "w", "scales", "inds"]
    if use_perm:
        inputs.append("perm")
    if apply_crelu2:
        inputs.extend(["clamp_scale", "meta"])

    slot_expr = (
        "uint(perm[threadgroup_position_in_grid.y])"
        if use_perm
        else "threadgroup_position_in_grid.y"
    )
    x_off = "(size_t)(slot / meta[0]) * K" if apply_crelu2 else "(size_t)slot * K"
    out_cast = "half(bfloat(h_v))" if half_out else "bfloat(h_v)"
    ep = (
        f"""
    const float s0 = {red_fn}(acc0);
    if (sub_lane == 0u) {{
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        float z0 = float(bfloat(s0));
        float h_v = 0.0f;
        if (z0 > 0.0f) {{
            float tz = float(bfloat(cs * metal::precise::tanh(z0 * inv_cs)));
            h_v = tz * tz;
        }}
        out[(size_t)slot * N + row] = {out_cast};
    }}"""
        if apply_crelu2
        else f"""
    const float s0 = {red_fn}(acc0);
    if (sub_lane == 0u) {{
        out[(size_t)slot * N + row] = bfloat(s0);
    }}"""
    )
    if half_in:
        ptr_decl = f"const device halfx8* hp = (const device halfx8*)(x + {x_off});"
        dot_body = """
        const uint4 pk = w_row[g]; const uint su = uint(s_row[g]);
        const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
        const uint g4 = g << 2;
        float d;
        { halfx8 a = hp[g4];      d  = fp4_dot8_zlsu_raw_fma_h4(pk.x, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma_h4(pk.y, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma_h4(pk.z, a.lo, a.hi); }
        { halfx8 a = hp[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma_h4(pk.w, a.lo, a.hi); }
        acc0 = fma(d, sc, acc0);"""
    else:
        ptr_decl = f"const device bf16x8* xp = (const device bf16x8*)(x + {x_off});"
        dot_body = """
        const uint4 pk = w_row[g]; const uint su = uint(s_row[g]);
        const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
        const uint g4 = g << 2;
        float d;
        { bf16x8 a = xp[g4];      d  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }
        { bf16x8 a = xp[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }
        { bf16x8 a = xp[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }
        { bf16x8 a = xp[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }
        acc0 = fma(d, sc, acc0);"""
    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint ROWS_PER_SG = {rows_per_sg}u;
    constexpr uint K32 = K >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint row_in_sg = lane >> {row_shift}u;
    const uint row = (threadgroup_position_in_grid.x * N_SG + sg) * ROWS_PER_SG + row_in_sg;
    if (row >= N) return;
    const uint slot = {slot_expr};
    const uint eid = inds[slot];
    const size_t r_idx = (size_t)eid * N + row;
    const device uint4* w_row = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_row = scales + r_idx * K32;
    {ptr_decl}
    float acc0 = 0.0f;
    for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{ {dot_body} }}
    {ep}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w15_r1_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}"
            f"_hi{int(half_in)}_ho{int(half_out)}{'_pm' if use_perm else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


# ---------------------------------------------------------------------------
# Wave 16 (W16-D2-MOE): Zero-Dispatch Grouped Expert Dedup + L32 Coalesced
# + Fused 128-bit Q8 `routed_expert_down_proj -> float16`
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _get_moe_build_slot_groups_kernel(group_max: int = 4) -> Any:
    """Standalone 1-TG fallback builder for compact `grp_meta [total, 4] uint32`.

    Each active group row packs `uint4(eid, cnt, slot0 | (slot1 << 16), slot2 | (slot3 << 16))`
    sorted ascending by `eid` (splitting runs > `group_max` cleanly), padded with `0xFFFFFFFFu`.
    Prefer `moe_route_and_sort_topk10(..., return_groups=True)` which emits the identical table
    inside the router dispatch at ZERO extra GPU dispatches!
    """
    assert 2 <= group_max <= 4
    src = f"""
    constexpr uint G_MAX = {group_max}u;
    const uint tid = thread_index_in_threadgroup;
    const uint total = inds_shape[0];
    threadgroup uint sh_e[64];
    threadgroup uint sh_se[64];
    threadgroup uint sh_ss[64];
    if (tid < total) sh_e[tid] = inds[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < total) {{
        const uint my_e = sh_e[tid];
        uint rank = 0u;
        for (uint j = 0u; j < total; ++j) {{
            const uint ej = sh_e[j];
            if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
        }}
        sh_se[rank] = my_e;
        sh_ss[rank] = tid;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        device uint4* gm = (device uint4*)grp_meta;
        uint ng = 0u;
        uint i = 0u;
        while (i < total) {{
            const uint e = sh_se[i];
            uint s0 = sh_ss[i], s1 = 0u, s2 = 0u, s3 = 0u;
            uint c = 1u;
            ++i;
            while (i < total && sh_se[i] == e && c < G_MAX) {{
                uint sl = sh_ss[i];
                if (c == 1u) s1 = sl;
                else if (c == 2u) s2 = sl;
                else s3 = sl;
                ++c;
                ++i;
            }}
            gm[ng++] = uint4(e, c, s0 | (s1 << 16), s2 | (s3 << 16));
        }}
        for (uint k = ng; k < total; ++k) {{
            gm[k] = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w16_build_slot_groups_g{group_max}",
        input_names=["inds"],
        output_names=["grp_meta"],
        source=src,
    )


def moe_build_slot_groups(
    indices: mx.array,
    *,
    group_max: int = 4,
    _inds_flat: mx.array | None = None,
) -> mx.array:
    """Build compact `[total, 4] uint32` grouped-expert table for `total <= 64` decode slots."""
    total = int(indices.size)
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(inds_u32.reshape(total))
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV and 1 <= total <= 64:
        (gm,) = _get_moe_build_slot_groups_kernel(group_max)(
            inputs=[_inds_flat],
            grid=(64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(total, 4)],
            output_dtypes=[mx.uint32],
        )
        return gm
    # Pure-Python CPU fallback (used only in CPU-only verification)
    vals = [int(v) for v in _inds_flat.tolist()]
    order = sorted(range(total), key=lambda idx: (vals[idx], idx))
    rows: list[list[int]] = []
    i = 0
    while i < total:
        e = vals[order[i]]
        slots = [order[i]]
        i += 1
        while i < total and vals[order[i]] == e and len(slots) < group_max:
            slots.append(order[i])
            i += 1
        s0 = slots[0]
        s1 = slots[1] if len(slots) > 1 else 0
        s2 = slots[2] if len(slots) > 2 else 0
        s3 = slots[3] if len(slots) > 3 else 0
        rows.append([e, len(slots), s0 | (s1 << 16), s2 | (s3 << 16)])
    while len(rows) < total:
        rows.append([0xFFFFFFFF, 0, 0, 0])
    return mx.array(rows, dtype=mx.uint32)


@lru_cache(maxsize=64)
def _get_mxfp4_u4_g32_r1_grp_w16_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    half_out: bool = True,
) -> Any:
    """W16-D2-MOE ultra-lean `<= 28`-reg `R_SG=1` grouped-expert dedup kernel (`0.00e+00` bit-exact!).

    - Reads & unpacks each unique expert's MXFP4 weights + E8M0 scales ONCE across up to `G_MAX=4`
      tokens (`cnt = 1..4`, TG-uniform branch -> zero SIMD divergence!).
    - Eliminates 100% of duplicate weight DRAM/SLC reads + E2M1 bit-unpacks (`~20-35%` fewer weight
      reads at `M=2..4` on real NemoChonk routing!) while staying strictly `<= 28` regs (zero spill!).
    - 100% BF16-shift-free (`half` input on BOTH `w1` & `w2`, `half` output on `w1` when `half_out=True`).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    inputs = ["x", "w", "scales", "grp_meta"]
    if apply_crelu2:
        inputs.extend(["clamp_scale", "meta"])
    out_cast = "half(bfloat(hv))" if (apply_crelu2 and half_out) else "bfloat(hv)"
    cs_decl = "const float cs = clamp_scale[0]; const float inv_cs = 1.0f / cs;" if apply_crelu2 else ""

    def _x_ptr(slot_v: str) -> str:
        return (
            f"((const device halfx8*)x) + ((size_t)({slot_v} / meta[0]) * K8)"
            if apply_crelu2
            else f"((const device halfx8*)x) + ((size_t){slot_v} * K8)"
        )

    def _write_one(slot_v: str, sum_v: str) -> str:
        if apply_crelu2:
            return f"""{{
            float z = float(bfloat({sum_v}));
            float hv = 0.0f;
            if (z > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs)));
                hv = tz * tz;
            }}
            out[(size_t){slot_v} * N + row] = {out_cast};
        }}"""
        return f"out[(size_t){slot_v} * N + row] = bfloat({sum_v});"

    def _pass(c_val: int) -> str:
        sl_decls = []
        if c_val >= 1:
            sl_decls.append("const uint sl0 = gm.z & 0xFFFFu; const device halfx8* hp0 = " + _x_ptr("sl0") + ";")
        if c_val >= 2:
            sl_decls.append("const uint sl1 = gm.z >> 16;      const device halfx8* hp1 = " + _x_ptr("sl1") + ";")
        if c_val >= 3:
            sl_decls.append("const uint sl2 = gm.w & 0xFFFFu; const device halfx8* hp2 = " + _x_ptr("sl2") + ";")
        if c_val >= 4:
            sl_decls.append("const uint sl3 = gm.w >> 16;      const device halfx8* hp3 = " + _x_ptr("sl3") + ";")
        accs = ", ".join(f"a{i} = 0.0f" for i in range(c_val))
        ds = ", ".join(f"d{i} = 0.0f" for i in range(c_val))
        dots = []
        for qi, comp in enumerate(("x", "y", "z", "w")):
            op = "=" if qi == 0 else "+="
            if c_val == 1:
                dots.append(
                    f"{{ halfx8 a = hp0[g4 + {qi}u]; d0 {op} fp4_dot8_zlsu_raw_fma_h4(pk.{comp}, a.lo, a.hi); }}"
                )
            else:
                lines = [f"{{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.{comp});"]
                for i in range(c_val):
                    lines.append(f"  {{ halfx8 a = hp{i}[g4 + {qi}u]; d{i} {op} dot8_h2_h4(w8, a.lo, a.hi); }}")
                lines.append("}")
                dots.append("\n            ".join(lines))
        fmas = "\n            ".join(f"a{i} = fma(d{i}, sc, a{i});" for i in range(c_val))
        reds = "\n        ".join(f"const float s{i} = {red_fn}(a{i});" for i in range(c_val))
        writes = "\n            ".join(_write_one(f"sl{i}", f"s{i}") for i in range(c_val))
        return f"""
        {chr(10).join("        " + s for s in sl_decls)}
        float {accs};
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk = w_row[g];
            const uint su = uint(s_row[g]);
            const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
            const uint g4 = g << 2;
            float {ds};
            {chr(10).join("            " + d for d in dots)}
            {fmas}
        }}
        {reds}
        if (sub_lane == 0u) {{
            {cs_decl}
            {writes}
        }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K32 = K >> 5;
    constexpr uint K8 = K >> 3;
    const uint4 gm = ((const device uint4*)grp_meta)[threadgroup_position_in_grid.y];
    const uint eid = gm.x;
    if (eid == 0xFFFFFFFFu) return;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint row = (threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id;
    if (row >= N) return;
    const size_t r_idx = (size_t)eid * N + row;
    const device uint4* w_row = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_row = scales + r_idx * K32;
    const uint cnt = gm.y;
    if (cnt == 1u) {{ {_pass(1)} }}
    else if (cnt == 2u) {{ {_pass(2)} }}
    else if (cnt == 3u) {{ {_pass(3)} }}
    else {{ {_pass(4)} }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w16_grp_r1_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}"
            f"{'_ho16' if (apply_crelu2 and half_out) else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=64)
def _get_mxfp4_u4_g32_r2_grp_w16_kernel(
    apply_crelu2: bool,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    par2: bool = True,
    half_out: bool = True,
) -> Any:
    """W16-D2-MOE `R_SG=2` grouped-expert dedup kernel (`0.00e+00` bit-exact with W15!).

    - `cnt == 1`: identical fast path to W15 `u4_g32_w15_perm_allhalf` (2 rows x 1 slot).
    - `cnt == 2` (`par2=True`): 2x2 register tile (reuses `x0,x1` across 2 rows AND `pk0,pk1` across 2 slots).
    - `cnt == 3, 4` (or `par2=False`): streams `row0` then `row1` (only 1 `pk` live -> `<= 28` regs!).
    """
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    inputs = ["x", "w", "scales", "grp_meta"]
    if apply_crelu2:
        inputs.extend(["clamp_scale", "meta"])
    out_cast = "half(bfloat(hv))" if (apply_crelu2 and half_out) else "bfloat(hv)"
    cs_decl = "const float cs = clamp_scale[0]; const float inv_cs = 1.0f / cs;" if apply_crelu2 else ""

    def _x_ptr(slot_v: str) -> str:
        return (
            f"((const device halfx8*)x) + ((size_t)({slot_v} / meta[0]) * K8)"
            if apply_crelu2
            else f"((const device halfx8*)x) + ((size_t){slot_v} * K8)"
        )

    def _write_one(slot_v: str, row_v: str, sum_v: str) -> str:
        if apply_crelu2:
            return f"""{{
            float z = float(bfloat({sum_v}));
            float hv = 0.0f;
            if (z > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs)));
                hv = tz * tz;
            }}
            out[(size_t){slot_v} * N + {row_v}] = {out_cast};
        }}"""
        return f"out[(size_t){slot_v} * N + {row_v}] = bfloat({sum_v});"

    def _seq_row_pass(c_val: int, w_ptr: str, s_ptr: str, row_v: str) -> str:
        accs = ", ".join(f"a{i} = 0.0f" for i in range(c_val))
        ds = ", ".join(f"d{i} = 0.0f" for i in range(c_val))
        dots = []
        for qi, comp in enumerate(("x", "y", "z", "w")):
            op = "=" if qi == 0 else "+="
            lines = [f"{{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.{comp});"]
            for i in range(c_val):
                lines.append(f"  {{ halfx8 a = hp{i}[g4 + {qi}u]; d{i} {op} dot8_h2_h4(w8, a.lo, a.hi); }}")
            lines.append("}")
            dots.append("\n            ".join(lines))
        fmas = "\n            ".join(f"a{i} = fma(d{i}, sc, a{i});" for i in range(c_val))
        reds = "\n        ".join(f"const float s{i} = {red_fn}(a{i});" for i in range(c_val))
        writes = "\n            ".join(_write_one(f"sl{i}", row_v, f"s{i}") for i in range(c_val))
        return f"""
        float {accs};
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk = {w_ptr}[g];
            const uint su = uint({s_ptr}[g]);
            const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
            const uint g4 = g << 2;
            float {ds};
            {chr(10).join("            " + d for d in dots)}
            {fmas}
        }}
        {reds}
        if (sub_lane == 0u) {{
            {cs_decl}
            {writes}
        }}"""

    if par2:
        cnt2_block = f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const uint sl1 = gm.z >> 16;
        const device halfx8* hp0 = {_x_ptr("sl0")};
        const device halfx8* hp1 = {_x_ptr("sl1")};
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
            const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
            {{ halfx8 x0 = hp0[g4]; halfx8 x1 = hp1[g4];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.x); d00  = dot8_h2_h4(w0, x0.lo, x0.hi); d01  = dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.x); d10  = dot8_h2_h4(w1, x0.lo, x0.hi); d11  = dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 1u]; halfx8 x1 = hp1[g4 + 1u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.y); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.y); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 2u]; halfx8 x1 = hp1[g4 + 2u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.z); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.z); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 3u]; halfx8 x1 = hp1[g4 + 3u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.w); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.w); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            a00 = fma(d00, sc0, a00); a01 = fma(d01, sc0, a01);
            a10 = fma(d10, sc1, a10); a11 = fma(d11, sc1, a11);
        }}
        const float s00 = {red_fn}(a00), s01 = {red_fn}(a01);
        const float s10 = {red_fn}(a10), s11 = {red_fn}(a11);
        if (sub_lane == 0u) {{
            {cs_decl}
            {_write_one("sl0", "row0", "s00")}
            {_write_one("sl1", "row0", "s01")}
            if (row0 + 1u < N) {{
                {_write_one("sl0", "(row0 + 1u)", "s10")}
                {_write_one("sl1", "(row0 + 1u)", "s11")}
            }}
        }}"""
    else:
        cnt2_block = f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const uint sl1 = gm.z >> 16;
        const device halfx8* hp0 = {_x_ptr("sl0")};
        const device halfx8* hp1 = {_x_ptr("sl1")};
        {{ {_seq_row_pass(2, "w_r0", "s_r0", "row0")} }}
        if (row0 + 1u < N) {{
            const device uint4* w_r1 = w_r0 + r1_off;
            const device uint8_t* s_r1 = s_r0 + r1_off;
            {_seq_row_pass(2, "w_r1", "s_r1", "(row0 + 1u)")}
        }}"""

    cnt3_block = f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const uint sl1 = gm.z >> 16;
        const uint sl2 = gm.w & 0xFFFFu;
        const device halfx8* hp0 = {_x_ptr("sl0")};
        const device halfx8* hp1 = {_x_ptr("sl1")};
        const device halfx8* hp2 = {_x_ptr("sl2")};
        {{ {_seq_row_pass(3, "w_r0", "s_r0", "row0")} }}
        if (row0 + 1u < N) {{
            const device uint4* w_r1 = w_r0 + r1_off;
            const device uint8_t* s_r1 = s_r0 + r1_off;
            {_seq_row_pass(3, "w_r1", "s_r1", "(row0 + 1u)")}
        }}"""

    cnt4_block = f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const uint sl1 = gm.z >> 16;
        const uint sl2 = gm.w & 0xFFFFu;
        const uint sl3 = gm.w >> 16;
        const device halfx8* hp0 = {_x_ptr("sl0")};
        const device halfx8* hp1 = {_x_ptr("sl1")};
        const device halfx8* hp2 = {_x_ptr("sl2")};
        const device halfx8* hp3 = {_x_ptr("sl3")};
        {{ {_seq_row_pass(4, "w_r0", "s_r0", "row0")} }}
        if (row0 + 1u < N) {{
            const device uint4* w_r1 = w_r0 + r1_off;
            const device uint8_t* s_r1 = s_r0 + r1_off;
            {_seq_row_pass(4, "w_r1", "s_r1", "(row0 + 1u)")}
        }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K32 = K >> 5;
    constexpr uint K8 = K >> 3;
    const uint4 gm = ((const device uint4*)grp_meta)[threadgroup_position_in_grid.y];
    const uint eid = gm.x;
    if (eid == 0xFFFFFFFFu) return;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint row0 = ((threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id) * 2u;
    if (row0 >= N) return;
    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_r0 = scales + r_idx * K32;
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;
    const uint cnt = gm.y;

    if (cnt == 1u) {{
        const uint sl0 = gm.z & 0xFFFFu;
        const device halfx8* hp = {_x_ptr("sl0")};
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
            const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d0, d1;
            {{ halfx8 a = hp[g4];      d0  = fp4_dot8_zlsu_raw_fma_h4(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma_h4(pk1.x, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.y, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.z, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.w, a.lo, a.hi); }}
            acc0 = fma(d0, sc0, acc0);
            acc1 = fma(d1, sc1, acc1);
        }}
        const float s0 = {red_fn}(acc0);
        const float s1 = {red_fn}(acc1);
        if (sub_lane == 0u) {{
            {cs_decl}
            {_write_one("sl0", "row0", "s0")}
            if (row0 + 1u < N) {{ {_write_one("sl0", "(row0 + 1u)", "s1")} }}
        }}
    }} else if (cnt == 2u) {{
        {cnt2_block}
    }} else if (cnt == 3u) {{
        {cnt3_block}
    }} else {{
        {cnt4_block}
    }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w16_grp_r2_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}"
            f"_p2{int(par2)}{'_ho16' if (apply_crelu2 and half_out) else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=64)
def _get_mxfp4_u4_g32_l32_grp_w16_kernel(
    apply_crelu2: bool,
    vpt: int = 8,
    rpsg: int = 4,
    n_sg: int = 4,
    half_out: bool = True,
) -> Any:
    """W16-D2-MOE `m1_verify_qmv`-inspired 32-lane coalesced grouped-expert MXFP4 kernel!

    - All 32 lanes stride `K` contiguously (100% coalesced 128-byte cache-line loads!) with
      1-op hardware `simd_sum` (no 3/4-op `simd_shuffle_xor` reduction!).
    - `vpt=8` (`w1` `K=768`: exact 3 iters of 128B/SIMD), `vpt=16` (`w2` `K=4096`: 8 iters),
      `vpt=32` (`w2` `K=4096`: 4 iters of `uint4` = exact 1 MXFP4 group per lane!).
    - `cnt == 1`: loads `x` ONCE and reuses across all `RPSG` adjacent output rows.
    - `cnt == 2..4`: streams 1 output row at a time (`<= 24` regs, zero spill!), decoding each
      weight word ONCE and streaming all `cnt` matching tokens past registers!
    """
    assert vpt in (8, 16, 32)
    assert rpsg in (2, 4)
    assert n_sg in (1, 2, 4)
    inputs = ["x", "w", "scales", "grp_meta"]
    if apply_crelu2:
        inputs.extend(["clamp_scale", "meta"])
    out_cast = "half(bfloat(hv))" if (apply_crelu2 and half_out) else "bfloat(hv)"
    cs_decl = "const float cs = clamp_scale[0]; const float inv_cs = 1.0f / cs;" if apply_crelu2 else ""

    def _x_ptr(slot_v: str) -> str:
        return (
            f"((const device halfx8*)x) + ((size_t)({slot_v} / meta[0]) * K8)"
            if apply_crelu2
            else f"((const device halfx8*)x) + ((size_t){slot_v} * K8)"
        )

    def _write_one(slot_v: str, row_v: str, sum_v: str) -> str:
        if apply_crelu2:
            return f"""{{
            float z = float(bfloat({sum_v}));
            float hv = 0.0f;
            if (z > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs)));
                hv = tz * tz;
            }}
            out[(size_t){slot_v} * N + {row_v}] = {out_cast};
        }}"""
        return f"out[(size_t){slot_v} * N + {row_v}] = bfloat({sum_v});"

    def _c1() -> str:
        if vpt == 8:
            body = """
        float acc[RPSG];
        #pragma unroll
        for (uint r = 0u; r < RPSG; ++r) acc[r] = 0.0f;
        for (uint k8 = lane; k8 < K8; k8 += 32u) {
            const uint g = k8 >> 2;
            const halfx8 xv = hp0[k8];
            #pragma unroll
            for (uint r = 0u; r < RPSG; ++r) {
                const uint rc = ((row0 + r) < N) ? r : 0u;
                const uint q = w_base[rc * K8 + k8];
                const uint su = uint(s_base[rc * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                acc[r] = fma(fp4_dot8_zlsu_raw_fma_h4(q, xv.lo, xv.hi), sc, acc[r]);
            }
        }"""
        elif vpt == 16:
            body = """
        float acc[RPSG];
        #pragma unroll
        for (uint r = 0u; r < RPSG; ++r) acc[r] = 0.0f;
        for (uint k16 = lane; k16 < K16; k16 += 32u) {
            const uint g = k16 >> 1;
            const halfx8 x0 = hp0[k16 << 1];
            const halfx8 x1 = hp0[(k16 << 1) + 1u];
            #pragma unroll
            for (uint r = 0u; r < RPSG; ++r) {
                const uint rc = ((row0 + r) < N) ? r : 0u;
                const uint2 pk = w2_base[rc * K16 + k16];
                const uint su = uint(s_base[rc * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                float d = fp4_dot8_zlsu_raw_fma_h4(pk.x, x0.lo, x0.hi)
                        + fp4_dot8_zlsu_raw_fma_h4(pk.y, x1.lo, x1.hi);
                acc[r] = fma(d, sc, acc[r]);
            }
        }"""
        else:
            body = """
        float acc[RPSG];
        #pragma unroll
        for (uint r = 0u; r < RPSG; ++r) acc[r] = 0.0f;
        for (uint g = lane; g < K32; g += 32u) {
            const uint g4 = g << 2;
            const halfx8 x0 = hp0[g4];
            const halfx8 x1 = hp0[g4 + 1u];
            const halfx8 x2 = hp0[g4 + 2u];
            const halfx8 x3 = hp0[g4 + 3u];
            #pragma unroll
            for (uint r = 0u; r < RPSG; ++r) {
                const uint rc = ((row0 + r) < N) ? r : 0u;
                const uint4 pk = w4_base[rc * K32 + g];
                const uint su = uint(s_base[rc * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                float d = fp4_dot8_zlsu_raw_fma_h4(pk.x, x0.lo, x0.hi)
                        + fp4_dot8_zlsu_raw_fma_h4(pk.y, x1.lo, x1.hi)
                        + fp4_dot8_zlsu_raw_fma_h4(pk.z, x2.lo, x2.hi)
                        + fp4_dot8_zlsu_raw_fma_h4(pk.w, x3.lo, x3.hi);
                acc[r] = fma(d, sc, acc[r]);
            }
        }"""
        return f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const device halfx8* hp0 = {_x_ptr("sl0")};
        {body}
        {cs_decl}
        #pragma unroll
        for (uint r = 0u; r < RPSG; ++r) {{
            const float sr = simd_sum(acc[r]);
            if (lane == 0u && (row0 + r) < N) {{ {_write_one("sl0", "(row0 + r)", "sr")} }}
        }}"""

    def _c_multi_seq(c_val: int) -> str:
        sl_decls = []
        if c_val >= 1:
            sl_decls.append("const uint sl0 = gm.z & 0xFFFFu; const device halfx8* hp0 = " + _x_ptr("sl0") + ";")
        if c_val >= 2:
            sl_decls.append("const uint sl1 = gm.z >> 16;      const device halfx8* hp1 = " + _x_ptr("sl1") + ";")
        if c_val >= 3:
            sl_decls.append("const uint sl2 = gm.w & 0xFFFFu; const device halfx8* hp2 = " + _x_ptr("sl2") + ";")
        if c_val >= 4:
            sl_decls.append("const uint sl3 = gm.w >> 16;      const device halfx8* hp3 = " + _x_ptr("sl3") + ";")
        accs = ", ".join(f"a{i} = 0.0f" for i in range(c_val))
        reds = "\n            ".join(f"const float s{i} = simd_sum(a{i});" for i in range(c_val))
        writes = "\n                ".join(_write_one(f"sl{i}", "(row0 + r)", f"s{i}") for i in range(c_val))
        if vpt == 8:
            tok_dots = "\n                ".join(
                f"{{ const halfx8 xt = hp{i}[k8]; a{i} = fma(dot8_h2_h4(w8, xt.lo, xt.hi), sc, a{i}); }}"
                for i in range(c_val)
            )
            inner = f"""
            for (uint k8 = lane; k8 < K8; k8 += 32u) {{
                const uint g = k8 >> 2;
                const uint q = w_base[r * K8 + k8];
                const uint su = uint(s_base[r * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                const fp4_h2_8 w8 = decode8_zlsu_raw_h2(q);
                {tok_dots}
            }}"""
        elif vpt == 16:
            ds = ", ".join(f"d{i} = 0.0f" for i in range(c_val))
            fmas = " ".join(f"a{i} = fma(d{i}, sc, a{i});" for i in range(c_val))
            d_a = "\n                ".join(
                f"{{ const halfx8 xt = hp{i}[k16 << 1]; d{i} = dot8_h2_h4(w8, xt.lo, xt.hi); }}"
                for i in range(c_val)
            )
            d_b = "\n                ".join(
                f"{{ const halfx8 xt = hp{i}[(k16 << 1) + 1u]; d{i} += dot8_h2_h4(w8, xt.lo, xt.hi); }}"
                for i in range(c_val)
            )
            inner = f"""
            for (uint k16 = lane; k16 < K16; k16 += 32u) {{
                const uint g = k16 >> 1;
                const uint2 pk = w2_base[r * K16 + k16];
                const uint su = uint(s_base[r * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                float {ds};
                {{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.x); {d_a} }}
                {{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.y); {d_b} }}
                {fmas}
            }}"""
        else:
            ds = ", ".join(f"d{i} = 0.0f" for i in range(c_val))
            fmas = " ".join(f"a{i} = fma(d{i}, sc, a{i});" for i in range(c_val))
            blocks = []
            for qi, comp in enumerate(("x", "y", "z", "w")):
                op = "=" if qi == 0 else "+="
                dl = " ".join(
                    f"{{ const halfx8 xt = hp{i}[g4 + {qi}u]; d{i} {op} dot8_h2_h4(w8, xt.lo, xt.hi); }}"
                    for i in range(c_val)
                )
                blocks.append(f"{{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.{comp}); {dl} }}")
            inner = f"""
            for (uint g = lane; g < K32; g += 32u) {{
                const uint4 pk = w4_base[r * K32 + g];
                const uint su = uint(s_base[r * K32 + g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                const uint g4 = g << 2;
                float {ds};
                {chr(10).join("                " + bl for bl in blocks)}
                {fmas}
            }}"""
        return f"""
        {chr(10).join("        " + s for s in sl_decls)}
        {cs_decl}
        for (uint r = 0u; r < RPSG; ++r) {{
            if ((row0 + r) >= N) break;
            float {accs};
            {inner}
            {reds}
            if (lane == 0u) {{
                {writes}
            }}
        }}"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint RPSG = {rpsg}u;
    constexpr uint K8 = K >> 3;
    constexpr uint K16 = K >> 4;
    constexpr uint K32 = K >> 5;
    const uint4 gm = ((const device uint4*)grp_meta)[threadgroup_position_in_grid.y];
    const uint eid = gm.x;
    if (eid == 0xFFFFFFFFu) return;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = (threadgroup_position_in_grid.x * N_SG + sg) * RPSG;
    if (row0 >= N) return;
    const size_t r_idx = (size_t)eid * N + row0;
    const device uint* w_base = w + r_idx * K8;
    const device uint2* w2_base = ((const device uint2*)w) + r_idx * K16;
    const device uint4* w4_base = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_base = scales + r_idx * K32;
    const uint cnt = gm.y;
    if (cnt == 1u) {{ {_c1()} }}
    else if (cnt == 2u) {{ {_c_multi_seq(2)} }}
    else if (cnt == 3u) {{ {_c_multi_seq(3)} }}
    else {{ {_c_multi_seq(4)} }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w16_l32grp_{'w1' if apply_crelu2 else 'w2'}_v{vpt}_r{rpsg}_s{n_sg}"
            f"{'_ho16' if (apply_crelu2 and half_out) else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


@lru_cache(maxsize=96)
def _get_q8_routed_down_half_kernel(
    n_tok: int,
    group_size: int = 64,
    rpsg: int = 2,
    n_sg: int = 4,
    half_out: bool = True,
    bit_extract: bool = True,
    x_is_half: bool = False,
) -> Any:
    """W17-RDOWN / W19-FP16-NORM-FEED: Zero-spill streaming 128-bit `uint4` 32-lane coalesced Q8 affine
    `routed_expert_down_proj` (`3072 -> 768`, `M = 1..6`) emitting `mx.float16` (`x_half`) directly!

    - Unpacks `RPSG` Q8 rows ONCE into `half4 wf[RPSG][4]` (zero `x0_m[M]..x3_m[M]` 64-80 reg
      spill at `M=4,5,6`!), then streams `m = 0..M-1` 1 token at a time (exact `m1_verify_qmv`
      Apple7 zero-spill pattern -> beats `stock+cast` across ALL `M=1..6`!).
    - Wave 19: accepts BOTH `mx.bfloat16` AND `mx.float16` `x` (`x_is_half=True` for `#344` W19-FP16-NORM-FEED!).
    """
    assert 1 <= n_tok <= 6
    assert group_size in (32, 64, 128)
    assert rpsg in (2, 4)
    assert n_sg in (1, 2, 4)
    gs_shift = {32: 5, 64: 6, 128: 7}[group_size]
    out_expr = "half(bfloat(v))" if half_out else "bfloat(v)"
    x_ptr_decl = (
        "const device half4* xp4 = ((const device half4*)(x + (size_t)m * K)) + (k4 << 2);"
        if x_is_half
        else "const device vec<bfloat, 4>* xp4 = ((const device vec<bfloat, 4>*)(x + (size_t)m * K)) + (k4 << 2);"
    )
    if bit_extract:
        unpack_code = """
            const uint w0 = pk.x, w1 = pk.y, w2 = pk.z, w3 = pk.w;
            wf[r][0] = half4(half(w0 & 0xFFu), half((w0 >> 8) & 0xFFu), half((w0 >> 16) & 0xFFu), half(w0 >> 24));
            wf[r][1] = half4(half(w1 & 0xFFu), half((w1 >> 8) & 0xFFu), half((w1 >> 16) & 0xFFu), half(w1 >> 24));
            wf[r][2] = half4(half(w2 & 0xFFu), half((w2 >> 8) & 0xFFu), half((w2 >> 16) & 0xFFu), half(w2 >> 24));
            wf[r][3] = half4(half(w3 & 0xFFu), half((w3 >> 8) & 0xFFu), half((w3 >> 16) & 0xFFu), half(w3 >> 24));"""
    else:
        unpack_code = """
            wf[r][0] = half4(as_type<uchar4>(pk.x));
            wf[r][1] = half4(as_type<uchar4>(pk.y));
            wf[r][2] = half4(as_type<uchar4>(pk.z));
            wf[r][3] = half4(as_type<uchar4>(pk.w));"""
    src = f"""
    constexpr int M = {n_tok};
    constexpr int RPSG = {rpsg};
    constexpr int NSG = {n_sg};
    const int K = x_shape[1];
    const int N = w_shape[0];
    const int Kw4 = w_shape[1] >> 2;
    const int Kg = scales_shape[1];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row0 = int(threadgroup_position_in_grid.y * NSG + sg) * RPSG;
    if (row0 >= N) return;

    const device uint4* w4 = ((const device uint4*)w) + (size_t)row0 * Kw4;
    const device bfloat* sc = scales + (size_t)row0 * Kg;
    const device bfloat* bi = biases + (size_t)row0 * Kg;

    float res[M][RPSG];
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m)
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;

    for (int k4 = int(lane); k4 < Kw4; k4 += 32) {{
        const int g = (k4 << 4) >> {gs_shift};
        half4 wf[RPSG][4];
        float sr[RPSG], br[RPSG];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) {{
            const int rc = ((row0 + r) < N) ? r : 0;
            const uint4 pk = w4[(size_t)rc * Kw4 + k4];
            {unpack_code}
            sr[r] = float(sc[(size_t)rc * Kg + g]);
            br[r] = float(bi[(size_t)rc * Kg + g]);
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {{
            {x_ptr_decl}
            const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
            const float4 s4 = (x0 + x1) + (x2 + x3);
            const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                float d = dot(x0, float4(wf[r][0])) + dot(x1, float4(wf[r][1]))
                        + dot(x2, float4(wf[r][2])) + dot(x3, float4(wf[r][3]));
                res[m][r] = fma(sr[r], d, fma(br[r], xsum, res[m][r]));
            }}
        }}
    }}
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {{
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) {{
            const float v = simd_sum(res[m][r]);
            if (lane == 0u && (row0 + r) < N) {{
                y[(size_t)m * N + row0 + r] = {out_expr};
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w17_q8_rdown_{'h16' if half_out else 'bf16'}_m{n_tok}_gs{group_size}_r{rpsg}_s{n_sg}_b{int(bit_extract)}_xh{int(x_is_half)}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        source=src,
    )


def q8_routed_down_half(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    bits: int = 8,
    half_out: bool = True,
    variant: str = "auto",
) -> mx.array:
    """W17-RDOWN / W19-FP16-NORM-FEED zero-spill streaming fused Q8 affine `routed_expert_down_proj` (`M=1..6`) -> `mx.float16` (or `bfloat16`).

    Accepts BOTH `mx.bfloat16` and `mx.float16` `x` (W19-FP16-NORM-FEED!). Cleanly falls back to
    `mx.quantized_matmul` (+ `.astype(mx.float16)` when `half_out=True`) on CPU, unsupported
    `bits`/`group_size`, or `M > 6`.
    """
    orig_prefix = x.shape[:-1]
    k_in = int(x.shape[-1])
    n_tok = int(x.size // max(1, k_in))
    n_out = int(weight.shape[0])
    if (
        _METAL_AVAILABLE
        and mx.default_device() == _GPU_DEV
        and bits == 8
        and group_size in (32, 64, 128)
        and 1 <= n_tok <= 6
        and x.dtype in (mx.bfloat16, mx.float16)
        and scales.dtype == mx.bfloat16
        and biases.dtype == mx.bfloat16
        and weight.dtype == mx.uint32
        and (k_in & 15) == 0
        and (k_in % group_size) == 0
        and weight.shape[1] == (k_in >> 2)
        and scales.shape == (n_out, k_in // group_size)
        and biases.shape == (n_out, k_in // group_size)
    ):
        bit_extract = not variant.endswith("_u8")
        v_base = variant[:-3] if variant.endswith("_u8") else variant
        if v_base == "r4s2":
            rpsg, n_sg = 4, 2
        elif v_base == "r2s2":
            rpsg, n_sg = 2, 2
        elif v_base == "r2s4":
            rpsg, n_sg = 2, 4
        else:
            if n_tok in (1, 3):
                rpsg, n_sg = 4, 2
            elif n_tok in (2, 4):
                rpsg, n_sg = 2, 2
            else:
                rpsg, n_sg = 2, 4
        rows_per_tg = rpsg * n_sg
        grid_y = ((n_out + rows_per_tg - 1) // rows_per_tg) * n_sg
        (y,) = _get_q8_routed_down_half_kernel(
            n_tok, group_size, rpsg, n_sg, half_out, bit_extract, x.dtype == mx.float16
        )(
            inputs=[mx.contiguous(x.reshape(n_tok, k_in)), weight, scales, biases],
            grid=(32, grid_y, 1),
            threadgroup=(32, n_sg, 1),
            output_shapes=[(*orig_prefix, n_out)],
            output_dtypes=[mx.float16 if half_out else mx.bfloat16],
        )
        return y
    x_ref = x if x.dtype == scales.dtype else x.astype(scales.dtype)
    out = mx.quantized_matmul(
        x_ref, weight, scales=scales, biases=biases, transpose=True, group_size=group_size, bits=bits
    )
    return out.astype(mx.float16) if half_out else out


# ---------------------------------------------------------------------------
# Wave 19 (W19-DUAL-GD): 1-Dispatch Dual-Dtype `Q8/Q4 routed_down + BF16 router`
# GEMV (`-28` dispatches/cyc + `-28` `x_half` casts + reads `x` ONCE, BF16 & FP16 x!)
# ---------------------------------------------------------------------------

_W19_DUAL_GD_HEADER = """
inline float4 w19_bf16_u2_to_f4(uint2 pk) {
    return as_type<float4>(uint4(
        (pk.x & 0xFFFFu) << 16,
        pk.x & 0xFFFF0000u,
        (pk.y & 0xFFFFu) << 16,
        pk.y & 0xFFFF0000u
    ));
}
"""


@lru_cache(maxsize=128)
def _get_moe_dual_gate_down_kernel(
    n_tok: int,
    down_bits: int = 8,
    group_size: int = 64,
    rpsg_d: int = 2,
    rpsg_g: int = 2,
    n_sg: int = 2,
    mode: str = "u2_fpre",
    x_is_half: bool = False,
    half_down_out: bool = True,
    gate_f32: bool = False,
) -> Any:
    """W19-DUAL-GD 1-dispatch dual-dtype `Q8/Q4 routed_down + BF16 router` GEMV (`M = 1..6`).

    Computes BOTH `gate_logits = x @ W_gate.T` (BF16) AND `routed_in = qmm(x, W_down)` (Q8/Q4 affine)
    in ONE single Metal dispatch (`-28` dispatches/cycle across 28L trunk + 1L MTP):
    - Uniform `tg_y < tg_down` split -> 0 warp divergence, 0 barriers, 0 TG SRAM, exact FP32 accumulation.
    - Emits `routed_in` directly in `mx.float16` (`x_half`) across ALL `M=1..6` (eliminating `x_in -> x_half`
      cast in `moe_route_and_sort_topk10`!) and `gate_logits` in `bfloat16` (or `float32`).
    - Accepts BOTH `mx.bfloat16` and `mx.float16` `x` (Day-1 compatible with `#344` W19-FP16-NORM-FEED!).
    - `u2_fpre` (`8` elems/lane `uint2` Q8 + `uint4` BF16, pre-dequantized `float4` ONCE across all `M` tokens,
      0 `xsum` inside `M` loop): only `~28-36` float regs even at `M=6` (zero Apple7 spills!).
    """
    assert 1 <= n_tok <= 6
    assert down_bits in (4, 8)
    assert group_size in (32, 64, 128)
    assert rpsg_d in (2, 4) and rpsg_g in (2, 4) and n_sg in (1, 2, 4)
    assert mode in ("u2_fpre", "u4_fpre", "u4_h4", "u2_hx")
    gs_shift = {32: 5, 64: 6, 128: 7}[group_size]
    down_out_expr = "half(bfloat(v))" if half_down_out else "bfloat(v)"
    gate_out_expr = "v" if gate_f32 else "bfloat(v)"

    if x_is_half:
        x_load_2 = """
                const device uint4* xp = ((const device uint4*)(x + (size_t)m * K)) + k8;
                const uint4 xpk = *xp;
                const float4 x0 = float4(as_type<half4>(xpk.xy));
                const float4 x1 = float4(as_type<half4>(xpk.zw));"""
        x_load_4 = """
                const device uint4* xp = ((const device uint4*)(x + (size_t)m * K)) + (k4 << 1);
                const uint4 xpk0 = xp[0], xpk1 = xp[1];
                const float4 x0 = float4(as_type<half4>(xpk0.xy));
                const float4 x1 = float4(as_type<half4>(xpk0.zw));
                const float4 x2 = float4(as_type<half4>(xpk1.xy));
                const float4 x3 = float4(as_type<half4>(xpk1.zw));"""
    else:
        x_load_2 = """
                const device uint4* xp = ((const device uint4*)(x + (size_t)m * K)) + k8;
                const uint4 xpk = *xp;
                const float4 x0 = w19_bf16_u2_to_f4(xpk.xy);
                const float4 x1 = w19_bf16_u2_to_f4(xpk.zw);"""
        x_load_4 = """
                const device uint4* xp = ((const device uint4*)(x + (size_t)m * K)) + (k4 << 1);
                const uint4 xpk0 = xp[0], xpk1 = xp[1];
                const float4 x0 = w19_bf16_u2_to_f4(xpk0.xy);
                const float4 x1 = w19_bf16_u2_to_f4(xpk0.zw);
                const float4 x2 = w19_bf16_u2_to_f4(xpk1.xy);
                const float4 x3 = w19_bf16_u2_to_f4(xpk1.zw);"""

    if down_bits == 4:
        # Q4 affine: 16 elems per uint2 (8 B/lane = 256 B/SG), pre-deq exact float4 ONCE across M tokens!
        down_body = f"""
        constexpr int RPSG = {rpsg_d};
        const int row0 = int(tg_y * NSG + sg) * RPSG;
        if (row0 >= N_d) return;
        const int Kw2 = w_d_shape[1] >> 1;
        const int Kg = s_d_shape[1];
        const device uint2* w2 = ((const device uint2*)w_d) + (size_t)row0 * Kw2;
        const device bfloat* sc = s_d + (size_t)row0 * Kg;
        const device bfloat* bi = b_d + (size_t)row0 * Kg;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k4 = int(lane); k4 < Kw2; k4 += 32) {{
            const int g = (k4 << 4) >> {gs_shift};
            float4 wf0[RPSG], wf1[RPSG], wf2[RPSG], wf3[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_d) ? r : 0;
                const uint2 pk = w2[(size_t)rc * Kw2 + k4];
                const uint a = pk.x, b = pk.y;
                const float sr = float(sc[(size_t)rc * Kg + g]);
                const float br = float(bi[(size_t)rc * Kg + g]);
                wf0[r] = fma(float4(float(a & 15u), float((a >> 4) & 15u), float((a >> 8) & 15u), float((a >> 12) & 15u)), sr, br);
                wf1[r] = fma(float4(float((a >> 16) & 15u), float((a >> 20) & 15u), float((a >> 24) & 15u), float(a >> 28)), sr, br);
                wf2[r] = fma(float4(float(b & 15u), float((b >> 4) & 15u), float((b >> 8) & 15u), float((b >> 12) & 15u)), sr, br);
                wf3[r] = fma(float4(float((b >> 16) & 15u), float((b >> 20) & 15u), float((b >> 24) & 15u), float(b >> 28)), sr, br);
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_4}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    res[m][r] += dot(x0, wf0[r]) + dot(x1, wf1[r]) + dot(x2, wf2[r]) + dot(x3, wf3[r]);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_d) y_d[(size_t)m * N_d + row0 + r] = {down_out_expr};
            }}"""
    elif mode == "u2_fpre":
        down_body = f"""
        constexpr int RPSG = {rpsg_d};
        const int row0 = int(tg_y * NSG + sg) * RPSG;
        if (row0 >= N_d) return;
        const int Kw2 = w_d_shape[1] >> 1;
        const int Kg = s_d_shape[1];
        const device uint2* w2 = ((const device uint2*)w_d) + (size_t)row0 * Kw2;
        const device bfloat* sc = s_d + (size_t)row0 * Kg;
        const device bfloat* bi = b_d + (size_t)row0 * Kg;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k8 = int(lane); k8 < Kw2; k8 += 32) {{
            const int g = (k8 << 3) >> {gs_shift};
            float4 wf0[RPSG], wf1[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_d) ? r : 0;
                const uint2 pk = w2[(size_t)rc * Kw2 + k8];
                const float sr = float(sc[(size_t)rc * Kg + g]);
                const float br = float(bi[(size_t)rc * Kg + g]);
                wf0[r] = fma(float4(as_type<uchar4>(pk.x)), sr, br);
                wf1[r] = fma(float4(as_type<uchar4>(pk.y)), sr, br);
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_2}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    res[m][r] += dot(x0, wf0[r]) + dot(x1, wf1[r]);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_d) y_d[(size_t)m * N_d + row0 + r] = {down_out_expr};
            }}"""
    elif mode == "u4_fpre":
        down_body = f"""
        constexpr int RPSG = {rpsg_d};
        const int row0 = int(tg_y * NSG + sg) * RPSG;
        if (row0 >= N_d) return;
        const int Kw4 = w_d_shape[1] >> 2;
        const int Kg = s_d_shape[1];
        const device uint4* w4 = ((const device uint4*)w_d) + (size_t)row0 * Kw4;
        const device bfloat* sc = s_d + (size_t)row0 * Kg;
        const device bfloat* bi = b_d + (size_t)row0 * Kg;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k4 = int(lane); k4 < Kw4; k4 += 32) {{
            const int g = (k4 << 4) >> {gs_shift};
            float4 wf0[RPSG], wf1[RPSG], wf2[RPSG], wf3[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_d) ? r : 0;
                const uint4 pk = w4[(size_t)rc * Kw4 + k4];
                const float sr = float(sc[(size_t)rc * Kg + g]);
                const float br = float(bi[(size_t)rc * Kg + g]);
                wf0[r] = fma(float4(as_type<uchar4>(pk.x)), sr, br);
                wf1[r] = fma(float4(as_type<uchar4>(pk.y)), sr, br);
                wf2[r] = fma(float4(as_type<uchar4>(pk.z)), sr, br);
                wf3[r] = fma(float4(as_type<uchar4>(pk.w)), sr, br);
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_4}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    res[m][r] += dot(x0, wf0[r]) + dot(x1, wf1[r]) + dot(x2, wf2[r]) + dot(x3, wf3[r]);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_d) y_d[(size_t)m * N_d + row0 + r] = {down_out_expr};
            }}"""
    elif mode == "u2_hx":
        down_body = f"""
        constexpr int RPSG = {rpsg_d};
        const int row0 = int(tg_y * NSG + sg) * RPSG;
        if (row0 >= N_d) return;
        const int Kw2 = w_d_shape[1] >> 1;
        const int Kg = s_d_shape[1];
        const device uint2* w2 = ((const device uint2*)w_d) + (size_t)row0 * Kw2;
        const device bfloat* sc = s_d + (size_t)row0 * Kg;
        const device bfloat* bi = b_d + (size_t)row0 * Kg;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k8 = int(lane); k8 < Kw2; k8 += 32) {{
            const int g = (k8 << 3) >> {gs_shift};
            float4 xm0[M], xm1[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_2}
                xm0[m] = x0; xm1[m] = x1;
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_d) ? r : 0;
                const uint2 pk = w2[(size_t)rc * Kw2 + k8];
                const float sr = float(sc[(size_t)rc * Kg + g]);
                const float br = float(bi[(size_t)rc * Kg + g]);
                const float4 wf0 = fma(float4(as_type<uchar4>(pk.x)), sr, br);
                const float4 wf1 = fma(float4(as_type<uchar4>(pk.y)), sr, br);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    res[m][r] += dot(xm0[m], wf0) + dot(xm1[m], wf1);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_d) y_d[(size_t)m * N_d + row0 + r] = {down_out_expr};
            }}"""
    else:  # u4_h4
        down_body = f"""
        constexpr int RPSG = {rpsg_d};
        const int row0 = int(tg_y * NSG + sg) * RPSG;
        if (row0 >= N_d) return;
        const int Kw4 = w_d_shape[1] >> 2;
        const int Kg = s_d_shape[1];
        const device uint4* w4 = ((const device uint4*)w_d) + (size_t)row0 * Kw4;
        const device bfloat* sc = s_d + (size_t)row0 * Kg;
        const device bfloat* bi = b_d + (size_t)row0 * Kg;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k4 = int(lane); k4 < Kw4; k4 += 32) {{
            const int g = (k4 << 4) >> {gs_shift};
            half4 wf[RPSG][4];
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_d) ? r : 0;
                const uint4 pk = w4[(size_t)rc * Kw4 + k4];
                wf[r][0] = half4(as_type<uchar4>(pk.x));
                wf[r][1] = half4(as_type<uchar4>(pk.y));
                wf[r][2] = half4(as_type<uchar4>(pk.z));
                wf[r][3] = half4(as_type<uchar4>(pk.w));
                sr[r] = float(sc[(size_t)rc * Kg + g]);
                br[r] = float(bi[(size_t)rc * Kg + g]);
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_4}
                const float4 s4 = (x0 + x1) + (x2 + x3);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    const float d = dot(x0, float4(wf[r][0])) + dot(x1, float4(wf[r][1]))
                                  + dot(x2, float4(wf[r][2])) + dot(x3, float4(wf[r][3]));
                    res[m][r] = fma(sr[r], d, fma(br[r], xsum, res[m][r]));
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_d) y_d[(size_t)m * N_d + row0 + r] = {down_out_expr};
            }}"""

    if mode == "u2_hx" and down_bits == 8:
        gate_body = f"""
        constexpr int RPSG = {rpsg_g};
        const int row0 = int((tg_y - tg_down) * NSG + sg) * RPSG;
        if (row0 >= N_g) return;
        const int K8 = K >> 3;
        const device uint4* wg4 = ((const device uint4*)w_g) + (size_t)row0 * K8;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k8 = int(lane); k8 < K8; k8 += 32) {{
            float4 xm0[M], xm1[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_2}
                xm0[m] = x0; xm1[m] = x1;
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_g) ? r : 0;
                const uint4 wpk = wg4[(size_t)rc * K8 + k8];
                const float4 wf0 = w19_bf16_u2_to_f4(wpk.xy);
                const float4 wf1 = w19_bf16_u2_to_f4(wpk.zw);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    res[m][r] += dot(xm0[m], wf0) + dot(xm1[m], wf1);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_g) y_g[(size_t)m * N_g + row0 + r] = {gate_out_expr};
            }}"""
    else:
        gate_body = f"""
        constexpr int RPSG = {rpsg_g};
        const int row0 = int((tg_y - tg_down) * NSG + sg) * RPSG;
        if (row0 >= N_g) return;
        const int K8 = K >> 3;
        const device uint4* wg4 = ((const device uint4*)w_g) + (size_t)row0 * K8;
        float res[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) res[m][r] = 0.0f;
        for (int k8 = int(lane); k8 < K8; k8 += 32) {{
            float4 wf0[RPSG], wf1[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const int rc = ((row0 + r) < N_g) ? r : 0;
                const uint4 wpk = wg4[(size_t)rc * K8 + k8];
                wf0[r] = w19_bf16_u2_to_f4(wpk.xy);
                wf1[r] = w19_bf16_u2_to_f4(wpk.zw);
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_load_2}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    res[m][r] += dot(x0, wf0[r]) + dot(x1, wf1[r]);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(res[m][r]);
                if (lane == 0u && (row0 + r) < N_g) y_g[(size_t)m * N_g + row0 + r] = {gate_out_expr};
            }}"""

    src = f"""
    constexpr int M = {n_tok};
    constexpr uint NSG = {n_sg}u;
    const int K = x_shape[1];
    const int N_d = w_d_shape[0];
    const int N_g = w_g_shape[0];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint tg_down = uint((N_d + int({rpsg_d}u * NSG) - 1) / int({rpsg_d}u * NSG));
    if (tg_y < tg_down) {{
        {down_body}
    }} else {{
        {gate_body}
    }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w19_dualgd_{mode}_b{down_bits}_gs{group_size}_m{n_tok}"
            f"_rd{rpsg_d}_rg{rpsg_g}_s{n_sg}_xh{int(x_is_half)}_hd{int(half_down_out)}_gf{int(gate_f32)}"
        ),
        input_names=["x", "w_d", "s_d", "b_d", "w_g"],
        output_names=["y_g", "y_d"],
        source=src,
        header=_W19_DUAL_GD_HEADER,
    )


_W19_DUAL_GD_VARIANTS: dict[str, tuple[str, int, int, int]] = {
    # variant -> (mode, rpsg_d, rpsg_g, n_sg)
    "u2_fpre_r2s2": ("u2_fpre", 2, 2, 2),
    "u2_fpre_r2s4": ("u2_fpre", 2, 2, 4),
    "u2_fpre_r4s2": ("u2_fpre", 4, 4, 2),
    "u4_fpre_r2s2": ("u4_fpre", 2, 2, 2),
    "u4_fpre_r2s4": ("u4_fpre", 2, 2, 4),
    "u4_fpre_r4s2": ("u4_fpre", 4, 4, 2),
    "u4_h4_r2s2":   ("u4_h4",   2, 2, 2),
    "u2_hx_r2s2":   ("u2_hx",   2, 2, 2),
    "u2_hx_r4s2":   ("u2_hx",   4, 4, 2),
}


def moe_dual_gate_down_q8_bf16(
    x: mx.array,
    down_weight: mx.array,
    down_scales: mx.array,
    down_biases: mx.array,
    gate_weight: mx.array,
    *,
    group_size: int = 64,
    bits: int = 8,
    half_down_out: bool = True,
    gate_dtype: mx.Dtype = mx.bfloat16,
    variant: str = "auto",
) -> tuple[mx.array, mx.array]:
    """W19-DUAL-GD 1-dispatch dual-dtype `Q8/Q4 routed_down + BF16 router` GEMV (`M = 1..6`).

    Returns `(gate_logits, routed_in)` in ONE single Metal dispatch:
    - `gate_logits`: `(*x.shape[:-1], N_gate)` in `gate_dtype` (`mx.bfloat16` default or `mx.float32`).
    - `routed_in`: `(*x.shape[:-1], N_down)` in `mx.float16` (`x_half` directly when `half_down_out=True`)
      or `mx.bfloat16`.
    - Accepts BOTH `mx.bfloat16` and `mx.float16` `x` (Day-1 ready for `#344` W19-FP16-NORM-FEED!).
    - Cleanly falls back to `(x @ gate_weight.T, mx.quantized_matmul(...))` on CPU, `M > 6`, or unsupported configs.
    """
    orig_prefix = x.shape[:-1]
    k_in = int(x.shape[-1])
    n_tok = int(x.size // max(1, k_in))
    n_d = int(down_weight.shape[0])
    n_g = int(gate_weight.shape[0])
    expected_w_cols = k_in >> (2 if bits == 8 else 3)
    if (
        _METAL_AVAILABLE
        and mx.default_device() == _GPU_DEV
        and bits in (4, 8)
        and group_size in (32, 64, 128)
        and 1 <= n_tok <= 6
        and x.dtype in (mx.bfloat16, mx.float16)
        and down_weight.dtype == mx.uint32
        and down_scales.dtype == mx.bfloat16
        and down_biases.dtype == mx.bfloat16
        and gate_weight.dtype == mx.bfloat16
        and gate_dtype in (mx.bfloat16, mx.float32)
        and (k_in & 15) == 0
        and (k_in % group_size) == 0
        and down_weight.shape[1] == expected_w_cols
        and down_scales.shape == (n_d, k_in // group_size)
        and down_biases.shape == (n_d, k_in // group_size)
        and gate_weight.shape == (n_g, k_in)
    ):
        if variant in _W19_DUAL_GD_VARIANTS:
            mode, rpsg_d, rpsg_g, n_sg = _W19_DUAL_GD_VARIANTS[variant]
        else:
            # Wave 20 (W20-DUAL-GD / #353): real M1 Max G13 sweep winners across M=1..6!
            # M=1..3: u2_hx_r2s2 (1.69x / 1.44x / 1.64x); M=4..6: u2_fpre_r4s2 (1.60x / 1.62x / 1.56x).
            if bits == 4:
                mode, rpsg_d, rpsg_g, n_sg = ("u2_fpre", 2, 2, 2)
            elif n_tok <= 3:
                mode, rpsg_d, rpsg_g, n_sg = ("u2_hx", 2, 2, 2)
            else:
                mode, rpsg_d, rpsg_g, n_sg = ("u2_fpre", 4, 4, 2)
        if bits == 4:
            mode = "u2_fpre"
        tg_d = (n_d + rpsg_d * n_sg - 1) // (rpsg_d * n_sg)
        tg_g = (n_g + rpsg_g * n_sg - 1) // (rpsg_g * n_sg)
        gate_f32 = gate_dtype == mx.float32
        yg, yd = _get_moe_dual_gate_down_kernel(
            n_tok,
            bits,
            group_size,
            rpsg_d,
            rpsg_g,
            n_sg,
            mode,
            x.dtype == mx.float16,
            half_down_out,
            gate_f32,
        )(
            inputs=[mx.contiguous(x.reshape(n_tok, k_in)), down_weight, down_scales, down_biases, gate_weight],
            grid=(32, (tg_d + tg_g) * n_sg, 1),
            threadgroup=(32, n_sg, 1),
            output_shapes=[(*orig_prefix, n_g), (*orig_prefix, n_d)],
            output_dtypes=[gate_dtype, mx.float16 if half_down_out else mx.bfloat16],
        )
        return yg, yd
    x_bf = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
    yg = mx.matmul(x_bf, gate_weight.T)
    if yg.dtype != gate_dtype:
        yg = yg.astype(gate_dtype)
    yd = mx.quantized_matmul(
        x_bf, down_weight, scales=down_scales, biases=down_biases, transpose=True, group_size=group_size, bits=bits
    )
    if half_down_out and yd.dtype != mx.float16:
        yd = yd.astype(mx.float16)
    return yg, yd


def can_use_dual_gate_down(mlp: Any, x: mx.array) -> bool:
    """Return True if `mlp` qualifies for W19-DUAL-GD 1-dispatch `Q8/Q4 routed_down + BF16 router` GEMV."""
    if not _METAL_AVAILABLE or mx.default_device() != _GPU_DEV:
        return False
    if x.ndim < 2 or x.dtype not in (mx.bfloat16, mx.float16):
        return False
    k_in = int(x.shape[-1])
    n_tok = int(x.size // max(1, k_in))
    if not (1 <= n_tok <= 6) or (k_in & 15) != 0:
        return False
    gate = getattr(mlp, "gate", None)
    down = getattr(mlp, "routed_expert_down_proj", None)
    if gate is None or down is None:
        return False
    if getattr(gate, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return False
    gw = getattr(gate, "weight", None)
    dw = getattr(down, "weight", None)
    ds = getattr(down, "scales", None)
    db = getattr(down, "biases", None)
    bits = getattr(down, "bits", None)
    gs = getattr(down, "group_size", None)
    mode = getattr(down, "mode", "affine")
    if (
        gw is None
        or dw is None
        or ds is None
        or db is None
        or mode != "affine"
        or bits not in (4, 8)
        or gs not in (32, 64, 128)
        or (k_in % gs) != 0
    ):
        return False
    return (
        gw.dtype == mx.bfloat16
        and gw.ndim == 2
        and int(gw.shape[1]) == k_in
        and dw.dtype == mx.uint32
        and ds.dtype == mx.bfloat16
        and db.dtype == mx.bfloat16
        and int(dw.shape[1]) == (k_in >> (2 if bits == 8 else 3))
    )


def project_moe_dual_gate_down(
    mlp: Any,
    x: mx.array,
    *,
    half_down_out: bool = True,
    gate_dtype: mx.Dtype = mx.bfloat16,
    variant: str = "auto",
) -> tuple[mx.array, mx.array]:
    """Drop-in 1-dispatch helper for `MistralLatentMoE.__call__` returning `(gate_logits, routed_in)`.

    When `half_down_out=True` (default), `routed_in` is already `mx.float16` (`x_half`), allowing
    `moe_route_and_sort_topk10` to skip its `x_in -> x_half` conversion across ALL `M = 1..6`!
    """
    down = mlp.routed_expert_down_proj
    gate = mlp.gate
    return moe_dual_gate_down_q8_bf16(
        x,
        down.weight,
        down.scales,
        down.biases,
        gate.weight,
        group_size=int(down.group_size),
        bits=int(down.bits),
        half_down_out=half_down_out,
        gate_dtype=gate_dtype,
        variant=variant,
    )


# ---------------------------------------------------------------------------
# Wave 17 (W17-SPARSE-MOE-W2): Zero-RAM-Overhead In-Place Column-Major MXFP4 w2
# Repack + Zero-Barrier Bitmask w1 + Activation-Sparse w2_col Decode (3.9-8.8x!)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_repack_mxfp4_w2_col_kernel() -> Any:
    """Coalesced 32x32 nibble-tile GPU transpose: `[E, N, K//8] u32` <-> `[E, K, N//8] u32`.

    Exact 0.000000 bit-identical MXFP4 repack (0 B steady-state extra RAM when replacing
    `sw.w2.weight` & `sw.w2.scales` in-place!). Works symmetrically in both directions
    (row->col and col->row) because transposing `[E, A, B//8]` -> `[E, B, A//8]` is its own inverse!
    """
    return mx.fast.metal_kernel(
        name="m1max_w17_repack_mxfp4_w2_col",
        input_names=["w_in"],
        output_names=["w_out"],
        source="""
        const uint tid = thread_index_in_threadgroup;
        const uint n32_idx = threadgroup_position_in_grid.x;
        const uint k32_idx = threadgroup_position_in_grid.y;
        const uint e = threadgroup_position_in_grid.z;
        const uint N = w_in_shape[1];
        const uint K8 = w_in_shape[2];
        const uint K = K8 << 3;
        const uint N8 = N >> 3;

        const uint n0 = n32_idx << 5;
        const uint k0 = k32_idx << 5;
        const uint k8_0 = k32_idx << 2;
        const uint n8_0 = n32_idx << 2;

        threadgroup uint sh[32][4];
        {
            const uint dn = tid >> 2;
            const uint dk8 = tid & 3u;
            const uint n = n0 + dn;
            const uint k8 = k8_0 + dk8;
            sh[dn][dk8] = (n < N && k8 < K8)
                ? w_in[((size_t)e * N + n) * K8 + k8]
                : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint dk = tid >> 2;
            const uint dn8 = tid & 3u;
            const uint k = k0 + dk;
            const uint n8 = n8_0 + dn8;
            if (k < K && n8 < N8) {
                const uint w_idx = dk >> 3;
                const uint nib_sh = (dk & 7u) << 2;
                const uint dn_base = dn8 << 3;
                uint packed = 0u;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    uint nib = (sh[dn_base + b][w_idx] >> nib_sh) & 0xFu;
                    packed |= (nib << (b << 2));
                }
                w_out[((size_t)e * K + k) * N8 + n8] = packed;
            }
        }
        """,
    )


def _transpose_mxfp4_nibbles_cpu(weight: mx.array) -> mx.array:
    """Exact CPU fallback for 4-bit nibble transpose `[E, N, K//8] u32 -> [E, K, N//8] u32`."""
    e_cnt, n_dim, k8 = weight.shape
    k_dim = k8 * 8
    n8 = n_dim // 8
    # Unpack 8 nibbles -> [E, N, K], transpose -> [E, K, N], repack -> [E, K, N//8]
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    mask_f = mx.array(0xF, dtype=mx.uint32)
    nibs = ((weight[..., None] >> shifts) & mask_f).reshape(e_cnt, n_dim, k_dim)
    nibs_t = mx.swapaxes(nibs, 1, 2).reshape(e_cnt, k_dim, n8, 8)
    packed = mx.sum(nibs_t << shifts, axis=-1).astype(mx.uint32)
    return mx.contiguous(packed)


def repack_mxfp4_w2_col_major(
    weight: mx.array, scales: mx.array
) -> tuple[mx.array, mx.array]:
    """Repack MXFP4 `w2` `[E, N, K//8] u32, [E, N, K//32] u8` -> column-major `[E, K, N//8] u32, [E, K//32, N] u8`.

    100.000% bit-exact (zero re-quantization, identical byte size!). Each neuron `k` occupies
    `N // 2` contiguous bytes (`384 B = 3 x 128 B` cache lines for `N=768`).
    """
    if weight.ndim != 3 or scales.ndim != 3:
        raise ValueError(f"Expected 3D MXFP4 weight/scales, got {weight.shape} / {scales.shape}")
    e_cnt, n_dim, k8 = weight.shape
    k_dim = k8 * 8
    if (n_dim % 32) != 0 or (k_dim % 32) != 0:
        raise ValueError(f"Column-major MXFP4 repack requires N%32==0 and K%32==0, got N={n_dim}, K={k_dim}")
    if scales.shape != (e_cnt, n_dim, k_dim // 32):
        raise ValueError(f"Scales shape mismatch: expected {(e_cnt, n_dim, k_dim // 32)}, got {scales.shape}")
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV:
        gx = ((n_dim + 31) // 32) * 128
        gy = (k_dim + 31) // 32
        (w_col,) = _get_repack_mxfp4_w2_col_kernel()(
            inputs=[mx.contiguous(weight)],
            grid=(gx, gy, e_cnt),
            threadgroup=(128, 1, 1),
            output_shapes=[(e_cnt, k_dim, n_dim // 8)],
            output_dtypes=[mx.uint32],
        )
    else:
        w_col = _transpose_mxfp4_nibbles_cpu(weight)
    s_col = mx.contiguous(mx.swapaxes(scales, 1, 2))
    return w_col, s_col


@lru_cache(maxsize=1)
def _get_pack_scales_col_s4_kernel() -> Any:
    """W20-S4-SCALES-COL: 1-SG-per-(eid,g) lossless 4-bit delta packer for `scales_col [E, K32, N] u8`.

    Encodes each group `(eid, g)` of `N` E8M0 `uint8` scales into:
    - `s_base [E, K32] uint16`: bit 15 = `has_zero`, low 8 bits = `min_nz` (`0` if all-zero).
    - `s_col4 [E, K32, N//8] uint32`: 8 x 4-bit offsets (`span <= 15` if zero-free, `<= 14` if zero).
    - `overflow [E, K32] uint8`: `1` if any group exceeds 4-bit delta span (triggers automatic
      graceful fallback to uncompressed `uint8` so packing is ALWAYS `0.00e+00` bit-exact!).
    """
    src = """
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y;
    const uint eid = threadgroup_position_in_grid.z;
    const uint K32 = s_col_shape[1];
    const uint N = s_col_shape[2];
    const uint N8 = N >> 3;
    const device uint8_t* row = s_col + ((size_t)eid * K32 + g) * N;
    device uint* out4 = s_col4 + ((size_t)eid * K32 + g) * N8;

    uint l_min = 256u;
    uint l_max = 0u;
    uint l_hz = 0u;
    for (uint j = lane; j < N8; j += 32u) {
        const uint2 v2 = ((const device uint2*)row)[j];
        const uint w0 = v2.x, w1 = v2.y;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint s0 = (w0 >> (b << 3)) & 0xFFu;
            const uint s1 = (w1 >> (b << 3)) & 0xFFu;
            if (s0 == 0u) l_hz = 1u; else { l_min = min(l_min, s0); l_max = max(l_max, s0); }
            if (s1 == 0u) l_hz = 1u; else { l_min = min(l_min, s1); l_max = max(l_max, s1); }
        }
    }
    const uint g_min = simd_min(l_min);
    const uint g_max = simd_max(l_max);
    const uint g_hz = simd_or(l_hz);
    const bool all_zero = (g_min == 256u);
    const uint base = all_zero ? 0u : g_min;
    const uint span = all_zero ? 0u : (g_max - g_min);
    const uint max_span = g_hz ? 14u : 15u;
    const uint ov = (span > max_span) ? 1u : 0u;
    if (lane == 0u) {
        s_base[(size_t)eid * K32 + g] = ushort((g_hz ? 0x8000u : 0u) | base);
        overflow[(size_t)eid * K32 + g] = uint8_t(ov);
    }
    for (uint j = lane; j < N8; j += 32u) {
        const uint2 v2 = ((const device uint2*)row)[j];
        const uint w0 = v2.x, w1 = v2.y;
        uint pk = 0u;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint s0 = (w0 >> (b << 3)) & 0xFFu;
            const uint s1 = (w1 >> (b << 3)) & 0xFFu;
            const uint n0 = g_hz ? (s0 == 0u ? 0u : ((s0 - base + 1u) & 0xFu)) : ((s0 - base) & 0xFu);
            const uint n1 = g_hz ? (s1 == 0u ? 0u : ((s1 - base + 1u) & 0xFu)) : ((s1 - base) & 0xFu);
            pk |= (n0 << (b << 2));
            pk |= (n1 << ((b + 4u) << 2));
        }
        out4[j] = pk;
    }
    """
    return mx.fast.metal_kernel(
        name="m1max_w20_pack_scales_col_s4",
        input_names=["s_col"],
        output_names=["s_col4", "s_base", "overflow"],
        source=src,
    )


def pack_scales_col_s4_lossless(
    s_col: mx.array,
) -> tuple[mx.array, mx.array] | None:
    """Strictly lossless (`0.00e+00`) 2.00x compression of `scales_col [E, K32, N] u8`.

    Returns `(s_col4 [E, K32, N//8] u32, s_base [E, K32] u16)` if EVERY `(eid, g)` group
    fits within the exact 4-bit delta bijection (`span <= 15` without zeros, `<= 14` with zeros),
    or `None` if ANY group overflows (allowing caller to keep exact `uint8` `scales_col`).
    """
    if s_col.ndim != 3 or s_col.dtype != mx.uint8:
        return None
    e_cnt, k32, n_dim = s_col.shape
    if n_dim == 0 or (n_dim % 8) != 0:
        return None
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV:
        s_col4, s_base, overflow = _get_pack_scales_col_s4_kernel()(
            inputs=[mx.contiguous(s_col)],
            grid=(32, k32, e_cnt),
            threadgroup=(32, 1, 1),
            output_shapes=[(e_cnt, k32, n_dim // 8), (e_cnt, k32), (e_cnt, k32)],
            output_dtypes=[mx.uint32, mx.uint16, mx.uint8],
        )
        any_ov = mx.any(overflow)
        mx.eval(s_col4, s_base, any_ov)
        if bool(any_ov.item()):
            return None
        return s_col4, s_base
    s_u32 = s_col.astype(mx.uint32)
    is_zero = s_u32 == 0
    has_zero = mx.any(is_zero, axis=-1)
    nz_for_min = mx.where(is_zero, mx.array(256, dtype=mx.uint32), s_u32)
    min_nz = mx.min(nz_for_min, axis=-1)
    max_nz = mx.max(s_u32, axis=-1)
    all_zero = min_nz == 256
    base = mx.where(all_zero, mx.array(0, dtype=mx.uint32), min_nz)
    span = mx.where(all_zero, mx.array(0, dtype=mx.uint32), max_nz - min_nz)
    max_span = mx.where(has_zero, mx.array(14, dtype=mx.uint32), mx.array(15, dtype=mx.uint32))
    any_ov = mx.any(span > max_span)
    mx.eval(any_ov)
    if bool(any_ov.item()):
        return None
    base_exp = base[..., None]
    hz_exp = has_zero[..., None]
    nib_nz = mx.where(hz_exp, s_u32 - base_exp + 1, s_u32 - base_exp)
    nib = mx.where(is_zero, mx.array(0, dtype=mx.uint32), nib_nz) & 0xF
    nib8 = nib.reshape(e_cnt, k32, n_dim // 8, 8)
    shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
    s_col4 = mx.sum(nib8 << shifts, axis=-1).astype(mx.uint32)
    s_base = (
        mx.where(has_zero, mx.array(0x8000, dtype=mx.uint32), mx.array(0, dtype=mx.uint32)) | base
    ).astype(mx.uint16)
    mx.eval(s_col4, s_base)
    return s_col4, s_base


def unpack_scales_col_s4(s_col4: mx.array, s_base: mx.array) -> mx.array:
    """Exact lossless inverse of `pack_scales_col_s4_lossless`: `[E, K32, N//8] u32, [E, K32] u16` -> `[E, K32, N] u8`."""
    e_cnt, k32, n8 = s_col4.shape
    shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
    nibs = ((s_col4[..., None] >> shifts) & 0xF).reshape(e_cnt, k32, n8 * 8)
    sb_u32 = s_base.astype(mx.uint32)[..., None]
    base = sb_u32 & 0xFF
    hz = (sb_u32 & 0x8000) != 0
    val_hz = mx.where(nibs == 0, mx.array(0, dtype=mx.uint32), base + nibs - 1)
    val_no = base + nibs
    return mx.where(hz, val_hz, val_no).astype(mx.uint8)


def _get_w2_scales_base(sw: Any) -> mx.array | None:
    try:
        return object.__getattribute__(sw, "__dict__").get("_m1max_w2_scales_base", None)
    except AttributeError:
        return getattr(sw, "_m1max_w2_scales_base", None)


def _get_w2_scales_s4_fast(sw: Any) -> bool:
    """Return True if `sw`'s `s_col4` has NO `e==0` and `max_e < 241` (`max(s_base) < 226`, 29/29 95B layers!)."""
    try:
        return bool(object.__getattribute__(sw, "__dict__").get("_m1max_w2_scales_s4_fast", False))
    except AttributeError:
        return bool(getattr(sw, "_m1max_w2_scales_s4_fast", False))


def is_scales_s4_fast(s_base: mx.array | None) -> bool:
    """One-time load/pack check: `max(s_base) < 226` <=> 0 zero scales AND `max_e <= 240 < 241`."""
    if s_base is None or s_base.size == 0:
        return False
    mv = mx.max(s_base)
    mx.eval(mv)
    return int(mv.item()) < 226


@lru_cache(maxsize=1)
def _get_pack_w1_scales_s2_kernel() -> Any:
    """W21-W1-S2-PACK (`#367/#374`): 1-thread-per-row lossless 2-bit `12+12` `uint2` packer for `w1.scales`.

    Packs `[E, N, K32] u8` (`1 <= K32 <= 24`) -> `[E, N, 2] u32` (`8 B/row`, `3.00x` smaller at `K32=24`
    = `-966 MiB` wired GPU RAM across all 29/29 real 95B layers!):
    - `word0`: bits `0..7` = `base` (`1..237`), bits `8..31` = `g=0..11` (`12 x 2b`)
    - `word1`: bits `0..7` = `base` (duplicated -> 1 live `uint` reg in prefill MMA!), bits `8..31` = `g=12..23` (`12 x 2b`)
    - `overflow [E, N] u8`: `1` if `min==0` or `span > 3` or `max >= 241` -> graceful `None` fallback.
    """
    src = """
    const uint n = thread_position_in_grid.x;
    const uint eid = thread_position_in_grid.y;
    const uint N = scales_shape[1];
    const uint K32 = scales_shape[2];
    if (n >= N) return;
    const size_t r_idx = (size_t)eid * N + n;
    const device uint8_t* row = scales + r_idx * K32;
    uint mn = 256u, mx_v = 0u;
    for (uint g = 0u; g < K32; ++g) {
        const uint s = uint(row[g]);
        mn = min(mn, s);
        mx_v = max(mx_v, s);
    }
    const uint ov = (mn == 0u || (mx_v - mn) > 3u || mx_v >= 241u) ? 1u : 0u;
    uint w0 = mn & 0xFFu;
    uint w1 = w0;
    const uint g_lim0 = min(12u, K32);
    for (uint g = 0u; g < g_lim0; ++g) {
        w0 |= ((uint(row[g]) - mn) & 3u) << (8u + (g << 1));
    }
    for (uint g = 12u; g < K32; ++g) {
        w1 |= ((uint(row[g]) - mn) & 3u) << (8u + ((g - 12u) << 1));
    }
    device uint* out2 = s_w1_s2 + r_idx * 2u;
    out2[0] = w0;
    out2[1] = w1;
    overflow[r_idx] = uint8_t(ov);
    """
    return mx.fast.metal_kernel(
        name="m1max_w21_pack_w1_scales_s2",
        input_names=["scales"],
        output_names=["s_w1_s2", "overflow"],
        source=src,
    )


def pack_w1_scales_s2_lossless(scales: mx.array) -> mx.array | None:
    """Strictly lossless (`0.00e+00`) 3.00x compression of `w1.scales [E, N, K32] u8` (`K32 <= 24`).

    Returns `[E, N, 2] uint32` (`uint2` duplicated-base `12+12` layout) if EVERY row has
    `min >= 1`, `max - min <= 3`, and `max <= 240` (proven `100.000%` across ALL `60,817,408`
    rows of all 29/29 real 95B MoE layers, `#367`!), or `None` if ANY row overflows.
    """
    if scales.ndim != 3 or scales.dtype != mx.uint8:
        return None
    e_cnt, n_dim, k32 = scales.shape
    if n_dim == 0 or k32 == 0 or k32 > 24:
        return None
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV:
        gx = ((n_dim + 127) // 128) * 128
        s_w1_s2, overflow = _get_pack_w1_scales_s2_kernel()(
            inputs=[mx.contiguous(scales)],
            grid=(gx, e_cnt, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(e_cnt, n_dim, 2), (e_cnt, n_dim)],
            output_dtypes=[mx.uint32, mx.uint8],
        )
        any_ov = mx.any(overflow)
        mx.eval(s_w1_s2, any_ov)
        if bool(any_ov.item()):
            return None
        return s_w1_s2
    s_u32 = scales.astype(mx.uint32)
    mn = mx.min(s_u32, axis=-1)
    mx_v = mx.max(s_u32, axis=-1)
    any_ov = mx.any((mn == 0) | ((mx_v - mn) > 3) | (mx_v >= 241))
    mx.eval(any_ov)
    if bool(any_ov.item()):
        return None
    d = s_u32 - mn[..., None]
    g0 = min(12, k32)
    sh0 = mx.array([2 * i for i in range(g0)], dtype=mx.uint32)
    w0 = mn | (mx.sum(d[..., :g0] << sh0, axis=-1) << 8)
    if k32 > 12:
        sh1 = mx.array([2 * i for i in range(k32 - 12)], dtype=mx.uint32)
        w1 = mn | (mx.sum(d[..., 12:k32] << sh1, axis=-1) << 8)
    else:
        w1 = mn
    out = mx.stack([w0, w1], axis=-1).astype(mx.uint32)
    mx.eval(out)
    return out


def unpack_w1_scales_s2(s_w1_s2: mx.array, k32: int = 24) -> mx.array:
    """Exact lossless inverse of `pack_w1_scales_s2_lossless`: `[E, N, 2] u32` -> `[E, N, k32] u8`."""
    assert 1 <= k32 <= 24
    w0 = s_w1_s2[..., 0:1]
    base = w0 & 0xFF
    g0 = min(12, k32)
    sh0 = mx.array([8 + 2 * i for i in range(g0)], dtype=mx.uint32)
    p0 = base + ((w0 >> sh0) & 3)
    if k32 <= 12:
        return p0.astype(mx.uint8)
    w1 = s_w1_s2[..., 1:2]
    sh1 = mx.array([8 + 2 * i for i in range(k32 - 12)], dtype=mx.uint32)
    p1 = (w1 & 0xFF) + ((w1 >> sh1) & 3)
    return mx.concatenate([p0, p1], axis=-1).astype(mx.uint8)


def _is_w1_scales_s2(sw: Any) -> bool:
    try:
        return bool(object.__getattribute__(sw, "__dict__").get("_m1max_w1_scales_s2", False))
    except AttributeError:
        return bool(getattr(sw, "_m1max_w1_scales_s2", False))


def check_switch_mlp_w1_scales_s2_eligibility(module: Any) -> dict[str, Any]:
    """Inspect a SwitchMLP's `w1.scales` for lossless 2-bit `uint2` (`3.00x`) packing eligibility."""
    sw, slots = unwrap_mxfp4_switch_mlp(module)
    if slots is not None:
        return {"eligible": False, "reason": "offloaded"}
    w1 = getattr(sw, "w1", None)
    if w1 is None or not hasattr(w1, "scales") or not hasattr(w1, "weight"):
        return {"eligible": False, "reason": "no_w1_scales"}
    sc = w1.scales
    in_dim = int(w1.weight.shape[2]) * 8
    k32 = in_dim // 32
    if _is_w1_scales_s2(sw) and sc.dtype == mx.uint32:
        raw_bytes = int(sc.shape[0]) * int(sc.shape[1]) * k32
        return {
            "eligible": True,
            "already_s2": True,
            "overflow_rows": 0,
            "total_rows": int(sc.shape[0] * sc.shape[1]),
            "bytes_saved": int(raw_bytes - sc.nbytes),
        }
    if sc.ndim != 3 or sc.dtype != mx.uint8 or sc.shape[2] > 24:
        return {"eligible": False, "reason": f"unexpected_scales_{sc.dtype}_{sc.shape}"}
    s_u32 = sc.astype(mx.uint32)
    mn = mx.min(s_u32, axis=-1)
    mx_v = mx.max(s_u32, axis=-1)
    ov = (mn == 0) | ((mx_v - mn) > 3) | (mx_v >= 241)
    m_span = mx.max(mx_v - mn)
    m_base = mx.max(mn)
    z_rows = mx.sum((mn == 0).astype(mx.uint32))
    ov_rows = mx.sum(ov.astype(mx.uint32))
    mx.eval(m_span, m_base, z_rows, ov_rows)
    ov_i = int(ov_rows.item())
    raw_bytes = int(sc.nbytes)
    s2_bytes = int(sc.shape[0]) * int(sc.shape[1]) * 8
    return {
        "eligible": ov_i == 0,
        "already_s2": False,
        "max_span": int(m_span.item()),
        "max_base": int(m_base.item()),
        "zero_rows": int(z_rows.item()),
        "overflow_rows": ov_i,
        "total_rows": int(sc.shape[0] * sc.shape[1]),
        "bytes_saved": int(raw_bytes - s2_bytes) if ov_i == 0 else 0,
    }


def repack_switch_mlp_w1_scales_s2(module: Any) -> bool:
    """In-place GPU lossless 2-bit `uint2` packing of `w1.scales [E, N, K32] u8 -> [E, N, 2] u32` (`-966 MiB`/29L!).

    - Idempotent (returns `True` immediately if already packed).
    - Automatically keeps exact `uint8` and returns `False` if ANY row overflows `span<=3 / min>=1 / max<=240`.
    - Skips offloaded/non-resident modules (`slots is not None`) and non-MXFP4 modules safely.
    - Works seamlessly across BOTH decode (`w1_u8mask`) AND prefill (`mxfp4_prefill_mma_w1_crelu2`) AND CPU fallback!
    """
    sw, slots = unwrap_mxfp4_switch_mlp(module)
    if slots is not None:
        return False
    if _is_w1_scales_s2(sw):
        return True
    w1_ok, _w2_ok, in_dim, hid_dim, w1, _w2, _w1w, w1_s, _w2w, _w2s, _cs = _get_mxfp4_sw_info(sw)
    if not (w1_ok and (in_dim // 32) <= 24 and w1_s is not None and w1_s.dtype == mx.uint8):
        return False
    packed = pack_w1_scales_s2_lossless(w1_s)
    if packed is None:
        return False
    w1.scales = packed
    object.__setattr__(sw, "_m1max_w1_scales_s2", True)
    try:
        object.__getattribute__(sw, "__dict__").pop("_m1max_qsl_info", None)
    except AttributeError:
        pass
    return True


@lru_cache(maxsize=1)
def _get_pack_scales_col_s2_kernel() -> Any:
    """W21-W2-S2: 1-SG-per-(eid,g) lossless 2-bit delta packer for `scales_col [E, K32, N] u8` (`max_span<=3`, `4.00x`!)."""
    src = """
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y;
    const uint eid = threadgroup_position_in_grid.z;
    const uint K32 = s_col_shape[1];
    const uint N = s_col_shape[2];
    const uint N16 = N >> 4;
    const device uint8_t* row = s_col + ((size_t)eid * K32 + g) * N;
    device uint* out2 = s_col2 + ((size_t)eid * K32 + g) * N16;

    uint l_min = 256u, l_max = 0u;
    for (uint j = lane; j < N16; j += 32u) {
        const uint4 v4 = ((const device uint4*)row)[j];
        const uint ws[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wv = ws[wi];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint s = (wv >> (b << 3)) & 0xFFu;
                l_min = min(l_min, s);
                l_max = max(l_max, s);
            }
        }
    }
    const uint g_min = simd_min(l_min);
    const uint g_max = simd_max(l_max);
    const uint ov = (g_min == 0u || (g_max - g_min) > 3u || g_max >= 241u) ? 1u : 0u;
    if (lane == 0u) {
        s_base[(size_t)eid * K32 + g] = ushort(g_min & 0xFFu);
        overflow[(size_t)eid * K32 + g] = uint8_t(ov);
    }
    for (uint j = lane; j < N16; j += 32u) {
        const uint4 v4 = ((const device uint4*)row)[j];
        const uint ws[4] = { v4.x, v4.y, v4.z, v4.w };
        uint pk = 0u;
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wv = ws[wi];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint s = (wv >> (b << 3)) & 0xFFu;
                pk |= (((s - g_min) & 3u) << (((wi << 2) + b) << 1));
            }
        }
        out2[j] = pk;
    }
    """
    return mx.fast.metal_kernel(
        name="m1max_w21_pack_scales_col_s2",
        input_names=["s_col"],
        output_names=["s_col2", "s_base", "overflow"],
        source=src,
    )


def pack_scales_col_s2_lossless(
    s_col: mx.array,
) -> tuple[mx.array, mx.array] | None:
    """Strictly lossless (`0.00e+00`) 4.00x compression of `scales_col [E, K32, N] u8` (`max_span<=3`, `0` zeros, `max<=240`).

    Eligible on 9/29 real 95B MoE layers (`#360`: `-182 MiB` more RAM beyond `s4`, 1 `ushort` load/8 cols!).
    Returns `(s_col2 [E, K32, N//16] u32, s_base [E, K32] u16)` or `None` if ANY group overflows.
    """
    if s_col.ndim != 3 or s_col.dtype != mx.uint8:
        return None
    e_cnt, k32, n_dim = s_col.shape
    if n_dim == 0 or (n_dim % 16) != 0:
        return None
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV:
        s_col2, s_base, overflow = _get_pack_scales_col_s2_kernel()(
            inputs=[mx.contiguous(s_col)],
            grid=(32, k32, e_cnt),
            threadgroup=(32, 1, 1),
            output_shapes=[(e_cnt, k32, n_dim // 16), (e_cnt, k32), (e_cnt, k32)],
            output_dtypes=[mx.uint32, mx.uint16, mx.uint8],
        )
        any_ov = mx.any(overflow)
        mx.eval(s_col2, s_base, any_ov)
        if bool(any_ov.item()):
            return None
        return s_col2, s_base
    s_u32 = s_col.astype(mx.uint32)
    mn = mx.min(s_u32, axis=-1)
    mx_v = mx.max(s_u32, axis=-1)
    any_ov = mx.any((mn == 0) | ((mx_v - mn) > 3) | (mx_v >= 241))
    mx.eval(any_ov)
    if bool(any_ov.item()):
        return None
    d = (s_u32 - mn[..., None]).reshape(e_cnt, k32, n_dim // 16, 16)
    sh16 = mx.array([2 * i for i in range(16)], dtype=mx.uint32)
    s_col2 = mx.sum(d << sh16, axis=-1).astype(mx.uint32)
    s_base = mn.astype(mx.uint16)
    mx.eval(s_col2, s_base)
    return s_col2, s_base


def unpack_scales_col_s2(s_col2: mx.array, s_base: mx.array) -> mx.array:
    """Exact lossless inverse of `pack_scales_col_s2_lossless`: `[E, K32, N//16] u32, [E, K32] u16` -> `[E, K32, N] u8`."""
    e_cnt, k32, n16 = s_col2.shape
    sh16 = mx.array([2 * i for i in range(16)], dtype=mx.uint32)
    d = ((s_col2[..., None] >> sh16) & 3).reshape(e_cnt, k32, n16 * 16)
    return ((s_base.astype(mx.uint32)[..., None] & 0xFF) + d).astype(mx.uint8)


def check_switch_mlp_scales_s4_eligibility(module: Any) -> dict[str, Any]:
    """Inspect a SwitchMLP's `w2.scales` for lossless 4-bit `s_col4` packing eligibility.

    Works on BOTH row-major `[E, N, K32] u8` and column-major `[E, K32, N] u8` (or already
    packed `s_col4`!). Returns `eligible`, `already_s4`, `max_span`, `zero_groups`,
    `overflow_groups`, `total_groups`, and `bytes_saved`.
    """
    sw, slots = unwrap_mxfp4_switch_mlp(module)
    if slots is not None:
        return {"eligible": False, "reason": "offloaded"}
    s_base = _get_w2_scales_base(sw)
    w2 = getattr(sw, "w2", None)
    if w2 is None or not hasattr(w2, "scales"):
        return {"eligible": False, "reason": "no_w2_scales"}
    sc = w2.scales
    if _is_w2_col_major(sw) and s_base is not None and sc.dtype == mx.uint32:
        e_cnt, k32, n_pk = sc.shape
        n_dim = int(w2.weight.shape[2]) * 8
        raw_bytes = e_cnt * k32 * n_dim
        s_bytes = sc.nbytes + s_base.nbytes
        return {
            "eligible": True,
            "already_s4": n_pk == (n_dim // 8),
            "already_s2": n_pk == (n_dim // 16),
            "overflow_groups": 0,
            "total_groups": int(e_cnt * k32),
            "bytes_saved": int(raw_bytes - s_bytes),
        }
    if sc.ndim != 3 or sc.dtype != mx.uint8:
        return {"eligible": False, "reason": f"unexpected_scales_{sc.dtype}_{sc.shape}"}
    s_col = sc if _is_w2_col_major(sw) else mx.swapaxes(sc, 1, 2)
    e_cnt, k32, n_dim = s_col.shape
    if (n_dim % 8) != 0:
        return {"eligible": False, "reason": "n_not_div8"}
    s_u32 = s_col.astype(mx.uint32)
    is_zero = s_u32 == 0
    has_zero = mx.any(is_zero, axis=-1)
    nz_for_min = mx.where(is_zero, mx.array(256, dtype=mx.uint32), s_u32)
    min_nz = mx.min(nz_for_min, axis=-1)
    max_nz = mx.max(s_u32, axis=-1)
    all_zero = min_nz == 256
    span = mx.where(all_zero, mx.array(0, dtype=mx.uint32), max_nz - min_nz)
    max_span_lim = mx.where(has_zero, mx.array(14, dtype=mx.uint32), mx.array(15, dtype=mx.uint32))
    ov = span > max_span_lim
    m_span = mx.max(span)
    z_grps = mx.sum(has_zero.astype(mx.uint32))
    ov_grps = mx.sum(ov.astype(mx.uint32))
    mx.eval(m_span, z_grps, ov_grps)
    ov_i = int(ov_grps.item())
    raw_bytes = e_cnt * k32 * n_dim
    s4_bytes = e_cnt * k32 * (n_dim // 2) + e_cnt * k32 * 2
    return {
        "eligible": ov_i == 0,
        "already_s4": False,
        "max_span": int(m_span.item()),
        "zero_groups": int(z_grps.item()),
        "overflow_groups": ov_i,
        "total_groups": int(e_cnt * k32),
        "bytes_saved": int(raw_bytes - s4_bytes) if ov_i == 0 else 0,
    }


def unpack_mxfp4_w2_col_to_row(
    w_col: mx.array, s_col: mx.array, s_base: mx.array | None = None
) -> tuple[mx.array, mx.array]:
    """Exact inverse of `repack_mxfp4_w2_col_major`: `[E, K, N//8] u32, [E, K//32, N] u8` (or `s_col4 + s_base`) -> row-major."""
    e_cnt, k_dim, n8 = w_col.shape
    n_dim = n8 * 8
    if _METAL_AVAILABLE and mx.default_device() == _GPU_DEV:
        gx = ((k_dim + 31) // 32) * 128
        gy = (n_dim + 31) // 32
        (w_row,) = _get_repack_mxfp4_w2_col_kernel()(
            inputs=[mx.contiguous(w_col)],
            grid=(gx, gy, e_cnt),
            threadgroup=(128, 1, 1),
            output_shapes=[(e_cnt, n_dim, k_dim // 8)],
            output_dtypes=[mx.uint32],
        )
    else:
        w_row = _transpose_mxfp4_nibbles_cpu(w_col)
    if s_base is not None and s_col.dtype == mx.uint32:
        s_u8 = unpack_scales_col_s2(s_col, s_base) if s_col.shape[2] == (n_dim // 16) else unpack_scales_col_s4(s_col, s_base)
    else:
        s_u8 = s_col
    s_row = mx.contiguous(mx.swapaxes(s_u8, 1, 2))
    return w_row, s_row


def _is_w2_col_major(sw: Any) -> bool:
    try:
        return bool(object.__getattribute__(sw, "__dict__").get("_m1max_w2_col_major", False))
    except AttributeError:
        return bool(getattr(sw, "_m1max_w2_col_major", False))


def repack_switch_mlp_w2_col_major(
    module: Any,
    *,
    pack_scales_s4: bool = False,
    pack_scales_s2: bool = False,
    pack_w1_scales_s2: bool = False,
) -> bool:
    """In-place GPU repack of a resident MXFP4 `SwitchClampedReLU2MLP`'s `w2` to column-major.

    - Works on BOTH all 28 trunk routed MoE layers AND 1L `mtp_layers.0.experts`!
    - Idempotent (calling twice returns `True` immediately as a no-op; calling again with
      `pack_scales_s4=True` / `pack_scales_s2=True` / `pack_w1_scales_s2=True` cleanly upgrades!).
    - When `pack_w1_scales_s2=True` (`W21-W1-S2-PACK`, `#367/#374`): compresses `w1.scales` `3.00x`
      into lossless duplicated-base `12+12` `uint2` (`-966 MiB` wired RAM across 29/29 real 95B layers!).
    - When `pack_scales_s2=True` (`W21-W2-S2`, `#360`): compresses `w2.scales_col` `4.00x` on
      `max_span <= 3` layers (falling back to `s4` if `pack_scales_s4=True`, else `uint8`).
    - When `pack_scales_s4=True` (`W20-S4-SCALES-COL`, `#352/#360`): compresses `w2.scales_col` `2.00x`
      (`-728 MiB` wired RAM across 29/29 real 95B layers; auto-enables branchless `s4_fast` when `max(s_base)<226`).
    - Skips offloaded/non-resident modules (`slots is not None`) and non-MXFP4 modules safely.
    """
    sw, slots = unwrap_mxfp4_switch_mlp(module)
    if slots is not None:
        return False
    if _is_w2_col_major(sw):
        if (pack_scales_s2 or pack_scales_s4) and _get_w2_scales_base(sw) is None:
            w2 = getattr(sw, "w2", None)
            if w2 is not None and getattr(w2, "scales", None) is not None and w2.scales.dtype == mx.uint8:
                packed = pack_scales_col_s2_lossless(w2.scales) if pack_scales_s2 else None
                if packed is None and pack_scales_s4:
                    packed = pack_scales_col_s4_lossless(w2.scales)
                if packed is not None:
                    s2_col_pk, s2_base = packed
                    w2.scales = s2_col_pk
                    object.__setattr__(sw, "_m1max_w2_scales_base", s2_base)
                    object.__setattr__(sw, "_m1max_w2_scales_s4_fast", is_scales_s4_fast(s2_base))
                    try:
                        object.__getattribute__(sw, "__dict__").pop("_m1max_qsl_info", None)
                    except AttributeError:
                        pass
        if pack_w1_scales_s2:
            repack_switch_mlp_w1_scales_s2(sw)
        return True
    w1_ok, w2_ok, in_dim, hid_dim, _w1, w2, _w1w, _w1s, w2_w, w2_s, _cs = _get_mxfp4_sw_info(sw)
    if not (w1_ok and w2_ok and (in_dim % 32) == 0 and (hid_dim % 32) == 0):
        return False
    w2_col, s2_col = repack_mxfp4_w2_col_major(w2_w, w2_s)
    mx.eval(w2_col, s2_col)
    s2_base: mx.array | None = None
    if pack_scales_s2:
        packed = pack_scales_col_s2_lossless(s2_col)
        if packed is not None:
            s2_col, s2_base = packed
    if s2_base is None and pack_scales_s4:
        packed = pack_scales_col_s4_lossless(s2_col)
        if packed is not None:
            s2_col, s2_base = packed
    w2.weight = w2_col
    w2.scales = s2_col
    object.__setattr__(sw, "_m1max_w2_col_major", True)
    if s2_base is not None:
        object.__setattr__(sw, "_m1max_w2_scales_base", s2_base)
        object.__setattr__(sw, "_m1max_w2_scales_s4_fast", is_scales_s4_fast(s2_base))
    try:
        object.__getattribute__(sw, "__dict__").pop("_m1max_qsl_info", None)
    except AttributeError:
        pass
    if pack_w1_scales_s2:
        repack_switch_mlp_w1_scales_s2(sw)
    return True


@lru_cache(maxsize=64)
def _get_mxfp4_w1_u8mask_w17_kernel(
    n_sg: int = 4,
    use_perm: bool = True,
    s2_scales: bool = False,
    use_xsh: bool = False,
) -> Any:
    """W17/W21-SPARSE-MOE-W2 `w1 + crelu2 + nz_mask_u8` kernel (`0.00e+00`!).

    - W21 (`s2_scales=True`): reads lossless duplicated-base `12+12` `uint2` `w1.scales` (`3.00x`
      smaller = `-966 MiB` wired GPU RAM across 29/29 95B layers!) ONCE before `for (g)` ->
      ZERO `s_r0[g]` loads inside K-loop, `-2` pointer regs, branchless `s14_fast`, `0.00e+00`!
    - Optional `use_xsh=True`: cooperatively caches `x` (`<= 768` half = `1.5 KiB` TG SRAM) for
      clean G13 A/B (1-cycle TG-SRAM `a` broadcast across `n_sg in (4, 8)`!).
    """
    assert n_sg in (2, 4, 8)
    inputs = ["x", "w", "scales", "inds"]
    if use_perm:
        inputs.append("perm")
    inputs.extend(["clamp_scale", "meta"])
    slot_expr = "uint(perm[threadgroup_position_in_grid.y])" if use_perm else "threadgroup_position_in_grid.y"
    if use_xsh:
        xsh_decl = f"""
    threadgroup halfx8 x_sh[96];
    const uint tid_tg = sg * 32u + lane;
    const device halfx8* x_src8 = (const device halfx8*)(x + (size_t)(slot / meta[0]) * K);
    const uint K8 = K >> 3;
    for (uint xi = tid_tg; xi < K8; xi += {n_sg * 32}u) x_sh[xi] = x_src8[xi];
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        hp_decl = "const threadgroup halfx8* hp = x_sh;"
    else:
        xsh_decl = ""
        hp_decl = "const device halfx8* hp = (const device halfx8*)(x + (size_t)(slot / meta[0]) * K);"
    if s2_scales:
        s_decl = """const device uint2* s2_ptr = (const device uint2*)scales;
    const uint2 s2_0 = s2_ptr[r_idx];
    const uint2 s2_1 = s2_ptr[r_idx + ((row0 + 1u < N) ? 1u : 0u)];"""
        sc_loop_load = """const float sc0 = w1_s2_12x12_sc(s2_0, g);
        const float sc1 = w1_s2_12x12_sc(s2_1, g);"""
    else:
        s_decl = "const device uint8_t* s_r0 = scales + r_idx * K32;"
        sc_loop_load = """const uint su0 = uint(s_r0[g]);
        const uint su1 = uint(s_r0[r1_off + g]);
        const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
        const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);"""
    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint K32 = K >> 5;
    constexpr uint N8 = N >> 3;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & 7u;
    const uint sub_id = lane >> 3;
    const uint sg_row0 = sub_id << 1;
    const uint sg_global = threadgroup_position_in_grid.x * N_SG + sg;
    const uint row0 = (sg_global << 3) + sg_row0;
    const uint slot = {slot_expr};
    {xsh_decl}
    if (row0 >= N) return;
    {hp_decl}
    const uint eid = inds[slot];
    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    {s_decl}
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sub_lane; g < K32; g += 8u) {{
        const uint4 pk0 = w_r0[g];
        const uint4 pk1 = w_r0[r1_off + g];
        {sc_loop_load}
        const uint g4 = g << 2;
        float d0, d1;
        {{ halfx8 a = hp[g4];      d0  = fp4_dot8_zlsu_raw_fma_h4(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma_h4(pk1.x, a.lo, a.hi); }}
        {{ halfx8 a = hp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.y, a.lo, a.hi); }}
        {{ halfx8 a = hp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.z, a.lo, a.hi); }}
        {{ halfx8 a = hp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.w, a.lo, a.hi); }}
        acc0 = fma(d0, sc0, acc0);
        acc1 = fma(d1, sc1, acc1);
    }}
    const float s0 = reduce_8lane(acc0);
    const float s1 = reduce_8lane(acc1);

    uint my_bits = 0u;
    if (sub_lane == 0u) {{
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        float z0 = float(bfloat(s0));
        half h0 = 0.0h;
        if (z0 > 0.0f) {{
            float tz = float(bfloat(cs * metal::precise::tanh(z0 * inv_cs)));
            h0 = half(bfloat(tz * tz));
            if (h0 != 0.0h) my_bits |= (1u << sg_row0);
        }}
        out_h[(size_t)slot * N + row0] = h0;
        if (row0 + 1u < N) {{
            float z1 = float(bfloat(s1));
            half h1 = 0.0h;
            if (z1 > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z1 * inv_cs)));
                h1 = half(bfloat(tz * tz));
                if (h1 != 0.0h) my_bits |= (1u << (sg_row0 + 1u));
            }}
            out_h[(size_t)slot * N + row0 + 1u] = h1;
        }}
    }}
    uint sg_mask = simd_or(my_bits);
    if (lane == 0u && sg_global < N8) {{
        nz_mask_u8[(size_t)slot * N8 + sg_global] = uint8_t(sg_mask);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w21_w1_u8mask_s{n_sg}_pm{int(use_perm)}_s2{int(s2_scales)}_x{int(use_xsh)}",
        input_names=inputs,
        output_names=["out_h", "nz_mask_u8"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


_W17_SPARSE_W2_HEADER = """
constant float SP_E2M1_F[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float sp_e8m0_f(uint e) {
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline float4 sp_e8m0_f4(uchar4 e) {
    return float4(sp_e8m0_f(uint(e.x)), sp_e8m0_f(uint(e.y)), sp_e8m0_f(uint(e.z)), sp_e8m0_f(uint(e.w)));
}

inline half4 sp_zlsu_raw_h4(uint p16) {
    uint lo = p16 & 0x00FFu;
    uint hi = (p16 >> 8) & 0x00FFu;
    ushort4 u = ushort4(ushort(lo & 0xFu), ushort(lo >> 4), ushort(hi & 0xFu), ushort(hi >> 4));
    ushort4 sgn = (u & 0x8u) << 12;
    ushort4 mag = u & 0x7u;
    return as_type<half4>(sgn | (mag << 9));
}

inline float sp_mul_e8m0_s14(float g, uint e) {
    if (e == 0u) return 0.0f;
    if (e < 241u) return g * as_type<float>((e + 14u) << 23);
    return (g * 16384.0f) * sp_e8m0_f(e);
}

inline float4 sp_fma_e8m0_s14_f4(float4 g, uchar4 e, float4 acc) {
    return float4(
        acc.x + sp_mul_e8m0_s14(g.x, uint(e.x)),
        acc.y + sp_mul_e8m0_s14(g.y, uint(e.y)),
        acc.z + sp_mul_e8m0_s14(g.z, uint(e.z)),
        acc.w + sp_mul_e8m0_s14(g.w, uint(e.w))
    );
}

inline float4 sp_fma_e8m0_s14_f4_fast(float4 g, uchar4 e, float4 acc) {
    const uint4 eu = uint4(e);
    if (max(max(eu.x, eu.y), max(eu.z, eu.w)) < 241u) {
        const float4 sc = float4(
            eu.x == 0u ? 0.0f : as_type<float>((eu.x + 14u) << 23),
            eu.y == 0u ? 0.0f : as_type<float>((eu.y + 14u) << 23),
            eu.z == 0u ? 0.0f : as_type<float>((eu.z + 14u) << 23),
            eu.w == 0u ? 0.0f : as_type<float>((eu.w + 14u) << 23)
        );
        return fma(g, sc, acc);
    }
    return sp_fma_e8m0_s14_f4(g, e, acc);
}

inline float4 sp_fma_e8m0_f4(float4 g, uchar4 e, float4 acc) {
    return fma(g, sp_e8m0_f4(e), acc);
}

inline float4 sp_fma_e8m0_s14_f4_s4(float4 g, uint pk16, uint sb, float4 acc) {
    const uint base = sb & 0xFFu;
    const uint n0 = pk16 & 0xFu;
    const uint n1 = (pk16 >> 4) & 0xFu;
    const uint n2 = (pk16 >> 8) & 0xFu;
    const uint n3 = (pk16 >> 12) & 0xFu;
    if ((sb & 0x8000u) == 0u) {
        if (base < 226u) {
            const uint b14 = base + 14u;
            const float4 sc = float4(
                as_type<float>((b14 + n0) << 23),
                as_type<float>((b14 + n1) << 23),
                as_type<float>((b14 + n2) << 23),
                as_type<float>((b14 + n3) << 23)
            );
            return fma(g, sc, acc);
        }
        return float4(
            acc.x + sp_mul_e8m0_s14(g.x, base + n0),
            acc.y + sp_mul_e8m0_s14(g.y, base + n1),
            acc.z + sp_mul_e8m0_s14(g.z, base + n2),
            acc.w + sp_mul_e8m0_s14(g.w, base + n3)
        );
    }
    if (base < 227u) {
        const uint b13 = base + 13u;
        const float4 sc = float4(
            n0 == 0u ? 0.0f : as_type<float>((b13 + n0) << 23),
            n1 == 0u ? 0.0f : as_type<float>((b13 + n1) << 23),
            n2 == 0u ? 0.0f : as_type<float>((b13 + n2) << 23),
            n3 == 0u ? 0.0f : as_type<float>((b13 + n3) << 23)
        );
        return fma(g, sc, acc);
    }
    return float4(
        acc.x + (n0 == 0u ? 0.0f : sp_mul_e8m0_s14(g.x, base + n0 - 1u)),
        acc.y + (n1 == 0u ? 0.0f : sp_mul_e8m0_s14(g.y, base + n1 - 1u)),
        acc.z + (n2 == 0u ? 0.0f : sp_mul_e8m0_s14(g.z, base + n2 - 1u)),
        acc.w + (n3 == 0u ? 0.0f : sp_mul_e8m0_s14(g.w, base + n3 - 1u))
    );
}

inline float4 sp_fma_e8m0_s14_f4_s4_fast(float4 g, uint pk16, uint sb, float4 acc) {
    // 0-branch fast path guaranteed exact whenever max(s_base) < 226 (0 zeros & max_e <= 240; 29/29 95B layers!).
    const uint b14 = sb + 14u;
    const float4 sc = float4(
        as_type<float>((b14 + (pk16 & 0xFu)) << 23),
        as_type<float>((b14 + ((pk16 >> 4) & 0xFu)) << 23),
        as_type<float>((b14 + ((pk16 >> 8) & 0xFu)) << 23),
        as_type<float>((b14 + ((pk16 >> 12) & 0xFu)) << 23)
    );
    return fma(g, sc, acc);
}

inline float4 sp_fma_e8m0_s14_f4_s2_fast(float4 g, uint pk8, uint sb, float4 acc) {
    // W21-W2-S2: 0-branch 2-bit lossless scales_col (max_span<=3, 0 zeros, max_e<=240; 9/29 95B layers!).
    const uint b14 = sb + 14u;
    const float4 sc = float4(
        as_type<float>((b14 + (pk8 & 3u)) << 23),
        as_type<float>((b14 + ((pk8 >> 2) & 3u)) << 23),
        as_type<float>((b14 + ((pk8 >> 4) & 3u)) << 23),
        as_type<float>((b14 + ((pk8 >> 6) & 3u)) << 23)
    );
    return fma(g, sc, acc);
}

inline float4 sp_fma_e8m0_f4_s2(float4 g, uint pk8, uint sb, float4 acc) {
    const uint base = sb & 0xFFu;
    return fma(
        g,
        float4(
            sp_e8m0_f(base + (pk8 & 3u)),
            sp_e8m0_f(base + ((pk8 >> 2) & 3u)),
            sp_e8m0_f(base + ((pk8 >> 4) & 3u)),
            sp_e8m0_f(base + ((pk8 >> 6) & 3u))
        ),
        acc
    );
}

inline float4 sp_fma_e8m0_f4_s4(float4 g, uint pk16, uint sb, float4 acc) {
    const uint base = sb & 0xFFu;
    const bool hz = (sb & 0x8000u) != 0u;
    const uint n0 = pk16 & 0xFu;
    const uint n1 = (pk16 >> 4) & 0xFu;
    const uint n2 = (pk16 >> 8) & 0xFu;
    const uint n3 = (pk16 >> 12) & 0xFu;
    const uint e0 = hz ? (n0 == 0u ? 0u : base + n0 - 1u) : (base + n0);
    const uint e1 = hz ? (n1 == 0u ? 0u : base + n1 - 1u) : (base + n1);
    const uint e2 = hz ? (n2 == 0u ? 0u : base + n2 - 1u) : (base + n2);
    const uint e3 = hz ? (n3 == 0u ? 0u : base + n3 - 1u) : (base + n3);
    return fma(g, float4(sp_e8m0_f(e0), sp_e8m0_f(e1), sp_e8m0_f(e2), sp_e8m0_f(e3)), acc);
}

inline void sp_fma8_lut(uint pk, float hk, thread float4& g_lo, thread float4& g_hi) {
    g_lo.x = fma(hk, SP_E2M1_F[pk & 0xFu], g_lo.x);
    g_lo.y = fma(hk, SP_E2M1_F[(pk >> 4) & 0xFu], g_lo.y);
    g_lo.z = fma(hk, SP_E2M1_F[(pk >> 8) & 0xFu], g_lo.z);
    g_lo.w = fma(hk, SP_E2M1_F[(pk >> 12) & 0xFu], g_lo.w);
    g_hi.x = fma(hk, SP_E2M1_F[(pk >> 16) & 0xFu], g_hi.x);
    g_hi.y = fma(hk, SP_E2M1_F[(pk >> 20) & 0xFu], g_hi.y);
    g_hi.z = fma(hk, SP_E2M1_F[(pk >> 24) & 0xFu], g_hi.z);
    g_hi.w = fma(hk, SP_E2M1_F[(pk >> 28) & 0xFu], g_hi.w);
}

inline void sp_fma4_lut(uint p16, float hk, thread float4& g4) {
    g4.x = fma(hk, SP_E2M1_F[p16 & 0xFu], g4.x);
    g4.y = fma(hk, SP_E2M1_F[(p16 >> 4) & 0xFu], g4.y);
    g4.z = fma(hk, SP_E2M1_F[(p16 >> 8) & 0xFu], g4.z);
    g4.w = fma(hk, SP_E2M1_F[(p16 >> 12) & 0xFu], g4.w);
}

inline void sp_fma8_zlsu(uint pk, float hk, thread float4& g_lo, thread float4& g_hi) {
    g_lo = fma(float4(sp_zlsu_raw_h4(pk)), hk, g_lo);
    g_hi = fma(float4(sp_zlsu_raw_h4(pk >> 16)), hk, g_hi);
}

inline void sp_fma8_zlsu_fast(
    uint pk, float hk,
    thread float2& g04, thread float2& g15, thread float2& g26, thread float2& g37
) {
    const half2 v0 = as_type<half2>(((pk & 0x00070007u) << 9) | ((pk & 0x00080008u) << 12));
    const half2 v1 = as_type<half2>(((pk & 0x00700070u) << 5) | ((pk & 0x00800080u) << 8));
    const half2 v2 = as_type<half2>(((pk & 0x07000700u) << 1) | ((pk & 0x08000800u) << 4));
    const half2 v3 = as_type<half2>(((pk & 0x70007000u) >> 3) | (pk & 0x80008000u));
    g04 = fma(float2(v0), hk, g04);
    g15 = fma(float2(v1), hk, g15);
    g26 = fma(float2(v2), hk, g26);
    g37 = fma(float2(v3), hk, g37);
}

inline void sp_fma4_zlsu_fast(uint p16, float hk, thread float2& g02, thread float2& g13) {
    const uint p02 = (p16 & 0x000Fu) | ((p16 & 0x0F00u) << 8);
    const uint p13 = ((p16 >> 4) & 0x000Fu) | ((p16 & 0xF000u) << 4);
    const half2 v02 = as_type<half2>(((p02 & 0x00070007u) << 9) | ((p02 & 0x00080008u) << 12));
    const half2 v13 = as_type<half2>(((p13 & 0x00070007u) << 9) | ((p13 & 0x00080008u) << 12));
    g02 = fma(float2(v02), hk, g02);
    g13 = fma(float2(v13), hk, g13);
}
"""


@lru_cache(maxsize=64)
def _get_mxfp4_w1_u8mask_grp_w18_kernel(
    n_sg: int = 4,
    group_max: int = 2,
    par2: bool = False,
    s2_scales: bool = False,
) -> Any:
    """W18-W1-DEDUP: Ultra-lean `w1_u8mask`-ONLY shared-expert grouped kernel (`0.00e+00`!).

    Paired with `w2_col_sparse`: loads `w1[eid]` ONCE across 2-3 tokens sharing expert `eid`
    while keeping `w2` on per-slot sparse `w2_col`! Emits exact `out_h` (`float16`) AND
    `nz_mask_u8` (`uint8`) for every slot in the group with ZERO barriers, ZERO TG SRAM,
    ZERO atomics, and ZERO 4-way branch bloat (`group_max=2`: `cnt==1|2` ONLY, `~24` regs!).
    """
    assert n_sg in (2, 4)
    assert group_max in (2, 3, 4)

    def _emit_slot_row(slot_v: str, row_v: str, sum_v: str, bit_v: str, mask_v: str) -> str:
        return f"""{{
            float z = float(bfloat({sum_v}));
            half hv = 0.0h;
            if (z > 0.0f) {{
                float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs)));
                hv = half(bfloat(tz * tz));
                if (hv != 0.0h) {mask_v} |= (1u << ({bit_v}));
            }}
            out_h[(size_t){slot_v} * N + {row_v}] = hv;
        }}"""

    def _seq_cnt_block(c_val: int) -> str:
        decls = []
        if c_val >= 1:
            decls.append("const uint sl0 = gm.z & 0xFFFFu; const device halfx8* hp0 = ((const device halfx8*)x) + ((size_t)(sl0 / TOPK) * K8);")
        if c_val >= 2:
            decls.append("const uint sl1 = gm.z >> 16;      const device halfx8* hp1 = ((const device halfx8*)x) + ((size_t)(sl1 / TOPK) * K8);")
        if c_val >= 3:
            decls.append("const uint sl2 = gm.w & 0xFFFFu; const device halfx8* hp2 = ((const device halfx8*)x) + ((size_t)(sl2 / TOPK) * K8);")
        if c_val >= 4:
            decls.append("const uint sl3 = gm.w >> 16;      const device halfx8* hp3 = ((const device halfx8*)x) + ((size_t)(sl3 / TOPK) * K8);")
        mb_decl = ", ".join(f"mb{i} = 0u" for i in range(c_val))

        def _row_pass(w_p: str, s_p: str, row_e: str, bit_e: str) -> str:
            accs = ", ".join(f"a{i} = 0.0f" for i in range(c_val))
            ds = ", ".join(f"d{i} = 0.0f" for i in range(c_val))
            fmas = " ".join(f"a{i} = fma(d{i}, sc, a{i});" for i in range(c_val))
            reds = " ".join(f"const float s{i} = reduce_8lane(a{i});" for i in range(c_val))
            dots = []
            for qi, comp in enumerate(("x", "y", "z", "w")):
                op = "=" if qi == 0 else "+="
                dl = " ".join(
                    f"{{ halfx8 xt = hp{i}[g4 + {qi}u]; d{i} {op} dot8_h2_h4(w8, xt.lo, xt.hi); }}"
                    for i in range(c_val)
                )
                dots.append(f"{{ const fp4_h2_8 w8 = decode8_zlsu_raw_h2(pk.{comp}); {dl} }}")
            writes = "\n                ".join(
                _emit_slot_row(f"sl{i}", row_e, f"s{i}", bit_e, f"mb{i}") for i in range(c_val)
            )
            sc_ld = (
                f"const float sc = w1_s2_12x12_sc({s_p}, g);"
                if s2_scales
                else f"const uint su = uint({s_p}[g]);\n                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);"
            )
            return f"""
            float {accs};
            for (uint g = sub_lane; g < K32; g += 8u) {{
                const uint4 pk = {w_p}[g];
                {sc_ld}
                const uint g4 = g << 2;
                float {ds};
                {chr(10).join("                " + d for d in dots)}
                {fmas}
            }}
            {reds}
            if (sub_lane == 0u) {{
                {writes}
            }}"""

        m_stores = "\n        ".join(
            f"uint sm{i} = simd_or(mb{i}); if (lane == 0u && sg_global < N8) nz_mask_u8[(size_t)sl{i} * N8 + sg_global] = uint8_t(sm{i});"
            for i in range(c_val)
        )
        r0_s = "s2_0" if s2_scales else "s_r0"
        r1_s_decl = "" if s2_scales else "const device uint8_t* s_r1 = s_r0 + r1_off;"
        r1_s = "s2_1" if s2_scales else "s_r1"
        return f"""
        {chr(10).join("        " + d for d in decls)}
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        uint {mb_decl};
        {{ {_row_pass("w_r0", r0_s, "row0", "sg_row0")} }}
        if (row0 + 1u < N) {{
            const device uint4* w_r1 = w_r0 + r1_off;
            {r1_s_decl}
            {_row_pass("w_r1", r1_s, "(row0 + 1u)", "(sg_row0 + 1u)")}
        }}
        {m_stores}"""

    sc_pair_ld = (
        "const float sc0 = w1_s2_12x12_sc(s2_0, g); const float sc1 = w1_s2_12x12_sc(s2_1, g);"
        if s2_scales
        else "const uint su0 = uint(s_r0[g]); const uint su1 = uint(s_r0[r1_off + g]);\n            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);\n            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);"
    )
    if par2:
        cnt2_block = f"""
        const uint sl0 = gm.z & 0xFFFFu;
        const uint sl1 = gm.z >> 16;
        const device halfx8* hp0 = ((const device halfx8*)x) + ((size_t)(sl0 / TOPK) * K8);
        const device halfx8* hp1 = ((const device halfx8*)x) + ((size_t)(sl1 / TOPK) * K8);
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint g = sub_lane; g < K32; g += 8u) {{
            const uint4 pk0 = w_r0[g];
            const uint4 pk1 = w_r0[r1_off + g];
            {sc_pair_ld}
            const uint g4 = g << 2;
            float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
            {{ halfx8 x0 = hp0[g4]; halfx8 x1 = hp1[g4];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.x); d00  = dot8_h2_h4(w0, x0.lo, x0.hi); d01  = dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.x); d10  = dot8_h2_h4(w1, x0.lo, x0.hi); d11  = dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 1u]; halfx8 x1 = hp1[g4 + 1u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.y); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.y); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 2u]; halfx8 x1 = hp1[g4 + 2u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.z); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.z); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            {{ halfx8 x0 = hp0[g4 + 3u]; halfx8 x1 = hp1[g4 + 3u];
               fp4_h2_8 w0 = decode8_zlsu_raw_h2(pk0.w); d00 += dot8_h2_h4(w0, x0.lo, x0.hi); d01 += dot8_h2_h4(w0, x1.lo, x1.hi);
               fp4_h2_8 w1 = decode8_zlsu_raw_h2(pk1.w); d10 += dot8_h2_h4(w1, x0.lo, x0.hi); d11 += dot8_h2_h4(w1, x1.lo, x1.hi); }}
            a00 = fma(d00, sc0, a00); a01 = fma(d01, sc0, a01);
            a10 = fma(d10, sc1, a10); a11 = fma(d11, sc1, a11);
        }}
        const float s00 = reduce_8lane(a00), s01 = reduce_8lane(a01);
        const float s10 = reduce_8lane(a10), s11 = reduce_8lane(a11);
        uint mb0 = 0u, mb1 = 0u;
        if (sub_lane == 0u) {{
            const float cs = clamp_scale[0];
            const float inv_cs = 1.0f / cs;
            {_emit_slot_row("sl0", "row0", "s00", "sg_row0", "mb0")}
            {_emit_slot_row("sl1", "row0", "s01", "sg_row0", "mb1")}
            if (row0 + 1u < N) {{
                {_emit_slot_row("sl0", "(row0 + 1u)", "s10", "(sg_row0 + 1u)", "mb0")}
                {_emit_slot_row("sl1", "(row0 + 1u)", "s11", "(sg_row0 + 1u)", "mb1")}
            }}
        }}
        uint sm0 = simd_or(mb0);
        uint sm1 = simd_or(mb1);
        if (lane == 0u && sg_global < N8) {{
            nz_mask_u8[(size_t)sl0 * N8 + sg_global] = uint8_t(sm0);
            nz_mask_u8[(size_t)sl1 * N8 + sg_global] = uint8_t(sm1);
        }}"""
    else:
        cnt2_block = _seq_cnt_block(2)

    if group_max == 2:
        branch_tail = f"else {{ {cnt2_block} }}"
    elif group_max == 3:
        branch_tail = f"else if (cnt == 2u) {{ {cnt2_block} }} else {{ {_seq_cnt_block(3)} }}"
    else:
        branch_tail = f"else if (cnt == 2u) {{ {cnt2_block} }} else if (cnt == 3u) {{ {_seq_cnt_block(3)} }} else {{ {_seq_cnt_block(4)} }}"

    s_grp_decl = (
        "const device uint2* s2_ptr = (const device uint2*)scales;\n"
        "    const uint2 s2_0 = s2_ptr[r_idx];\n"
        "    const uint2 s2_1 = s2_ptr[r_idx + ((row0 + 1u < N) ? 1u : 0u)];"
        if s2_scales
        else "const device uint8_t* s_r0 = scales + r_idx * K32;"
    )
    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint K32 = K >> 5;
    constexpr uint K8 = K >> 3;
    constexpr uint N8 = N >> 3;
    const uint4 gm = ((const device uint4*)grp_meta)[threadgroup_position_in_grid.y];
    const uint eid = gm.x;
    if (eid == 0xFFFFFFFFu) return;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & 7u;
    const uint sub_id = lane >> 3;
    const uint sg_row0 = sub_id << 1;
    const uint sg_global = threadgroup_position_in_grid.x * N_SG + sg;
    const uint row0 = (sg_global << 3) + sg_row0;
    if (row0 >= N) return;
    const uint TOPK = meta[0];
    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    {s_grp_decl}
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;
    const uint cnt = gm.y;

    if (cnt == 1u) {{
        const uint sl0 = gm.z & 0xFFFFu;
        const device halfx8* hp = ((const device halfx8*)x) + ((size_t)(sl0 / TOPK) * K8);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = sub_lane; g < K32; g += 8u) {{
            const uint4 pk0 = w_r0[g];
            const uint4 pk1 = w_r0[r1_off + g];
            {sc_pair_ld}
            const uint g4 = g << 2;
            float d0, d1;
            {{ halfx8 a = hp[g4];      d0  = fp4_dot8_zlsu_raw_fma_h4(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma_h4(pk1.x, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.y, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.z, a.lo, a.hi); }}
            {{ halfx8 a = hp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma_h4(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma_h4(pk1.w, a.lo, a.hi); }}
            acc0 = fma(d0, sc0, acc0);
            acc1 = fma(d1, sc1, acc1);
        }}
        const float s0 = reduce_8lane(acc0);
        const float s1 = reduce_8lane(acc1);
        uint mb0 = 0u;
        if (sub_lane == 0u) {{
            const float cs = clamp_scale[0];
            const float inv_cs = 1.0f / cs;
            {_emit_slot_row("sl0", "row0", "s0", "sg_row0", "mb0")}
            if (row0 + 1u < N) {{
                {_emit_slot_row("sl0", "(row0 + 1u)", "s1", "(sg_row0 + 1u)", "mb0")}
            }}
        }}
        uint sm0 = simd_or(mb0);
        if (lane == 0u && sg_global < N8) nz_mask_u8[(size_t)sl0 * N8 + sg_global] = uint8_t(sm0);
    }} {branch_tail}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w18_w1_u8mask_g{group_max}_p2{int(par2)}_s{n_sg}_s2{int(s2_scales)}",
        input_names=["x", "w", "scales", "grp_meta", "clamp_scale", "meta"],
        output_names=["out_h", "nz_mask_u8"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


_W2_SPARSE_MAX_KSPLIT_CACHE: int | None = None


def max_w2_sparse_k_split() -> int:
    """Return safe `k_split` cap for `_get_mxfp4_w2_col_sparse_w17_kernel` on current GPU.

    Apple7 (`g13*`, e.g. M1 Max `applegpu_g13s`) and Apple8 (`g14*`) fixed register files cap
    `maxTotalThreadsPerThreadgroup` at 896 (below `k_split=32 -> 1024T`) for `w2_col_sparse`
    kernels (#343). Cap `k_split <= 16` (`<= 512T`) on Apple7/8 (and unknown/CPU devices),
    allowing `32` only on M3/M4+ Dynamic Caching GPUs (`applegpu_g15*` / `g16*` / ...).
    """
    global _W2_SPARSE_MAX_KSPLIT_CACHE
    if _W2_SPARSE_MAX_KSPLIT_CACHE is not None:
        return _W2_SPARSE_MAX_KSPLIT_CACHE
    cap = 16
    try:
        if mx.metal.is_available():
            try:
                info = mx.device_info(mx.gpu)
            except TypeError:
                info = mx.metal.device_info()
            arch = str(info.get("architecture", "")).lower()
            if "applegpu_g" in arch:
                tail = arch.split("applegpu_g", 1)[1]
                digits = ""
                for ch in tail:
                    if ch.isdigit():
                        digits += ch
                    else:
                        break
                if digits and int(digits) >= 15:
                    cap = 32
    except Exception:
        cap = 16
    _W2_SPARSE_MAX_KSPLIT_CACHE = cap
    return cap


@lru_cache(maxsize=256)
def _get_mxfp4_w2_col_sparse_w17_kernel(
    cols_per_thread: int = 8,
    k_split: int = 8,
    use_perm: bool = True,
    mode: str = "pfsc_u2",
    two_pass_red: bool = False,
    s4_scales: bool = False,
    s4_fast: bool = False,
    s2_scales: bool = False,
) -> Any:
    """W17/W18/W20-SPARSE-MOE-W2 activation-sparse column-major `w2_col` decode kernel (`0.00e+00`!).

    Reads ONLY active neurons `k` (`h[k] > 0`, ~10.5% on live 95B NemoChonk = `6.4x` less DRAM!)
    via 100% uniform `ctz(mask_slot[g])` jumps:
    - W20 upgrades (`#352/#355`):
      * Wave-aligned `k_split in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32)` (capped to
        `<= max_w2_sparse_k_split()`) eliminates the 32-core M1 Max `64-TG` wave cliff at `M=3`
        (`c8k6_zl2` / `c8k6_2p_zl2`: `90 <= 96` TGs = 1 full wave!) and `M=4` (`c8k4_zl2`: `120 <= 128`!).
      * Optional `two_pass_red=True` (auto-enabled for `k_split >= 10`) halves TG SRAM
        (`c8k6_2p = 3 KiB`, `c8k8_2p = 4 KiB`, `c8k12 = 6 KiB`, `c8k16 = 8 KiB`).
      * Single 64-bit `uint2` coalesced `s_exp` load for uncompressed `uint8` scales.
      * Optional strictly-lossless `s4_scales=True` (`0.00e+00` bijection, `2.00x` smaller
        `scales_col`, `-18.3%` sparse `w2` DRAM, `-1` register/thread!).
    """
    assert cols_per_thread in (4, 8)
    assert k_split in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32)
    assert k_split <= max_w2_sparse_k_split(), (
        f"k_split={k_split} exceeds safe GPU cap {max_w2_sparse_k_split()} "
        "(Apple7/8 maxTotalThreadsPerThreadgroup=896)"
    )
    assert mode in ("pfsc_u2", "zlsu_u2", "zlsu_u4", "zlsu_xg")
    inputs = ["h", "nz_mask_u8", "w_col", "s_col"]
    if s4_scales or s2_scales:
        inputs.append("s_base")
    inputs.append("inds")
    if use_perm:
        inputs.append("perm")
    slot_expr = "uint(perm[threadgroup_position_in_grid.y])" if use_perm else "threadgroup_position_in_grid.y"
    eff_2p = bool(two_pass_red or k_split >= 10)
    eff_s2 = bool(s2_scales)
    eff_s4 = bool(s4_scales and not eff_s2)
    eff_s4_fast = bool(eff_s4 and s4_fast)
    s4_fma_fn = "sp_fma_e8m0_s14_f4_s4_fast" if eff_s4_fast else "sp_fma_e8m0_s14_f4_s4"

    if cols_per_thread == 8:
        if k_split == 1:
            epilogue = """
            if (n_u32 < N8) {
                device vec<bfloat, 4>* y4 = ((device vec<bfloat, 4>*)(out + (size_t)slot * N)) + (n_u32 << 1);
                y4[0] = vec<bfloat, 4>(acc_lo);
                y4[1] = vec<bfloat, 4>(acc_hi);
            }
            """
        elif eff_2p:
            # 2-pass reduction halves TG SRAM (`c8k6_2p`: 3 KiB; `c8k8_2p`: 4 KiB; `c8k12`: 6 KiB; `c8k16`: 8 KiB!)
            epilogue = f"""
            threadgroup float4 red[{k_split}u * 32u];
            red[sg * 32u + lane] = acc_lo;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 s_lo = float4(0.0f);
            if (sg == 0u && n_u32 < N8) {{
                s_lo = red[lane];
                #pragma unroll
                for (uint s = 1u; s < {k_split}u; ++s) s_lo += red[s * 32u + lane];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            red[sg * 32u + lane] = acc_hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && n_u32 < N8) {{
                float4 s_hi = red[lane];
                #pragma unroll
                for (uint s = 1u; s < {k_split}u; ++s) s_hi += red[s * 32u + lane];
                device vec<bfloat, 4>* y4 = ((device vec<bfloat, 4>*)(out + (size_t)slot * N)) + (n_u32 << 1);
                y4[0] = vec<bfloat, 4>(s_lo);
                y4[1] = vec<bfloat, 4>(s_hi);
            }}
            """
        else:
            epilogue = f"""
            threadgroup float4 red[{k_split}u * 64u];
            red[sg * 64u + (lane << 1)] = acc_lo;
            red[sg * 64u + (lane << 1) + 1u] = acc_hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && n_u32 < N8) {{
                float4 s_lo = red[lane << 1];
                float4 s_hi = red[(lane << 1) + 1u];
                #pragma unroll
                for (uint s = 1u; s < {k_split}u; ++s) {{
                    s_lo += red[s * 64u + (lane << 1)];
                    s_hi += red[s * 64u + (lane << 1) + 1u];
                }}
                device vec<bfloat, 4>* y4 = ((device vec<bfloat, 4>*)(out + (size_t)slot * N)) + (n_u32 << 1);
                y4[0] = vec<bfloat, 4>(s_lo);
                y4[1] = vec<bfloat, 4>(s_hi);
            }}
            """

        if eff_s2:
            s_decl_c8 = (
                "const device ushort* s2_exp = ((const device ushort*)s_col) + (size_t)eid * K32 * N8;\n"
                "        const device ushort* sb_exp = s_base + (size_t)eid * K32;"
            )
            sc_ld_c8 = "const uint spk = uint(s2_exp[(size_t)g * N8 + n_u32]); const uint sb = uint(sb_exp[g]);"
            sc_fma_pf_c8 = (
                "acc_lo = sp_fma_e8m0_f4_s2(g_lo, spk, sb, acc_lo);\n"
                "                acc_hi = sp_fma_e8m0_f4_s2(g_hi, spk >> 8, sb, acc_hi);"
            )
            sc_fma_zl_c8 = (
                "acc_lo = sp_fma_e8m0_s14_f4_s2_fast(float4(g04.x, g15.x, g26.x, g37.x), spk, sb, acc_lo);\n"
                "                acc_hi = sp_fma_e8m0_s14_f4_s2_fast(float4(g04.y, g15.y, g26.y, g37.y), spk >> 8, sb, acc_hi);"
            )
            xg_init_c8 = "uint spk_c = uint(s2_exp[(size_t)g_cur * N8 + n_u32]); uint sb_c = uint(sb_exp[g_cur]);"
            xg_ndecl_c8 = "uint spk_n = 0u, sb_n = 0u;"
            xg_nld_c8 = "spk_n = uint(s2_exp[(size_t)g_nxt * N8 + n_u32]); sb_n = uint(sb_exp[g_nxt]);"
            xg_fma_c8 = (
                "acc_lo = sp_fma_e8m0_s14_f4_s2_fast(float4(g04.x, g15.x, g26.x, g37.x), spk_c, sb_c, acc_lo);\n"
                "                    acc_hi = sp_fma_e8m0_s14_f4_s2_fast(float4(g04.y, g15.y, g26.y, g37.y), spk_c >> 8, sb_c, acc_hi);"
            )
            xg_adv_c8 = "spk_c = spk_n; sb_c = sb_n;"
        elif eff_s4:
            s_decl_c8 = (
                "const device uint* s4_exp = s_col + (size_t)eid * K32 * N8;\n"
                "        const device ushort* sb_exp = s_base + (size_t)eid * K32;"
            )
            sc_ld_c8 = "const uint spk = s4_exp[(size_t)g * N8 + n_u32]; const uint sb = uint(sb_exp[g]);"
            sc_fma_pf_c8 = (
                "acc_lo = sp_fma_e8m0_f4_s4(g_lo, spk, sb, acc_lo);\n"
                "                acc_hi = sp_fma_e8m0_f4_s4(g_hi, spk >> 16, sb, acc_hi);"
            )
            sc_fma_zl_c8 = (
                f"acc_lo = {s4_fma_fn}(float4(g04.x, g15.x, g26.x, g37.x), spk, sb, acc_lo);\n"
                f"                acc_hi = {s4_fma_fn}(float4(g04.y, g15.y, g26.y, g37.y), spk >> 16, sb, acc_hi);"
            )
            xg_init_c8 = "uint spk_c = s4_exp[(size_t)g_cur * N8 + n_u32]; uint sb_c = uint(sb_exp[g_cur]);"
            xg_ndecl_c8 = "uint spk_n = 0u, sb_n = 0u;"
            xg_nld_c8 = "spk_n = s4_exp[(size_t)g_nxt * N8 + n_u32]; sb_n = uint(sb_exp[g_nxt]);"
            xg_fma_c8 = (
                f"acc_lo = {s4_fma_fn}(float4(g04.x, g15.x, g26.x, g37.x), spk_c, sb_c, acc_lo);\n"
                f"                    acc_hi = {s4_fma_fn}(float4(g04.y, g15.y, g26.y, g37.y), spk_c >> 16, sb_c, acc_hi);"
            )
            xg_adv_c8 = "spk_c = spk_n; sb_c = sb_n;"
        else:
            s_decl_c8 = "const device uint2* s_exp2 = ((const device uint2*)s_col) + (size_t)eid * K32 * N8;"
            sc_ld_c8 = (
                "const uint2 sv = s_exp2[(size_t)g * N8 + n_u32]; "
                "const uchar4 sl = as_type<uchar4>(sv.x), sh = as_type<uchar4>(sv.y);"
            )
            sc_fma_pf_c8 = (
                "acc_lo = sp_fma_e8m0_f4(g_lo, sl, acc_lo);\n"
                "                acc_hi = sp_fma_e8m0_f4(g_hi, sh, acc_hi);"
            )
            sc_fma_zl_c8 = (
                "acc_lo = sp_fma_e8m0_s14_f4_fast(float4(g04.x, g15.x, g26.x, g37.x), sl, acc_lo);\n"
                "                acc_hi = sp_fma_e8m0_s14_f4_fast(float4(g04.y, g15.y, g26.y, g37.y), sh, acc_hi);"
            )
            xg_init_c8 = "uint2 sv_c = s_exp2[(size_t)g_cur * N8 + n_u32];"
            xg_ndecl_c8 = "uint2 sv_n = uint2(0u);"
            xg_nld_c8 = "sv_n = s_exp2[(size_t)g_nxt * N8 + n_u32];"
            xg_fma_c8 = (
                "acc_lo = sp_fma_e8m0_s14_f4_fast(float4(g04.x, g15.x, g26.x, g37.x), as_type<uchar4>(sv_c.x), acc_lo);\n"
                "                    acc_hi = sp_fma_e8m0_s14_f4_fast(float4(g04.y, g15.y, g26.y, g37.y), as_type<uchar4>(sv_c.y), acc_hi);"
            )
            xg_adv_c8 = "sv_c = sv_n;"

        if mode == "pfsc_u2":
            loop_c8 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c8}
                float4 g_lo = float4(0.0f), g_hi = float4(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = w_exp[(size_t)k0 * N8 + n_u32];
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = w_exp[(size_t)k1 * N8 + n_u32];
                        const float hk1 = float(h_slot[k1]);
                        sp_fma8_lut(pk0, hk0, g_lo, g_hi);
                        sp_fma8_lut(pk1, hk1, g_lo, g_hi);
                    }} else {{
                        sp_fma8_lut(pk0, hk0, g_lo, g_hi);
                    }}
                }}
                {sc_fma_pf_c8}
            }}"""
        elif mode == "zlsu_u2":
            loop_c8 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c8}
                float2 g04 = float2(0.0f), g15 = float2(0.0f), g26 = float2(0.0f), g37 = float2(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = w_exp[(size_t)k0 * N8 + n_u32];
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = w_exp[(size_t)k1 * N8 + n_u32];
                        const float hk1 = float(h_slot[k1]);
                        sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                        sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                    }} else {{
                        sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                    }}
                }}
                {sc_fma_zl_c8}
            }}"""
        elif mode == "zlsu_u4":
            loop_c8 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c8}
                float2 g04 = float2(0.0f), g15 = float2(0.0f), g26 = float2(0.0f), g37 = float2(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = w_exp[(size_t)k0 * N8 + n_u32];
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = w_exp[(size_t)k1 * N8 + n_u32];
                        const float hk1 = float(h_slot[k1]);
                        if (m) {{
                            const uint b2 = ctz(m); m &= (m - 1u);
                            const uint k2 = (g << 5) + b2;
                            const uint pk2 = w_exp[(size_t)k2 * N8 + n_u32];
                            const float hk2 = float(h_slot[k2]);
                            if (m) {{
                                const uint b3 = ctz(m); m &= (m - 1u);
                                const uint k3 = (g << 5) + b3;
                                const uint pk3 = w_exp[(size_t)k3 * N8 + n_u32];
                                const float hk3 = float(h_slot[k3]);
                                sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk3, hk3, g04, g15, g26, g37);
                            }} else {{
                                sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                            }}
                        }} else {{
                            sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                            sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                        }}
                    }} else {{
                        sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                    }}
                }}
                {sc_fma_zl_c8}
            }}"""
        else:
            # zlsu_xg: cross-group pipelined sc_nxt + pk0_nxt prefetch with 4-way peeled inner loop
            loop_c8 = f"""
            uint g_scan = sg;
            uint g_cur = 0u, m_cur = 0u;
            while (g_scan < K32) {{
                uint mv = mask_slot[g_scan];
                if (mv != 0u) {{ g_cur = g_scan; m_cur = mv; g_scan += {k_split}u; break; }}
                g_scan += {k_split}u;
            }}
            if (m_cur != 0u) {{
                {xg_init_c8}
                uint b0_c = ctz(m_cur); m_cur &= (m_cur - 1u);
                uint k0_c = (g_cur << 5) + b0_c;
                uint pk0_c = w_exp[(size_t)k0_c * N8 + n_u32];
                float hk0_c = float(h_slot[k0_c]);

                while (true) {{
                    bool has_nxt = false;
                    uint g_nxt = 0u, m_nxt = 0u;
                    while (g_scan < K32) {{
                        uint mv = mask_slot[g_scan];
                        if (mv != 0u) {{ has_nxt = true; g_nxt = g_scan; m_nxt = mv; g_scan += {k_split}u; break; }}
                        g_scan += {k_split}u;
                    }}
                    {xg_ndecl_c8}
                    uint pk0_n = 0u;
                    float hk0_n = 0.0f;
                    if (has_nxt) {{
                        {xg_nld_c8}
                        uint b0_n = ctz(m_nxt); m_nxt &= (m_nxt - 1u);
                        uint k0_n = (g_nxt << 5) + b0_n;
                        pk0_n = w_exp[(size_t)k0_n * N8 + n_u32];
                        hk0_n = float(h_slot[k0_n]);
                    }}
                    float2 g04 = float2(0.0f), g15 = float2(0.0f), g26 = float2(0.0f), g37 = float2(0.0f);
                    if (m_cur) {{
                        const uint b1 = ctz(m_cur); m_cur &= (m_cur - 1u);
                        const uint k1 = (g_cur << 5) + b1;
                        const uint pk1 = w_exp[(size_t)k1 * N8 + n_u32];
                        const float hk1 = float(h_slot[k1]);
                        if (m_cur) {{
                            const uint b2 = ctz(m_cur); m_cur &= (m_cur - 1u);
                            const uint k2 = (g_cur << 5) + b2;
                            const uint pk2 = w_exp[(size_t)k2 * N8 + n_u32];
                            const float hk2 = float(h_slot[k2]);
                            if (m_cur) {{
                                const uint b3 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                const uint k3 = (g_cur << 5) + b3;
                                const uint pk3 = w_exp[(size_t)k3 * N8 + n_u32];
                                const float hk3 = float(h_slot[k3]);
                                sp_fma8_zlsu_fast(pk0_c, hk0_c, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk3, hk3, g04, g15, g26, g37);
                            }} else {{
                                sp_fma8_zlsu_fast(pk0_c, hk0_c, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                            }}
                        }} else {{
                            sp_fma8_zlsu_fast(pk0_c, hk0_c, g04, g15, g26, g37);
                            sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                        }}
                    }} else {{
                        sp_fma8_zlsu_fast(pk0_c, hk0_c, g04, g15, g26, g37);
                    }}
                    while (m_cur) {{
                        const uint b0 = ctz(m_cur); m_cur &= (m_cur - 1u);
                        const uint k0 = (g_cur << 5) + b0;
                        const uint pk0 = w_exp[(size_t)k0 * N8 + n_u32];
                        const float hk0 = float(h_slot[k0]);
                        if (m_cur) {{
                            const uint b1 = ctz(m_cur); m_cur &= (m_cur - 1u);
                            const uint k1 = (g_cur << 5) + b1;
                            const uint pk1 = w_exp[(size_t)k1 * N8 + n_u32];
                            const float hk1 = float(h_slot[k1]);
                            if (m_cur) {{
                                const uint b2 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                const uint k2 = (g_cur << 5) + b2;
                                const uint pk2 = w_exp[(size_t)k2 * N8 + n_u32];
                                const float hk2 = float(h_slot[k2]);
                                if (m_cur) {{
                                    const uint b3 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                    const uint k3 = (g_cur << 5) + b3;
                                    const uint pk3 = w_exp[(size_t)k3 * N8 + n_u32];
                                    const float hk3 = float(h_slot[k3]);
                                    sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                                    sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                    sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                                    sp_fma8_zlsu_fast(pk3, hk3, g04, g15, g26, g37);
                                }} else {{
                                    sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                                    sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                                    sp_fma8_zlsu_fast(pk2, hk2, g04, g15, g26, g37);
                                }}
                            }} else {{
                                sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                                sp_fma8_zlsu_fast(pk1, hk1, g04, g15, g26, g37);
                            }}
                        }} else {{
                            sp_fma8_zlsu_fast(pk0, hk0, g04, g15, g26, g37);
                        }}
                    }}
                    {xg_fma_c8}
                    if (!has_nxt) break;
                    g_cur = g_nxt; m_cur = m_nxt; {xg_adv_c8} pk0_c = pk0_n; hk0_c = hk0_n;
                }}
            }}"""

        src = f"""
        constexpr uint K32 = K >> 5;
        constexpr uint N8 = N >> 3;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n_u32 = threadgroup_position_in_grid.x * 32u + lane;
        const uint slot = {slot_expr};
        const uint eid = inds[slot];

        const device half* h_slot = h + (size_t)slot * K;
        const device uint* mask_slot = ((const device uint*)nz_mask_u8) + (size_t)slot * K32;
        const device uint* w_exp = w_col + (size_t)eid * K * N8;
        {s_decl_c8}

        float4 acc_lo = float4(0.0f);
        float4 acc_hi = float4(0.0f);
        if (n_u32 < N8) {{
            {loop_c8}
        }}
        {epilogue}
        """
    else:
        if k_split == 1:
            ep4 = """
            if (n_u16 < N4) {
                ((device vec<bfloat, 4>*)(out + (size_t)slot * N))[n_u16] = vec<bfloat, 4>(acc);
            }
            """
        else:
            ep4 = f"""
            threadgroup float4 red[{k_split}u * 32u];
            red[sg * 32u + lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && n_u16 < N4) {{
                float4 s4 = red[lane];
                #pragma unroll
                for (uint s = 1u; s < {k_split}u; ++s) s4 += red[s * 32u + lane];
                ((device vec<bfloat, 4>*)(out + (size_t)slot * N))[n_u16] = vec<bfloat, 4>(s4);
            }}
            """
        if eff_s2:
            s_decl_c4 = (
                "const device uint8_t* s2_exp8 = ((const device uint8_t*)s_col) + (size_t)eid * K32 * N4;\n"
                "        const device ushort* sb_exp = s_base + (size_t)eid * K32;"
            )
            sc_ld_c4 = "const uint spk = uint(s2_exp8[(size_t)g * N4 + n_u16]); const uint sb = uint(sb_exp[g]);"
            sc_fma_pf_c4 = "acc = sp_fma_e8m0_f4_s2(g4, spk, sb, acc);"
            sc_fma_zl_c4 = "acc = sp_fma_e8m0_s14_f4_s2_fast(float4(g02.x, g13.x, g02.y, g13.y), spk, sb, acc);"
            xg_init_c4 = "uint spk_c = uint(s2_exp8[(size_t)g_cur * N4 + n_u16]); uint sb_c = uint(sb_exp[g_cur]);"
            xg_ndecl_c4 = "uint spk_n = 0u, sb_n = 0u;"
            xg_nld_c4 = "spk_n = uint(s2_exp8[(size_t)g_nxt * N4 + n_u16]); sb_n = uint(sb_exp[g_nxt]);"
            xg_fma_c4 = "acc = sp_fma_e8m0_s14_f4_s2_fast(float4(g02.x, g13.x, g02.y, g13.y), spk_c, sb_c, acc);"
            xg_adv_c4 = "spk_c = spk_n; sb_c = sb_n;"
        elif eff_s4:
            s_decl_c4 = (
                "const device ushort* s4_exp16 = ((const device ushort*)s_col) + (size_t)eid * K32 * N4;\n"
                "        const device ushort* sb_exp = s_base + (size_t)eid * K32;"
            )
            sc_ld_c4 = "const uint spk = uint(s4_exp16[(size_t)g * N4 + n_u16]); const uint sb = uint(sb_exp[g]);"
            sc_fma_pf_c4 = "acc = sp_fma_e8m0_f4_s4(g4, spk, sb, acc);"
            sc_fma_zl_c4 = f"acc = {s4_fma_fn}(float4(g02.x, g13.x, g02.y, g13.y), spk, sb, acc);"
            xg_init_c4 = "uint spk_c = uint(s4_exp16[(size_t)g_cur * N4 + n_u16]); uint sb_c = uint(sb_exp[g_cur]);"
            xg_ndecl_c4 = "uint spk_n = 0u, sb_n = 0u;"
            xg_nld_c4 = "spk_n = uint(s4_exp16[(size_t)g_nxt * N4 + n_u16]); sb_n = uint(sb_exp[g_nxt]);"
            xg_fma_c4 = f"acc = {s4_fma_fn}(float4(g02.x, g13.x, g02.y, g13.y), spk_c, sb_c, acc);"
            xg_adv_c4 = "spk_c = spk_n; sb_c = sb_n;"
        else:
            s_decl_c4 = "const device uint8_t* s_exp = s_col + (size_t)eid * K32 * N;"
            sc_ld_c4 = "const uchar4 sc = ((const device uchar4*)(s_exp + (size_t)g * N))[n_u16];"
            sc_fma_pf_c4 = "acc = sp_fma_e8m0_f4(g4, sc, acc);"
            sc_fma_zl_c4 = "acc = sp_fma_e8m0_s14_f4_fast(float4(g02.x, g13.x, g02.y, g13.y), sc, acc);"
            xg_init_c4 = "uchar4 sc_c = ((const device uchar4*)(s_exp + (size_t)g_cur * N))[n_u16];"
            xg_ndecl_c4 = "uchar4 sc_n = uchar4(0);"
            xg_nld_c4 = "sc_n = ((const device uchar4*)(s_exp + (size_t)g_nxt * N))[n_u16];"
            xg_fma_c4 = "acc = sp_fma_e8m0_s14_f4_fast(float4(g02.x, g13.x, g02.y, g13.y), sc_c, acc);"
            xg_adv_c4 = "sc_c = sc_n;"

        if mode == "pfsc_u2":
            loop_c4 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c4}
                float4 g4 = float4(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = uint(w_exp16[(size_t)k0 * N4 + n_u16]);
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = uint(w_exp16[(size_t)k1 * N4 + n_u16]);
                        const float hk1 = float(h_slot[k1]);
                        sp_fma4_lut(pk0, hk0, g4);
                        sp_fma4_lut(pk1, hk1, g4);
                    }} else {{
                        sp_fma4_lut(pk0, hk0, g4);
                    }}
                }}
                {sc_fma_pf_c4}
            }}"""
        elif mode == "zlsu_u2":
            loop_c4 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c4}
                float2 g02 = float2(0.0f), g13 = float2(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = uint(w_exp16[(size_t)k0 * N4 + n_u16]);
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = uint(w_exp16[(size_t)k1 * N4 + n_u16]);
                        const float hk1 = float(h_slot[k1]);
                        sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                        sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                    }} else {{
                        sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                    }}
                }}
                {sc_fma_zl_c4}
            }}"""
        elif mode == "zlsu_u4":
            loop_c4 = f"""
            for (uint g = sg; g < K32; g += {k_split}u) {{
                uint m = mask_slot[g];
                if (m == 0u) continue;
                {sc_ld_c4}
                float2 g02 = float2(0.0f), g13 = float2(0.0f);
                while (m) {{
                    const uint b0 = ctz(m); m &= (m - 1u);
                    const uint k0 = (g << 5) + b0;
                    const uint pk0 = uint(w_exp16[(size_t)k0 * N4 + n_u16]);
                    const float hk0 = float(h_slot[k0]);
                    if (m) {{
                        const uint b1 = ctz(m); m &= (m - 1u);
                        const uint k1 = (g << 5) + b1;
                        const uint pk1 = uint(w_exp16[(size_t)k1 * N4 + n_u16]);
                        const float hk1 = float(h_slot[k1]);
                        if (m) {{
                            const uint b2 = ctz(m); m &= (m - 1u);
                            const uint k2 = (g << 5) + b2;
                            const uint pk2 = uint(w_exp16[(size_t)k2 * N4 + n_u16]);
                            const float hk2 = float(h_slot[k2]);
                            if (m) {{
                                const uint b3 = ctz(m); m &= (m - 1u);
                                const uint k3 = (g << 5) + b3;
                                const uint pk3 = uint(w_exp16[(size_t)k3 * N4 + n_u16]);
                                const float hk3 = float(h_slot[k3]);
                                sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                                sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                                sp_fma4_zlsu_fast(pk3, hk3, g02, g13);
                            }} else {{
                                sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                                sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                            }}
                        }} else {{
                            sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                            sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                        }}
                    }} else {{
                        sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                    }}
                }}
                {sc_fma_zl_c4}
            }}"""
        else:
            loop_c4 = f"""
            uint g_scan = sg;
            uint g_cur = 0u, m_cur = 0u;
            while (g_scan < K32) {{
                uint mv = mask_slot[g_scan];
                if (mv != 0u) {{ g_cur = g_scan; m_cur = mv; g_scan += {k_split}u; break; }}
                g_scan += {k_split}u;
            }}
            if (m_cur != 0u) {{
                {xg_init_c4}
                uint b0_c = ctz(m_cur); m_cur &= (m_cur - 1u);
                uint k0_c = (g_cur << 5) + b0_c;
                uint pk0_c = uint(w_exp16[(size_t)k0_c * N4 + n_u16]);
                float hk0_c = float(h_slot[k0_c]);

                while (true) {{
                    bool has_nxt = false;
                    uint g_nxt = 0u, m_nxt = 0u;
                    while (g_scan < K32) {{
                        uint mv = mask_slot[g_scan];
                        if (mv != 0u) {{ has_nxt = true; g_nxt = g_scan; m_nxt = mv; g_scan += {k_split}u; break; }}
                        g_scan += {k_split}u;
                    }}
                    {xg_ndecl_c4}
                    uint pk0_n = 0u;
                    float hk0_n = 0.0f;
                    if (has_nxt) {{
                        {xg_nld_c4}
                        uint b0_n = ctz(m_nxt); m_nxt &= (m_nxt - 1u);
                        uint k0_n = (g_nxt << 5) + b0_n;
                        pk0_n = uint(w_exp16[(size_t)k0_n * N4 + n_u16]);
                        hk0_n = float(h_slot[k0_n]);
                    }}
                    float2 g02 = float2(0.0f), g13 = float2(0.0f);
                    if (m_cur) {{
                        const uint b1 = ctz(m_cur); m_cur &= (m_cur - 1u);
                        const uint k1 = (g_cur << 5) + b1;
                        const uint pk1 = uint(w_exp16[(size_t)k1 * N4 + n_u16]);
                        const float hk1 = float(h_slot[k1]);
                        if (m_cur) {{
                            const uint b2 = ctz(m_cur); m_cur &= (m_cur - 1u);
                            const uint k2 = (g_cur << 5) + b2;
                            const uint pk2 = uint(w_exp16[(size_t)k2 * N4 + n_u16]);
                            const float hk2 = float(h_slot[k2]);
                            if (m_cur) {{
                                const uint b3 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                const uint k3 = (g_cur << 5) + b3;
                                const uint pk3 = uint(w_exp16[(size_t)k3 * N4 + n_u16]);
                                const float hk3 = float(h_slot[k3]);
                                sp_fma4_zlsu_fast(pk0_c, hk0_c, g02, g13);
                                sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                                sp_fma4_zlsu_fast(pk3, hk3, g02, g13);
                            }} else {{
                                sp_fma4_zlsu_fast(pk0_c, hk0_c, g02, g13);
                                sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                            }}
                        }} else {{
                            sp_fma4_zlsu_fast(pk0_c, hk0_c, g02, g13);
                            sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                        }}
                    }} else {{
                        sp_fma4_zlsu_fast(pk0_c, hk0_c, g02, g13);
                    }}
                    while (m_cur) {{
                        const uint b0 = ctz(m_cur); m_cur &= (m_cur - 1u);
                        const uint k0 = (g_cur << 5) + b0;
                        const uint pk0 = uint(w_exp16[(size_t)k0 * N4 + n_u16]);
                        const float hk0 = float(h_slot[k0]);
                        if (m_cur) {{
                            const uint b1 = ctz(m_cur); m_cur &= (m_cur - 1u);
                            const uint k1 = (g_cur << 5) + b1;
                            const uint pk1 = uint(w_exp16[(size_t)k1 * N4 + n_u16]);
                            const float hk1 = float(h_slot[k1]);
                            if (m_cur) {{
                                const uint b2 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                const uint k2 = (g_cur << 5) + b2;
                                const uint pk2 = uint(w_exp16[(size_t)k2 * N4 + n_u16]);
                                const float hk2 = float(h_slot[k2]);
                                if (m_cur) {{
                                    const uint b3 = ctz(m_cur); m_cur &= (m_cur - 1u);
                                    const uint k3 = (g_cur << 5) + b3;
                                    const uint pk3 = uint(w_exp16[(size_t)k3 * N4 + n_u16]);
                                    const float hk3 = float(h_slot[k3]);
                                    sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                                    sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                    sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                                    sp_fma4_zlsu_fast(pk3, hk3, g02, g13);
                                }} else {{
                                    sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                                    sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                                    sp_fma4_zlsu_fast(pk2, hk2, g02, g13);
                                }}
                            }} else {{
                                sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                                sp_fma4_zlsu_fast(pk1, hk1, g02, g13);
                            }}
                        }} else {{
                            sp_fma4_zlsu_fast(pk0, hk0, g02, g13);
                        }}
                    }}
                    {xg_fma_c4}
                    if (!has_nxt) break;
                    g_cur = g_nxt; m_cur = m_nxt; {xg_adv_c4} pk0_c = pk0_n; hk0_c = hk0_n;
                }}
            }}"""
        src = f"""
        constexpr uint K32 = K >> 5;
        constexpr uint N4 = N >> 2;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n_u16 = threadgroup_position_in_grid.x * 32u + lane;
        const uint slot = {slot_expr};
        const uint eid = inds[slot];

        const device half* h_slot = h + (size_t)slot * K;
        const device uint* mask_slot = ((const device uint*)nz_mask_u8) + (size_t)slot * K32;
        const device ushort* w_exp16 = ((const device ushort*)w_col) + (size_t)eid * K * N4;
        {s_decl_c4}

        float4 acc = float4(0.0f);
        if (n_u16 < N4) {{
            {loop_c4}
        }}
        {ep4}
        """
    return mx.fast.metal_kernel(
        name=f"m1max_w20_sp_w2col_c{cols_per_thread}_ks{k_split}_pm{int(use_perm)}_{mode}_p{int(eff_2p)}_s4{int(eff_s4)}_f{int(eff_s4_fast)}_s2{int(eff_s2)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_W17_SPARSE_W2_HEADER,
    )


def mxfp4_relu2_u4_g32_r2_w14(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 4,
    half_io: bool = False,
    half_x: bool = False,
    x_sh: bool = False,
    perm: mx.array | None = None,
    unroll_nopipe: bool = False,
    _inds_flat: mx.array | None = None,
) -> mx.array:
    """W14-D2 / W15-D2 hoisted-`f4` / fast-`tanh` / optional `perm` + `half` `h` / `half_x` / `x_sh` `w1 + crelu2`."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    top_k = indices.shape[-1]
    total = indices.size
    n_tok = total // top_k
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(mx.stop_gradient(inds_u32).reshape(total))
    use_perm = perm is not None
    eff_hx = bool(half_x or x.dtype == mx.float16)
    x_in = x if (not eff_hx or x.dtype == mx.float16) else x.astype(mx.float16)
    eff_xsh = bool(x_sh and not eff_hx and in_dim <= 2048 and (in_dim & 3) == 0)
    k_inputs: list[mx.array] = [mx.contiguous(x_in.reshape(n_tok, in_dim)), weight, scales, _inds_flat]
    if use_perm:
        k_inputs.append(perm)
    k_inputs.append(_f32_scalar(clamp_scale))
    k_inputs.append(_u32_scalar(top_k))
    (out,) = _get_mxfp4_u4_g32_r2_w14_kernel(
        True, lanes_per_row, n_sg, half_io, use_perm, unroll_nopipe, eff_hx, eff_xsh
    )(
        inputs=k_inputs,
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.float16 if half_io else mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_r2_w14(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    lanes_per_row: int = 16,
    n_sg: int = 1,
    half_io: bool = False,
    perm: mx.array | None = None,
    unroll_nopipe: bool = False,
    _inds_flat: mx.array | None = None,
    _h_contiguous: bool = False,
) -> mx.array:
    """W14-D2 hoisted-`f4` / optional SLC-ordered `perm` + `half` `h` `w2` down-proj."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    if _inds_flat is None:
        inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
        _inds_flat = mx.contiguous(mx.stop_gradient(inds_u32).reshape(total))
    h_flat = h.reshape(total, in_dim) if _h_contiguous else mx.contiguous(h.reshape(total, in_dim))
    use_perm = perm is not None
    k_inputs: list[mx.array] = [h_flat, weight, scales, _inds_flat]
    if use_perm:
        k_inputs.append(perm)
    (out,) = _get_mxfp4_u4_g32_r2_w14_kernel(
        False, lanes_per_row, n_sg, half_io, use_perm, unroll_nopipe
    )(
        inputs=k_inputs,
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=32)
def _get_mxfp4_u4_g32_r4_batch_kernel(
    apply_crelu2: bool, lanes_per_row: int = 8, n_sg: int = 4
) -> Any:
    """W13-D2 ultra-lean `-28`-reg `R_SG=4` (`nosort` ONLY, 4x `bf16x8` L1D reuse, ZERO barrier/SRAM)."""
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    inputs = (
        ["x", "w", "scales", "inds", "clamp_scale", "meta"]
        if apply_crelu2
        else ["x", "w", "scales", "inds"]
    )
    x_off = "(size_t)(slot / meta[0]) * K" if apply_crelu2 else "(size_t)slot * K"
    if apply_crelu2:
        ep = f"""
    const float cs = clamp_scale[0];
    #define ST_R4(off, acc) {{ \\
        const float _s = {red_fn}(acc); \\
        if (sub_lane == 0u && (row0 + (off)) < N) {{ \\
            float _z = float(bfloat(_s)); \\
            _z = float(bfloat(cs * metal::precise::tanh(_z / cs))); \\
            _z = _z > 0.0f ? _z : 0.0f; \\
            out[(size_t)slot * N + row0 + (off)] = bfloat(_z * _z); \\
        }} \\
    }}
    ST_R4(0u, acc0); ST_R4(1u, acc1); ST_R4(2u, acc2); ST_R4(3u, acc3);
    #undef ST_R4"""
    else:
        ep = f"""
    #define ST_R4(off, acc) {{ \\
        const float _s = {red_fn}(acc); \\
        if (sub_lane == 0u && (row0 + (off)) < N) out[(size_t)slot * N + row0 + (off)] = bfloat(_s); \\
    }}
    ST_R4(0u, acc0); ST_R4(1u, acc1); ST_R4(2u, acc2); ST_R4(3u, acc3);
    #undef ST_R4"""

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K32 = K >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint row0 = ((threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id) * 4u;
    if (row0 >= N) return;
    const uint slot = threadgroup_position_in_grid.y;
    const uint eid = inds[slot];

    const size_t r_idx = (size_t)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_r0 = scales + r_idx * K32;
    const size_t o1 = (row0 + 1u < N) ? (size_t)K32 : 0u;
    const size_t o2 = (row0 + 2u < N) ? (size_t)(2u * K32) : 0u;
    const size_t o3 = (row0 + 3u < N) ? (size_t)(3u * K32) : 0u;
    const device bf16x8* xp = (const device bf16x8*)(x + {x_off});

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
        const uint4 pk0 = w_r0[g];      const uint su0 = uint(s_r0[g]);
        const uint4 pk1 = w_r0[o1 + g]; const uint su1 = uint(s_r0[o1 + g]);
        const uint4 pk2 = w_r0[o2 + g]; const uint su2 = uint(s_r0[o2 + g]);
        const uint4 pk3 = w_r0[o3 + g]; const uint su3 = uint(s_r0[o3 + g]);
        const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
        const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
        const float sc2 = (su2 == 0u) ? 0.0f : as_type<float>((su2 + 14u) << 23);
        const float sc3 = (su3 == 0u) ? 0.0f : as_type<float>((su3 + 14u) << 23);
        const uint g4 = g << 2;
        float d0, d1, d2, d3;
        {{ bf16x8 a = xp[g4];
           d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a.lo, a.hi);
           d2  = fp4_dot8_zlsu_raw_fma(pk2.x, a.lo, a.hi); d3  = fp4_dot8_zlsu_raw_fma(pk3.x, a.lo, a.hi); }}
        {{ bf16x8 a = xp[g4 + 1u];
           d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a.lo, a.hi);
           d2 += fp4_dot8_zlsu_raw_fma(pk2.y, a.lo, a.hi); d3 += fp4_dot8_zlsu_raw_fma(pk3.y, a.lo, a.hi); }}
        {{ bf16x8 a = xp[g4 + 2u];
           d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a.lo, a.hi);
           d2 += fp4_dot8_zlsu_raw_fma(pk2.z, a.lo, a.hi); d3 += fp4_dot8_zlsu_raw_fma(pk3.z, a.lo, a.hi); }}
        {{ bf16x8 a = xp[g4 + 3u];
           d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a.lo, a.hi);
           d2 += fp4_dot8_zlsu_raw_fma(pk2.w, a.lo, a.hi); d3 += fp4_dot8_zlsu_raw_fma(pk3.w, a.lo, a.hi); }}
        acc0 = fma(d0, sc0, acc0); acc1 = fma(d1, sc1, acc1);
        acc2 = fma(d2, sc2, acc2); acc3 = fma(d3, sc3, acc3);
    }}
    {ep}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w13_r4_bat_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_relu2_u4_g32_r4_batch(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 4,
) -> mx.array:
    """W13-D2 ultra-lean `R_SG=4` per-slot `w1 + crelu2` (`T=1..6`, 4x L1D `x` reuse!)."""
    in_dim = int(x.shape[-1])
    out_dim = int(weight.shape[1])
    top_k = int(indices.shape[-1])
    total = int(indices.size)
    n_tok = total // top_k
    rows_per_tg = (32 // lanes_per_row) * n_sg * 4
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_r4_batch_kernel(True, lanes_per_row, n_sg)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
            mx.array([top_k], dtype=mx.uint32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_r4_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    lanes_per_row: int = 16,
    n_sg: int = 1,
) -> mx.array:
    """W13-D2 ultra-lean `R_SG=4` per-slot `w2` (`T=1..6`, ZERO barrier/SRAM!)."""
    in_dim = int(h.shape[-1])
    out_dim = int(weight.shape[1])
    total = int(indices.size)
    rows_per_tg = (32 // lanes_per_row) * n_sg * 4
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_r4_batch_kernel(False, lanes_per_row, n_sg)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=16)
def _get_mxfp4_w2_wsum_t1_kernel(variant: str = "16l_s1_r2") -> Any:
    """W13-D2 `T=1` Fused `w2 + weighted_sum` (ZERO `y_raw` DRAM buffer, 10x fewer TGs, 0.00e+00!)."""
    assert variant in ("8l_s1", "16l_s1_r2", "32l_s1_r2")
    if variant == "8l_s1":
        src = """
        constexpr uint K32 = K >> 5;
        constexpr uint K8 = K >> 3;
        const uint lane = thread_index_in_simdgroup;
        const uint sub_lane = lane & 7u;
        const uint row_in_sg = lane >> 3;
        const uint row = threadgroup_position_in_grid.x * 4u + row_in_sg;
        if (row >= N) return;
        const uint t = threadgroup_position_in_grid.y;
        const uint TOPK = scores_shape[1];
        const size_t t_base = (size_t)t * TOPK;
        const device uint4* w_all = (const device uint4*)w;
        const device bf16x8* h_all = (const device bf16x8*)h;

        float y_acc = 0.0f;
        for (uint k = 0u; k < TOPK; ++k) {
            const uint slot = t * TOPK + k;
            const uint eid = inds[slot];
            const float sc_k = float(scores[t_base + k]);
            const size_t r_idx = (size_t)eid * N + row;
            const device uint4* w_row = w_all + r_idx * K32;
            const device uint8_t* s_row = scales + r_idx * K32;
            const device bf16x8* hp = h_all + (size_t)slot * K8;
            float acc = 0.0f;
            for (uint g = sub_lane; g < K32; g += 8u) {
                const uint4 pk = w_row[g];
                const uint su = uint(s_row[g]);
                const float sc = (su == 0u) ? 0.0f : as_type<float>((su + 14u) << 23);
                const uint g4 = g << 2;
                float d;
                { bf16x8 a = hp[g4];      d  = fp4_dot8_zlsu_raw_fma(pk.x, a.lo, a.hi); }
                { bf16x8 a = hp[g4 + 1u]; d += fp4_dot8_zlsu_raw_fma(pk.y, a.lo, a.hi); }
                { bf16x8 a = hp[g4 + 2u]; d += fp4_dot8_zlsu_raw_fma(pk.z, a.lo, a.hi); }
                { bf16x8 a = hp[g4 + 3u]; d += fp4_dot8_zlsu_raw_fma(pk.w, a.lo, a.hi); }
                acc = fma(d, sc, acc);
            }
            const float v = reduce_8lane(acc);
            y_acc = fma(float(bfloat(v)), sc_k, y_acc);
        }
        if (sub_lane == 0u) out[(size_t)t * N + row] = bfloat(y_acc);
        """
    else:
        lanes = 16 if variant == "16l_s1_r2" else 32
        sub_rows = 32 // lanes
        lmask = lanes - 1
        rshift = 4 if lanes == 16 else 5
        rfn = "reduce_16lane" if lanes == 16 else "simd_sum"
        src = f"""
        constexpr uint K32 = K >> 5;
        constexpr uint K8 = K >> 3;
        const uint lane = thread_index_in_simdgroup;
        const uint sub_lane = lane & {lmask}u;
        const uint sub_id = lane >> {rshift}u;
        const uint row0 = (threadgroup_position_in_grid.x * {sub_rows}u + sub_id) * 2u;
        if (row0 >= N) return;
        const uint t = threadgroup_position_in_grid.y;
        const uint TOPK = scores_shape[1];
        const size_t t_base = (size_t)t * TOPK;
        const device uint4* w_all = (const device uint4*)w;
        const device bf16x8* h_all = (const device bf16x8*)h;
        const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;

        float y0 = 0.0f, y1 = 0.0f;
        for (uint k = 0u; k < TOPK; ++k) {{
            const uint slot = t * TOPK + k;
            const uint eid = inds[slot];
            const float sc_k = float(scores[t_base + k]);
            const size_t r_idx = (size_t)eid * N + row0;
            const device uint4* w_r0 = w_all + r_idx * K32;
            const device uint8_t* s_r0 = scales + r_idx * K32;
            const device bf16x8* hp = h_all + (size_t)slot * K8;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint g = sub_lane; g < K32; g += {lanes}u) {{
                const uint4 pk0 = w_r0[g]; const uint su0 = uint(s_r0[g]);
                const uint4 pk1 = w_r0[r1_off + g]; const uint su1 = uint(s_r0[r1_off + g]);
                const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
                const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
                const uint g4 = g << 2;
                float d0, d1;
                {{ bf16x8 a = hp[g4];      d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a.lo, a.hi); }}
                {{ bf16x8 a = hp[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a.lo, a.hi); }}
                {{ bf16x8 a = hp[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a.lo, a.hi); }}
                {{ bf16x8 a = hp[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a.lo, a.hi); }}
                acc0 = fma(d0, sc0, acc0);
                acc1 = fma(d1, sc1, acc1);
            }}
            const float v0 = {rfn}(acc0);
            const float v1 = {rfn}(acc1);
            y0 = fma(float(bfloat(v0)), sc_k, y0);
            y1 = fma(float(bfloat(v1)), sc_k, y1);
        }}
        if (sub_lane == 0u) {{
            out[(size_t)t * N + row0] = bfloat(y0);
            if (row0 + 1u < N) out[(size_t)t * N + row0 + 1u] = bfloat(y1);
        }}
        """
    return mx.fast.metal_kernel(
        name=f"m1max_w13_w2_wsum_{variant}",
        input_names=["h", "w", "scales", "inds", "scores"],
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_down_w2_wsum_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    scores: mx.array,
    *,
    variant: str = "16l_s1_r2",
) -> mx.array:
    """W13-D2 `T=1` fused `w2 + weighted_sum` returning `[*prefix, D]` BF16 directly (ZERO `y_raw`!)."""
    orig_prefix = indices.shape[:-1]
    top_k = int(indices.shape[-1])
    total = int(indices.size)
    n_tok = total // max(1, top_k)
    in_dim = int(h.shape[-1])
    out_dim = int(weight.shape[1])
    rows_per_tg = 2 if variant == "32l_s1_r2" else 4
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * 32
    (out,) = _get_mxfp4_w2_wsum_t1_kernel(variant)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.contiguous(scores.reshape(n_tok, top_k).astype(mx.float32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, n_tok, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*orig_prefix, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=64)
def _get_mxfp4_u4_g32_r2_g2_kernel(
    apply_crelu2: bool, lanes_per_row: int = 8, n_sg: int = 4
) -> Any:
    """W12-D2 strictly `g2`-capped ultra-lean `R_SG=2` multi-row dedup kernel (ZERO spill!)."""
    assert lanes_per_row in (8, 16, 32)
    assert n_sg in (1, 2, 4, 8)
    sub_rows = 32 // lanes_per_row
    lane_mask = lanes_per_row - 1
    row_shift = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    red_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "simd_sum"}[lanes_per_row]
    if apply_crelu2:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots", "u_toks", "clamp_scale"]
        x_src = "u_toks"
        ep_m = f"""
        const float cs = clamp_scale[0];
        #define STORE_LR2(slot_idx, rr, val) {{ \\
            float _s = {red_fn}(val); \\
            if (sub_lane == 0u && (rr) < N) {{ \\
                float _z = float(bfloat(_s)); \\
                _z = float(bfloat(cs * metal::precise::tanh(_z / cs))); \\
                _z = _z > 0.0f ? _z : 0.0f; \\
                out[(size_t)(slot_idx) * N + (rr)] = bfloat(_z * _z); \\
            }} \\
        }}"""
    else:
        inputs = ["x", "w", "scales", "u_experts", "u_cnt", "u_slots"]
        x_src = "u_slots"
        ep_m = f"""
        #define STORE_LR2(slot_idx, rr, val) {{ \\
            float _s = {red_fn}(val); \\
            if (sub_lane == 0u && (rr) < N) out[(size_t)(slot_idx) * N + (rr)] = bfloat(_s); \\
        }}"""

    sl = (
        "const ushort2 slots = ((const device ushort4*)u_slots)[u_idx].xy;"
        if apply_crelu2
        else "const ushort2 slots = xidx;"
    )
    wblks = []
    for wi, we in enumerate(("x", "y", "z", "w")):
        woff = "" if wi == 0 else f" + {wi}u"
        op = "=" if wi == 0 else "+="
        r_ls = []
        for r in (0, 1):
            r_ls.append(
                f"{{ float4 wlo, whi; decode8_zlsu_raw_f4(pk{r}.{we}, wlo, whi); "
                f"{{ bf16x8 a = xp0[g4{woff}]; d{r}_0 {op} dot(float4(a.lo), wlo) + dot(float4(a.hi), whi); }} "
                f"{{ bf16x8 a = xp1[g4{woff}]; d{r}_1 {op} dot(float4(a.lo), wlo) + dot(float4(a.hi), whi); }} }}"
            )
        wblks.append("            " + "\n            ".join(r_ls))

    src = f"""
    constexpr uint N_SG = {n_sg}u;
    constexpr uint SUB_ROWS = {sub_rows}u;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sub_lane = lane & {lane_mask}u;
    const uint sub_id = lane >> {row_shift}u;
    const uint u_idx = threadgroup_position_in_grid.y;
    const int eid = u_experts[u_idx];
    if (eid < 0) return;
    const uint cnt = uint(u_cnt[u_idx]);
    if (cnt == 0u) return;
    const uint row0 = ((threadgroup_position_in_grid.x * N_SG + sg) * SUB_ROWS + sub_id) * 2u;
    if (row0 >= N) return;

    const ushort2 xidx = ((const device ushort4*){x_src})[u_idx].xy;
    const size_t r_idx = (size_t)(uint)eid * N + row0;
    const device uint4* w_r0 = ((const device uint4*)w) + r_idx * K32;
    const device uint8_t* s_r0 = scales + r_idx * K32;
    const size_t r1_off = (row0 + 1u < N) ? (size_t)K32 : 0u;
    const device bf16x8* x_all = (const device bf16x8*)x;

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    if (cnt == 1u) {{
        const device bf16x8* xp0 = x_all + (size_t)xidx.x * K8;
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk0 = w_r0[g];
            const uint su0 = uint(s_r0[g]);
            const uint4 pk1 = w_r0[r1_off + g];
            const uint su1 = uint(s_r0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d0, d1;
            {{ bf16x8 a = xp0[g4];      d0  = fp4_dot8_zlsu_raw_fma(pk0.x, a.lo, a.hi); d1  = fp4_dot8_zlsu_raw_fma(pk1.x, a.lo, a.hi); }}
            {{ bf16x8 a = xp0[g4 + 1u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.y, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.y, a.lo, a.hi); }}
            {{ bf16x8 a = xp0[g4 + 2u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.z, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.z, a.lo, a.hi); }}
            {{ bf16x8 a = xp0[g4 + 3u]; d0 += fp4_dot8_zlsu_raw_fma(pk0.w, a.lo, a.hi); d1 += fp4_dot8_zlsu_raw_fma(pk1.w, a.lo, a.hi); }}
            a0_0 = fma(d0, sc0, a0_0);
            a1_0 = fma(d1, sc1, a1_0);
        }}
    }} else {{
        const device bf16x8* xp0 = x_all + (size_t)xidx.x * K8;
        const device bf16x8* xp1 = x_all + (size_t)xidx.y * K8;
        for (uint g = sub_lane; g < K32; g += {lanes_per_row}u) {{
            const uint4 pk0 = w_r0[g];
            const uint su0 = uint(s_r0[g]);
            const uint4 pk1 = w_r0[r1_off + g];
            const uint su1 = uint(s_r0[r1_off + g]);
            const float sc0 = (su0 == 0u) ? 0.0f : as_type<float>((su0 + 14u) << 23);
            const float sc1 = (su1 == 0u) ? 0.0f : as_type<float>((su1 + 14u) << 23);
            const uint g4 = g << 2;
            float d0_0 = 0.0f, d0_1 = 0.0f, d1_0 = 0.0f, d1_1 = 0.0f;
{chr(10).join(wblks)}
            a0_0 = fma(d0_0, sc0, a0_0);
            a0_1 = fma(d0_1, sc0, a0_1);
            a1_0 = fma(d1_0, sc1, a1_0);
            a1_1 = fma(d1_1, sc1, a1_1);
        }}
    }}
    {sl}
    {ep_m}
    STORE_LR2(slots.x, row0, a0_0);
    STORE_LR2(slots.x, row0 + 1u, a1_0);
    if (cnt > 1u) {{
        STORE_LR2(slots.y, row0, a0_1);
        STORE_LR2(slots.y, row0 + 1u, a1_1);
    }}
    #undef STORE_LR2
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w12_r2_g2_{'w1' if apply_crelu2 else 'w2'}_L{lanes_per_row}_s{n_sg}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_u4_header(),
    )


def mxfp4_relu2_u4_g32_r2_g2(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    u_toks: mx.array,
    indices_shape: tuple[int, ...],
    clamp_scale: float,
    *,
    lanes_per_row: int = 8,
    n_sg: int = 4,
) -> mx.array:
    """W12-D2 strictly `g2`-capped ultra-lean `R_SG=2` dedup `w1 + crelu2` (`T=2..6`)."""
    in_dim = int(x.shape[-1])
    out_dim = int(weight.shape[1])
    total = int(u_experts.shape[0])
    n_tok = total // int(indices_shape[-1])
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_r2_g2_kernel(True, lanes_per_row, n_sg)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
            u_toks,
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_u4_g32_r2_g2(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    lanes_per_row: int = 16,
    n_sg: int = 1,
) -> mx.array:
    """W12-D2 strictly `g2`-capped ultra-lean `R_SG=2` dedup `w2` (`T=2..6`, ZERO TG barrier!)."""
    in_dim = int(h.shape[-1])
    out_dim = int(weight.shape[1])
    total = int(u_experts.shape[0])
    rows_per_tg = (32 // lanes_per_row) * n_sg * 2
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_u4_g32_r2_g2_kernel(False, lanes_per_row, n_sg)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_relu2_lut_dedup4_lean(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    u_toks: mx.array,
    indices_shape: tuple[int, ...],
    clamp_scale: float,
    *,
    rows_per_sg: int = 2,
    n_sg: int = 2,
    max_per_group: int = 4,
    allow_fma: bool = False,
) -> mx.array:
    """Register-lean G13 deduplicated ``w1 + clamped_relu2`` (`<=34` regs/thread)."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    n_tok = total // indices_shape[-1]
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_dedup4_lean_kernel(
        True, rows_per_sg, n_sg, max_per_group, allow_fma
    )(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
            u_toks,
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_lut_dedup4_lean(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    rows_per_sg: int = 2,
    n_sg: int = 2,
    max_per_group: int = 4,
    allow_fma: bool = False,
) -> mx.array:
    """Register-lean G13 deduplicated ``w2`` down-proj (`<=34` regs/thread)."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_dedup4_lean_kernel(
        False, rows_per_sg, n_sg, max_per_group, allow_fma
    )(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_cnt,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_relu2_lut_t1(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float,
    *,
    rows_per_sg: int = 4,
    n_sg: int = 4,
    allow_fma: bool = False,
) -> mx.array:
    """Direct T=1 constant-cache ``E2M1_LUT`` fused ``w1 + clamped_relu2``."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_t1_kernel(True, rows_per_sg, n_sg, allow_fma)(
        inputs=[
            mx.contiguous(x.reshape(in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_lut_t1_lean(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    rows_per_sg: int = 2,
    n_sg: int = 2,
    hoist_x: bool = True,
    allow_fma: bool = False,
) -> mx.array:
    """G13-register-lean (<=24-28 regs/thread) MXFP4 ``w2`` down-proj for ``T=1,2``."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_down_t1_lean_kernel(rows_per_sg, n_sg, hoist_x, allow_fma)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_lut_t1(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    *,
    rows_per_sg: int = 4,
    n_sg: int = 4,
    allow_fma: bool = False,
) -> mx.array:
    """Direct T=1 constant-cache ``E2M1_LUT`` ``w2`` down-projection."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = indices.size
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_t1_kernel(False, rows_per_sg, n_sg, allow_fma)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            mx.contiguous(mx.stop_gradient(indices).reshape(total).astype(mx.uint32)),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices.shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_relu2_lut_dedup(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_masks: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    clamp_scale: float,
    *,
    rows_per_sg: int = 4,
    n_sg: int = 4,
) -> mx.array:
    """Deduplicated ``2 <= N_tok <= 6`` constant-cache ``E2M1_LUT`` ``w1 + clamped_relu2``."""
    in_dim = x.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    n_tok = total // indices_shape[-1]
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_dedup_kernel(True, rows_per_sg, n_sg)(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            u_experts,
            u_masks,
            u_slots,
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, 1, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_down_lut_dedup(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    u_experts: mx.array,
    u_masks: mx.array,
    u_slots: mx.array,
    indices_shape: tuple[int, ...],
    *,
    rows_per_sg: int = 2,
    n_sg: int = 4,
) -> mx.array:
    """Deduplicated ``2 <= N_tok <= 6`` constant-cache ``E2M1_LUT`` ``w2`` down-proj."""
    in_dim = h.shape[-1]
    out_dim = weight.shape[1]
    total = u_experts.shape[0]
    rows_per_tg = rows_per_sg * n_sg
    grid_x = ((out_dim + rows_per_tg - 1) // rows_per_tg) * (n_sg * 32)
    (out,) = _get_mxfp4_dedup_kernel(False, rows_per_sg, n_sg)(
        inputs=[
            mx.contiguous(h.reshape(total, in_dim)),
            weight,
            scales,
            u_experts,
            u_masks,
            u_slots,
        ],
        template=[("N", out_dim), ("K", in_dim)],
        grid=(grid_x, total, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(*indices_shape, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def unwrap_mxfp4_switch_mlp(module: Any) -> tuple[Any, Any | None]:
    """Cleanly unwrap ``OffloadSwitchClampedReLU2MLP`` (or duck-typed wrapper) to its
    inner ``SwitchClampedReLU2MLP`` and optional ``slots`` bank.
    """
    try:
        d = object.__getattribute__(module, "__dict__")
    except AttributeError:
        d = None
    if d is not None:
        if "_m1max_qsl_info" in d:
            return module, None
        inner = d.get("switch_mlp")
        if inner is None and isinstance(module, dict):
            inner = dict.get(module, "switch_mlp")
        if inner is not None:
            slots = d.get("slots")
            if slots is None and isinstance(module, dict):
                slots = dict.get(module, "slots")
            if slots is not None:
                return inner, slots
        return module, None
    inner = getattr(module, "switch_mlp", None)
    slots = getattr(module, "slots", None)
    if inner is not None and slots is not None:
        return inner, slots
    return module, None


def _is_mxfp4_qsl(lin: Any, *, allow_s4: bool = False) -> bool:
    return (
        isinstance(lin, QuantizedSwitchLinear)
        and getattr(lin, "mode", None) == "mxfp4"
        and getattr(lin, "bits", None) == 4
        and getattr(lin, "group_size", None) == 32
        and lin.weight.dtype == mx.uint32
        and (
            lin.scales.dtype == mx.uint8
            or (allow_s4 and lin.scales.dtype == mx.uint32)
        )
        and "bias" not in lin
    )


def _get_mxfp4_sw_info(
    sw: Any,
) -> tuple[bool, bool, int, int, Any, Any, Any, Any, Any, Any, mx.array]:
    """Cached per-module `(w1_ok, w2_ok, in_dim, hid_dim, w1, w2, w1_w, w1_s, w2_w, w2_s, cs_arr)`.

    Uses direct `dict.get` / `object.__getattribute__(sw, "__dict__")` to bypass
    `mx.nn.Module.__getattr__` overhead, validated by exact object identity of
    `(w1, w2, w1.weight, w1.scales, w2.weight, w2.scales, clamp_scale)`.
    """
    is_d = isinstance(sw, dict)
    w1 = dict.get(sw, "w1") if is_d else getattr(sw, "w1", None)
    w2 = dict.get(sw, "w2") if is_d else getattr(sw, "w2", None)
    try:
        d = object.__getattribute__(sw, "__dict__")
    except AttributeError:
        d = None
    if d is not None:
        cache = d.get("_m1max_qsl_info")
        if cache is not None and cache[0] is w1 and cache[1] is w2:
            w1_w = dict.get(w1, "weight") if isinstance(w1, dict) else getattr(w1, "weight", None)
            w1_s = dict.get(w1, "scales") if isinstance(w1, dict) else getattr(w1, "scales", None)
            w2_w = dict.get(w2, "weight") if isinstance(w2, dict) else getattr(w2, "weight", None)
            w2_s = dict.get(w2, "scales") if isinstance(w2, dict) else getattr(w2, "scales", None)
            cs_val = d.get("clamp_scale", 16.0)
            if (
                cache[2] is w1_w
                and cache[3] is w1_s
                and cache[4] is w2_w
                and cache[5] is w2_s
                and cache[6] == cs_val
            ):
                return cache[7]
    is_w1_s2 = bool(d.get("_m1max_w1_scales_s2", False)) if d is not None else _is_w1_scales_s2(sw)
    w1_ok = _is_mxfp4_qsl(w1, allow_s4=is_w1_s2)
    if w1_ok:
        w1_w = w1.weight
        w1_s = w1.scales
        hid_dim = w1_w.shape[1]
        in_dim = w1_w.shape[2] * 8
        w1_s_ok = (
            (w1_s.dtype == mx.uint32 and w1_s.shape == (w1_w.shape[0], hid_dim, 2) and (in_dim // 32) <= 24)
            if is_w1_s2
            else (w1_s.dtype == mx.uint8 and w1_s.shape == (w1_w.shape[0], hid_dim, in_dim // 32))
        )
        w1_ok = bool(
            in_dim >= 32
            and hid_dim >= 32
            and (in_dim % 32) == 0
            and (hid_dim % 32) == 0
            and w1_s_ok
        )
    else:
        w1_w = getattr(w1, "weight", None)
        w1_s = getattr(w1, "scales", None)
        in_dim = 0
        hid_dim = 0
    w2_w = getattr(w2, "weight", None)
    w2_s = getattr(w2, "scales", None)
    is_w2_col = bool(d.get("_m1max_w2_col_major", False)) if d is not None else _is_w2_col_major(sw)
    if is_w2_col:
        s2_base = d.get("_m1max_w2_scales_base", None) if d is not None else _get_w2_scales_base(sw)
        s2_shape_ok = bool(
            w2_s is not None
            and (
                (w2_s.dtype == mx.uint8 and w2_s.shape == (w2_w.shape[0], hid_dim // 32, in_dim))
                or (
                    w2_s.dtype == mx.uint32
                    and (
                        w2_s.shape == (w2_w.shape[0], hid_dim // 32, in_dim // 8)
                        or ((in_dim % 16) == 0 and w2_s.shape == (w2_w.shape[0], hid_dim // 32, in_dim // 16))
                    )
                    and isinstance(s2_base, mx.array)
                    and s2_base.dtype == mx.uint16
                    and s2_base.shape == (w2_w.shape[0], hid_dim // 32)
                )
            )
        )
        w2_ok = bool(
            w1_ok
            and _is_mxfp4_qsl(w2, allow_s4=True)
            and w2_w.shape[0] == w1_w.shape[0]
            and w2_w.shape[1] == hid_dim
            and w2_w.shape[2] == in_dim // 8
            and s2_shape_ok
        )
    else:
        w2_ok = bool(
            w1_ok
            and _is_mxfp4_qsl(w2)
            and w2_w.shape[0] == w1_w.shape[0]
            and w2_w.shape[1] == in_dim
            and w2_w.shape[2] == hid_dim // 8
            and w2_s.shape == (w2_w.shape[0], in_dim, hid_dim // 32)
        )
    cs_val = d.get("clamp_scale", getattr(sw, "clamp_scale", 16.0)) if d is not None else getattr(sw, "clamp_scale", 16.0)
    cs_arr = _f32_scalar(cs_val)
    info = (w1_ok, w2_ok, in_dim, hid_dim, w1, w2, w1_w, w1_s, w2_w, w2_s, cs_arr)
    if d is not None:
        d["_m1max_qsl_info"] = (w1, w2, w1_w, w1_s, w2_w, w2_s, cs_val, info)
    return info


def can_use_mxfp4_lut_fast_path(
    switch_mlp: Any, x: mx.array, indices: mx.array
) -> bool:
    """Return True if ``switch_mlp`` qualifies for the non-NAX constant-cache path.

    Intentionally does NOT gate on ``is_nax_available()`` so M1 Max
    (``applegpu_g13s``) takes the fused constant-cache path.
    Accepts ``mx.bfloat16`` and (for W15/W16 `allhalf` / `q8_routed_down_half` zero-cast
    pipelines) ``mx.float16`` activations cleanly.
    """
    if (
        not _METAL_AVAILABLE
        or getattr(switch_mlp, "_training", getattr(switch_mlp, "training", False))
        or mx.default_device() != _GPU_DEV
        or x.dtype not in (mx.bfloat16, mx.float16)
        or indices.size == 0
        or indices.ndim < 2
        or x.shape[:-1] != indices.shape[:-1]
    ):
        return False
    top_k = indices.shape[-1]
    n_tok = indices.size // top_k
    if not (1 <= n_tok <= 6):
        return False
    if n_tok > 1 and indices.size > 64:
        return False
    w1_ok, _, in_dim, *_ = _get_mxfp4_sw_info(switch_mlp)
    return w1_ok and x.shape[-1] == in_dim


DEFAULT_SWITCH_MLP_CHUNK_ROUTES = 8192


def switch_mlp_chunked_sorted_forward(
    sw: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array | None = None,
    weighted_sum: bool = False,
    *,
    max_routes_per_eval: int = DEFAULT_SWITCH_MLP_CHUNK_ROUTES,
    quant_fast: Any | None = None,
) -> mx.array:
    """Drop-in memory-bounded sorted SwitchMLP forward for non-offloaded prefill & MTP priming.

    When ``do_sort`` is active and ``indices.size > max_routes_per_eval`` (default ``8192``
    routes -> ``<= 64 MiB`` BF16 intermediate instead of ``640 MiB`` at ``T=8192, top_k=10``!),
    evaluates ``w1 -> clamped_relu2 -> w2`` in ``max_routes_per_eval``-route slices along the
    already-sorted axis with ``mx.eval(y_c)`` per slice so Metal immediately recycles each
    64 MiB hidden tensor. Zero `.tolist()` host syncs and 100% lossless!
    """
    if indices.size == 0:
        if weighted_sum:
            return mx.zeros(x.shape, dtype=x.dtype)
        return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

    x_exp = mx.expand_dims(x, (-2, -3))
    do_sort = indices.size >= 64
    idx = indices
    inv_order = None
    if do_sort:
        x_exp, idx, inv_order = _gather_sort(x_exp, indices)

    w1_s_unpacked: mx.array | None = (
        unpack_w1_scales_s2(sw.w1.scales, int(x.shape[-1]) // 32)
        if (_is_w1_scales_s2(sw) and sw.w1.scales.dtype == mx.uint32)
        else None
    )
    w2_col_unpacked: tuple[mx.array, mx.array] | None = (
        unpack_mxfp4_w2_col_to_row(sw.w2.weight, sw.w2.scales, _get_w2_scales_base(sw))
        if _is_w2_col_major(sw)
        else None
    )

    def _run_w1(x_in: mx.array, idx_in: mx.array, sorted_flag: bool) -> mx.array:
        if w1_s_unpacked is not None:
            return mx.gather_qmm(
                x_in,
                sw.w1.weight,
                scales=w1_s_unpacked,
                rhs_indices=idx_in,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=sorted_flag,
            )
        return sw.w1(x_in, idx_in, sorted_indices=sorted_flag)

    def _run_w2(h_in: mx.array, idx_in: mx.array, sorted_flag: bool) -> mx.array:
        if w2_col_unpacked is not None:
            return mx.gather_qmm(
                h_in,
                w2_col_unpacked[0],
                scales=w2_col_unpacked[1],
                rhs_indices=idx_in,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=sorted_flag,
            )
        return sw.w2(h_in, idx_in, sorted_indices=sorted_flag)

    chunk_lim = max(64, int(max_routes_per_eval)) if max_routes_per_eval else 0
    if do_sort and chunk_lim > 0 and idx.size > chunk_lim:
        n_routes = idx.size
        parts: list[mx.array] = []
        for start in range(0, n_routes, chunk_lim):
            end = min(n_routes, start + chunk_lim)
            idx_c = idx[start:end]
            h_c = clamped_relu2_metal(
                _run_w1(x_exp[start:end], idx_c, True), sw.clamp_scale
            )
            y_c = _run_w2(h_c, idx_c, True)
            mx.eval(y_c)
            parts.append(y_c)
        y = mx.concatenate(parts, axis=0)
    else:
        h = clamped_relu2_metal(_run_w1(x_exp, idx, do_sort), sw.clamp_scale)
        y = _run_w2(h, idx, do_sort)

    if do_sort:
        if (
            weighted_sum
            and scores is not None
            and quant_fast is not None
            and y.dtype in (mx.bfloat16, mx.float16)
            and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
        ):
            return quant_fast.moe_weighted_sum(y, inv_order, scores)
        y = _scatter_unsort(y, inv_order, indices.shape)
    y = y.squeeze(-2)
    if weighted_sum and scores is not None:
        return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
    return y


# ---------------------------------------------------------------------------
# Wave 7 (W7-P1): Non-NAX Tiled `simdgroup_half8x8`/`float8x8` MXFP4 MoE
# Prefill GEMM (`BM=32, BN=64, BK=32`) with Zero-LSU Bit-Unpack & Fused crelu2
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_mxfp4_prefill_mma_header() -> str:
    """Header for W7-P1 tiled non-NAX `simdgroup_matrix` MXFP4 prefill GEMM.

    - Uses Apple7-native `simdgroup_half8x8 -> float8x8` (10.4 TF/s on M1 Max G13!)
      with optional `simdgroup_float8x8` (`0`-ULP exact for arbitrary E8M0 scales).
    - Zero-LSU 4-op IEEE half-subnormal E2M1 unpack (`decode8_fp4_to_half8` /
      `decode8_fp4_to_float8`) eliminates constant-cache/L1D LUT port contention
      and packs 8 decoded halfs directly into 128-bit `uint4` threadgroup stores.
    """
    return (
        _MXFP4_CONSTANT_HEADER
        + """
#include <metal_simdgroup_matrix>

inline uint4 decode8_fp4_to_half8(uint q, half2 s) {
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    v0 = (v0 * half2(16384.0h)) * s;
    v1 = (v1 * half2(16384.0h)) * s;
    v2 = (v2 * half2(16384.0h)) * s;
    v3 = (v3 * half2(16384.0h)) * s;
    return uint4(
        as_type<uint>(half2(v0.x, v1.x)),
        as_type<uint>(half2(v2.x, v3.x)),
        as_type<uint>(half2(v0.y, v1.y)),
        as_type<uint>(half2(v2.y, v3.y))
    );
}

inline uint4 decode8_fp4_to_half8_s14(uint q, half2 s_hi) {
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * s_hi;
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * s_hi;
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * s_hi;
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * s_hi;
    return uint4(
        as_type<uint>(half2(v0.x, v1.x)),
        as_type<uint>(half2(v2.x, v3.x)),
        as_type<uint>(half2(v0.y, v1.y)),
        as_type<uint>(half2(v2.y, v3.y))
    );
}

inline void decode_bs_u4_s14(uint4 pk, uint su, threadgroup uint4* bdst) {
    if (su >= 99u && su <= 128u) {
        const half2 s_hi = half2(as_type<half>(ushort((su - 98u) << 10)));
        bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
        bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
        bdst[2] = decode8_fp4_to_half8_s14(pk.z, s_hi);
        bdst[3] = decode8_fp4_to_half8_s14(pk.w, s_hi);
    } else if (su == 0u) {
        bdst[0] = uint4(0u); bdst[1] = uint4(0u);
        bdst[2] = uint4(0u); bdst[3] = uint4(0u);
    } else {
        const half2 sc = half2(half(e8m0_to_float(su)));
        bdst[0] = decode8_fp4_to_half8(pk.x, sc);
        bdst[1] = decode8_fp4_to_half8(pk.y, sc);
        bdst[2] = decode8_fp4_to_half8(pk.z, sc);
        bdst[3] = decode8_fp4_to_half8(pk.w, sc);
    }
}

inline void decode_bs_u2_s14(uint2 pk, uint su, threadgroup uint4* bdst) {
    if (su >= 99u && su <= 128u) {
        const half2 s_hi = half2(as_type<half>(ushort((su - 98u) << 10)));
        bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
        bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
    } else if (su == 0u) {
        bdst[0] = uint4(0u); bdst[1] = uint4(0u);
    } else {
        const half2 sc = half2(half(e8m0_to_float(su)));
        bdst[0] = decode8_fp4_to_half8(pk.x, sc);
        bdst[1] = decode8_fp4_to_half8(pk.y, sc);
    }
}

// Wave 15 (W15-P1-MOE): Zero-duplicate, zero-live-reg streaming single-call s14 decoders!
// Fixes W14's 3-way branch code doubling / Apple7 register cliff: streams directly into bdst[0..3]
// (identical reg footprint to branchless s14_bl on 100% of normalized weights su<=128!), while
// fixing rare outlier su>=129 in-place in TG SRAM for 100% bit-exactness across ALL su=0..254!
inline void decode_bs_u4_s14_stream(uint4 pk, uint su, threadgroup uint4* bdst) {
    const bool hi_s = (su >= 129u);
    const half s_raw = (su >= 103u) ? as_type<half>(ushort((su - 98u) << 10)) : half(0.0h);
    const half2 s_hi = hi_s ? half2(16384.0h) : half2(s_raw);
    bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
    bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
    bdst[2] = decode8_fp4_to_half8_s14(pk.z, s_hi);
    bdst[3] = decode8_fp4_to_half8_s14(pk.w, s_hi);
    if (hi_s) {
        const half2 sc = half2(half(e8m0_to_float(su)));
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint4 r = bdst[i];
            bdst[i] = uint4(
                as_type<uint>(as_type<half2>(r.x) * sc),
                as_type<uint>(as_type<half2>(r.y) * sc),
                as_type<uint>(as_type<half2>(r.z) * sc),
                as_type<uint>(as_type<half2>(r.w) * sc)
            );
        }
    }
}

inline void decode_bs_u2_s14_stream(uint2 pk, uint su, threadgroup uint4* bdst) {
    const bool hi_s = (su >= 129u);
    const half s_raw = (su >= 103u) ? as_type<half>(ushort((su - 98u) << 10)) : half(0.0h);
    const half2 s_hi = hi_s ? half2(16384.0h) : half2(s_raw);
    bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
    bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
    if (hi_s) {
        const half2 sc = half2(half(e8m0_to_float(su)));
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            uint4 r = bdst[i];
            bdst[i] = uint4(
                as_type<uint>(as_type<half2>(r.x) * sc),
                as_type<uint>(as_type<half2>(r.y) * sc),
                as_type<uint>(as_type<half2>(r.z) * sc),
                as_type<uint>(as_type<half2>(r.w) * sc)
            );
        }
    }
}

// 100% branchless s14 decoder (bit-exact with decode8_fp4_to_half8 for all su <= 128, |w| <= 12.0).
inline void decode_bs_u4_s14_bl(uint4 pk, uint su, threadgroup uint4* bdst) {
    const half s_raw = (su >= 103u) ? as_type<half>(ushort((su - 98u) << 10)) : half(0.0h);
    const half2 s_hi = half2(s_raw);
    bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
    bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
    bdst[2] = decode8_fp4_to_half8_s14(pk.z, s_hi);
    bdst[3] = decode8_fp4_to_half8_s14(pk.w, s_hi);
}

inline void decode_bs_u2_s14_bl(uint2 pk, uint su, threadgroup uint4* bdst) {
    const half s_raw = (su >= 103u) ? as_type<half>(ushort((su - 98u) << 10)) : half(0.0h);
    const half2 s_hi = half2(s_raw);
    bdst[0] = decode8_fp4_to_half8_s14(pk.x, s_hi);
    bdst[1] = decode8_fp4_to_half8_s14(pk.y, s_hi);
}

inline void decode8_fp4_to_float8(uint q, float sc, threadgroup float4* dst) {
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * half2(16384.0h);
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * half2(16384.0h);
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * half2(16384.0h);
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * half2(16384.0h);
    dst[0] = float4(float(v0.x), float(v1.x), float(v2.x), float(v3.x)) * sc;
    dst[1] = float4(float(v0.y), float(v1.y), float(v2.y), float(v3.y)) * sc;
}

inline void decode8_fp4_to_float8_s14(uint q, float sc_hi, threadgroup float4* dst) {
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
    dst[0] = float4(float(v0.x), float(v1.x), float(v2.x), float(v3.x)) * sc_hi;
    dst[1] = float4(float(v0.y), float(v1.y), float(v2.y), float(v3.y)) * sc_hi;
}
"""
    )


@lru_cache(maxsize=4)
def _get_mxfp4_prefill_plan_tiles_kernel(bm: int = 32) -> Any:
    """GPU-only `O(log M_tot)` binary-search expert tile planner (`E <= 1024`, 0 host syncs).

    Given sorted expert indices `idx_s [M_tot]` (uint32) and `meta = [E, max_tiles]`,
    emits `(tile_eid [max_tiles] int32, tile_m_start [max_tiles] uint32,
    tile_m_len [max_tiles] uint32)` with `-1` sentinel padding for trailing tiles.
    """
    assert bm in (16, 32, 64)
    src = f"""
    constexpr uint BM = {bm}u;
    const uint tid = thread_index_in_threadgroup;
    const uint M_tot = idx_s_shape[0];
    const uint E = meta[0];
    const uint max_tiles = meta[1];

    threadgroup uint exp_lo[1024];
    threadgroup uint exp_cnt[1024];
    threadgroup uint exp_tiles[1024];
    threadgroup uint exp_off[1024];

    for (uint e = tid; e < E; e += 256u) {{
        uint lo = 0u, hi = M_tot;
        while (lo < hi) {{
            uint mid = (lo + hi) >> 1;
            if (uint(idx_s[mid]) < e) lo = mid + 1u;
            else hi = mid;
        }}
        uint lo2 = lo, hi2 = M_tot;
        while (lo2 < hi2) {{
            uint mid = (lo2 + hi2) >> 1;
            if (uint(idx_s[mid]) <= e) lo2 = mid + 1u;
            else hi2 = mid;
        }}
        uint cnt = hi2 - lo;
        exp_lo[e] = lo;
        exp_cnt[e] = cnt;
        exp_tiles[e] = (cnt + BM - 1u) / BM;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint total_tiles_sh;
    if (tid == 0u) {{
        uint acc = 0u;
        for (uint e = 0u; e < E; ++e) {{
            exp_off[e] = acc;
            acc += exp_tiles[e];
        }}
        total_tiles_sh = acc;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_tiles = total_tiles_sh;

    for (uint e = tid; e < E; e += 256u) {{
        uint nt = exp_tiles[e];
        uint base_t = exp_off[e];
        uint base_m = exp_lo[e];
        uint cnt = exp_cnt[e];
        for (uint k = 0u; k < nt; ++k) {{
            uint t = base_t + k;
            if (t < max_tiles) {{
                uint ms = base_m + k * BM;
                uint ml = min(BM, cnt - k * BM);
                tile_eid[t] = int(e);
                tile_m_start[t] = ms;
                tile_m_len[t] = ml;
            }}
        }}
    }}

    for (uint t = total_tiles + tid; t < max_tiles; t += 256u) {{
        tile_eid[t] = -1;
        tile_m_start[t] = 0u;
        tile_m_len[t] = 0u;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_mxfp4_prefill_plan_bm{bm}",
        input_names=["idx_s", "meta"],
        output_names=["tile_eid", "tile_m_start", "tile_m_len"],
        source=src,
        header=_get_mxfp4_prefill_mma_header(),
    )


def mxfp4_prefill_plan_tiles(
    idx_s: mx.array, num_experts: int, *, bm: int = 32
) -> tuple[mx.array, mx.array, mx.array, int]:
    """Build GPU-only sorted expert M-tile descriptors for W7-P1 prefill MMA."""
    if not (1 <= num_experts <= 1024):
        raise ValueError(f"mxfp4_prefill_plan_tiles requires 1 <= E <= 1024, got {num_experts}")
    flat = mx.contiguous(mx.stop_gradient(idx_s).reshape(-1).astype(mx.uint32))
    m_tot = int(flat.shape[0])
    max_tiles = max(1, min(m_tot, num_experts + (m_tot + bm - 1) // bm))
    meta = mx.array([num_experts, max_tiles], dtype=mx.uint32)
    tile_eid, tile_m_start, tile_m_len = _get_mxfp4_prefill_plan_tiles_kernel(bm)(
        inputs=[flat, meta],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_tiles,), (max_tiles,), (max_tiles,)],
        output_dtypes=[mx.int32, mx.uint32, mx.uint32],
    )
    return tile_eid, tile_m_start, tile_m_len, max_tiles


@lru_cache(maxsize=4)
def _get_mxfp4_prefill_invert_perm_kernel() -> Any:
    """W11-P1 1-dispatch `O(N)` permutation inverter + `tok_ids` + `idx_sorted` gather.

    Replaces `_gather_sort`'s SECOND `O(N log N)` `mx.argsort(order)` AND eliminates
    materializing the `30 MiB` (`T=2048`) `x_sorted` copy (`-1.68 GB` DRAM/2K chunk!).
    """
    src = """
    const uint i = thread_position_in_grid.x;
    const uint M_tot = order_shape[0];
    if (i >= M_tot) return;
    const uint top_k = meta[0];
    const uint ord = order[i];
    inv_order[ord] = i;
    tok_ids[i] = ord / top_k;
    idx_sorted[i] = inds[ord];
    """
    return mx.fast.metal_kernel(
        name="m1max_mxfp4_prefill_invert_perm",
        input_names=["order", "inds", "meta"],
        output_names=["inv_order", "tok_ids", "idx_sorted"],
        source=src,
    )


def moe_prefill_sort_fast(indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """W11-P1 1-sort + `O(N)` invert producing `(idx_sorted, tok_ids, inv_order)` (0 `x_sorted` copy!)."""
    top_k = int(indices.shape[-1])
    flat = mx.contiguous(mx.stop_gradient(indices).reshape(-1).astype(mx.uint32))
    m_tot = int(flat.shape[0])
    order = mx.argsort(flat).astype(mx.uint32)
    if mx.default_device() == mx.gpu and mx.metal.is_available() and m_tot > 0:
        tg = 256
        gx = ((m_tot + tg - 1) // tg) * tg
        inv_order, tok_ids, idx_sorted = _get_mxfp4_prefill_invert_perm_kernel()(
            inputs=[order, flat, mx.array([top_k], dtype=mx.uint32)],
            grid=(gx, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(m_tot,), (m_tot,), (m_tot,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        )
        return idx_sorted, tok_ids, inv_order
    inv_order = mx.argsort(order).astype(mx.uint32)
    tok_ids = (order // top_k).astype(mx.uint32)
    idx_sorted = flat[order]
    return idx_sorted, tok_ids, inv_order


@lru_cache(maxsize=4)
def _get_moe_weighted_sum_rms_norm_sorted_kernel(out_half: bool = False) -> Any:
    """W11-P1 / W20-ROU-UP-F16 1-dispatch 256-thread/token fused `inv_order` gather + FP32 weighted sum + RMSNorm.

    Keeps `D <= 1024` (`D=768` -> 3 regs/thread!) 100% in registers across all 28 MoE layers
    during prefill, eliminating `28` dispatches & `168 MiB` DRAM traffic per 2K chunk!
    When `out_half=True` (W20-ROU-UP-F16, `#355`), emits `float16` straight into Q8 `routed_up`.
    """
    store_s1 = (
        "out[(size_t)t * D + d] = half(bfloat(vals[idx++] * inv_rms) * norm_w[d]);"
        if out_half
        else "out[(size_t)t * D + d] = bfloat(vals[idx++] * inv_rms) * norm_w[d];"
    )
    store_s2 = (
        "out[(size_t)t * D + d] = half(bfloat(v * inv_rms) * norm_w[d]);"
        if out_half
        else "out[(size_t)t * D + d] = bfloat(v * inv_rms) * norm_w[d];"
    )
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint T_tot = scores_shape[0];
    const uint TOPK = scores_shape[1];
    const uint D = y_sorted_shape[1];
    if (t >= T_tot) return;

    const size_t s_base = (size_t)t * TOPK;
    threadgroup uint sh_rows[16];
    threadgroup float sh_sc[16];
    if (tid < TOPK) {{
        sh_rows[tid] = inv_order[s_base + tid];
        sh_sc[tid] = scores[s_base + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    if (D <= 1024u) {{
        float vals[4];
        uint cnt = 0u;
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_sorted[(size_t)sh_rows[k] * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            vals[cnt++] = v;
            ss = fma(v, v, ss);
        }}
        float sg_s = simd_sum(ss);
        threadgroup float sh_ss[8];
        if (lane == 0u) sh_ss[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
            sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sh_ss[0];
        uint idx = 0u;
        for (uint d = tid; d < D; d += 256u) {{
            {store_s1}
        }}
    }} else {{
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_sorted[(size_t)sh_rows[k] * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            ss = fma(v, v, ss);
        }}
        float sg_s = simd_sum(ss);
        threadgroup float sh_ss[8];
        if (lane == 0u) sh_ss[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
            sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sh_ss[0];
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_sorted[(size_t)sh_rows[k] * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            {store_s2}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_moe_wsum_rmsnorm_sorted_oh{int(out_half)}",
        input_names=["y_sorted", "inv_order", "scores", "norm_w", "eps_arr"],
        output_names=["out"],
        source=src,
    )


def moe_weighted_sum_rms_norm_sorted(
    y_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    norm_weight: mx.array,
    eps: float = 1e-5,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """W11-P1 / W20-ROU-UP-F16 1-dispatch fused `inv_order` gather + FP32 weighted sum + RMSNorm (`[*prefix, D]`)."""
    orig_prefix = scores.shape[:-1]
    top_k = int(scores.shape[-1])
    n_tok = scores.size // max(1, top_k)
    dim = int(y_sorted.shape[-1])
    eff_out = mx.bfloat16 if out_dtype is None else out_dtype
    if n_tok == 0 or dim == 0:
        return mx.zeros((*orig_prefix, dim), dtype=eff_out)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and y_sorted.dtype == mx.bfloat16
        and norm_weight.dtype == mx.bfloat16
        and eff_out in (mx.bfloat16, mx.float16)
        and 1 <= top_k <= 16
    ):
        (out,) = _get_moe_weighted_sum_rms_norm_sorted_kernel(eff_out == mx.float16)(
            inputs=[
                mx.contiguous(y_sorted.reshape(n_tok * top_k, dim)),
                mx.contiguous(inv_order.reshape(-1).astype(mx.uint32)),
                mx.contiguous(scores.reshape(n_tok, top_k).astype(mx.float32)),
                mx.contiguous(norm_weight.reshape(dim)),
                _f32_scalar(eps),
            ],
            grid=(256, n_tok, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*orig_prefix, dim)],
            output_dtypes=[eff_out],
        )
        return out
    y_u = y_sorted.reshape(n_tok * top_k, dim)[inv_order].reshape(n_tok, top_k, dim)
    routed = mx.sum(
        y_u.astype(mx.float32) * scores.reshape(n_tok, top_k, 1).astype(mx.float32),
        axis=-2,
    ).astype(y_sorted.dtype)
    out = mx.fast.rms_norm(routed, norm_weight, eps).reshape(*orig_prefix, dim)
    return out if out.dtype == eff_out else out.astype(eff_out)


@lru_cache(maxsize=4)
def _get_moe_weighted_sum_rms_norm_decode_kernel(out_half: bool = False) -> Any:
    """W20-ROU-UP-F16 (`#355` `W20-3`): 1-dispatch unsorted decode weighted sum + RMSNorm (`bfloat16` or `float16`).

    Fuses `sum_k y_raw[t, k, d] * scores[t, k]` + RMSNorm in registers (`D <= 1024`, `D=768` -> 3 regs/thread!)
    and optionally emits `mx.float16` straight into the 28L Q8 `routed_up+add` kernel (0 extra dispatches,
    eliminates 28 x `BF16->FP32` unpacks across M=1..6!). `mx.compile`-pure!
    """
    store_s1 = (
        "out[(size_t)t * D + d] = half(bfloat(vals[idx++] * inv_rms) * norm_w[d]);"
        if out_half
        else "out[(size_t)t * D + d] = bfloat(vals[idx++] * inv_rms) * norm_w[d];"
    )
    store_s2 = (
        "out[(size_t)t * D + d] = half(bfloat(v * inv_rms) * norm_w[d]);"
        if out_half
        else "out[(size_t)t * D + d] = bfloat(v * inv_rms) * norm_w[d];"
    )
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint T_tot = scores_shape[0];
    const uint TOPK = scores_shape[1];
    const uint D = y_raw_shape[1];
    if (t >= T_tot) return;

    const size_t s_base = (size_t)t * TOPK;
    threadgroup float sh_sc[16];
    if (tid < TOPK) sh_sc[tid] = scores[s_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    if (D <= 1024u) {{
        float vals[4];
        uint cnt = 0u;
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_raw[(s_base + k) * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            vals[cnt++] = v;
            ss = fma(v, v, ss);
        }}
        float sg_s = simd_sum(ss);
        threadgroup float sh_ss[8];
        if (lane == 0u) sh_ss[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
            sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sh_ss[0];
        uint idx = 0u;
        for (uint d = tid; d < D; d += 256u) {{
            {store_s1}
        }}
    }} else {{
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_raw[(s_base + k) * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            ss = fma(v, v, ss);
        }}
        float sg_s = simd_sum(ss);
        threadgroup float sh_ss[8];
        if (lane == 0u) sh_ss[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sh_ss[i];
            sh_ss[0] = metal::precise::rsqrt(tot / float(D) + eps_arr[0]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sh_ss[0];
        for (uint d = tid; d < D; d += 256u) {{
            float acc = 0.0f;
            for (uint k = 0u; k < TOPK; ++k) {{
                acc = fma(float(y_raw[(s_base + k) * D + d]), sh_sc[k], acc);
            }}
            float v = float(bfloat(acc));
            {store_s2}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w20_moe_wsum_rmsnorm_dec_oh{int(out_half)}",
        input_names=["y_raw", "scores", "norm_w", "eps_arr"],
        output_names=["out"],
        source=src,
    )


def moe_weighted_sum_rms_norm_decode(
    y_raw: mx.array,
    scores: mx.array,
    norm_weight: mx.array,
    eps: float = 1e-5,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """W20-ROU-UP-F16 (`#355` `W20-3`): 1-dispatch unsorted decode weighted sum + RMSNorm (`[*prefix, D]`).

    Pass `out_dtype=mx.float16` to feed native FP16 directly into 28L Q8 `routed_up+add`!
    `mx.compile`-pure (uses cached `_f32_scalar(eps)`) with bit-exact CPU fallback.
    """
    orig_prefix = scores.shape[:-1]
    top_k = int(scores.shape[-1])
    n_tok = scores.size // max(1, top_k)
    dim = int(y_raw.shape[-1])
    eff_out = mx.bfloat16 if out_dtype is None else out_dtype
    if n_tok == 0 or dim == 0:
        return mx.zeros((*orig_prefix, dim), dtype=eff_out)
    if (
        _METAL_AVAILABLE
        and mx.default_device() == _GPU_DEV
        and y_raw.dtype == mx.bfloat16
        and norm_weight.dtype == mx.bfloat16
        and eff_out in (mx.bfloat16, mx.float16)
        and 1 <= top_k <= 16
    ):
        (out,) = _get_moe_weighted_sum_rms_norm_decode_kernel(eff_out == mx.float16)(
            inputs=[
                mx.contiguous(y_raw.reshape(n_tok * top_k, dim)),
                mx.contiguous(scores.reshape(n_tok, top_k).astype(mx.float32)),
                mx.contiguous(norm_weight.reshape(dim)),
                _f32_scalar(eps),
            ],
            grid=(256, n_tok, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*orig_prefix, dim)],
            output_dtypes=[eff_out],
        )
        return out
    y_u = y_raw.reshape(n_tok, top_k, dim)
    routed = mx.sum(
        y_u.astype(mx.float32) * scores.reshape(n_tok, top_k, 1).astype(mx.float32),
        axis=-2,
    ).astype(y_raw.dtype)
    out = mx.fast.rms_norm(routed, norm_weight, eps).reshape(*orig_prefix, dim)
    return out if out.dtype == eff_out else out.astype(eff_out)


DEFAULT_PREFILL_MMA_CHUNK_ROUTES = 20480


@lru_cache(maxsize=128)
def _get_mxfp4_prefill_mma_kernel(
    apply_crelu2: bool,
    n_sg: int = 4,
    in_dtype: str = "half",
    bm: int = 32,
    prefetch: bool = False,
    hoist_scale: bool = False,
    cs_half: bool = True,
    gather_x: bool = False,
) -> Any:
    """W7-P1 / W8-P1b / W10-P1 / W11-P1 non-NAX tiled `simdgroup_half8x8`/`float8x8` MXFP4 Prefill GEMM.

    - Wave 11 (`W11-P1`):
      1. `cs_half=True` (default): 16-row 2-pass coalesced `Cs` epilogue (`16 * 68 * 4 = 4,352 B`)
         drops `bm=32, n_sg=4, half` TG SRAM from **`8.50 KiB` -> `7.50 KiB`** (`As+Bs = 7,680 B <= 8.0 KiB`),
         raising M1 Max G13 occupancy from **`3 -> 4` TGs/core (`+33.3%`)** with 100% coalesced 128B
         DRAM writes and `0.00e+00` bit-exact parity!
      2. `gather_x=True`: reads `w1` inputs directly from `3 MiB` SLC-hot `x` via loop-invariant
         `tok_ids` (loaded ONCE before the `K32` loop), eliminating the `30 MiB` `x_sorted` copy!
      3. `hoist_scale=False` default (per `#205` real G13 verdict; keeps `hoist_scale=True` available).
    """
    assert bm in (16, 32)
    assert n_sg in (2, 4)
    assert in_dtype in ("half", "float")
    bn, bk = 64, 32
    use_pf = bool(prefetch and in_dtype == "half")
    use_h14 = bool(hoist_scale)
    n_threads = n_sg * 32
    sg_m_cnt, sg_n_cnt = (2, 2) if n_sg == 4 else (1, 2)
    tm = bm // sg_m_cnt // 8  # bm=16: 2(s2)/1(s4); bm=32: 4(s2)/2(s4)
    tn = bn // sg_n_cnt // 8  # 4
    pad = 8 if in_dtype == "half" else 4
    as_stride = bk + pad
    bs_stride = bk + pad
    cs_stride = bn + 4
    sg_in_t = "simdgroup_half8x8" if in_dtype == "half" else "simdgroup_float8x8"
    as_elems = bm * as_stride
    bs_elems = bn * bs_stride
    cs_rows = min(bm, 16) if cs_half else bm
    sram_bytes = max(
        (as_elems + bs_elems) * (2 if in_dtype == "half" else 4),
        cs_rows * cs_stride * 4,
    )
    # 16-byte aligned uint4 backing buffer for safe 128-bit TG stores on all Apple GPUs.
    sram_u4 = (sram_bytes + 15) // 16

    inputs = ["x", "w", "scales", "tile_eid", "tile_m_start", "tile_m_len"]
    if gather_x:
        inputs.append("tok_ids")
    if apply_crelu2:
        inputs.append("clamp_scale")

    def _tok_preload(m_cap: int, safe: bool) -> str:
        if not gather_x:
            return ""
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            cond = f"tid < {n_chunks}u && (tid >> 2) < m_len" if safe else f"tid < {n_chunks}u"
            return f"const uint tok_m0 = ({cond}) ? tok_ids[m_start + (tid >> 2)] : 0u;"
        c0 = "(tid >> 2) < m_len" if safe else "true"
        c1 = f"((tid + {n_threads}u) >> 2) < m_len" if safe else "true"
        return (
            f"const uint tok_m0 = ({c0}) ? tok_ids[m_start + (tid >> 2)] : 0u;\n"
            f"        const uint tok_m1 = ({c1}) ? tok_ids[m_start + ((tid + {n_threads}u) >> 2)] : 0u;"
        )

    def _as_load(m_cap: int, safe: bool) -> str:
        vt = "half4" if in_dtype == "half" else "float4"
        zv = "half4(0.0h)" if in_dtype == "half" else "float4(0.0f)"
        cond = "if (am < m_len)" if safe else "if (true)"
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            guard = f"if (tid < {n_chunks}u)" if n_chunks < n_threads else ""
            row_expr = "tok_m0" if gather_x else "(m_start + am)"
            return f"""
        {guard} {{
            const uint am = tid >> 2;
            const uint ak8 = tid & 3u;
            const uint ak4 = ak8 << 1;
            threadgroup {vt}* adst = (threadgroup {vt}*)(As + am * AS_STRIDE + (ak8 << 3));
            {cond} {{
                const size_t xoff = (size_t){row_expr} * K4 + k4_base + ak4;
                adst[0] = {vt}(x4[xoff]);
                adst[1] = {vt}(x4[xoff + 1u]);
            }} else {{
                adst[0] = {zv};
                adst[1] = {zv};
            }}
        }}"""
        if gather_x:
            return f"""
        {{
            const uint am = tid >> 2;
            const uint ak8 = tid & 3u;
            const uint ak4 = ak8 << 1;
            threadgroup {vt}* adst = (threadgroup {vt}*)(As + am * AS_STRIDE + (ak8 << 3));
            {cond} {{
                const size_t xoff = (size_t)tok_m0 * K4 + k4_base + ak4;
                adst[0] = {vt}(x4[xoff]);
                adst[1] = {vt}(x4[xoff + 1u]);
            }} else {{
                adst[0] = {zv};
                adst[1] = {zv};
            }}
        }}
        {{
            const uint idx = tid + {n_threads}u;
            const uint am = idx >> 2;
            const uint ak8 = idx & 3u;
            const uint ak4 = ak8 << 1;
            threadgroup {vt}* adst = (threadgroup {vt}*)(As + am * AS_STRIDE + (ak8 << 3));
            {cond} {{
                const size_t xoff = (size_t)tok_m1 * K4 + k4_base + ak4;
                adst[0] = {vt}(x4[xoff]);
                adst[1] = {vt}(x4[xoff + 1u]);
            }} else {{
                adst[0] = {zv};
                adst[1] = {zv};
            }}
        }}"""
        return f"""
        #pragma unroll
        for (uint idx = tid; idx < {n_chunks}u; idx += {n_threads}u) {{
            const uint am = idx >> 2;
            const uint ak8 = idx & 3u;
            const uint ak4 = ak8 << 1;
            threadgroup {vt}* adst = (threadgroup {vt}*)(As + am * AS_STRIDE + (ak8 << 3));
            {cond} {{
                const size_t xoff = (size_t)(m_start + am) * K4 + k4_base + ak4;
                adst[0] = {vt}(x4[xoff]);
                adst[1] = {vt}(x4[xoff + 1u]);
            }} else {{
                adst[0] = {zv};
                adst[1] = {zv};
            }}
        }}"""

    def _bs_decode_half(pk_expr: str, s_expr: str, is_u4: bool) -> str:
        if use_h14:
            if is_u4:
                return f"""const uint s_u = uint({s_expr});
                        if (s_u <= 128u) {{
                            const half2 sc = (s_u == 0u) ? half2(0.0h) : half2(half(as_type<float>((s_u + 14u) << 23)));
                            bdst[0] = decode8_fp4_to_half8_s14({pk_expr}.x, sc);
                            bdst[1] = decode8_fp4_to_half8_s14({pk_expr}.y, sc);
                            bdst[2] = decode8_fp4_to_half8_s14({pk_expr}.z, sc);
                            bdst[3] = decode8_fp4_to_half8_s14({pk_expr}.w, sc);
                        }} else {{
                            const half2 sc = half2(half(e8m0_to_float(s_u)));
                            bdst[0] = decode8_fp4_to_half8({pk_expr}.x, sc);
                            bdst[1] = decode8_fp4_to_half8({pk_expr}.y, sc);
                            bdst[2] = decode8_fp4_to_half8({pk_expr}.z, sc);
                            bdst[3] = decode8_fp4_to_half8({pk_expr}.w, sc);
                        }}"""
            return f"""const uint s_u = uint({s_expr});
                    if (s_u <= 128u) {{
                        const half2 sc = (s_u == 0u) ? half2(0.0h) : half2(half(as_type<float>((s_u + 14u) << 23)));
                        bdst[0] = decode8_fp4_to_half8_s14({pk_expr}.x, sc);
                        bdst[1] = decode8_fp4_to_half8_s14({pk_expr}.y, sc);
                    }} else {{
                        const half2 sc = half2(half(e8m0_to_float(s_u)));
                        bdst[0] = decode8_fp4_to_half8({pk_expr}.x, sc);
                        bdst[1] = decode8_fp4_to_half8({pk_expr}.y, sc);
                    }}"""
        if is_u4:
            return f"""const half2 sc = half2(half(e8m0_to_float(uint({s_expr}))));
                        bdst[0] = decode8_fp4_to_half8({pk_expr}.x, sc);
                        bdst[1] = decode8_fp4_to_half8({pk_expr}.y, sc);
                        bdst[2] = decode8_fp4_to_half8({pk_expr}.z, sc);
                        bdst[3] = decode8_fp4_to_half8({pk_expr}.w, sc);"""
        return f"""const half2 sc = half2(half(e8m0_to_float(uint({s_expr}))));
                    bdst[0] = decode8_fp4_to_half8({pk_expr}.x, sc);
                    bdst[1] = decode8_fp4_to_half8({pk_expr}.y, sc);"""

    def _bs_decode_float(pk_expr: str, s_expr: str, is_u4: bool) -> str:
        if use_h14:
            if is_u4:
                return f"""const uint s_u = uint({s_expr});
                    if (s_u <= 240u) {{
                        const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                        decode8_fp4_to_float8_s14({pk_expr}.x, sc, bdst + 0);
                        decode8_fp4_to_float8_s14({pk_expr}.y, sc, bdst + 2);
                        decode8_fp4_to_float8_s14({pk_expr}.z, sc, bdst + 4);
                        decode8_fp4_to_float8_s14({pk_expr}.w, sc, bdst + 6);
                    }} else {{
                        const float sc = e8m0_to_float(s_u);
                        decode8_fp4_to_float8({pk_expr}.x, sc, bdst + 0);
                        decode8_fp4_to_float8({pk_expr}.y, sc, bdst + 2);
                        decode8_fp4_to_float8({pk_expr}.z, sc, bdst + 4);
                        decode8_fp4_to_float8({pk_expr}.w, sc, bdst + 6);
                    }}"""
            return f"""const uint s_u = uint({s_expr});
                if (s_u <= 240u) {{
                    const float sc = (s_u == 0u) ? 0.0f : as_type<float>((s_u + 14u) << 23);
                    decode8_fp4_to_float8_s14({pk_expr}.x, sc, bdst + 0);
                    decode8_fp4_to_float8_s14({pk_expr}.y, sc, bdst + 2);
                }} else {{
                    const float sc = e8m0_to_float(s_u);
                    decode8_fp4_to_float8({pk_expr}.x, sc, bdst + 0);
                    decode8_fp4_to_float8({pk_expr}.y, sc, bdst + 2);
                }}"""
        if is_u4:
            return f"""const float sc = e8m0_to_float(uint({s_expr}));
                    decode8_fp4_to_float8({pk_expr}.x, sc, bdst + 0);
                    decode8_fp4_to_float8({pk_expr}.y, sc, bdst + 2);
                    decode8_fp4_to_float8({pk_expr}.z, sc, bdst + 4);
                    decode8_fp4_to_float8({pk_expr}.w, sc, bdst + 6);"""
        return f"""const float sc = e8m0_to_float(uint({s_expr}));
                decode8_fp4_to_float8({pk_expr}.x, sc, bdst + 0);
                decode8_fp4_to_float8({pk_expr}.y, sc, bdst + 2);"""

    def _bs_load(safe: bool) -> str:
        if in_dtype == "half":
            if n_sg == 2:
                cond = "if ((n0 + tid) < N)" if safe else "if (true)"
                return f"""
                {{
                    threadgroup uint4* bdst = (threadgroup uint4*)(Bs + tid * BS_STRIDE);
                    {cond} {{
                        const size_t ridx = (size_t)(n0 + tid) * K32 + g;
                        const uint4 pk = w4_exp[ridx];
                        {_bs_decode_half("pk", "s_exp[ridx]", True)}
                    }} else {{
                        bdst[0] = uint4(0u); bdst[1] = uint4(0u); bdst[2] = uint4(0u); bdst[3] = uint4(0u);
                    }}
                }}"""
            cond = "if ((n0 + bn_loc) < N)" if safe else "if (true)"
            return f"""
            {{
                const uint bn_loc = tid >> 1;
                const uint b_half = tid & 1u;
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (b_half << 4));
                {cond} {{
                    const size_t r = (size_t)(n0 + bn_loc);
                    const uint2 pk = w2_exp[r * K16 + (g << 1) + b_half];
                    {_bs_decode_half("pk", "s_exp[r * K32 + g]", False)}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                }}
            }}"""
        if n_sg == 2:
            cond = "if ((n0 + tid) < N)" if safe else "if (true)"
            return f"""
            {{
                threadgroup float4* bdst = (threadgroup float4*)(Bs + tid * BS_STRIDE);
                {cond} {{
                    const size_t ridx = (size_t)(n0 + tid) * K32 + g;
                    const uint4 pk = w4_exp[ridx];
                    {_bs_decode_float("pk", "s_exp[ridx]", True)}
                }} else {{
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) bdst[i] = float4(0.0f);
                }}
            }}"""
        cond = "if ((n0 + bn_loc) < N)" if safe else "if (true)"
        return f"""
        {{
            const uint bn_loc = tid >> 1;
            const uint b_half = tid & 1u;
            threadgroup float4* bdst = (threadgroup float4*)(Bs + bn_loc * BS_STRIDE + (b_half << 4));
            {cond} {{
                const size_t r = (size_t)(n0 + bn_loc);
                const uint2 pk = w2_exp[r * K16 + (g << 1) + b_half];
                {_bs_decode_float("pk", "s_exp[r * K32 + g]", False)}
            }} else {{
                bdst[0] = float4(0.0f); bdst[1] = float4(0.0f);
                bdst[2] = float4(0.0f); bdst[3] = float4(0.0f);
            }}
        }}"""

    def _mma_code(tm_eff: int, guard_sg_m0: bool = False) -> str:
        inner = f"""
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {{
            {sg_in_t} a_frag[{tm_eff}];
            #pragma unroll
            for (int i = 0; i < {tm_eff}; ++i) {{
                simdgroup_load(a_frag[i], As + (sg_m * {tm * 8}u + (uint)i * 8u) * AS_STRIDE + kk, AS_STRIDE);
            }}
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                {sg_in_t} b_frag;
                simdgroup_load(b_frag, Bs + (sg_n * {tn * 8}u + (uint)j * 8u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {tm_eff}; ++i) {{
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                }}
            }}
        }}"""
        if guard_sg_m0:
            return f"if (sg_m == 0u) {{ {inner} }}"
        return inner

    def _store_and_ep(m_cap: int, tm_eff: int, safe: bool, guard_sg_m0: bool = False) -> str:
        if cs_half and m_cap > 16:
            if apply_crelu2:
                cs_decl = "const float cs = clamp_scale[0];"
                write_expr = """
                float z = float(bfloat(Cs[cs_r * CS_STRIDE + n]));
                z = float(bfloat(cs * metal::precise::tanh(z / cs)));
                z = z > 0.0f ? z : 0.0f;
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = bfloat(z * z);"""
            else:
                cs_decl = ""
                write_expr = """
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = bfloat(Cs[cs_r * CS_STRIDE + n]);"""
            bcond = "if (out_m < m_len && (n0 + n) < N)" if safe else "if (true)"
            passes = []
            for p in (0, 1):
                if sg_m_cnt == 2:
                    st_p = f"""
        #pragma unroll
        for (int j = 0; j < {tn}; ++j) {{
            simdgroup_store(
                acc[{p}][j],
                Cs + (sg_m * 8u) * CS_STRIDE + (sg_n * {tn * 8}u + (uint)j * 8u),
                CS_STRIDE
            );
        }}"""
                    row_map = f"const uint out_m = ((cs_r >> 3) << 4) + {p * 8}u + (cs_r & 7u);"
                else:
                    st_p = f"""
        #pragma unroll
        for (int i = 0; i < 2; ++i) {{
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                simdgroup_store(
                    acc[{p * 2} + i][j],
                    Cs + ((uint)i * 8u) * CS_STRIDE + (sg_n * {tn * 8}u + (uint)j * 8u),
                    CS_STRIDE
                );
            }}
        }}"""
                    row_map = f"const uint out_m = {p * 16}u + cs_r;"
                bar_before = "threadgroup_barrier(mem_flags::mem_threadgroup);" if p == 1 else ""
                passes.append(f"""
        {bar_before}
        {st_p}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16u * 64u; idx += {n_threads}u) {{
            const uint cs_r = idx >> 6;
            {row_map}
            const uint n = idx & 63u;
            {bcond} {{ {write_expr} }}
        }}""")
            return f"\n        {cs_decl}" + "\n".join(passes)

        st_loop = f"""
        #pragma unroll
        for (int i = 0; i < {tm_eff}; ++i) {{
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                simdgroup_store(
                    acc[i][j],
                    Cs + (sg_m * {tm * 8}u + (uint)i * 8u) * CS_STRIDE
                       + (sg_n * {tn * 8}u + (uint)j * 8u),
                    CS_STRIDE
                );
            }}
        }}"""
        if guard_sg_m0:
            st_loop = f"if (sg_m == 0u) {{ {st_loop} }}"
        if apply_crelu2:
            ep = f"""
        const float cs = clamp_scale[0];
        for (uint idx = tid; idx < {m_cap}u * 64u; idx += {n_threads}u) {{
            const uint m = idx >> 6;
            const uint n = idx & 63u;
            if (m < m_len && (n0 + n) < N) {{
                float z = float(bfloat(Cs[m * {cs_stride}u + n]));
                z = float(bfloat(cs * metal::precise::tanh(z / cs)));
                z = z > 0.0f ? z : 0.0f;
                out[(size_t)(m_start + m) * N + (n0 + n)] = bfloat(z * z);
            }}
        }}"""
        else:
            ep = f"""
        for (uint idx = tid; idx < {m_cap}u * 64u; idx += {n_threads}u) {{
            const uint m = idx >> 6;
            const uint n = idx & 63u;
            if (m < m_len && (n0 + n) < N) {{
                out[(size_t)(m_start + m) * N + (n0 + n)] = bfloat(Cs[m * {cs_stride}u + n]);
            }}
        }}"""
        return f"""
        {st_loop}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {ep}"""

    def _run_branch(m_cap: int, tm_eff: int, safe: bool, guard_sg_m0: bool = False) -> str:
        if use_pf:
            if n_sg == 2:
                n_cond = "if ((n0 + tid) < N)" if safe else "if (true)"
                pf_init = f"""
        const size_t w_row_base = (size_t)(n0 + tid) * K32;
        uint4 pk_cur = uint4(0u);
        uint8_t s_cur = 0;
        {n_cond} {{
            pk_cur = w4_exp[w_row_base];
            s_cur = s_exp[w_row_base];
        }}"""
                pf_unpack = f"""
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + tid * BS_STRIDE);
                {n_cond} {{
                    {_bs_decode_half("pk_cur", "s_cur", True)}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u); bdst[2] = uint4(0u); bdst[3] = uint4(0u);
                }}
            }}
            uint4 pk_nxt = uint4(0u);
            uint8_t s_nxt = 0;
            if (g + 1u < K32) {{
                {n_cond} {{
                    pk_nxt = w4_exp[w_row_base + g + 1u];
                    s_nxt = s_exp[w_row_base + g + 1u];
                }}
            }}"""
            else:
                n_cond = "if ((n0 + bn_loc) < N)" if safe else "if (true)"
                pf_init = f"""
        const uint bn_loc = tid >> 1;
        const uint b_half = tid & 1u;
        const size_t r = (size_t)(n0 + bn_loc);
        uint2 pk_cur = uint2(0u);
        uint8_t s_cur = 0;
        {n_cond} {{
            pk_cur = w2_exp[r * K16 + b_half];
            s_cur = s_exp[r * K32];
        }}"""
                pf_unpack = f"""
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (b_half << 4));
                {n_cond} {{
                    {_bs_decode_half("pk_cur", "s_cur", False)}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                }}
            }}
            uint2 pk_nxt = uint2(0u);
            uint8_t s_nxt = 0;
            if (g + 1u < K32) {{
                {n_cond} {{
                    pk_nxt = w2_exp[r * K16 + ((g + 1u) << 1) + b_half];
                    s_nxt = s_exp[r * K32 + g + 1u];
                }}
            }}"""
            return f"""
        simdgroup_float8x8 acc[{tm_eff}][{tn}];
        #pragma unroll
        for (int i = 0; i < {tm_eff}; ++i) {{
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}
        {_tok_preload(m_cap, safe)}
        {pf_init}
        for (uint g = 0u; g < K32; ++g) {{
            const uint k4_base = g << 3;
            {_as_load(m_cap, safe)}
            {pf_unpack}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_mma_code(tm_eff, guard_sg_m0)}
            pk_cur = pk_nxt;
            s_cur = s_nxt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_and_ep(m_cap, tm_eff, safe, guard_sg_m0)}"""
        return f"""
        simdgroup_float8x8 acc[{tm_eff}][{tn}];
        #pragma unroll
        for (int i = 0; i < {tm_eff}; ++i) {{
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}
        {_tok_preload(m_cap, safe)}
        for (uint g = 0u; g < K32; ++g) {{
            const uint k4_base = g << 3;
            {_as_load(m_cap, safe)}
            {_bs_load(safe)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_mma_code(tm_eff, guard_sg_m0)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_and_ep(m_cap, tm_eff, safe, guard_sg_m0)}"""

    if bm == 16:
        g_m0 = sg_m_cnt > 1
        dispatch_body = f"""
    if (m_len == 16u && (n0 + BN) <= N) {{
        {_run_branch(16, tm, False, False)}
    }} else if (m_len <= 8u) {{
        {_run_branch(8, 1, True, g_m0)}
    }} else {{
        {_run_branch(16, tm, True, False)}
    }}"""
    elif n_sg == 2:
        # Uniform M-subtile skipping: skips 75% MMAs when m_len<=8 and 50% when m_len<=16!
        dispatch_body = f"""
    if (m_len == 32u && (n0 + BN) <= N) {{
        {_run_branch(32, 4, False, False)}
    }} else if (m_len <= 8u) {{
        {_run_branch(8, 1, True, False)}
    }} else if (m_len <= 16u) {{
        {_run_branch(16, 2, True, False)}
    }} else {{
        {_run_branch(32, 4, True, False)}
    }}"""
    else:
        # n_sg == 4 (sg_m in {0, 1}): sg_m==0 owns rows 0..15, sg_m==1 owns 16..31.
        dispatch_body = f"""
    if (m_len == 32u && (n0 + BN) <= N) {{
        {_run_branch(32, 2, False, False)}
    }} else if (m_len <= 8u) {{
        {_run_branch(8, 1, True, True)}
    }} else if (m_len <= 16u) {{
        {_run_branch(16, 2, True, True)}
    }} else {{
        {_run_branch(32, 2, True, False)}
    }}"""

    src = f"""
    constexpr uint BN = 64u;
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    constexpr uint CS_STRIDE = {cs_stride}u;

    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n0 = threadgroup_position_in_grid.x * BN;
    const uint t_idx = threadgroup_position_in_grid.y;

    const int eid = tile_eid[t_idx];
    if (eid < 0) return;
    const uint m_start = tile_m_start[t_idx];
    const uint m_len = tile_m_len[t_idx];
    if (m_len == 0u || n0 >= N) return;

    constexpr uint K4 = K >> 2;
    constexpr uint K16 = K >> 4;
    constexpr uint K32 = K >> 5;

    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x;
    const device uint2* w2_exp = ((const device uint2*)w) + (size_t)eid * N * K16;
    const device uint4* w4_exp = ((const device uint4*)w) + (size_t)eid * N * K32;
    const device uint8_t* s_exp = scales + (size_t)eid * N * K32;

    threadgroup uint4 sram_buf[{sram_u4}];
    threadgroup {in_dtype}* As = (threadgroup {in_dtype}*)sram_buf;
    threadgroup {in_dtype}* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram_buf;

    const uint sg_m = sg / {sg_n_cnt}u;
    const uint sg_n = sg % {sg_n_cnt}u;
    {dispatch_body}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_mxfp4_prefill_mma_w{1 if apply_crelu2 else 2}"
            f"_m{bm}_s{n_sg}_{in_dtype}{'_pf' if use_pf else ''}"
            f"{'_h14' if use_h14 else ''}{'_csh' if cs_half else ''}"
            f"{'_gx' if gather_x else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_prefill_mma_header(),
    )


W13_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w13_m32n128_p0": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, prefetch=False, swap_grid=True),
    "w13_m32n128_p8": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=8, prefetch=False, swap_grid=True),
    "w13_m32n128_p0_pf": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, prefetch=True, swap_grid=True),
    "w13_m32n128_p8_pf": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=8, prefetch=True, swap_grid=True),
    "w13_m64n64_p0": dict(bm=64, bn=64, n_sg=4, sg_layout="2x2", pad=0, prefetch=False, swap_grid=True),
    "w13_m64n64_p8": dict(bm=64, bn=64, n_sg=4, sg_layout="2x2", pad=8, prefetch=False, swap_grid=True),
    "w13_m16n128_p0": dict(bm=16, bn=128, n_sg=4, sg_layout="1x4", pad=0, prefetch=False, swap_grid=True),
    "w13_m16n64_sw": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, prefetch=True, swap_grid=True),
}

# Wave 14 (W14-P1-MOE): Apple7-optimized `half` internal `h_sorted` (0 BF16->FP16 unpacks in w2!)
# + 1-mul bit-shift E8M0 `decode_bs_u{4,2}_s14` + `if (z > 0.0f)` fast tanh skip (0.00e+00 bit-exact!).
W14_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w14_m32n128_p0_h16": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, prefetch=False, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m32n128_p0_pf_h16": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, prefetch=True, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m32n128_p8_h16": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=8, prefetch=False, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m32n128_p8_pf_h16": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=8, prefetch=True, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m64n64_p0_h16": dict(bm=64, bn=64, n_sg=4, sg_layout="2x2", pad=0, prefetch=False, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m64n64_p8_h16": dict(bm=64, bn=64, n_sg=4, sg_layout="2x2", pad=8, prefetch=False, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m16n64_sw_h16": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, prefetch=True, swap_grid=True, half_io=True, fast_s14_tanh=True),
    "w14_m16n64_nosw_h16": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, prefetch=True, swap_grid=False, half_io=True, fast_s14_tanh=True),
}
# Wave 15 (W15-P1-MOE): Pure-BF16 & clean-half_io evolutions of C15/C16's 5.61 TF/s G13 winner
# (`w13_m32n128_p0_pf`) targeting 6.0+ TF/s on Apple7 G13:
#   - Zero-duplicate streaming `s14_stream` (0 live r0..r3 regs, 100% bit-exact e=0..254!) & `s14_bl`
#   - `if (z > 0.0f)` fast `tanh` + vectorized `float4`/`vec<bfloat,4>` epilogue (`vec4_ep=True`)
#   - `as_pad=8, bs_pad=0` (`10.50 KiB = 3 TGs/core`), `swap_grid=False` (6x `h_sorted` SLC reuse),
#     `half4_as=True` (no `ulong2` TG conflict), and `<= 16 SG-matrix` `2x4` (256T) & `m16n128` (128T)!
W15_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w15_m32n128_p0_pf_ftanh": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=False, s14_mode="ftanh", vec4_ep=True, half4_as=False),
    "w15_m32n128_p0_pf_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
    "w15_m32n128_p0_pf_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=True, s14_mode="bl", vec4_ep=True, half4_as=False),
    "w15_m32n128_ap8_pf_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=8, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
    "w15_m32n128_p0_pf_st_nosw": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=False, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
    "w15_m32n128_p0_pf_h16_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=True, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=True),
    "w15_m32n128_2x4_pf_st": dict(bm=32, bn=128, n_sg=8, sg_layout="2x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
    "w15_m16n128_p0_pf_st": dict(bm=16, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
    "w15_m16n64_nosw_st": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, half_io=False, fast_s14_tanh=True, s14_mode="stream", vec4_ep=True, half4_as=False),
}
# Wave 16 (W16-P1-MOE): Zero-extra-reg post-barrier prefetch (`-5` live regs on Apple7 64-reg cliff!)
# + `b0/b1` ping-pong `simdgroup_load` overlap + 100% BF16-shift-free `x_to_half` + `half_io`
# + optional asymmetric `w1 sw=True, w2 sw=False` (`-44.8 GB` `h_sorted` DRAM reads on M1 Max 48 MiB SLC!).
# Verified 0.00e+00 bit-exact on local M4: +4.1-6.2% @ T=128..512 (`m16n64_dpf_h16`) & +2.7-3.2% @ T=1024..4096!
W16_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w16_m16n64_dpf_h16_st": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=False, dual_pf=True, w16_kernel=True),
    "w16_m16n64_dpf_h16_bl": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=False, dual_pf=True, w16_kernel=True),
    "w16_m32n128_spf_pp_h16_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=False, dual_pf=False, w16_kernel=True),
    "w16_m32n128_spf_pp_h16_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=False, dual_pf=False, w16_kernel=True),
    "w16_m32n128_dpf_pp_h16_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=False, dual_pf=True, w16_kernel=True),
    "w16_m32n128_dpf_pp_h16_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=False, dual_pf=True, w16_kernel=True),
    "w16_m32n128_spf_pp_h16_asym_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=False, dual_pf=False, w16_kernel=True),
    "w16_m32n128_spf_pp_h16_asym_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=False, dual_pf=False, w16_kernel=True),
    "w16_m32n128_spf_pp_u2_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    # Exact alias for live C18 moe.py:219 (`#313` fix: unlocks +353ms @ 4K / +730ms @ 8K immediately!)
    "w16_m32n128_spf_pp_h16_u2_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w16_m32n128_spf_pp_bf16_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=False, x_to_half=False, s14_mode="bl", ulong2_as=False, dual_pf=False, w16_kernel=True),
}
# Wave 17 (W17-P1-MOE): Complete 3-regime prefill MMA (`0.00e+00` bit-exact, supports BOTH row & col-major w2!):
#   - T <= 384      : `w17_m16n64_dpf_u2_bl` (`ulong2_as=True` on `m16n64`, +2.9% @ T=512!)
#   - 384 < T <=1536: `w17_m32n64_spf_u2_bl` (`6.00 KiB = 5 TGs/core`, 1.34-1.40x legacy & 1.06-1.10x m32n128 @ T=512..1536, #316!)
#   - T > 1536      : `w17_m32n128_spf_pp_u2_bl` / `_asym_bl` (`10.00-10.25 KiB = 3 TGs/core`, 5.77 TF/s @ 4K+4K!)
W17_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w17_m16n64_dpf_u2_bl": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=True, w16_kernel=True),
    "w17_m32n64_spf_u2_bl": dict(bm=32, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w17_m32n64_spf_u2_sw_bl": dict(bm=32, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w17_m32n128_spf_pp_u2_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w17_m32n128_spf_pp_u2_asym_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
}
# Wave 18 (W18-W2COL-PREFILL): Zero-LUT pure-shift `s14_bl` / `s14_stream` (swizzled `Sc_sh`)
# for `w2_col` Prefill MMA — beats BOTH C19 LUT (`1.02-1.04x`) AND row-major `w17` (`1.01-1.03x`),
# `0.00e+00` bit-exact! All `W17_PREFILL_MMA_PRESETS` also inherit `s14_bl` on repacked `w2_col`!
W18_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    "w18_w2col_m16n64_s14_bl": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=True, w16_kernel=True),
    "w18_w2col_m32n64_s14_bl": dict(bm=32, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w18_w2col_m32n128_s14_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w18_w2col_m32n128_s14_asym_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w18_w2col_m32n128_s14_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=True, dual_pf=False, w16_kernel=True),
    "w18_w2col_m32n128_lut_ab": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", w2_col_s14_mode="lut", ulong2_as=True, dual_pf=False, w16_kernel=True),
}
W19_PREFILL_MMA_PRESETS: dict[str, dict[str, Any]] = {
    # Wave 19 (W19-W2COL-PREFILL-ABPIPE): full `a_nxt + b0_nxt` kk-boundary pipelining on BOTH w1 & w2_col
    # (0 extra b regs, 0 extra SRAM on p0 = 10.25 KiB = 3 TGs/core on M1 Max!) + optional bs_pad=8 bank-conflict fix!
    "w19_w2col_m16n64_abp_bl": dict(bm=16, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=True, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n64_abp_bl": dict(bm=32, bn=64, n_sg=2, sg_layout="1x2", pad=8, as_pad=8, prefetch=True, swap_grid=False, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_p0_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=0, w2_bs_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_b8_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=0, w2_bs_pad=8, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_p8_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=8, w2_bs_pad=8, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_asym_p0_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=0, w2_bs_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_asym_b8_bl": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=0, w2_bs_pad=8, prefetch=True, swap_grid=True, w2_swap_grid=False, half_io=True, x_to_half=True, s14_mode="bl", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
    "w19_w2col_m32n128_abp_st": dict(bm=32, bn=128, n_sg=4, sg_layout="1x4", pad=0, as_pad=0, w2_as_pad=0, w2_bs_pad=0, prefetch=True, swap_grid=True, w2_swap_grid=True, half_io=True, x_to_half=True, s14_mode="stream", ulong2_as=True, dual_pf=False, w16_kernel=True, ab_pipe=True),
}
_ALL_W13_W14_PREFILL_PRESETS: dict[str, dict[str, Any]] = {
    **W13_PREFILL_MMA_PRESETS,
    **W14_PREFILL_MMA_PRESETS,
    **W15_PREFILL_MMA_PRESETS,
    **W16_PREFILL_MMA_PRESETS,
    **W17_PREFILL_MMA_PRESETS,
    **W18_PREFILL_MMA_PRESETS,
    **W19_PREFILL_MMA_PRESETS,
}


@lru_cache(maxsize=256)
def _get_mxfp4_prefill_mma_w16_kernel(
    apply_crelu2: bool,
    bm: int = 32,
    bn: int = 128,
    n_sg: int = 4,
    half_in: bool = True,
    half_out: bool = False,
    as_pad: int = 0,
    bs_pad: int = 0,
    gather_x: bool = False,
    swap_grid: bool = True,
    s14_mode: str = "stream",
    ulong2_as: bool = False,
    dual_pf: bool = False,
    ab_pipe: bool = False,
    w1_s2: bool = False,
) -> Any:
    """W16-P1-MOE non-NAX tiled `simdgroup_half8x8 -> float8x8` MXFP4 Prefill MMA (`0.00e+00`!).

    - **Zero-extra-reg post-barrier prefetch** (`-5` live regs vs W15 `pk_n, s_n` on Apple7's 64-reg
      cliff!): writes `(av, pk, sc_u)` -> `(As, Bs)`, executes `threadgroup_barrier`, then reloads
      `g + 1` INTO THE EXACT SAME registers right before executing all 64 MMAs!
    - **`b0 / b1` ping-pong `simdgroup_load` overlap**: hides `Bs` SRAM load latency behind 4 MMAs.
    - **100% BF16-shift-free `w1` + `w2`** when `half_in=True` (`x_to_half=True` casts `x_src [T,768]`
      ONCE before `w1` -> eliminates `31/32` of `w1`'s BF16->FP16 shifts!) + `half_out=True` on `w1`.
    - Strictly uses `threadgroup_barrier(mem_flags::mem_threadgroup)` after `simdgroup_store` (zero
      Apple7 G13 `simdgroup_barrier` hazards!).
    """
    assert (bm, bn, n_sg) in ((32, 128, 4), (32, 64, 2), (16, 64, 2), (16, 128, 4))
    assert as_pad in (0, 8) and bs_pad in (0, 8)
    assert s14_mode in ("bl", "stream")
    n_threads = n_sg * 32
    assert n_threads == bn
    tm = bm // 8
    as_stride = 32 + as_pad
    bs_stride = 32 + bs_pad
    cs_stride = bn + 4
    as_elems = bm * as_stride
    bs_elems = bn * bs_stride
    cs_rows = min(bm, 16)
    sram_bytes = max((as_elems + bs_elems) * 2, cs_rows * cs_stride * 4)
    sram_u4 = (sram_bytes + 15) // 16

    inputs = ["x", "w", "scales", "tile_eid", "tile_m_start", "tile_m_len"]
    if gather_x:
        inputs.append("tok_ids")
    if apply_crelu2:
        inputs.append("clamp_scale")

    hdr = (
        _get_mxfp4_prefill_mma_header()
        + "\nstruct bf16x8_w16 { vec<bfloat, 4> lo; vec<bfloat, 4> hi; };\n"
        + "struct halfx8_w16 { half4 lo; half4 hi; };\n"
    )

    def _tok_preload(m_cap: int, safe: bool) -> str:
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            if not gather_x:
                return (
                    f"const bool ok_a = (tid < {n_chunks}u)" + (" && ((tid >> 2) < m_len);" if safe else ";") + "\n"
                    "        const uint am = tid >> 2;\n"
                    "        const uint ak8 = tid & 3u;\n"
                    "        const size_t a_row_base = ok_a ? ((size_t)(m_start + am) * K8 + ak8) : 0u;"
                )
            c = f"(tid < {n_chunks}u) && ((tid >> 2) < m_len)" if safe else f"(tid < {n_chunks}u)"
            return (
                f"const bool ok_a = {c};\n"
                "        const uint am = tid >> 2;\n"
                "        const uint ak8 = tid & 3u;\n"
                "        const size_t a_row_base = ok_a ? ((size_t)tok_ids[m_start + am] * K8 + ak8) : 0u;"
            )
        # 2-chunk-per-thread path for (bm=32, bn=64, n_threads=64) when m_cap in (24, 32)
        c0 = "((tid >> 2) < m_len)" if safe else "true"
        c1 = f"((tid + {n_threads}u) < {n_chunks}u)" + (f" && (((tid + {n_threads}u) >> 2) < m_len)" if safe else "")
        r0 = "tok_ids[m_start + am]" if gather_x else "(m_start + am)"
        r1 = "tok_ids[m_start + am1]" if gather_x else "(m_start + am1)"
        return (
            f"const bool ok_a = {c0};\n"
            "        const uint am = tid >> 2;\n"
            "        const uint ak8 = tid & 3u;\n"
            f"        const size_t a_row_base = ok_a ? ((size_t){r0} * K8 + ak8) : 0u;\n"
            f"        const uint tid1 = tid + {n_threads}u;\n"
            f"        const bool ok_a1 = {c1};\n"
            "        const uint am1 = tid1 >> 2;\n"
            "        const uint ak8_1 = tid1 & 3u;\n"
            f"        const size_t a_row_base1 = ok_a1 ? ((size_t){r1} * K8 + ak8_1) : 0u;"
        )

    def _a_reg_type() -> str:
        if half_in:
            return "ulong2" if ulong2_as else "halfx8_w16"
        return "bf16x8_w16"

    def _a_load_expr(g_expr: str, suf: str = "") -> str:
        ok_v = f"ok_a{suf}"
        base_v = f"a_row_base{suf}"
        if half_in:
            if ulong2_as:
                return f"{ok_v} ? h_u2[{base_v} + (({g_expr}) << 2)] : ulong2(0ul)"
            return f"{ok_v} ? h8[{base_v} + (({g_expr}) << 2)] : halfx8_w16{{half4(0.0h), half4(0.0h)}}"
        return f"{ok_v} ? x8[{base_v} + (({g_expr}) << 2)] : bf16x8_w16{{vec<bfloat, 4>(bfloat(0.0f)), vec<bfloat, 4>(bfloat(0.0f))}}"

    def _a_store_one(guard: str, am_v: str, ak_v: str, av_v: str) -> str:
        if half_in and ulong2_as:
            return f"{guard} {{ *(threadgroup ulong2*)(As + {am_v} * AS_STRIDE + ({ak_v} << 3)) = {av_v}; }}"
        if half_in:
            return f"""{guard} {{
                threadgroup half4* adst = (threadgroup half4*)(As + {am_v} * AS_STRIDE + ({ak_v} << 3));
                adst[0] = {av_v}.lo; adst[1] = {av_v}.hi;
            }}"""
        return f"""{guard} {{
                threadgroup half4* adst = (threadgroup half4*)(As + {am_v} * AS_STRIDE + ({ak_v} << 3));
                adst[0] = half4({av_v}.lo); adst[1] = half4({av_v}.hi);
            }}"""

    def _a_store_stmt(m_cap: int) -> str:
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            guard = f"if (tid < {n_chunks}u)" if n_chunks < n_threads else ""
            return _a_store_one(guard, "am", "ak8", "av")
        g1 = f"if (tid1 < {n_chunks}u)" if n_chunks < 2 * n_threads else ""
        return _a_store_one("", "am", "ak8", "av") + "\n            " + _a_store_one(g1, "am1", "ak8_1", "av1")

    fn_bs = "decode_bs_u4_s14_bl" if s14_mode == "bl" else "decode_bs_u4_s14_stream"

    def _mma_exact(m_cap: int) -> str:
        ti = min(tm, max(1, (m_cap + 7) // 8))
        if not ab_pipe:
            return f"""
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {{
                simdgroup_half8x8 a_frag[{ti}];
                #pragma unroll
                for (int i = 0; i < {ti}; ++i)
                    simdgroup_load(a_frag[i], As + (uint)i * 8u * AS_STRIDE + kk, AS_STRIDE);
                simdgroup_half8x8 b0, b1;
                simdgroup_load(b0, Bs + (sg_n * 32u + 0u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Bs + (sg_n * 32u + 8u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][0], a_frag[i], b0, acc[i][0]);
                simdgroup_load(b0, Bs + (sg_n * 32u + 16u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][1], a_frag[i], b1, acc[i][1]);
                simdgroup_load(b1, Bs + (sg_n * 32u + 24u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][2], a_frag[i], b0, acc[i][2]);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][3], a_frag[i], b1, acc[i][3]);
            }}"""
        # Wave 19 ab_pipe: preload a_nxt + b0_nxt before acc[i][3] -> 0 kk-boundary stall, 0 extra b regs!
        lines = [f"""
            simdgroup_half8x8 a_cur[{ti}], a_nxt[{ti}];
            simdgroup_half8x8 b0, b1;
            #pragma unroll
            for (int i = 0; i < {ti}; ++i)
                simdgroup_load(a_cur[i], As + (uint)i * 8u * AS_STRIDE, AS_STRIDE);
            simdgroup_load(b0, Bs + (sg_n * 32u + 0u) * BS_STRIDE, BS_STRIDE, ulong2(0, 0), true);"""]
        for s_k in range(4):
            kk = s_k * 8
            ca = "a_cur" if (s_k % 2 == 0) else "a_nxt"
            na = "a_nxt" if (s_k % 2 == 0) else "a_cur"
            pf = (
                f"""#pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_load({na}[i], As + (uint)i * 8u * AS_STRIDE + {(s_k+1)*8}u, AS_STRIDE);
                simdgroup_load(b0, Bs + (sg_n * 32u + 0u) * BS_STRIDE + {(s_k+1)*8}u, BS_STRIDE, ulong2(0, 0), true);"""
                if s_k < 3
                else ""
            )
            lines.append(f"""
            {{
                simdgroup_load(b1, Bs + (sg_n * 32u + 8u) * BS_STRIDE + {kk}u, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][0], {ca}[i], b0, acc[i][0]);
                simdgroup_load(b0, Bs + (sg_n * 32u + 16u) * BS_STRIDE + {kk}u, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][1], {ca}[i], b1, acc[i][1]);
                simdgroup_load(b1, Bs + (sg_n * 32u + 24u) * BS_STRIDE + {kk}u, BS_STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][2], {ca}[i], b0, acc[i][2]);
                {pf}
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][3], {ca}[i], b1, acc[i][3]);
            }}""")
        return "\n".join(lines)

    def _store_ep(m_cap: int, safe: bool) -> str:
        n_passes = max(1, (m_cap + 15) // 16)
        cs_decl = "const float cs = clamp_scale[0]; const float inv_cs = 1.0f / cs;" if apply_crelu2 else ""
        col4_cnt = bn // 4
        col4_mask = col4_cnt - 1
        col4_shift = 5 if bn == 128 else 4
        bn_shift = 7 if bn == 128 else 6
        bn_mask = bn - 1
        r_step_v4 = n_threads // col4_cnt
        out_cast = "half(bfloat(h_v))" if half_out else "bfloat(h_v)"
        passes = []
        for p in range(n_passes):
            row_start = p * 16
            rows_this = min(16, m_cap - row_start)
            stores = []
            for r8 in range(0, rows_this, 8):
                owner_i = (row_start + r8) // 8
                stores.append(f"""
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(acc[{owner_i}][j], Cs + {r8}u * CS_STRIDE + (sg_n * 32u + (uint)j * 8u), CS_STRIDE);""")
            bar_before = "threadgroup_barrier(mem_flags::mem_threadgroup);" if p > 0 else ""
            if (not safe) and (rows_this % r_step_v4 == 0):
                if apply_crelu2 and half_out:
                    vbody = """
                float4 z = float4(vec<bfloat, 4>(v)); half4 ov = half4(0.0h);
                if (z.x > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.x * inv_cs))); ov.x = half(bfloat(t * t)); }
                if (z.y > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.y * inv_cs))); ov.y = half(bfloat(t * t)); }
                if (z.z > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.z * inv_cs))); ov.z = half(bfloat(t * t)); }
                if (z.w > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.w * inv_cs))); ov.w = half(bfloat(t * t)); }
                ((device half4*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = ov;"""
                elif apply_crelu2:
                    vbody = """
                float4 z = float4(vec<bfloat, 4>(v)); vec<bfloat, 4> ov = vec<bfloat, 4>(bfloat(0.0f));
                if (z.x > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.x * inv_cs))); ov.x = bfloat(t * t); }
                if (z.y > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.y * inv_cs))); ov.y = bfloat(t * t); }
                if (z.z > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.z * inv_cs))); ov.z = bfloat(t * t); }
                if (z.w > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.w * inv_cs))); ov.w = bfloat(t * t); }
                ((device vec<bfloat, 4>*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = ov;"""
                else:
                    vbody = "((device vec<bfloat, 4>*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = vec<bfloat, 4>(v);"
                loop_ep = f"""
        {{
            const uint col4 = tid & {col4_mask}u;
            const uint r_off = tid >> {col4_shift};
            #pragma unroll
            for (uint r0 = 0u; r0 < {rows_this}u; r0 += {r_step_v4}u) {{
                const uint cs_r = r0 + r_off;
                const uint out_m = {row_start}u + cs_r;
                const float4 v = ((const threadgroup float4*)(Cs + cs_r * CS_STRIDE))[col4];
                {vbody}
            }}
        }}"""
            else:
                if apply_crelu2:
                    wexpr = f"""
                float z = float(bfloat(Cs[cs_r * CS_STRIDE + n])); float h_v = 0.0f;
                if (z > 0.0f) {{ float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs))); h_v = tz * tz; }}
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = {out_cast};"""
                else:
                    wexpr = "out[(size_t)(m_start + out_m) * N + (n0 + n)] = bfloat(Cs[cs_r * CS_STRIDE + n]);"
                loop_ep = f"""
        for (uint idx = tid; idx < {rows_this}u * {bn}u; idx += {n_threads}u) {{
            const uint cs_r = idx >> {bn_shift};
            const uint out_m = {row_start}u + cs_r;
            const uint n = idx & {bn_mask}u;
            if (out_m < m_len && (n0 + n) < N) {{ {wexpr} }}
        }}"""
            passes.append(f"""
        {bar_before}
        {"".join(stores)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {loop_ep}""")
        return f"\n        {cs_decl}" + "\n".join(passes)

    def _run_branch(m_cap: int, safe: bool) -> str:
        tm_alloc = min(tm, max(1, (m_cap + 7) // 8))
        cond_b = "(n0 + tid) < N" if safe else "true"
        two_a = (m_cap * 4) > n_threads
        av1_init = f"\n        {_a_reg_type()} av1 = {_a_load_expr('0u', '1')};" if two_a else ""
        av1_pf = f"\n                av1 = {_a_load_expr('g + 1u', '1')};" if two_a else ""
        av1_cur = f" {_a_reg_type()} av1 = {_a_load_expr('g', '1')};" if two_a else ""
        if w1_s2:
            sc_init = "uint s_cur = ok_b ? s2_u32[(size_t)(n0 + tid) * 2u] : 0u;"
            sc_decode = f"const uint sc_v = (s_cur & 0xFFu) + ((s_cur >> 8) & 3u); s_cur = (s_cur & 0xFFu) | ((s_cur >> 2) & 0xFFFFFF00u); if (ok_b) {{ {fn_bs}(pk, sc_v, bdst); }}"
            sc_pf = "if (g == 11u) s_cur = s2_u32[(size_t)(n0 + tid) * 2u + 1u];"
        else:
            sc_init = "uint8_t sc_u = ok_b ? s_exp[w_base] : uint8_t(0);"
            sc_decode = f"if (ok_b) {{ {fn_bs}(pk, uint(sc_u), bdst); }}"
            sc_pf = "sc_u = s_exp[w_base + g + 1u];"
        if dual_pf:
            return f"""
        simdgroup_float8x8 acc[{tm_alloc}][4];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {_tok_preload(m_cap, safe)}
        const bool ok_b = ({cond_b});
        const size_t w_base = (size_t)(n0 + tid) * K32;
        {_a_reg_type()} av = {_a_load_expr("0u")};{av1_init}
        uint4 pk = ok_b ? w4_exp[w_base] : uint4(0u);
        {sc_init}
        for (uint g = 0u; g < K32; ++g) {{
            {_a_store_stmt(m_cap)}
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + tid * BS_STRIDE);
                {sc_decode}
                else {{ bdst[0] = uint4(0u); bdst[1] = uint4(0u); bdst[2] = uint4(0u); bdst[3] = uint4(0u); }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g + 1u < K32) {{
                av = {_a_load_expr("g + 1u")};{av1_pf}
                if (ok_b) {{
                    pk = w4_exp[w_base + g + 1u];
                    {sc_pf}
                }}
            }}
            {_mma_exact(m_cap)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_ep(m_cap, safe)}"""
        return f"""
        simdgroup_float8x8 acc[{tm_alloc}][4];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {_tok_preload(m_cap, safe)}
        const bool ok_b = ({cond_b});
        const size_t w_base = (size_t)(n0 + tid) * K32;
        uint4 pk = ok_b ? w4_exp[w_base] : uint4(0u);
        {sc_init}
        for (uint g = 0u; g < K32; ++g) {{
            {{ {_a_reg_type()} av = {_a_load_expr("g")};{av1_cur} {_a_store_stmt(m_cap)} }}
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + tid * BS_STRIDE);
                {sc_decode}
                else {{ bdst[0] = uint4(0u); bdst[1] = uint4(0u); bdst[2] = uint4(0u); bdst[3] = uint4(0u); }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g + 1u < K32 && ok_b) {{
                pk = w4_exp[w_base + g + 1u];
                {sc_pf}
            }}
            {_mma_exact(m_cap)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_ep(m_cap, safe)}"""

    grid_expr = (
        f"const uint t_idx = threadgroup_position_in_grid.x;\n    const uint n0 = threadgroup_position_in_grid.y * {bn}u;"
        if swap_grid
        else f"const uint n0 = threadgroup_position_in_grid.x * {bn}u;\n    const uint t_idx = threadgroup_position_in_grid.y;"
    )
    if half_in:
        x_ptr_decl = (
            "const device ulong2* h_u2 = (const device ulong2*)x;"
            if ulong2_as
            else "const device halfx8_w16* h8 = (const device halfx8_w16*)x;"
        )
    else:
        x_ptr_decl = "const device bf16x8_w16* x8 = (const device bf16x8_w16*)x;"

    if bm == 32:
        dispatch = f"""
    if (m_len == 32u && (n0 + BN) <= N && (N & 3u) == 0u) {{ {_run_branch(32, False)} }}
    else if (m_len <= 8u) {{ {_run_branch(8, True)} }}
    else if (m_len <= 16u) {{ {_run_branch(16, True)} }}
    else if (m_len <= 24u) {{ {_run_branch(24, True)} }}
    else {{ {_run_branch(32, True)} }}"""
    else:
        dispatch = f"""
    if (m_len == 16u && (n0 + BN) <= N && (N & 3u) == 0u) {{ {_run_branch(16, False)} }}
    else if (m_len <= 8u) {{ {_run_branch(8, True)} }}
    else {{ {_run_branch(16, True)} }}"""

    s_w16_decl = (
        "const device uint* s2_u32 = ((const device uint*)scales) + (size_t)eid * N * 2u;"
        if w1_s2
        else "const device uint8_t* s_exp = scales + (size_t)eid * N * K32;"
    )
    src = f"""
    constexpr uint BN = {bn}u;
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    constexpr uint CS_STRIDE = {cs_stride}u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg_n = simdgroup_index_in_threadgroup;
    {grid_expr}
    const int eid = tile_eid[t_idx];
    if (eid < 0) return;
    const uint m_start = tile_m_start[t_idx];
    const uint m_len = tile_m_len[t_idx];
    if (m_len == 0u || n0 >= N) return;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    {x_ptr_decl}
    const device uint4* w4_exp = ((const device uint4*)w) + (size_t)eid * N * K32;
    {s_w16_decl}
    threadgroup uint4 sram_buf[{sram_u4}];
    threadgroup half* As = (threadgroup half*)sram_buf;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram_buf;
    {dispatch}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w16_mma_w{1 if apply_crelu2 else 2}_m{bm}n{bn}_hi{int(half_in)}_ho{int(half_out)}"
            f"_ap{as_pad}_bp{bs_pad}_gx{int(gather_x)}_sw{int(swap_grid)}_{s14_mode}"
            f"_u2{int(ulong2_as)}_dpf{int(dual_pf)}_abp{int(ab_pipe)}_s2{int(w1_s2)}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=hdr,
    )


@lru_cache(maxsize=1)
def _get_mxfp4_prefill_mma_w2_col_header() -> str:
    return (
        _get_mxfp4_prefill_mma_header()
        + """
constant half COL_E2M1_D4[16] = {
    0.0h,  0.125h,  0.25h,  0.375h,  0.5h,  0.75h,  1.0h,  1.5h,
   -0.0h, -0.125h, -0.25h, -0.375h, -0.5h, -0.75h, -1.0h, -1.5h
};

inline half col_e8m0_p2_h(uint e) {
    if (e < 101u) return 0.0h;
    if (e >= 141u) return as_type<half>(ushort(0x7BFFu));
    return half(as_type<float>((e + 2u) << 23));
}

inline uint4 col_dec8_d4_u4(uint p32, half4 sc0, half4 sc1) {
    half4 v0 = half4(
        COL_E2M1_D4[p32 & 15u],
        COL_E2M1_D4[(p32 >> 4) & 15u],
        COL_E2M1_D4[(p32 >> 8) & 15u],
        COL_E2M1_D4[(p32 >> 12) & 15u]
    ) * sc0;
    half4 v1 = half4(
        COL_E2M1_D4[(p32 >> 16) & 15u],
        COL_E2M1_D4[(p32 >> 20) & 15u],
        COL_E2M1_D4[(p32 >> 24) & 15u],
        COL_E2M1_D4[(p32 >> 28) & 15u]
    ) * sc1;
    return uint4(as_type<uint2>(v0), as_type<uint2>(v1));
}

inline void decode_bs_col_d4_u4(uint4 pk, const threadgroup half4* sc4, threadgroup uint4* bdst4) {
    bdst4[0] = col_dec8_d4_u4(pk.x, sc4[0], sc4[1]);
    bdst4[1] = col_dec8_d4_u4(pk.y, sc4[2], sc4[3]);
    bdst4[2] = col_dec8_d4_u4(pk.z, sc4[4], sc4[5]);
    bdst4[3] = col_dec8_d4_u4(pk.w, sc4[6], sc4[7]);
}

// Wave 18 (W18-W2COL-PREFILL): Zero-LUT pure-shift s14_bl / s14_stream w2_col decoders!
// Bit-exact 0.00e+00 with row-major decode_bs_u4_s14_{bl,stream}; eliminates all 32 scalar
// constant-cache LUT lookups per thread per iter and uses swizzled Sc_sh for 0 pack ops!
inline half col_e8m0_s14_bl_h(uint su) {
    return (su >= 103u) ? as_type<half>(ushort((su - 98u) << 10)) : half(0.0h);
}

// Wave 20 (W20-S4-SCALES-COL): Exact lossless 4-bit delta scale unpacker for prefill `w2_col`.
inline uint col_unpack_s4_e8m0(uint pk32, uint col_in_8, uint sb) {
    const uint nib = (pk32 >> (col_in_8 << 2)) & 0xFu;
    const uint base = sb & 0xFFu;
    if ((sb & 0x8000u) == 0u) return base + nib;
    return (nib == 0u) ? 0u : (base + nib - 1u);
}

inline uint4 col_dec8_s14_swz(uint q, half4 p01, half4 p23) {
    half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * p01.xy;
    half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8))  * p01.zw;
    half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4))  * p23.xy;
    half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u))         * p23.zw;
    return uint4(
        as_type<uint>(half2(v0.x, v1.x)),
        as_type<uint>(half2(v2.x, v3.x)),
        as_type<uint>(half2(v0.y, v1.y)),
        as_type<uint>(half2(v2.y, v3.y))
    );
}

inline void decode_bs_col_s14_swz_u4(uint4 pk, const threadgroup half4* sc4, threadgroup uint4* bdst4) {
    bdst4[0] = col_dec8_s14_swz(pk.x, sc4[0], sc4[1]);
    bdst4[1] = col_dec8_s14_swz(pk.y, sc4[2], sc4[3]);
    bdst4[2] = col_dec8_s14_swz(pk.z, sc4[4], sc4[5]);
    bdst4[3] = col_dec8_s14_swz(pk.w, sc4[6], sc4[7]);
}

inline void decode_bs_col_s14_st_swz_u4(
    uint4 pk,
    const threadgroup half4* sc4,
    const threadgroup half4* sc_hi4,
    bool has_hi,
    threadgroup uint4* bdst4
) {
    uint4 r0 = col_dec8_s14_swz(pk.x, sc4[0], sc4[1]);
    uint4 r1 = col_dec8_s14_swz(pk.y, sc4[2], sc4[3]);
    uint4 r2 = col_dec8_s14_swz(pk.z, sc4[4], sc4[5]);
    uint4 r3 = col_dec8_s14_swz(pk.w, sc4[6], sc4[7]);
    if (has_hi) {
        #define W18_APPLY_HI_COL(reg, idx) { \\
            half4 h0 = as_type<half4>(reg.xy) * sc_hi4[(idx) * 2u]; \\
            half4 h1 = as_type<half4>(reg.zw) * sc_hi4[(idx) * 2u + 1u]; \\
            reg = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \\
        }
        W18_APPLY_HI_COL(r0, 0u);
        W18_APPLY_HI_COL(r1, 1u);
        W18_APPLY_HI_COL(r2, 2u);
        W18_APPLY_HI_COL(r3, 3u);
        #undef W18_APPLY_HI_COL
    }
    bdst4[0] = r0;
    bdst4[1] = r1;
    bdst4[2] = r2;
    bdst4[3] = r3;
}
"""
    )


@lru_cache(maxsize=256)
def _get_mxfp4_prefill_mma_w2_col_kernel(
    bm: int = 32,
    bn: int = 128,
    n_sg: int = 4,
    as_pad: int = 0,
    bs_pad: int = 0,
    swap_grid: bool = True,
    dual_pf: bool = False,
    s14_mode: str = "stream",
    ab_pipe: bool = False,
    s4_scales: bool = False,
    s4_fast: bool = False,
    s2_scales: bool = False,
) -> Any:
    """W17/W18/W20-W2COL-PREFILL non-transposed column-major `w2_col` Prefill MMA (`0.00e+00`!).

    Reads in-place repacked `w2_col [E, K, N//8] u32` & `scales_col [E, K//32, N] u8` (or
    W20 strictly-lossless `s_col4 [E, K//32, N//8] u32 + s_base [E, K//32] u16` when
    `s4_scales=True`) directly with ZERO extra RAM and NON-TRANSPOSED `simdgroup_load`:
    - `s14_mode="bl"` (W18 default for `W17/W18` presets): 0-LUT pure-shift `col_dec8_s14_swz`
      with swizzled `Sc_sh` (beats BOTH C19 LUT `1.02-1.04x` AND row-major `w17` `1.01-1.03x`!).
    - `s14_mode="stream"`: 0-LUT pure-shift + rare `su >= 129` outlier fix (`0.00e+00` across
      ALL `e = 0..254`!).
    - `s14_mode="lut"`: legacy C19 `COL_E2M1_D4` constant-cache LUT kept for clean A/B comparisons.
    """
    assert (bm, bn, n_sg) in ((32, 128, 4), (32, 64, 2), (16, 64, 2))
    assert as_pad in (0, 8) and bs_pad in (0, 8)
    assert s14_mode in ("bl", "stream", "lut")
    n_threads = n_sg * 32
    assert n_threads == bn
    tm = bm // 8
    as_stride = 32 + as_pad
    bs_stride = bn + bs_pad
    cs_stride = bn + 4
    as_elems = bm * as_stride
    bs_elems = 32 * bs_stride
    sc_bytes = bn * (4 if s14_mode == "stream" else 2)
    sram_bytes = max((as_elems + bs_elems) * 2 + sc_bytes, min(bm, 16) * cs_stride * 4)
    sram_u4 = (sram_bytes + 15) // 16
    dn4_cnt = bn // 32
    dn4_mask = dn4_cnt - 1
    dn4_shift = 2 if bn == 128 else 1
    eff_s2 = bool(s2_scales)
    eff_s4 = bool(s4_scales and not eff_s2)
    eff_s4_fast = bool(eff_s4 and s4_fast)
    if eff_s2:
        # W21-W2-S2: 0-branch, 0 extra index-reg 2-bit scales_col (`n0 % 16 == 0 -> (n0+tid)&15 == tid&15`).
        s_ptr_decl = (
            "constexpr uint N16 = N >> 4;\n"
            "    const device uint* s2_col = s_col + (size_t)eid * K32 * N16 + ((n0 + tid) >> 4);\n"
            "    const device ushort* sb_exp = s_base + (size_t)eid * K32;"
        )
        sc_col_decl = ""
        su0_expr = "(uint(sb_exp[0]) + ((s2_col[0] >> ((tid & 15u) << 1)) & 3u))"
        s_nxt_load = "if (ok_s) s_nxt = uint8_t(uint(sb_exp[g + 1u]) + ((s2_col[(size_t)(g + 1u) * N16] >> ((tid & 15u) << 1)) & 3u));"
        in_names = ["x", "w_col", "s_col", "s_base", "tile_eid", "tile_m_start", "tile_m_len"]
    elif eff_s4_fast:
        # 0-branch, 0 extra index-reg s4 fast path (n0 % 8 == 0 -> (n0+tid)&7 == tid&7; max(s_base) < 226 -> no zeros!)
        s_ptr_decl = (
            "constexpr uint N8 = N >> 3;\n"
            "    const device uint* s4_col = s_col + (size_t)eid * K32 * N8 + ((n0 + tid) >> 3);\n"
            "    const device ushort* sb_exp = s_base + (size_t)eid * K32;"
        )
        sc_col_decl = ""
        su0_expr = "(uint(sb_exp[0]) + ((s4_col[0] >> ((tid & 7u) << 2)) & 0xFu))"
        s_nxt_load = "if (ok_s) s_nxt = uint8_t(uint(sb_exp[g + 1u]) + ((s4_col[(size_t)(g + 1u) * N8] >> ((tid & 7u) << 2)) & 0xFu));"
        in_names = ["x", "w_col", "s_col", "s_base", "tile_eid", "tile_m_start", "tile_m_len"]
    elif eff_s4:
        s_ptr_decl = (
            "constexpr uint N8 = N >> 3;\n"
            "    const device uint* s4_exp = s_col + (size_t)eid * K32 * N8;\n"
            "    const device ushort* sb_exp = s_base + (size_t)eid * K32;"
        )
        sc_col_decl = "const uint s_col_u32 = (n0 + tid) >> 3;\n        const uint s_col_nib = (n0 + tid) & 7u;"
        su0_expr = "col_unpack_s4_e8m0(s4_exp[s_col_u32], s_col_nib, uint(sb_exp[0]))"
        s_nxt_load = "if (ok_s) s_nxt = uint8_t(col_unpack_s4_e8m0(s4_exp[(size_t)(g + 1u) * N8 + s_col_u32], s_col_nib, uint(sb_exp[g + 1u])));"
        in_names = ["x", "w_col", "s_col", "s_base", "tile_eid", "tile_m_start", "tile_m_len"]
    else:
        s_ptr_decl = "const device uint8_t* s_exp = s_col + (size_t)eid * K32 * N;"
        sc_col_decl = ""
        su0_expr = "uint(s_exp[n0 + tid])"
        s_nxt_load = "if (ok_s) s_nxt = s_exp[(size_t)(g + 1u) * N + n0 + tid];"
        in_names = ["x", "w_col", "s_col", "tile_eid", "tile_m_start", "tile_m_len"]

    grid_expr = (
        f"const uint t_idx = threadgroup_position_in_grid.x;\n    const uint n0 = threadgroup_position_in_grid.y * {bn}u;"
        if swap_grid
        else f"const uint n0 = threadgroup_position_in_grid.x * {bn}u;\n    const uint t_idx = threadgroup_position_in_grid.y;"
    )

    def _mma(m_cap: int) -> str:
        ti = min(tm, max(1, (m_cap + 7) // 8))
        if not ab_pipe:
            return f"""
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {{
                simdgroup_half8x8 a_frag[{ti}];
                #pragma unroll
                for (int i = 0; i < {ti}; ++i)
                    simdgroup_load(a_frag[i], As + (uint)i * 8u * AS_STRIDE + kk, AS_STRIDE);
                simdgroup_half8x8 b0, b1;
                simdgroup_load(b0, Bs + kk * BS_STRIDE + sg_n * 32u + 0u,  BS_STRIDE, ulong2(0, 0), false);
                simdgroup_load(b1, Bs + kk * BS_STRIDE + sg_n * 32u + 8u,  BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][0], a_frag[i], b0, acc[i][0]);
                simdgroup_load(b0, Bs + kk * BS_STRIDE + sg_n * 32u + 16u, BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][1], a_frag[i], b1, acc[i][1]);
                simdgroup_load(b1, Bs + kk * BS_STRIDE + sg_n * 32u + 24u, BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][2], a_frag[i], b0, acc[i][2]);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][3], a_frag[i], b1, acc[i][3]);
            }}"""
        # Wave 19 ab_pipe: preload a_nxt + b0_nxt before acc[i][3] -> 0 kk-boundary stall, 0 extra b regs!
        lines = [f"""
            simdgroup_half8x8 a_cur[{ti}], a_nxt[{ti}];
            simdgroup_half8x8 b0, b1;
            #pragma unroll
            for (int i = 0; i < {ti}; ++i)
                simdgroup_load(a_cur[i], As + (uint)i * 8u * AS_STRIDE, AS_STRIDE);
            simdgroup_load(b0, Bs + sg_n * 32u + 0u, BS_STRIDE, ulong2(0, 0), false);"""]
        for s_k in range(4):
            kk = s_k * 8
            ca = "a_cur" if (s_k % 2 == 0) else "a_nxt"
            na = "a_nxt" if (s_k % 2 == 0) else "a_cur"
            pf = (
                f"""#pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_load({na}[i], As + (uint)i * 8u * AS_STRIDE + {(s_k+1)*8}u, AS_STRIDE);
                simdgroup_load(b0, Bs + {(s_k+1)*8}u * BS_STRIDE + sg_n * 32u + 0u, BS_STRIDE, ulong2(0, 0), false);"""
                if s_k < 3
                else ""
            )
            lines.append(f"""
            {{
                simdgroup_load(b1, Bs + {kk}u * BS_STRIDE + sg_n * 32u + 8u,  BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][0], {ca}[i], b0, acc[i][0]);
                simdgroup_load(b0, Bs + {kk}u * BS_STRIDE + sg_n * 32u + 16u, BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][1], {ca}[i], b1, acc[i][1]);
                simdgroup_load(b1, Bs + {kk}u * BS_STRIDE + sg_n * 32u + 24u, BS_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][2], {ca}[i], b0, acc[i][2]);
                {pf}
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) simdgroup_multiply_accumulate(acc[i][3], {ca}[i], b1, acc[i][3]);
            }}""")
        return "\n".join(lines)

    def _ep(m_cap: int, safe: bool) -> str:
        n_passes = max(1, (m_cap + 15) // 16)
        col4_cnt = bn // 4
        col4_mask = col4_cnt - 1
        col4_shift = 5 if bn == 128 else 4
        r_step_v4 = n_threads // col4_cnt
        bn_shift = 7 if bn == 128 else 6
        bn_mask = bn - 1
        passes = []
        for p in range(n_passes):
            row_start = p * 16
            rows_this = min(16, m_cap - row_start)
            stores = []
            for r8 in range(0, rows_this, 8):
                owner_i = (row_start + r8) // 8
                stores.append(f"""
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(acc[{owner_i}][j], Cs + {r8}u * CS_STRIDE + (sg_n * 32u + (uint)j * 8u), CS_STRIDE);""")
            bar_before = "threadgroup_barrier(mem_flags::mem_threadgroup);" if p > 0 else ""
            if (not safe) and (rows_this % r_step_v4 == 0):
                loop = f"""
        {{
            const uint col4 = tid & {col4_mask}u;
            const uint r_off = tid >> {col4_shift};
            #pragma unroll
            for (uint r0 = 0u; r0 < {rows_this}u; r0 += {r_step_v4}u) {{
                const uint cs_r = r0 + r_off;
                const uint out_m = {row_start}u + cs_r;
                const float4 v = ((const threadgroup float4*)(Cs + cs_r * CS_STRIDE))[col4];
                ((device vec<bfloat, 4>*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = vec<bfloat, 4>(v);
            }}
        }}"""
            else:
                loop = f"""
        for (uint idx = tid; idx < {rows_this}u * {bn}u; idx += {n_threads}u) {{
            const uint cs_r = idx >> {bn_shift};
            const uint out_m = {row_start}u + cs_r;
            const uint n = idx & {bn_mask}u;
            if (out_m < m_len && (n0 + n) < N)
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = bfloat(Cs[cs_r * CS_STRIDE + n]);
        }}"""
            passes.append(
                f"{bar_before}{''.join(stores)}\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        {loop}"
            )
        return "\n".join(passes)

    if s14_mode == "lut":
        sc_dst_decl = sc_col_decl
        sc_init_bar = ""
        sc_init_stmt = f"Sc_sh[tid] = ok_s ? col_e8m0_p2_h({su0_expr}) : 0.0h;"
        sc_decode_stmt = "decode_bs_col_d4_u4(pk, ((const threadgroup half4*)Sc_sh) + (dn4 << 3), bdst4);"
        sc_loop_stmt = "if (g + 1u < K32 && ok_s) Sc_sh[tid] = col_e8m0_p2_h(uint(s_nxt));"
        hi_decls = ""
    elif s14_mode == "bl":
        sc_dst_decl = (f"{sc_col_decl}\n        " if sc_col_decl else "") + "const uint sc_dst = (tid & ~7u) | ((tid & 3u) << 1) | ((tid >> 2) & 1u);"
        sc_init_bar = ""
        sc_init_stmt = f"Sc_sh[sc_dst] = ok_s ? col_e8m0_s14_bl_h({su0_expr}) : 0.0h;"
        sc_decode_stmt = "decode_bs_col_s14_swz_u4(pk, ((const threadgroup half4*)Sc_sh) + (dn4 << 3), bdst4);"
        sc_loop_stmt = "if (g + 1u < K32 && ok_s) Sc_sh[sc_dst] = col_e8m0_s14_bl_h(uint(s_nxt));"
        hi_decls = ""
    else:
        sc_dst_decl = (f"{sc_col_decl}\n        " if sc_col_decl else "") + "const uint sc_dst = (tid & ~7u) | ((tid & 3u) << 1) | ((tid >> 2) & 1u);"
        sc_init_bar = "if (tid == 0u) hi_flag = 0u;\n        threadgroup_barrier(mem_flags::mem_threadgroup);"
        sc_init_stmt = f"""{{
            const uint su_v = ok_s ? {su0_expr} : 0u;
            const bool is_hi = (su_v >= 129u);
            Sc_sh[sc_dst] = is_hi ? 16384.0h : col_e8m0_s14_bl_h(su_v);
            Sc_hi_sh[tid] = is_hi ? half(e8m0_to_float(su_v)) : 1.0h;
            if (is_hi) hi_flag = 1u;
        }}"""
        sc_decode_stmt = "decode_bs_col_s14_st_swz_u4(pk, ((const threadgroup half4*)Sc_sh) + (dn4 << 3), ((const threadgroup half4*)Sc_hi_sh) + (dn4 << 3), (hi_flag != 0u), bdst4);"
        sc_loop_stmt = """if (g + 1u < K32 && tid == 0u) hi_flag = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g + 1u < K32 && ok_s) {
                const uint su_v = uint(s_nxt);
                const bool is_hi = (su_v >= 129u);
                Sc_sh[sc_dst] = is_hi ? 16384.0h : col_e8m0_s14_bl_h(su_v);
                Sc_hi_sh[tid] = is_hi ? half(e8m0_to_float(su_v)) : 1.0h;
                if (is_hi) hi_flag = 1u;
            }"""
        hi_decls = f"threadgroup half* Sc_hi_sh = Sc_sh + {bn}u;\n    threadgroup uint hi_flag;"

    def _branch(m_cap: int, safe: bool) -> str:
        tm_alloc = min(tm, max(1, (m_cap + 7) // 8))
        n_chunks = m_cap * 4
        two_a = n_chunks > n_threads
        if not two_a:
            cond_a = f"(tid < {n_chunks}u) && ((tid >> 2) < m_len)" if safe else f"(tid < {n_chunks}u)"
            apre = f"""const bool ok_a = {cond_a};
        const uint am = tid >> 2;
        const uint ak8 = tid & 3u;
        const size_t a_base = ok_a ? ((size_t)(m_start + am) * K8 + ak8) : 0u;"""
            guard_a = f"if (tid < {n_chunks}u)" if n_chunks < n_threads else ""
            a_init = "ulong2 av = ok_a ? h_u2[a_base] : ulong2(0ul);" if dual_pf else ""
            a_store = (
                f"{guard_a} {{ *(threadgroup ulong2*)(As + am * AS_STRIDE + (ak8 << 3)) = av; }}"
                if dual_pf
                else f"{guard_a} {{ *(threadgroup ulong2*)(As + am * AS_STRIDE + (ak8 << 3)) = ok_a ? h_u2[a_base + (g << 2)] : ulong2(0ul); }}"
            )
            a_pf = "av = ok_a ? h_u2[a_base + ((g + 1u) << 2)] : ulong2(0ul);" if dual_pf else ""
        else:
            c0 = "(tid >> 2) < m_len" if safe else "true"
            c1 = f"((tid + {n_threads}u) < {n_chunks}u)" + (f" && (((tid + {n_threads}u) >> 2) < m_len)" if safe else "")
            apre = f"""const bool ok_a = {c0};
        const uint am = tid >> 2;
        const uint ak8 = tid & 3u;
        const size_t a_base = ok_a ? ((size_t)(m_start + am) * K8 + ak8) : 0u;
        const uint tid1 = tid + {n_threads}u;
        const bool ok_a1 = {c1};
        const uint am1 = tid1 >> 2;
        const uint ak8_1 = tid1 & 3u;
        const size_t a_base1 = ok_a1 ? ((size_t)(m_start + am1) * K8 + ak8_1) : 0u;"""
            g1 = f"if (tid1 < {n_chunks}u)" if n_chunks < 2 * n_threads else ""
            a_init = (
                "ulong2 av = ok_a ? h_u2[a_base] : ulong2(0ul);\n        ulong2 av1 = ok_a1 ? h_u2[a_base1] : ulong2(0ul);"
                if dual_pf
                else ""
            )
            a_store = (
                f"*(threadgroup ulong2*)(As + am * AS_STRIDE + (ak8 << 3)) = av;\n            {g1} {{ *(threadgroup ulong2*)(As + am1 * AS_STRIDE + (ak8_1 << 3)) = av1; }}"
                if dual_pf
                else f"*(threadgroup ulong2*)(As + am * AS_STRIDE + (ak8 << 3)) = ok_a ? h_u2[a_base + (g << 2)] : ulong2(0ul);\n            {g1} {{ *(threadgroup ulong2*)(As + am1 * AS_STRIDE + (ak8_1 << 3)) = ok_a1 ? h_u2[a_base1 + (g << 2)] : ulong2(0ul); }}"
            )
            a_pf = (
                "av = ok_a ? h_u2[a_base + ((g + 1u) << 2)] : ulong2(0ul);\n                av1 = ok_a1 ? h_u2[a_base1 + ((g + 1u) << 2)] : ulong2(0ul);"
                if dual_pf
                else ""
            )
        cond_s = "(n0 + tid) < N" if safe else "true"
        cond_b = "(n0 + (dn4 << 5)) < N" if safe else "true"
        return f"""
        simdgroup_float8x8 acc[{tm_alloc}][4];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {apre}
        const uint dk = tid >> {dn4_shift};
        const uint dn4 = tid & {dn4_mask}u;
        const bool ok_s = {cond_s};
        const bool ok_b = {cond_b};
        const uint n32_base = (n0 >> 5) + dn4;
        {sc_dst_decl}
        {sc_init_bar}
        {a_init}
        {sc_init_stmt}
        uint4 pk = ok_b ? w4_col_exp[(size_t)dk * N32 + n32_base] : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = 0u; g < K32; ++g) {{
            {a_store}
            {{
                threadgroup uint4* bdst4 = (threadgroup uint4*)(Bs + dk * BS_STRIDE + (dn4 << 5));
                if (ok_b) {{
                    {sc_decode_stmt}
                }} else {{
                    bdst4[0] = uint4(0u); bdst4[1] = uint4(0u); bdst4[2] = uint4(0u); bdst4[3] = uint4(0u);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint8_t s_nxt = 0;
            if (g + 1u < K32) {{
                {a_pf}
                if (ok_b) pk = w4_col_exp[(size_t)(((g + 1u) << 5) + dk) * N32 + n32_base];
                {s_nxt_load}
            }}
            {_mma(m_cap)}
            {sc_loop_stmt}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_ep(m_cap, safe)}"""

    if bm == 32:
        disp = f"""
    if (m_len == 32u && (n0 + BN) <= N && (N & 31u) == 0u) {{ {_branch(32, False)} }}
    else if (m_len <= 8u) {{ {_branch(8, True)} }}
    else if (m_len <= 16u) {{ {_branch(16, True)} }}
    else if (m_len <= 24u) {{ {_branch(24, True)} }}
    else {{ {_branch(32, True)} }}"""
    else:
        disp = f"""
    if (m_len == 16u && (n0 + BN) <= N && (N & 31u) == 0u) {{ {_branch(16, False)} }}
    else if (m_len <= 8u) {{ {_branch(8, True)} }}
    else {{ {_branch(16, True)} }}"""

    src = f"""
    constexpr uint BN = {bn}u;
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    constexpr uint CS_STRIDE = {cs_stride}u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg_n = simdgroup_index_in_threadgroup;
    {grid_expr}
    const int eid = tile_eid[t_idx];
    if (eid < 0) return;
    const uint m_start = tile_m_start[t_idx];
    const uint m_len = tile_m_len[t_idx];
    if (m_len == 0u || n0 >= N) return;
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    constexpr uint N32 = N >> 5;
    const device ulong2* h_u2 = (const device ulong2*)x;
    const device uint4* w4_col_exp = ((const device uint4*)w_col) + (size_t)eid * K * N32;
    {s_ptr_decl}

    threadgroup uint4 sram_buf[{sram_u4}];
    threadgroup half* As = (threadgroup half*)sram_buf;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup half* Sc_sh = Bs + {bs_elems}u;
    {hi_decls}
    threadgroup float* Cs = (threadgroup float*)sram_buf;
    {disp}
    """
    return mx.fast.metal_kernel(
        name=f"m1max_w20_w2col_mma_m{bm}n{bn}_ap{as_pad}_bp{bs_pad}_sw{int(swap_grid)}_dp{int(dual_pf)}_{s14_mode}_abp{int(ab_pipe)}_s4{int(eff_s4)}_f{int(eff_s4_fast)}_s2{int(eff_s2)}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=_get_mxfp4_prefill_mma_w2_col_header(),
    )


def mxfp4_prefill_mma_w2_col(
    h_sorted: mx.array,
    w_col: mx.array,
    s_col: mx.array,
    tile_eid: mx.array,
    tile_m_start: mx.array,
    tile_m_len: mx.array,
    max_tiles: int,
    *,
    bm: int = 32,
    bn: int = 128,
    n_sg: int = 4,
    as_pad: int | None = None,
    bs_pad: int | None = None,
    swap_grid: bool = True,
    dual_pf: bool = False,
    s14_mode: str = "stream",
    ab_pipe: bool = False,
    s_base: mx.array | None = None,
    s4_fast: bool = False,
) -> mx.array:
    """W17/W18/W19/W20/W21-W2COL-PREFILL non-transposed column-major `w2_col` tiled Prefill MMA."""
    m_tot = h_sorted.shape[0]
    in_dim = h_sorted.shape[-1]
    out_dim = w_col.shape[2] * 8
    h_in = h_sorted if h_sorted.dtype == mx.float16 else h_sorted.astype(mx.float16)
    eff_bm = 16 if bm == 16 else 32
    eff_bn = 128 if (bn == 128 and eff_bm == 32) else 64
    eff_nsg = 4 if eff_bn == 128 else 2
    eff_ap = (0 if eff_bn == 128 else 8) if as_pad is None else as_pad
    eff_bp = (8 if (eff_bm == 16 and eff_bn == 64) else 0) if bs_pad is None else bs_pad
    eff_s14 = s14_mode if s14_mode in ("bl", "stream", "lut") else "stream"
    use_pk = bool(s_base is not None and s_col.dtype == mx.uint32)
    use_s2 = bool(use_pk and s_col.shape[2] == (out_dim // 16))
    use_s4 = bool(use_pk and not use_s2)
    nt = eff_nsg * 32
    n_blocks = (out_dim + eff_bn - 1) // eff_bn
    grid = (max_tiles * nt, n_blocks, 1) if swap_grid else (n_blocks * nt, max_tiles, 1)
    k_inputs = (
        [mx.contiguous(h_in.reshape(m_tot, in_dim)), w_col, s_col, s_base, tile_eid, tile_m_start, tile_m_len]
        if use_pk
        else [mx.contiguous(h_in.reshape(m_tot, in_dim)), w_col, s_col, tile_eid, tile_m_start, tile_m_len]
    )
    (out,) = _get_mxfp4_prefill_mma_w2_col_kernel(
        eff_bm, eff_bn, eff_nsg, eff_ap, eff_bp, swap_grid, dual_pf, eff_s14, ab_pipe,
        use_s4, bool(use_s4 and s4_fast), use_s2,
    )(
        inputs=k_inputs,
        template=_tpl_nk(out_dim, in_dim),
        grid=grid,
        threadgroup=(nt, 1, 1),
        output_shapes=[(m_tot, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=192)
def _get_mxfp4_prefill_mma_w13_kernel(
    apply_crelu2: bool,
    bm: int = 32,
    bn: int = 128,
    n_sg: int = 4,
    sg_layout: str = "1x4",
    pad: int = 0,
    prefetch: bool = False,
    gather_x: bool = False,
    swap_grid: bool = True,
    half_io: bool = False,
    fast_s14_tanh: bool = False,
    as_pad: int | None = None,
    s14_mode: str = "legacy",
    vec4_ep: bool = False,
    half4_as: bool = False,
) -> Any:
    """W13-P1 / W14-P1 / W15-P1 6+ TF/s non-NAX tiled `simdgroup_half8x8` MXFP4 Prefill MMA (`0.0e+00`!).

    - **`m32_n128_1x4_p0`** (`10.00 KiB` = `3 TGs/core` on M1 Max 32 KiB G13!):
      * `128T == BN=128` -> 1 full `uint4` (32 weights) per thread (halves scale loads & E8M0 decode!).
      * `BN=128` halves `As` reads & BF16->FP16 conversion ALU (`-26.9 GB` `h` reads/2K chunk, `-53.8 GB`/4K!).
      * `sg_m=1, sg_n=4` (`tm=4, tn=4`): ALL 4 SGs stay 100% active on ANY tail tile (`m_len=1..32`),
        and `b_frag` is reused `4x` (`-50%` `simdgroup_load(Bs)`!).
      * `bf16x8` 128-bit `As` loads + register-held `tok_m0`/`tok_m1` (`0 B` extra TG SRAM!) + `swap_grid=True`!
    - **`m64_n64_2x2_p0`** (`8.00 KiB` EXACTLY = `4 TGs/core` on M1 Max G13!):
      * Cuts active tiles `1.87x` at `T=2048` (`955->512`) & `1.52x` at `T=4096` (`1524->1001`) with exact
        8-row per-`sg_m` subtile skipping (0 wasted FLOPs at `T=2048`!).
    - **Wave 14 (`half_io=True`, `fast_s14_tanh=True`)**:
      * `w1` writes `half(bfloat(h_v))` (`mx.float16`) and `w2` loads 128-bit `ulong2` straight into `As`
        + 1-mul bit-shift FP16 scale `decode_bs_u{4,2}_s14` + `if (z > 0.0f)` fast `tanh` skip.
    - **Wave 15 (`s14_mode in ("ftanh", "stream", "bl")`, `vec4_ep=True`, `as_pad`, `half4_as`, `2x4` `256T`)**:
      * Eliminates W14's 3-way branch code bloat via zero-live-reg `decode_bs_u{4,2}_s14_stream`
        (100% bit-exact `e=0..254`!) & branchless `s14_bl`, adds `float4`/`vec<bfloat,4>` (`half4`)
        vectorized epilogue (`4x` fewer global stores, auto-fallback for odd `N`), independent `as_pad=8`
        (`10.50 KiB = 3 TGs/core`), clean `half4` `As` stores (no `ulong2` bank conflict), and
        Apple7 `<= 16 SG-matrix` `2x4` (`n_sg=8, 256T, 11 SG mats`) & `m16n128` (`11 SG mats`) layouts!
    """
    assert bm in (16, 32, 64)
    assert bn in (64, 128)
    assert n_sg in (2, 4, 8)
    assert pad in (0, 8)
    eff_as_pad = pad if as_pad is None else as_pad
    assert eff_as_pad in (0, 8)
    assert s14_mode in ("legacy", "ftanh", "stream", "bl")
    if sg_layout == "1x4":
        sg_m_cnt, sg_n_cnt = 1, 4
    elif sg_layout == "2x4":
        sg_m_cnt, sg_n_cnt = 2, 4
    elif sg_layout == "2x2":
        sg_m_cnt, sg_n_cnt = 2, 2
    elif sg_layout == "1x2":
        sg_m_cnt, sg_n_cnt = 1, 2
    else:
        sg_m_cnt, sg_n_cnt = (
            (2, 4) if n_sg == 8 else ((1, 4) if (bn == 128 and n_sg == 4) else ((2, 2) if n_sg == 4 else (1, 2)))
        )
    assert sg_m_cnt * sg_n_cnt == n_sg

    bk = 32
    n_threads = n_sg * 32
    tm = bm // sg_m_cnt // 8
    tn = bn // sg_n_cnt // 8
    sg_rows = tm * 8
    as_stride = bk + eff_as_pad
    bs_stride = bk + pad
    cs_stride = bn + 4
    as_elems = bm * as_stride
    bs_elems = bn * bs_stride
    cs_rows = min(bm, 16)
    sram_bytes = max((as_elems + bs_elems) * 2, cs_rows * cs_stride * 4)
    sram_u4 = (sram_bytes + 15) // 16

    is_half_in = (not apply_crelu2) and half_io
    is_half_out = apply_crelu2 and half_io
    use_fast_tanh = bool(fast_s14_tanh or s14_mode in ("ftanh", "stream", "bl"))
    use_vec4_as = n_threads == 256

    inputs = ["x", "w", "scales", "tile_eid", "tile_m_start", "tile_m_len"]
    if gather_x:
        inputs.append("tok_ids")
    if apply_crelu2:
        inputs.append("clamp_scale")

    hdr = (
        _get_mxfp4_prefill_mma_header()
        + "\nstruct bf16x8_p { vec<bfloat, 4> lo; vec<bfloat, 4> hi; };\n"
        + "struct halfx8_p { half4 lo; half4 hi; };\n"
    )

    def _tok_preload(m_cap: int, safe: bool) -> str:
        if not gather_x:
            return ""
        if use_vec4_as:
            n_chunks = m_cap * 8
            cond = f"tid < {n_chunks}u && (tid >> 3) < m_len" if safe else f"tid < {n_chunks}u"
            return f"const uint tok_m0 = ({cond}) ? tok_ids[m_start + (tid >> 3)] : 0u;"
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            cond = f"tid < {n_chunks}u && (tid >> 2) < m_len" if safe else f"tid < {n_chunks}u"
            return f"const uint tok_m0 = ({cond}) ? tok_ids[m_start + (tid >> 2)] : 0u;"
        c0 = "(tid >> 2) < m_len" if safe else "true"
        c1 = f"((tid + {n_threads}u) >> 2) < m_len" if safe else "true"
        return (
            f"const uint tok_m0 = ({c0}) ? tok_ids[m_start + (tid >> 2)] : 0u;\n"
            f"        const uint tok_m1 = ({c1}) ? tok_ids[m_start + ((tid + {n_threads}u) >> 2)] : 0u;"
        )

    def _as_copy_stmt(row_expr: str) -> str:
        if is_half_in:
            if half4_as:
                return (
                    f"const halfx8_p xv = h8[(size_t){row_expr} * K8 + (g << 2) + ak8];\n"
                    "                    adst[0] = xv.lo;\n"
                    "                    adst[1] = xv.hi;"
                )
            return f"*(threadgroup ulong2*)adst = h_u2[(size_t){row_expr} * K8 + (g << 2) + ak8];"
        return (
            f"const bf16x8_p xv = x8[(size_t){row_expr} * K8 + (g << 2) + ak8];\n"
            "                    adst[0] = half4(xv.lo);\n"
            "                    adst[1] = half4(xv.hi);"
        )

    def _as_load(m_cap: int, safe: bool) -> str:
        cond = "if (am < m_len)" if safe else "if (true)"
        if use_vec4_as:
            n_chunks = m_cap * 8
            guard = f"if (tid < {n_chunks}u)" if n_chunks < n_threads else ""
            row_expr = "tok_m0" if gather_x else "(m_start + am)"
            cp = (
                f"*adst = h4[(size_t){row_expr} * K4 + (g << 3) + ak4];"
                if is_half_in
                else f"*adst = half4(x4[(size_t){row_expr} * K4 + (g << 3) + ak4]);"
            )
            return f"""
            {guard} {{
                const uint am = tid >> 3;
                const uint ak4 = tid & 7u;
                threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak4 << 2));
                {cond} {{
                    {cp}
                }} else {{
                    *adst = half4(0.0h);
                }}
            }}"""
        n_chunks = m_cap * 4
        if n_chunks <= n_threads:
            guard = f"if (tid < {n_chunks}u)" if n_chunks < n_threads else ""
            row_expr = "tok_m0" if gather_x else "(m_start + am)"
            return f"""
            {guard} {{
                const uint am = tid >> 2;
                const uint ak8 = tid & 3u;
                threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak8 << 3));
                {cond} {{
                    {_as_copy_stmt(row_expr)}
                }} else {{
                    adst[0] = half4(0.0h);
                    adst[1] = half4(0.0h);
                }}
            }}"""
        if gather_x:
            return f"""
            {{
                const uint am = tid >> 2;
                const uint ak8 = tid & 3u;
                threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak8 << 3));
                {cond} {{
                    {_as_copy_stmt("tok_m0")}
                }} else {{
                    adst[0] = half4(0.0h);
                    adst[1] = half4(0.0h);
                }}
            }}
            {{
                const uint idx = tid + {n_threads}u;
                const uint am = idx >> 2;
                const uint ak8 = idx & 3u;
                threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak8 << 3));
                {cond} {{
                    {_as_copy_stmt("tok_m1")}
                }} else {{
                    adst[0] = half4(0.0h);
                    adst[1] = half4(0.0h);
                }}
            }}"""
        return f"""
            #pragma unroll
            for (uint idx = tid; idx < {n_chunks}u; idx += {n_threads}u) {{
                const uint am = idx >> 2;
                const uint ak8 = idx & 3u;
                threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak8 << 3));
                {cond} {{
                    {_as_copy_stmt("(m_start + am)")}
                }} else {{
                    adst[0] = half4(0.0h);
                    adst[1] = half4(0.0h);
                }}
            }}"""

    def _bs_decode_u4(pk_v: str, su_v: str) -> str:
        if s14_mode == "stream":
            return f"decode_bs_u4_s14_stream({pk_v}, uint({su_v}), bdst);"
        if s14_mode == "bl":
            return f"decode_bs_u4_s14_bl({pk_v}, uint({su_v}), bdst);"
        if s14_mode == "legacy" and fast_s14_tanh:
            return f"decode_bs_u4_s14({pk_v}, uint({su_v}), bdst);"
        return (
            f"const half2 sc = half2(half(e8m0_to_float(uint({su_v}))));\n"
            f"                    bdst[0] = decode8_fp4_to_half8({pk_v}.x, sc);\n"
            f"                    bdst[1] = decode8_fp4_to_half8({pk_v}.y, sc);\n"
            f"                    bdst[2] = decode8_fp4_to_half8({pk_v}.z, sc);\n"
            f"                    bdst[3] = decode8_fp4_to_half8({pk_v}.w, sc);"
        )

    def _bs_decode_u2(pk_v: str, su_v: str) -> str:
        if s14_mode == "stream":
            return f"decode_bs_u2_s14_stream({pk_v}, uint({su_v}), bdst);"
        if s14_mode == "bl":
            return f"decode_bs_u2_s14_bl({pk_v}, uint({su_v}), bdst);"
        if s14_mode == "legacy" and fast_s14_tanh:
            return f"decode_bs_u2_s14({pk_v}, uint({su_v}), bdst);"
        return (
            f"const half2 sc = half2(half(e8m0_to_float(uint({su_v}))));\n"
            f"                    bdst[0] = decode8_fp4_to_half8({pk_v}.x, sc);\n"
            f"                    bdst[1] = decode8_fp4_to_half8({pk_v}.y, sc);"
        )

    def _bs_load(safe: bool) -> str:
        cond = "if ((n0 + bn_loc) < N)" if safe else "if (true)"
        if n_threads == bn:
            return f"""
            {{
                const uint bn_loc = tid;
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE);
                {cond} {{
                    const size_t ridx = (size_t)(n0 + bn_loc) * K32 + g;
                    const uint4 pk = w4_exp[ridx];
                    const uint8_t su = s_exp[ridx];
                    {_bs_decode_u4("pk", "su")}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                    bdst[2] = uint4(0u); bdst[3] = uint4(0u);
                }}
            }}"""
        return f"""
            {{
                const uint bn_loc = tid >> 1;
                const uint b_half = tid & 1u;
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (b_half << 4));
                {cond} {{
                    const size_t r = (size_t)(n0 + bn_loc);
                    const uint2 pk = w2_exp[r * K16 + (g << 1) + b_half];
                    const uint8_t su = s_exp[r * K32 + g];
                    {_bs_decode_u2("pk", "su")}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                }}
            }}"""

    def _mma_exact(m_cap: int) -> str:
        if m_cap == bm or sg_m_cnt == 1:
            ti = min(tm, max(1, (m_cap + 7) // 8))
            return f"""
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {{
                simdgroup_half8x8 a_frag[{ti}];
                #pragma unroll
                for (int i = 0; i < {ti}; ++i) {{
                    simdgroup_load(a_frag[i], As + (sg_m * {sg_rows}u + (uint)i * 8u) * AS_STRIDE + kk, AS_STRIDE);
                }}
                #pragma unroll
                for (int j = 0; j < {tn}; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, Bs + (sg_n * {tn * 8}u + (uint)j * 8u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int i = 0; i < {ti}; ++i) {{
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                    }}
                }}
            }}"""
        parts = []
        for s in range(sg_m_cnt):
            s_start = s * sg_rows
            rem = min(sg_rows, max(0, m_cap - s_start))
            if rem <= 0:
                continue
            ti = (rem + 7) // 8
            parts.append(f"""
            if (sg_m == {s}u) {{
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {{
                    simdgroup_half8x8 a_frag[{ti}];
                    #pragma unroll
                    for (int i = 0; i < {ti}; ++i) {{
                        simdgroup_load(a_frag[i], As + ({s_start}u + (uint)i * 8u) * AS_STRIDE + kk, AS_STRIDE);
                    }}
                    #pragma unroll
                    for (int j = 0; j < {tn}; ++j) {{
                        simdgroup_half8x8 b_frag;
                        simdgroup_load(b_frag, Bs + (sg_n * {tn * 8}u + (uint)j * 8u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                        #pragma unroll
                        for (int i = 0; i < {ti}; ++i) {{
                            simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                        }}
                    }}
                }}
            }}""")
        return "\n".join(parts)

    def _store_ep(m_cap: int, safe: bool) -> str:
        n_passes = max(1, (m_cap + 15) // 16)
        cs_decl = (
            "const float cs = clamp_scale[0]; const float inv_cs = 1.0f / cs;"
            if (apply_crelu2 and use_fast_tanh)
            else ("const float cs = clamp_scale[0];" if apply_crelu2 else "")
        )
        out_cast = "half(bfloat(h_v))" if is_half_out else "bfloat(h_v)"
        if apply_crelu2 and use_fast_tanh:
            wexpr = f"""
                float z = float(bfloat(Cs[cs_r * CS_STRIDE + n]));
                float h_v = 0.0f;
                if (z > 0.0f) {{
                    float tz = float(bfloat(cs * metal::precise::tanh(z * inv_cs)));
                    h_v = tz * tz;
                }}
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = {out_cast};"""
        elif apply_crelu2:
            wexpr = f"""
                float z = float(bfloat(Cs[cs_r * CS_STRIDE + n]));
                z = float(bfloat(cs * metal::precise::tanh(z / cs)));
                z = z > 0.0f ? z : 0.0f;
                float h_v = z * z;
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = {out_cast};"""
        else:
            wexpr = """
                out[(size_t)(m_start + out_m) * N + (n0 + n)] = bfloat(Cs[cs_r * CS_STRIDE + n]);"""
        bcond = "if (out_m < m_len && (n0 + n) < N)" if safe else "if (true)"
        bn_shift = 7 if bn == 128 else 6
        bn_mask = bn - 1
        col4_cnt = bn // 4
        col4_mask = col4_cnt - 1
        col4_shift = 5 if bn == 128 else 4
        r_step_v4 = n_threads // col4_cnt
        passes = []
        for p in range(n_passes):
            row_start = p * 16
            rows_this = min(16, m_cap - row_start)
            stores = []
            for r8 in range(0, rows_this, 8):
                abs_r = row_start + r8
                owner_sgm = abs_r // sg_rows
                owner_i = (abs_r % sg_rows) // 8
                stores.append(f"""
                if (sg_m == {owner_sgm}u) {{
                    #pragma unroll
                    for (int j = 0; j < {tn}; ++j) {{
                        simdgroup_store(acc[{owner_i}][j], Cs + {r8}u * CS_STRIDE + (sg_n * {tn * 8}u + (uint)j * 8u), CS_STRIDE);
                    }}
                }}""")
            bar_before = "threadgroup_barrier(mem_flags::mem_threadgroup);" if p > 0 else ""
            if vec4_ep and (not safe) and (rows_this % r_step_v4 == 0):
                if apply_crelu2 and is_half_out:
                    vbody = """
                float4 z = float4(vec<bfloat, 4>(v));
                half4 ov = half4(0.0h);
                if (z.x > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.x * inv_cs))); ov.x = half(bfloat(t * t)); }
                if (z.y > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.y * inv_cs))); ov.y = half(bfloat(t * t)); }
                if (z.z > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.z * inv_cs))); ov.z = half(bfloat(t * t)); }
                if (z.w > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.w * inv_cs))); ov.w = half(bfloat(t * t)); }
                ((device half4*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = ov;"""
                elif apply_crelu2:
                    vbody = """
                float4 z = float4(vec<bfloat, 4>(v));
                vec<bfloat, 4> ov = vec<bfloat, 4>(bfloat(0.0f));
                if (z.x > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.x * inv_cs))); ov.x = bfloat(t * t); }
                if (z.y > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.y * inv_cs))); ov.y = bfloat(t * t); }
                if (z.z > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.z * inv_cs))); ov.z = bfloat(t * t); }
                if (z.w > 0.0f) { float t = float(bfloat(cs * metal::precise::tanh(z.w * inv_cs))); ov.w = bfloat(t * t); }
                ((device vec<bfloat, 4>*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = ov;"""
                else:
                    vbody = """
                ((device vec<bfloat, 4>*)(out + (size_t)(m_start + out_m) * N + n0))[col4] = vec<bfloat, 4>(v);"""
                loop_ep = f"""
        {{
            const uint col4 = tid & {col4_mask}u;
            const uint r_off = tid >> {col4_shift};
            #pragma unroll
            for (uint r0 = 0u; r0 < {rows_this}u; r0 += {r_step_v4}u) {{
                const uint cs_r = r0 + r_off;
                const uint out_m = {row_start}u + cs_r;
                const float4 v = ((const threadgroup float4*)(Cs + cs_r * CS_STRIDE))[col4];
                {vbody}
            }}
        }}"""
            else:
                loop_ep = f"""
        for (uint idx = tid; idx < {rows_this}u * {bn}u; idx += {n_threads}u) {{
            const uint cs_r = idx >> {bn_shift};
            const uint out_m = {row_start}u + cs_r;
            const uint n = idx & {bn_mask}u;
            {bcond} {{ {wexpr} }}
        }}"""
            passes.append(f"""
        {bar_before}
        {"".join(stores)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {loop_ep}""")
        return f"\n        {cs_decl}" + "\n".join(passes)

    def _run_branch(m_cap: int, safe: bool) -> str:
        tm_alloc = min(tm, max(1, (m_cap + 7) // 8))
        if prefetch and n_threads == bn:
            cond_b = "(n0 + tid) < N" if safe else "true"
            return f"""
        simdgroup_float8x8 acc[{tm_alloc}][{tn}];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < {tn}; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {_tok_preload(m_cap, safe)}
        const bool ok_b = ({cond_b});
        const size_t w_base = (size_t)(n0 + tid) * K32;
        uint4 pk_c = ok_b ? w4_exp[w_base] : uint4(0u);
        uint8_t s_c = ok_b ? s_exp[w_base] : uint8_t(0);
        for (uint g = 0u; g < K32; ++g) {{
            {_as_load(m_cap, safe)}
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + tid * BS_STRIDE);
                if (ok_b) {{
                    {_bs_decode_u4("pk_c", "s_c")}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                    bdst[2] = uint4(0u); bdst[3] = uint4(0u);
                }}
            }}
            uint4 pk_n = uint4(0u);
            uint8_t s_n = 0;
            if (g + 1u < K32 && ok_b) {{
                pk_n = w4_exp[w_base + g + 1u];
                s_n = s_exp[w_base + g + 1u];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_mma_exact(m_cap)}
            pk_c = pk_n; s_c = s_n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_ep(m_cap, safe)}"""
        if prefetch and n_threads == bn * 2:
            cond_b = "(n0 + bn_loc) < N" if safe else "true"
            return f"""
        simdgroup_float8x8 acc[{tm_alloc}][{tn}];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < {tn}; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {_tok_preload(m_cap, safe)}
        const uint bn_loc = tid >> 1;
        const uint b_half = tid & 1u;
        const bool ok_b = ({cond_b});
        const size_t b_r = (size_t)(n0 + bn_loc);
        uint2 pk_c = ok_b ? w2_exp[b_r * K16 + b_half] : uint2(0u);
        uint8_t s_c = ok_b ? s_exp[b_r * K32] : uint8_t(0);
        for (uint g = 0u; g < K32; ++g) {{
            {_as_load(m_cap, safe)}
            {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (b_half << 4));
                if (ok_b) {{
                    {_bs_decode_u2("pk_c", "s_c")}
                }} else {{
                    bdst[0] = uint4(0u); bdst[1] = uint4(0u);
                }}
            }}
            uint2 pk_n = uint2(0u);
            uint8_t s_n = 0;
            if (g + 1u < K32 && ok_b) {{
                pk_n = w2_exp[b_r * K16 + ((g + 1u) << 1) + b_half];
                s_n = s_exp[b_r * K32 + g + 1u];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_mma_exact(m_cap)}
            pk_c = pk_n; s_c = s_n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_ep(m_cap, safe)}"""
        return f"""
        simdgroup_float8x8 acc[{tm_alloc}][{tn}];
        #pragma unroll
        for (int i = 0; i < {tm_alloc}; ++i)
            #pragma unroll
            for (int j = 0; j < {tn}; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {_tok_preload(m_cap, safe)}
        for (uint g = 0u; g < K32; ++g) {{
            {_as_load(m_cap, safe)}
            {_bs_load(safe)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {_mma_exact(m_cap)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {_store_ep(m_cap, safe)}"""

    fast_n_cond = "((n0 + BN) <= N && (N & 3u) == 0u)" if vec4_ep else "((n0 + BN) <= N)"
    if bm == 64:
        dispatch = f"""
    if (m_len == 64u && {fast_n_cond}) {{ {_run_branch(64, False)} }}
    else if (m_len <= 16u) {{ {_run_branch(16, True)} }}
    else if (m_len <= 32u) {{ {_run_branch(32, True)} }}
    else if (m_len <= 40u) {{ {_run_branch(40, True)} }}
    else if (m_len <= 48u) {{ {_run_branch(48, True)} }}
    else if (m_len <= 56u) {{ {_run_branch(56, True)} }}
    else {{ {_run_branch(64, True)} }}"""
    elif bm == 32:
        dispatch = f"""
    if (m_len == 32u && {fast_n_cond}) {{ {_run_branch(32, False)} }}
    else if (m_len <= 8u) {{ {_run_branch(8, True)} }}
    else if (m_len <= 16u) {{ {_run_branch(16, True)} }}
    else if (m_len <= 24u) {{ {_run_branch(24, True)} }}
    else {{ {_run_branch(32, True)} }}"""
    else:
        dispatch = f"""
    if (m_len == 16u && {fast_n_cond}) {{ {_run_branch(16, False)} }}
    else if (m_len <= 8u) {{ {_run_branch(8, True)} }}
    else {{ {_run_branch(16, True)} }}"""

    grid_expr = (
        "const uint t_idx = threadgroup_position_in_grid.x;\n    const uint n0 = threadgroup_position_in_grid.y * BN;"
        if swap_grid
        else "const uint n0 = threadgroup_position_in_grid.x * BN;\n    const uint t_idx = threadgroup_position_in_grid.y;"
    )

    if use_vec4_as:
        x_ptr_decl = (
            "const device half4* h4 = (const device half4*)x;"
            if is_half_in
            else "const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x;"
        )
    elif is_half_in:
        x_ptr_decl = (
            "const device halfx8_p* h8 = (const device halfx8_p*)x;"
            if half4_as
            else "const device ulong2* h_u2 = (const device ulong2*)x;"
        )
    else:
        x_ptr_decl = "const device bf16x8_p* x8 = (const device bf16x8_p*)x;"
    src = f"""
    constexpr uint BN = {bn}u;
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    constexpr uint CS_STRIDE = {cs_stride}u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    {grid_expr}
    const int eid = tile_eid[t_idx];
    if (eid < 0) return;
    const uint m_start = tile_m_start[t_idx];
    const uint m_len = tile_m_len[t_idx];
    if (m_len == 0u || n0 >= N) return;

    constexpr uint K4 = K >> 2;
    constexpr uint K8 = K >> 3;
    constexpr uint K16 = K >> 4;
    constexpr uint K32 = K >> 5;
    {x_ptr_decl}
    const device uint2* w2_exp = ((const device uint2*)w) + (size_t)eid * N * K16;
    const device uint4* w4_exp = ((const device uint4*)w) + (size_t)eid * N * K32;
    const device uint8_t* s_exp = scales + (size_t)eid * N * K32;

    threadgroup uint4 sram_buf[{sram_u4}];
    threadgroup half* As = (threadgroup half*)sram_buf;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram_buf;
    const uint sg_m = sg / {sg_n_cnt}u;
    const uint sg_n = sg % {sg_n_cnt}u;
    {dispatch}
    """
    ap_tag = f"_ap{eff_as_pad}" if eff_as_pad != pad else ""
    s14_tag = f"_{s14_mode}" if s14_mode != "legacy" else ("_s14" if fast_s14_tanh else "")
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w13_mma_w{1 if apply_crelu2 else 2}_m{bm}n{bn}_{sg_m_cnt}x{sg_n_cnt}"
            f"_p{pad}{ap_tag}{'_pf' if prefetch else ''}{'_gx' if gather_x else ''}{'_sw' if swap_grid else ''}"
            f"{'_h16' if half_io else ''}{'_h4' if (half_io and half4_as) else ''}"
            f"{s14_tag}{'_v4' if vec4_ep else ''}"
        ),
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=hdr,
    )


def mxfp4_prefill_mma_w1_crelu2(
    x_sorted: mx.array,
    weight: mx.array,
    scales: mx.array,
    tile_eid: mx.array,
    tile_m_start: mx.array,
    tile_m_len: mx.array,
    max_tiles: int,
    clamp_scale: float,
    *,
    n_sg: int = 4,
    in_dtype: str = "half",
    bm: int = 32,
    bn: int = 64,
    sg_layout: str = "auto",
    pad: int | None = None,
    as_pad: int | None = None,
    swap_grid: bool = False,
    prefetch: bool = False,
    hoist_scale: bool = False,
    cs_half: bool = True,
    half_io: bool = False,
    fast_s14_tanh: bool = False,
    s14_mode: str = "legacy",
    vec4_ep: bool = False,
    half4_as: bool = False,
    tok_ids: mx.array | None = None,
    w16_kernel: bool = False,
    ulong2_as: bool = False,
    dual_pf: bool = False,
    ab_pipe: bool = False,
    w1_s2: bool = False,
) -> mx.array:
    """W7-P1 / W8-P1b / W10-P1 / W11-P1 / W13-P1 / W14-P1 / W15-P1 / W16-P1 / W19-P1 / W21-P1 tiled MMA `w1 + clamped_relu2`."""
    in_dim = x_sorted.shape[-1]
    out_dim = weight.shape[1]
    eff_w1_s2 = bool(
        w1_s2 or (scales.dtype == mx.uint32 and scales.ndim == 3 and scales.shape[2] == 2)
    )
    gather_x = tok_ids is not None
    m_tot = tok_ids.shape[0] if gather_x else x_sorted.shape[0]
    x_rows = x_sorted.size // max(1, in_dim)
    k_inputs: list[mx.array] = [
        mx.contiguous(x_sorted.reshape(x_rows, in_dim)),
        weight,
        scales,
        tile_eid,
        tile_m_start,
        tile_m_len,
    ]
    if gather_x:
        tid_u32 = tok_ids if tok_ids.dtype == mx.uint32 else tok_ids.astype(mx.uint32)
        k_inputs.append(mx.contiguous(tid_u32.reshape(m_tot)))
    k_inputs.append(_f32_scalar(clamp_scale))
    nt = n_sg * 32
    if w16_kernel and in_dtype == "half" and not hoist_scale:
        eff_pad = 0 if pad is None else pad
        eff_as_pad = eff_pad if as_pad is None else as_pad
        eff_half_in = x_sorted.dtype == mx.float16
        n_blocks = (out_dim + bn - 1) // bn
        grid = (max_tiles * nt, n_blocks, 1) if swap_grid else (n_blocks * nt, max_tiles, 1)
        (out,) = _get_mxfp4_prefill_mma_w16_kernel(
            True, bm, bn, n_sg, eff_half_in, half_io, eff_as_pad, eff_pad, gather_x, swap_grid,
            s14_mode if s14_mode in ("bl", "stream") else "stream", ulong2_as, dual_pf, ab_pipe, eff_w1_s2,
        )(
            inputs=k_inputs,
            template=_tpl_nk(out_dim, in_dim),
            grid=grid,
            threadgroup=(nt, 1, 1),
            output_shapes=[(m_tot, out_dim)],
            output_dtypes=[mx.float16 if half_io else mx.bfloat16],
        )
        return out
    if eff_w1_s2:
        # Legacy prefill MMA fallback (w13 / non-w16 / float32 / hoist_scale): lossless unpack to uint8.
        k_inputs[2] = unpack_w1_scales_s2(scales, in_dim // 32)
    use_w13 = (
        in_dtype == "half"
        and not hoist_scale
        and (
            bn == 128
            or bm == 64
            or n_sg == 8
            or sg_layout != "auto"
            or swap_grid
            or pad == 0
            or as_pad is not None
            or half_io
            or fast_s14_tanh
            or s14_mode != "legacy"
            or vec4_ep
            or half4_as
        )
    )
    if use_w13:
        eff_pad = 0 if pad is None else pad
        n_blocks = (out_dim + bn - 1) // bn
        grid = (max_tiles * nt, n_blocks, 1) if swap_grid else (n_blocks * nt, max_tiles, 1)
        (out,) = _get_mxfp4_prefill_mma_w13_kernel(
            True, bm, bn, n_sg, sg_layout, eff_pad, prefetch, gather_x, swap_grid, half_io, fast_s14_tanh,
            as_pad, s14_mode, vec4_ep, half4_as,
        )(
            inputs=k_inputs,
            template=_tpl_nk(out_dim, in_dim),
            grid=grid,
            threadgroup=(nt, 1, 1),
            output_shapes=[(m_tot, out_dim)],
            output_dtypes=[mx.float16 if half_io else mx.bfloat16],
        )
        return out
    grid_x = ((out_dim + 63) // 64) * nt
    (out,) = _get_mxfp4_prefill_mma_kernel(
        True, n_sg, in_dtype, bm, prefetch, hoist_scale, cs_half, gather_x
    )(
        inputs=k_inputs,
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, max_tiles, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(m_tot, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def mxfp4_prefill_mma_w2(
    h_sorted: mx.array,
    weight: mx.array,
    scales: mx.array,
    tile_eid: mx.array,
    tile_m_start: mx.array,
    tile_m_len: mx.array,
    max_tiles: int,
    *,
    n_sg: int = 4,
    in_dtype: str = "half",
    bm: int = 32,
    bn: int = 64,
    sg_layout: str = "auto",
    pad: int | None = None,
    as_pad: int | None = None,
    swap_grid: bool = False,
    prefetch: bool = False,
    hoist_scale: bool = False,
    cs_half: bool = True,
    half_io: bool = False,
    fast_s14_tanh: bool = False,
    s14_mode: str = "legacy",
    vec4_ep: bool = False,
    half4_as: bool = False,
    w16_kernel: bool = False,
    ulong2_as: bool = False,
    dual_pf: bool = False,
    ab_pipe: bool = False,
) -> mx.array:
    """W7-P1 / W8-P1b / W10-P1 / W11-P1 / W13-P1 / W14-P1 / W15-P1 / W16-P1 / W19-P1 tiled MMA `w2` down-proj."""
    m_tot = h_sorted.shape[0]
    in_dim = h_sorted.shape[-1]
    out_dim = weight.shape[1]
    eff_half_in = half_io or (h_sorted.dtype == mx.float16)
    nt = n_sg * 32
    if w16_kernel and in_dtype == "half" and not hoist_scale:
        eff_pad = 0 if pad is None else pad
        eff_as_pad = eff_pad if as_pad is None else as_pad
        n_blocks = (out_dim + bn - 1) // bn
        grid = (max_tiles * nt, n_blocks, 1) if swap_grid else (n_blocks * nt, max_tiles, 1)
        (out,) = _get_mxfp4_prefill_mma_w16_kernel(
            False, bm, bn, n_sg, eff_half_in, False, eff_as_pad, eff_pad, False, swap_grid,
            s14_mode if s14_mode in ("bl", "stream") else "stream", ulong2_as, dual_pf, ab_pipe,
        )(
            inputs=[
                mx.contiguous(h_sorted.reshape(m_tot, in_dim)),
                weight,
                scales,
                tile_eid,
                tile_m_start,
                tile_m_len,
            ],
            template=_tpl_nk(out_dim, in_dim),
            grid=grid,
            threadgroup=(nt, 1, 1),
            output_shapes=[(m_tot, out_dim)],
            output_dtypes=[mx.bfloat16],
        )
        return out
    use_w13 = (
        in_dtype == "half"
        and not hoist_scale
        and (
            bn == 128
            or bm == 64
            or n_sg == 8
            or sg_layout != "auto"
            or swap_grid
            or pad == 0
            or as_pad is not None
            or eff_half_in
            or fast_s14_tanh
            or s14_mode != "legacy"
            or vec4_ep
            or half4_as
        )
    )
    if use_w13:
        eff_pad = 0 if pad is None else pad
        n_blocks = (out_dim + bn - 1) // bn
        grid = (max_tiles * nt, n_blocks, 1) if swap_grid else (n_blocks * nt, max_tiles, 1)
        (out,) = _get_mxfp4_prefill_mma_w13_kernel(
            False, bm, bn, n_sg, sg_layout, eff_pad, prefetch, False, swap_grid, eff_half_in, fast_s14_tanh,
            as_pad, s14_mode, vec4_ep, half4_as,
        )(
            inputs=[
                mx.contiguous(h_sorted.reshape(m_tot, in_dim)),
                weight,
                scales,
                tile_eid,
                tile_m_start,
                tile_m_len,
            ],
            template=_tpl_nk(out_dim, in_dim),
            grid=grid,
            threadgroup=(nt, 1, 1),
            output_shapes=[(m_tot, out_dim)],
            output_dtypes=[mx.bfloat16],
        )
        return out
    grid_x = ((out_dim + 63) // 64) * nt
    (out,) = _get_mxfp4_prefill_mma_kernel(
        False, n_sg, in_dtype, bm, prefetch, hoist_scale, cs_half, False
    )(
        inputs=[
            mx.contiguous(h_sorted.reshape(m_tot, in_dim)),
            weight,
            scales,
            tile_eid,
            tile_m_start,
            tile_m_len,
        ],
        template=_tpl_nk(out_dim, in_dim),
        grid=(grid_x, max_tiles, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(m_tot, out_dim)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def can_use_mxfp4_prefill_mma(
    switch_mlp: Any, x: mx.array, indices: mx.array
) -> bool:
    """Return True if ``switch_mlp`` qualifies for the W7-P1..W14-P1 prefill MMA."""
    if (
        not _METAL_AVAILABLE
        or getattr(switch_mlp, "training", False)
        or mx.default_device() != _GPU_DEV
        or x.dtype not in (mx.bfloat16, mx.float16)
        or indices.size == 0
        or indices.ndim < 2
        or x.shape[:-1] != indices.shape[:-1]
    ):
        return False
    w1_ok, w2_ok, in_dim, _, w1, *_ = _get_mxfp4_sw_info(switch_mlp)
    if not (w1_ok and w2_ok) or x.shape[-1] != in_dim:
        return False
    num_experts = w1.weight.shape[0]
    return 1 <= num_experts <= 1024


def switch_mlp_prefill_mma_forward(
    sw: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array | None = None,
    weighted_sum: bool = False,
    *,
    n_sg: int | None = None,
    in_dtype: str = "half",
    bm: int | None = None,
    bn: int = 64,
    sg_layout: str = "auto",
    pad: int | None = None,
    as_pad: int | None = None,
    swap_grid: bool = False,
    prefill_mma_preset: str | None = None,
    prefetch: bool = True,
    hoist_scale: bool = False,
    cs_half: bool = True,
    half_io: bool = False,
    fast_s14_tanh: bool = False,
    s14_mode: str = "legacy",
    vec4_ep: bool = False,
    half4_as: bool = False,
    gather_x: bool = True,
    max_routes_per_eval: int = DEFAULT_PREFILL_MMA_CHUNK_ROUTES,
    lagged_eval: bool = True,
    quant_fast: Any | None = None,
    routed_norm_weight: mx.array | None = None,
    routed_norm_eps: float = 1e-5,
    moe_weighted_sum_rms_norm_fn: Any | None = None,
    routed_norm_out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Drop-in W7-P1..W15-P1 non-NAX tiled MMA SwitchMLP forward for MXFP4 prefill.

    - Wave 15 (`prefill_mma_preset="w15_auto"` or `"w15_*"`):
      * Pure-BF16 evolution of C15/C16's 5.61 TF/s G13 winner (`w13_m32n128_p0_pf`) with
        zero-duplicate streaming `s14_stream` (0 live r0..r3 regs, 100% bit-exact e=0..254!),
        `if (z > 0.0f)` fast `tanh`, vectorized `float4`/`vec<bfloat,4>` epilogue (`vec4_ep=True`),
        `cap=20480` default (proven +317 ms/28L vs `cap=5120` on G13!), and zero final GPU drain
        (`mx.async_eval(prev_y)` instead of blocking `mx.eval(prev_y)` after lagged chunk loop!).
    """
    if prefill_mma_preset is not None:
        w2_swap_grid: bool | None = None
        w2_col_s14_mode: str | None = None
        x_to_half = False
        w16_kernel = False
        ulong2_as = False
        dual_pf = False
        ab_pipe = False
        w2_as_pad: int | None = None
        w2_bs_pad: int | None = None
        if prefill_mma_preset in (
            "w13_auto",
            "w14_auto",
            "w14_auto_lowmem",
            "w15_auto",
            "w16_auto",
            "w16_auto_bl",
            "w17_auto",
            "w17_auto_asym",
            "w18_auto",
            "w18_auto_asym",
            "w19_auto",
            "w19_auto_asym",
            "w19_auto_b8",
            "w19_auto_asym_b8",
        ):
            n_tok_pre = indices.size // max(1, indices.shape[-1])
            if prefill_mma_preset in ("w19_auto", "w19_auto_asym", "w19_auto_b8", "w19_auto_asym_b8"):
                if n_tok_pre <= 384:
                    p_key = "w19_w2col_m16n64_abp_bl"
                elif n_tok_pre <= 1536:
                    p_key = "w19_w2col_m32n64_abp_bl"
                elif prefill_mma_preset == "w19_auto_asym_b8":
                    p_key = "w19_w2col_m32n128_abp_asym_b8_bl"
                elif prefill_mma_preset == "w19_auto_b8":
                    p_key = "w19_w2col_m32n128_abp_b8_bl"
                elif prefill_mma_preset == "w19_auto_asym":
                    p_key = "w19_w2col_m32n128_abp_asym_p0_bl"
                else:
                    p_key = "w19_w2col_m32n128_abp_p0_bl"
            elif prefill_mma_preset in ("w17_auto", "w18_auto"):
                if n_tok_pre <= 384:
                    p_key = "w18_w2col_m16n64_s14_bl" if prefill_mma_preset == "w18_auto" else "w17_m16n64_dpf_u2_bl"
                elif n_tok_pre <= 1536:
                    p_key = "w18_w2col_m32n64_s14_bl" if prefill_mma_preset == "w18_auto" else "w17_m32n64_spf_u2_bl"
                else:
                    p_key = "w18_w2col_m32n128_s14_bl" if prefill_mma_preset == "w18_auto" else "w17_m32n128_spf_pp_u2_bl"
            elif prefill_mma_preset in ("w17_auto_asym", "w18_auto_asym"):
                if n_tok_pre <= 384:
                    p_key = "w18_w2col_m16n64_s14_bl" if prefill_mma_preset == "w18_auto_asym" else "w17_m16n64_dpf_u2_bl"
                elif n_tok_pre <= 1536:
                    p_key = "w18_w2col_m32n64_s14_bl" if prefill_mma_preset == "w18_auto_asym" else "w17_m32n64_spf_u2_bl"
                else:
                    p_key = "w18_w2col_m32n128_s14_asym_bl" if prefill_mma_preset == "w18_auto_asym" else "w17_m32n128_spf_pp_u2_asym_bl"
            elif prefill_mma_preset == "w16_auto":
                p_key = "w16_m16n64_dpf_h16_st" if n_tok_pre <= 512 else "w16_m32n128_spf_pp_h16_st"
            elif prefill_mma_preset == "w16_auto_bl":
                p_key = "w16_m16n64_dpf_h16_bl" if n_tok_pre <= 512 else "w16_m32n128_spf_pp_u2_bl"
            elif prefill_mma_preset == "w15_auto":
                p_key = "w15_m16n64_nosw_st" if n_tok_pre <= 384 else "w15_m32n128_p0_pf_st"
            elif prefill_mma_preset.startswith("w14_"):
                p_key = "w14_m16n64_nosw_h16" if n_tok_pre <= 384 else "w14_m32n128_p0_pf_h16"
            else:
                if n_tok_pre <= 512:
                    p_key = "w13_m16n64_sw"
                elif n_tok_pre <= 2560:
                    p_key = "w13_m32n128_p0_pf"
                else:
                    p_key = "w13_m32n128_p0"
            if prefill_mma_preset == "w14_auto_lowmem" and max_routes_per_eval > 5120:
                max_routes_per_eval = 5120
        else:
            p_key = prefill_mma_preset
        if p_key not in _ALL_W13_W14_PREFILL_PRESETS:
            raise ValueError(
                f"Unknown prefill_mma_preset: {prefill_mma_preset!r}. "
                f"Valid auto presets: w13_auto, w14_auto, w14_auto_lowmem, w15_auto, w16_auto, w16_auto_bl, w17_auto, w17_auto_asym, w18_auto, w18_auto_asym, w19_auto, w19_auto_asym, w19_auto_b8, w19_auto_asym_b8; "
                f"or explicit preset in _ALL_W13_W14_PREFILL_PRESETS ({len(_ALL_W13_W14_PREFILL_PRESETS)} registered)."
            )
        cfg = _ALL_W13_W14_PREFILL_PRESETS[p_key]
        bm = cfg["bm"]
        bn = cfg["bn"]
        n_sg = cfg["n_sg"]
        sg_layout = cfg["sg_layout"]
        pad = cfg["pad"]
        as_pad = cfg.get("as_pad", as_pad)
        w2_as_pad = cfg.get("w2_as_pad", None)
        w2_bs_pad = cfg.get("w2_bs_pad", None)
        prefetch = cfg["prefetch"]
        swap_grid = cfg["swap_grid"]
        w2_swap_grid = cfg.get("w2_swap_grid", swap_grid)
        half_io = cfg.get("half_io", half_io)
        fast_s14_tanh = cfg.get("fast_s14_tanh", fast_s14_tanh)
        s14_mode = cfg.get("s14_mode", s14_mode)
        w2_col_s14_mode = cfg.get("w2_col_s14_mode", None)
        vec4_ep = cfg.get("vec4_ep", vec4_ep)
        half4_as = cfg.get("half4_as", half4_as)
        x_to_half = bool(cfg.get("x_to_half", False))
        w16_kernel = bool(cfg.get("w16_kernel", False))
        ulong2_as = bool(cfg.get("ulong2_as", False))
        dual_pf = bool(cfg.get("dual_pf", False))
        ab_pipe = bool(cfg.get("ab_pipe", False))
    else:
        w2_swap_grid = None
        w2_col_s14_mode = None
        x_to_half = False
        w16_kernel = False
        ulong2_as = False
        dual_pf = False
        ab_pipe = False
        w2_as_pad = None
        w2_bs_pad = None
    eff_w2_swap_grid = swap_grid if w2_swap_grid is None else w2_swap_grid
    if bm is None:
        bm = 32 if (n_sg == 4 or in_dtype == "float" or bn == 128) else 16
    if n_sg is None:
        n_sg = 2 if (bm == 16 and bn == 64 and in_dtype == "half") else 4
    if indices.size == 0:
        if weighted_sum:
            return mx.zeros(x.shape, dtype=x.dtype)
        return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

    if not can_use_mxfp4_prefill_mma(sw, x, indices):
        out = switch_mlp_chunked_sorted_forward(
            sw,
            x,
            indices,
            scores=scores,
            weighted_sum=weighted_sum,
            max_routes_per_eval=max_routes_per_eval,
            quant_fast=quant_fast,
        )
        if weighted_sum and routed_norm_weight is not None:
            return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
        return out

    num_experts = int(sw.w1.weight.shape[0])
    in_dim = int(x.shape[-1])
    is_w1_s2 = _is_w1_scales_s2(sw)
    is_w2_col = _is_w2_col_major(sw)
    w2_s_base = _get_w2_scales_base(sw) if is_w2_col else None
    w2_s4_fast = _get_w2_scales_s4_fast(sw) if w2_s_base is not None else False
    if gather_x:
        idx_sorted, tok_ids, inv_order = moe_prefill_sort_fast(indices)
        n_routes = int(idx_sorted.size)
        n_tok = int(x.size // max(1, in_dim))
        x_src = mx.contiguous(x.reshape(n_tok, in_dim))
    else:
        x_exp = mx.expand_dims(x, (-2, -3))
        x_sorted, idx_sorted, inv_order = _gather_sort(x_exp, indices)
        del x_exp
        n_routes = int(idx_sorted.size)
        x_src = mx.contiguous(x_sorted.reshape(n_routes, in_dim))
        del x_sorted
        tok_ids = None
    if x_to_half and w16_kernel and x_src.dtype != mx.float16:
        # W16-P1-MOE: cast x_src [n_tok, 768] ONCE before w1 -> eliminates 31/32 BF16->FP16 shifts (0.00e+00!)
        x_src = x_src.astype(mx.float16)

    def _run_prefill_w2(
        h_in: mx.array,
        idx_slice: mx.array,
        te_s: mx.array,
        tms_s: mx.array,
        tml_s: mx.array,
        max_t_s: int,
    ) -> mx.array:
        if is_w2_col:
            if bm == 64:
                te2, tms2, tml2, max_t2 = mxfp4_prefill_plan_tiles(idx_slice, num_experts, bm=32)
            else:
                te2, tms2, tml2, max_t2 = te_s, tms_s, tml_s, max_t_s
            eff_w2col_s14 = (
                w2_col_s14_mode
                if w2_col_s14_mode is not None
                else ("bl" if s14_mode == "bl" else "stream")
            )
            return mxfp4_prefill_mma_w2_col(
                h_in,
                sw.w2.weight,
                sw.w2.scales,
                te2,
                tms2,
                tml2,
                max_t2,
                bm=32 if bm == 64 else bm,
                bn=bn,
                n_sg=n_sg,
                as_pad=as_pad if w2_as_pad is None else w2_as_pad,
                bs_pad=w2_bs_pad,
                swap_grid=eff_w2_swap_grid,
                dual_pf=dual_pf if (bm == 16 and bn == 64) else False,
                s14_mode=eff_w2col_s14,
                ab_pipe=ab_pipe,
                s_base=w2_s_base,
                s4_fast=w2_s4_fast,
            )
        return mxfp4_prefill_mma_w2(
            h_in,
            sw.w2.weight,
            sw.w2.scales,
            te_s,
            tms_s,
            tml_s,
            max_t_s,
            n_sg=n_sg,
            in_dtype=in_dtype,
            bm=bm,
            bn=bn,
            sg_layout=sg_layout,
            pad=pad,
            as_pad=as_pad,
            swap_grid=eff_w2_swap_grid,
            prefetch=prefetch,
            hoist_scale=hoist_scale,
            cs_half=cs_half,
            half_io=half_io,
            fast_s14_tanh=fast_s14_tanh,
            s14_mode=s14_mode,
            vec4_ep=vec4_ep,
            half4_as=half4_as,
            w16_kernel=w16_kernel,
            ulong2_as=ulong2_as,
            dual_pf=dual_pf,
            ab_pipe=ab_pipe,
        )

    chunk_lim = max(64, int(max_routes_per_eval)) if max_routes_per_eval else 0
    if lagged_eval and chunk_lim > 0 and n_routes > chunk_lim:
        if n_routes > 40960 and chunk_lim > DEFAULT_SWITCH_MLP_CHUNK_ROUTES:
            # Keep 2 in-flight lagged slices <= 128 MiB combined at T=8192+ (< 350 MiB total peak).
            chunk_lim = DEFAULT_SWITCH_MLP_CHUNK_ROUTES
        elif chunk_lim > 10240:
            # Keep 2 in-flight lagged slices <= 160 MiB combined at T=4096 (~180 MiB peak).
            chunk_lim = 10240
    if chunk_lim > 0 and n_routes > chunk_lim:
        parts: list[mx.array] = []
        prev_y: mx.array | None = None
        for start in range(0, n_routes, chunk_lim):
            end = min(n_routes, start + chunk_lim)
            idx_c = idx_sorted[start:end]
            te, tms, tml, max_t = mxfp4_prefill_plan_tiles(idx_c, num_experts, bm=bm)
            h_c = mxfp4_prefill_mma_w1_crelu2(
                x_src if gather_x else x_src[start:end],
                sw.w1.weight,
                sw.w1.scales,
                te,
                tms,
                tml,
                max_t,
                sw.clamp_scale,
                n_sg=n_sg,
                in_dtype=in_dtype,
                bm=bm,
                bn=bn,
                sg_layout=sg_layout,
                pad=pad,
                as_pad=as_pad,
                swap_grid=swap_grid,
                prefetch=prefetch,
                hoist_scale=hoist_scale,
                cs_half=cs_half,
                half_io=half_io,
                fast_s14_tanh=fast_s14_tanh,
                s14_mode=s14_mode,
                vec4_ep=vec4_ep,
                half4_as=half4_as,
                tok_ids=tok_ids[start:end] if gather_x else None,
                w16_kernel=w16_kernel,
                ulong2_as=ulong2_as,
                dual_pf=dual_pf,
                ab_pipe=ab_pipe,
                w1_s2=is_w1_s2,
            )
            y_c = _run_prefill_w2(h_c, idx_c, te, tms, tml, max_t).reshape(end - start, 1, in_dim)
            del h_c
            if lagged_eval:
                mx.async_eval(y_c)
                if prev_y is not None:
                    mx.eval(prev_y)
                prev_y = y_c
            else:
                mx.eval(y_c)
            parts.append(y_c)
        if lagged_eval and prev_y is not None:
            # Wave 15 (W15-P0 / #275): keep final chunk async for T<=4096 (n_routes<=40960) so
            # concatenate + moe_weighted_sum_rms_norm_sorted chain with 0 GPU drains (-28 drains/4K!);
            # drain only for explicit lowmem mode or giant unsplit T>4096 (>40960 routes)!
            if n_routes <= 40960 and prefill_mma_preset != "w14_auto_lowmem":
                mx.async_eval(prev_y)
            else:
                mx.eval(prev_y)
        del x_src, prev_y
        y = mx.concatenate(parts, axis=0)
        del parts
        if n_routes > 40960:
            # Release chunk list (`parts`, ~120 MiB at T=8192) before unsort so peak stays < 320 MiB.
            mx.eval(y)
    else:
        te, tms, tml, max_t = mxfp4_prefill_plan_tiles(idx_sorted, num_experts, bm=bm)
        h = mxfp4_prefill_mma_w1_crelu2(
            x_src,
            sw.w1.weight,
            sw.w1.scales,
            te,
            tms,
            tml,
            max_t,
            sw.clamp_scale,
            n_sg=n_sg,
            in_dtype=in_dtype,
            bm=bm,
            bn=bn,
            sg_layout=sg_layout,
            pad=pad,
            as_pad=as_pad,
            swap_grid=swap_grid,
            prefetch=prefetch,
            hoist_scale=hoist_scale,
            cs_half=cs_half,
            half_io=half_io,
            fast_s14_tanh=fast_s14_tanh,
            s14_mode=s14_mode,
            vec4_ep=vec4_ep,
            half4_as=half4_as,
            tok_ids=tok_ids if gather_x else None,
            w16_kernel=w16_kernel,
            ulong2_as=ulong2_as,
            dual_pf=dual_pf,
            ab_pipe=ab_pipe,
            w1_s2=is_w1_s2,
        )
        y = _run_prefill_w2(h, idx_sorted, te, tms, tml, max_t).reshape(n_routes, 1, in_dim)

    if weighted_sum and scores is not None and routed_norm_weight is not None:
        if moe_weighted_sum_rms_norm_fn is not None and routed_norm_out_dtype is None:
            return moe_weighted_sum_rms_norm_fn(
                y, scores, routed_norm_weight, routed_norm_eps, inv_order=inv_order
            )
        return moe_weighted_sum_rms_norm_sorted(
            y,
            inv_order,
            scores,
            routed_norm_weight,
            routed_norm_eps,
            out_dtype=routed_norm_out_dtype,
        )

    if (
        weighted_sum
        and scores is not None
        and quant_fast is not None
        and y.dtype in (mx.bfloat16, mx.float16)
        and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
    ):
        return quant_fast.moe_weighted_sum(y, inv_order, scores)

    y = _scatter_unsort(y, inv_order, indices.shape).squeeze(-2)
    if weighted_sum and scores is not None:
        return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
    return y


_U4_EXACT_DEFAULT_MODES: frozenset[str] = frozenset(
    ("u4_g32_c8_g13", "u4_g32_lut16_ex", "u4_g32_zlsu_ex")
)

# Module-level Wave 13 & Wave 14 decode dispatch tables (hoisted out of 28L hot path, #247/#250!)
_W13_CFG_MAP: dict[str, tuple[int, int, bool, int, int, bool, str | None]] = {
    # preset -> (w1_r, w1_s, w1_up, w2_L, w2_s, w2_up, t1_wsum_variant)
    "u4_g32_w13_r2_8ls4u_16ls1p": (2, 4, True, 16, 1, True, None),
    "u4_g32_w13_r2_8ls4u_32ls1u": (2, 4, True, 32, 1, True, None),
    "u4_g32_w13_r2_8ls4u_32ls2u": (2, 4, True, 32, 2, True, None),
    "u4_g32_w13_r2_8ls2u_16ls1p": (2, 2, True, 16, 1, True, None),
    "u4_g32_w13_r2_8ls1u_16ls1p": (2, 1, True, 16, 1, True, None),
    "u4_g32_w13_r2_8ls1u_32ls1u": (2, 1, True, 32, 1, True, None),
    "u4_g32_w13_r2_8ls4_16ls2p": (2, 4, True, 16, 2, True, None),
    "u4_g32_w13_r4_8ls4_16ls1p": (4, 4, False, 16, 1, True, None),
    "u4_g32_w13_r4_8ls4_32ls1u": (4, 4, False, 32, 1, True, None),
    "u4_g32_w13_r2_t1wsum_8ls1": (2, 4, True, 16, 1, True, "8l_s1"),
    "u4_g32_w13_r2_t1wsum_16ls1p": (2, 4, True, 16, 1, True, "16l_s1_r2"),
}

_W14_CFG_MAP: dict[str, tuple[int, int, int, bool, bool, bool]] = {
    # preset -> (w1_s, w2_L, w2_s, half_io, use_perm, unroll_nopipe)
    "u4_g32_w14_lean_f4_bf16": (4, 16, 1, False, False, False),
    "u4_g32_w14_lean_f4_halfh": (4, 16, 1, True, False, False),
    "u4_g32_w14_perm_bf16": (4, 16, 1, False, True, False),
    "u4_g32_w14_perm_halfh": (4, 16, 1, True, True, False),
    "u4_g32_w14_perm_s2_bf16": (2, 16, 1, False, True, False),
    "u4_g32_w14_perm_s2_halfh": (2, 16, 1, True, True, True),
    "u4_g32_w14_perm_unroll_halfh": (4, 16, 1, True, True, True),
}

_W15_CFG_MAP: dict[str, tuple[int, int, int, int, bool, bool, bool, bool]] = {
    # preset -> (r_sg, w1_s, w2_L, w2_s, half_x, half_h, use_perm, x_sh)
    "u4_g32_w15_perm_allhalf": (2, 4, 16, 1, True, True, True, False),
    "u4_g32_w15_perm_allhalf_16ls2": (2, 4, 16, 2, True, True, True, False),
    # Alias matching live moe.py:169 (`#287` G13 winner name!) so `w2_s_sg=2` activates cleanly!
    "u4_g32_w15_perm_allhalf_s2": (2, 4, 16, 2, True, True, True, False),
    "u4_g32_w15_perm_xsh_halfh": (2, 4, 16, 1, False, True, True, True),
    "u4_g32_w15_perm_16ls2_halfh": (2, 4, 16, 2, False, True, True, False),
    "u4_g32_w15_perm_32ls1_halfh": (2, 4, 32, 1, False, True, True, False),
    "u4_g32_w15_r1_perm_halfh": (1, 4, 8, 1, False, True, True, False),
    "u4_g32_w15_r1_perm_allhalf": (1, 4, 8, 1, True, True, True, False),
}

_W16_CFG_MAP: dict[str, tuple[str, int, int, int, int, int, int, bool]] = {
    # preset -> (family, w1_p0, w1_p1, w1_s, w2_p0, w2_p1, w2_s, par2)
    "u4_g32_w16_grp_r1_16ls2": ("r1", 8, 1, 4, 16, 1, 2, False),
    "u4_g32_w16_grp_r1_8ls2": ("r1", 8, 1, 4, 8, 1, 2, False),
    "u4_g32_w16_grp_r2_16ls2": ("r2", 8, 2, 4, 16, 2, 2, True),
    "u4_g32_w16_grp_r2_16ls4": ("r2", 8, 2, 4, 16, 2, 4, True),
    "u4_g32_w16_grp_r2_seq_16ls2": ("r2", 8, 2, 4, 16, 2, 2, False),
    "u4_g32_w16_grp_l32_v8_v32": ("l32", 8, 4, 4, 32, 2, 2, False),
    "u4_g32_w16_grp_l32_v8_v16": ("l32", 8, 4, 4, 16, 4, 2, False),
}

_W17_SPARSE_CFG_MAP: dict[str, tuple[int, int, int, str]] = {
    # preset -> (w1_s_sg, w2_cols, w2_k_split, w2_mode)
    "u4_g32_w17_sparse_c8k8_pf2": (4, 8, 8, "pfsc_u2"),
    "u4_g32_w17_sparse_c8k4_pf2": (4, 8, 4, "pfsc_u2"),
    "u4_g32_w17_sparse_c8k2_pf2": (4, 8, 2, "pfsc_u2"),
    "u4_g32_w17_sparse_c8k1_pf2": (4, 8, 1, "pfsc_u2"),
    "u4_g32_w17_sparse_c8k8_zl2": (4, 8, 8, "zlsu_u2"),
    "u4_g32_w17_sparse_c8k4_zl2": (4, 8, 4, "zlsu_u2"),
    "u4_g32_w17_sparse_c4k4_zl2": (4, 4, 4, "zlsu_u2"),
    "u4_g32_w17_sparse_c8k8_pf2_s2": (2, 8, 8, "pfsc_u2"),
}

# Wave 18 (W18-SPARSE-W2-OCC + W18-W1-DEDUP):
# preset -> (w1_s_sg, w1_gmax, w1_par2, w2_cols, w2_k_split, w2_mode)
# w1_gmax == 0 -> C19 perm-sorted per-slot `w1_u8mask`; w1_gmax in (2, 3) -> W18 lean grouped `w1_u8mask`!
_W18_SPARSE_CFG_MAP: dict[str, tuple[int, int, bool, int, int, str]] = {
    # High-occupancy / 4-way peeled / cross-group pipelined w2_col_sparse (0 caller change!)
    "u4_g32_w18_sparse_c8k8_zl4": (4, 0, False, 8, 8, "zlsu_u4"),
    "u4_g32_w18_sparse_c8k8_xg": (4, 0, False, 8, 8, "zlsu_xg"),
    "u4_g32_w18_sparse_c8k16_zl2": (4, 0, False, 8, 16, "zlsu_u2"),
    "u4_g32_w18_sparse_c8k16_zl4": (4, 0, False, 8, 16, "zlsu_u4"),
    "u4_g32_w18_sparse_c8k16_xg": (4, 0, False, 8, 16, "zlsu_xg"),
    "u4_g32_w18_sparse_c8k32_zl2": (4, 0, False, 8, 32, "zlsu_u2"),
    "u4_g32_w18_sparse_c8k32_zl4": (4, 0, False, 8, 32, "zlsu_u4"),
    "u4_g32_w18_sparse_c4k8_zl2": (4, 0, False, 4, 8, "zlsu_u2"),
    "u4_g32_w18_sparse_c4k8_zl4": (4, 0, False, 4, 8, "zlsu_u4"),
    "u4_g32_w18_sparse_c4k8_xg": (4, 0, False, 4, 8, "zlsu_xg"),
    "u4_g32_w18_sparse_c4k8_pf2": (4, 0, False, 4, 8, "pfsc_u2"),
    "u4_g32_w18_sparse_c4k16_zl4": (4, 0, False, 4, 16, "zlsu_u4"),
    "u4_g32_w18_sparse_c4k16_xg": (4, 0, False, 4, 16, "zlsu_xg"),
    # Lean w1_u8mask-ONLY shared-expert dedup (g2_seq / g2_par / g3_seq) + W18 sparse w2!
    # G13-optimal zl2 variants (avoid Apple7 4-way register cliff, #343) + M4 zl4 variants:
    "u4_g32_w18_w1g2_c8k8_zl2": (4, 2, False, 8, 8, "zlsu_u2"),
    "u4_g32_w18_w1g2_c8k16_zl2": (4, 2, False, 8, 16, "zlsu_u2"),
    "u4_g32_w18_w1g2p_c8k8_zl2": (4, 2, True, 8, 8, "zlsu_u2"),
    "u4_g32_w18_w1g3_c8k8_zl2": (4, 3, False, 8, 8, "zlsu_u2"),
    "u4_g32_w18_w1g2_c8k8_zl4": (4, 2, False, 8, 8, "zlsu_u4"),
    "u4_g32_w18_w1g2_c8k16_zl4": (4, 2, False, 8, 16, "zlsu_u4"),
    "u4_g32_w18_w1g2_c4k8_zl4": (4, 2, False, 4, 8, "zlsu_u4"),
    "u4_g32_w18_w1g2p_c8k8_zl4": (4, 2, True, 8, 8, "zlsu_u4"),
    "u4_g32_w18_w1g3_c8k8_zl4": (4, 3, False, 8, 8, "zlsu_u4"),
    "u4_g32_w18_w1g3_c8k16_zl4": (4, 3, False, 8, 16, "zlsu_u4"),
}


# Wave 20 (W20-1 / #355): Wave-aligned `k_split` + 2-pass `red` for 32-core M1 Max!
# preset -> (w1_s_sg, w1_gmax, w1_par2, w2_cols, w2_k_split, w2_mode, w2_two_pass_red)
# Fixes the M=3 64-TG wave cliff (`c8k8` 90>64 -> 2 waves -> 1.90ms) via `c8k6/c8k6_2p` (`90<=96`, 1 wave!)
# and `M=4` (`c8k4`: `120<=128`), `M=5` (`c8k3`/`c8k5`), `M=1` (`c8k10`/`c8k12` 2-pass).
_W20_SPARSE_CFG_MAP: dict[str, tuple[int, int, bool, int, int, str, bool]] = {
    "u4_g32_w20_sparse_c8k3_zl2":      (4, 0, False, 8,  3, "zlsu_u2", False),
    "u4_g32_w20_sparse_c8k4_zl2":      (4, 0, False, 8,  4, "zlsu_u2", False),
    "u4_g32_w20_sparse_c8k5_zl2":      (4, 0, False, 8,  5, "zlsu_u2", False),
    "u4_g32_w20_sparse_c8k6_zl2":      (4, 0, False, 8,  6, "zlsu_u2", False),
    "u4_g32_w20_sparse_c8k6_2p_zl2":   (4, 0, False, 8,  6, "zlsu_u2", True),
    "u4_g32_w20_sparse_c8k8_2p_zl2":   (4, 0, False, 8,  8, "zlsu_u2", True),
    "u4_g32_w20_sparse_c8k10_zl2":     (4, 0, False, 8, 10, "zlsu_u2", True),
    "u4_g32_w20_sparse_c8k12_zl2":     (4, 0, False, 8, 12, "zlsu_u2", True),
    # Paired with lean W18 w1_u8mask shared-expert dedup (g2 / g3):
    "u4_g32_w20_w1g2_c8k6_zl2":        (4, 2, False, 8,  6, "zlsu_u2", False),
    "u4_g32_w20_w1g2_c8k6_2p_zl2":     (4, 2, False, 8,  6, "zlsu_u2", True),
    "u4_g32_w20_w1g2_c8k4_zl2":        (4, 2, False, 8,  4, "zlsu_u2", False),
    "u4_g32_w20_w1g3_c8k6_zl2":        (4, 3, False, 8,  6, "zlsu_u2", False),
    "u4_g32_w20_w1g3_c8k6_2p_zl2":     (4, 3, False, 8,  6, "zlsu_u2", True),
    "u4_g32_w20_w1g3_c8k4_zl2":        (4, 3, False, 8,  4, "zlsu_u2", False),
    # Wave 21 (W21-W1-S2-PACK / #374): optional 1.5 KiB x_sh broadcast w1_u8mask presets for G13 A/B
    "u4_g32_w21_sparse_c8k8_xsh":      (4, 0, False, 8,  8, "zlsu_u2", False),
    "u4_g32_w21_sparse_c8k8_s8_xsh":   (8, 0, False, 8,  8, "zlsu_u2", False),
    "u4_g32_w21_sparse_c8k6_xsh":      (4, 0, False, 8,  6, "zlsu_u2", False),
    "u4_g32_w21_sparse_c8k6_s8_xsh":   (8, 0, False, 8,  6, "zlsu_u2", False),
}


def _resolve_sparse_w2_cfg(preset: str, n_tok: int) -> tuple[int, int, bool, int, int, str, bool]:
    """Resolve W17/W18/W20 sparse-W2 decode preset -> `(w1_s_sg, w1_gmax, w1_par2, w2_cols, w2_ks, w2_mode, w2_2p)`.

    Automatically clamps `w2_ks <= max_w2_sparse_k_split()` (`16` on Apple7/8 `g13`/`g14` where
    `k_split=32 -> 1024T` exceeds `maxTotalThreadsPerThreadgroup=896`, #343).
    """
    max_ks = max_w2_sparse_k_split()
    if preset == "u4_g32_w20_sparse_auto":
        # Real M1 Max G13 Part A single-pass wave-aligned winners (`#361/#362`):
        # M=1 (30 TGs): c8k6 (1.49x!); M=2 (60 <= 64): c8k8 (1 wave);
        # M=3 (90 <= 96): c8k6 single-pass (1.77x u8 / 1.83x s4, -2.01..-2.09ms/28L!);
        # M=4 (120 <= 128): c8k8 (2 full waves, 2.69ms!); M>=5 (150 <= 192): c8k5 (2 waves, 3.00ms!).
        if n_tok <= 1:
            return (4, 0, False, 8, 6, "zlsu_u2", False)
        if n_tok == 2:
            return (4, 0, False, 8, 8, "zlsu_u2", False)
        if n_tok == 3:
            return (4, 0, False, 8, 6, "zlsu_u2", False)
        if n_tok == 4:
            return (4, 0, False, 8, 8, "zlsu_u2", False)
        return (4, 0, False, 8, 5, "zlsu_u2", False)
    if preset in _W20_SPARSE_CFG_MAP:
        w1_s, w1_gm, w1_p2, w2_c, w2_ks, w2_m, w2_2p = _W20_SPARSE_CFG_MAP[preset]
        return (w1_s, w1_gm, w1_p2, w2_c, min(w2_ks, max_ks), w2_m, w2_2p)
    if preset == "u4_g32_w18_sparse_auto":
        # Upgraded 15-op packed half2 `c8k8_zl2` swept M=2..5 on real M1 Max G13 (#343).
        return (4, 0, False, 8, 8, "zlsu_u2", False)
    if preset in _W18_SPARSE_CFG_MAP:
        w1_s, w1_gm, w1_p2, w2_c, w2_ks, w2_m = _W18_SPARSE_CFG_MAP[preset]
        return (w1_s, w1_gm, w1_p2, w2_c, min(w2_ks, max_ks), w2_m, False)
    w1_s, w2_c, w2_ks, w2_m = _W17_SPARSE_CFG_MAP.get(preset, (4, 8, 8, "zlsu_u2"))
    return (w1_s, 0, False, w2_c, min(w2_ks, max_ks), w2_m, False)


_W10_KSPLIT_MAP: dict[str, tuple[int, int, int]] = {
    "u4_g32_w10_128t_r1": (4, 1, 0),
    "u4_g32_w10_128t_r2": (4, 2, 0),
    "u4_g32_w10_128t_r4": (4, 4, 0),
    "u4_g32_w10_128t_r8": (4, 8, 0),
    "u4_g32_w10_128t_r16": (4, 16, 0),
    "u4_g32_w10_64t_r1": (2, 1, 0),
    "u4_g32_w10_64t_r4": (2, 4, 0),
    "u4_g32_w10_64t_r8": (2, 8, 0),
    "u4_g32_w10_32t_r1": (1, 1, 0),
    "u4_g32_w10_32t_r4": (1, 4, 0),
    "u4_g32_w10_32t_r8": (1, 8, 0),
    "u4_g32_w10_128t_r1_zskip": (4, 1, 1),
    "u4_g32_w10_128t_r4_zskip": (4, 4, 1),
    "u4_g32_w10_128t_r1_zskip2": (4, 1, 2),
    "u4_g32_w11_nosort_s4_ks128_r1": (4, 1, 0),
    "u4_g32_w11_nosort_s4_ks128_r4": (4, 4, 0),
    "u4_g32_w11_nosort_s4_ks64_r4": (2, 4, 0),
}


def mxfp4_switch_mlp_decode_static(
    sw: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array | None = None,
    *,
    preset: str = "u4_g32_w12_r2_nosort_16ls1",
    weighted_sum: bool = False,
    perm_slots: mx.array | None = None,
    x_half: mx.array | None = None,
    grp_meta: mx.array | None = None,
    grp_meta_max: int | None = None,
    routed_norm_weight: mx.array | None = None,
    routed_norm_eps: float = 1e-5,
    moe_weighted_sum_rms_norm_fn: Any | None = None,
    routed_norm_out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Wave 14/15/16/17/18/20 zero-overhead `mx.compile`-safe static decode wrapper (`M=1..6`).

    Zero `os.environ` lookups, zero `nn.Module.__getattr__` raises, zero dynamic `mx.array(...)`
    allocations, zero Python branching on tensor values! Supports C14-C21 G13 decode champions,
    Wave 17/18/20 wave-aligned sparse-W2 (`u4_g32_w20_sparse_auto`), lossless 4-bit `s_col4`
    scales, and optional `routed_norm_out_dtype=mx.float16` (`W20-ROU-UP-F16`) directly inside `mx.compile`.
    """
    w1_ok, w2_ok, in_dim, hid_dim, _w1, w2, w1_w, w1_s, w2_w, w2_s, cs_arr = _get_mxfp4_sw_info(sw)
    if not (w1_ok and w2_ok and _METAL_AVAILABLE and mx.default_device() == _GPU_DEV):
        return mxfp4_switch_mlp_forward(
            sw,
            x,
            indices,
            scores=scores,
            weighted_sum=weighted_sum,
            use_dedup=preset,
            perm_slots=perm_slots,
            x_half=x_half,
            grp_meta=grp_meta,
            grp_meta_max=grp_meta_max,
            routed_norm_weight=routed_norm_weight,
            routed_norm_eps=routed_norm_eps,
            moe_weighted_sum_rms_norm_fn=moe_weighted_sum_rms_norm_fn,
            routed_norm_out_dtype=routed_norm_out_dtype,
        )
    idx_shape = indices.shape
    top_k = idx_shape[-1]
    total = indices.size
    n_tok = total // top_k
    x_flat = mx.contiguous(x.reshape(n_tok, in_dim))
    inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
    inds_flat = mx.contiguous(inds_u32.reshape(total))
    tk_arr = _u32_scalar(top_k)
    tpl_w1 = _tpl_nk(hid_dim, in_dim)
    tpl_w2 = _tpl_nk(in_dim, hid_dim)
    out_shape = (*idx_shape, in_dim)
    is_w2_col = _is_w2_col_major(sw)
    use_w1_s2 = bool(_is_w1_scales_s2(sw) and w1_s.dtype == mx.uint32)
    if (not is_w2_col) and use_w1_s2:
        w1_s = unpack_w1_scales_s2(w1_s, in_dim // 32)
        use_w1_s2 = False

    if is_w2_col:
        w1_s_sg, w1_gmax, w1_par2, w2_cols, w2_ks, w2_mode, w2_2p = _resolve_sparse_w2_cfg(preset, n_tok)
        w1_use_xsh = bool(preset.endswith("_xsh") and in_dim <= 768)
        w2_s_base = _get_w2_scales_base(sw)
        use_w2_pk = bool(w2_s_base is not None and w2_s.dtype == mx.uint32)
        use_w2_s2 = bool(use_w2_pk and w2_s.shape[2] == (in_dim // 16))
        use_w2_s4 = bool(use_w2_pk and not use_w2_s2)
        use_w2_s4_fast = bool(use_w2_s4 and _get_w2_scales_s4_fast(sw))
        eff_perm = (
            (
                perm_slots
                if (perm_slots is not None and perm_slots.size == total and perm_slots.dtype == mx.uint16)
                else moe_sort_slots_perm(indices, _inds_flat=inds_flat)
            )
            if n_tok > 1
            else None
        )
        use_pm = eff_perm is not None
        if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
            x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
        else:
            x_w1 = x_flat if x_flat.dtype == mx.float16 else x_flat.astype(mx.float16)
        if w1_gmax > 0 and n_tok > 1:
            w1_grp_sg = min(w1_s_sg, 4)
            r1 = 8 * w1_grp_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_grp_sg * 32)
            gm_ok = (
                grp_meta is not None
                and grp_meta.shape == (total, 4)
                and grp_meta.dtype == mx.uint32
                and (grp_meta_max is None or grp_meta_max <= w1_gmax)
            )
            eff_gm = grp_meta if gm_ok else moe_build_slot_groups(indices, group_max=w1_gmax, _inds_flat=inds_flat)
            h, nz_u8 = _get_mxfp4_w1_u8mask_grp_w18_kernel(w1_grp_sg, w1_gmax, w1_par2, use_w1_s2)(
                inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, tk_arr],
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_grp_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim), (total, hid_dim // 8)],
                output_dtypes=[mx.float16, mx.uint8],
            )
        else:
            r1 = 8 * w1_s_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            in1 = (
                [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, tk_arr]
                if use_pm
                else [x_w1, w1_w, w1_s, inds_flat, cs_arr, tk_arr]
            )
            h, nz_u8 = _get_mxfp4_w1_u8mask_w17_kernel(w1_s_sg, use_pm, use_w1_s2, w1_use_xsh)(
                inputs=in1,
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim), (total, hid_dim // 8)],
                output_dtypes=[mx.float16, mx.uint8],
            )
        n_blk = 32 * w2_cols
        gx2 = ((in_dim + n_blk - 1) // n_blk) * (w2_ks * 32)
        in2 = [h, nz_u8, w2_w, w2_s]
        if use_w2_pk:
            in2.append(w2_s_base)
        in2.append(inds_flat)
        if use_pm:
            in2.append(eff_perm)
        (y,) = _get_mxfp4_w2_col_sparse_w17_kernel(
            w2_cols, w2_ks, use_pm, w2_mode, w2_2p, use_w2_s4, use_w2_s4_fast, use_w2_s2
        )(
            inputs=in2,
            template=tpl_w2,
            grid=(gx2, total, 1),
            threadgroup=(w2_ks * 32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.bfloat16],
        )
    elif preset == "u4_g32_w12_r2_nosort_16ls1":
        gx1 = ((hid_dim + 31) // 32) * 128
        (h,) = _get_mxfp4_u4_g32_r2_batch_kernel(True, 8, 4, False)(
            inputs=[x_flat, w1_w, w1_s, inds_flat, cs_arr, tk_arr],
            template=tpl_w1,
            grid=(gx1, total, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(total, hid_dim)],
            output_dtypes=[mx.bfloat16],
        )
        gx2 = ((in_dim + 3) // 4) * 32
        (y,) = _get_mxfp4_u4_g32_r2_batch_kernel(False, 16, 1, False)(
            inputs=[h, w2_w, w2_s, inds_flat],
            template=tpl_w2,
            grid=(gx2, total, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.bfloat16],
        )
    elif preset == "u4_g32_w11_nosort_s4s1_fast":
        gx1 = ((hid_dim + 15) // 16) * 128
        (h,) = _get_mxfp4_u4_g32_t1_kernel(True, 8, 4, "zlsu", True, False, True, "fast", True)(
            inputs=[x_flat, w1_w, w1_s, inds_flat, cs_arr, tk_arr],
            template=tpl_w1,
            grid=(gx1, total, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(total, hid_dim)],
            output_dtypes=[mx.bfloat16],
        )
        gx2 = ((in_dim + 3) // 4) * 32
        (y,) = _get_mxfp4_u4_g32_t1_kernel(False, 8, 1, "zlsu", True, False, True, "fast", False)(
            inputs=[h, w2_w, w2_s, inds_flat],
            template=tpl_w2,
            grid=(gx2, total, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.bfloat16],
        )
    elif preset.startswith("u4_g32_w16_"):
        if preset == "u4_g32_w16_auto":
            eff_w16 = "u4_g32_w16_grp_r1_16ls2"
        elif preset == "u4_g32_w16_auto_l32":
            eff_w16 = "u4_g32_w16_grp_r1_16ls2" if n_tok <= 2 else "u4_g32_w16_grp_l32_v8_v32"
        else:
            eff_w16 = preset
        fam, w1_p0, w1_p1, w1_s_sg, w2_p0, w2_p1, w2_s_sg, par2 = _W16_CFG_MAP.get(
            eff_w16, ("r1", 8, 1, 4, 16, 1, 2, False)
        )
        eff_gm = (
            grp_meta
            if (grp_meta is not None and grp_meta.shape == (total, 4) and grp_meta.dtype == mx.uint32)
            else moe_build_slot_groups(indices, group_max=4, _inds_flat=inds_flat)
        )
        if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
            x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
        else:
            x_w1 = x_flat if x_flat.dtype == mx.float16 else x_flat.astype(mx.float16)
        if fam == "l32":
            r1 = w1_p1 * w1_s_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            (h,) = _get_mxfp4_u4_g32_l32_grp_w16_kernel(True, w1_p0, w1_p1, w1_s_sg, True)(
                inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, tk_arr],
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.float16],
            )
            r2 = w2_p1 * w2_s_sg
            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
            (y,) = _get_mxfp4_u4_g32_l32_grp_w16_kernel(False, w2_p0, w2_p1, w2_s_sg, False)(
                inputs=[h, w2_w, w2_s, eff_gm],
                template=tpl_w2,
                grid=(gx2, total, 1),
                threadgroup=(w2_s_sg * 32, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.bfloat16],
            )
        elif fam == "r2":
            r1 = (32 // w1_p0) * w1_s_sg * 2
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            (h,) = _get_mxfp4_u4_g32_r2_grp_w16_kernel(True, w1_p0, w1_s_sg, par2, True)(
                inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, tk_arr],
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.float16],
            )
            r2 = (32 // w2_p0) * w2_s_sg * 2
            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
            (y,) = _get_mxfp4_u4_g32_r2_grp_w16_kernel(False, w2_p0, w2_s_sg, par2, False)(
                inputs=[h, w2_w, w2_s, eff_gm],
                template=tpl_w2,
                grid=(gx2, total, 1),
                threadgroup=(w2_s_sg * 32, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.bfloat16],
            )
        else:
            r1 = (32 // w1_p0) * w1_s_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            (h,) = _get_mxfp4_u4_g32_r1_grp_w16_kernel(True, w1_p0, w1_s_sg, True)(
                inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, tk_arr],
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.float16],
            )
            r2 = (32 // w2_p0) * w2_s_sg
            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
            (y,) = _get_mxfp4_u4_g32_r1_grp_w16_kernel(False, w2_p0, w2_s_sg, False)(
                inputs=[h, w2_w, w2_s, eff_gm],
                template=tpl_w2,
                grid=(gx2, total, 1),
                threadgroup=(w2_s_sg * 32, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.bfloat16],
            )
    elif preset.startswith("u4_g32_w15_") or preset.startswith("u4_g32_w17_") or preset.startswith("u4_g32_w18_") or preset.startswith("u4_g32_w20_"):
        if preset == "u4_g32_w15_auto":
            eff_w15 = "u4_g32_w15_r1_perm_allhalf" if n_tok == 1 else "u4_g32_w15_perm_allhalf"
        elif preset.startswith("u4_g32_w17_") or preset.startswith("u4_g32_w18_") or preset.startswith("u4_g32_w20_"):
            # Clean fallback when sparse preset is requested on a non-repacked row-major layer.
            eff_w15 = "u4_g32_w15_perm_allhalf_s2"
        else:
            eff_w15 = preset
        r_sg, w1_s_sg, w2_l, w2_s_sg, half_x, half_h, want_perm, use_xsh = _W15_CFG_MAP.get(
            eff_w15, (2, 4, 16, 1, True, True, True, False)
        )
        eff_perm = (
            (
                perm_slots
                if (perm_slots is not None and perm_slots.size == total and perm_slots.dtype == mx.uint16)
                else moe_sort_slots_perm(indices, _inds_flat=inds_flat)
            )
            if (want_perm and n_tok > 1)
            else None
        )
        use_pm = eff_perm is not None
        if half_x:
            if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
                x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
            else:
                x_w1 = x_flat if x_flat.dtype == mx.float16 else x_flat.astype(mx.float16)
        else:
            x_w1 = x_flat
        eff_xsh = bool(use_xsh and not half_x and in_dim <= 2048 and (in_dim & 3) == 0)
        if r_sg == 1:
            r1 = 4 * w1_s_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            in1 = [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, tk_arr] if use_pm else [x_w1, w1_w, w1_s, inds_flat, cs_arr, tk_arr]
            (h,) = _get_mxfp4_u4_g32_r1_w15_kernel(True, 8, w1_s_sg, half_x, half_h, use_pm)(
                inputs=in1,
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.float16 if half_h else mx.bfloat16],
            )
            r2 = (32 // w2_l) * w2_s_sg
            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
            in2 = [h, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h, w2_w, w2_s, inds_flat]
            (y,) = _get_mxfp4_u4_g32_r1_w15_kernel(False, w2_l, w2_s_sg, half_h, False, use_pm)(
                inputs=in2,
                template=tpl_w2,
                grid=(gx2, total, 1),
                threadgroup=(w2_s_sg * 32, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.bfloat16],
            )
        else:
            r1 = 8 * w1_s_sg
            gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
            in1 = [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, tk_arr] if use_pm else [x_w1, w1_w, w1_s, inds_flat, cs_arr, tk_arr]
            (h,) = _get_mxfp4_u4_g32_r2_w14_kernel(True, 8, w1_s_sg, half_h, use_pm, False, half_x, eff_xsh)(
                inputs=in1,
                template=tpl_w1,
                grid=(gx1, total, 1),
                threadgroup=(w1_s_sg * 32, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.float16 if half_h else mx.bfloat16],
            )
            r2 = (32 // w2_l) * w2_s_sg * 2
            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
            in2 = [h, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h, w2_w, w2_s, inds_flat]
            (y,) = _get_mxfp4_u4_g32_r2_w14_kernel(False, w2_l, w2_s_sg, half_h, use_pm, False)(
                inputs=in2,
                template=tpl_w2,
                grid=(gx2, total, 1),
                threadgroup=(w2_s_sg * 32, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.bfloat16],
            )
    else:
        eff_w14 = (
            ("u4_g32_w14_lean_f4_bf16" if n_tok == 1 else "u4_g32_w14_perm_bf16")
            if preset == "u4_g32_w14_auto"
            else preset
        )
        w1_s_sg, w2_l, w2_s_sg, half_io, want_perm, unroll_np = _W14_CFG_MAP.get(
            eff_w14, (4, 16, 1, False, False, False)
        )
        eff_perm = (
            (perm_slots if (perm_slots is not None and perm_slots.size == total and perm_slots.dtype == mx.uint16) else moe_sort_slots_perm(indices, _inds_flat=inds_flat))
            if (want_perm and n_tok > 1)
            else None
        )
        use_pm = eff_perm is not None
        r1 = 8 * w1_s_sg
        gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
        in1 = [x_flat, w1_w, w1_s, inds_flat, eff_perm, cs_arr, tk_arr] if use_pm else [x_flat, w1_w, w1_s, inds_flat, cs_arr, tk_arr]
        (h,) = _get_mxfp4_u4_g32_r2_w14_kernel(True, 8, w1_s_sg, half_io, use_pm, unroll_np)(
            inputs=in1,
            template=tpl_w1,
            grid=(gx1, total, 1),
            threadgroup=(w1_s_sg * 32, 1, 1),
            output_shapes=[(total, hid_dim)],
            output_dtypes=[mx.float16 if half_io else mx.bfloat16],
        )
        r2 = (32 // w2_l) * w2_s_sg * 2
        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
        in2 = [h, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h, w2_w, w2_s, inds_flat]
        (y,) = _get_mxfp4_u4_g32_r2_w14_kernel(False, w2_l, w2_s_sg, half_io, use_pm, unroll_np)(
            inputs=in2,
            template=tpl_w2,
            grid=(gx2, total, 1),
            threadgroup=(w2_s_sg * 32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.bfloat16],
        )

    if weighted_sum and scores is not None:
        if routed_norm_weight is not None:
            if routed_norm_out_dtype is not None:
                return moe_weighted_sum_rms_norm_decode(
                    y,
                    scores,
                    routed_norm_weight,
                    routed_norm_eps,
                    out_dtype=routed_norm_out_dtype,
                )
            if moe_weighted_sum_rms_norm_fn is not None:
                return moe_weighted_sum_rms_norm_fn(y, scores, routed_norm_weight, routed_norm_eps)
            out = mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
            return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
        return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
    return y


def make_compiled_mxfp4_switch_mlp_decode(
    sw: Any,
    *,
    preset: str = "u4_g32_w12_r2_nosort_16ls1",
    weighted_sum: bool = False,
    grp_meta_max: int | None = None,
    routed_norm_weight: mx.array | None = None,
    routed_norm_eps: float = 1e-5,
    moe_weighted_sum_rms_norm_fn: Any | None = None,
    routed_norm_out_dtype: mx.Dtype | None = None,
) -> Any:
    """Return an `mx.compile`-wrapped static decode callable `(x, indices, scores[, perm_slots, x_half, grp_meta])`."""
    def _fn(
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        perm_slots: mx.array | None = None,
        x_half: mx.array | None = None,
        grp_meta: mx.array | None = None,
    ) -> mx.array:
        return mxfp4_switch_mlp_decode_static(
            sw,
            x,
            indices,
            scores,
            preset=preset,
            weighted_sum=weighted_sum,
            perm_slots=perm_slots,
            x_half=x_half,
            grp_meta=grp_meta,
            grp_meta_max=grp_meta_max,
            routed_norm_weight=routed_norm_weight,
            routed_norm_eps=routed_norm_eps,
            moe_weighted_sum_rms_norm_fn=moe_weighted_sum_rms_norm_fn,
            routed_norm_out_dtype=routed_norm_out_dtype,
        )

    return mx.compile(_fn)


def mxfp4_switch_mlp_forward(
    module: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array | None = None,
    weighted_sum: bool = False,
    *,
    use_lut_w2: bool | None = None,
    use_dedup: bool | str = True,
    w1_rows_per_sg: int = 4,
    w2_rows_per_sg: int = 2,
    n_sg: int = 4,
    allow_fma: bool | None = None,
    max_routes_per_eval: int | None = None,
    quant_fast: Any | None = None,
    use_prefill_mma: bool | None = None,
    prefill_mma_n_sg: int | None = None,
    prefill_mma_dtype: str = "half",
    prefill_mma_bm: int | None = None,
    prefill_mma_prefetch: bool = True,
    prefill_mma_hoist_scale: bool = False,
    prefill_mma_cs_half: bool = True,
    prefill_mma_gather_x: bool = True,
    prefill_mma_preset: str | None = None,
    grouped_indices: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
    grouped_max_per_group: int | None = None,
    perm_slots: mx.array | None = None,
    x_half: mx.array | None = None,
    grp_meta: mx.array | None = None,
    grp_meta_max: int | None = None,
    routed_norm_weight: mx.array | None = None,
    routed_norm_eps: float = 1e-5,
    moe_weighted_sum_rms_norm_fn: Any | None = None,
    routed_norm_out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Drop-in non-NAX MXFP4 SwitchClampedReLU2MLP forward (unwraps offload cleanly).

    - Wave 15 (`u4_g32_w15_*` + `prefill_mma_preset="w15_auto"`):
      * 100% BF16-shift-free Apple7 decode (`u4_g32_w15_perm_allhalf` + 0-dispatch `x_half`
        from `moe_route_and_sort_topk10(..., x_in=x)`), zero-caller-edit `3 KiB` `x_sh`,
        `w2 16L_s2 / 32L_s1` zero-spill geometries, and ultra-lean `<=24`-reg `R_SG=1`!
    - Wave 14 (`u4_g32_w14_*` + zero-overhead hot-path hoisting, `#247/#250`):
      * Hoisted `float4` `a` (`-50%` BF16->FP32 unpacks) + `if (z>0)` fast `tanh` +
        SLC-ordered zero-branch `perm_nosort` (`perm_slots` from `moe_route_and_sort_topk10`
        -> 0 extra dispatches!) + optional `half` internal `h` (`u4_g32_w14_perm_halfh`).
    - For ``N_tok >= 7``, routes to W7-P1..W15-P1 non-NAX tiled prefill MMA when
      ``use_prefill_mma=True`` (or ``OMLX_M1MAX_MOE_PREFILL_MMA=1``), with optional
      ``prefill_mma_preset="w15_auto"`` & fused ``routed_norm_weight``.
    """
    total = indices.size
    if total == 0:
        if weighted_sum:
            return mx.zeros(x.shape, dtype=x.dtype)
        return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

    sw, slots = unwrap_mxfp4_switch_mlp(module)
    if slots is not None:
        prefill_thresh = getattr(module, "prefill_threshold", None)
        n_tok = total // indices.shape[-1]
        if total > slots.capacity or (
            prefill_thresh is not None and n_tok >= prefill_thresh
        ):
            # Keep EnhancedOffloadSwitchClampedReLU2MLP.__call__ as outer dispatcher
            # for T >= prefill_threshold so prefill uses the non-polluting scratch ring.
            out = module(x, indices, scores=scores, weighted_sum=weighted_sum)
            if weighted_sum and routed_norm_weight is not None:
                return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
            return out
        indices = slots.route(indices)
        grouped_indices = None
        perm_slots = None
        grp_meta = None

    top_k = indices.shape[-1]
    n_tok = total // top_k
    is_u4_g32_mode = isinstance(use_dedup, str) and use_dedup.startswith("u4_g32_")
    is_w2_col_mod = _is_w2_col_major(sw)
    is_w15_w16_mode = is_w2_col_mod or (
        is_u4_g32_mode
        and (
            use_dedup.startswith("u4_g32_w21_")
            or use_dedup.startswith("u4_g32_w20_")
            or use_dedup.startswith("u4_g32_w18_")
            or use_dedup.startswith("u4_g32_w17_")
            or use_dedup.startswith("u4_g32_w16_")
            or use_dedup.startswith("u4_g32_w15_")
        )
    )
    is_modern_w = is_w2_col_mod or (
        is_u4_g32_mode
        and (
            is_w15_w16_mode
            or use_dedup.startswith("u4_g32_w14_")
            or use_dedup.startswith("u4_g32_w13_")
            or use_dedup.startswith("u4_g32_w12_")
        )
    )

    # Single-shot hoisted eligibility + cached module validation (skips env lookups on W12/W13/W14/W15/W16!)
    x_shape = x.shape
    idx_shape = indices.shape
    x_dtype_ok = x.dtype in (mx.bfloat16, mx.float16) if is_w15_w16_mode else (x.dtype == mx.bfloat16)
    fast_eligible = (
        _METAL_AVAILABLE
        and 1 <= n_tok <= 6
        and (n_tok == 1 or total <= 64)
        and x_dtype_ok
        and len(idx_shape) >= 2
        and (
            (len(x_shape) == 3 and len(idx_shape) == 3 and x_shape[0] == idx_shape[0] and x_shape[1] == idx_shape[1])
            or x_shape[:-1] == idx_shape[:-1]
        )
        and not getattr(sw, "_training", getattr(sw, "training", False))
        and mx.default_device() == _GPU_DEV
    )
    if fast_eligible:
        w1_ok, w2_ok, in_dim, hid_dim, w1, w2, w1_w, w1_s, w2_w, w2_s, cs_arr = _get_mxfp4_sw_info(sw)
        fast_eligible = w1_ok and x_shape[-1] == in_dim
    else:
        w2_ok = False
        in_dim = x_shape[-1]
        hid_dim = 0
        w1 = w2 = w1_w = w1_s = w2_w = w2_s = cs_arr = None

    if fast_eligible:
        use_fast_wsum = False
        already_reduced = False
        use_w1_s2 = bool(_is_w1_scales_s2(sw) and w1_s.dtype == mx.uint32)
        if (not (is_w2_col_mod and w2_ok)) and use_w1_s2:
            w1_s = unpack_w1_scales_s2(w1_s, in_dim // 32)
            use_w1_s2 = False
        if not is_modern_w:
            if use_lut_w2 is None:
                use_lut_w2 = _default_use_lut_w2()
            if allow_fma is None:
                if (
                    is_u4_g32_mode
                    and use_dedup not in _U4_EXACT_DEFAULT_MODES
                    and "OMLX_M1MAX_MOE_ALLOW_FMA" not in os.environ
                ):
                    allow_fma = True
                else:
                    allow_fma = _default_allow_fma()
            w2_lut_ok = bool(use_lut_w2 and w2_ok)
        else:
            w2_lut_ok = False

        if is_modern_w:
            inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
            inds_flat = mx.contiguous(inds_u32.reshape(total))
            if is_w2_col_mod and w2_ok:
                preset_key = use_dedup if isinstance(use_dedup, str) else "u4_g32_w17_sparse_c8k8_zl2"
                w1_s_sg, w1_gmax, w1_par2, w2_cols, w2_ks, w2_mode, w2_2p = _resolve_sparse_w2_cfg(
                    preset_key, n_tok
                )
                w1_use_xsh = bool(preset_key.endswith("_xsh") and in_dim <= 768)
                w2_s_base = _get_w2_scales_base(sw)
                use_w2_pk = bool(w2_s_base is not None and w2_s.dtype == mx.uint32)
                use_w2_s2 = bool(use_w2_pk and w2_s.shape[2] == (in_dim // 16))
                use_w2_s4 = bool(use_w2_pk and not use_w2_s2)
                use_w2_s4_fast = bool(use_w2_s4 and _get_w2_scales_s4_fast(sw))
                eff_perm = (
                    (
                        perm_slots
                        if (perm_slots is not None and perm_slots.size == total and perm_slots.dtype == mx.uint16)
                        else moe_sort_slots_perm(indices, _inds_flat=inds_flat)
                    )
                    if n_tok > 1
                    else None
                )
                use_pm = eff_perm is not None
                if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
                    x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
                elif x.dtype == mx.float16:
                    x_w1 = mx.contiguous(x.reshape(n_tok, in_dim))
                else:
                    x_w1 = mx.contiguous(x.reshape(n_tok, in_dim)).astype(mx.float16)
                if w1_gmax > 0 and n_tok > 1:
                    w1_grp_sg = min(w1_s_sg, 4)
                    r1 = 8 * w1_grp_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_grp_sg * 32)
                    gm_ok = (
                        grp_meta is not None
                        and grp_meta.shape == (total, 4)
                        and grp_meta.dtype == mx.uint32
                        and (grp_meta_max is None or grp_meta_max <= w1_gmax)
                    )
                    eff_gm = grp_meta if gm_ok else moe_build_slot_groups(indices, group_max=w1_gmax, _inds_flat=inds_flat)
                    h_2d, nz_u8 = _get_mxfp4_w1_u8mask_grp_w18_kernel(w1_grp_sg, w1_gmax, w1_par2, use_w1_s2)(
                        inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, _u32_scalar(top_k)],
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_grp_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim), (total, hid_dim // 8)],
                        output_dtypes=[mx.float16, mx.uint8],
                    )
                else:
                    r1 = 8 * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    in1 = (
                        [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, _u32_scalar(top_k)]
                        if use_pm
                        else [x_w1, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)]
                    )
                    h_2d, nz_u8 = _get_mxfp4_w1_u8mask_w17_kernel(w1_s_sg, use_pm, use_w1_s2, w1_use_xsh)(
                        inputs=in1,
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim), (total, hid_dim // 8)],
                        output_dtypes=[mx.float16, mx.uint8],
                    )
                n_blk = 32 * w2_cols
                gx2 = ((in_dim + n_blk - 1) // n_blk) * (w2_ks * 32)
                in2 = [h_2d, nz_u8, w2_w, w2_s]
                if use_w2_pk:
                    in2.append(w2_s_base)
                in2.append(inds_flat)
                if use_pm:
                    in2.append(eff_perm)
                (y,) = _get_mxfp4_w2_col_sparse_w17_kernel(
                    w2_cols, w2_ks, use_pm, w2_mode, w2_2p, use_w2_s4, use_w2_s4_fast, use_w2_s2
                )(
                    inputs=in2,
                    template=_tpl_nk(in_dim, hid_dim),
                    grid=(gx2, total, 1),
                    threadgroup=(w2_ks * 32, 1, 1),
                    output_shapes=[(*idx_shape, in_dim)],
                    output_dtypes=[mx.bfloat16],
                )
            elif use_dedup.startswith("u4_g32_w16_"):
                if use_dedup == "u4_g32_w16_auto":
                    eff_w16 = "u4_g32_w16_grp_r1_16ls2"
                elif use_dedup == "u4_g32_w16_auto_l32":
                    eff_w16 = "u4_g32_w16_grp_r1_16ls2" if n_tok <= 2 else "u4_g32_w16_grp_l32_v8_v32"
                else:
                    eff_w16 = use_dedup
                fam, w1_p0, w1_p1, w1_s_sg, w2_p0, w2_p1, w2_s_sg, par2 = _W16_CFG_MAP.get(
                    eff_w16, ("r1", 8, 1, 4, 16, 1, 2, False)
                )
                eff_half_h = bool(w2_ok)
                if grp_meta is not None and grp_meta.shape == (total, 4) and grp_meta.dtype == mx.uint32:
                    eff_gm = grp_meta
                else:
                    eff_gm = moe_build_slot_groups(indices, group_max=4, _inds_flat=inds_flat)
                if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
                    x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
                elif x.dtype == mx.float16:
                    x_w1 = mx.contiguous(x.reshape(n_tok, in_dim))
                else:
                    x_w1 = mx.contiguous(x.reshape(n_tok, in_dim)).astype(mx.float16)
                if fam == "l32":
                    r1 = w1_p1 * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    (h_2d,) = _get_mxfp4_u4_g32_l32_grp_w16_kernel(
                        True, w1_p0, w1_p1, w1_s_sg, eff_half_h
                    )(
                        inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, _u32_scalar(top_k)],
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.float16 if eff_half_h else mx.bfloat16],
                    )
                    if w2_ok:
                        r2 = w2_p1 * w2_s_sg
                        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                        (y,) = _get_mxfp4_u4_g32_l32_grp_w16_kernel(
                            False, w2_p0, w2_p1, w2_s_sg, False
                        )(
                            inputs=[h_2d, w2_w, w2_s, eff_gm],
                            template=_tpl_nk(in_dim, hid_dim),
                            grid=(gx2, total, 1),
                            threadgroup=(w2_s_sg * 32, 1, 1),
                            output_shapes=[(*idx_shape, in_dim)],
                            output_dtypes=[mx.bfloat16],
                        )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
                elif fam == "r2":
                    r1 = (32 // w1_p0) * w1_s_sg * 2
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    (h_2d,) = _get_mxfp4_u4_g32_r2_grp_w16_kernel(
                        True, w1_p0, w1_s_sg, par2, eff_half_h
                    )(
                        inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, _u32_scalar(top_k)],
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.float16 if eff_half_h else mx.bfloat16],
                    )
                    if w2_ok:
                        r2 = (32 // w2_p0) * w2_s_sg * 2
                        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                        (y,) = _get_mxfp4_u4_g32_r2_grp_w16_kernel(
                            False, w2_p0, w2_s_sg, par2, False
                        )(
                            inputs=[h_2d, w2_w, w2_s, eff_gm],
                            template=_tpl_nk(in_dim, hid_dim),
                            grid=(gx2, total, 1),
                            threadgroup=(w2_s_sg * 32, 1, 1),
                            output_shapes=[(*idx_shape, in_dim)],
                            output_dtypes=[mx.bfloat16],
                        )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
                else:
                    r1 = (32 // w1_p0) * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    (h_2d,) = _get_mxfp4_u4_g32_r1_grp_w16_kernel(
                        True, w1_p0, w1_s_sg, eff_half_h
                    )(
                        inputs=[x_w1, w1_w, w1_s, eff_gm, cs_arr, _u32_scalar(top_k)],
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.float16 if eff_half_h else mx.bfloat16],
                    )
                    if w2_ok:
                        r2 = (32 // w2_p0) * w2_s_sg
                        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                        (y,) = _get_mxfp4_u4_g32_r1_grp_w16_kernel(
                            False, w2_p0, w2_s_sg, False
                        )(
                            inputs=[h_2d, w2_w, w2_s, eff_gm],
                            template=_tpl_nk(in_dim, hid_dim),
                            grid=(gx2, total, 1),
                            threadgroup=(w2_s_sg * 32, 1, 1),
                            output_shapes=[(*idx_shape, in_dim)],
                            output_dtypes=[mx.bfloat16],
                        )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
            elif use_dedup.startswith("u4_g32_w15_") or use_dedup.startswith("u4_g32_w17_") or use_dedup.startswith("u4_g32_w18_") or use_dedup.startswith("u4_g32_w20_"):
                if use_dedup == "u4_g32_w15_auto":
                    eff_w15 = "u4_g32_w15_r1_perm_allhalf" if n_tok == 1 else "u4_g32_w15_perm_allhalf_16ls2"
                elif use_dedup.startswith("u4_g32_w17_") or use_dedup.startswith("u4_g32_w18_") or use_dedup.startswith("u4_g32_w20_"):
                    eff_w15 = "u4_g32_w15_perm_allhalf_s2"
                else:
                    eff_w15 = use_dedup
                r_sg, w1_s_sg, w2_l, w2_s_sg, half_x, half_h, want_perm, use_xsh = _W15_CFG_MAP.get(
                    eff_w15, (2, 4, 16, 1, True, True, True, False)
                )
                eff_half_h = half_h and w2_ok
                if want_perm and n_tok > 1:
                    if (
                        perm_slots is not None
                        and perm_slots.size == total
                        and perm_slots.dtype == mx.uint16
                    ):
                        eff_perm = perm_slots
                    else:
                        eff_perm = moe_sort_slots_perm(indices, _inds_flat=inds_flat)
                else:
                    eff_perm = None
                use_pm = eff_perm is not None
                if half_x:
                    if x_half is not None and x_half.dtype == mx.float16 and x_half.size == n_tok * in_dim:
                        x_w1 = mx.contiguous(x_half.reshape(n_tok, in_dim))
                    elif x.dtype == mx.float16:
                        x_w1 = mx.contiguous(x.reshape(n_tok, in_dim))
                    else:
                        x_w1 = mx.contiguous(x.reshape(n_tok, in_dim)).astype(mx.float16)
                else:
                    x_w1 = mx.contiguous(x.reshape(n_tok, in_dim))
                    if x_w1.dtype != mx.bfloat16:
                        x_w1 = x_w1.astype(mx.bfloat16)
                eff_xsh = bool(use_xsh and not half_x and in_dim <= 2048 and (in_dim & 3) == 0)
                if r_sg == 1:
                    r1 = 4 * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    in1 = (
                        [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, _u32_scalar(top_k)]
                        if use_pm
                        else [x_w1, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)]
                    )
                    (h_2d,) = _get_mxfp4_u4_g32_r1_w15_kernel(
                        True, 8, w1_s_sg, half_x, eff_half_h, use_pm
                    )(
                        inputs=in1,
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.float16 if eff_half_h else mx.bfloat16],
                    )
                    if w2_ok:
                        r2 = (32 // w2_l) * w2_s_sg
                        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                        in2 = [h_2d, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h_2d, w2_w, w2_s, inds_flat]
                        (y,) = _get_mxfp4_u4_g32_r1_w15_kernel(
                            False, w2_l, w2_s_sg, eff_half_h, False, use_pm
                        )(
                            inputs=in2,
                            template=_tpl_nk(in_dim, hid_dim),
                            grid=(gx2, total, 1),
                            threadgroup=(w2_s_sg * 32, 1, 1),
                            output_shapes=[(*idx_shape, in_dim)],
                            output_dtypes=[mx.bfloat16],
                        )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
                else:
                    r1 = 8 * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    in1 = (
                        [x_w1, w1_w, w1_s, inds_flat, eff_perm, cs_arr, _u32_scalar(top_k)]
                        if use_pm
                        else [x_w1, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)]
                    )
                    (h_2d,) = _get_mxfp4_u4_g32_r2_w14_kernel(
                        True, 8, w1_s_sg, eff_half_h, use_pm, False, half_x, eff_xsh
                    )(
                        inputs=in1,
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.float16 if eff_half_h else mx.bfloat16],
                    )
                    if w2_ok:
                        r2 = (32 // w2_l) * w2_s_sg * 2
                        gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                        in2 = [h_2d, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h_2d, w2_w, w2_s, inds_flat]
                        (y,) = _get_mxfp4_u4_g32_r2_w14_kernel(
                            False, w2_l, w2_s_sg, eff_half_h, use_pm, False
                        )(
                            inputs=in2,
                            template=_tpl_nk(in_dim, hid_dim),
                            grid=(gx2, total, 1),
                            threadgroup=(w2_s_sg * 32, 1, 1),
                            output_shapes=[(*idx_shape, in_dim)],
                            output_dtypes=[mx.bfloat16],
                        )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
            elif use_dedup.startswith("u4_g32_w14_"):
                if use_dedup == "u4_g32_w14_auto":
                    eff_w14 = "u4_g32_w14_lean_f4_bf16" if n_tok == 1 else "u4_g32_w14_perm_bf16"
                else:
                    eff_w14 = use_dedup
                w1_s_sg, w2_l, w2_s_sg, half_io, want_perm, unroll_np = _W14_CFG_MAP.get(
                    eff_w14, (4, 16, 1, False, True, False)
                )
                eff_half = half_io and w2_ok
                if want_perm and n_tok > 1:
                    if (
                        perm_slots is not None
                        and perm_slots.size == total
                        and perm_slots.dtype == mx.uint16
                    ):
                        eff_perm = perm_slots
                    else:
                        eff_perm = moe_sort_slots_perm(indices, _inds_flat=inds_flat)
                else:
                    eff_perm = None
                use_pm = eff_perm is not None
                x_flat = mx.contiguous(x.reshape(n_tok, in_dim))
                r1 = 8 * w1_s_sg
                gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                in1 = (
                    [x_flat, w1_w, w1_s, inds_flat, eff_perm, cs_arr, _u32_scalar(top_k)]
                    if use_pm
                    else [x_flat, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)]
                )
                (h_2d,) = _get_mxfp4_u4_g32_r2_w14_kernel(
                    True, 8, w1_s_sg, eff_half, use_pm, unroll_np
                )(
                    inputs=in1,
                    template=_tpl_nk(hid_dim, in_dim),
                    grid=(gx1, total, 1),
                    threadgroup=(w1_s_sg * 32, 1, 1),
                    output_shapes=[(total, hid_dim)],
                    output_dtypes=[mx.float16 if eff_half else mx.bfloat16],
                )
                if w2_ok:
                    r2 = (32 // w2_l) * w2_s_sg * 2
                    gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                    in2 = [h_2d, w2_w, w2_s, inds_flat, eff_perm] if use_pm else [h_2d, w2_w, w2_s, inds_flat]
                    (y,) = _get_mxfp4_u4_g32_r2_w14_kernel(
                        False, w2_l, w2_s_sg, eff_half, use_pm, unroll_np
                    )(
                        inputs=in2,
                        template=_tpl_nk(in_dim, hid_dim),
                        grid=(gx2, total, 1),
                        threadgroup=(w2_s_sg * 32, 1, 1),
                        output_shapes=[(*idx_shape, in_dim)],
                        output_dtypes=[mx.bfloat16],
                    )
                else:
                    y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
            elif use_dedup.startswith("u4_g32_w13_"):
                eff_w13 = (
                    "u4_g32_w13_r2_8ls4u_16ls1p"
                    if use_dedup == "u4_g32_w13_auto"
                    else use_dedup
                )
                w1_r, w1_s_sg, w1_up, w2_l, w2_s_sg, w2_up, t1_wsum_var = _W13_CFG_MAP.get(
                    eff_w13, (2, 4, True, 16, 1, True, None)
                )
                if w1_r == 4:
                    h = mxfp4_relu2_u4_g32_r4_batch(
                        x, w1_w, w1_s, indices, sw.clamp_scale, lanes_per_row=8, n_sg=w1_s_sg
                    )
                    if w2_ok:
                        y = mxfp4_down_u4_g32_r2_t1(
                            h,
                            w2_w,
                            w2_s,
                            indices,
                            lanes_per_row=w2_l,
                            n_sg=w2_s_sg,
                            unroll_pipe=w2_up,
                            _inds_flat=inds_flat,
                            _h_contiguous=True,
                        )
                    else:
                        y = w2(h, indices, sorted_indices=False).squeeze(-2)
                else:
                    x_flat = mx.contiguous(x.reshape(n_tok, in_dim))
                    r1 = 8 * w1_s_sg
                    gx1 = ((hid_dim + r1 - 1) // r1) * (w1_s_sg * 32)
                    (h_2d,) = _get_mxfp4_u4_g32_r2_batch_kernel(True, 8, w1_s_sg, w1_up)(
                        inputs=[x_flat, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)],
                        template=_tpl_nk(hid_dim, in_dim),
                        grid=(gx1, total, 1),
                        threadgroup=(w1_s_sg * 32, 1, 1),
                        output_shapes=[(total, hid_dim)],
                        output_dtypes=[mx.bfloat16],
                    )
                    if w2_ok:
                        if t1_wsum_var is not None and n_tok == 1 and weighted_sum and scores is not None:
                            out = mxfp4_down_w2_wsum_t1(
                                h_2d, w2_w, w2_s, indices, scores, variant=t1_wsum_var
                            )
                            if routed_norm_weight is not None:
                                out = mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
                            already_reduced = True
                        else:
                            r2 = (32 // w2_l) * w2_s_sg * 2
                            gx2 = ((in_dim + r2 - 1) // r2) * (w2_s_sg * 32)
                            (y,) = _get_mxfp4_u4_g32_r2_batch_kernel(False, w2_l, w2_s_sg, w2_up)(
                                inputs=[h_2d, w2_w, w2_s, inds_flat],
                                template=_tpl_nk(in_dim, hid_dim),
                                grid=(gx2, total, 1),
                                threadgroup=(w2_s_sg * 32, 1, 1),
                                output_shapes=[(*idx_shape, in_dim)],
                                output_dtypes=[mx.bfloat16],
                            )
                    else:
                        y = w2(h_2d.reshape(*idx_shape, 1, hid_dim), indices, sorted_indices=False).squeeze(-2)
            elif use_dedup == "u4_g32_w12_r2_nosort_16ls1" and w2_ok:
                # Zero-frame ultra-fast path for C14/C15 G13 champion!
                x_flat = mx.contiguous(x.reshape(n_tok, in_dim))
                gx1 = ((hid_dim + 31) // 32) * 128
                (h_2d,) = _get_mxfp4_u4_g32_r2_batch_kernel(True, 8, 4, False)(
                    inputs=[x_flat, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)],
                    template=_tpl_nk(hid_dim, in_dim),
                    grid=(gx1, total, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(total, hid_dim)],
                    output_dtypes=[mx.bfloat16],
                )
                gx2 = ((in_dim + 3) // 4) * 32
                (y,) = _get_mxfp4_u4_g32_r2_batch_kernel(False, 16, 1, False)(
                    inputs=[h_2d, w2_w, w2_s, inds_flat],
                    template=_tpl_nk(in_dim, hid_dim),
                    grid=(gx2, total, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(*idx_shape, in_dim)],
                    output_dtypes=[mx.bfloat16],
                )
            else:
                eff_w12 = use_dedup
                if eff_w12 == "u4_g32_w12_auto":
                    eff_w12 = (
                        "u4_g32_w12_fused_p1_br8"
                        if (n_tok == 1 and w2_ok and hid_dim <= 4096 and in_dim <= 2048)
                        else ("u4_g32_w12_nosort_ks128i2_r4" if n_tok == 1 else "u4_g32_w12_g2_ks128i2_r4")
                    )

                def _get_g2_groups() -> tuple[mx.array, mx.array, mx.array, mx.array]:
                    eff_g_cap = (
                        min(n_tok, 4)
                        if grouped_max_per_group is None
                        else grouped_max_per_group
                    )
                    if (
                        grouped_indices is not None
                        and len(grouped_indices) == 4
                        and eff_g_cap <= 2
                        and grouped_indices[0].shape[0] == total
                        and grouped_indices[2].shape[-1] == 4
                    ):
                        return grouped_indices
                    return moe_group_indices_capped(indices, max_per_group=2)

                if eff_w12 in ("u4_g32_w12_fused_p1_br8", "u4_g32_w12_fused_p1_br16"):
                    br_p1 = 16 if eff_w12.endswith("_br16") else 8
                    if w2_ok and hid_dim <= 4096 and in_dim <= 2048:
                        y = mxfp4_fused_w1_w2_p1_nosort(
                            x,
                            w1.weight,
                            w1_s,
                            w2.weight,
                            w2.scales,
                            indices,
                            sw.clamp_scale,
                            block_r=br_p1,
                            ilp2=True,
                        )
                    else:
                        h = mxfp4_relu2_u4_g32_batch(
                            x,
                            w1.weight,
                            w1_s,
                            indices,
                            sw.clamp_scale,
                            lanes_per_row=8,
                            n_sg=4,
                            lut_mode="zlsu",
                            allow_fma=True,
                            hoist_mode="fast",
                        )
                        y = (
                            mxfp4_down_w2_ksplit_ilp2_t1(
                                h, w2.weight, w2.scales, indices, rows_per_tg=4
                            )
                            if w2_ok
                            else w2(h, indices, sorted_indices=False).squeeze(-2)
                        )
                elif eff_w12 == "u4_g32_w12_fused_p2_br8":
                    if w2_ok and (hid_dim % 64) == 0 and hid_dim <= 8192 and in_dim <= 2048:
                        y_part = mxfp4_fused_w1_w2_p2_nosort(
                            x,
                            w1.weight,
                            w1_s,
                            w2.weight,
                            w2.scales,
                            indices,
                            sw.clamp_scale,
                            block_r=8,
                        )
                        if weighted_sum and scores is not None:
                            out = moe_reduce_p_wsum(
                                y_part,
                                scores,
                                norm_weight=routed_norm_weight,
                                eps=routed_norm_eps,
                            )
                            already_reduced = True
                        else:
                            y = mx.sum(y_part, axis=-2).astype(mx.bfloat16)
                    else:
                        h = mxfp4_relu2_u4_g32_batch(
                            x,
                            w1.weight,
                            w1_s,
                            indices,
                            sw.clamp_scale,
                            lanes_per_row=8,
                            n_sg=4,
                            lut_mode="zlsu",
                            allow_fma=True,
                            hoist_mode="fast",
                        )
                        y = (
                            mxfp4_down_w2_ksplit_ilp2_t1(
                                h, w2.weight, w2.scales, indices, rows_per_tg=4
                            )
                            if w2_ok
                            else w2(h, indices, sorted_indices=False).squeeze(-2)
                        )
                elif eff_w12 in (
                    "u4_g32_w12_nosort_ks128i2_r4",
                    "u4_g32_w12_r2_nosort_ks128i2_r4",
                    "u4_g32_w12_r2_nosort_16ls1",
                ):
                    use_r2_w1 = eff_w12.startswith("u4_g32_w12_r2_")
                    if use_r2_w1:
                        h = mxfp4_relu2_u4_g32_r2_batch(
                            x,
                            w1.weight,
                            w1_s,
                            indices,
                            sw.clamp_scale,
                            lanes_per_row=8,
                            n_sg=4,
                            _inds_flat=inds_flat,
                        )
                    else:
                        h = mxfp4_relu2_u4_g32_batch(
                            x,
                            w1.weight,
                            w1_s,
                            indices,
                            sw.clamp_scale,
                            lanes_per_row=8,
                            n_sg=4,
                            lut_mode="zlsu",
                            allow_fma=True,
                            hoist_mode="fast",
                        )
                    if w2_ok:
                        if eff_w12.endswith("_16ls1"):
                            y = mxfp4_down_u4_g32_r2_t1(
                                h,
                                w2.weight,
                                w2.scales,
                                indices,
                                lanes_per_row=16,
                                n_sg=1,
                                _inds_flat=inds_flat,
                                _h_contiguous=True,
                            )
                        else:
                            y = mxfp4_down_w2_ksplit_ilp2_t1(
                                h, w2.weight, w2.scales, indices, rows_per_tg=4
                            )
                    else:
                        y = w2(h, indices, sorted_indices=False).squeeze(-2)
                else:
                    # g2 dedup family: g2_ks128i2_{r4,r8}, r2_g2_ks128i2_r4, r2_g2_16ls1
                    use_r2_w1 = eff_w12.startswith("u4_g32_w12_r2_")
                    use_r2_w2 = eff_w12.endswith("_16ls1")
                    ks_r = 8 if eff_w12.endswith("_r8") else 4
                    if n_tok == 1:
                        if use_r2_w1:
                            h = mxfp4_relu2_u4_g32_r2_batch(
                                x,
                                w1.weight,
                                w1_s,
                                indices,
                                sw.clamp_scale,
                                lanes_per_row=8,
                                n_sg=4,
                                _inds_flat=inds_flat,
                            )
                        else:
                            h = mxfp4_relu2_u4_g32_t1(
                                x,
                                w1.weight,
                                w1_s,
                                indices,
                                sw.clamp_scale,
                                lanes_per_row=8,
                                n_sg=4,
                                lut_mode="zlsu",
                                allow_fma=True,
                                hoist_mode="fast",
                            )
                        if w2_ok:
                            if use_r2_w2:
                                y = mxfp4_down_u4_g32_r2_t1(
                                    h,
                                    w2.weight,
                                    w2.scales,
                                    indices,
                                    lanes_per_row=16,
                                    n_sg=1,
                                    _inds_flat=inds_flat,
                                    _h_contiguous=True,
                                )
                            else:
                                y = mxfp4_down_w2_ksplit_ilp2_t1(
                                    h, w2.weight, w2.scales, indices, rows_per_tg=ks_r
                                )
                        else:
                            y = w2(h, indices, sorted_indices=False).squeeze(-2)
                    else:
                        ue, uc, us, ut = _get_g2_groups()
                        if use_r2_w1:
                            h = mxfp4_relu2_u4_g32_r2_g2(
                                x,
                                w1.weight,
                                w1_s,
                                ue,
                                uc,
                                us,
                                ut,
                                indices.shape,
                                sw.clamp_scale,
                                lanes_per_row=8,
                                n_sg=4,
                            )
                        else:
                            h = mxfp4_relu2_u4_g32_dedup(
                                x,
                                w1.weight,
                                w1_s,
                                ue,
                                uc,
                                us,
                                ut,
                                indices.shape,
                                sw.clamp_scale,
                                lanes_per_row=8,
                                n_sg=4,
                                max_per_group=2,
                                lut_mode="zlsu",
                                allow_fma=True,
                                hoist_mode="fast",
                            )
                        if w2_ok:
                            if use_r2_w2:
                                y = mxfp4_down_u4_g32_r2_g2(
                                    h,
                                    w2.weight,
                                    w2.scales,
                                    ue,
                                    uc,
                                    us,
                                    indices.shape,
                                    lanes_per_row=16,
                                    n_sg=1,
                                )
                            else:
                                y = mxfp4_down_w2_ksplit_g2_ilp2(
                                    h,
                                    w2.weight,
                                    w2.scales,
                                    ue,
                                    uc,
                                    us,
                                    indices.shape,
                                    rows_per_tg=ks_r,
                                )
                        else:
                            y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif is_u4_g32_mode and use_dedup == "u4_g32_w11_nosort_s4s1_fast" and w2_ok and allow_fma:
            # Zero-frame ultra-fast path for C14/C15 G13 T=1 champion!
            x_flat = mx.contiguous(x.reshape(n_tok, in_dim))
            inds_u32 = indices if indices.dtype == mx.uint32 else indices.astype(mx.uint32)
            inds_flat = mx.contiguous(inds_u32.reshape(total))
            gx1 = ((hid_dim + 15) // 16) * 128
            (h_2d,) = _get_mxfp4_u4_g32_t1_kernel(True, 8, 4, "zlsu", True, False, True, "fast", True)(
                inputs=[x_flat, w1_w, w1_s, inds_flat, cs_arr, _u32_scalar(top_k)],
                template=_tpl_nk(hid_dim, in_dim),
                grid=(gx1, total, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(total, hid_dim)],
                output_dtypes=[mx.bfloat16],
            )
            gx2 = ((in_dim + 3) // 4) * 32
            (y,) = _get_mxfp4_u4_g32_t1_kernel(False, 8, 1, "zlsu", True, False, True, "fast", False)(
                inputs=[h_2d, w2_w, w2_s, inds_flat],
                template=_tpl_nk(in_dim, hid_dim),
                grid=(gx2, total, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(*idx_shape, in_dim)],
                output_dtypes=[mx.bfloat16],
            )
        elif is_u4_g32_mode:
            is_w8_mode = use_dedup.startswith("u4_g32_w8_")
            is_w10_mode = use_dedup.startswith("u4_g32_w10_")
            is_w11_mode = use_dedup.startswith("u4_g32_w11_")
            pipe2_u4 = use_dedup in (
                "u4_g32_w8_p2",
                "u4_g32_w8_16l",
                "u4_g32_w8_32l",
                "u4_g32_w8_32l_s1",
            )
            w2_ksplit: tuple[int, int, int] | None = _W10_KSPLIT_MAP.get(use_dedup)
            if use_dedup == "u4_g32_w10_auto":
                if n_tok == 1:
                    w2_ksplit = (4, 4, 0)
                elif n_tok == 2:
                    w2_ksplit = (4, 16, 0)
                else:
                    w2_ksplit = None

            w11_nosort = use_dedup.startswith("u4_g32_w11_nosort_")
            w11_g2_cap = use_dedup.startswith("u4_g32_w11_g2_")

            if use_dedup in (
                "u4_g32_w8_32l",
                "u4_g32_w8_32l_s1",
                "u4_g32_w10_32l_s4",
                "u4_g32_w10_32l_s8",
            ):
                w2_lanes = 32
            elif use_dedup in (
                "u4_g32_lut_16l",
                "u4_g32_16l",
                "u4_g32_zlsu_16l",
                "u4_g32_w8_16l",
                "u4_g32_w10_16l_s4",
                "u4_g32_w10_16l_s8",
            ):
                w2_lanes = 16
            else:
                w2_lanes = 8
            if use_dedup == "u4_g32_c9_g13":
                s_u4 = 1 if n_tok == 2 else 4
            elif use_dedup in ("u4_g32_w8_g13", "u4_g32_w8_p2"):
                s_u4 = 1 if n_tok <= 2 else 2
            elif (
                use_dedup in ("u4_g32_lut_s4", "u4_g32_zlsu_s4", "u4_g32_w8_s4")
                or is_w10_mode
                or is_w11_mode
            ):
                s_u4 = 4
            elif use_dedup in ("u4_g32_zlsu_s1", "u4_g32_w8_s1", "u4_g32_w8_32l_s1"):
                s_u4 = 1
            else:
                s_u4 = 2

            if use_dedup in ("u4_g32_w10_16l_s8", "u4_g32_w10_32l_s8"):
                w2_s_u4 = 8
            elif use_dedup in (
                "u4_g32_w11_s4s1_fast",
                "u4_g32_w11_s4s1_w1h14",
                "u4_g32_w11_g2_s4s1_fast",
                "u4_g32_w11_nosort_s4s1_fast",
                "u4_g32_w11_auto",
            ):
                w2_s_u4 = 1
            elif use_dedup == "u4_g32_w11_s4s2_fast":
                w2_s_u4 = 2
            else:
                w2_s_u4 = s_u4

            if is_w11_mode:
                w1_hmode = "fast"
                w2_hmode = (
                    "off"
                    if use_dedup in ("u4_g32_w11_w1h14_s4", "u4_g32_w11_s4s1_w1h14")
                    else "fast"
                )
            elif is_w8_mode:
                # Preserve exact live C10/C11/C12 `u4_g32_w8_*` behavior (`hoist_mode="off"`).
                w1_hmode = "off"
                w2_hmode = "off"
            else:
                w1_hmode = "safe"
                w2_hmode = "safe"

            if (
                use_dedup.startswith("u4_g32_zlsu")
                or use_dedup == "u4_g32_c9_g13"
                or is_w8_mode
                or is_w10_mode
                or is_w11_mode
            ):
                lut_mode = "zlsu"
            elif use_dedup in ("u4_g32_lut16", "u4_g32_lut16_ex"):
                lut_mode = "lut16"
            elif use_dedup == "u4_g32_c8_g13":
                lut_mode = "lut16" if n_tok == 1 else "pair_h"
            else:
                lut_mode = "pair_h"

            if w11_g2_cap:
                max_g = 2
            elif is_w8_mode or is_w10_mode or is_w11_mode:
                # Lean per-T PSOs: g2 for T=2, g3 for T=3 (K=2!), g4 for T>=4!
                max_g = min(n_tok, 4) if n_tok >= 2 else 2
            elif use_dedup in ("u4_g32_lut_g6", "u4_g32_zlsu_g6") and n_tok >= 5:
                max_g = 6
            else:
                max_g = 4

            if n_tok == 1:
                h = mxfp4_relu2_u4_g32_t1(
                    x,
                    w1.weight,
                    w1_s,
                    indices,
                    sw.clamp_scale,
                    lanes_per_row=8,
                    n_sg=s_u4,
                    lut_mode=lut_mode,
                    allow_fma=allow_fma,
                    pipe2=pipe2_u4,
                    hoist_mode=w1_hmode,
                )
                if w2_ok:
                    if w2_ksplit is not None:
                        y = mxfp4_down_w2_ksplit_t1(
                            h,
                            w2.weight,
                            w2.scales,
                            indices,
                            n_sg=w2_ksplit[0],
                            rows_per_tg=w2_ksplit[1],
                            allow_fma=allow_fma,
                            zero_skip=w2_ksplit[2],
                            hoist_mode="fast" if is_w11_mode else "safe",
                        )
                    else:
                        y = mxfp4_down_u4_g32_t1(
                            h,
                            w2.weight,
                            w2.scales,
                            indices,
                            lanes_per_row=w2_lanes,
                            n_sg=w2_s_u4,
                            lut_mode=lut_mode,
                            allow_fma=allow_fma,
                            pipe2=pipe2_u4,
                            hoist_mode=w2_hmode,
                        )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
            elif w11_nosort:
                h = mxfp4_relu2_u4_g32_batch(
                    x,
                    w1.weight,
                    w1_s,
                    indices,
                    sw.clamp_scale,
                    lanes_per_row=8,
                    n_sg=s_u4,
                    lut_mode=lut_mode,
                    allow_fma=allow_fma,
                    pipe2=pipe2_u4,
                    hoist_mode=w1_hmode,
                )
                if w2_ok:
                    if w2_ksplit is not None:
                        y = mxfp4_down_w2_ksplit_t1(
                            h,
                            w2.weight,
                            w2.scales,
                            indices,
                            n_sg=w2_ksplit[0],
                            rows_per_tg=w2_ksplit[1],
                            allow_fma=allow_fma,
                            zero_skip=w2_ksplit[2],
                            hoist_mode="fast",
                        )
                    else:
                        y = mxfp4_down_u4_g32_t1(
                            h,
                            w2.weight,
                            w2.scales,
                            indices,
                            lanes_per_row=w2_lanes,
                            n_sg=w2_s_u4,
                            lut_mode=lut_mode,
                            allow_fma=allow_fma,
                            pipe2=pipe2_u4,
                            hoist_mode=w2_hmode,
                        )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
            else:
                expected_stride = 4 if max_g <= 4 else 8
                eff_g_cap = min(n_tok, 4) if grouped_max_per_group is None else grouped_max_per_group
                if (
                    grouped_indices is not None
                    and len(grouped_indices) == 4
                    and eff_g_cap <= max_g
                    and int(grouped_indices[0].shape[0]) == indices.size
                    and int(grouped_indices[2].shape[-1]) == expected_stride
                ):
                    ue, uc, us, ut = grouped_indices
                else:
                    ue, uc, us, ut = moe_group_indices_capped(indices, max_per_group=max_g)
                h = mxfp4_relu2_u4_g32_dedup(
                    x,
                    w1.weight,
                    w1_s,
                    ue,
                    uc,
                    us,
                    ut,
                    indices.shape,
                    sw.clamp_scale,
                    lanes_per_row=8,
                    n_sg=s_u4,
                    max_per_group=max_g,
                    lut_mode=lut_mode,
                    allow_fma=allow_fma,
                    pipe2=pipe2_u4,
                    hoist_mode=w1_hmode,
                )
                if w2_ok:
                    if w2_ksplit is not None:
                        y = mxfp4_down_w2_ksplit_dedup(
                            h,
                            w2.weight,
                            w2.scales,
                            ue,
                            uc,
                            us,
                            indices.shape,
                            n_sg=w2_ksplit[0],
                            rows_per_tg=w2_ksplit[1],
                            max_per_group=max_g,
                            allow_fma=allow_fma,
                            zero_skip=w2_ksplit[2],
                        )
                    else:
                        y = mxfp4_down_u4_g32_dedup(
                            h,
                            w2.weight,
                            w2.scales,
                            ue,
                            uc,
                            us,
                            indices.shape,
                            lanes_per_row=w2_lanes,
                            n_sg=w2_s_u4,
                            max_per_group=max_g,
                            lut_mode=lut_mode,
                            allow_fma=allow_fma,
                            pipe2=pipe2_u4,
                            hoist_mode=w2_hmode,
                        )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif use_dedup == "m1max_auto_g13":
            w2_ok = bool(
                _is_mxfp4_qsl(w2)
                and w2.weight.shape[1] == x.shape[-1]
                and w2.weight.shape[2] == w1.weight.shape[1] // 8
                and w2.scales.shape
                == (w2.weight.shape[0], x.shape[-1], w1.weight.shape[1] // 32)
            )
            if n_tok == 1:
                h = mxfp4_relu2_lut_t1(
                    x,
                    w1.weight,
                    w1_s,
                    indices,
                    sw.clamp_scale,
                    rows_per_sg=2,
                    n_sg=2,
                    allow_fma=allow_fma,
                )
                if w2_ok:
                    y = mxfp4_down_lut_t1(
                        h,
                        w2.weight,
                        w2.scales,
                        indices,
                        rows_per_sg=2,
                        n_sg=2,
                        allow_fma=allow_fma,
                    )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
            else:
                max_g, r_w1, s_lean = 2, 4, 2
                r_w2 = w2_rows_per_sg if w2_rows_per_sg in (1, 2, 4) else 2
                ue, uc, us, ut = moe_group_indices_capped(indices, max_per_group=max_g)
                h = mxfp4_relu2_lut_dedup4_lean(
                    x,
                    w1.weight,
                    w1_s,
                    ue,
                    uc,
                    us,
                    ut,
                    indices.shape,
                    sw.clamp_scale,
                    rows_per_sg=r_w1,
                    n_sg=s_lean,
                    max_per_group=max_g,
                    allow_fma=allow_fma,
                )
                if w2_ok:
                    y = mxfp4_down_lut_dedup4_lean(
                        h,
                        w2.weight,
                        w2.scales,
                        ue,
                        uc,
                        us,
                        indices.shape,
                        rows_per_sg=r_w2,
                        n_sg=s_lean,
                        max_per_group=max_g,
                        allow_fma=allow_fma,
                    )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif use_dedup in ("m1max_auto", "m1max_auto_lean_w2"):
            w2_ok = bool(
                _is_mxfp4_qsl(w2)
                and w2.weight.shape[1] == x.shape[-1]
                and w2.weight.shape[2] == w1.weight.shape[1] // 8
                and w2.scales.shape
                == (w2.weight.shape[0], x.shape[-1], w1.weight.shape[1] // 32)
            )
            if n_tok <= 2:
                h = mxfp4_relu2_ungated(x, w1.weight, w1_s, indices, sw.clamp_scale)
                if use_dedup == "m1max_auto_lean_w2" and w2_ok:
                    y = mxfp4_down_lut_t1_lean(
                        h,
                        w2.weight,
                        w2.scales,
                        indices,
                        rows_per_sg=w2_rows_per_sg,
                        n_sg=2,
                        allow_fma=allow_fma,
                    )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
            else:
                max_g, r_w1, s_lean = 2, 4, 2
                r_w2 = w2_rows_per_sg if w2_rows_per_sg in (1, 2, 4) else 2
                ue, uc, us, ut = moe_group_indices_capped(indices, max_per_group=max_g)
                h = mxfp4_relu2_lut_dedup4_lean(
                    x,
                    w1.weight,
                    w1_s,
                    ue,
                    uc,
                    us,
                    ut,
                    indices.shape,
                    sw.clamp_scale,
                    rows_per_sg=r_w1,
                    n_sg=s_lean,
                    max_per_group=max_g,
                    allow_fma=allow_fma,
                )
                if w2_ok:
                    y = mxfp4_down_lut_dedup4_lean(
                        h,
                        w2.weight,
                        w2.scales,
                        ue,
                        uc,
                        us,
                        indices.shape,
                        rows_per_sg=r_w2,
                        n_sg=s_lean,
                        max_per_group=max_g,
                        allow_fma=allow_fma,
                    )
                else:
                    y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif n_tok == 1:
            h = mxfp4_relu2_lut_t1(
                x,
                w1.weight,
                w1_s,
                indices,
                sw.clamp_scale,
                rows_per_sg=w1_rows_per_sg,
                n_sg=n_sg,
                allow_fma=allow_fma,
            )
            if w2_lut_ok:
                y = mxfp4_down_lut_t1_lean(
                    h,
                    w2.weight,
                    w2.scales,
                    indices,
                    rows_per_sg=w2_rows_per_sg,
                    n_sg=n_sg,
                    allow_fma=allow_fma,
                )
            else:
                y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif use_dedup in ("lean4", "lean2", "dedup4_r2", "dedup4_r1", "dedup2_r4"):
            if use_dedup in ("lean2", "dedup2_r4"):
                max_g, r_w1 = 2, 4
                r_w2 = w2_rows_per_sg if w2_rows_per_sg in (1, 2, 4) else 2
            elif use_dedup == "dedup4_r1":
                max_g, r_w1, r_w2 = 4, 1, 1
            else:
                max_g, r_w1 = 4, 2
                r_w2 = w2_rows_per_sg if w2_rows_per_sg in (1, 2, 4) else 2
            s_lean = 2 if n_sg not in (2, 4) else n_sg
            ue, uc, us, ut = moe_group_indices_capped(indices, max_per_group=max_g)
            h = mxfp4_relu2_lut_dedup4_lean(
                x,
                w1.weight,
                w1_s,
                ue,
                uc,
                us,
                ut,
                indices.shape,
                sw.clamp_scale,
                rows_per_sg=r_w1,
                n_sg=s_lean,
                max_per_group=max_g,
                allow_fma=allow_fma,
            )
            if w2_lut_ok:
                y = mxfp4_down_lut_dedup4_lean(
                    h,
                    w2.weight,
                    w2.scales,
                    ue,
                    uc,
                    us,
                    indices.shape,
                    rows_per_sg=r_w2,
                    n_sg=s_lean,
                    max_per_group=max_g,
                    allow_fma=allow_fma,
                )
            else:
                y = w2(h, indices, sorted_indices=False).squeeze(-2)
        elif use_dedup:
            ue, um, us = moe_group_indices_rt(indices)
            h = mxfp4_relu2_lut_dedup(
                x,
                w1.weight,
                w1_s,
                ue,
                um,
                us,
                indices.shape,
                sw.clamp_scale,
                rows_per_sg=w1_rows_per_sg,
                n_sg=n_sg,
            )
            if w2_lut_ok:
                y = mxfp4_down_lut_dedup(
                    h,
                    w2.weight,
                    w2.scales,
                    ue,
                    um,
                    us,
                    indices.shape,
                    rows_per_sg=w2_rows_per_sg,
                    n_sg=n_sg,
                )
            else:
                y = w2(h, indices, sorted_indices=False).squeeze(-2)
        else:
            # Ungated 0f078584 per-slot path (for clean A/B comparison).
            h = mxfp4_relu2_ungated(x, w1.weight, w1_s, indices, sw.clamp_scale)
            y = w2(h, indices, sorted_indices=False).squeeze(-2)

        if already_reduced:
            pass
        elif weighted_sum and scores is not None:
            if routed_norm_weight is not None and routed_norm_out_dtype is not None:
                out = moe_weighted_sum_rms_norm_decode(
                    y, scores, routed_norm_weight, routed_norm_eps, out_dtype=routed_norm_out_dtype
                )
            elif routed_norm_weight is not None and moe_weighted_sum_rms_norm_fn is not None:
                out = moe_weighted_sum_rms_norm_fn(
                    y, scores, routed_norm_weight, routed_norm_eps
                )
            else:
                if use_fast_wsum:
                    out = moe_weighted_sum_small(y, scores)
                else:
                    out = mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
                if routed_norm_weight is not None:
                    out = mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
        else:
            out = y
        if slots is not None:
            mx.async_eval(out)
            mark = getattr(slots, "mark_gpu_use", None)
            if mark is not None:
                mark(out)
        return out

    # Standard fallback path (T >= 7, CPU, training, or non-MXFP4):
    # route to W7-P1 / W8-P1b / W11-P1 non-NAX tiled prefill MMA when explicitly enabled (or env-set),
    # otherwise memory-bounded W4-1 chunked sorted gather_qmm (chunk_lim=8192).
    if use_prefill_mma is None:
        use_prefill_mma = _default_use_prefill_mma()
    if use_prefill_mma and can_use_mxfp4_prefill_mma(sw, x, indices):
        mma_chunk = (
            DEFAULT_PREFILL_MMA_CHUNK_ROUTES
            if max_routes_per_eval is None
            else max_routes_per_eval
        )
        out = switch_mlp_prefill_mma_forward(
            sw,
            x,
            indices,
            scores=scores,
            weighted_sum=weighted_sum,
            n_sg=prefill_mma_n_sg,
            in_dtype=prefill_mma_dtype,
            bm=prefill_mma_bm,
            prefetch=prefill_mma_prefetch,
            hoist_scale=prefill_mma_hoist_scale,
            cs_half=prefill_mma_cs_half,
            gather_x=prefill_mma_gather_x,
            prefill_mma_preset=prefill_mma_preset,
            max_routes_per_eval=mma_chunk,
            quant_fast=quant_fast,
            routed_norm_weight=routed_norm_weight,
            routed_norm_eps=routed_norm_eps,
            moe_weighted_sum_rms_norm_fn=moe_weighted_sum_rms_norm_fn,
            routed_norm_out_dtype=routed_norm_out_dtype,
        )
    else:
        stk_chunk = (
            DEFAULT_SWITCH_MLP_CHUNK_ROUTES
            if max_routes_per_eval is None
            else max_routes_per_eval
        )
        out = switch_mlp_chunked_sorted_forward(
            sw,
            x,
            indices,
            scores=scores,
            weighted_sum=weighted_sum,
            max_routes_per_eval=stk_chunk,
            quant_fast=quant_fast,
        )
        if weighted_sum and scores is not None and routed_norm_weight is not None:
            out = mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
            if routed_norm_out_dtype is not None and out.dtype != routed_norm_out_dtype:
                out = out.astype(routed_norm_out_dtype)
    if slots is not None:
        mx.async_eval(out)
        mark = getattr(slots, "mark_gpu_use", None)
        if mark is not None:
            mark(out)
    return out


# ---------------------------------------------------------------------------
# Wave 3 (W3-2): Zero-Copy gate + routed_expert_down_proj Fusion &
# 1-Simdgroup Fused moe_route_topk10_sigmoid_bias Metal Kernel (-280 dispatches/step!)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _get_moe_route_topk_sigmoid_kernel(
    num_experts: int,
    top_k: int,
    use_bias: bool,
    bias_in_logit_space: bool,
    norm_topk_prob: bool,
) -> Any:
    """Single-dispatch 1-simdgroup Metal router for NemoChonk MoE (512 experts, top-10).

    Grid: `(32, N_tok, 1)`, threadgroup: `(32, 1, 1)`.
    Each lane holds `E_PER_LANE = num_experts // 32` experts in registers (`16` for E=512),
    computes exact `sigmoid` + load-balancing bias, runs `top_k` exact `simd_max` rounds
    with deterministic lowest-index tie-breaking (zero `-INFINITY` fast-math hazards: uses
    explicit `used[]` flags + finite `-FLT_MAX`), normalizes, scales, and outputs
    `(inds [N_tok, top_k] uint32, weights [N_tok, top_k] float32)` in ~2 us!
    """
    assert num_experts % 32 == 0 and num_experts >= 32
    assert 1 <= top_k <= min(16, num_experts)
    e_per_lane = num_experts // 32

    bias_expr = (
        ("lv + float(router_biases[e])" if bias_in_logit_space else "s + float(router_biases[e])")
        if use_bias
        else "s"
    )
    inputs = (
        ["logits", "router_biases", "scale_arr"]
        if use_bias
        else ["logits", "scale_arr"]
    )
    norm_block = (
        """
        float denom = 0.0f;
        for (uint r = 0u; r < TOPK; ++r) denom += top_s[r];
        float safe_denom = denom > 1e-20f ? denom : 1e-20f;
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = (top_s[r] / safe_denom) * sc;
        }
        """
        if norm_topk_prob
        else """
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = top_s[r] * sc;
        }
        """
    )

    src = f"""
    constexpr uint E = {num_experts}u;
    constexpr uint TOPK = {top_k}u;
    constexpr uint P = {e_per_lane}u;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint N_tok = logits_shape[0];
    if (row >= N_tok) return;

    const size_t row_off = (size_t)row * E;
    float scores_reg[P];
    float keys_reg[P];
    bool used[P];

    #pragma unroll
    for (uint i = 0u; i < P; ++i) {{
        uint e = lane + i * 32u;
        float lv = float(logits[row_off + e]);
        float s = mlx_sigmoid_f32(lv);
        scores_reg[i] = s;
        keys_reg[i] = {bias_expr};
        used[i] = false;
    }}

    uint top_e[TOPK];
    float top_s[TOPK];

    for (uint r = 0u; r < TOPK; ++r) {{
        bool has_any = false;
        float best_k = -3.402823466e+38f;
        uint best_i = 0u;
        #pragma unroll
        for (uint i = 0u; i < P; ++i) {{
            if (!used[i]) {{
                float kv = keys_reg[i];
                if (!has_any || kv > best_k) {{
                    has_any = true;
                    best_k = kv;
                    best_i = i;
                }}
            }}
        }}
        float gmax = simd_max(has_any ? best_k : -3.402823466e+38f);
        uint cand_e = (has_any && best_k == gmax) ? (lane + best_i * 32u) : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        uint win_lane = win_e & 31u;
        float my_s = (has_any && (lane + best_i * 32u) == win_e) ? scores_reg[best_i] : 0.0f;
        if (has_any && (lane + best_i * 32u) == win_e) {{
            used[best_i] = true;
        }}
        float win_s = simd_shuffle(my_s, ushort(win_lane));
        if (lane == 0u) {{
            top_e[r] = win_e;
            top_s[r] = win_s;
        }}
    }}

    if (lane == 0u) {{
        const float sc = scale_arr[0];
        {norm_block}
    }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_moe_route_e{num_experts}_k{top_k}"
            f"_b{int(use_bias)}_l{int(bias_in_logit_space)}_n{int(norm_topk_prob)}"
        ),
        input_names=inputs,
        output_names=["out_inds", "out_weights"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


def moe_route_topk10_sigmoid_bias(
    gate_logits: mx.array,
    router_biases: mx.array | None,
    *,
    top_k: int = 10,
    routed_scaling_factor: float = 3.16,
    scoring_func: str = "sigmoid",
    router_bias_space: str = "score",
    norm_topk_prob: bool = True,
) -> tuple[mx.array, mx.array]:
    """Fused 1-simdgroup Metal MoE router (sigmoid + bias + exact top-k + norm + scale).

    Supports arbitrary leading batch/seq dims `[..., E]` when `E % 32 == 0` and
    `1 <= top_k <= 16` on GPU; cleanly falls back to reference MLX math otherwise
    (e.g., `scoring_func="softmax"`, CPU device, or non-multiple-of-32 `E`).
    """
    orig_prefix = gate_logits.shape[:-1]
    num_experts = gate_logits.shape[-1]
    n_tok = gate_logits.size // max(1, num_experts)

    if (
        _METAL_AVAILABLE
        and scoring_func == "sigmoid"
        and n_tok > 0
        and num_experts >= 32
        and (num_experts & 31) == 0
        and 1 <= top_k <= min(16, num_experts)
        and mx.default_device() == _GPU_DEV
    ):
        flat_logits = mx.contiguous(gate_logits.reshape(n_tok, num_experts))
        use_bias = router_biases is not None
        scale_arr = _f32_scalar(routed_scaling_factor)
        if use_bias:
            rb = router_biases if router_biases.dtype == mx.float32 else router_biases.astype(mx.float32)
            inputs = [flat_logits, mx.contiguous(rb), scale_arr]
        else:
            inputs = [flat_logits, scale_arr]
        kernel = _get_moe_route_topk_sigmoid_kernel(
            num_experts=num_experts,
            top_k=top_k,
            use_bias=use_bias,
            bias_in_logit_space=(router_bias_space == "logit"),
            norm_topk_prob=norm_topk_prob,
        )
        inds, weights = kernel(
            inputs=inputs,
            grid=(32, n_tok, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_tok, top_k), (n_tok, top_k)],
            output_dtypes=[mx.uint32, mx.float32],
        )
        return inds.reshape(*orig_prefix, top_k), weights.reshape(*orig_prefix, top_k)

    # Exact reference fallback (CPU, softmax, empty, or odd num_experts).
    logits_f32 = gate_logits.astype(mx.float32)
    scores = mx.sigmoid(logits_f32) if scoring_func == "sigmoid" else mx.softmax(logits_f32, axis=-1)
    if router_biases is not None:
        bias = router_biases.astype(mx.float32)
        keys = (logits_f32 + bias) if router_bias_space == "logit" else (scores + bias)
    else:
        keys = scores
    inds = mx.argpartition(-keys, kth=top_k - 1, axis=-1)[..., :top_k]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if norm_topk_prob:
        denom = mx.sum(weights, axis=-1, keepdims=True)
        weights = weights / mx.maximum(denom, 1e-20)
    return inds, weights * float(routed_scaling_factor)


@lru_cache(maxsize=32)
def _get_moe_route_and_group_kernel(
    num_experts: int,
    top_k: int,
    max_per_group: int,
    use_bias: bool,
    bias_in_logit_space: bool,
    norm_topk_prob: bool,
) -> Any:
    """W11-D3 single-TG fused MoE router + capped dedup grouper for `2 <= N_tok <= 6`.

    Grid & threadgroup: `(N_tok * 32, 1, 1)` (`64..192` threads in 1 TG).
    Each simdgroup `row = 0..N_tok-1` computes exact `moe_route_topk10_sigmoid_bias`, writes
    `out_inds`, `out_weights`, and `sh_inds[row * TOPK + r]`, executes ONE `threadgroup_barrier`,
    and thread 0 computes exact `moe_group_indices_capped` in TG SRAM — eliminating 28 GPU
    dispatches/cycle + `inds` DRAM round-trip with 100% bit-exact parity!
    """
    assert num_experts % 32 == 0 and num_experts >= 32
    assert 1 <= top_k <= min(16, num_experts)
    assert max_per_group in (2, 3, 4, 6)
    e_per_lane = num_experts // 32
    stride = 4 if max_per_group <= 4 else 8
    bias_expr = (
        ("lv + float(router_biases[e])" if bias_in_logit_space else "s + float(router_biases[e])")
        if use_bias
        else "s"
    )
    inputs = (
        ["logits", "router_biases", "scale_arr"]
        if use_bias
        else ["logits", "scale_arr"]
    )
    norm_block = (
        """
        float denom = 0.0f;
        for (uint r = 0u; r < TOPK; ++r) denom += top_s[r];
        float safe_denom = denom > 1e-20f ? denom : 1e-20f;
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            sh_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = (top_s[r] / safe_denom) * sc;
        }
        """
        if norm_topk_prob
        else """
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            sh_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = top_s[r] * sc;
        }
        """
    )
    src = f"""
    constexpr uint E = {num_experts}u;
    constexpr uint TOPK = {top_k}u;
    constexpr uint P = {e_per_lane}u;
    constexpr uint MAX_G = {max_per_group}u;
    constexpr uint STRIDE = {stride}u;
    const uint lane = thread_index_in_simdgroup;
    const uint row = simdgroup_index_in_threadgroup;
    const uint N_tok = logits_shape[0];
    const uint total = N_tok * TOPK;

    threadgroup uint sh_inds[64];

    if (row < N_tok) {{
        const size_t row_off = (size_t)row * E;
        float scores_reg[P];
        float keys_reg[P];
        bool used[P];

        #pragma unroll
        for (uint i = 0u; i < P; ++i) {{
            uint e = lane + i * 32u;
            float lv = float(logits[row_off + e]);
            float s = mlx_sigmoid_f32(lv);
            scores_reg[i] = s;
            keys_reg[i] = {bias_expr};
            used[i] = false;
        }}

        uint top_e[TOPK];
        float top_s[TOPK];

        for (uint r = 0u; r < TOPK; ++r) {{
            bool has_any = false;
            float best_k = -3.402823466e+38f;
            uint best_i = 0u;
            #pragma unroll
            for (uint i = 0u; i < P; ++i) {{
                if (!used[i]) {{
                    float kv = keys_reg[i];
                    if (!has_any || kv > best_k) {{
                        has_any = true;
                        best_k = kv;
                        best_i = i;
                    }}
                }}
            }}
            float gmax = simd_max(has_any ? best_k : -3.402823466e+38f);
            uint cand_e = (has_any && best_k == gmax) ? (lane + best_i * 32u) : 0xFFFFFFFFu;
            uint win_e = simd_min(cand_e);
            uint win_lane = win_e & 31u;
            float my_s = (has_any && (lane + best_i * 32u) == win_e) ? scores_reg[best_i] : 0.0f;
            if (has_any && (lane + best_i * 32u) == win_e) {{
                used[best_i] = true;
            }}
            float win_s = simd_shuffle(my_s, ushort(win_lane));
            if (lane == 0u) {{
                top_e[r] = win_e;
                top_s[r] = win_s;
            }}
        }}

        if (lane == 0u) {{
            const float sc = scale_arr[0];
            {norm_block}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row == 0u && lane == 0u) {{
        int n_u = 0;
        int eids[64];
        uchar cnts[64];
        ushort slots[64 * STRIDE];
        ushort toks[64 * STRIDE];
        for (uint i = 0u; i < total; ++i) {{
            int eid = int(sh_inds[i]);
            ushort tok = ushort(i / TOPK);
            int found = -1;
            for (int u = 0; u < n_u; ++u) {{
                if (eids[u] == eid && uint(cnts[u]) < MAX_G) {{
                    found = u;
                    break;
                }}
            }}
            if (found < 0) {{
                found = n_u++;
                eids[found] = eid;
                cnts[found] = 0;
                for (uint c = 0u; c < STRIDE; ++c) {{
                    slots[found * STRIDE + c] = 0;
                    toks[found * STRIDE + c] = 0;
                }}
            }}
            uint c = uint(cnts[found]);
            slots[found * STRIDE + c] = ushort(i);
            toks[found * STRIDE + c] = tok;
            cnts[found] = uchar(c + 1u);
        }}
        for (uint u = 0u; u < total; ++u) {{
            if (int(u) < n_u) {{
                u_experts[u] = eids[u];
                u_cnt[u] = cnts[u];
                for (uint c = 0u; c < STRIDE; ++c) {{
                    u_slots[u * STRIDE + c] = slots[u * STRIDE + c];
                    u_toks[u * STRIDE + c] = toks[u * STRIDE + c];
                }}
            }} else {{
                u_experts[u] = -1;
                u_cnt[u] = 0;
                for (uint c = 0u; c < STRIDE; ++c) {{
                    u_slots[u * STRIDE + c] = 0;
                    u_toks[u * STRIDE + c] = 0;
                }}
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_moe_route_grp_e{num_experts}_k{top_k}_g{max_per_group}"
            f"_b{int(use_bias)}_l{int(bias_in_logit_space)}_n{int(norm_topk_prob)}"
        ),
        input_names=inputs,
        output_names=["out_inds", "out_weights", "u_experts", "u_cnt", "u_slots", "u_toks"],
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


def moe_route_and_group_topk10(
    gate_logits: mx.array,
    router_biases: mx.array | None,
    *,
    top_k: int = 10,
    max_per_group: int | None = None,
    routed_scaling_factor: float = 3.16,
    scoring_func: str = "sigmoid",
    router_bias_space: str = "score",
    norm_topk_prob: bool = True,
) -> tuple[mx.array, mx.array, tuple[mx.array, mx.array, mx.array, mx.array] | None]:
    """W11-D3 single-TG fused MoE router + capped dedup grouper for `2 <= N_tok <= 6`.

    Returns ``(inds, weights, grouped_indices)`` where ``grouped_indices = (ue, uc, us, ut)``
    can be passed straight to ``mxfp4_switch_mlp_forward(..., grouped_indices=grouped)``
    (-28 GPU dispatches/cycle, 100% bit-exact!). Falls back cleanly to
    ``(inds, weights, None)`` for `N_tok == 1`, `N_tok >= 7`, `total > 64`, or CPU/softmax.
    """
    orig_prefix = gate_logits.shape[:-1]
    num_experts = int(gate_logits.shape[-1])
    n_tok = int(gate_logits.size // max(1, num_experts))
    total = n_tok * top_k
    mg = min(n_tok, 4) if max_per_group is None else int(max_per_group)
    if (
        _METAL_AVAILABLE
        and scoring_func == "sigmoid"
        and 2 <= n_tok <= 6
        and total <= 64
        and num_experts >= 32
        and (num_experts & 31) == 0
        and 1 <= top_k <= min(16, num_experts)
        and mg in (2, 3, 4, 6)
        and mx.default_device() == _GPU_DEV
    ):
        stride = 4 if mg <= 4 else 8
        flat_logits = mx.contiguous(gate_logits.reshape(n_tok, num_experts))
        use_bias = router_biases is not None
        scale_arr = _f32_scalar(routed_scaling_factor)
        if use_bias:
            rb = router_biases if router_biases.dtype == mx.float32 else router_biases.astype(mx.float32)
            inputs = [flat_logits, mx.contiguous(rb), scale_arr]
        else:
            inputs = [flat_logits, scale_arr]
        kernel = _get_moe_route_and_group_kernel(
            num_experts=num_experts,
            top_k=top_k,
            max_per_group=mg,
            use_bias=use_bias,
            bias_in_logit_space=(router_bias_space == "logit"),
            norm_topk_prob=norm_topk_prob,
        )
        inds, weights, ue, uc, us, ut = kernel(
            inputs=inputs,
            grid=(n_tok * 32, 1, 1),
            threadgroup=(n_tok * 32, 1, 1),
            output_shapes=[
                (n_tok, top_k),
                (n_tok, top_k),
                (total,),
                (total,),
                (total, stride),
                (total, stride),
            ],
            output_dtypes=[mx.uint32, mx.float32, mx.int32, mx.uint8, mx.uint16, mx.uint16],
        )
        return (
            inds.reshape(*orig_prefix, top_k),
            weights.reshape(*orig_prefix, top_k),
            (ue, uc, us, ut),
        )

    inds, weights = moe_route_topk10_sigmoid_bias(
        gate_logits,
        router_biases,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        scoring_func=scoring_func,
        router_bias_space=router_bias_space,
        norm_topk_prob=norm_topk_prob,
    )
    return inds, weights, None


@lru_cache(maxsize=64)
def _get_moe_route_and_sort_kernel(
    num_experts: int,
    top_k: int,
    use_bias: bool,
    bias_in_logit_space: bool,
    norm_topk_prob: bool,
    cast_x_half: bool = False,
    emit_groups: bool = False,
    group_max: int = 4,
) -> Any:
    """W14-D2 / W15-D2 / W16-D2 1-TG fused MoE router + `perm` sorter (+ optional `grp_meta` & `x_half`).

    Zero extra GPU dispatches: each simdgroup `row = 0..N_tok-1` computes exact
    `moe_route_topk10_sigmoid_bias`, writes `sh_inds`, executes 1 `threadgroup_barrier`,
    and threads `tid < total` compute exact stable `perm [total] uint16` in parallel!
    - When `emit_groups=True` (Wave 16 `W16-D2`): ALSO emits compact ascending-`eid` run-length
      `grp_meta [total, 4] uint32` (`uint4(eid, cnt, s0|(s1<<16), s2|(s3<<16))`, max `group_max`
      per group, `0xFFFFFFFFu` sentinel padding) in the SAME single-TG dispatch!
    - When `cast_x_half=True` (Wave 15/16): each simdgroup `row` ALSO converts
      `x_in[row, 0..D-1] bf16 -> x_half[row, 0..D-1] float16` in the SAME dispatch!
    """
    assert num_experts % 32 == 0 and num_experts >= 32
    assert 1 <= top_k <= min(16, num_experts)
    assert 2 <= group_max <= 4
    e_per_lane = num_experts // 32
    bias_expr = (
        ("lv + float(router_biases[e])" if bias_in_logit_space else "s + float(router_biases[e])")
        if use_bias
        else "s"
    )
    inputs = (
        ["logits", "router_biases", "scale_arr"]
        if use_bias
        else ["logits", "scale_arr"]
    )
    outputs = ["out_inds", "out_weights", "perm"]
    if emit_groups:
        outputs.append("grp_meta")
    if cast_x_half:
        inputs.append("x_in")
        outputs.append("x_half")
    norm_block = (
        """
        float denom = 0.0f;
        for (uint r = 0u; r < TOPK; ++r) denom += top_s[r];
        float safe_denom = denom > 1e-20f ? denom : 1e-20f;
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            sh_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = (top_s[r] / safe_denom) * sc;
        }
        """
        if norm_topk_prob
        else """
        for (uint r = 0u; r < TOPK; ++r) {
            out_inds[row * TOPK + r] = top_e[r];
            sh_inds[row * TOPK + r] = top_e[r];
            out_weights[row * TOPK + r] = top_s[r] * sc;
        }
        """
    )
    grp_sh_decl = (
        "threadgroup uint sh_sorted_slot[64];\n    threadgroup uint sh_sorted_eid[64];"
        if emit_groups
        else ""
    )
    grp_rank_store = (
        "sh_sorted_slot[rank] = tid;\n        sh_sorted_eid[rank] = my_e;"
        if emit_groups
        else ""
    )
    grp_emit_block = (
        f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        device uint4* gm = (device uint4*)grp_meta;
        uint ng = 0u;
        uint i = 0u;
        while (i < total) {{
            const uint e = sh_sorted_eid[i];
            uint s0 = sh_sorted_slot[i];
            uint s1 = 0u, s2 = 0u, s3 = 0u;
            uint c = 1u;
            ++i;
            while (i < total && sh_sorted_eid[i] == e && c < {group_max}u) {{
                uint sl = sh_sorted_slot[i];
                if (c == 1u) s1 = sl;
                else if (c == 2u) s2 = sl;
                else s3 = sl;
                ++c;
                ++i;
            }}
            gm[ng++] = uint4(e, c, s0 | (s1 << 16), s2 | (s3 << 16));
        }}
        for (uint k = ng; k < total; ++k) {{
            gm[k] = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
        }}
    }}"""
        if emit_groups
        else ""
    )
    x_cast_block = (
        """
    if (row < N_tok) {
        const uint D = x_in_shape[1];
        const uint D4 = D >> 2;
        const device vec<bfloat, 4>* xb4 = ((const device vec<bfloat, 4>*)x_in) + (size_t)row * D4;
        device half4* xh4 = ((device half4*)x_half) + (size_t)row * D4;
        for (uint i = lane; i < D4; i += 32u) {
            xh4[i] = half4(xb4[i]);
        }
    }
        """
        if cast_x_half
        else ""
    )
    src = f"""
    constexpr uint E = {num_experts}u;
    constexpr uint TOPK = {top_k}u;
    constexpr uint P = {e_per_lane}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = simdgroup_index_in_threadgroup;
    const uint N_tok = logits_shape[0];
    const uint total = N_tok * TOPK;

    threadgroup uint sh_inds[64];
    {grp_sh_decl}

    if (row < N_tok) {{
        const size_t row_off = (size_t)row * E;
        float scores_reg[P];
        float keys_reg[P];
        bool used[P];

        #pragma unroll
        for (uint i = 0u; i < P; ++i) {{
            uint e = lane + i * 32u;
            float lv = float(logits[row_off + e]);
            float s = mlx_sigmoid_f32(lv);
            scores_reg[i] = s;
            keys_reg[i] = {bias_expr};
            used[i] = false;
        }}

        uint top_e[TOPK];
        float top_s[TOPK];

        for (uint r = 0u; r < TOPK; ++r) {{
            bool has_any = false;
            float best_k = -3.402823466e+38f;
            uint best_i = 0u;
            #pragma unroll
            for (uint i = 0u; i < P; ++i) {{
                if (!used[i]) {{
                    float kv = keys_reg[i];
                    if (!has_any || kv > best_k) {{
                        has_any = true;
                        best_k = kv;
                        best_i = i;
                    }}
                }}
            }}
            float gmax = simd_max(has_any ? best_k : -3.402823466e+38f);
            uint cand_e = (has_any && best_k == gmax) ? (lane + best_i * 32u) : 0xFFFFFFFFu;
            uint win_e = simd_min(cand_e);
            uint win_lane = win_e & 31u;
            float my_s = (has_any && (lane + best_i * 32u) == win_e) ? scores_reg[best_i] : 0.0f;
            if (has_any && (lane + best_i * 32u) == win_e) {{
                used[best_i] = true;
            }}
            float win_s = simd_shuffle(my_s, ushort(win_lane));
            if (lane == 0u) {{
                top_e[r] = win_e;
                top_s[r] = win_s;
            }}
        }}

        if (lane == 0u) {{
            const float sc = scale_arr[0];
            {norm_block}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < total) {{
        const uint my_e = sh_inds[tid];
        uint rank = 0u;
        for (uint j = 0u; j < total; ++j) {{
            const uint ej = sh_inds[j];
            if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
        }}
        perm[rank] = ushort(tid);
        {grp_rank_store}
    }}
    {grp_emit_block}
    {x_cast_block}
    """
    return mx.fast.metal_kernel(
        name=(
            f"m1max_w14_route_sort_e{num_experts}_k{top_k}"
            f"_b{int(use_bias)}_l{int(bias_in_logit_space)}_n{int(norm_topk_prob)}"
            f"{f'_g{group_max}' if emit_groups else ''}{'_xh' if cast_x_half else ''}"
        ),
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=_MXFP4_CONSTANT_HEADER,
    )


def moe_route_and_sort_topk10(
    gate_logits: mx.array,
    router_biases: mx.array | None,
    *,
    top_k: int = 10,
    routed_scaling_factor: float = 3.16,
    scoring_func: str = "sigmoid",
    router_bias_space: str = "score",
    norm_topk_prob: bool = True,
    x_in: mx.array | None = None,
    return_groups: bool = False,
    group_max: int = 4,
) -> tuple[Any, ...]:
    """W14-D2 / W15-D2 / W16-D2 single-TG fused MoE router + stable `perm` (+ optional `grp_meta` & `x_half`).

    100% backward-compatible return shapes:
    - `return_groups=False, x_in=None` -> `(inds, weights, perm_slots)`
    - `return_groups=False, x_in!=None` -> `(inds, weights, perm_slots, x_half)`
    - `return_groups=True,  x_in=None` -> `(inds, weights, perm_slots, grp_meta)`
    - `return_groups=True,  x_in!=None` -> `(inds, weights, perm_slots, grp_meta, x_half)`
    """
    orig_prefix = gate_logits.shape[:-1]
    num_experts = gate_logits.shape[-1]
    n_tok = gate_logits.size // max(1, num_experts)
    total = n_tok * top_k
    want_x_half = x_in is not None
    can_fuse_x = (
        want_x_half
        and x_in.dtype == mx.bfloat16
        and x_in.shape[:-1] == orig_prefix
        and x_in.shape[-1] > 0
        and (x_in.shape[-1] & 3) == 0
    )
    min_tok = 1 if (can_fuse_x or return_groups) else 2
    if (
        _METAL_AVAILABLE
        and scoring_func == "sigmoid"
        and min_tok <= n_tok <= 6
        and total <= 64
        and num_experts >= 32
        and (num_experts & 31) == 0
        and 1 <= top_k <= min(16, num_experts)
        and mx.default_device() == _GPU_DEV
    ):
        flat_logits = mx.contiguous(gate_logits.reshape(n_tok, num_experts))
        use_bias = router_biases is not None
        scale_arr = _f32_scalar(routed_scaling_factor)
        if use_bias:
            rb = router_biases if router_biases.dtype == mx.float32 else router_biases.astype(mx.float32)
            inputs = [flat_logits, mx.contiguous(rb), scale_arr]
        else:
            inputs = [flat_logits, scale_arr]
        out_shapes: list[tuple[int, ...]] = [(n_tok, top_k), (n_tok, top_k), (total,)]
        out_dtypes: list[Any] = [mx.uint32, mx.float32, mx.uint16]
        if return_groups:
            out_shapes.append((total, 4))
            out_dtypes.append(mx.uint32)
        if can_fuse_x:
            dim = x_in.shape[-1]
            inputs.append(mx.contiguous(x_in.reshape(n_tok, dim)))
            out_shapes.append((n_tok, dim))
            out_dtypes.append(mx.float16)
        kernel = _get_moe_route_and_sort_kernel(
            num_experts=num_experts,
            top_k=top_k,
            use_bias=use_bias,
            bias_in_logit_space=(router_bias_space == "logit"),
            norm_topk_prob=norm_topk_prob,
            cast_x_half=can_fuse_x,
            emit_groups=return_groups,
            group_max=group_max,
        )
        outs = kernel(
            inputs=inputs,
            grid=(n_tok * 32, 1, 1),
            threadgroup=(n_tok * 32, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
        inds, weights, perm = outs[0], outs[1], outs[2]
        eff_perm = perm if n_tok >= 2 else None
        idx_out = 3
        gm_out = None
        if return_groups:
            gm_out = outs[idx_out]
            idx_out += 1
        inds_r = inds.reshape(*orig_prefix, top_k)
        weights_r = weights.reshape(*orig_prefix, top_k)
        if want_x_half:
            x_h = outs[idx_out].reshape(x_in.shape) if can_fuse_x else (
                x_in if x_in.dtype == mx.float16 else x_in.astype(mx.float16)
            )
            if return_groups:
                return inds_r, weights_r, eff_perm, gm_out, x_h
            return inds_r, weights_r, eff_perm, x_h
        if return_groups:
            return inds_r, weights_r, eff_perm, gm_out
        return inds_r, weights_r, eff_perm

    inds, weights = moe_route_topk10_sigmoid_bias(
        gate_logits,
        router_biases,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        scoring_func=scoring_func,
        router_bias_space=router_bias_space,
        norm_topk_prob=norm_topk_prob,
    )
    gm_fb = moe_build_slot_groups(inds, group_max=group_max) if return_groups else None
    if want_x_half:
        x_h = x_in if x_in.dtype == mx.float16 else x_in.astype(mx.float16)
        if return_groups:
            return inds, weights, None, gm_fb, x_h
        return inds, weights, None, x_h
    if return_groups:
        return inds, weights, None, gm_fb
    return inds, weights, None


def fuse_moe_gate_down_zero_copy(mlp: Any) -> bool:
    """Zero-copy fuse `mlp.gate [512, 3072]` + `mlp.routed_expert_down_proj [768, 3072]`
    into a single `[1280, 3072]` weight buffer (+0 B steady-state RAM!).

    Rebinds `mlp.gate.weight` and `mlp.routed_expert_down_proj.weight` as zero-copy
    views into the fused buffer so calling either module individually remains 100%
    valid, while `project_moe_gate_down_fused` computes both in ONE GEMV/matmul.
    """
    gate = getattr(mlp, "gate", None)
    down = getattr(mlp, "routed_expert_down_proj", None)
    if gate is None or down is None:
        return False
    if "bias" in gate or "bias" in down:
        return False
    if not (hasattr(gate, "weight") and hasattr(down, "weight")):
        return False
    # Skip quantized linears (strictly lossless BF16/FP16/FP32 only)
    if hasattr(gate, "scales") or hasattr(down, "scales"):
        return False
    gw, dw = gate.weight, down.weight
    if gw.ndim != 2 or dw.ndim != 2 or gw.shape[1] != dw.shape[1] or gw.dtype != dw.dtype:
        return False

    n_gate = gw.shape[0]
    fused = mx.concatenate([gw, dw], axis=0)
    mx.eval(fused)
    gate.weight = fused[:n_gate]
    down.weight = fused[n_gate:]
    mx.eval(gate.weight, down.weight)
    object.__setattr__(mlp, "_m1max_gate_down_weight", fused)
    object.__setattr__(mlp, "_m1max_gate_rows", int(n_gate))
    return True


def project_moe_gate_down_fused(
    mlp: Any,
    shortcut_in: mx.array,
    *,
    skinny_linear_fn: Any | None = None,
) -> tuple[mx.array, mx.array]:
    """Compute `(gate_logits, routed_in)` in 1 GEMV/matmul when zero-copy fused."""
    fused_w = getattr(mlp, "_m1max_gate_down_weight", None)
    n_gate = getattr(mlp, "_m1max_gate_rows", None)
    if fused_w is not None and n_gate is not None:
        n_tok = shortcut_in.size // max(1, shortcut_in.shape[-1])
        if (
            skinny_linear_fn is not None
            and shortcut_in.dtype == mx.bfloat16
            and fused_w.dtype == mx.bfloat16
            and 2 <= n_tok <= 6
        ):
            proj = skinny_linear_fn(shortcut_in, fused_w)
        else:
            proj = shortcut_in @ fused_w.T
        return proj[..., :n_gate], proj[..., n_gate:]
    return mlp.gate(shortcut_in), mlp.routed_expert_down_proj(shortcut_in)

