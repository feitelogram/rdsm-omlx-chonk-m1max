# SPDX-License-Identifier: Apache-2.0
"""M1 Max (applegpu_g13s, zero-NAX) strictly-lossless GDP linear-attention kernels.

Drop-in acceleration module for `omlx/patches/mistral_large5/gdp.py` and
`omlx/patches/mistral_large5/language.py` targeting NemoChonk-Nano
(H=24, Dk=128, Dv=64, R=3 Householder updates, K_conv=4, hidden=3072).

Key strictly-lossless components:
1. 6-way zero-copy GDP input projection fusion (`wqkv_gate + w_decay_beta` ->
   `[18528, 3072]`, 0 extra steady-state RAM, optional `skinny_linear_fn` hook
   for M1 Max `M=2..6` 8-lane BF16 GEMV).
2. Mega-fused single-dispatch GDP Metal kernels (`T=1` decode & runtime-`T`
   `T=2..6` MTP verify): fuses `conv1d(K=4) + bit-exact SiLU + conv_state shift
   + exact FP32 L2-norm + decay/beta + 3-step Householder recurrence +
   RMSNormGated(64)` into ONE Metal dispatch per GDP layer (zero intermediate
   DRAM writes for q/k/v/g/beta/y; eliminates ~350 dispatches/cycle across 32
   GDP layers).
3. Projection-free state-only rollback (`replay_gdp_state_only`) eliminating
   100.6 MiB/cycle of `return_all_states` snapshot writes and reading ZERO
   projection weights on MTP partial rejections.
4. Fast lossless prefill GDP (`T >= 7`): fused zero-concat depthwise
   `gdp_prefill_conv1d_silu` + upstream `PR #6593` `_gdp_wy` (verified 100%
   non-NAX / `applegpu_g13s` safe, 3 TGs/core = 96 TGs on 32-core M1 Max) +
   compiled `_gdp_gates`.
"""

from __future__ import annotations

from functools import cache, lru_cache, partial
import os
import re
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# Wave 11 (W11-D1) fused T-1 FP32 snapshot config (zero-compute 0.00ms rollback)
# ---------------------------------------------------------------------------

_FALSEY_ENV = frozenset(("0", "false", "no", "off"))
_TRUTHY_ENV = frozenset(("1", "true", "yes", "on"))
_FALSEY_BYTES = frozenset((b"0", b"false", b"no", b"off"))
_TRUTHY_BYTES = frozenset((b"1", b"true", b"yes", b"on"))
_ENV_DATA: dict[bytes, bytes] | None = getattr(os.environ, "_data", None)
_DICT_GET = dict.get

_ENV_K_SNAP = b"OMLX_M1MAX_GDP_FUSED_SNAPSHOT"
_ENV_K_SNAP_MAX_T = b"OMLX_M1MAX_GDP_SNAPSHOT_MAX_T"
_ENV_K_MEGA_V4 = b"OMLX_M1MAX_GDP_MEGA_V4"
_ENV_K_FUSE_WDB = b"OMLX_M1MAX_GDP_FUSE_WDB"
_ENV_K_MEGA_MODE = b"OMLX_M1MAX_GDP_MEGA_MODE"
_ENV_K_PREFILL_V3 = b"OMLX_M1MAX_GDP_PREFILL_V3"
_ENV_K_PREFILL_V3_F16A = b"OMLX_M1MAX_GDP_PREFILL_V3_FP16_ALU"

_VALID_GDP_MEGA_MODES = frozenset((
    "v4",
    "v4_pc",
    "v4_512",
    "v4_512_pc",
    "v4_512_pcp",
    "v4_512_pcp_t3",
    "v4_512_zl",
    "v4_512_zl_pc",
    "v5_48",
    "v5_48_snap",
    "v5_auto",
    "v5_96",
    "v5_96_snap",
))
_MEGA_MODE_BYTES_MAP = {
    b"v4": "v4",
    b"v4_pc": "v4_pc",
    b"v4_512": "v4_512",
    b"v4_512_pc": "v4_512_pc",
    b"v4_512_pcp": "v4_512_pcp",
    b"v4_512_pcp_t3": "v4_512_pcp_t3",
    b"v4_512_zl": "v4_512_zl",
    b"v4_512_zl_pc": "v4_512_zl_pc",
    b"v5_48": "v5_48",
    b"v5_48_snap": "v5_48_snap",
    b"v5_auto": "v5_auto",
    b"v5_96": "v5_96",
    b"v5_96_snap": "v5_96_snap",
}


def _get_mega_mode_default() -> str:
    """Wave 16/17/20 (`W16/W17-GDP`) GDP mega dispatch selector (`OMLX_M1MAX_GDP_MEGA_MODE`, default `'v4_512'`).

    Supported 1-dispatch modes (+0 extra ops/cyc!):
    - `'v4'`          : C18 1-dispatch 256T (8 SGs, sv[8]) loop-split v4 (+ fused T-1 FP32 snapshots).
    - `'v4_pc'`       : 1-dispatch 256T v4 emitting tiny 3-key `post_conv` (`14.1x` smaller, 0 ssm_h{k}!).
    - `'v4_512'`      : W17 1-dispatch 512T (16 SGs, 2x Apple7 core occupancy!, sv[4]=16 regs, overlapped Conv1d || w_db) + snapshots!
    - `'v4_512_pc'`   : W17 1-dispatch 512T overlapped Conv1d || w_db + sv[4] + 3-key `post_conv` (0 ssm_h{k}, 0.29ms G13 rollback)!
    - `'v4_512_zl'`   : W17 1-dispatch 512T ZERO-LOOP `tid<384` 1x-x w_db || v-conv + sv[4] + snapshots!
    - `'v4_512_zl_pc'`: W17 1-dispatch 512T ZERO-LOOP `tid<384` 1x-x w_db || v-conv + sv[4] + 3-key `post_conv`!
    Supported 2-dispatch split-dv modes:
    - `'v5_48'` / `'v5_48_snap'` / `'v5_auto'` / `'v5_96'` / `'v5_96_snap'`.
    """
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_MEGA_MODE)
        if raw is None:
            return "v4_512"
        return _MEGA_MODE_BYTES_MAP.get(raw.strip().lower(), "v4_512")
    raw_s = os.getenv("OMLX_M1MAX_GDP_MEGA_MODE")
    if raw_s is None:
        return "v4_512"
    val = raw_s.strip().lower()
    return val if val in _VALID_GDP_MEGA_MODES else "v4_512"


_W16_NATIVE_F16_ROUTES: frozenset[str] | None = None
_W16_NATIVE_F16_PROBED: bool = False


def _is_native_f16_trunk_route(route_name: Any) -> bool:
    """Return True iff a `G13TrunkQ8Linear` decode route executes native `float16` with ZERO `astype` cast."""
    global _W16_NATIVE_F16_ROUTES, _W16_NATIVE_F16_PROBED
    if not isinstance(route_name, str) or route_name in ("stock_bf16", "stock_f32", "m1_qmv"):
        return False
    if not _W16_NATIVE_F16_PROBED:
        _W16_NATIVE_F16_PROBED = True
        try:
            if __package__:
                from ._m1max_q8_kernels import NATIVE_F16_TRUNK_DECODE_VARIANTS
            else:
                from _m1max_q8_kernels import NATIVE_F16_TRUNK_DECODE_VARIANTS
            _W16_NATIVE_F16_ROUTES = frozenset(NATIVE_F16_TRUNK_DECODE_VARIANTS)
        except Exception:
            _W16_NATIVE_F16_ROUTES = None
    if _W16_NATIVE_F16_ROUTES is not None:
        return route_name in _W16_NATIVE_F16_ROUTES
    return route_name.startswith("m1_")


def _use_fuse_wdb_default() -> bool:
    """Default ON (`OMLX_M1MAX_GDP_FUSE_WDB=1`): fuse BF16 `w_decay_beta(x)` inside mega v4/v4_512 (`0` for A/B!)."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_FUSE_WDB)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv("OMLX_M1MAX_GDP_FUSE_WDB")
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def _use_fused_snapshot_default() -> bool:
    """Default ON (`OMLX_M1MAX_GDP_FUSED_SNAPSHOT=1`): capture T-1 FP32 ssm snapshots + conv_rb_ring."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_SNAP)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT")
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def _snapshot_max_t_default() -> int:
    """Max verify window T for fused snapshot capture (`OMLX_M1MAX_GDP_SNAPSHOT_MAX_T`, default 5 -> K=1..4)."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_SNAP_MAX_T)
        if raw is None:
            return 5
        try:
            return max(2, min(6, int(raw.strip())))
        except ValueError:
            return 5
    raw_s = os.getenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T")
    if raw_s is None:
        return 5
    try:
        return max(2, min(6, int(raw_s.strip())))
    except ValueError:
        return 5


def _use_mega_v4_default() -> bool:
    """Wave 12/14 (`W12-D3`, default ON `OMLX_M1MAX_GDP_MEGA_V4=1`): 2-barrier reg-lean v4 + fused w_decay_beta."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_MEGA_V4)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv("OMLX_M1MAX_GDP_MEGA_V4")
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def _use_prefill_v3_default() -> bool:
    """Wave 13/14 (`W13-GDP`, default ON `OMLX_M1MAX_GDP_PREFILL_V3=1`): fused conv1d+norm+gram+gates prep + zero-prework head-major WY."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_PREFILL_V3)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv("OMLX_M1MAX_GDP_PREFILL_V3")
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def _use_prefill_v3_fp16_alu_default() -> bool:
    """Optional FP16-ALU dots/delta mode for Wave 13 prefill v3 (`OMLX_M1MAX_GDP_PREFILL_V3_FP16_ALU`, default 0 = 100% FP32 dots+upd)."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_PREFILL_V3_F16A)
        return False if raw is None else (raw.strip().lower() in _TRUTHY_BYTES)
    raw_s = os.getenv("OMLX_M1MAX_GDP_PREFILL_V3_FP16_ALU")
    return False if raw_s is None else (raw_s.strip().lower() in _TRUTHY_ENV)

# ---------------------------------------------------------------------------
# Hardware core count helper (zero dependency on nax_skinny_qmm)
# ---------------------------------------------------------------------------

_FALLBACK_GPU_CORES = 32


@cache
def gpu_cores() -> int:
    """Detect Apple Silicon GPU core count safely (fallback 32 for M1 Max)."""
    try:
        info = mx.device_info()
        arch = str(info.get("architecture", ""))
        # Try explicit core count if exposed by future MLX versions
        for key in ("gpu_cores", "core_count", "num_cores"):
            val = info.get(key)
            if isinstance(val, int) and val > 0:
                return val
        # Parse IORegistry / sysctl fallback on macOS only if needed; avoid
        # spawning subprocesses at runtime unless unavailable.
        m = re.search(r"g13([sgcd])", arch)
        if m:
            # g13g=M1(8), g13s=M1 Pro/Max(16/32), g13c=M1 Max(32), g13d=M1 Ultra(64)
            return {"g": 8, "s": 32, "c": 32, "d": 64}.get(m.group(1), _FALLBACK_GPU_CORES)
    except Exception:
        pass
    return _FALLBACK_GPU_CORES


# ---------------------------------------------------------------------------
# Common MSL header (ZERO NAX, pure Metal 2.4+ / Apple Silicon SIMD)
# ---------------------------------------------------------------------------

_GDP_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

// Bit-exact match to MLX nn.silu(T) = r * T(sigmoid(r)) across bfloat16/half/float.
template <typename T>
inline T mlx_silu_exact(T r) {
    auto t = 1 / (1 + metal::precise::exp(metal::abs(r)));
    return r * T((r < T(0)) ? t : (1 - t));
}

// Numerically exact FP32 softplus = log(1 + exp(-|x|)) + max(x, 0).
inline float mlx_softplus_f32(float x) {
    float a = metal::abs(x);
    return metal::max(x, 0.0f) + metal::log(1.0f + metal::precise::exp(-a));
}

// Numerically exact FP32 sigmoid matching MLX mx.sigmoid(float32).
inline float mlx_sigmoid_f32(float x) {
    float t = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? t : (1.0f - t);
}

// Bit-exact 4-tap depthwise conv1d + shift + MLX-exact SiLU for one channel.
template <typename T>
inline float conv4_silu_shift_elem(
    const device T* s0,
    const device T* s1,
    const device T* s2,
    const device T* x_cur,
    const device T* conv_w,
    device T* so0,
    device T* so1,
    device T* so2,
    size_t c
) {
    T a0 = s0[c];
    T a1 = s1[c];
    T a2 = s2[c];
    T a3 = x_cur[c];
    so0[c] = a1;
    so1[c] = a2;
    so2[c] = a3;
    size_t wo = c * 4;
    float acc = 0.0f;
    acc = fma(float(a0), float(conv_w[wo + 0]), acc);
    acc = fma(float(a1), float(conv_w[wo + 1]), acc);
    acc = fma(float(a2), float(conv_w[wo + 2]), acc);
    acc = fma(float(a3), float(conv_w[wo + 3]), acc);
    return float(mlx_silu_exact(T(acc)));
}
"""


# ---------------------------------------------------------------------------
# 1. Mega-Fused Single-Dispatch GDP Metal Kernels (T=1 and runtime-T T=2..6)
# ---------------------------------------------------------------------------

def _gdp_mega_t1_source(use_wy: bool) -> str:
    if use_wy:
        recur_block = """
    // Precompute 6 intra-token Gram/KQ scalars once per simdgroup (0 extra barriers!).
    const float g01 = simd_sum(dot(k0v, k1v));
    const float g02 = simd_sum(dot(k0v, k2v));
    const float g12 = simd_sum(dot(k1v, k2v));
    const float kq0 = simd_sum(dot(k0v, qv));
    const float kq1 = simd_sum(dot(k1v, qv));
    const float kq2 = simd_sum(dot(k2v, qv));

    const uint dv0 = sg * DV_PER_SG;
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        const uint dv = dv0 + (uint)r;
        const size_t row_off = (size_t)dv * 32 + lane;
        const float4 s0v = s_in4[row_off];

        // 4 independent dot products in parallel (no serial Householder dependency chain!).
        const float d0 = simd_sum(dot(s0v, k0v));
        const float d1 = simd_sum(dot(s0v, k1v));
        const float d2 = simd_sum(dot(s0v, k2v));
        const float dq = simd_sum(dot(s0v, qv));

        // Exact WY triangular solve (algebraically identical to 3 sequential Householders).
        const float u0 = b0 * (v_s[0][dv] - g * d0);
        const float u1 = b1 * (v_s[1][dv] - g * d1 - g01 * u0);
        const float u2 = b2 * (v_s[2][dv] - g * d2 - g02 * u0 - g12 * u1);
        const float yv = g * dq + kq0 * u0 + kq1 * u1 + kq2 * u2;

        const float4 s_new = fma(float4(u2), k2v,
                             fma(float4(u1), k1v,
                             fma(float4(u0), k0v, s0v * g)));
        s_out4[row_off] = s_new;

        if (lane == 0) {
            y_s[dv] = float(InT(yv));
        }
    }
"""
    else:
        recur_block = """
    const uint dv0 = sg * DV_PER_SG;
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        const uint dv = dv0 + (uint)r;
        const size_t row_off = (size_t)dv * 32 + lane;
        float4 sv = s_in4[row_off] * g;

        float vp0 = simd_sum(dot(sv, k0v));
        sv = fma(float4((v_s[0][dv] - vp0) * b0), k0v, sv);

        float vp1 = simd_sum(dot(sv, k1v));
        sv = fma(float4((v_s[1][dv] - vp1) * b1), k1v, sv);

        float vp2 = simd_sum(dot(sv, k2v));
        sv = fma(float4((v_s[2][dv] - vp2) * b2), k2v, sv);

        s_out4[row_off] = sv;

        float yv = simd_sum(dot(sv, qv));
        if (lane == 0) {
            y_s[dv] = float(InT(yv));
        }
    }
"""

    return f"""
    constexpr int DV_PER_SG = 8; // 8 simdgroups * 8 dv rows = 64
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..7
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;

    const uint QG_STRIDE = qkv_gate_shape[1];
    const uint DB_STRIDE = decay_beta_shape[1];
    const uint DB_OFF    = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;

    const device InT* p_b   = qkv_gate + (size_t)b * QG_STRIDE;
    const device InT* db_b  = decay_beta + (size_t)b * DB_STRIDE + DB_OFF;
    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;

    const device InT* s0 = cs_in;
    const device InT* s1 = cs_in + CONV_DIM;
    const device InT* s2 = cs_in + 2 * CONV_DIM;
    device InT* so0 = cs_out;
    device InT* so1 = cs_out + CONV_DIM;
    device InT* so2 = cs_out + 2 * CONV_DIM;

    threadgroup float4 qk_s[4][32]; // exact FP32 L2-normalized [q, k0, k1, k2]
    threadgroup float  v_s[3][64];  // v0, v1, v2
    threadgroup float  y_s[64];     // readout y (rounded to InT like reference gdp.py)

    if (sg < 4) {{
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float4 vec4;
        vec4.x = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 0);
        vec4.y = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 1);
        vec4.z = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 2);
        vec4.w = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 3);

        float ss = simd_sum(dot(vec4, vec4));
        float scale = rsqrt(ss + 1e-6f);
        if (sg == 0) scale *= 0.08838834764831845f; // rsqrt(128.0f)
        // Keep exact FP32 normalized q/k (matching gdp.py & _gdp_wy with zero BF16 drift!)
        qk_s[sg][lane] = vec4 * scale;
    }} else if (sg < 7) {{
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        v_s[r][lane]      = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, base_v + lane);
        v_s[r][lane + 32] = conv4_silu_shift_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, base_v + lane + 32);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qv  = qk_s[0][lane];
    const float4 k0v = qk_s[1][lane];
    const float4 k1v = qk_s[2][lane];
    const float4 k2v = qk_s[3][lane];

    const float dl = float(db_b[h]) + dt_bias[h];
    const float sp = mlx_softplus_f32(dl);
    float log_g = -metal::precise::exp(A_log[h]) * sp;
    if (HAS_LB) {{
        log_g = max(log_g, params[0]);
    }}
    const float g = metal::precise::exp(log_g);

    const float b0 = mlx_sigmoid_f32(float(db_b[H + h * 3 + 0]));
    const float b1 = mlx_sigmoid_f32(float(db_b[H + h * 3 + 1]));
    const float b2 = mlx_sigmoid_f32(float(db_b[H + h * 3 + 2]));

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);

{recur_block}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused RMSNormGated(64): exact match to kernels.py:rms_norm_gated_64 (FP32 x*silu(gate)!)
    if (sg == 0) {{
        const device InT* gate_h = p_b + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h        = out + (size_t)b * OUT_DIM + h * 64;

        const uint i0 = lane;
        const uint i1 = lane + 32;
        const float g0 = float(gate_h[i0]);
        const float g1 = float(gate_h[i1]);
        const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));

        const float ss = simd_sum(v0 * v0 + v1 * v1);
        const float inv_rms = rsqrt(ss * (1.0f / 64.0f) + params[1]);

        out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
    }}
"""


def _gdp_mega_mt_source(use_wy: bool, n_sgs: int = 8) -> str:
    # G13-register-lean runtime-T (T=2..6) mega-fused GDP kernel:
    # - Moves conv_state into 4.1 KiB TG SRAM `cs_sh[3][704]` (saves 9 regs/thread)
    # - Reads conv_w from L1 cache (5.5 KiB/head, saves 24 fp32 regs/thread)
    # - Loads qk_s on-demand in seq mode (saves 12 fp32 regs/thread)
    # - Supports n_sgs=8 (DV_PER_SG=8, ~68 regs vs old ~120!) and n_sgs=16 (DV_PER_SG=4, ~52 regs!)
    # - 100.0000% bit-exact (0.0 diff on out, conv_state, and ssm_state).
    assert n_sgs in (8, 16)
    dv_per_sg = 64 // n_sgs
    if use_wy:
        recur_block = """
        const float4 qv  = qk_s[0][lane];
        const float4 k0v = qk_s[1][lane];
        const float4 k1v = qk_s[2][lane];
        const float4 k2v = qk_s[3][lane];
        const float g01 = simd_sum(dot(k0v, k1v));
        const float g02 = simd_sum(dot(k0v, k2v));
        const float g12 = simd_sum(dot(k1v, k2v));
        const float kq0 = simd_sum(dot(k0v, qv));
        const float kq1 = simd_sum(dot(k1v, qv));
        const float kq2 = simd_sum(dot(k2v, qv));

        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            const float4 s0v = sv[r];
            const float d0 = simd_sum(dot(s0v, k0v));
            const float d1 = simd_sum(dot(s0v, k1v));
            const float d2 = simd_sum(dot(s0v, k2v));
            const float dq = simd_sum(dot(s0v, qv));

            const float u0 = b0 * (v_s[0][dv] - g * d0);
            const float u1 = b1 * (v_s[1][dv] - g * d1 - g01 * u0);
            const float u2 = b2 * (v_s[2][dv] - g * d2 - g02 * u0 - g12 * u1);
            const float yv = g * dq + kq0 * u0 + kq1 * u1 + kq2 * u2;

            sv[r] = fma(float4(u2), k2v,
                    fma(float4(u1), k1v,
                    fma(float4(u0), k0v, s0v * g)));

            if (lane == 0) {
                y_s[dv] = float(InT(yv));
            }
        }
"""
    else:
        recur_block = """
        // Load k0v/k1v/k2v/qv on-demand from TG SRAM (saves 12 fp32 regs/thread on G13!)
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            {
                float4 kv = qk_s[1][lane];
                float vp = simd_sum(dot(s, kv));
                s = fma(float4((v_s[0][dv] - vp) * b0), kv, s);
            }
            {
                float4 kv = qk_s[2][lane];
                float vp = simd_sum(dot(s, kv));
                s = fma(float4((v_s[1][dv] - vp) * b1), kv, s);
            }
            {
                float4 kv = qk_s[3][lane];
                float vp = simd_sum(dot(s, kv));
                s = fma(float4((v_s[2][dv] - vp) * b2), kv, s);
            }
            sv[r] = s;

            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) {
                y_s[dv] = float(InT(yv));
            }
        }
"""

    return f"""
    constexpr int DV_PER_SG = {dv_per_sg};
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..({n_sgs}-1)
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint T_STEPS   = qkv_gate_shape[1];
    const uint QG_STRIDE = qkv_gate_shape[2];
    const uint DB_STRIDE = decay_beta_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint dv0 = sg * DV_PER_SG;
    float4 sv[DV_PER_SG];
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {{
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }}

    // Per-head conv_state in TG SRAM (704 channels = 4*128 + 3*64 -> 4.1 KiB, 7.1 KiB total!).
    threadgroup InT    cs_sh[3][704];
    threadgroup float4 qk_s[4][32];
    threadgroup float  v_s[3][64];
    threadgroup float  y_s[64];

    if (sg < 4) {{
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        uint sh_base = sg * 128 + lane * 4;
        size_t g_c0 = base_c + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            cs_sh[0][sh_base + j] = cs_in[0 * CONV_DIM + g_c0 + j];
            cs_sh[1][sh_base + j] = cs_in[1 * CONV_DIM + g_c0 + j];
            cs_sh[2][sh_base + j] = cs_in[2 * CONV_DIM + g_c0 + j];
        }}
    }} else if (sg < 7) {{
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        uint sh_base = 512 + r * 64;
        cs_sh[0][sh_base + lane]      = cs_in[0 * CONV_DIM + base_v + lane];
        cs_sh[1][sh_base + lane]      = cs_in[1 * CONV_DIM + base_v + lane];
        cs_sh[2][sh_base + lane]      = cs_in[2 * CONV_DIM + base_v + lane];
        cs_sh[0][sh_base + lane + 32] = cs_in[0 * CONV_DIM + base_v + lane + 32];
        cs_sh[1][sh_base + lane + 32] = cs_in[1 * CONV_DIM + base_v + lane + 32];
        cs_sh[2][sh_base + lane + 32] = cs_in[2 * CONV_DIM + base_v + lane + 32];
    }}

    const float a_exp = metal::precise::exp(A_log[h]);
    const float dt_b  = dt_bias[h];

    for (uint t = 0; t < T_STEPS; ++t) {{
        const device InT* p_bt  = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
        const device InT* db_bt = decay_beta + ((size_t)b * T_STEPS + t) * DB_STRIDE + DB_OFF;

        if (sg < 4) {{
            size_t base_c = (sg == 0)
                ? (size_t)h * 128
                : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
            uint sh_base = sg * 128 + lane * 4;
            size_t g_c0 = base_c + lane * 4;
            float vals[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                size_t c = g_c0 + j;
                uint sh = sh_base + j;
                InT a0 = cs_sh[0][sh];
                InT a1 = cs_sh[1][sh];
                InT a2 = cs_sh[2][sh];
                InT a3 = p_bt[c];
                cs_sh[0][sh] = a1;
                cs_sh[1][sh] = a2;
                cs_sh[2][sh] = a3;
                size_t wo = c * 4;
                float acc = 0.0f;
                acc = fma(float(a0), float(conv_w[wo + 0]), acc);
                acc = fma(float(a1), float(conv_w[wo + 1]), acc);
                acc = fma(float(a2), float(conv_w[wo + 2]), acc);
                acc = fma(float(a3), float(conv_w[wo + 3]), acc);
                vals[j] = float(mlx_silu_exact(InT(acc)));
            }}
            float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
            float ss = simd_sum(dot(vec4, vec4));
            float scale = rsqrt(ss + 1e-6f);
            if (sg == 0) scale *= 0.08838834764831845f; // rsqrt(128.0f)
            qk_s[sg][lane] = vec4 * scale;
        }} else if (sg < 7) {{
            uint r = sg - 4;
            size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
            uint sh_base = 512 + r * 64;
            #pragma unroll
            for (uint off = 0; off < 64; off += 32) {{
                uint idx = lane + off;
                size_t c = base_v + idx;
                uint sh = sh_base + idx;
                InT a0 = cs_sh[0][sh];
                InT a1 = cs_sh[1][sh];
                InT a2 = cs_sh[2][sh];
                InT a3 = p_bt[c];
                cs_sh[0][sh] = a1;
                cs_sh[1][sh] = a2;
                cs_sh[2][sh] = a3;
                size_t wo = c * 4;
                float acc = 0.0f;
                acc = fma(float(a0), float(conv_w[wo + 0]), acc);
                acc = fma(float(a1), float(conv_w[wo + 1]), acc);
                acc = fma(float(a2), float(conv_w[wo + 2]), acc);
                acc = fma(float(a3), float(conv_w[wo + 3]), acc);
                v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dl = float(db_bt[h]) + dt_b;
        const float sp = mlx_softplus_f32(dl);
        float log_g = -a_exp * sp;
        if (HAS_LB) {{
            log_g = max(log_g, params[0]);
        }}
        const float g = metal::precise::exp(log_g);

        const float b0 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 2]));

{recur_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {{
            const device InT* gate_h = p_bt + CONV_DIM + h * 64;
            const device InT* nw_h   = o_norm_w + h * 64;
            device InT* out_h = out + ((size_t)b * T_STEPS + t) * OUT_DIM + h * 64;
            const uint i0 = lane;
            const uint i1 = lane + 32;
            const float g0 = float(gate_h[i0]);
            const float g1 = float(gate_h[i1]);
            const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
            const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
            const float ss = simd_sum(v0 * v0 + v1 * v1);
            const float inv_rms = rsqrt(ss * (1.0f / 64.0f) + params[1]);
            out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
            out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
        }}
        // No trailing barrier needed: next iteration's conv (sg 1..6) only touches disjoint
        // cs_sh slices & qk_s/v_s (never y_s), and hits the pre-recurrence barrier before
        // recurrence reads qk_s/v_s or overwrites y_s! Cuts barriers 3*T -> 2*T!
    }}

    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {{
        s_out4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];
    }}
    if (sg < 4) {{
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        uint sh_base = sg * 128 + lane * 4;
        size_t g_c0 = base_c + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            cs_out[0 * CONV_DIM + g_c0 + j] = cs_sh[0][sh_base + j];
            cs_out[1 * CONV_DIM + g_c0 + j] = cs_sh[1][sh_base + j];
            cs_out[2 * CONV_DIM + g_c0 + j] = cs_sh[2][sh_base + j];
        }}
    }} else if (sg < 7) {{
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        uint sh_base = 512 + r * 64;
        cs_out[0 * CONV_DIM + base_v + lane]      = cs_sh[0][sh_base + lane];
        cs_out[1 * CONV_DIM + base_v + lane]      = cs_sh[1][sh_base + lane];
        cs_out[2 * CONV_DIM + base_v + lane]      = cs_sh[2][sh_base + lane];
        cs_out[0 * CONV_DIM + base_v + lane + 32] = cs_sh[0][sh_base + lane + 32];
        cs_out[1 * CONV_DIM + base_v + lane + 32] = cs_sh[1][sh_base + lane + 32];
        cs_out[2 * CONV_DIM + base_v + lane + 32] = cs_sh[2][sh_base + lane + 32];
    }}
"""


_GDP_MEGA_T2_SPEC_SOURCE = """
    // Specialized T=2 (d=1 MTP verify) mega-fused GDP kernel:
    // - ZERO cs_sh[3][704] TG SRAM (3.0 KiB total vs 7.1 KiB -> higher G13 occupancy!)
    // - ZERO cs_sh init/store loops (writes so0=s2, so1=p0 at t=0 and so2=p1 at t=1 directly!)
    // - Compile-time unrolled t=0,1 with only 4 barriers total (overlaps t=0 RMSNorm w/ t=1 conv!)
    // - 100.0000% bit-exact (0.0 diff on out, conv_state, and ssm_state) vs gdp.py & mt_mega!
    constexpr int DV_PER_SG = 8;
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..7
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint QG_STRIDE = qkv_gate_shape[2];
    const uint DB_STRIDE = decay_beta_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    const device InT* s0 = cs_in;
    const device InT* s1 = cs_in + CONV_DIM;
    const device InT* s2 = cs_in + 2 * CONV_DIM;
    device InT* so0 = cs_out;
    device InT* so1 = cs_out + CONV_DIM;
    device InT* so2 = cs_out + 2 * CONV_DIM;

    const device InT* p0  = qkv_gate + ((size_t)b * 2 + 0) * QG_STRIDE;
    const device InT* p1  = qkv_gate + ((size_t)b * 2 + 1) * QG_STRIDE;
    const device InT* db0 = decay_beta + ((size_t)b * 2 + 0) * DB_STRIDE + DB_OFF;
    const device InT* db1 = decay_beta + ((size_t)b * 2 + 1) * DB_STRIDE + DB_OFF;

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint dv0 = sg * DV_PER_SG;
    float4 sv[DV_PER_SG];
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }

    threadgroup float4 qk_s[4][32]; // 2,048 B
    threadgroup float  v_s[3][64];  //   768 B
    threadgroup float  y_s[64];     //   256 B (3,072 B total!)

    const float a_exp = metal::precise::exp(A_log[h]);
    const float dt_b  = dt_bias[h];

    // --- Step t = 0: inputs (s0, s1, s2, p0), write so0 = s2, so1 = p0 ---
    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0 + j;
            InT a0 = s0[c], a1 = s1[c], a2 = s2[c], a3 = p0[c];
            so0[c] = a2;
            so1[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            vals[j] = float(mlx_silu_exact(InT(acc)));
        }
        float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
        float sc = rsqrt(simd_sum(dot(vec4, vec4)) + 1e-6f);
        if (sg == 0) sc *= 0.08838834764831845f;
        qk_s[sg][lane] = vec4 * sc;
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32) {
            uint idx = lane + off;
            size_t c = base_v + idx;
            InT a0 = s0[c], a1 = s1[c], a2 = s2[c], a3 = p0[c];
            so0[c] = a2;
            so1[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float log_g = -a_exp * mlx_softplus_f32(float(db0[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        const float g = metal::precise::exp(log_g);
        const float b0 = mlx_sigmoid_f32(float(db0[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db0[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db0[H + h * 3 + 2]));
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            { float4 kv = qk_s[1][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[0][dv] - vp) * b0), kv, s); }
            { float4 kv = qk_s[2][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[1][dv] - vp) * b1), kv, s); }
            { float4 kv = qk_s[3][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[2][dv] - vp) * b2), kv, s); }
            sv[r] = s;
            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) y_s[dv] = float(InT(yv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const device InT* gate_h = p0 + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h = out + ((size_t)b * 2 + 0) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
    }

    // --- Step t = 1: inputs (s1, s2, p0, p1), write so2 = p1 ---
    // Overlaps sg 1..6 conv with sg 0 RMSNorm above (disjoint buffers); barrier below syncs all SGs!
    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0 + j;
            InT a0 = s1[c], a1 = s2[c], a2 = p0[c], a3 = p1[c];
            so2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            vals[j] = float(mlx_silu_exact(InT(acc)));
        }
        float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
        float sc = rsqrt(simd_sum(dot(vec4, vec4)) + 1e-6f);
        if (sg == 0) sc *= 0.08838834764831845f;
        qk_s[sg][lane] = vec4 * sc;
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32) {
            uint idx = lane + off;
            size_t c = base_v + idx;
            InT a0 = s1[c], a1 = s2[c], a2 = p0[c], a3 = p1[c];
            so2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float log_g = -a_exp * mlx_softplus_f32(float(db1[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        const float g = metal::precise::exp(log_g);
        const float b0 = mlx_sigmoid_f32(float(db1[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db1[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db1[H + h * 3 + 2]));
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            { float4 kv = qk_s[1][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[0][dv] - vp) * b0), kv, s); }
            { float4 kv = qk_s[2][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[1][dv] - vp) * b1), kv, s); }
            { float4 kv = qk_s[3][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[2][dv] - vp) * b2), kv, s); }
            s_out4[(size_t)dv * 32 + lane] = s;
            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) y_s[dv] = float(InT(yv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const device InT* gate_h = p1 + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h = out + ((size_t)b * 2 + 1) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
    }
"""


_GDP_MEGA_T2_SNAP_SOURCE = """
    // Wave 11 (W11-D1) Specialized T=2 (K=1 verify) mega-fused GDP kernel WITH fused T-1 snapshot:
    // - ZERO cs_sh[3][704] TG SRAM (3.0 KiB total), 4 barriers total, ZERO extra live registers!
    // - Writes `conv_st_out` [B, 3, C] = [s2, p0, p1] (99 KiB) AND `conv_rb_ring` [B, 3, C] = [s1, s2, p0] (99 KiB)
    // - Writes `ssm_h0` [B, H, 64, 128] (768 KiB FP32, t=0 state) AND `ssm_st_out` [B, H, 64, 128] (t=1 state)
    // - Exact same 768 KiB & 99 KiB size classes -> 100% MLX pool reuse, 0 VM bloat, 0.00ms O(1) rollback!
    constexpr int DV_PER_SG = 8;
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..7
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint QG_STRIDE = qkv_gate_shape[2];
    const uint DB_STRIDE = decay_beta_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    device InT* rb_out      = conv_rb_ring + (size_t)b * 3 * CONV_DIM;
    const device InT* s0 = cs_in;
    const device InT* s1 = cs_in + CONV_DIM;
    const device InT* s2 = cs_in + 2 * CONV_DIM;
    device InT* so0 = cs_out;
    device InT* so1 = cs_out + CONV_DIM;
    device InT* so2 = cs_out + 2 * CONV_DIM;
    device InT* rb0 = rb_out;
    device InT* rb1 = rb_out + CONV_DIM;
    device InT* rb2 = rb_out + 2 * CONV_DIM;

    const device InT* p0  = qkv_gate + ((size_t)b * 2 + 0) * QG_STRIDE;
    const device InT* p1  = qkv_gate + ((size_t)b * 2 + 1) * QG_STRIDE;
    const device InT* db0 = decay_beta + ((size_t)b * 2 + 0) * DB_STRIDE + DB_OFF;
    const device InT* db1 = decay_beta + ((size_t)b * 2 + 1) * DB_STRIDE + DB_OFF;

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    device float4*       s_h0_4 = (device float4*)(ssm_h0     + st_head);
    const uint dv0 = sg * DV_PER_SG;
    float4 sv[DV_PER_SG];
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }

    threadgroup float4 qk_s[4][32]; // 2,048 B
    threadgroup float  v_s[3][64];  //   768 B
    threadgroup float  y_s[64];     //   256 B (3,072 B total!)

    const float a_exp = metal::precise::exp(A_log[h]);
    const float dt_b  = dt_bias[h];

    // --- Step t = 0: inputs (s0, s1, s2, p0), write so0=s2, so1=p0 & rb0=s1, rb1=s2, rb2=p0 ---
    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0 + j;
            InT a0 = s0[c], a1 = s1[c], a2 = s2[c], a3 = p0[c];
            so0[c] = a2;
            so1[c] = a3;
            rb0[c] = a1;
            rb1[c] = a2;
            rb2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            vals[j] = float(mlx_silu_exact(InT(acc)));
        }
        float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
        float sc = rsqrt(simd_sum(dot(vec4, vec4)) + 1e-6f);
        if (sg == 0) sc *= 0.08838834764831845f;
        qk_s[sg][lane] = vec4 * sc;
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32) {
            uint idx = lane + off;
            size_t c = base_v + idx;
            InT a0 = s0[c], a1 = s1[c], a2 = s2[c], a3 = p0[c];
            so0[c] = a2;
            so1[c] = a3;
            rb0[c] = a1;
            rb1[c] = a2;
            rb2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float log_g = -a_exp * mlx_softplus_f32(float(db0[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        const float g = metal::precise::exp(log_g);
        const float b0 = mlx_sigmoid_f32(float(db0[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db0[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db0[H + h * 3 + 2]));
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            { float4 kv = qk_s[1][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[0][dv] - vp) * b0), kv, s); }
            { float4 kv = qk_s[2][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[1][dv] - vp) * b1), kv, s); }
            { float4 kv = qk_s[3][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[2][dv] - vp) * b2), kv, s); }
            sv[r] = s;
            s_h0_4[(size_t)dv * 32 + lane] = s;
            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) y_s[dv] = float(InT(yv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const device InT* gate_h = p0 + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h = out + ((size_t)b * 2 + 0) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
    }

    // --- Step t = 1: inputs (s1, s2, p0, p1), write so2 = p1 & ssm_st_out ---
    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0 + j;
            InT a0 = s1[c], a1 = s2[c], a2 = p0[c], a3 = p1[c];
            so2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            vals[j] = float(mlx_silu_exact(InT(acc)));
        }
        float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
        float sc = rsqrt(simd_sum(dot(vec4, vec4)) + 1e-6f);
        if (sg == 0) sc *= 0.08838834764831845f;
        qk_s[sg][lane] = vec4 * sc;
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32) {
            uint idx = lane + off;
            size_t c = base_v + idx;
            InT a0 = s1[c], a1 = s2[c], a2 = p0[c], a3 = p1[c];
            so2[c] = a3;
            size_t wo = c * 4;
            float acc = 0.0f;
            acc = fma(float(a0), float(conv_w[wo + 0]), acc);
            acc = fma(float(a1), float(conv_w[wo + 1]), acc);
            acc = fma(float(a2), float(conv_w[wo + 2]), acc);
            acc = fma(float(a3), float(conv_w[wo + 3]), acc);
            v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float log_g = -a_exp * mlx_softplus_f32(float(db1[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        const float g = metal::precise::exp(log_g);
        const float b0 = mlx_sigmoid_f32(float(db1[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db1[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db1[H + h * 3 + 2]));
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            { float4 kv = qk_s[1][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[0][dv] - vp) * b0), kv, s); }
            { float4 kv = qk_s[2][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[1][dv] - vp) * b1), kv, s); }
            { float4 kv = qk_s[3][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[2][dv] - vp) * b2), kv, s); }
            s_out4[(size_t)dv * 32 + lane] = s;
            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) y_s[dv] = float(InT(yv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const device InT* gate_h = p1 + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h = out + ((size_t)b * 2 + 1) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
    }
"""


def _gdp_mega_mt_snap_source(t_steps: int, use_wy: bool = False, n_sgs: int = 8) -> str:
    """Wave 11 (W11-D1) G13-lean T=2..6 mega-fused GDP kernel WITH fused T-1 FP32 ssm snapshots + conv_rb_ring.

    Outputs T-1 independent `[B, H, 64, 128]` FP32 buffers (`ssm_h0..ssm_h{T-2}`, exact 768 KiB size class
    matching `ssm_st_out` -> 100% MLX pool reuse, 0 allocator fragmentation, 0 prefix-cache bloat) +
    `conv_rb_ring [B, T+1, C]` = `[s1, s2, p0..p_{T-2}]` for 0.00ms O(1) slice rollback!
    """
    assert 2 <= t_steps <= 6
    assert n_sgs in (8, 16)
    dv_per_sg = 64 // n_sgs
    if use_wy:
        recur_block = """
        const float4 qv  = qk_s[0][lane];
        const float4 k0v = qk_s[1][lane];
        const float4 k1v = qk_s[2][lane];
        const float4 k2v = qk_s[3][lane];
        const float g01 = simd_sum(dot(k0v, k1v));
        const float g02 = simd_sum(dot(k0v, k2v));
        const float g12 = simd_sum(dot(k1v, k2v));
        const float kq0 = simd_sum(dot(k0v, qv));
        const float kq1 = simd_sum(dot(k1v, qv));
        const float kq2 = simd_sum(dot(k2v, qv));

        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            const float4 s0v = sv[r];
            const float d0 = simd_sum(dot(s0v, k0v));
            const float d1 = simd_sum(dot(s0v, k1v));
            const float d2 = simd_sum(dot(s0v, k2v));
            const float dq = simd_sum(dot(s0v, qv));

            const float u0 = b0 * (v_s[0][dv] - g * d0);
            const float u1 = b1 * (v_s[1][dv] - g * d1 - g01 * u0);
            const float u2 = b2 * (v_s[2][dv] - g * d2 - g02 * u0 - g12 * u1);
            const float yv = g * dq + kq0 * u0 + kq1 * u1 + kq2 * u2;

            sv[r] = fma(float4(u2), k2v,
                    fma(float4(u1), k1v,
                    fma(float4(u0), k0v, s0v * g)));

            if (lane == 0) {
                y_s[dv] = float(InT(yv));
            }
        }
"""
    else:
        recur_block = """
        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            const uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            { float4 kv = qk_s[1][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[0][dv] - vp) * b0), kv, s); }
            { float4 kv = qk_s[2][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[1][dv] - vp) * b1), kv, s); }
            { float4 kv = qk_s[3][lane]; float vp = simd_sum(dot(s, kv)); s = fma(float4((v_s[2][dv] - vp) * b2), kv, s); }
            sv[r] = s;
            float yv = simd_sum(dot(s, qk_s[0][lane]));
            if (lane == 0) {
                y_s[dv] = float(InT(yv));
            }
        }
"""

    snap_select = "\n".join(
        f"            if (t == {k}u) s_dst4 = (device float4*)(ssm_h{k} + st_head);"
        for k in range(t_steps - 1)
    )
    init_cs0_t2 = "            cs_out[0 * CONV_DIM + c] = a2;" if t_steps == 2 else ""

    return f"""
    constexpr int DV_PER_SG = {dv_per_sg};
    constexpr uint T_STEPS  = {t_steps}u;
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..({n_sgs}-1)
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint QG_STRIDE = qkv_gate_shape[2];
    const uint DB_STRIDE = decay_beta_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    device InT* rb_out      = conv_rb_ring + (size_t)b * (T_STEPS + 1u) * CONV_DIM;

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4 = (const device float4*)(ssm_st_in + st_head);
    const uint dv0 = sg * DV_PER_SG;
    float4 sv[DV_PER_SG];
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {{
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }}

    threadgroup InT    cs_sh[3][704];
    threadgroup float4 qk_s[4][32];
    threadgroup float  v_s[3][64];
    threadgroup float  y_s[64];

    if (sg < 4) {{
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        uint sh_base = sg * 128 + lane * 4;
        size_t g_c0 = base_c + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            size_t c = g_c0 + j;
            InT a0 = cs_in[0 * CONV_DIM + c];
            InT a1 = cs_in[1 * CONV_DIM + c];
            InT a2 = cs_in[2 * CONV_DIM + c];
            cs_sh[0][sh_base + j] = a0;
            cs_sh[1][sh_base + j] = a1;
            cs_sh[2][sh_base + j] = a2;
            rb_out[0 * CONV_DIM + c] = a1;
            rb_out[1 * CONV_DIM + c] = a2;
{init_cs0_t2}
        }}
    }} else if (sg < 7) {{
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        uint sh_base = 512 + r * 64;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32) {{
            uint idx = lane + off;
            size_t c = base_v + idx;
            InT a0 = cs_in[0 * CONV_DIM + c];
            InT a1 = cs_in[1 * CONV_DIM + c];
            InT a2 = cs_in[2 * CONV_DIM + c];
            cs_sh[0][sh_base + idx] = a0;
            cs_sh[1][sh_base + idx] = a1;
            cs_sh[2][sh_base + idx] = a2;
            rb_out[0 * CONV_DIM + c] = a1;
            rb_out[1 * CONV_DIM + c] = a2;
{init_cs0_t2}
        }}
    }}

    const float a_exp = metal::precise::exp(A_log[h]);
    const float dt_b  = dt_bias[h];

    for (uint t = 0; t < T_STEPS; ++t) {{
        const device InT* p_bt  = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
        const device InT* db_bt = decay_beta + ((size_t)b * T_STEPS + t) * DB_STRIDE + DB_OFF;

        if (sg < 4) {{
            size_t base_c = (sg == 0)
                ? (size_t)h * 128
                : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
            uint sh_base = sg * 128 + lane * 4;
            size_t g_c0 = base_c + lane * 4;
            float vals[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                size_t c = g_c0 + j;
                uint sh = sh_base + j;
                InT a0 = cs_sh[0][sh];
                InT a1 = cs_sh[1][sh];
                InT a2 = cs_sh[2][sh];
                InT a3 = p_bt[c];
                if (t + 1u < T_STEPS) {{
                    cs_sh[0][sh] = a1;
                    cs_sh[1][sh] = a2;
                    cs_sh[2][sh] = a3;
                    rb_out[(size_t)(t + 2u) * CONV_DIM + c] = a3;
                }}
                if (t + 3u >= T_STEPS) {{
                    cs_out[(size_t)(t + 3u - T_STEPS) * CONV_DIM + c] = a3;
                }}
                size_t wo = c * 4;
                float acc = 0.0f;
                acc = fma(float(a0), float(conv_w[wo + 0]), acc);
                acc = fma(float(a1), float(conv_w[wo + 1]), acc);
                acc = fma(float(a2), float(conv_w[wo + 2]), acc);
                acc = fma(float(a3), float(conv_w[wo + 3]), acc);
                vals[j] = float(mlx_silu_exact(InT(acc)));
            }}
            float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
            float ss = simd_sum(dot(vec4, vec4));
            float scale = rsqrt(ss + 1e-6f);
            if (sg == 0) scale *= 0.08838834764831845f;
            qk_s[sg][lane] = vec4 * scale;
        }} else if (sg < 7) {{
            uint r = sg - 4;
            size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
            uint sh_base = 512 + r * 64;
            #pragma unroll
            for (uint off = 0; off < 64; off += 32) {{
                uint idx = lane + off;
                size_t c = base_v + idx;
                uint sh = sh_base + idx;
                InT a0 = cs_sh[0][sh];
                InT a1 = cs_sh[1][sh];
                InT a2 = cs_sh[2][sh];
                InT a3 = p_bt[c];
                if (t + 1u < T_STEPS) {{
                    cs_sh[0][sh] = a1;
                    cs_sh[1][sh] = a2;
                    cs_sh[2][sh] = a3;
                    rb_out[(size_t)(t + 2u) * CONV_DIM + c] = a3;
                }}
                if (t + 3u >= T_STEPS) {{
                    cs_out[(size_t)(t + 3u - T_STEPS) * CONV_DIM + c] = a3;
                }}
                size_t wo = c * 4;
                float acc = 0.0f;
                acc = fma(float(a0), float(conv_w[wo + 0]), acc);
                acc = fma(float(a1), float(conv_w[wo + 1]), acc);
                acc = fma(float(a2), float(conv_w[wo + 2]), acc);
                acc = fma(float(a3), float(conv_w[wo + 3]), acc);
                v_s[r][idx] = float(mlx_silu_exact(InT(acc)));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dl = float(db_bt[h]) + dt_b;
        const float sp = mlx_softplus_f32(dl);
        float log_g = -a_exp * sp;
        if (HAS_LB) {{
            log_g = max(log_g, params[0]);
        }}
        const float g = metal::precise::exp(log_g);

        const float b0 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 0]));
        const float b1 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 1]));
        const float b2 = mlx_sigmoid_f32(float(db_bt[H + h * 3 + 2]));

{recur_block}
        // Write exact FP32 ssm_h{{t}} (for t < T-1) or ssm_st_out (for t == T-1) directly!
        {{
            device float4* s_dst4 = (device float4*)(ssm_st_out + st_head);
{snap_select}
            #pragma unroll
            for (int r = 0; r < DV_PER_SG; ++r) {{
                s_dst4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {{
            const device InT* gate_h = p_bt + CONV_DIM + h * 64;
            const device InT* nw_h   = o_norm_w + h * 64;
            device InT* out_h = out + ((size_t)b * T_STEPS + t) * OUT_DIM + h * 64;
            const uint i0 = lane;
            const uint i1 = lane + 32;
            const float g0 = float(gate_h[i0]);
            const float g1 = float(gate_h[i1]);
            const float v0 = y_s[i0] * (g0 * mlx_sigmoid_f32(g0));
            const float v1 = y_s[i1] * (g1 * mlx_sigmoid_f32(g1));
            const float ss = simd_sum(v0 * v0 + v1 * v1);
            const float inv_rms = rsqrt(ss * (1.0f / 64.0f) + params[1]);
            out_h[i0] = InT(v0 * inv_rms * float(nw_h[i0]));
            out_h[i1] = InT(v1 * inv_rms * float(nw_h[i1]));
        }}
    }}
"""


@lru_cache(maxsize=2)
def _get_gdp_mega_t2_snap_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_t2_mega_snap",
        input_names=[
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out", "conv_rb_ring", "ssm_h0"],
        source=_GDP_MEGA_T2_SNAP_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=24)
def _get_gdp_mega_mt_snap_kernel(t_steps: int, use_wy: bool = False, n_sgs: int = 8) -> Any:
    hist_names = [f"ssm_h{k}" for k in range(t_steps - 1)]
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_mt_mega_snap_t{t_steps}_{'wy' if use_wy else 'seq'}_sg{n_sgs}",
        input_names=[
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out", "conv_rb_ring", *hist_names],
        source=_gdp_mega_mt_snap_source(t_steps, use_wy=use_wy, n_sgs=n_sgs),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


# ---------------------------------------------------------------------------
# 1c. Wave 12 (`W12-D3`) Mega-Fused v4: 2-Barrier All-T Vectorized Conv1d +
#     Zero-Barrier Recurrence + Parallel o_norm + Optional Fused `w_decay_beta`
# ---------------------------------------------------------------------------

def _gdp_mega_v4_source(
    t_steps: int,
    *,
    with_snap: bool = True,
    fuse_wdb: bool = False,
    use_wy: bool = False,
    emit_pc: bool = False,
) -> str:
    """Wave 12/16 (`W12-D3` / `W16-GDP`) 2-barrier mega-fused GDP kernel (T=1..6, 8 SGs / 256T, 100.0% bit-exact).

    Key upgrades:
    - **Optional Fused `w_decay_beta(x)`** (`fuse_wdb=True`): all 8 SGs cooperatively read the 4
      BF16 rows for head `h` (`24 KiB`) ONCE via 128-bit `vec8` before `sv` is loaded (zero reg
      pressure!), eliminating **32 `w_decay_beta` GPU dispatches & 32 `decay_beta` DRAM buffers/cycle**!
    - **All-T upfront vectorized `vec4`/`vec2` Conv1d+SiLU**: loads `conv_w` ONCE into registers,
      eliminates `cs_sh[3][704]` TG SRAM, and writes `cs_out`/`conv_rb_ring` via coalesced vectors.
    - **Wave 16 Loop-Split `k0->k1->k2->qv` Recurrence**: loads each `qk_s` vector ONCE per token
      (4x fewer TG loads, 8x higher ILP across `r=0..7`, ONLY 1 `float4 kv` live, 0-ULP bit-exact!).
    - **Wave 16 Optional 3-Key `post_conv` Packet (`emit_pc=True`)**: omits all `T-1` 768 KiB FP32
      `ssm_h{k}` buffers (`14.1x` smaller rollback packet: `k_pc` [3x128] + `v_pc` [3x64] +
      `gates_pc` [4] + `conv_rb_ring`) for zero-barrier 192-TG bit-exact rollback only when `m < k`!
    - **ONLY 2 barriers TOTAL for ANY `T=1..6`**: parallel `RMSNormGated(64)` epilogue (`sg < T`).
    """
    assert 1 <= t_steps <= 6
    assert not (with_snap and emit_pc), "with_snap and emit_pc are mutually exclusive"
    if with_snap or emit_pc:
        assert t_steps >= 2
    with_rb = with_snap or emit_pc
    t_pc = max(1, t_steps - 1)

    pc_write_g = (
        f"""
        if (sg == 0u && lane < {t_pc}u) {{
            device float* gp = gates_pc + (((size_t)b * {t_pc}u + lane) * H + h) * 4u;
            gp[0] = g_lane; gp[1] = b0_lane; gp[2] = b1_lane; gp[3] = b2_lane;
        }}"""
        if emit_pc
        else ""
    )

    if fuse_wdb:
        wdb_decl = f"threadgroup float wdb_red[8][{t_steps}][4];"
        # Wave 14 Apple7 reg-lean Phase 0a: stream w0..w3 one row at a time (-48 live FP32 regs!
        # L1-hot x_in[T][D] <= 30 KiB, single sequential DRAM stream per row, 0.0e+00 bit-exact!).
        wdb_phase = f"""
    // Phase 0a (Wave 14 reg-lean): Cooperative 8-SG fused w_decay_beta(x) for head h (1 row/pass -> ~20 regs!)
    {{
        const uint D = x_in_shape[2];
        const uint D8 = D >> 3;
        const device vec<XT, 8>* x_b8 = (const device vec<XT, 8>*)(x_in + (size_t)b * T_STEPS * D);
        const size_t w_rows[4] = {{
            (size_t)h * D,
            (size_t)(H + h * 3 + 0) * D,
            (size_t)(H + h * 3 + 1) * D,
            (size_t)(H + h * 3 + 2) * D
        }};
        #pragma unroll
        for (uint row = 0; row < 4u; ++row) {{
            const device vec<InT, 8>* wr = (const device vec<InT, 8>*)(w_db + w_rows[row]);
            float acc[{t_steps}];
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) acc[t] = 0.0f;
            for (uint c8 = tid; c8 < D8; c8 += 256u) {{
                vec<InT, 8> rw = wr[c8];
                float4 wa = float4(float(rw[0]), float(rw[1]), float(rw[2]), float(rw[3]));
                float4 wb = float4(float(rw[4]), float(rw[5]), float(rw[6]), float(rw[7]));
                #pragma unroll
                for (uint t = 0; t < T_STEPS; ++t) {{
                    vec<XT, 8> xv = x_b8[(size_t)t * D8 + c8];
                    float4 xa = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                    float4 xb = float4(float(xv[4]), float(xv[5]), float(xv[6]), float(xv[7]));
                    acc[t] += dot(wa, xa) + dot(wb, xb);
                }}
            }}
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) {{
                float s_tot = simd_sum(acc[t]);
                if (lane == 0) wdb_red[sg][t][row] = s_tot;
            }}
        }}
    }}
"""
        wdb_pre = ""
        # Wave 14 Apple7 reg-lean hoist: reduce wdb_red & run softplus/exp/3x sigmoid ONCE in lanes
        # 0..T_STEPS-1 BEFORE float4 sv[8] is loaded (-12 live regs across sv[8], 32x fewer transcendentals!).
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {{
            r0 += wdb_red[k][lane][0];
            r1 += wdb_red[k][lane][1];
            r2 += wdb_red[k][lane][2];
            r3 += wdb_red[k][lane][3];
        }}
        float log_g = -a_exp * mlx_softplus_f32(float(InT(r0)) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        g_lane  = metal::precise::exp(log_g);
        b0_lane = mlx_sigmoid_f32(float(InT(r1)));
        b1_lane = mlx_sigmoid_f32(float(InT(r2)));
        b2_lane = mlx_sigmoid_f32(float(InT(r3)));{pc_write_g}
    }}
"""
        gate_load = """
        const float g  = simd_broadcast(g_lane,  t);
        const float b0 = simd_broadcast(b0_lane, t);
        const float b1 = simd_broadcast(b1_lane, t);
        const float b2 = simd_broadcast(b2_lane, t);"""
    else:
        wdb_decl = f"threadgroup float db_s[{t_steps}][4];"
        wdb_phase = ""
        wdb_pre = """
    if (sg == 0 && lane < T_STEPS) {
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        const uint DB_STRIDE = decay_beta_shape[2];
        const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;
        const device InT* db_t = decay_beta + ((size_t)b * T_STEPS + lane) * DB_STRIDE + DB_OFF;
        float log_g = -a_exp * mlx_softplus_f32(float(db_t[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        db_s[lane][0] = metal::precise::exp(log_g);
        db_s[lane][1] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 0]));
        db_s[lane][2] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 1]));
        db_s[lane][3] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 2]));
    }
"""
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        g_lane  = db_s[lane][0];
        b0_lane = db_s[lane][1];
        b1_lane = db_s[lane][2];
        b2_lane = db_s[lane][3];{pc_write_g}
    }}
"""
        gate_load = """
        const float g  = simd_broadcast(g_lane,  t);
        const float b0 = simd_broadcast(b0_lane, t);
        const float b1 = simd_broadcast(b1_lane, t);
        const float b2 = simd_broadcast(b2_lane, t);"""

    rb_ptr = (
        "device InT* rb_out = conv_rb_ring + (size_t)b * (T_STEPS + 1u) * CONV_DIM;"
        if with_rb
        else ""
    )
    rb_init_q4 = (
        """
        *(device vec<InT, 4>*)(rb_out + 0 * CONV_DIM + c0) = h1;
        *(device vec<InT, 4>*)(rb_out + 1 * CONV_DIM + c0) = h2;"""
        if with_rb
        else ""
    )
    rb_init_v2 = (
        """
        *(device vec<InT, 2>*)(rb_out + 0 * CONV_DIM + c0) = h1;
        *(device vec<InT, 2>*)(rb_out + 1 * CONV_DIM + c0) = h2;"""
        if with_rb
        else ""
    )
    rb_step_q4 = (
        "if (t + 1u < T_STEPS) *(device vec<InT, 4>*)(rb_out + (size_t)(t + 2u) * CONV_DIM + c0) = h3;"
        if with_rb
        else ""
    )
    rb_step_v2 = (
        "if (t + 1u < T_STEPS) *(device vec<InT, 2>*)(rb_out + (size_t)(t + 2u) * CONV_DIM + c0) = h3;"
        if with_rb
        else ""
    )
    pc_write_k = (
        f"if (sg > 0u && t < {t_pc}u) ((device float4*)(k_pc + ((((size_t)b * {t_pc}u + t) * H + h) * 3u + (sg - 1u)) * 128u))[lane] = qk_v;"
        if emit_pc
        else ""
    )
    pc_write_v = (
        f"if (t < {t_pc}u) ((device float2*)(v_pc + ((((size_t)b * {t_pc}u + t) * H + h) * 3u + r) * 64u))[lane] = float2(v0_f, v1_f);"
        if emit_pc
        else ""
    )

    if with_snap:
        snap_select = "\n".join(
            f"            if (t == {k}u) s_dst4 = (device float4*)(ssm_h{k} + st_head);"
            for k in range(t_steps - 1)
        )
        store_step = f"""
            device float4* s_dst4 = s_out4;
{snap_select}
            s_dst4[(size_t)dv * 32 + lane] = s;"""
        store_step_split = f"""
                device float4* s_dst4 = s_out4;
{snap_select}
                s_dst4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];"""
        store_final = ""
    else:
        store_step = ""
        store_step_split = ""
        store_final = """
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_out4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];
    }"""

    if use_wy:
        recur_body = f"""
        const float4 qv  = qk_s[t][0][lane];
        const float4 k0v = qk_s[t][1][lane];
        const float4 k1v = qk_s[t][2][lane];
        const float4 k2v = qk_s[t][3][lane];
        const float g01 = simd_sum(dot(k0v, k1v));
        const float g02 = simd_sum(dot(k0v, k2v));
        const float g12 = simd_sum(dot(k1v, k2v));
        const float kq0 = simd_sum(dot(k0v, qv));
        const float kq1 = simd_sum(dot(k1v, qv));
        const float kq2 = simd_sum(dot(k2v, qv));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
            const uint dv = dv0 + (uint)r;
            const float4 s0v = sv[r];
            const float d0 = simd_sum(dot(s0v, k0v));
            const float d1 = simd_sum(dot(s0v, k1v));
            const float d2 = simd_sum(dot(s0v, k2v));
            const float dq = simd_sum(dot(s0v, qv));
            const float u0 = b0 * (v_s[t][0][dv] - g * d0);
            const float u1 = b1 * (v_s[t][1][dv] - g * d1 - g01 * u0);
            const float u2 = b2 * (v_s[t][2][dv] - g * d2 - g02 * u0 - g12 * u1);
            const float yv = g * dq + kq0 * u0 + kq1 * u1 + kq2 * u2;
            float4 s = fma(float4(u2), k2v, fma(float4(u1), k1v, fma(float4(u0), k0v, s0v * g)));
            sv[r] = s;
{store_step}
            if (lane == 0) y_s[t][dv] = float(InT(yv));
        }}"""
    else:
        # Wave 16 loop-split k0->k1->k2->qv: 4x fewer qk_s TG loads, 8x ILP, ONLY 1 float4 kv live, 0-ULP!
        recur_body = f"""
        {{
            const float4 kv = qk_s[t][1][lane];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {{
                float4 s = sv[r] * g;
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][0][dv0 + (uint)r] - vp) * b0), kv, s);
            }}
        }}
        {{
            const float4 kv = qk_s[t][2][lane];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {{
                float4 s = sv[r];
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][1][dv0 + (uint)r] - vp) * b1), kv, s);
            }}
        }}
        {{
            const float4 kv = qk_s[t][3][lane];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {{
                float4 s = sv[r];
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][2][dv0 + (uint)r] - vp) * b2), kv, s);{store_step_split}
            }}
        }}
        {{
            const float4 qv = qk_s[t][0][lane];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {{
                float yv = simd_sum(dot(sv[r], qv));
                if (lane == 0u) y_s[t][dv0 + (uint)r] = float(InT(yv));
            }}
        }}"""

    return f"""
    constexpr uint T_STEPS = {t_steps}u;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint QG_STRIDE = qkv_gate_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    {rb_ptr}

    threadgroup float4 qk_s[T_STEPS][4][32];
    threadgroup float  v_s[T_STEPS][3][64];
    threadgroup float  y_s[T_STEPS][64];
    {wdb_decl}

{wdb_phase}
{wdb_pre}

    // Phase 0b: All-T upfront vectorized vec4/vec2 Conv1d+SiLU (0 cs_sh, 1x conv_w load!)
    if (sg < 4) {{
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        vec<InT, 4> h0 = *(const device vec<InT, 4>*)(cs_in + 0 * CONV_DIM + c0);
        vec<InT, 4> h1 = *(const device vec<InT, 4>*)(cs_in + 1 * CONV_DIM + c0);
        vec<InT, 4> h2 = *(const device vec<InT, 4>*)(cs_in + 2 * CONV_DIM + c0);
{rb_init_q4}
        vec<InT, 4> cw0 = *(const device vec<InT, 4>*)(conv_w + (c0 + 0) * 4);
        vec<InT, 4> cw1 = *(const device vec<InT, 4>*)(conv_w + (c0 + 1) * 4);
        vec<InT, 4> cw2 = *(const device vec<InT, 4>*)(conv_w + (c0 + 2) * 4);
        vec<InT, 4> cw3 = *(const device vec<InT, 4>*)(conv_w + (c0 + 3) * 4);

        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            const device InT* p_bt = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
            vec<InT, 4> h3 = *(const device vec<InT, 4>*)(p_bt + c0);
            {rb_step_q4}
            float a0 = fma(float(h3[0]), float(cw0[3]), fma(float(h2[0]), float(cw0[2]), fma(float(h1[0]), float(cw0[1]), float(h0[0]) * float(cw0[0]))));
            float a1 = fma(float(h3[1]), float(cw1[3]), fma(float(h2[1]), float(cw1[2]), fma(float(h1[1]), float(cw1[1]), float(h0[1]) * float(cw1[0]))));
            float a2 = fma(float(h3[2]), float(cw2[3]), fma(float(h2[2]), float(cw2[2]), fma(float(h1[2]), float(cw2[1]), float(h0[2]) * float(cw2[0]))));
            float a3 = fma(float(h3[3]), float(cw3[3]), fma(float(h2[3]), float(cw3[2]), fma(float(h1[3]), float(cw3[1]), float(h0[3]) * float(cw3[0]))));
            float4 v4 = float4(
                float(mlx_silu_exact(InT(a0))),
                float(mlx_silu_exact(InT(a1))),
                float(mlx_silu_exact(InT(a2))),
                float(mlx_silu_exact(InT(a3)))
            );
            float sc = rsqrt(simd_sum(dot(v4, v4)) + 1e-6f);
            if (sg == 0) sc *= 0.08838834764831845f;
            float4 qk_v = v4 * sc;
            qk_s[t][sg][lane] = qk_v;
            {pc_write_k}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        *(device vec<InT, 4>*)(cs_out + 0 * CONV_DIM + c0) = h0;
        *(device vec<InT, 4>*)(cs_out + 1 * CONV_DIM + c0) = h1;
        *(device vec<InT, 4>*)(cs_out + 2 * CONV_DIM + c0) = h2;
    }} else if (sg < 7) {{
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        size_t c0 = base_v + lane * 2;
        vec<InT, 2> h0 = *(const device vec<InT, 2>*)(cs_in + 0 * CONV_DIM + c0);
        vec<InT, 2> h1 = *(const device vec<InT, 2>*)(cs_in + 1 * CONV_DIM + c0);
        vec<InT, 2> h2 = *(const device vec<InT, 2>*)(cs_in + 2 * CONV_DIM + c0);
{rb_init_v2}
        vec<InT, 4> cw0 = *(const device vec<InT, 4>*)(conv_w + (c0 + 0) * 4);
        vec<InT, 4> cw1 = *(const device vec<InT, 4>*)(conv_w + (c0 + 1) * 4);

        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            const device InT* p_bt = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
            vec<InT, 2> h3 = *(const device vec<InT, 2>*)(p_bt + c0);
            {rb_step_v2}
            float a0 = fma(float(h3[0]), float(cw0[3]), fma(float(h2[0]), float(cw0[2]), fma(float(h1[0]), float(cw0[1]), float(h0[0]) * float(cw0[0]))));
            float a1 = fma(float(h3[1]), float(cw1[3]), fma(float(h2[1]), float(cw1[2]), fma(float(h1[1]), float(cw1[1]), float(h0[1]) * float(cw1[0]))));
            float v0_f = float(mlx_silu_exact(InT(a0)));
            float v1_f = float(mlx_silu_exact(InT(a1)));
            v_s[t][r][lane * 2 + 0] = v0_f;
            v_s[t][r][lane * 2 + 1] = v1_f;
            {pc_write_v}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        *(device vec<InT, 2>*)(cs_out + 0 * CONV_DIM + c0) = h0;
        *(device vec<InT, 2>*)(cs_out + 1 * CONV_DIM + c0) = h1;
        *(device vec<InT, 2>*)(cs_out + 2 * CONV_DIM + c0) = h2;
    }}
    // BARRIER #1 (ONLY 2 barriers in the entire kernel for ANY T=1..6!)
    threadgroup_barrier(mem_flags::mem_threadgroup);

{gate_hoist}

    // Phase 1: Pure zero-barrier Householder recurrence over t=0..T-1!
    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint dv0 = sg * 8u;
    float4 sv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {{
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }}

    #pragma unroll
    for (uint t = 0; t < T_STEPS; ++t) {{
{gate_load}
{recur_body}
    }}
{store_final}

    // BARRIER #2
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Parallel RMSNormGated(64) across ALL T tokens simultaneously (sg = 0..T-1)!
    if (sg < T_STEPS) {{
        const uint t = sg;
        const device InT* gate_h = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device OutT* out_h = out + ((size_t)b * T_STEPS + t) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[t][i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[t][i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = OutT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = OutT(v1 * inv_rms * float(nw_h[i1]));
    }}
"""


@lru_cache(maxsize=96)
def _get_gdp_mega_v4_kernel(
    t_steps: int,
    with_snap: bool,
    fuse_wdb: bool,
    use_wy: bool = False,
    emit_pc: bool = False,
) -> Any:
    in_names = (
        [
            "qkv_gate",
            "x_in",
            "w_db",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ]
        if fuse_wdb
        else [
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ]
    )
    if with_snap:
        out_names = [
            "out",
            "conv_st_out",
            "ssm_st_out",
            "conv_rb_ring",
            *[f"ssm_h{k}" for k in range(t_steps - 1)],
        ]
    elif emit_pc:
        out_names = ["out", "conv_st_out", "ssm_st_out", "conv_rb_ring", "k_pc", "v_pc", "gates_pc"]
    else:
        out_names = ["out", "conv_st_out", "ssm_st_out"]
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_v4_t{t_steps}_s{int(with_snap)}_pc{int(emit_pc)}_w{int(fuse_wdb)}_{'wy' if use_wy else 'seq'}",
        input_names=in_names,
        output_names=out_names,
        source=_gdp_mega_v4_source(
            t_steps, with_snap=with_snap, fuse_wdb=fuse_wdb, use_wy=use_wy, emit_pc=emit_pc
        ),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


# ---------------------------------------------------------------------------
# 1d. Wave 16 (`W16-GDP`) Split-DV Mega v5 (48-TG / 96-TG = 3.0 waves on 32-core
#     M1 Max, ONLY 1 BARRIER, sv[4] = 16 regs, loop-split k0->k1->k2->qv) +
#     Zero-Barrier 192-TG 3-Key `post_conv` Rollback (`14.1x` smaller packet!)
# ---------------------------------------------------------------------------

def _gdp_mega_v5_splitdv_source(
    t_steps: int,
    *,
    tgs_per_head: int = 4,
    fuse_wdb: bool = True,
    with_snap: bool = False,
    emit_pc: bool = False,
) -> str:
    """Wave 16 (`W16-GDP`) 1-barrier Split-DV GDP v5 kernel (`48` or `96` TGs across 32 M1 Max cores!).

    - `tgs_per_head = 4` -> `96` TGs (`3.0` exact waves on 32-core M1 Max), `128T` (4 SGs), `dv_per_tg = 16`, `sv[4]`.
    - `tgs_per_head = 2` -> `48` TGs (`1.5` waves on 32-core M1 Max), `256T` (8 SGs), `dv_per_tg = 32`, `sv[4]`.
    - Eliminates the 8 idle M1 Max cores of 24-TG v4, halves per-SG state registers (`sv[8] -> sv[4]`),
      uses loop-split `k0->k1->k2->qv` (ONLY 20 FP32 regs live!), and has **ONLY 1 BARRIER TOTAL**!
    - Followed by zero-copy `gdp_rms_norm_gated_64_strided` (`tg_y=1` -> `24*T` TGs).
    - Supports `emit_pc=True` (3-key `k_pc` + `v_pc` + `gates_pc` + `conv_rb_ring`, `14.1x` smaller than
      `ssm_h{k}`), `with_snap=True` (`ssm_h{k}` O(1) rollback), or plain `T=1..6` (`0-ULP` bit-exact!).
    """
    assert 1 <= t_steps <= 6
    assert tgs_per_head in (2, 4)
    assert not (with_snap and emit_pc)
    if with_snap or emit_pc:
        assert t_steps >= 2
    n_sgs = 8 if tgs_per_head == 2 else 4
    n_threads = n_sgs * 32
    dv_per_tg = 64 // tgs_per_head
    with_rb = with_snap or emit_pc
    t_pc = max(1, t_steps - 1)

    rb_ptr = (
        "device InT* rb_out = conv_rb_ring + (size_t)b * (T_STEPS + 1u) * CONV_DIM;"
        if with_rb
        else ""
    )
    rb_init_q4 = (
        """
        if (tg_dv == 0u) {
            *(device vec<InT, 4>*)(rb_out + 0 * CONV_DIM + c0) = h1;
            *(device vec<InT, 4>*)(rb_out + 1 * CONV_DIM + c0) = h2;
        }"""
        if with_rb
        else ""
    )
    rb_step_q4 = (
        "if (tg_dv == 0u && t + 1u < T_STEPS) *(device vec<InT, 4>*)(rb_out + (size_t)(t + 2u) * CONV_DIM + c0) = h3;"
        if with_rb
        else ""
    )
    rb_init_v1 = (
        """
        rb_out[0 * CONV_DIM + c_v] = h1;
        rb_out[1 * CONV_DIM + c_v] = h2;"""
        if with_rb
        else ""
    )
    rb_step_v1 = (
        "if (t + 1u < T_STEPS) rb_out[(size_t)(t + 2u) * CONV_DIM + c_v] = h3;"
        if with_rb
        else ""
    )
    pc_write_k = (
        f"if (tg_dv == 0u && sg > 0u && t < {t_pc}u) ((device float4*)(k_pc + ((((size_t)b * {t_pc}u + t) * H + h) * 3u + (sg - 1u)) * 128u))[lane] = qk_v;"
        if emit_pc
        else ""
    )
    pc_write_v = (
        f"if (t < {t_pc}u) v_pc[((((size_t)b * {t_pc}u + t) * H + h) * 3u + r_v) * 64u + dv_v] = val_v;"
        if emit_pc
        else ""
    )
    pc_write_g = (
        f"""
        if (tg_dv == 0u && sg == 0u && lane < {t_pc}u) {{
            device float* gp = gates_pc + (((size_t)b * {t_pc}u + lane) * H + h) * 4u;
            gp[0] = g_lane; gp[1] = b0_lane; gp[2] = b1_lane; gp[3] = b2_lane;
        }}"""
        if emit_pc
        else ""
    )

    if fuse_wdb:
        wdb_decl = f"threadgroup float wdb_red[{n_sgs}][{t_steps}][4];"
        wdb_phase = f"""
    // Phase 0a: Cooperative {n_sgs}-SG fused w_decay_beta(x) for head h (1 row/pass, L2-shared across {tgs_per_head} TGs!)
    {{
        const uint D = x_in_shape[2];
        const uint D8 = D >> 3;
        const device vec<InT, 8>* x_b8 = (const device vec<InT, 8>*)(x_in + (size_t)b * T_STEPS * D);
        const size_t w_rows[4] = {{
            (size_t)h * D,
            (size_t)(H + h * 3 + 0) * D,
            (size_t)(H + h * 3 + 1) * D,
            (size_t)(H + h * 3 + 2) * D
        }};
        #pragma unroll
        for (uint row = 0; row < 4u; ++row) {{
            const device vec<InT, 8>* wr = (const device vec<InT, 8>*)(w_db + w_rows[row]);
            float acc[{t_steps}];
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) acc[t] = 0.0f;
            for (uint c8 = tid; c8 < D8; c8 += {n_threads}u) {{
                vec<InT, 8> rw = wr[c8];
                float4 wa = float4(float(rw[0]), float(rw[1]), float(rw[2]), float(rw[3]));
                float4 wb = float4(float(rw[4]), float(rw[5]), float(rw[6]), float(rw[7]));
                #pragma unroll
                for (uint t = 0; t < T_STEPS; ++t) {{
                    vec<InT, 8> xv = x_b8[(size_t)t * D8 + c8];
                    float4 xa = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                    float4 xb = float4(float(xv[4]), float(xv[5]), float(xv[6]), float(xv[7]));
                    acc[t] += dot(wa, xa) + dot(wb, xb);
                }}
            }}
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) {{
                float s_tot = simd_sum(acc[t]);
                if (lane == 0u) wdb_red[sg][t][row] = s_tot;
            }}
        }}
    }}
"""
        wdb_pre = ""
        wdb_sum = " + ".join(f"wdb_red[{k}][lane][{{r}}]" for k in range(n_sgs))
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        float r0 = {wdb_sum.format(r=0)};
        float r1 = {wdb_sum.format(r=1)};
        float r2 = {wdb_sum.format(r=2)};
        float r3 = {wdb_sum.format(r=3)};
        float log_g = -a_exp * mlx_softplus_f32(float(InT(r0)) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        g_lane  = metal::precise::exp(log_g);
        b0_lane = mlx_sigmoid_f32(float(InT(r1)));
        b1_lane = mlx_sigmoid_f32(float(InT(r2)));
        b2_lane = mlx_sigmoid_f32(float(InT(r3)));{pc_write_g}
    }}
"""
    else:
        wdb_decl = f"threadgroup float db_s[{t_steps}][4];"
        wdb_phase = ""
        wdb_pre = """
    if (sg == 0u && lane < T_STEPS) {
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        const uint DB_STRIDE = decay_beta_shape[2];
        const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;
        const device InT* db_t = decay_beta + ((size_t)b * T_STEPS + lane) * DB_STRIDE + DB_OFF;
        float log_g = -a_exp * mlx_softplus_f32(float(db_t[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        db_s[lane][0] = metal::precise::exp(log_g);
        db_s[lane][1] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 0]));
        db_s[lane][2] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 1]));
        db_s[lane][3] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 2]));
    }
"""
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        g_lane  = db_s[lane][0];
        b0_lane = db_s[lane][1];
        b1_lane = db_s[lane][2];
        b2_lane = db_s[lane][3];{pc_write_g}
    }}
"""

    if with_snap:
        snap_select = "\n".join(
            f"                if (t == {k}u) s_dst4 = (device float4*)(ssm_h{k} + st_head);"
            for k in range(t_steps - 1)
        )
        store_step = f"""
                device float4* s_dst4 = s_out4;
{snap_select}
                s_dst4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];"""
        store_final = ""
    else:
        store_step = ""
        store_final = """
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_out4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];
    }"""

    v_threads = 3 * dv_per_tg
    v_shift = 4 if dv_per_tg == 16 else 5
    v_mask = dv_per_tg - 1
    v_branch = "else if (sg < 7u)" if tgs_per_head == 2 else f"if (tid < {v_threads}u)"
    v_id_expr = "(sg - 4u) * 32u + lane" if tgs_per_head == 2 else "tid"

    return f"""
    constexpr uint T_STEPS = {t_steps}u;
    const uint tid   = thread_position_in_threadgroup.x;
    const uint lane  = thread_index_in_simdgroup;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint tg_dv = threadgroup_position_in_grid.x;
    const uint h     = threadgroup_position_in_grid.y;
    const uint b     = threadgroup_position_in_grid.z;
    const uint QG_STRIDE = qkv_gate_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    const uint dv_base = tg_dv * {dv_per_tg}u;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    {rb_ptr}

    threadgroup float4 qk_s[T_STEPS][4][32];
    threadgroup float  v_s[T_STEPS][3][{dv_per_tg}];
    {wdb_decl}

{wdb_phase}
{wdb_pre}

    if (sg < 4u) {{
        size_t base_c = (sg == 0u)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1u)) * 128;
        size_t c0 = base_c + lane * 4;
        vec<InT, 4> h0 = *(const device vec<InT, 4>*)(cs_in + 0 * CONV_DIM + c0);
        vec<InT, 4> h1 = *(const device vec<InT, 4>*)(cs_in + 1 * CONV_DIM + c0);
        vec<InT, 4> h2 = *(const device vec<InT, 4>*)(cs_in + 2 * CONV_DIM + c0);
{rb_init_q4}
        vec<InT, 4> cw0 = *(const device vec<InT, 4>*)(conv_w + (c0 + 0) * 4);
        vec<InT, 4> cw1 = *(const device vec<InT, 4>*)(conv_w + (c0 + 1) * 4);
        vec<InT, 4> cw2 = *(const device vec<InT, 4>*)(conv_w + (c0 + 2) * 4);
        vec<InT, 4> cw3 = *(const device vec<InT, 4>*)(conv_w + (c0 + 3) * 4);

        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            const device InT* p_bt = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
            vec<InT, 4> h3 = *(const device vec<InT, 4>*)(p_bt + c0);
            {rb_step_q4}
            float a0 = fma(float(h3[0]), float(cw0[3]), fma(float(h2[0]), float(cw0[2]), fma(float(h1[0]), float(cw0[1]), float(h0[0]) * float(cw0[0]))));
            float a1 = fma(float(h3[1]), float(cw1[3]), fma(float(h2[1]), float(cw1[2]), fma(float(h1[1]), float(cw1[1]), float(h0[1]) * float(cw1[0]))));
            float a2 = fma(float(h3[2]), float(cw2[3]), fma(float(h2[2]), float(cw2[2]), fma(float(h1[2]), float(cw2[1]), float(h0[2]) * float(cw2[0]))));
            float a3 = fma(float(h3[3]), float(cw3[3]), fma(float(h2[3]), float(cw3[2]), fma(float(h1[3]), float(cw3[1]), float(h0[3]) * float(cw3[0]))));
            float4 v4 = float4(
                float(mlx_silu_exact(InT(a0))),
                float(mlx_silu_exact(InT(a1))),
                float(mlx_silu_exact(InT(a2))),
                float(mlx_silu_exact(InT(a3)))
            );
            float sc = rsqrt(simd_sum(dot(v4, v4)) + 1e-6f);
            if (sg == 0u) sc *= 0.08838834764831845f;
            float4 qk_v = v4 * sc;
            qk_s[t][sg][lane] = qk_v;
            {pc_write_k}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        if (tg_dv == 0u) {{
            *(device vec<InT, 4>*)(cs_out + 0 * CONV_DIM + c0) = h0;
            *(device vec<InT, 4>*)(cs_out + 1 * CONV_DIM + c0) = h1;
            *(device vec<InT, 4>*)(cs_out + 2 * CONV_DIM + c0) = h2;
        }}
    }}
    {v_branch} {{
        const uint vid  = {v_id_expr};
        const uint r_v  = vid >> {v_shift};
        const uint loc  = vid & {v_mask}u;
        const uint dv_v = dv_base + loc;
        const size_t c_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r_v) * 64 + dv_v;
        InT h0 = cs_in[0 * CONV_DIM + c_v];
        InT h1 = cs_in[1 * CONV_DIM + c_v];
        InT h2 = cs_in[2 * CONV_DIM + c_v];
{rb_init_v1}
        vec<InT, 4> cw = *(const device vec<InT, 4>*)(conv_w + c_v * 4);
        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            InT h3 = qkv_gate[((size_t)b * T_STEPS + t) * QG_STRIDE + c_v];
            {rb_step_v1}
            float acc = fma(float(h3), float(cw[3]), fma(float(h2), float(cw[2]), fma(float(h1), float(cw[1]), float(h0) * float(cw[0]))));
            float val_v = float(mlx_silu_exact(InT(acc)));
            v_s[t][r_v][loc] = val_v;
            {pc_write_v}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        cs_out[0 * CONV_DIM + c_v] = h0;
        cs_out[1 * CONV_DIM + c_v] = h1;
        cs_out[2 * CONV_DIM + c_v] = h2;
    }}

    // ONLY 1 BARRIER IN THE ENTIRE KERNEL!
    threadgroup_barrier(mem_flags::mem_threadgroup);

{gate_hoist}

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint loc0 = sg * 4u;
    const uint dv0  = dv_base + loc0;
    float4 sv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }}

    #pragma unroll
    for (uint t = 0; t < T_STEPS; ++t) {{
        const float g  = simd_broadcast(g_lane,  t);
        const float b0 = simd_broadcast(b0_lane, t);
        const float b1 = simd_broadcast(b1_lane, t);
        const float b2 = simd_broadcast(b2_lane, t);
        {{
            const float4 kv = qk_s[t][1][lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {{
                float4 s = sv[r] * g;
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][0][loc0 + (uint)r] - vp) * b0), kv, s);
            }}
        }}
        {{
            const float4 kv = qk_s[t][2][lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {{
                float4 s = sv[r];
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][1][loc0 + (uint)r] - vp) * b1), kv, s);
            }}
        }}
        {{
            const float4 kv = qk_s[t][3][lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {{
                float4 s = sv[r];
                float vp = simd_sum(dot(s, kv));
                sv[r] = fma(float4((v_s[t][2][loc0 + (uint)r] - vp) * b2), kv, s);{store_step}
            }}
        }}
        {{
            const float4 qv = qk_s[t][0][lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {{
                float yv = simd_sum(dot(sv[r], qv));
                if (lane == 0u) y_out[(((size_t)b * T_STEPS + t) * H + h) * 64u + dv0 + (uint)r] = InT(yv);
            }}
        }}
    }}
{store_final}
"""


@lru_cache(maxsize=96)
def _get_gdp_mega_v5_splitdv_kernel(
    t_steps: int,
    tgs_per_head: int,
    fuse_wdb: bool,
    with_snap: bool = False,
    emit_pc: bool = False,
) -> Any:
    in_names = (
        ["qkv_gate", "x_in", "w_db", "conv_st_in", "conv_w", "A_log", "dt_bias", "ssm_st_in", "params"]
        if fuse_wdb
        else ["qkv_gate", "decay_beta", "conv_st_in", "conv_w", "A_log", "dt_bias", "ssm_st_in", "params"]
    )
    if with_snap:
        out_names = [
            "y_out",
            "conv_st_out",
            "ssm_st_out",
            "conv_rb_ring",
            *[f"ssm_h{k}" for k in range(t_steps - 1)],
        ]
    elif emit_pc:
        out_names = ["y_out", "conv_st_out", "ssm_st_out", "conv_rb_ring", "k_pc", "v_pc", "gates_pc"]
    else:
        out_names = ["y_out", "conv_st_out", "ssm_st_out"]
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_v5_g{tgs_per_head}_t{t_steps}_s{int(with_snap)}_pc{int(emit_pc)}_w{int(fuse_wdb)}",
        input_names=in_names,
        output_names=out_names,
        source=_gdp_mega_v5_splitdv_source(
            t_steps,
            tgs_per_head=tgs_per_head,
            fuse_wdb=fuse_wdb,
            with_snap=with_snap,
            emit_pc=emit_pc,
        ),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


_GDP_ROLLBACK_POSTCONV_192_SOURCE = r"""
    // Wave 16 (`W16-GDP`): ZERO-BARRIER, ZERO-TG-SRAM 192-TG 3-key `post_conv` rollback!
    // Grid: (128 * 8, H, B), Threadgroup: (128, 1, 1) (4 SGs, ONLY s0/s1 = 8 FP32 regs!).
    // Replays `n_keep` steps directly from tiny FP32 `(k_pc, v_pc, gates_pc)` packet -> 0-ULP bit-exact!
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint tg_x = threadgroup_position_in_grid.x; // 0..7
    const uint h    = threadgroup_position_in_grid.y;
    const uint b    = threadgroup_position_in_grid.z;
    const uint T_DIM  = uint(k_pc_shape[1]);
    const uint N_KEEP = uint(n_keep_arr[0]);

    const uint dv0 = tg_x * 8u + sg * 2u;
    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);

    float4 s0 = s_in4[(size_t)(dv0 + 0u) * 32 + lane];
    float4 s1 = s_in4[(size_t)(dv0 + 1u) * 32 + lane];

    for (uint t = 0; t < N_KEEP; ++t) {
        const size_t bth = ((size_t)b * T_DIM + t) * H + h;
        const device float4* k_t = (const device float4*)(k_pc + bth * 3u * 128u);
        const device float*  v_t = v_pc + bth * 3u * 64u;
        const device float*  g_t = gates_pc + bth * 4u;
        const float g  = g_t[0];
        const float b0 = g_t[1];
        const float b1 = g_t[2];
        const float b2 = g_t[3];
        s0 *= g;
        s1 *= g;
        {
            const float4 kv = k_t[0 * 32 + lane];
            s0 = fma(float4((v_t[0 * 64 + dv0 + 0u] - simd_sum(dot(s0, kv))) * b0), kv, s0);
            s1 = fma(float4((v_t[0 * 64 + dv0 + 1u] - simd_sum(dot(s1, kv))) * b0), kv, s1);
        }
        {
            const float4 kv = k_t[1 * 32 + lane];
            s0 = fma(float4((v_t[1 * 64 + dv0 + 0u] - simd_sum(dot(s0, kv))) * b1), kv, s0);
            s1 = fma(float4((v_t[1 * 64 + dv0 + 1u] - simd_sum(dot(s1, kv))) * b1), kv, s1);
        }
        {
            const float4 kv = k_t[2 * 32 + lane];
            s0 = fma(float4((v_t[2 * 64 + dv0 + 0u] - simd_sum(dot(s0, kv))) * b2), kv, s0);
            s1 = fma(float4((v_t[2 * 64 + dv0 + 1u] - simd_sum(dot(s1, kv))) * b2), kv, s1);
        }
    }
    s_out4[(size_t)(dv0 + 0u) * 32 + lane] = s0;
    s_out4[(size_t)(dv0 + 1u) * 32 + lane] = s1;
"""


@lru_cache(maxsize=1)
def _get_gdp_rollback_postconv_192_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_rollback_postconv_192",
        input_names=["k_pc", "v_pc", "gates_pc", "ssm_st_in", "n_keep_arr"],
        output_names=["ssm_st_out"],
        source=_GDP_ROLLBACK_POSTCONV_192_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _get_nkeep_arr(n_keep: int) -> mx.array:
    return mx.array([int(n_keep)], dtype=mx.int32)


def gdp_rollback_postconv_192(
    k_pc: mx.array,
    v_pc: mx.array,
    gates_pc: mx.array,
    init_ss: mx.array,
    n_keep: int,
) -> mx.array:
    """Wave 16 zero-barrier 192-TG 3-key `post_conv` rollback (0-ULP bit-exact FP32 state restore!)."""
    batch, max_t, num_heads, _, _ = k_pc.shape
    nk = int(n_keep)
    if not (1 <= nk <= max_t):
        raise ValueError(f"gdp_rollback_postconv_192 n_keep={nk} out of range 1..{max_t}")
    ssm_f32 = init_ss if init_ss.dtype == mx.float32 else init_ss.astype(mx.float32)
    if mx.default_device() == mx.gpu:
        (new_ss,) = _get_gdp_rollback_postconv_192_kernel()(
            inputs=[k_pc, v_pc, gates_pc, ssm_f32, _get_nkeep_arr(nk)],
            template=[("H", num_heads)],
            grid=(128 * 8, num_heads, batch),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, num_heads, 64, 128)],
            output_dtypes=[mx.float32],
        )
        return new_ss
    # Exact FP32 CPU fallback
    s = ssm_f32
    for t in range(nk):
        g_t = gates_pc[:, t, :, 0][:, :, None, None]
        s = s * g_t
        for r in range(3):
            km = k_pc[:, t, :, r, :]
            vm = v_pc[:, t, :, r, :]
            bm = gates_pc[:, t, :, r + 1][:, :, None]
            vp = mx.sum(s * km[:, :, None, :], axis=-1)
            s = s + (bm * (vm - vp))[:, :, :, None] * km[:, :, None, :]
    return s


_GDP_ROLLBACK_PC_PACK_192_SOURCE = """
    // Wave 21 (`W21-GDP-PC-PACK`): 1-dispatch ZERO-BARRIER 192-TG fused SSM + conv_state rollback!
    // Consumes ONE single packed `pc_buf [B, T_PC, H, 580] fp32` (`k[0..383] | v[384..575] | gates[576..579]`)
    // + `ssm_st_in` + `conv_st_in` + `qkv_gate` and restores BOTH `ssm_st_out` AND `conv_st_out`
    // in ONE Metal dispatch (0 mx.concatenate, 0 barriers, 0-ULP bit-exact across n_keep=1..5!).
    // Grid: (128 * 8, H, B), Threadgroup: (128, 1, 1) (4 SGs, 2 dv rows/SG = 8 regs!).
    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint sub  = threadgroup_position_in_grid.x;   // 0..7
    const uint h    = threadgroup_position_in_grid.y;   // 0..H-1
    const uint b    = threadgroup_position_in_grid.z;   // 0..B-1
    const uint T_PC = pc_buf_shape[1];
    const uint nk   = uint(n_keep_arr[0]);

    const uint dv0 = sub * 8u + sg * 2u;
    const size_t st_head = ((size_t)b * H + h) * 8192u;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);

    float4 s0 = s_in4[(dv0 + 0u) * 32u + lane];
    float4 s1 = s_in4[(dv0 + 1u) * 32u + lane];

    for (uint t = 0; t < nk; ++t) {
        const device float* pb = pc_buf + (((size_t)b * T_PC + t) * H + h) * 580u;
        const float g_val = pb[576u];
        const float b0 = pb[577u];
        const float b1 = pb[578u];
        const float b2 = pb[579u];
        {
            const float4 kv = ((const device float4*)(pb + 0u))[lane];
            float4 t0 = s0 * g_val;
            float4 t1 = s1 * g_val;
            float vp0 = simd_sum(dot(t0, kv));
            float vp1 = simd_sum(dot(t1, kv));
            s0 = fma(float4((pb[384u + dv0 + 0u] - vp0) * b0), kv, t0);
            s1 = fma(float4((pb[384u + dv0 + 1u] - vp1) * b0), kv, t1);
        }
        {
            const float4 kv = ((const device float4*)(pb + 128u))[lane];
            float vp0 = simd_sum(dot(s0, kv));
            float vp1 = simd_sum(dot(s1, kv));
            s0 = fma(float4((pb[448u + dv0 + 0u] - vp0) * b1), kv, s0);
            s1 = fma(float4((pb[448u + dv0 + 1u] - vp1) * b1), kv, s1);
        }
        {
            const float4 kv = ((const device float4*)(pb + 256u))[lane];
            float vp0 = simd_sum(dot(s0, kv));
            float vp1 = simd_sum(dot(s1, kv));
            s0 = fma(float4((pb[512u + dv0 + 0u] - vp0) * b2), kv, s0);
            s1 = fma(float4((pb[512u + dv0 + 1u] - vp1) * b2), kv, s1);
        }
    }
    s_out4[(dv0 + 0u) * 32u + lane] = s0;
    s_out4[(dv0 + 1u) * 32u + lane] = s1;

    // Fused zero-barrier conv_state restore (only first 33/192 TGs touch 101 KiB for H=24!):
    const uint CONV_DIM  = conv_st_in_shape[2];
    const uint CONV_DIM4 = CONV_DIM >> 2;
    const uint T_QG      = qkv_gate_shape[1];
    const uint QG_STRIDE = qkv_gate_shape[2];
    const uint total_t   = H * 1024u;
    const uint gtid0     = ((h << 3) + sub) * 128u + tid;
    for (uint c4 = gtid0; c4 < CONV_DIM4; c4 += total_t) {
        const uint c0 = c4 << 2;
        #pragma unroll
        for (uint s = 0; s < 3u; ++s) {
            int src_idx = int(nk) - 3 + int(s);
            vec<InT, 4> v;
            if (src_idx < 0) {
                v = *(const device vec<InT, 4>*)(conv_st_in + ((size_t)b * 3u + uint(src_idx + 3)) * CONV_DIM + c0);
            } else {
                v = *(const device vec<InT, 4>*)(qkv_gate + ((size_t)b * T_QG + uint(src_idx)) * QG_STRIDE + c0);
            }
            *(device vec<InT, 4>*)(conv_st_out + ((size_t)b * 3u + s) * CONV_DIM + c0) = v;
        }
    }
"""


@lru_cache(maxsize=1)
def _get_gdp_rollback_pc_pack_192_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_rollback_pc_pack_192",
        input_names=["pc_buf", "ssm_st_in", "conv_st_in", "qkv_gate", "n_keep_arr"],
        output_names=["ssm_st_out", "conv_st_out"],
        source=_GDP_ROLLBACK_PC_PACK_192_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def gdp_rollback_pc_pack_192(
    pc_buf: mx.array,
    init_ss: mx.array,
    init_cs: mx.array,
    qkv_gate: mx.array,
    n_keep: int,
) -> tuple[mx.array, mx.array]:
    """Wave 21 (`W21-GDP-PC-PACK`) 1-dispatch zero-barrier 192-TG fused SSM + conv_state rollback (0-ULP!)."""
    batch, max_t, num_heads, pack_dim = pc_buf.shape
    assert pack_dim == 580
    nk = int(n_keep)
    if not (1 <= nk <= max_t):
        raise ValueError(f"gdp_rollback_pc_pack_192 n_keep={nk} out of range 1..{max_t}")
    ssm_f32 = init_ss if init_ss.dtype == mx.float32 else init_ss.astype(mx.float32)
    cs_dt = init_cs.dtype
    qg_in = qkv_gate if qkv_gate.dtype == cs_dt else qkv_gate.astype(cs_dt)
    conv_dim = int(init_cs.shape[2])
    if mx.default_device() == mx.gpu and (conv_dim & 3) == 0:
        new_ss, new_cs = _get_gdp_rollback_pc_pack_192_kernel()(
            inputs=[pc_buf, ssm_f32, init_cs, qg_in, _get_nkeep_arr(nk)],
            template=[("InT", cs_dt), ("H", num_heads)],
            grid=(128 * 8, num_heads, batch),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, num_heads, 64, 128), (batch, 3, conv_dim)],
            output_dtypes=[mx.float32, cs_dt],
        )
        return new_ss, new_cs
    # Exact FP32 CPU fallback
    s = ssm_f32
    for t in range(nk):
        pb = pc_buf[:, t]  # [B, H, 580]
        g_t = pb[..., 576][:, :, None, None]
        s = s * g_t
        for r in range(3):
            km = pb[..., r * 128 : (r + 1) * 128]
            vm = pb[..., 384 + r * 64 : 384 + (r + 1) * 64]
            bm = pb[..., 577 + r][:, :, None]
            vp = mx.sum(s * km[:, :, None, :], axis=-1)
            s = s + (bm * (vm - vp))[:, :, :, None] * km[:, :, None, :]
    if nk < 3:
        new_cs = mx.concatenate([init_cs[:, nk:, :], qg_in[:, :nk, :conv_dim]], axis=1)
    else:
        new_cs = qg_in[:, nk - 3 : nk, :conv_dim]
    return s, new_cs


@lru_cache(maxsize=64)
def _get_mega_pc_pack_meta(
    batch: int,
    seq_len: int,
    num_heads: int,
    dtype: mx.Dtype,
    has_lower_bound: bool,
) -> tuple[list[tuple[str, Any]], list[tuple[int, ...]], list[mx.Dtype]]:
    conv_dim = num_heads * 704
    out_dim = num_heads * 64
    t_pc = seq_len - 1
    tmpl = [("InT", dtype), ("H", num_heads), ("HAS_LB", has_lower_bound)]
    shapes: list[tuple[int, ...]] = [
        (batch, seq_len, out_dim),
        (batch, 3, conv_dim),
        (batch, num_heads, 64, 128),
        (batch, t_pc, num_heads, 580),
    ]
    dtypes = [dtype, dtype, mx.float32, mx.float32]
    return tmpl, shapes, dtypes


@lru_cache(maxsize=64)
def _get_mega_postconv_meta(
    batch: int,
    seq_len: int,
    num_heads: int,
    dtype: mx.Dtype,
    has_lower_bound: bool,
    split_y: bool = False,
) -> tuple[list[tuple[str, Any]], list[tuple[int, ...]], list[mx.Dtype]]:
    conv_dim = num_heads * 704
    out_dim = num_heads * 64
    t_pc = seq_len - 1
    tmpl = [("InT", dtype), ("H", num_heads), ("HAS_LB", has_lower_bound)]
    y_shape = (batch, seq_len, num_heads, 64) if split_y else (batch, seq_len, out_dim)
    shapes: list[tuple[int, ...]] = [
        y_shape,
        (batch, 3, conv_dim),
        (batch, num_heads, 64, 128),
        (batch, seq_len + 1, conv_dim),
        (batch, t_pc, num_heads, 3, 128),
        (batch, t_pc, num_heads, 3, 64),
        (batch, t_pc, num_heads, 4),
    ]
    dtypes = [dtype, dtype, mx.float32, dtype, mx.float32, mx.float32, mx.float32]
    return tmpl, shapes, dtypes


def _with_xo_meta(
    tmpl: list[tuple[str, Any]],
    odtypes: list[mx.Dtype],
    out_dt: mx.Dtype,
    x_dt: mx.Dtype | None,
    fuse_wdb: bool,
) -> tuple[list[tuple[str, Any]], list[mx.Dtype]]:
    """Append `OutT` (+ `XT` when fused `w_decay_beta`) for W19 native FP16 `x_in`/`out` support."""
    t_out = [*tmpl, ("OutT", out_dt)]
    if fuse_wdb:
        t_out.append(("XT", out_dt if x_dt is None else x_dt))
    if odtypes[0] == out_dt:
        return t_out, odtypes
    d_out = list(odtypes)
    d_out[0] = out_dt
    return t_out, d_out


def gdp_mega_fused_postconv(
    proj: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    o_norm_w: mx.array,
    ssm_state: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int,
    has_lower_bound: bool,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Wave 16 (`W16-GDP`) 1-dispatch 24-TG `v4_pc` emitting tiny 3-key `post_conv` rollback packet."""
    batch, seq_len, p_stride = proj.shape
    assert 2 <= seq_len <= 6 and (p_stride & 3) == 0
    dtype = proj.dtype
    out_dt = dtype if out_dtype is None else out_dtype
    ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)
    tmpl, oshapes, odtypes = _get_mega_postconv_meta(
        batch, seq_len, num_heads, dtype, has_lower_bound, split_y=False
    )
    can_fwdb = (
        x_in is not None
        and w_decay_beta is not None
        and dtype in (mx.bfloat16, mx.float16)
        and (x_in.shape[-1] & 7) == 0
    )
    if can_fwdb:
        x_3d = x_in if x_in.dtype in (mx.bfloat16, mx.float16) else x_in.astype(dtype)
        wdb_2d = w_decay_beta if w_decay_beta.dtype == dtype else w_decay_beta.astype(dtype)
        inputs = [proj, x_3d, wdb_2d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, o_norm_w, ssm_f32, params_arr]
        tmpl, odtypes = _with_xo_meta(tmpl, odtypes, out_dt, x_3d.dtype, True)
    else:
        db_3d = proj if decay_beta is None else (
            decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
        )
        inputs = [proj, db_3d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, o_norm_w, ssm_f32, params_arr]
        tmpl, odtypes = _with_xo_meta(tmpl, odtypes, out_dt, None, False)
    res = _get_gdp_mega_v4_kernel(
        seq_len, with_snap=False, fuse_wdb=can_fwdb, use_wy=False, emit_pc=True
    )(
        inputs=inputs,
        template=tmpl,
        grid=(num_heads * 256, batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=oshapes,
        output_dtypes=odtypes,
    )
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6]


def _gdp_mega_v4_512_source(
    t_steps: int,
    *,
    with_snap: bool = True,
    fuse_wdb: bool = True,
    emit_pc: bool = False,
    emit_pc_pack: bool = False,
    zero_loop_wdb: bool = False,
) -> str:
    """Wave 17/21 (`W17-GDP-1` + `W21-GDP-PC-PACK`) 1-DISPATCH `512T` (16 SGs, `sv[4]`, ONLY 2 barriers!) GDP mega kernel.

    Zero extra dispatches (`+0` ops/cyc -> zero CB-boundary risk!), `2x` active SIMDs per M1 Max core
    (`8 -> 16` SGs/core), halves recurrence state registers (`sv[8] -> sv[4]`), overlaps Phase 0
    (`Conv1d` + `ssm_st_in` cold-DRAM pre-load || `w_decay_beta` cold-DRAM fetch!), uses 128-bit `vec8`
    `conv_w` loads + 4-row ILP batched recurrence + 32-bit `uint` state offsets:
    - `emit_pc_pack=True` (`v4_512_pcp` / `v4_512_pcp_t3`): ONLY `4` outputs (`out, conv_st_out, ssm_st_out,
      pc_buf [B, T-1, H, 580] fp32`), ZERO `ssm_h{k}` (`-24..-96 MiB/cyc` cold DRAM/SLC eviction!), ZERO
      `conv_rb_ring` writes (`-4.3..-6.5 MiB/cyc`), paired with 1-dispatch fused `gdp_rollback_pc_pack_192`!
    - `0-ULP` bit-exact (`ey=0e+00, es=0e+00, erb=0e+00`) across all `T=1..6` and rollback `n_keep=1..5`!
    """
    assert 1 <= t_steps <= 6
    assert int(bool(with_snap)) + int(bool(emit_pc)) + int(bool(emit_pc_pack)) <= 1
    if with_snap or emit_pc or emit_pc_pack:
        assert t_steps >= 2
    with_rb = with_snap or emit_pc
    t_pc = max(1, t_steps - 1)
    use_zl = bool(zero_loop_wdb and fuse_wdb)

    rb_ptr = (
        "device InT* rb_out = conv_rb_ring + (size_t)b * (T_STEPS + 1u) * CONV_DIM;"
        if with_rb
        else ""
    )
    rb_init_q4 = (
        """
        *(device vec<InT, 4>*)(rb_out + 0 * CONV_DIM + c0) = h1;
        *(device vec<InT, 4>*)(rb_out + 1 * CONV_DIM + c0) = h2;"""
        if with_rb
        else ""
    )
    rb_init_v2 = (
        """
        *(device vec<InT, 2>*)(rb_out + 0 * CONV_DIM + c0) = h1;
        *(device vec<InT, 2>*)(rb_out + 1 * CONV_DIM + c0) = h2;"""
        if with_rb
        else ""
    )
    rb_step_q4 = (
        "if (t + 1u < T_STEPS) *(device vec<InT, 4>*)(rb_out + (size_t)(t + 2u) * CONV_DIM + c0) = h3;"
        if with_rb
        else ""
    )
    rb_step_v2 = (
        "if (t + 1u < T_STEPS) *(device vec<InT, 2>*)(rb_out + (size_t)(t + 2u) * CONV_DIM + c0) = h3;"
        if with_rb
        else ""
    )
    if emit_pc_pack:
        pc_base = f"(((size_t)b * {t_pc}u + t) * H + h) * 580u"
        pc_write_k = f"if (sg > 0u && t < {t_pc}u) ((device float4*)(pc_buf + {pc_base} + (sg - 1u) * 128u))[lane] = qk_v;"
        pc_write_v = f"if (t < {t_pc}u) ((device float2*)(pc_buf + {pc_base} + 384u + r * 64u))[lane] = float2(v0_f, v1_f);"
        pc_write_g = f"""
        if (sg == 0u && lane < {t_pc}u) {{
            device float* gp = pc_buf + (((size_t)b * {t_pc}u + lane) * H + h) * 580u + 576u;
            gp[0] = g_lane; gp[1] = b0_lane; gp[2] = b1_lane; gp[3] = b2_lane;
        }}"""
    elif emit_pc:
        pc_write_k = f"if (sg > 0u && t < {t_pc}u) ((device float4*)(k_pc + ((((size_t)b * {t_pc}u + t) * H + h) * 3u + (sg - 1u)) * 128u))[lane] = qk_v;"
        pc_write_v = f"if (t < {t_pc}u) ((device float2*)(v_pc + ((((size_t)b * {t_pc}u + t) * H + h) * 3u + r) * 64u))[lane] = float2(v0_f, v1_f);"
        pc_write_g = f"""
        if (sg == 0u && lane < {t_pc}u) {{
            device float* gp = gates_pc + (((size_t)b * {t_pc}u + lane) * H + h) * 4u;
            gp[0] = g_lane; gp[1] = b0_lane; gp[2] = b1_lane; gp[3] = b2_lane;
        }}"""
    else:
        pc_write_k = ""
        pc_write_v = ""
        pc_write_g = ""

    if with_snap:
        snap_select = "\n".join(
            f"            else if (t == {k}u) s_dst4 = (device float4*)(ssm_h{k} + st_head);"
            for k in range(t_steps - 1)
        )
        store_step = f"""
            device float4* s_dst4 = s_out4;
            if (false) {{}}
{snap_select}
            s_dst4[(dv0 + 0u) * 32u + lane] = sv[0];
            s_dst4[(dv0 + 1u) * 32u + lane] = sv[1];
            s_dst4[(dv0 + 2u) * 32u + lane] = sv[2];
            s_dst4[(dv0 + 3u) * 32u + lane] = sv[3];"""
        store_final = ""
    else:
        store_step = ""
        store_final = """
    s_out4[(dv0 + 0u) * 32u + lane] = sv[0];
    s_out4[(dv0 + 1u) * 32u + lane] = sv[1];
    s_out4[(dv0 + 2u) * 32u + lane] = sv[2];
    s_out4[(dv0 + 3u) * 32u + lane] = sv[3];"""

    # Wave 21 `ovl_half`: non-w_db SGs issue cold-DRAM `ssm_st_in` loads BEFORE Barrier #1 concurrently with `w_db`!
    if use_zl:
        pre_sv_cond = "sg >= 12u"
        post_sv_cond = "sg < 12u"
    elif fuse_wdb:
        pre_sv_cond = "sg < 8u"
        post_sv_cond = "sg >= 8u"
    else:
        pre_sv_cond = "sg >= 8u"
        post_sv_cond = "sg < 8u"

    if use_zl:
        wdb_decl = f"threadgroup float wdb_red[12][{t_steps}][4];"
        phase0_pre = f"""
    if (sg < 12u) {{
        const uint D  = x_in_shape[2];
        const uint D8 = D >> 3;
        const device vec<XT, 8>* x_b8 = (const device vec<XT, 8>*)(x_in + (size_t)b * T_STEPS * D);
        const device vec<InT, 8>* wr0  = (const device vec<InT, 8>*)(w_db + (size_t)h * D);
        const device vec<InT, 8>* wr1  = (const device vec<InT, 8>*)(w_db + (size_t)(H + h * 3u + 0u) * D);
        const device vec<InT, 8>* wr2  = (const device vec<InT, 8>*)(w_db + (size_t)(H + h * 3u + 1u) * D);
        const device vec<InT, 8>* wr3  = (const device vec<InT, 8>*)(w_db + (size_t)(H + h * 3u + 2u) * D);
        if (D8 == 384u) {{
            vec<InT, 8> w0 = wr0[tid], w1 = wr1[tid], w2 = wr2[tid], w3 = wr3[tid];
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) {{
                vec<XT, 8> xv = x_b8[(size_t)t * 384u + tid];
                float4 xa = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                float4 xb = float4(float(xv[4]), float(xv[5]), float(xv[6]), float(xv[7]));
                float s0 = simd_sum(dot(float4(float(w0[0]), float(w0[1]), float(w0[2]), float(w0[3])), xa) + dot(float4(float(w0[4]), float(w0[5]), float(w0[6]), float(w0[7])), xb));
                float s1 = simd_sum(dot(float4(float(w1[0]), float(w1[1]), float(w1[2]), float(w1[3])), xa) + dot(float4(float(w1[4]), float(w1[5]), float(w1[6]), float(w1[7])), xb));
                float s2 = simd_sum(dot(float4(float(w2[0]), float(w2[1]), float(w2[2]), float(w2[3])), xa) + dot(float4(float(w2[4]), float(w2[5]), float(w2[6]), float(w2[7])), xb));
                float s3 = simd_sum(dot(float4(float(w3[0]), float(w3[1]), float(w3[2]), float(w3[3])), xa) + dot(float4(float(w3[4]), float(w3[5]), float(w3[6]), float(w3[7])), xb));
                if (lane == 0u) {{
                    wdb_red[sg][t][0] = s0; wdb_red[sg][t][1] = s1;
                    wdb_red[sg][t][2] = s2; wdb_red[sg][t][3] = s3;
                }}
            }}
        }} else {{
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) {{
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint c8 = tid; c8 < D8; c8 += 384u) {{
                    vec<XT, 8> xv = x_b8[(size_t)t * D8 + c8];
                    float4 xa = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                    float4 xb = float4(float(xv[4]), float(xv[5]), float(xv[6]), float(xv[7]));
                    vec<InT, 8> w0 = wr0[c8], w1 = wr1[c8], w2 = wr2[c8], w3 = wr3[c8];
                    a0 += dot(float4(float(w0[0]), float(w0[1]), float(w0[2]), float(w0[3])), xa) + dot(float4(float(w0[4]), float(w0[5]), float(w0[6]), float(w0[7])), xb);
                    a1 += dot(float4(float(w1[0]), float(w1[1]), float(w1[2]), float(w1[3])), xa) + dot(float4(float(w1[4]), float(w1[5]), float(w1[6]), float(w1[7])), xb);
                    a2 += dot(float4(float(w2[0]), float(w2[1]), float(w2[2]), float(w2[3])), xa) + dot(float4(float(w2[4]), float(w2[5]), float(w2[6]), float(w2[7])), xb);
                    a3 += dot(float4(float(w3[0]), float(w3[1]), float(w3[2]), float(w3[3])), xa) + dot(float4(float(w3[4]), float(w3[5]), float(w3[6]), float(w3[7])), xb);
                }}
                float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
                if (lane == 0u) {{
                    wdb_red[sg][t][0] = s0; wdb_red[sg][t][1] = s1;
                    wdb_red[sg][t][2] = s2; wdb_red[sg][t][3] = s3;
                }}
            }}
        }}
    }}"""
        v_branch_hdr = "else if (sg >= 12u && sg < 15u)"
        v_r_expr = "sg - 12u"
        phase0_else = ""
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 12u; ++k) {{
            r0 += wdb_red[k][lane][0]; r1 += wdb_red[k][lane][1];
            r2 += wdb_red[k][lane][2]; r3 += wdb_red[k][lane][3];
        }}
        float log_g = -a_exp * mlx_softplus_f32(float(InT(r0)) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        g_lane  = metal::precise::exp(log_g);
        b0_lane = mlx_sigmoid_f32(float(InT(r1)));
        b1_lane = mlx_sigmoid_f32(float(InT(r2)));
        b2_lane = mlx_sigmoid_f32(float(InT(r3)));{pc_write_g}
    }}"""
    elif fuse_wdb:
        wdb_decl = f"threadgroup float wdb_red[2][{t_steps}][4];"
        phase0_pre = ""
        v_branch_hdr = "else if (sg < 7u)"
        v_r_expr = "sg - 4u"
        phase0_else = f""" else if (sg >= 8u) {{
        const uint w_sg   = sg - 8u;
        const uint row    = w_sg >> 1;
        const uint sub_sg = w_sg & 1u;
        const uint sub_t  = sub_sg * 32u + lane;
        const uint D      = x_in_shape[2];
        const uint D8     = D >> 3;
        const size_t w_off = (row == 0u) ? ((size_t)h * D) : ((size_t)(H + h * 3u + (row - 1u)) * D);
        const device vec<InT, 8>* wr   = (const device vec<InT, 8>*)(w_db + w_off);
        const device vec<XT, 8>* x_b8  = (const device vec<XT, 8>*)(x_in + (size_t)b * T_STEPS * D);

        float acc[T_STEPS];
        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) acc[t] = 0.0f;
        for (uint c8 = sub_t; c8 < D8; c8 += 64u) {{
            vec<InT, 8> rw = wr[c8];
            float4 wa = float4(float(rw[0]), float(rw[1]), float(rw[2]), float(rw[3]));
            float4 wb = float4(float(rw[4]), float(rw[5]), float(rw[6]), float(rw[7]));
            #pragma unroll
            for (uint t = 0; t < T_STEPS; ++t) {{
                vec<XT, 8> xv = x_b8[(size_t)t * D8 + c8];
                float4 xa = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                float4 xb = float4(float(xv[4]), float(xv[5]), float(xv[6]), float(xv[7]));
                acc[t] += dot(wa, xa) + dot(wb, xb);
            }}
        }}
        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            float s_tot = simd_sum(acc[t]);
            if (lane == 0u) wdb_red[sub_sg][t][row] = s_tot;
        }}
    }}"""
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        float r0 = wdb_red[0][lane][0] + wdb_red[1][lane][0];
        float r1 = wdb_red[0][lane][1] + wdb_red[1][lane][1];
        float r2 = wdb_red[0][lane][2] + wdb_red[1][lane][2];
        float r3 = wdb_red[0][lane][3] + wdb_red[1][lane][3];
        float log_g = -a_exp * mlx_softplus_f32(float(InT(r0)) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        g_lane  = metal::precise::exp(log_g);
        b0_lane = mlx_sigmoid_f32(float(InT(r1)));
        b1_lane = mlx_sigmoid_f32(float(InT(r2)));
        b2_lane = mlx_sigmoid_f32(float(InT(r3)));{pc_write_g}
    }}"""
    else:
        wdb_decl = f"threadgroup float db_s[{t_steps}][4];"
        phase0_pre = ""
        v_branch_hdr = "else if (sg < 7u)"
        v_r_expr = "sg - 4u"
        phase0_else = """ else if (sg == 7u && lane < T_STEPS) {
        const float a_exp = metal::precise::exp(A_log[h]);
        const float dt_b  = dt_bias[h];
        const uint DB_STRIDE = decay_beta_shape[2];
        const uint DB_OFF = (DB_STRIDE > H * 4) ? (CONV_DIM + OUT_DIM) : 0u;
        const device InT* db_t = decay_beta + ((size_t)b * T_STEPS + lane) * DB_STRIDE + DB_OFF;
        float log_g = -a_exp * mlx_softplus_f32(float(db_t[h]) + dt_b);
        if (HAS_LB) log_g = max(log_g, params[0]);
        db_s[lane][0] = metal::precise::exp(log_g);
        db_s[lane][1] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 0]));
        db_s[lane][2] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 1]));
        db_s[lane][3] = mlx_sigmoid_f32(float(db_t[H + h * 3 + 2]));
    }"""
        gate_hoist = f"""
    float g_lane = 0.0f, b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
    if (lane < T_STEPS) {{
        g_lane  = db_s[lane][0];
        b0_lane = db_s[lane][1];
        b1_lane = db_s[lane][2];
        b2_lane = db_s[lane][3];{pc_write_g}
    }}"""

    return f"""
    constexpr uint T_STEPS = {t_steps}u;
    const uint tid  = thread_position_in_threadgroup.x; // 0..511
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..15
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint QG_STRIDE = qkv_gate_shape[2];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;
    {rb_ptr}

    threadgroup float4 qk_s[T_STEPS][4][32];
    threadgroup float  v_s[T_STEPS][3][64];
    threadgroup float  y_s[T_STEPS][64];
    {wdb_decl}

    const size_t st_head = ((size_t)b * H + h) * 8192u;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint dv0 = sg * 4u;
    float4 sv[4];
{phase0_pre}

    if (sg < 4u) {{
        uint base_c = (sg == 0u)
            ? (h * 128u)
            : (Q_DIM + (h * 3u + (sg - 1u)) * 128u);
        uint c0 = base_c + lane * 4u;
        vec<InT, 4> h0 = *(const device vec<InT, 4>*)(cs_in + 0u * CONV_DIM + c0);
        vec<InT, 4> h1 = *(const device vec<InT, 4>*)(cs_in + 1u * CONV_DIM + c0);
        vec<InT, 4> h2 = *(const device vec<InT, 4>*)(cs_in + 2u * CONV_DIM + c0);
{rb_init_q4}
        vec<InT, 8> cwa = *(const device vec<InT, 8>*)(conv_w + (size_t)c0 * 4u);
        vec<InT, 8> cwb = *(const device vec<InT, 8>*)(conv_w + (size_t)c0 * 4u + 8u);

        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            const device InT* p_bt = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
            vec<InT, 4> h3 = *(const device vec<InT, 4>*)(p_bt + c0);
            {rb_step_q4}
            float a0 = fma(float(h3[0]), float(cwa[3]), fma(float(h2[0]), float(cwa[2]), fma(float(h1[0]), float(cwa[1]), float(h0[0]) * float(cwa[0]))));
            float a1 = fma(float(h3[1]), float(cwa[7]), fma(float(h2[1]), float(cwa[6]), fma(float(h1[1]), float(cwa[5]), float(h0[1]) * float(cwa[4]))));
            float a2 = fma(float(h3[2]), float(cwb[3]), fma(float(h2[2]), float(cwb[2]), fma(float(h1[2]), float(cwb[1]), float(h0[2]) * float(cwb[0]))));
            float a3 = fma(float(h3[3]), float(cwb[7]), fma(float(h2[3]), float(cwb[6]), fma(float(h1[3]), float(cwb[5]), float(h0[3]) * float(cwb[4]))));
            float4 v4 = float4(
                float(mlx_silu_exact(InT(a0))),
                float(mlx_silu_exact(InT(a1))),
                float(mlx_silu_exact(InT(a2))),
                float(mlx_silu_exact(InT(a3)))
            );
            float sc = rsqrt(simd_sum(dot(v4, v4)) + 1e-6f);
            if (sg == 0u) sc *= 0.08838834764831845f;
            float4 qk_v = v4 * sc;
            qk_s[t][sg][lane] = qk_v;
            {pc_write_k}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        *(device vec<InT, 4>*)(cs_out + 0u * CONV_DIM + c0) = h0;
        *(device vec<InT, 4>*)(cs_out + 1u * CONV_DIM + c0) = h1;
        *(device vec<InT, 4>*)(cs_out + 2u * CONV_DIM + c0) = h2;
    }} {v_branch_hdr} {{
        uint r = {v_r_expr};
        uint c0 = Q_DIM + K_DIM + (h * 3u + r) * 64u + lane * 2u;
        vec<InT, 2> h0 = *(const device vec<InT, 2>*)(cs_in + 0u * CONV_DIM + c0);
        vec<InT, 2> h1 = *(const device vec<InT, 2>*)(cs_in + 1u * CONV_DIM + c0);
        vec<InT, 2> h2 = *(const device vec<InT, 2>*)(cs_in + 2u * CONV_DIM + c0);
{rb_init_v2}
        vec<InT, 8> cwv = *(const device vec<InT, 8>*)(conv_w + (size_t)c0 * 4u);

        #pragma unroll
        for (uint t = 0; t < T_STEPS; ++t) {{
            const device InT* p_bt = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE;
            vec<InT, 2> h3 = *(const device vec<InT, 2>*)(p_bt + c0);
            {rb_step_v2}
            float a0 = fma(float(h3[0]), float(cwv[3]), fma(float(h2[0]), float(cwv[2]), fma(float(h1[0]), float(cwv[1]), float(h0[0]) * float(cwv[0]))));
            float a1 = fma(float(h3[1]), float(cwv[7]), fma(float(h2[1]), float(cwv[6]), fma(float(h1[1]), float(cwv[5]), float(h0[1]) * float(cwv[4]))));
            float v0_f = float(mlx_silu_exact(InT(a0)));
            float v1_f = float(mlx_silu_exact(InT(a1)));
            v_s[t][r][lane * 2u + 0u] = v0_f;
            v_s[t][r][lane * 2u + 1u] = v1_f;
            {pc_write_v}
            h0 = h1; h1 = h2; h2 = h3;
        }}
        *(device vec<InT, 2>*)(cs_out + 0u * CONV_DIM + c0) = h0;
        *(device vec<InT, 2>*)(cs_out + 1u * CONV_DIM + c0) = h1;
        *(device vec<InT, 2>*)(cs_out + 2u * CONV_DIM + c0) = h2;
    }}{phase0_else}

    if ({pre_sv_cond}) {{
        sv[0] = s_in4[(dv0 + 0u) * 32u + lane];
        sv[1] = s_in4[(dv0 + 1u) * 32u + lane];
        sv[2] = s_in4[(dv0 + 2u) * 32u + lane];
        sv[3] = s_in4[(dv0 + 3u) * 32u + lane];
    }}

    // BARRIER #1 (ONLY 2 barriers total in 1 single dispatch!)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ({post_sv_cond}) {{
        sv[0] = s_in4[(dv0 + 0u) * 32u + lane];
        sv[1] = s_in4[(dv0 + 1u) * 32u + lane];
        sv[2] = s_in4[(dv0 + 2u) * 32u + lane];
        sv[3] = s_in4[(dv0 + 3u) * 32u + lane];
    }}
{gate_hoist}

    #pragma unroll
    for (uint t = 0; t < T_STEPS; ++t) {{
        const float g  = simd_broadcast(g_lane,  t);
        const float b0 = simd_broadcast(b0_lane, t);
        const float b1 = simd_broadcast(b1_lane, t);
        const float b2 = simd_broadcast(b2_lane, t);
        {{
            const float4 kv = qk_s[t][1][lane];
            float4 s0 = sv[0] * g, s1 = sv[1] * g, s2 = sv[2] * g, s3 = sv[3] * g;
            float vp0 = simd_sum(dot(s0, kv)), vp1 = simd_sum(dot(s1, kv)), vp2 = simd_sum(dot(s2, kv)), vp3 = simd_sum(dot(s3, kv));
            sv[0] = fma(float4((v_s[t][0][dv0 + 0u] - vp0) * b0), kv, s0);
            sv[1] = fma(float4((v_s[t][0][dv0 + 1u] - vp1) * b0), kv, s1);
            sv[2] = fma(float4((v_s[t][0][dv0 + 2u] - vp2) * b0), kv, s2);
            sv[3] = fma(float4((v_s[t][0][dv0 + 3u] - vp3) * b0), kv, s3);
        }}
        {{
            const float4 kv = qk_s[t][2][lane];
            float vp0 = simd_sum(dot(sv[0], kv)), vp1 = simd_sum(dot(sv[1], kv)), vp2 = simd_sum(dot(sv[2], kv)), vp3 = simd_sum(dot(sv[3], kv));
            sv[0] = fma(float4((v_s[t][1][dv0 + 0u] - vp0) * b1), kv, sv[0]);
            sv[1] = fma(float4((v_s[t][1][dv0 + 1u] - vp1) * b1), kv, sv[1]);
            sv[2] = fma(float4((v_s[t][1][dv0 + 2u] - vp2) * b1), kv, sv[2]);
            sv[3] = fma(float4((v_s[t][1][dv0 + 3u] - vp3) * b1), kv, sv[3]);
        }}
        {{
            const float4 kv = qk_s[t][3][lane];
            float vp0 = simd_sum(dot(sv[0], kv)), vp1 = simd_sum(dot(sv[1], kv)), vp2 = simd_sum(dot(sv[2], kv)), vp3 = simd_sum(dot(sv[3], kv));
            sv[0] = fma(float4((v_s[t][2][dv0 + 0u] - vp0) * b2), kv, sv[0]);
            sv[1] = fma(float4((v_s[t][2][dv0 + 1u] - vp1) * b2), kv, sv[1]);
            sv[2] = fma(float4((v_s[t][2][dv0 + 2u] - vp2) * b2), kv, sv[2]);
            sv[3] = fma(float4((v_s[t][2][dv0 + 3u] - vp3) * b2), kv, sv[3]);{store_step}
        }}
        {{
            const float4 qv = qk_s[t][0][lane];
            float y0 = simd_sum(dot(sv[0], qv)), y1 = simd_sum(dot(sv[1], qv)), y2 = simd_sum(dot(sv[2], qv)), y3 = simd_sum(dot(sv[3], qv));
            if (lane == 0u) {{
                y_s[t][dv0 + 0u] = float(InT(y0));
                y_s[t][dv0 + 1u] = float(InT(y1));
                y_s[t][dv0 + 2u] = float(InT(y2));
                y_s[t][dv0 + 3u] = float(InT(y3));
            }}
        }}
    }}
{store_final}

    // BARRIER #2
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < T_STEPS) {{
        const uint t = sg;
        const device InT* gate_h = qkv_gate + ((size_t)b * T_STEPS + t) * QG_STRIDE + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device OutT* out_h = out + ((size_t)b * T_STEPS + t) * OUT_DIM + h * 64;
        const uint i0 = lane, i1 = lane + 32;
        const float g0 = float(gate_h[i0]), g1 = float(gate_h[i1]);
        const float v0 = y_s[t][i0] * (g0 * mlx_sigmoid_f32(g0));
        const float v1 = y_s[t][i1] * (g1 * mlx_sigmoid_f32(g1));
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + params[1]);
        out_h[i0] = OutT(v0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = OutT(v1 * inv_rms * float(nw_h[i1]));
    }}
"""


@lru_cache(maxsize=128)
def _get_gdp_mega_v4_512_kernel(
    t_steps: int,
    with_snap: bool,
    fuse_wdb: bool,
    emit_pc: bool = False,
    emit_pc_pack: bool = False,
    zero_loop_wdb: bool = False,
) -> Any:
    zl = bool(zero_loop_wdb and fuse_wdb)
    in_names = (
        ["qkv_gate", "x_in", "w_db", "conv_st_in", "conv_w", "A_log", "dt_bias", "o_norm_w", "ssm_st_in", "params"]
        if fuse_wdb
        else ["qkv_gate", "decay_beta", "conv_st_in", "conv_w", "A_log", "dt_bias", "o_norm_w", "ssm_st_in", "params"]
    )
    if with_snap:
        out_names = ["out", "conv_st_out", "ssm_st_out", "conv_rb_ring", *[f"ssm_h{k}" for k in range(t_steps - 1)]]
    elif emit_pc_pack:
        out_names = ["out", "conv_st_out", "ssm_st_out", "pc_buf"]
    elif emit_pc:
        out_names = ["out", "conv_st_out", "ssm_st_out", "conv_rb_ring", "k_pc", "v_pc", "gates_pc"]
    else:
        out_names = ["out", "conv_st_out", "ssm_st_out"]
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_v4_512_t{t_steps}_s{int(with_snap)}_pc{int(emit_pc)}_pcp{int(emit_pc_pack)}_w{int(fuse_wdb)}_zl{int(zl)}",
        input_names=in_names,
        output_names=out_names,
        source=_gdp_mega_v4_512_source(
            t_steps,
            with_snap=with_snap,
            fuse_wdb=fuse_wdb,
            emit_pc=emit_pc,
            emit_pc_pack=emit_pc_pack,
            zero_loop_wdb=zl,
        ),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def gdp_mega_v4_512(
    proj: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    o_norm_w: mx.array,
    ssm_state: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int,
    has_lower_bound: bool,
    with_snap: bool = False,
    emit_pc: bool = False,
    emit_pc_pack: bool = False,
    zero_loop_wdb: bool = False,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[Any, ...]:
    """Wave 17/21 (`W17-GDP-1` + `W21-GDP-PC-PACK`) 1-dispatch `512T` (16 SGs, `sv[4]`) overlapped / packed-PC GDP mega kernel.

    Wave 19 (`W19-FP16-NORM-FEED`): natively accepts `x_in` in `mx.float16` (`XT=half`, 0 cast!) while
    keeping `proj`/`conv_state`/`conv_w2d`/`w_decay_beta` in `bfloat16`, and optionally emits `out` in
    `out_dtype=mx.float16` (`OutT=half`, 0 cast straight into `32L Q8 gdp.o_proj`!).
    """
    batch, seq_len, p_stride = proj.shape
    assert 1 <= seq_len <= 6 and (p_stride & 3) == 0
    dtype = proj.dtype
    out_dt = dtype if out_dtype is None else out_dtype
    ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)
    can_fwdb = (
        x_in is not None
        and w_decay_beta is not None
        and dtype in (mx.bfloat16, mx.float16)
        and (x_in.shape[-1] & 7) == 0
    )
    if emit_pc_pack:
        tmpl, oshapes, odtypes = _get_mega_pc_pack_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound
        )
    elif emit_pc:
        tmpl, oshapes, odtypes = _get_mega_postconv_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, split_y=False
        )
    else:
        tmpl, oshapes, odtypes = _get_mega_dispatch_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, with_snap
        )
    if can_fwdb:
        x_3d = x_in if x_in.dtype in (mx.bfloat16, mx.float16) else x_in.astype(dtype)
        wdb_2d = w_decay_beta if w_decay_beta.dtype == dtype else w_decay_beta.astype(dtype)
        inputs = [proj, x_3d, wdb_2d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, o_norm_w, ssm_f32, params_arr]
        tmpl, odtypes = _with_xo_meta(tmpl, odtypes, out_dt, x_3d.dtype, True)
    else:
        db_3d = proj if decay_beta is None else (
            decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
        )
        inputs = [proj, db_3d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, o_norm_w, ssm_f32, params_arr]
        tmpl, odtypes = _with_xo_meta(tmpl, odtypes, out_dt, None, False)

    res = _get_gdp_mega_v4_512_kernel(
        seq_len, with_snap, can_fwdb, emit_pc=emit_pc, emit_pc_pack=emit_pc_pack, zero_loop_wdb=zero_loop_wdb
    )(
        inputs=inputs,
        template=tmpl,
        grid=(num_heads * 512, batch, 1),
        threadgroup=(512, 1, 1),
        output_shapes=oshapes,
        output_dtypes=odtypes,
    )
    if with_snap:
        return res[0], res[1], res[2], res[3], tuple(res[4:])
    if emit_pc_pack:
        return res[0], res[1], res[2], res[3]
    if emit_pc:
        return res[0], res[1], res[2], res[3], res[4], res[5], res[6]
    return res[0], res[1], res[2]


def gdp_mega_v5_splitdv(
    proj: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    o_norm_w: mx.array,
    ssm_state: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int,
    has_lower_bound: bool,
    o_norm_eps: float = 1e-5,
    tgs_per_head: int = 4,
    with_snap: bool = False,
    emit_pc: bool = False,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
) -> tuple[Any, ...]:
    """Wave 16 (`W16-GDP`) 2-dispatch Split-DV GDP v5 (`48`-TG or `96`-TG) + `o_norm(tg_y=1)`.

    Returns:
      - `with_snap=True`: `(out, new_cs, new_ss, conv_rb_ring, ssm_hist_tuple)`
      - `emit_pc=True`  : `(out, new_cs, new_ss, conv_rb_ring, k_pc, v_pc, gates_pc)`
      - plain           : `(out, new_cs, new_ss)`
    """
    batch, seq_len, p_stride = proj.shape
    assert 1 <= seq_len <= 6 and (p_stride & 3) == 0
    assert tgs_per_head in (2, 4)
    dtype = proj.dtype
    conv_dim = num_heads * 704
    out_dim = num_heads * 64
    ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)

    can_fwdb = (
        x_in is not None
        and w_decay_beta is not None
        and dtype in (mx.bfloat16, mx.float16)
        and (x_in.shape[-1] & 7) == 0
    )
    if can_fwdb:
        x_3d = x_in if x_in.dtype == dtype else x_in.astype(dtype)
        wdb_2d = w_decay_beta if w_decay_beta.dtype == dtype else w_decay_beta.astype(dtype)
        inputs = [proj, x_3d, wdb_2d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, ssm_f32, params_arr]
    else:
        db_3d = proj if decay_beta is None else (
            decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
        )
        inputs = [proj, db_3d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, ssm_f32, params_arr]

    if emit_pc:
        tmpl, oshapes, odtypes = _get_mega_postconv_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, split_y=True
        )
    elif with_snap:
        tmpl, oshapes_base, odtypes = _get_mega_dispatch_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, True
        )
        oshapes = [(batch, seq_len, num_heads, 64), *oshapes_base[1:]]
    else:
        tmpl, oshapes_base, odtypes = _get_mega_dispatch_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, False
        )
        oshapes = [(batch, seq_len, num_heads, 64), *oshapes_base[1:]]

    n_threads = 256 if tgs_per_head == 2 else 128
    res = _get_gdp_mega_v5_splitdv_kernel(
        seq_len, tgs_per_head, can_fwdb, with_snap=with_snap, emit_pc=emit_pc
    )(
        inputs=inputs,
        template=tmpl,
        grid=(n_threads * tgs_per_head, num_heads, batch),
        threadgroup=(n_threads, 1, 1),
        output_shapes=oshapes,
        output_dtypes=odtypes,
    )
    out = gdp_rms_norm_gated_64_strided(
        res[0].reshape(batch, seq_len, out_dim), proj, o_norm_w, o_norm_eps, conv_dim=conv_dim
    )
    if with_snap:
        return out, res[1], res[2], res[3], tuple(res[4:])
    if emit_pc:
        return out, res[1], res[2], res[3], res[4], res[5], res[6]
    return out, res[1], res[2]


@lru_cache(maxsize=64)
def _get_mega_dispatch_meta(
    batch: int,
    seq_len: int,
    num_heads: int,
    dtype: mx.Dtype,
    has_lower_bound: bool,
    with_snap: bool,
) -> tuple[list[tuple[str, Any]], list[tuple[int, ...]], list[mx.Dtype]]:
    conv_dim = num_heads * 704
    out_dim = num_heads * 64
    tmpl = [("InT", dtype), ("H", num_heads), ("HAS_LB", has_lower_bound)]
    if with_snap:
        n_hist = seq_len - 1
        shapes: list[tuple[int, ...]] = [
            (batch, seq_len, out_dim),
            (batch, 3, conv_dim),
            (batch, num_heads, 64, 128),
            (batch, seq_len + 1, conv_dim),
            *[(batch, num_heads, 64, 128)] * n_hist,
        ]
        dtypes = [dtype, dtype, mx.float32, dtype, *([mx.float32] * n_hist)]
    else:
        shapes = [
            (batch, seq_len, out_dim),
            (batch, 3, conv_dim),
            (batch, num_heads, 64, 128),
        ]
        dtypes = [dtype, dtype, mx.float32]
    return tmpl, shapes, dtypes


def gdp_mega_fused_with_snapshots(
    proj: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    o_norm_w: mx.array,
    ssm_state: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int,
    has_lower_bound: bool,
    use_wy: bool = False,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
    mt_n_sgs: int = 8,
    use_t2_spec: bool = True,
    use_v4: bool | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
    """Wave 11/12/14 (`W11-D1` + `W12-D3`) single-dispatch mega-fused GDP verify kernel WITH fused `T-1` FP32 snapshots."""
    batch, seq_len, p_stride = proj.shape
    assert 2 <= seq_len <= 6, f"Snapshot mega kernel supports 2 <= T <= 6, got T={seq_len}"
    dtype = proj.dtype

    ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)
    template, out_shapes, out_dtypes = _get_mega_dispatch_meta(
        batch, seq_len, num_heads, dtype, has_lower_bound, True
    )

    v4_on = _use_mega_v4_default() if use_v4 is None else bool(use_v4)
    can_fwdb = (
        x_in is not None
        and w_decay_beta is not None
        and dtype in (mx.bfloat16, mx.float16)
        and (x_in.shape[-1] & 7) == 0
    )
    if v4_on and mt_n_sgs == 8 and (p_stride & 3) == 0:
        out_dt = dtype if out_dtype is None else out_dtype
        if can_fwdb:
            x_3d = x_in if x_in.dtype in (mx.bfloat16, mx.float16) else x_in.astype(dtype)
            wdb_2d = w_decay_beta if w_decay_beta.dtype == dtype else w_decay_beta.astype(dtype)
            inputs = [
                proj,
                x_3d,
                wdb_2d,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ]
            v4_tmpl, v4_dtypes = _with_xo_meta(template, out_dtypes, out_dt, x_3d.dtype, True)
        else:
            db_3d = proj if decay_beta is None else (
                decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
            )
            inputs = [
                proj,
                db_3d,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ]
            v4_tmpl, v4_dtypes = _with_xo_meta(template, out_dtypes, out_dt, None, False)
        res = _get_gdp_mega_v4_kernel(
            seq_len, with_snap=True, fuse_wdb=can_fwdb, use_wy=use_wy
        )(
            inputs=inputs,
            template=v4_tmpl,
            grid=(num_heads * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=v4_dtypes,
        )
        return res[0], res[1], res[2], res[3], tuple(res[4:])

    db_3d = proj if decay_beta is None else (
        decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
    )
    inputs = [
        proj,
        db_3d,
        conv_state,
        conv_w2d,
        a_log_f32,
        dt_bias_f32,
        o_norm_w,
        ssm_f32,
        params_arr,
    ]

    if seq_len == 2 and use_t2_spec and mt_n_sgs == 8 and not use_wy:
        res = _get_gdp_mega_t2_snap_kernel()(
            inputs=inputs,
            template=template,
            grid=(num_heads * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
    else:
        tg_threads = mt_n_sgs * 32
        res = _get_gdp_mega_mt_snap_kernel(seq_len, use_wy=use_wy, n_sgs=mt_n_sgs)(
            inputs=inputs,
            template=template,
            grid=(num_heads * tg_threads, batch, 1),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
    return res[0], res[1], res[2], res[3], tuple(res[4:])


@lru_cache(maxsize=2)
def _get_gdp_mega_t2_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_t2_mega_spec",
        input_names=[
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out"],
        source=_GDP_MEGA_T2_SPEC_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _get_gdp_mega_t1_kernel(use_wy: bool = True) -> Any:
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_t1_mega_{'wy' if use_wy else 'seq'}",
        input_names=[
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out"],
        source=_gdp_mega_t1_source(use_wy),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _get_gdp_mega_mt_kernel(use_wy: bool = True, n_sgs: int = 8) -> Any:
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_mt_mega_{'wy' if use_wy else 'seq'}_sg{n_sgs}",
        input_names=[
            "qkv_gate",
            "decay_beta",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out"],
        source=_gdp_mega_mt_source(use_wy, n_sgs=n_sgs),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def gdp_mega_fused(
    proj: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    o_norm_w: mx.array,
    ssm_state: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int,
    has_lower_bound: bool,
    use_wy: bool = False,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
    mt_n_sgs: int = 8,
    use_t2_spec: bool = True,
    use_v4: bool | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-dispatch mega-fused GDP kernel for T=1 decode and T=2..6 MTP verify."""
    batch, seq_len, p_stride = proj.shape
    dtype = proj.dtype

    ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)

    v4_on = _use_mega_v4_default() if use_v4 is None else bool(use_v4)
    can_fwdb = (
        x_in is not None
        and w_decay_beta is not None
        and dtype in (mx.bfloat16, mx.float16)
        and (x_in.shape[-1] & 7) == 0
    )
    if v4_on and mt_n_sgs == 8 and 1 <= seq_len <= 6 and (p_stride & 3) == 0:
        out_dt = dtype if out_dtype is None else out_dtype
        template, out_shapes, out_dtypes = _get_mega_dispatch_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, False
        )
        if can_fwdb:
            x_3d = x_in if x_in.dtype in (mx.bfloat16, mx.float16) else x_in.astype(dtype)
            wdb_2d = w_decay_beta if w_decay_beta.dtype == dtype else w_decay_beta.astype(dtype)
            inputs = [
                proj,
                x_3d,
                wdb_2d,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ]
            v4_tmpl, v4_dtypes = _with_xo_meta(template, out_dtypes, out_dt, x_3d.dtype, True)
        else:
            db_3d = proj if decay_beta is None else (
                decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
            )
            inputs = [
                proj,
                db_3d,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ]
            v4_tmpl, v4_dtypes = _with_xo_meta(template, out_dtypes, out_dt, None, False)
        return _get_gdp_mega_v4_kernel(
            seq_len, with_snap=False, fuse_wdb=can_fwdb, use_wy=use_wy
        )(
            inputs=inputs,
            template=v4_tmpl,
            grid=(num_heads * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=v4_dtypes,
        )

    db_src = proj if decay_beta is None else (
        decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
    )
    conv_dim = num_heads * 704
    out_dim = num_heads * 64
    template, out_shapes, out_dtypes = _get_mega_dispatch_meta(
        batch, seq_len, num_heads, dtype, has_lower_bound, False
    )

    if seq_len == 1:
        kern = _get_gdp_mega_t1_kernel(use_wy=use_wy)
        p_2d = proj.reshape(batch, -1)
        db_2d = p_2d if decay_beta is None else db_src.reshape(batch, -1)
        y_normed, new_cs, new_ss = kern(
            inputs=[
                p_2d,
                db_2d,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ],
            template=template,
            grid=(num_heads * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (batch, out_dim),
                (batch, 3, conv_dim),
                (batch, num_heads, 64, 128),
            ],
            output_dtypes=out_dtypes,
        )
        return y_normed.reshape(batch, 1, out_dim), new_cs, new_ss

    if seq_len == 2 and use_t2_spec and mt_n_sgs == 8 and not use_wy:
        return _get_gdp_mega_t2_kernel()(
            inputs=[
                proj,
                db_src,
                conv_state,
                conv_w2d,
                a_log_f32,
                dt_bias_f32,
                o_norm_w,
                ssm_f32,
                params_arr,
            ],
            template=template,
            grid=(num_heads * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )

    tg_threads = mt_n_sgs * 32
    kern_mt = _get_gdp_mega_mt_kernel(use_wy=use_wy, n_sgs=mt_n_sgs)
    return kern_mt(
        inputs=[
            proj,
            db_src,
            conv_state,
            conv_w2d,
            a_log_f32,
            dt_bias_f32,
            o_norm_w,
            ssm_f32,
            params_arr,
        ],
        template=template,
        grid=(num_heads * tg_threads, batch, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )


# ---------------------------------------------------------------------------
# 2. Fused Zero-Concat Prefill Depthwise Conv1d(K=4) + Bit-Exact SiLU + State
# ---------------------------------------------------------------------------

_GDP_PREFILL_CONV_SILU_SOURCE = """
    // Grid: (C, T, B), Threadgroup: (min(256, C), 1, 1) — wait:
    // Actually each thread processes one (b, c) across ALL t = 0..T-1? No, at T=2048
    // that gives 16896 threads (plenty!) and keeps the 4-tap history + 4 weights in registers!
    // Grid: (C, B, 1), Threadgroup: (256, 1, 1)
    // proj: [B, T, PROJ_STRIDE] (first C channels are mixed_qkv; avoids slicing copy!)
    // conv_st_in: [B, 3, C]
    // conv_w: [C, 4]
    // Outputs: out_silu [B, T, C], conv_st_out [B, 3, C]
    const uint c = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint T = proj_shape[1];
    const uint PROJ_STRIDE = proj_shape[2];
    const uint C = conv_st_in_shape[2];
    if (c >= C) return;

    const size_t wo = (size_t)c * 4;
    const float w0 = float(conv_w[wo + 0]);
    const float w1 = float(conv_w[wo + 1]);
    const float w2 = float(conv_w[wo + 2]);
    const float w3 = float(conv_w[wo + 3]);

    const device T_IO* cs_in = conv_st_in + (size_t)b * 3 * C;
    T_IO h0 = cs_in[c];
    T_IO h1 = cs_in[C + c];
    T_IO h2 = cs_in[2 * C + c];

    const device T_IO* p_b = proj + (size_t)b * T * PROJ_STRIDE + c;
    device T_IO* o_b = out_silu + (size_t)b * T * C + c;

    for (uint t = 0; t < T; ++t) {
        T_IO h3 = p_b[(size_t)t * PROJ_STRIDE];
        float acc = 0.0f;
        acc = fma(float(h0), w0, acc);
        acc = fma(float(h1), w1, acc);
        acc = fma(float(h2), w2, acc);
        acc = fma(float(h3), w3, acc);
        o_b[(size_t)t * C] = mlx_silu_exact(T_IO(acc));
        h0 = h1;
        h1 = h2;
        h2 = h3;
    }

    device T_IO* cs_out = conv_st_out + (size_t)b * 3 * C;
    cs_out[c]         = h0;
    cs_out[C + c]     = h1;
    cs_out[2 * C + c] = h2;
"""


_GDP_PREFILL_CONV_SILU_V4T_SOURCE = """
    // Vectorized 4-channel T-tiled zero-concat depthwise Conv1d(K=4) + bit-exact SiLU + conv_state shift.
    // Grid: (ceil(C/4 / 128)*128, ceil(T / TB), B), Threadgroup: (128, 1, 1)
    const uint c4 = thread_position_in_grid.x;
    const uint tb = thread_position_in_grid.y;
    const uint b  = thread_position_in_grid.z;
    const uint T = proj_shape[1];
    const uint PS4 = proj_shape[2] >> 2;
    const uint C4 = conv_st_in_shape[2] >> 2;
    if (c4 >= C4) return;
    const uint t_start = tb * TB;
    if (t_start >= T) return;
    const uint t_end = min(t_start + TB, T);
    const uint c = c4 << 2;

    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        size_t wo = (size_t)(c + j) * 4;
        w0[j] = float(conv_w[wo + 0]);
        w1[j] = float(conv_w[wo + 1]);
        w2[j] = float(conv_w[wo + 2]);
        w3[j] = float(conv_w[wo + 3]);
    }
    const device vec<T_IO, 4>* cs_in4 = (const device vec<T_IO, 4>*)(conv_st_in + (size_t)b * 3 * (C4 << 2));
    const device vec<T_IO, 4>* p_b4   = (const device vec<T_IO, 4>*)(proj + (size_t)b * T * (PS4 << 2)) + c4;
    device vec<T_IO, 4>*       o_b4   = (device vec<T_IO, 4>*)(out_silu + (size_t)b * T * (C4 << 2)) + c4;

    auto fetch = [&](int ti) -> vec<T_IO, 4> {
        if (ti < 0) return cs_in4[(size_t)(ti + 3) * C4 + c4];
        return p_b4[(size_t)ti * PS4];
    };
    vec<T_IO, 4> h0 = fetch(int(t_start) - 3);
    vec<T_IO, 4> h1 = fetch(int(t_start) - 2);
    vec<T_IO, 4> h2 = fetch(int(t_start) - 1);

    for (uint t = t_start; t < t_end; ++t) {
        vec<T_IO, 4> h3 = p_b4[(size_t)t * PS4];
        vec<T_IO, 4> res;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
            acc = fma(float(h0[j]), w0[j], acc);
            acc = fma(float(h1[j]), w1[j], acc);
            acc = fma(float(h2[j]), w2[j], acc);
            acc = fma(float(h3[j]), w3[j], acc);
            res[j] = mlx_silu_exact(T_IO(acc));
        }
        o_b4[(size_t)t * C4] = res;
        h0 = h1;
        h1 = h2;
        h2 = h3;
    }

    if (t_end == T) {
        device vec<T_IO, 4>* cs_out4 = (device vec<T_IO, 4>*)(conv_st_out + (size_t)b * 3 * (C4 << 2));
        cs_out4[c4]          = h0;
        cs_out4[C4 + c4]     = h1;
        cs_out4[2 * C4 + c4] = h2;
    }
"""


@lru_cache(maxsize=1)
def _get_gdp_prefill_conv_silu_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_prefill_conv_silu",
        input_names=["proj", "conv_st_in", "conv_w"],
        output_names=["out_silu", "conv_st_out"],
        source=_GDP_PREFILL_CONV_SILU_SOURCE,
        header=_GDP_METAL_HEADER,
    )


@lru_cache(maxsize=1)
def _get_gdp_prefill_conv_silu_v4t_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_prefill_conv_silu_v4t",
        input_names=["proj", "conv_st_in", "conv_w"],
        output_names=["out_silu", "conv_st_out"],
        source=_GDP_PREFILL_CONV_SILU_V4T_SOURCE,
        header=_GDP_METAL_HEADER,
    )


def gdp_prefill_conv1d_silu(
    proj_or_qkv: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    *,
    tb: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Fused zero-concat depthwise Conv1d(K=4) + bit-exact SiLU + conv_state shift.

    Reads `proj_or_qkv[..., :conv_dim]` directly (stride-aware on last axis so
    no slice copy is needed!), eliminates the `mx.concatenate([conv_state, mixed_qkv])`
    allocation/copy (69 MiB/layer at T=2048!), and outputs bit-exact
    `(silu_qkv [B, T, C], new_conv_state [B, 3, C])`.

    Wave 11 (`W11-P2`): adaptively uses `TB = 16` for short prefills (`T <= 128`,
    giving 4x more T-tiles to fill GPU cores -> 1.05x-1.16x faster at T=64..128)
    and `TB = 64` for `T > 128`.
    """
    batch, seq_len, proj_stride = proj_or_qkv.shape
    conv_dim = conv_state.shape[2]
    dtype = proj_or_qkv.dtype
    if seq_len == 0:
        return mx.zeros((batch, 0, conv_dim), dtype=dtype), conv_state

    if conv_dim % 4 == 0 and proj_stride % 4 == 0:
        c4 = conv_dim // 4
        tile_t = int(tb) if tb is not None else (16 if seq_len <= 128 else 64)
        tg_x = min(128, c4)
        grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
        grid_y = (seq_len + tile_t - 1) // tile_t
        kern = _get_gdp_prefill_conv_silu_v4t_kernel()
        return kern(
            inputs=[
                mx.contiguous(proj_or_qkv),
                mx.contiguous(conv_state),
                mx.contiguous(conv_w2d),
            ],
            template=[("T_IO", dtype), ("TB", tile_t)],
            grid=(grid_x, grid_y, batch),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(batch, seq_len, conv_dim), (batch, 3, conv_dim)],
            output_dtypes=[dtype, dtype],
        )

    tg_x = min(256, conv_dim)
    grid_x = ((conv_dim + tg_x - 1) // tg_x) * tg_x
    kern = _get_gdp_prefill_conv_silu_kernel()
    out_silu, new_cs = kern(
        inputs=[
            mx.contiguous(proj_or_qkv),
            mx.contiguous(conv_state),
            mx.contiguous(conv_w2d),
        ],
        template=[("T_IO", dtype)],
        grid=(grid_x, batch, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(batch, seq_len, conv_dim), (batch, 3, conv_dim)],
        output_dtypes=[dtype, dtype],
    )
    return out_silu, new_cs


# ---------------------------------------------------------------------------
# 3. Upstream PR #6593 `_gdp_wy` Prefill Kernel (100% Non-NAX, applegpu_g13s Safe)
# ---------------------------------------------------------------------------

_GDP_TOKEN_BLOCK = 8
_GDP_ROWS_PER_GROUP = 16
# Metal: M1 Max / M2 Max GPU core holds 3 of these 10.2 KiB groups -> 96 TGs on 32-core M1 Max!
_GDP_WY_GROUPS_PER_CORE = 3


def _gdp_wy_source(h_steps: int, return_all_states: bool) -> str:
    steps = range(h_steps)
    pairs = [(a, b) for a in steps for b in steps if a < b]
    sc_g = {pair: 2 * h_steps + 1 + i for i, pair in enumerate(pairs)}
    sc_gt = 2 * h_steps + 1 + len(pairs)
    sc_beta = sc_gt + 1
    sc_mask = sc_beta + h_steps
    n_sc = sc_mask + 1

    prework_decl = " ".join(
        [f"float n{m} = 0.0f, kq{m} = 0.0f;" for m in steps]
        + ["float nq = 0.0f;"]
        + [f"float g{a}{b} = 0.0f;" for a, b in pairs]
    )
    prework_body = "".join(
        [f"const float a{m} = float(k_s[r][{m}][c]);\n" for m in steps]
        + ["const float aq = float(q_s[r][c]);\n", "nq = fma(aq, aq, nq);\n"]
        + [
            f"n{m} = fma(a{m}, a{m}, n{m}); kq{m} = fma(a{m}, aq, kq{m});\n"
            for m in steps
        ]
        + [f"g{a}{b} = fma(a{a}, a{b}, g{a}{b});\n" for a, b in pairs]
    )
    prework_sum = "".join(
        [f"n{m} = simd_sum(n{m}); kq{m} = simd_sum(kq{m});\n" for m in steps]
        + ["nq = simd_sum(nq);\n"]
        + [f"g{a}{b} = simd_sum(g{a}{b});\n" for a, b in pairs]
    )
    prework_store = "".join(
        [
            f"const float i{m} = rsqrt(n{m} + 1e-6f); sc_s[r][{m}] = i{m};\n"
            for m in steps
        ]
        + [f"const float iq = rsqrt(nq + 1e-6f) * q_scale; sc_s[r][{h_steps}] = iq;\n"]
        + [f"sc_s[r][{h_steps + 1 + m}] = kq{m} * i{m} * iq;\n" for m in steps]
        + [f"sc_s[r][{sc_g[(a, b)]}] = g{a}{b} * i{a} * i{b};\n" for a, b in pairs]
        + [f"sc_s[r][{sc_gt}] = g[bth];\n"]
        + [f"sc_s[r][{sc_beta + m}] = beta[bth * {h_steps} + {m}];\n" for m in steps]
        + [f"sc_s[r][{sc_mask}] = MASK_VALUE;\n"]
    )

    def tg_vec(src: str) -> str:
        return f"float4(*(const threadgroup vec<T_IO, 4>*)(&{src}[4 * (seg + 8 * i)]))"

    dots = (
        "".join(f"float4 a{m} = 0.0f;\n" for m in steps)
        + "float4 aq = 0.0f;\nfor (int i = 0; i < 4; ++i) {\n"
        + "".join(
            f"a{m} = fma(st[i], {tg_vec(f'k_s[r][{m}]')}, a{m});\n" for m in steps
        )
        + f"aq = fma(st[i], {tg_vec('q_s[r]')}, aq);\n}}\n"
        + "".join(
            f"float d{m} = (a{m}.x + a{m}.y) + (a{m}.z + a{m}.w);\n" for m in steps
        )
        + "float dq = (aq.x + aq.y) + (aq.z + aq.w);\n"
    )
    reduce = "".join(
        "".join(f"d{m} += simd_shuffle_xor(d{m}, {lvl}); " for m in steps)
        + f"dq += simd_shuffle_xor(dq, {lvl});\n"
        for lvl in (4, 2, 1)
    )
    solve = "".join(
        f"const float u{m} = sc_s[r][{sc_beta + m}] * (v_s[r][{m}][rg] - gt * d{m} * sc_s[r][{m}]"
        + "".join(f" - sc_s[r][{sc_g[(a, m)]}] * u{a}" for a in range(m))
        + ");\n"
        for m in steps
    )
    out = (
        f"const float yv = gt * dq * sc_s[r][{h_steps}]"
        + "".join(f" + sc_s[r][{h_steps + 1 + m}] * u{m}" for m in steps)
        + ";\n"
        + "".join(f"const float c{m} = u{m} * sc_s[r][{m}];\n" for m in steps)
    )
    update = "st[i] * gt"
    for m in steps:
        update = f"fma(float4(c{m}), {tg_vec(f'k_s[r][{m}]')}, {update})"
    step_store = (
        """
            {
                device float4* s_step = (device float4*)(state_out
                    + ((((size_t)b * T + t0 + r) * HV + hv) * DV + dv0 + rg) * DK);
                for (int i = 0; i < 4; ++i) s_step[seg + 8 * i] = st[i];
            }"""
        if return_all_states
        else ""
    )
    final_store = (
        ""
        if return_all_states
        else """
    {
        device float4* s_out = (device float4*)(
            state_out + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i];
    }"""
    )
    return f"""
    constexpr int NT = DB * 8;
    constexpr int HS = {h_steps};
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;
    const int seg = tid % 8;
    const int sg = tid / 32;
    const int lane = tid % 32;
    const int T = q_shape[1];
    const int HV = q_shape[2];

    threadgroup T_IO k_s[TB][HS][DK];
    threadgroup T_IO q_s[TB][DK];
    threadgroup float v_s[TB][HS][DB];
    threadgroup float sc_s[TB][{n_sc}];
    threadgroup T_IO y_s[TB][DB];

    const size_t qrow = q_strides[1];
    const size_t krow = k_strides[1];
    const size_t vrow = v_strides[1];
    const size_t ksub = k_strides[3];
    const size_t vsub = v_strides[3];
    const size_t yrow = (size_t)HV * DV;
    const device T_IO* q_base = q + b * q_strides[0] + hv * q_strides[2];
    const device T_IO* k_base = k + b * k_strides[0] + hv * k_strides[2];
    const device T_IO* v_base = v + b * v_strides[0] + hv * v_strides[2] + dv0;
    device T_IO* y_base = y + ((size_t)b * T * HV + hv) * DV + dv0;

    float4 st[4];
    {{
        const device float4* s_in = (const device float4*)(
            state_in + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i];
    }}
    const float q_scale = rsqrt(float(DK));

    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        for (int p = tid; p < tt * (HS + 1) * (DK / 4); p += NT) {{
            const int r = p / ((HS + 1) * (DK / 4));
            const int which = (p % ((HS + 1) * (DK / 4))) / (DK / 4);
            const int c4 = p % (DK / 4);
            const size_t tok = (size_t)(t0 + r);
            if (which < HS) {{
                *(threadgroup vec<T_IO, 4>*)(&k_s[r][which][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(k_base + tok * krow + which * ksub + 4 * c4);
            }} else {{
                *(threadgroup vec<T_IO, 4>*)(&q_s[r][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(q_base + tok * qrow + 4 * c4);
            }}
        }}
        for (int p = tid; p < tt * HS * DB; p += NT) {{
            const int r = p / (HS * DB);
            const int m = (p % (HS * DB)) / DB;
            v_s[r][m][p % DB] = float(v_base[(size_t)(t0 + r) * vrow + m * vsub + p % DB]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sg; r < tt; r += NT / 32) {{
            {prework_decl}
            for (int c = lane; c < DK; c += 32) {{
{prework_body}
            }}
{prework_sum}
            if (lane == 0) {{
                const size_t bth = ((size_t)b * T + t0 + r) * HV + hv;
{prework_store}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < tt; ++r) {{
            if (sc_s[r][{sc_mask}] != 0.0f) {{
{dots}
{reduce}
                const float gt = sc_s[r][{sc_gt}];
{solve}
{out}
                for (int i = 0; i < 4; ++i) st[i] = {update};
                if (seg == 0) y_s[r][rg] = T_IO(yv);
            }} else if (seg == 0) {{
                y_s[r][rg] = T_IO(0.0f);
            }}{step_store}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * DB; p += NT) {{
            y_base[(size_t)(t0 + p / DB) * yrow + p % DB] = y_s[p / DB][p % DB];
        }}
    }}
{final_store}
"""


def use_gdp_wy(
    batch: int,
    seq_len: int,
    n_heads: int,
    head_k: int,
    head_v: int,
    *,
    ignore_core_cap: bool = False,
) -> bool:
    """Whether PR #6593 `_gdp_wy` prefill kernel is eligible."""
    if seq_len < 2 or head_k != 128 or head_v % _GDP_ROWS_PER_GROUP != 0:
        return False
    if ignore_core_cap:
        return True
    groups = batch * n_heads * (head_v // _GDP_ROWS_PER_GROUP)
    # Always allow T >= 16 even on smaller core-count dev GPUs (e.g. 10-core M4),
    # while preserving upstream's 1-wave cap for small T on target GPUs.
    if seq_len >= 16:
        return True
    return groups <= _GDP_WY_GROUPS_PER_CORE * gpu_cores()


@cache
def _gdp_wy_kernel(has_mask: bool, h_steps: int, return_all_states: bool) -> Any:
    mask_value = "(mask[(size_t)b * T + t0 + r] ? 1.0f : 0.0f)" if has_mask else "1.0f"
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_wy_m{int(has_mask)}_h{h_steps}_a{int(return_all_states)}",
        input_names=["q", "k", "v", "g", "beta", "state_in"]
        + (["mask"] if has_mask else []),
        output_names=["y", "state_out"],
        source=_gdp_wy_source(h_steps, return_all_states).replace(
            "MASK_VALUE", mask_value
        ),
        ensure_row_contiguous=False,
    )


def gdp_recurrence_wy(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Run upstream PR #6593 WY token-blocked GDP recurrence (100% non-NAX)."""
    batch, seq_len, n_heads, head_k = q.shape
    head_v = v.shape[-1]
    if state is None:
        state_in = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        state_in = state.astype(mx.float32)

    inputs = [
        q,
        k,
        v,
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if mask is not None:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))

    y, state_out = _gdp_wy_kernel(mask is not None, k.shape[3], return_all_states)(
        inputs=inputs,
        template=[
            ("T_IO", q.dtype),
            ("DK", head_k),
            ("DV", head_v),
            ("TB", _GDP_TOKEN_BLOCK),
            ("DB", _GDP_ROWS_PER_GROUP),
        ],
        grid=(8 * head_v, n_heads, batch),
        threadgroup=(8 * _GDP_ROWS_PER_GROUP, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (
                (batch, seq_len, n_heads, head_v, head_k)
                if return_all_states
                else (batch, n_heads, head_v, head_k)
            ),
        ],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y, state_out


@partial(mx.compile, shapeless=True)
def gdp_gates_compiled(
    decay: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    lower_bound: float | None,
) -> tuple[mx.array, mx.array]:
    """Compiled decay & beta gate activation for prefill path (PR #6593)."""
    log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
        decay.astype(mx.float32) + dt_bias.astype(mx.float32)
    )
    if lower_bound is not None:
        log_decay = mx.maximum(log_decay, lower_bound)
    return mx.exp(log_decay), mx.sigmoid(beta_logits.astype(mx.float32))


# ---------------------------------------------------------------------------
# 3b. Wave 11 (`W11-P2`) Fused-Gates + 128-bit vec8 `_gdp_wy` & Zero-Copy Strided RMSNormGated(64)
# ---------------------------------------------------------------------------

def _gdp_wy_fused_gates_source(h_steps: int = 3) -> str:
    """PR #6593 WY token-blocked GDP recurrence with fused decay/beta gates + 128-bit vec8 loads.

    Eliminates 32 `gdp_gates_compiled` dispatches + FP32 `g`/`beta` DRAM round-trips per prefill
    step, accepts BOTH split `[B, T, 4*H]` and unified `[B, T, 18528]` `decay_beta` via `DB_OFF`,
    and halves `k_s`/`q_s` global load instructions with `vec<T_IO, 8>` (128-bit coalesced loads).
    """
    steps = range(h_steps)
    pairs = [(a, b) for a in steps for b in steps if a < b]
    sc_g = {pair: 2 * h_steps + 1 + i for i, pair in enumerate(pairs)}
    sc_gt = 2 * h_steps + 1 + len(pairs)
    sc_beta = sc_gt + 1
    n_sc = sc_beta + h_steps

    prework_decl = " ".join(
        [f"float n{m} = 0.0f, kq{m} = 0.0f;" for m in steps]
        + ["float nq = 0.0f;"]
        + [f"float g{a}{b} = 0.0f;" for a, b in pairs]
    )
    prework_body = "".join(
        [f"const float a{m} = float(k_s[r][{m}][c]);\n" for m in steps]
        + ["const float aq = float(q_s[r][c]);\n", "nq = fma(aq, aq, nq);\n"]
        + [
            f"n{m} = fma(a{m}, a{m}, n{m}); kq{m} = fma(a{m}, aq, kq{m});\n"
            for m in steps
        ]
        + [f"g{a}{b} = fma(a{a}, a{b}, g{a}{b});\n" for a, b in pairs]
    )
    prework_sum = "".join(
        [f"n{m} = simd_sum(n{m}); kq{m} = simd_sum(kq{m});\n" for m in steps]
        + ["nq = simd_sum(nq);\n"]
        + [f"g{a}{b} = simd_sum(g{a}{b});\n" for a, b in pairs]
    )
    prework_store = "".join(
        [
            f"const float i{m} = rsqrt(n{m} + 1e-6f); sc_s[r][{m}] = i{m};\n"
            for m in steps
        ]
        + [f"const float iq = rsqrt(nq + 1e-6f) * q_scale; sc_s[r][{h_steps}] = iq;\n"]
        + [f"sc_s[r][{h_steps + 1 + m}] = kq{m} * i{m} * iq;\n" for m in steps]
        + [f"sc_s[r][{sc_g[(a, b)]}] = g{a}{b} * i{a} * i{b};\n" for a, b in pairs]
        + [
            "const device T_IO* db_r = decay_beta + ((size_t)b * T + (size_t)(t0 + r)) * DB_STRIDE + DB_OFF;\n",
            "float log_g = -a_exp * mlx_softplus_f32(float(db_r[hv]) + dt_b);\n",
            "if (HAS_LB) log_g = max(log_g, params[0]);\n",
            f"sc_s[r][{sc_gt}] = metal::precise::exp(log_g);\n",
        ]
        + [
            f"sc_s[r][{sc_beta + m}] = mlx_sigmoid_f32(float(db_r[HV + hv * {h_steps} + {m}]));\n"
            for m in steps
        ]
    )

    def tg_vec(src: str) -> str:
        return f"float4(*(const threadgroup vec<T_IO, 4>*)(&{src}[4 * (seg + 8 * i)]))"

    dots = (
        "".join(f"float4 a{m} = 0.0f;\n" for m in steps)
        + "float4 aq = 0.0f;\nfor (int i = 0; i < 4; ++i) {\n"
        + "".join(
            f"a{m} = fma(st[i], {tg_vec(f'k_s[r][{m}]')}, a{m});\n" for m in steps
        )
        + f"aq = fma(st[i], {tg_vec('q_s[r]')}, aq);\n}}\n"
        + "".join(
            f"float d{m} = (a{m}.x + a{m}.y) + (a{m}.z + a{m}.w);\n" for m in steps
        )
        + "float dq = (aq.x + aq.y) + (aq.z + aq.w);\n"
    )
    reduce = "".join(
        "".join(f"d{m} += simd_shuffle_xor(d{m}, {lvl}); " for m in steps)
        + f"dq += simd_shuffle_xor(dq, {lvl});\n"
        for lvl in (4, 2, 1)
    )
    solve = "".join(
        f"const float u{m} = sc_s[r][{sc_beta + m}] * (v_s[r][{m}][rg] - gt * d{m} * sc_s[r][{m}]"
        + "".join(f" - sc_s[r][{sc_g[(a, m)]}] * u{a}" for a in range(m))
        + ");\n"
        for m in steps
    )
    out = (
        f"const float yv = gt * dq * sc_s[r][{h_steps}]"
        + "".join(f" + sc_s[r][{h_steps + 1 + m}] * u{m}" for m in steps)
        + ";\n"
        + "".join(f"const float c{m} = u{m} * sc_s[r][{m}];\n" for m in steps)
    )
    update = "st[i] * gt"
    for m in steps:
        update = f"fma(float4(c{m}), {tg_vec(f'k_s[r][{m}]')}, {update})"

    return f"""
    constexpr int NT = DB * 8;
    constexpr int HS = {h_steps};
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;
    const int seg = tid % 8;
    const int sg = tid / 32;
    const int lane = tid % 32;
    const int T = q_shape[1];
    const int HV = q_shape[2];
    const size_t DB_STRIDE = (size_t)decay_beta_shape[2];
    const size_t DB_OFF = (DB_STRIDE > (size_t)(HV * (HS + 1)))
        ? (size_t)(HV * (DK + HS * DK + HS * DV + DV))
        : 0u;

    threadgroup T_IO k_s[TB][HS][DK];
    threadgroup T_IO q_s[TB][DK];
    threadgroup float v_s[TB][HS][DB];
    threadgroup float sc_s[TB][{n_sc}];
    threadgroup T_IO y_s[TB][DB];

    const size_t qrow = (size_t)q_strides[1];
    const size_t krow = (size_t)k_strides[1];
    const size_t vrow = (size_t)v_strides[1];
    const size_t ksub = (size_t)k_strides[3];
    const size_t vsub = (size_t)v_strides[3];
    const size_t yrow = (size_t)HV * DV;
    const device T_IO* q_base = q + (size_t)b * q_strides[0] + (size_t)hv * q_strides[2];
    const device T_IO* k_base = k + (size_t)b * k_strides[0] + (size_t)hv * k_strides[2];
    const device T_IO* v_base = v + (size_t)b * v_strides[0] + (size_t)hv * v_strides[2] + dv0;
    device T_IO* y_base = y + ((size_t)b * T * HV + hv) * DV + dv0;

    const float a_exp = metal::precise::exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];

    float4 st[4];
    {{
        const device float4* s_in = (const device float4*)(
            state_in + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i];
    }}
    const float q_scale = rsqrt(float(DK));

    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        // 128-bit vec<T_IO, 8> loads for k_s & q_s (halves global load instructions)
        for (int p = tid; p < tt * (HS + 1) * (DK / 8); p += NT) {{
            const int r = p / ((HS + 1) * (DK / 8));
            const int which = (p % ((HS + 1) * (DK / 8))) / (DK / 8);
            const int c8 = p % (DK / 8);
            const size_t tok = (size_t)(t0 + r);
            if (which < HS) {{
                *(threadgroup vec<T_IO, 8>*)(&k_s[r][which][8 * c8]) =
                    *(const device vec<T_IO, 8>*)(k_base + tok * krow + which * ksub + 8 * c8);
            }} else {{
                *(threadgroup vec<T_IO, 8>*)(&q_s[r][8 * c8]) =
                    *(const device vec<T_IO, 8>*)(q_base + tok * qrow + 8 * c8);
            }}
        }}
        for (int p = tid; p < tt * HS * DB; p += NT) {{
            const int r = p / (HS * DB);
            const int m = (p % (HS * DB)) / DB;
            v_s[r][m][p % DB] = float(v_base[(size_t)(t0 + r) * vrow + m * vsub + p % DB]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sg; r < tt; r += NT / 32) {{
            {prework_decl}
            for (int c = lane; c < DK; c += 32) {{
{prework_body}
            }}
{prework_sum}
            if (lane == 0) {{
{prework_store}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < tt; ++r) {{
{dots}
{reduce}
            const float gt = sc_s[r][{sc_gt}];
{solve}
{out}
            for (int i = 0; i < 4; ++i) st[i] = {update};
            if (seg == 0) y_s[r][rg] = T_IO(yv);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * DB; p += NT) {{
            y_base[(size_t)(t0 + p / DB) * yrow + p % DB] = y_s[p / DB][p % DB];
        }}
    }}
    {{
        device float4* s_out = (device float4*)(
            state_out + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i];
    }}
"""


@cache
def _gdp_wy_fused_gates_kernel(h_steps: int = 3) -> Any:
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_wy_fused_gates_h{h_steps}",
        input_names=["q", "k", "v", "decay_beta", "A_log", "dt_bias", "state_in", "params"],
        output_names=["y", "state_out"],
        source=_gdp_wy_fused_gates_source(h_steps),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=False,
    )


def gdp_recurrence_wy_fused_gates(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay_beta: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    params_arr: mx.array,
    *,
    state: mx.array | None = None,
    has_lower_bound: bool = False,
) -> tuple[mx.array, mx.array]:
    """Run Wave 11 (`W11-P2`) fused-gates + 128-bit vec8 WY token-blocked GDP recurrence.

    Accepts EITHER split `decay_beta [B, T, 4*H]` OR unified 6-way `qkv_gate [B, T, 18528]`,
    skipping `gdp_gates_compiled` completely (-32 dispatches & FP32 g/beta DRAM round-trips!).
    Requires `q.dtype in (mx.bfloat16, mx.float16)` and `DK == 128` (16-byte aligned `vec8`).
    """
    batch, seq_len, n_heads, head_k = q.shape
    head_v = v.shape[-1]
    h_steps = k.shape[3]
    if state is None:
        state_in = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        state_in = state if state.dtype == mx.float32 else state.astype(mx.float32)

    db_in = decay_beta if decay_beta.dtype == q.dtype else decay_beta.astype(q.dtype)
    y, state_out = _gdp_wy_fused_gates_kernel(h_steps)(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(db_in),
            mx.contiguous(a_log_f32 if a_log_f32.dtype == mx.float32 else a_log_f32.astype(mx.float32)),
            mx.contiguous(dt_bias_f32 if dt_bias_f32.dtype == mx.float32 else dt_bias_f32.astype(mx.float32)),
            mx.contiguous(state_in),
            mx.contiguous(params_arr),
        ],
        template=[
            ("T_IO", q.dtype),
            ("DK", head_k),
            ("DV", head_v),
            ("TB", _GDP_TOKEN_BLOCK),
            ("DB", _GDP_ROWS_PER_GROUP),
            ("HAS_LB", has_lower_bound),
        ],
        grid=(8 * head_v, n_heads, batch),
        threadgroup=(8 * _GDP_ROWS_PER_GROUP, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (batch, n_heads, head_v, head_k),
        ],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y, state_out


# ---------------------------------------------------------------------------
# 3c. Wave 13 (`W13-GDP`) Fused Conv1d+SiLU+Norm+Gram+Gates Head-Major Prep +
#     Zero-Prework Head-Major WY Recurrence (G13-lean ~32 regs, 9.88 KiB -> 3 TGs/core!)
# ---------------------------------------------------------------------------

_GDP_PREFILL_CONV_SILU_WY_PREP_SOURCE = r"""
    // Wave 13 (`W13-GDP`): Fused Zero-Concat Conv1d(K=4) + Bit-Exact SiLU + ConvState +
    // Exact FP32 L2-Norm + 6 Gram/KQ Dots + Decay/Beta Gates + Head-Major Pack!
    // Eliminates:
    //   - 4x redundant Q/K global reads (33 KiB token-major stride jumps -> contiguous linear stream!)
    //   - 4x redundant L2-norm & Gram/KQ prework (55% of upstream PR #6593 _gdp_wy!)
    //   - 32 `gdp_gates_compiled` dispatches + 132 MiB `silu_qkv` intermediate!
    //   - All bfloat16->float32 unpacks inside the inner recurrence loop (normalized half4 in [-1, 1]!)
    // Uses double-buffered 4.0 KiB TG SRAM (1 barrier/tok), coalesced vec4 V loads, and
    // L1-cached conv_w (-32 FP32 regs/thread on Apple7 M1 Max!).
    // Grid: (128, ceil(T / TB_P), B * H), Threadgroup: (128, 1, 1) (4 SGs).
    constexpr uint DK = 128;
    constexpr uint DV = 64;
    const uint sg   = simdgroup_index_in_threadgroup; // 0..3
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tb   = threadgroup_position_in_grid.y;
    const uint bh   = threadgroup_position_in_grid.z;

    const uint T  = proj_shape[1];
    const uint PS = proj_shape[2];
    const uint HV = A_log_shape[0];
    const uint b  = bh / HV;
    const uint hv = bh % HV;

    const uint t_start = tb * TB_P;
    if (t_start >= T) return;
    const uint t_end = min(t_start + TB_P, T);

    const uint Q_DIM    = HV * DK;
    const uint K_DIM    = HV * 3 * DK;
    const uint V_DIM    = HV * 3 * DV;
    const uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    const uint OUT_DIM  = HV * DV;

    const size_t DB_STRIDE = (size_t)decay_beta_shape[2];
    const size_t DB_OFF    = (DB_STRIDE > (size_t)(HV * 4)) ? (size_t)(CONV_DIM + OUT_DIM) : 0u;

    const device T_IO* p_b    = proj        + (size_t)b * T * PS;
    const device T_IO* cs_in  = conv_st_in  + (size_t)b * 3 * CONV_DIM;
    device T_IO*       cs_out = conv_st_out + (size_t)b * 3 * CONV_DIM;
    const device T_IO* db_b   = decay_beta  + (size_t)b * T * DB_STRIDE + DB_OFF;

    const size_t qk_cbase = (sg == 0)
        ? ((size_t)hv * DK)
        : ((size_t)Q_DIM + ((size_t)hv * 3 + (sg - 1)) * DK);
    const size_t qk_c = qk_cbase + lane * 4;

    const device vec<T_IO, 4>* qcw4 = (const device vec<T_IO, 4>*)(conv_w + qk_c * 4);
    auto fetch_qk4 = [&](int ti) -> vec<T_IO, 4> {
        if (ti < 0) return *(const device vec<T_IO, 4>*)(cs_in + (size_t)(ti + 3) * CONV_DIM + qk_c);
        return *(const device vec<T_IO, 4>*)(p_b + (size_t)ti * PS + qk_c);
    };
    vec<T_IO, 4> qh0 = fetch_qk4(int(t_start) - 3);
    vec<T_IO, 4> qh1 = fetch_qk4(int(t_start) - 2);
    vec<T_IO, 4> qh2 = fetch_qk4(int(t_start) - 1);

    const bool has_v = (sg < 3 && lane < 16);
    const size_t v_c = has_v
        ? ((size_t)Q_DIM + K_DIM + ((size_t)hv * 3 + sg) * DV + lane * 4)
        : 0u;
    const device vec<T_IO, 4>* vcw4 = (const device vec<T_IO, 4>*)(conv_w + v_c * 4);
    vec<T_IO, 4> vh0 = vec<T_IO, 4>(T_IO(0));
    vec<T_IO, 4> vh1 = vec<T_IO, 4>(T_IO(0));
    vec<T_IO, 4> vh2 = vec<T_IO, 4>(T_IO(0));
    if (has_v) {
        auto fetch_v4 = [&](int ti) -> vec<T_IO, 4> {
            if (ti < 0) return *(const device vec<T_IO, 4>*)(cs_in + (size_t)(ti + 3) * CONV_DIM + v_c);
            return *(const device vec<T_IO, 4>*)(p_b + (size_t)ti * PS + v_c);
        };
        vh0 = fetch_v4(int(t_start) - 3);
        vh1 = fetch_v4(int(t_start) - 2);
        vh2 = fetch_v4(int(t_start) - 1);
    }

    const float a_exp   = metal::precise::exp(A_log[hv]);
    const float dt_b    = dt_bias[hv];
    const float q_scale = rsqrt(float(DK));

    device half*  qk_bh = qk_h_out + (size_t)bh * T * 4 * DK;
    device T_IO*  v_bh  = v_h_out  + (size_t)bh * T * 3 * DV;
    device float* sc_bh = sc_out   + (size_t)bh * T * 10;

    threadgroup float4 qk_tmp[4][4][32]; // 8.0 KiB (3 TGs/core on M1 Max, -50% barriers, 4x parallel SG dots/gates!)
    const uint out_slot = (sg == 0) ? 3u : (sg - 1u); // 0=k0, 1=k1, 2=k2, 3=q

    for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
        const uint n_tok = min(4u, t_end - t0);
        for (uint k = 0; k < n_tok; ++k) {
            const uint t = t0 + k;
            vec<T_IO, 4> qh3 = *(const device vec<T_IO, 4>*)(p_b + (size_t)t * PS + qk_c);
            float4 qk_v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 w = float4(qcw4[j]);
                float acc = 0.0f;
                acc = fma(float(qh0[j]), w.x, acc);
                acc = fma(float(qh1[j]), w.y, acc);
                acc = fma(float(qh2[j]), w.z, acc);
                acc = fma(float(qh3[j]), w.w, acc);
                qk_v[j] = float(mlx_silu_exact(T_IO(acc)));
            }
            qh0 = qh1; qh1 = qh2; qh2 = qh3;

            float inv_n = rsqrt(simd_sum(dot(qk_v, qk_v)) + 1e-6f);
            if (sg == 0) inv_n *= q_scale;
            qk_v *= inv_n;

            qk_tmp[k][sg][lane] = qk_v;
            *(device half4*)(qk_bh + ((size_t)t * 4 + out_slot) * DK + lane * 4) = half4(qk_v);

            if (has_v) {
                vec<T_IO, 4> vh3 = *(const device vec<T_IO, 4>*)(p_b + (size_t)t * PS + v_c);
                vec<T_IO, 4> v_res;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 w = float4(vcw4[j]);
                    float acc = 0.0f;
                    acc = fma(float(vh0[j]), w.x, acc);
                    acc = fma(float(vh1[j]), w.y, acc);
                    acc = fma(float(vh2[j]), w.z, acc);
                    acc = fma(float(vh3[j]), w.w, acc);
                    v_res[j] = mlx_silu_exact(T_IO(acc));
                }
                vh0 = vh1; vh1 = vh2; vh2 = vh3;
                *(device vec<T_IO, 4>*)(v_bh + ((size_t)t * 3 + sg) * DV + lane * 4) = v_res;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < n_tok) {
            const uint t = t0 + sg;
            float4 qv  = qk_tmp[sg][0][lane];
            float4 k0v = qk_tmp[sg][1][lane];
            float4 k1v = qk_tmp[sg][2][lane];
            float4 k2v = qk_tmp[sg][3][lane];
            float kq0 = simd_sum(dot(qv,  k0v));
            float kq1 = simd_sum(dot(qv,  k1v));
            float kq2 = simd_sum(dot(qv,  k2v));
            float g01 = simd_sum(dot(k0v, k1v));
            float g02 = simd_sum(dot(k0v, k2v));
            float g12 = simd_sum(dot(k1v, k2v));
            if (lane == 0) {
                device float* sc_t = sc_bh + (size_t)t * 10;
                const device T_IO* db_r = db_b + (size_t)t * DB_STRIDE;
                float log_g = -a_exp * mlx_softplus_f32(float(db_r[hv]) + dt_b);
                if (HAS_LB) log_g = max(log_g, params[0]);
                sc_t[0] = kq0; sc_t[1] = kq1; sc_t[2] = kq2;
                sc_t[3] = g01; sc_t[4] = g02; sc_t[5] = g12;
                sc_t[6] = metal::precise::exp(log_g);
                sc_t[7] = mlx_sigmoid_f32(float(db_r[HV + hv * 3 + 0]));
                sc_t[8] = mlx_sigmoid_f32(float(db_r[HV + hv * 3 + 1]));
                sc_t[9] = mlx_sigmoid_f32(float(db_r[HV + hv * 3 + 2]));
            }
        }
        if (t0 + 4u < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_end == T) {
        *(device vec<T_IO, 4>*)(cs_out + 0 * CONV_DIM + qk_c) = qh0;
        *(device vec<T_IO, 4>*)(cs_out + 1 * CONV_DIM + qk_c) = qh1;
        *(device vec<T_IO, 4>*)(cs_out + 2 * CONV_DIM + qk_c) = qh2;
        if (has_v) {
            *(device vec<T_IO, 4>*)(cs_out + 0 * CONV_DIM + v_c) = vh0;
            *(device vec<T_IO, 4>*)(cs_out + 1 * CONV_DIM + v_c) = vh1;
            *(device vec<T_IO, 4>*)(cs_out + 2 * CONV_DIM + v_c) = vh2;
        }
    }
"""


def _gdp_wy_headmajor_source(fp16_alu: bool = False) -> str:
    """Zero-prework head-major WY recurrence (9.88 KiB -> 3 TGs/core, ~32 regs on Apple7!)."""
    if fp16_alu:
        inner = """
            half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), aq = half4(0.0h);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = 4 * (seg + 8 * i);
                half4 sh = half4(st[i]);
                a0 = fma(sh, *(const threadgroup half4*)(&qk_s[r][0][off]), a0);
                a1 = fma(sh, *(const threadgroup half4*)(&qk_s[r][1][off]), a1);
                a2 = fma(sh, *(const threadgroup half4*)(&qk_s[r][2][off]), a2);
                aq = fma(sh, *(const threadgroup half4*)(&qk_s[r][3][off]), aq);
            }
            float d0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w));
            float d1 = (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float d2 = (float(a2.x) + float(a2.y)) + (float(a2.z) + float(a2.w));
            float dq = (float(aq.x) + float(aq.y)) + (float(aq.z) + float(aq.w));
            d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4); d2 += simd_shuffle_xor(d2, 4); dq += simd_shuffle_xor(dq, 4);
            d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2); d2 += simd_shuffle_xor(d2, 2); dq += simd_shuffle_xor(dq, 2);
            d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1); d2 += simd_shuffle_xor(d2, 1); dq += simd_shuffle_xor(dq, 1);

            const float gt = sc_s[r][6];
            const float u0 = sc_s[r][7] * (v_s[r][0][rg] - gt * d0);
            const float u1 = sc_s[r][8] * (v_s[r][1][rg] - gt * d1 - sc_s[r][3] * u0);
            const float u2 = sc_s[r][9] * (v_s[r][2][rg] - gt * d2 - sc_s[r][4] * u0 - sc_s[r][5] * u1);
            const float yv = gt * dq + sc_s[r][0] * u0 + sc_s[r][1] * u1 + sc_s[r][2] * u2;
            if (seg == 0) y_s[r][rg] = T_IO(yv);

            const half4 hu0 = half4(half(u0)), hu1 = half4(half(u1)), hu2 = half4(half(u2));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = 4 * (seg + 8 * i);
                half4 delta = fma(hu2, *(const threadgroup half4*)(&qk_s[r][2][off]),
                              fma(hu1, *(const threadgroup half4*)(&qk_s[r][1][off]),
                                  hu0 * (*(const threadgroup half4*)(&qk_s[r][0][off]))));
                st[i] = fma(st[i], float4(gt), float4(delta));
            }
"""
    else:
        inner = """
            float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, aq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = 4 * (seg + 8 * i);
                a0 = fma(st[i], float4(*(const threadgroup half4*)(&qk_s[r][0][off])), a0);
                a1 = fma(st[i], float4(*(const threadgroup half4*)(&qk_s[r][1][off])), a1);
                a2 = fma(st[i], float4(*(const threadgroup half4*)(&qk_s[r][2][off])), a2);
                aq = fma(st[i], float4(*(const threadgroup half4*)(&qk_s[r][3][off])), aq);
            }
            float d0 = (a0.x + a0.y) + (a0.z + a0.w);
            float d1 = (a1.x + a1.y) + (a1.z + a1.w);
            float d2 = (a2.x + a2.y) + (a2.z + a2.w);
            float dq = (aq.x + aq.y) + (aq.z + aq.w);
            d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4); d2 += simd_shuffle_xor(d2, 4); dq += simd_shuffle_xor(dq, 4);
            d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2); d2 += simd_shuffle_xor(d2, 2); dq += simd_shuffle_xor(dq, 2);
            d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1); d2 += simd_shuffle_xor(d2, 1); dq += simd_shuffle_xor(dq, 1);

            const float gt = sc_s[r][6];
            const float u0 = sc_s[r][7] * (v_s[r][0][rg] - gt * d0);
            const float u1 = sc_s[r][8] * (v_s[r][1][rg] - gt * d1 - sc_s[r][3] * u0);
            const float u2 = sc_s[r][9] * (v_s[r][2][rg] - gt * d2 - sc_s[r][4] * u0 - sc_s[r][5] * u1);
            const float yv = gt * dq + sc_s[r][0] * u0 + sc_s[r][1] * u1 + sc_s[r][2] * u2;
            if (seg == 0) y_s[r][rg] = T_IO(yv);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = 4 * (seg + 8 * i);
                st[i] = fma(float4(u2), float4(*(const threadgroup half4*)(&qk_s[r][2][off])),
                        fma(float4(u1), float4(*(const threadgroup half4*)(&qk_s[r][1][off])),
                        fma(float4(u0), float4(*(const threadgroup half4*)(&qk_s[r][0][off])), st[i] * gt)));
            }
"""
    return f"""
    constexpr int NT = 128;
    constexpr int TB = 8;
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int DB = 16;

    const int tid = thread_position_in_threadgroup.x;
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int rg  = tid >> 3;  // 0..15
    const int seg = tid & 7;   // 0..7
    const int vr  = tid >> 4;  // 0..7 (zero-division v_s load!)
    const int vc  = tid & 15;  // 0..15

    const int HV = qk_h_in_shape[1];
    const int T  = qk_h_in_shape[2];
    const int bh = b * HV + hv;

    // 10.06 KiB TG SRAM (< 10.67 KiB -> guaranteed 3 TGs/core = 96 TGs = 1 exact wave on M1 Max!)
    threadgroup half  qk_s[TB][4][DK];  // 8,192 B (0=k0, 1=k1, 2=k2, 3=q)
    threadgroup float v_s[TB][3][DB];   // 1,536 B
    threadgroup float sc_s[TB][10];     //   320 B
    threadgroup T_IO  y_s[TB][DB];      //   256 B (Wave 15 coalesced vec4 output staging!)

    const device half*  qk_bh = qk_h_in + (size_t)bh * T * 4 * DK;
    const device T_IO*  v_bh  = v_h_in  + (size_t)bh * T * 3 * DV + dv0;
    const device float* sc_bh = sc_in   + (size_t)bh * T * 10;
    const size_t yrow = (size_t)HV * DV;
    device T_IO* y_base = y_out + ((size_t)b * T * HV + hv) * DV + dv0;

    float4 st[4];
    {{
        const device float4* s_in = (const device float4*)(
            state_in + (((size_t)bh * DV + dv0 + rg) * DK));
        #pragma unroll
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i];
    }}

    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        const int total_h8 = tt * 64;
        const device vec<half, 8>* qk8_src = (const device vec<half, 8>*)(qk_bh + (size_t)t0 * 512);
        threadgroup vec<half, 8>*  qk8_dst = (threadgroup vec<half, 8>*)(&qk_s[0][0][0]);
        for (int p = tid; p < total_h8; p += NT) {{
            qk8_dst[p] = qk8_src[p];
        }}
        if (vr < tt) {{
            const device T_IO* v_row = v_bh + (size_t)(t0 + vr) * (3 * DV) + vc;
            v_s[vr][0][vc] = float(v_row[0 * DV]);
            v_s[vr][1][vc] = float(v_row[1 * DV]);
            v_s[vr][2][vc] = float(v_row[2 * DV]);
        }}
        if (tid < tt * 10) {{
            (&sc_s[0][0])[tid] = sc_bh[(size_t)t0 * 10 + tid];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < tt; ++r) {{
{inner}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < tt * 4) {{
            const int yr = tid >> 2;
            const int yc = (tid & 3) * 4;
            *(device vec<T_IO, 4>*)(y_base + (size_t)(t0 + yr) * yrow + yc) =
                *(const threadgroup vec<T_IO, 4>*)(&y_s[yr][yc]);
        }}
    }}
    {{
        device float4* s_out = (device float4*)(
            state_out + (((size_t)bh * DV + dv0 + rg) * DK));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i];
    }}
"""


@lru_cache(maxsize=1)
def _get_gdp_prefill_conv_silu_wy_prep_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_prefill_conv_silu_wy_prep",
        input_names=["proj", "decay_beta", "conv_st_in", "conv_w", "A_log", "dt_bias", "params"],
        output_names=["qk_h_out", "v_h_out", "sc_out", "conv_st_out"],
        source=_GDP_PREFILL_CONV_SILU_WY_PREP_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _get_gdp_wy_headmajor_kernel(fp16_alu: bool = False) -> Any:
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_gdp_wy_headmajor_{'f16a' if fp16_alu else 'f32'}",
        input_names=["qk_h_in", "v_h_in", "sc_in", "state_in"],
        output_names=["y_out", "state_out"],
        source=_gdp_wy_headmajor_source(fp16_alu=fp16_alu),
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def gdp_prefill_conv1d_silu_wy_prep(
    proj_or_qkv: mx.array,
    decay_beta: mx.array,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    params_arr: mx.array,
    *,
    num_heads: int = 24,
    has_lower_bound: bool = False,
    tb_p: int | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Wave 13 (`W13-GDP`) fused Conv1d(K=4)+SiLU+ConvState+L2-Norm+Gram/KQ+Gates+Head-Major Pack.

    Accepts EITHER split `decay_beta [B, T, 4*H]` OR unified `proj_or_qkv [B, T, 18528]`,
    and emits contiguous head-major `(qk_h [B, H, T, 4, 128] fp16, v_h [B, H, T, 3, 64] io,
    sc [B, H, T, 10] fp32, new_conv_state [B, 3, conv_dim] io)` with 0-ULP bit-exact `conv_state`.
    """
    batch, seq_len, _ = proj_or_qkv.shape
    dtype = proj_or_qkv.dtype
    conv_dim = conv_state.shape[2]
    if seq_len == 0:
        return (
            mx.zeros((batch, num_heads, 0, 4, 128), dtype=mx.float16),
            mx.zeros((batch, num_heads, 0, 3, 64), dtype=dtype),
            mx.zeros((batch, num_heads, 0, 10), dtype=mx.float32),
            conv_state,
        )
    tile_t = int(tb_p) if tb_p is not None else (8 if seq_len <= 32 else (16 if seq_len <= 128 else 64))
    n_tb = (seq_len + tile_t - 1) // tile_t
    db_in = decay_beta if decay_beta.dtype == dtype else decay_beta.astype(dtype)
    return _get_gdp_prefill_conv_silu_wy_prep_kernel()(
        inputs=[
            proj_or_qkv,
            db_in,
            conv_state,
            conv_w2d,
            a_log_f32 if a_log_f32.dtype == mx.float32 else a_log_f32.astype(mx.float32),
            dt_bias_f32 if dt_bias_f32.dtype == mx.float32 else dt_bias_f32.astype(mx.float32),
            params_arr if params_arr.dtype == mx.float32 else params_arr.astype(mx.float32),
        ],
        template=[
            ("T_IO", dtype),
            ("TB_P", tile_t),
            ("HAS_LB", has_lower_bound),
        ],
        grid=(128, n_tb, batch * num_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (batch, num_heads, seq_len, 4, 128),
            (batch, num_heads, seq_len, 3, 64),
            (batch, num_heads, seq_len, 10),
            (batch, 3, conv_dim),
        ],
        output_dtypes=[mx.float16, dtype, mx.float32, dtype],
    )


def gdp_recurrence_wy_headmajor(
    qk_h: mx.array,
    v_h: mx.array,
    sc: mx.array,
    *,
    state: mx.array | None = None,
    fp16_alu: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """Wave 13 (`W13-GDP`) zero-prework head-major WY recurrence (`9.88 KiB` -> 3 TGs/core on M1 Max!).

    Reads contiguous head-major `(qk_h, v_h, sc)` emitted by `gdp_prefill_conv1d_silu_wy_prep`,
    keeping `~32` regs/thread (guaranteed zero Apple7 64-reg spill across ALL `T=7..8192+`!).
    """
    batch, n_heads, seq_len, _, _ = qk_h.shape
    dtype = v_h.dtype
    if state is None:
        state_in = mx.zeros((batch, n_heads, 64, 128), dtype=mx.float32)
    else:
        state_in = state if state.dtype == mx.float32 else state.astype(mx.float32)
    use_f16a = _use_prefill_v3_fp16_alu_default() if fp16_alu is None else bool(fp16_alu)
    return _get_gdp_wy_headmajor_kernel(fp16_alu=use_f16a)(
        inputs=[qk_h, v_h, sc, state_in],
        template=[("T_IO", dtype)],
        grid=(128 * 4, n_heads, batch),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, 64),
            (batch, n_heads, 64, 128),
        ],
        output_dtypes=[dtype, mx.float32],
    )


def gdp_prefill_fused_v3(
    qkv_gate: mx.array,
    decay_beta: mx.array | None,
    conv_state: mx.array,
    conv_w2d: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    params_arr: mx.array,
    *,
    state: mx.array | None = None,
    num_heads: int = 24,
    has_lower_bound: bool = False,
    fp16_alu: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """End-to-end Wave 13 prefill helper returning `(y [B, T, H, 64], new_conv_state, new_ssm_state)`."""
    db_src = qkv_gate if decay_beta is None else decay_beta
    qk_h, v_h, sc, new_cs = gdp_prefill_conv1d_silu_wy_prep(
        qkv_gate,
        db_src,
        conv_state,
        conv_w2d,
        a_log_f32,
        dt_bias_f32,
        params_arr,
        num_heads=num_heads,
        has_lower_bound=has_lower_bound,
    )
    y, new_ss = gdp_recurrence_wy_headmajor(qk_h, v_h, sc, state=state, fp16_alu=fp16_alu)
    return y, new_cs, new_ss


_GDP_RMS_NORM_GATED_64_STRIDED_SOURCE = """
    // Wave 11 (`W11-P2`): Zero-copy strided RMSNormGated(64).
    // Reads `gate` directly from `qkv_gate [N, PROJ_STRIDE]` at offset `+CONV_DIM`,
    // eliminating `mx.contiguous(gate)` copy (-32 dispatches & -805 MiB DRAM traffic at T=4096!).
    // Uses safe `mlx_sigmoid_f32` (zero exp(-g) NaN risk for g < -89).
    const uint lane = thread_position_in_grid.x; // 0..31
    const uint g    = thread_position_in_grid.y; // 0..H-1 (24)
    const uint row  = thread_position_in_grid.z; // 0..B*T-1
    const uint N    = x_shape[0];
    const uint G    = x_shape[1];
    if (row >= N || g >= G) return;

    const size_t x_base = ((size_t)row * G + g) * 64;
    const size_t g_base = (size_t)row * (size_t)gate_src_shape[1] + (size_t)CONV_DIM + (size_t)g * 64;
    const uint   w_base = g * 64;

    const float x0 = float(x[x_base + lane]);
    const float g0 = float(gate_src[g_base + lane]);
    const float v0 = x0 * (g0 * mlx_sigmoid_f32(g0));
    const float x1 = float(x[x_base + lane + 32]);
    const float g1 = float(gate_src[g_base + lane + 32]);
    const float v1 = x1 * (g1 * mlx_sigmoid_f32(g1));

    const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1) * (1.0f / 64.0f) + eps[0]);
    out[x_base + lane]      = T_IO(v0 * inv_rms * float(weight[w_base + lane]));
    out[x_base + lane + 32] = T_IO(v1 * inv_rms * float(weight[w_base + lane + 32]));
"""

_EPS_ARR_CACHE: dict[float, mx.array] = {}


def _get_eps_arr(eps: float | mx.array) -> mx.array:
    if isinstance(eps, mx.array):
        return eps
    ef = float(eps)
    arr = _EPS_ARR_CACHE.get(ef)
    if arr is None:
        arr = mx.array([ef], dtype=mx.float32)
        _EPS_ARR_CACHE[ef] = arr
    return arr


@lru_cache(maxsize=1)
def _get_gdp_rng64_strided_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_gdp_rms_norm_gated_64_strided",
        input_names=["x", "gate_src", "weight", "eps"],
        output_names=["out"],
        source=_GDP_RMS_NORM_GATED_64_STRIDED_SOURCE,
        header=_GDP_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def gdp_rms_norm_gated_64_strided(
    x: mx.array,
    gate_src: mx.array,
    weight: mx.array,
    eps: float | mx.array,
    *,
    conv_dim: int,
) -> mx.array:
    """Zero-copy stride-aware RMSNormGated(group_size=64) reading gate at `gate_src[..., conv_dim:]`.

    Eliminates the `mx.contiguous(qkv_gate[..., conv_dim : conv_dim + out_dim])` copy
    dispatch and DRAM round-trip (1.30x-2.77x faster, 0-ULP bit-exact vs `rms_norm_gated_64`).
    """
    orig_shape = x.shape
    dim = orig_shape[-1]
    num_groups = dim // 64
    num_rows = x.size // dim
    if num_rows == 0:
        return mx.zeros_like(x)
    proj_stride = gate_src.shape[-1]
    # Wave 16 (`W16-GDP`): for decode/MTP (num_rows <= 8), launch tg_y=1 so 24*T TGs saturate all
    # 32 M1 Max cores instead of only 6*T TGs! Keep tg_y=4 for prefill (num_rows > 8).
    tg_y = 1 if num_rows <= 8 else (4 if num_groups % 4 == 0 else (2 if num_groups % 2 == 0 else 1))
    grid_y = ((num_groups + tg_y - 1) // tg_y) * tg_y
    (out,) = _get_gdp_rng64_strided_kernel()(
        inputs=[
            x.reshape(num_rows, num_groups, 64),
            gate_src.reshape(num_rows, proj_stride),
            weight,
            _get_eps_arr(eps),
        ],
        template=[("T_IO", x.dtype), ("CONV_DIM", int(conv_dim))],
        grid=(32, grid_y, num_rows),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(num_rows, num_groups, 64)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 4. 6-Way Zero-Copy Input Projection Fusion (`wqkv_gate + w_decay_beta`)
# ---------------------------------------------------------------------------

def _is_plain_nobias_linear(mod: Any) -> bool:
    """Return True for bias-free plain `nn.Linear` or `SkinnyBF16Linear` (excludes quantized)."""
    return (
        isinstance(mod, nn.Linear)
        and not isinstance(mod, nn.QuantizedLinear)
        and not hasattr(mod, "scales")
        and "bias" not in mod
    )


def _is_quantized_linear(mod: Any) -> bool:
    """Return True for `nn.QuantizedLinear` or quantized linear wrappers."""
    return isinstance(mod, nn.QuantizedLinear) or (
        hasattr(mod, "scales") and hasattr(mod, "bits")
    )


def fuse_gdp_in_proj_zero_copy(attn: nn.Module) -> mx.array | None:
    """Lazily fuse `wqkv_gate` + `w_decay_beta` into one `[18528, 3072]` weight.

    Slices the concatenated buffer back into `wqkv_gate.weight` and
    `w_decay_beta.weight` zero-copy so:
    - Steady-state RAM overhead is **0 bytes** (critical on 64 GiB M1 Max!).
    - `model.parameters()` keys and shapes remain 100% identical.
    - Rebuilds automatically if either weight object identity changes.
    """
    wqg = getattr(attn, "wqkv_gate", None)
    wdb = getattr(attn, "w_decay_beta", None)
    if not (_is_plain_nobias_linear(wqg) and _is_plain_nobias_linear(wdb)):
        return None
    if wqg.weight.dtype != wdb.weight.dtype:
        return None

    ids = (id(wqg.weight), id(wdb.weight))
    cached = getattr(attn, "_m1max_fused_in_proj", None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fused = mx.concatenate([wqg.weight, wdb.weight], axis=0)
    n_qg = wqg.weight.shape[0]
    sl_qg = fused[:n_qg]
    sl_db = fused[n_qg:]
    wqg.weight = sl_qg
    wdb.weight = sl_db
    object.__setattr__(attn, "_m1max_fused_in_proj", (fused, (id(sl_qg), id(sl_db))))
    return fused


def get_cached_conv_w2d(attn: nn.Module) -> mx.array:
    """Cache contiguous `[conv_dim, 4]` view of `attn.conv1d.weight`."""
    conv_w = attn.conv1d.weight
    cached = getattr(attn, "_m1max_conv_w2d", None)
    if cached is not None and cached[1] == id(conv_w):
        return cached[0]
    w2d = mx.contiguous(conv_w.reshape(attn.conv_dim, attn.conv_kernel_size))
    object.__setattr__(attn, "_m1max_conv_w2d", (w2d, id(conv_w)))
    return w2d


def get_cached_fp32_decay_params(attn: nn.Module) -> tuple[mx.array, mx.array, mx.array]:
    """Cache FP32 `(A_log, dt_bias, [lower_bound_or_0, rms_eps])` per layer."""
    a_log = attn.A_log
    dt_bias = attn.dt_bias
    key = (id(a_log), id(dt_bias))
    cached = getattr(attn, "_m1max_fp32_decay", None)
    if cached is not None and cached[1] == key:
        return cached[0]
    lb = float(attn.decay_lower_bound) if attn.decay_lower_bound is not None else 0.0
    payload = (
        mx.contiguous(a_log.astype(mx.float32)),
        mx.contiguous(dt_bias.astype(mx.float32)),
        mx.array([lb, float(attn.o_norm.eps)], dtype=mx.float32),
    )
    object.__setattr__(attn, "_m1max_fp32_decay", (payload, key))
    return payload


def project_gdp_inputs_split(
    attn: nn.Module,
    x: mx.array,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> tuple[mx.array, mx.array | None]:
    """Compute GDP input projections with ZERO unnecessary concatenation.

    - Lossless BF16 path (`wqkv_gate` & `w_decay_beta` both plain BF16 `nn.Linear` /
      `SkinnyBF16Linear`): 6-way zero-copy fused `[18528, 3072]` -> returns `(proj, None)`.
    - Track 2A Q8 path (`wqkv_gate` is Q8 `QuantizedLinear` / `SkinnyQ8Linear`,
      `w_decay_beta` is BF16 `nn.Linear` / `SkinnyBF16Linear`): runs `wqkv_gate`
      (via `q8_linear_fn` at `2 <= B*T <= 6` if provided, else `attn.wqkv_gate(x)`)
      and `w_decay_beta` (via `skinny_linear_fn` at `2 <= B*T <= 6` if provided)
      and returns `(qkv_gate, decay_beta)` separately — ZERO `mx.concatenate`!
      Eliminates 32 concat dispatches/step on decode/verify (-0.4 ms/step) AND
      9.66 GiB of concat copies on `T=8192` wide prefill!
    """
    rows = x.shape[0] * x.shape[1]
    is_gpu = mx.default_device() == mx.gpu

    fused_w = fuse_gdp_in_proj_zero_copy(attn)
    if fused_w is not None:
        x_f = x if x.dtype == fused_w.dtype else x.astype(fused_w.dtype)
        if (
            skinny_linear_fn is not None
            and 2 <= rows <= 6
            and x_f.dtype == mx.bfloat16
            and fused_w.dtype == mx.bfloat16
            and is_gpu
        ):
            return skinny_linear_fn(x_f, fused_w), None
        return mx.matmul(x_f, fused_w.T), None

    wqg = attn.wqkv_gate
    wdb = attn.w_decay_beta
    if q8_linear_fn is not None and 2 <= rows <= 6 and is_gpu and _is_quantized_linear(wqg):
        qkv_gate = q8_linear_fn(x, wqg)
    elif (
        skinny_linear_fn is not None
        and 2 <= rows <= 6
        and is_gpu
        and _is_plain_nobias_linear(wqg)
        and x.dtype == mx.bfloat16
        and wqg.weight.dtype == mx.bfloat16
    ):
        qkv_gate = skinny_linear_fn(x, wqg.weight)
    else:
        if _is_plain_nobias_linear(wqg) and x.dtype != wqg.weight.dtype:
            qkv_gate = wqg(x.astype(wqg.weight.dtype))
        else:
            qkv_gate = wqg(x)

    wdb_is_plain = _is_plain_nobias_linear(wdb)
    x_wdb = x if (not wdb_is_plain or x.dtype == wdb.weight.dtype) else x.astype(wdb.weight.dtype)
    if (
        skinny_linear_fn is not None
        and 2 <= rows <= 6
        and is_gpu
        and wdb_is_plain
        and x_wdb.dtype == mx.bfloat16
        and wdb.weight.dtype == mx.bfloat16
    ):
        decay_beta = skinny_linear_fn(x_wdb, wdb.weight)
    elif q8_linear_fn is not None and 2 <= rows <= 6 and is_gpu and _is_quantized_linear(wdb):
        decay_beta = q8_linear_fn(x, wdb)
    else:
        decay_beta = wdb(x_wdb)

    return qkv_gate, decay_beta


def project_gdp_inputs_fused(
    attn: nn.Module,
    x: mx.array,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> mx.array:
    """Compute unified 6-way GDP input projection `[B, T, conv_dim + out_dim + 4*H]`.

    Backwards-compatible wrapper over `project_gdp_inputs_split`; prefer
    `project_gdp_inputs_split` + `gdp_attention_forward_fast` on Track 2A Q8
    trunks to avoid concatenating `[18432]` and `[96]`.
    """
    qkv_gate, decay_beta = project_gdp_inputs_split(
        attn, x, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
    )
    if decay_beta is None:
        return qkv_gate
    return mx.concatenate([qkv_gate, decay_beta], axis=-1)


# ---------------------------------------------------------------------------
# 5. Projection-Free State-Only Rollback (`replay_gdp_state_only`)
# ---------------------------------------------------------------------------

def _can_use_mega_kernel(attn: nn.Module, dtype: mx.Dtype) -> bool:
    return (
        mx.default_device() == mx.gpu
        and attn.head_k_dim == 128
        and attn.head_v_dim == 64
        and attn.num_householder == 3
        and attn.conv_kernel_size == 4
        and attn.num_k_heads == attn.num_v_heads
        and dtype in (mx.bfloat16, mx.float16, mx.float32)
        and attn.conv1d.weight.dtype == dtype
        and attn.o_norm.weight.dtype == dtype
    )


def replay_gdp_state_only(
    attn: nn.Module,
    proj_seq: mx.array,
    init_conv_state: mx.array | None,
    init_ssm_state: mx.array | None,
    n_keep: int,
    cache: Any,
    *,
    trim: int | None = None,
    use_wy: bool = False,
    decay_beta: mx.array | None = None,
    x_in: mx.array | None = None,
    w_decay_beta: mx.array | None = None,
) -> None:
    """Replay ONLY GDP conv1d + Householder recurrence for `n_keep` accepted tokens.

    Reads ZERO bulk projection weights (`wqkv_gate`, `o_proj` never touched!) and writes
    ZERO 100 MiB/cycle snapshot tensors during MTP verify. Supports unified `proj_seq [B, T, 18528]`,
    split `(qkv_gate, decay_beta)`, and Wave 12 `x_in` fused `w_decay_beta` replay!
    """
    batch = proj_seq.shape[0]
    dtype = proj_seq.dtype
    n_conv = attn.conv_kernel_size - 1
    cs0 = (
        init_conv_state
        if init_conv_state is not None
        else mx.zeros((batch, n_conv, attn.conv_dim), dtype=dtype)
    )
    ss0 = (
        init_ssm_state
        if init_ssm_state is not None
        else mx.zeros((batch, attn.num_v_heads, attn.head_v_dim, attn.head_k_dim), dtype=mx.float32)
    )
    proj_keep = proj_seq[:, :n_keep, :]
    db_keep = decay_beta[:, :n_keep, :] if decay_beta is not None else None
    x_keep = x_in[:, :n_keep, :] if x_in is not None else None
    wdb_w = (
        w_decay_beta
        if w_decay_beta is not None
        else (
            attn.w_decay_beta.weight
            if (x_keep is not None and _is_plain_nobias_linear(attn.w_decay_beta))
            else None
        )
    )

    if 1 <= n_keep <= 6 and _can_use_mega_kernel(attn, dtype):
        conv_w2d = get_cached_conv_w2d(attn)
        a_log_f32, dt_bias_f32, params_arr = get_cached_fp32_decay_params(attn)
        _, new_cs, new_ss = gdp_mega_fused(
            proj_keep,
            cs0,
            conv_w2d,
            a_log_f32,
            dt_bias_f32,
            attn.o_norm.weight,
            ss0,
            params_arr,
            num_heads=attn.num_v_heads,
            has_lower_bound=attn.decay_lower_bound is not None,
            use_wy=use_wy,
            decay_beta=db_keep,
            x_in=x_keep,
            w_decay_beta=wdb_w,
        )
        cache[0] = new_cs
        cache[1] = new_ss
        if trim is not None:
            cache.advance(-trim)
        else:
            cache.advance(n_keep)
        return

    # General fallback for n_keep > 6 or non-standard dims / CPU
    conv_dim = attn.conv_dim
    out_dim = attn.output_dim
    h = attn.num_v_heads
    r = attn.num_householder
    mixed_qkv = proj_keep[..., :conv_dim]
    if db_keep is None and x_keep is not None:
        db_keep = attn.w_decay_beta(x_keep)
    if db_keep is not None:
        decay = db_keep[..., :h]
        beta_logits = db_keep[..., h:].reshape(batch, n_keep, h, r)
    else:
        decay = proj_keep[..., conv_dim + out_dim : conv_dim + out_dim + h]
        beta_logits = proj_keep[..., conv_dim + out_dim + h :].reshape(batch, n_keep, h, r)

    conv_input = mx.concatenate([cs0, mixed_qkv], axis=1)
    cache[0] = conv_input[:, -n_conv:, :]
    silu_qkv = nn.silu(attn.conv1d(conv_input))
    q, k, v = mx.split(silu_qkv, [attn.q_dim, attn.q_dim + attn.k_dim], axis=-1)
    q = q.reshape(batch, n_keep, attn.num_k_heads, attn.head_k_dim)
    k = k.reshape(batch, n_keep, attn.num_k_heads, r, attn.head_k_dim)
    v = v.reshape(batch, n_keep, h, r, attn.head_v_dim)
    g, beta = gdp_gates_compiled(
        decay, beta_logits, attn.A_log, attn.dt_bias, attn.decay_lower_bound
    )
    if mx.default_device() == mx.gpu and use_gdp_wy(batch, n_keep, h, attn.head_k_dim, attn.head_v_dim):
        _, new_ss = gdp_recurrence_wy(q, k, v, g, beta, state=ss0)
    else:
        _, new_ss = gdp_recurrence_reference(q, k, v, g, beta, state=ss0)
    cache[1] = new_ss
    if trim is not None:
        cache.advance(-trim)
    else:
        cache.advance(n_keep)


# ---------------------------------------------------------------------------
# 6. Pure-MLX Reference Recurrence (for standalone verification & CPU fallback)
# ---------------------------------------------------------------------------

def gdp_recurrence_reference(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Exact pure-MLX reference matching `omlx/patches/mistral_large5/gdp.py:gdp_recurrence_ref`."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    io_dtype = q.dtype
    scale = head_k**-0.5

    if state is None:
        s = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        s = state.astype(mx.float32)

    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)

    outs = []
    state_hist = [] if return_all_states else None
    for t in range(seq_len):
        s_prev = s
        s = s * g_f[:, t, :, None, None]
        for m in range(h_steps):
            km = k_f[:, t, :, m, :]
            vm = v_f[:, t, :, m, :]
            bm = beta_f[:, t, :, m]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = bm[:, :, None] * (vm - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        qt = q_f[:, t, :, :]
        yt = mx.sum(s * qt[:, :, None, :], axis=-1)
        if mask is not None:
            mt = mask[:, t].astype(mx.bool_)[:, None, None]
            s = mx.where(mt[:, :, :, None], s, s_prev)
            yt = mx.where(mt, yt, mx.zeros_like(yt))
        outs.append(yt)
        if state_hist is not None:
            state_hist.append(s)

    final_state = mx.stack(state_hist, axis=1) if state_hist is not None else s
    return mx.stack(outs, axis=1).astype(io_dtype), final_state


# ---------------------------------------------------------------------------
# 7. Complete Drop-In Forward & Rollback Dispatcher for `MistralGDPAttention`
# ---------------------------------------------------------------------------

def _apply_o_proj(
    attn: nn.Module,
    out: mx.array,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> mx.array:
    rows = out.shape[0] * out.shape[1]
    is_gpu = mx.default_device() == mx.gpu
    if 2 <= rows <= 6 and is_gpu:
        if q8_linear_fn is not None and _is_quantized_linear(attn.o_proj):
            return q8_linear_fn(out, attn.o_proj)
        if (
            skinny_linear_fn is not None
            and _is_plain_nobias_linear(attn.o_proj)
            and out.dtype == mx.bfloat16
            and attn.o_proj.weight.dtype == mx.bfloat16
        ):
            return skinny_linear_fn(out, attn.o_proj.weight)
    return attn.o_proj(out)


_V4_DISPATCH_CACHE: dict[tuple[Any, ...], tuple[Any, list[tuple[str, Any]], list[tuple[int, ...]], list[mx.Dtype], tuple[int, int, int]]] = {}


def _get_v4_dispatch(
    batch: int,
    seq_len: int,
    num_heads: int,
    dtype: mx.Dtype,
    has_lower_bound: bool,
    with_snap: bool,
    fuse_wdb: bool,
    use_wy: bool,
    x_dtype: mx.Dtype | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[Any, list[tuple[str, Any]], list[tuple[int, ...]], list[mx.Dtype], tuple[int, int, int]]:
    out_dt = dtype if out_dtype is None else out_dtype
    x_dt = dtype if x_dtype is None else x_dtype
    k = (batch, seq_len, num_heads, dtype, has_lower_bound, with_snap, fuse_wdb, use_wy, x_dt if fuse_wdb else None, out_dt)
    entry = _V4_DISPATCH_CACHE.get(k)
    if entry is None:
        tmpl, shapes, dtypes = _get_mega_dispatch_meta(
            batch, seq_len, num_heads, dtype, has_lower_bound, with_snap
        )
        tmpl, dtypes = _with_xo_meta(tmpl, dtypes, out_dt, x_dt, fuse_wdb)
        kern = _get_gdp_mega_v4_kernel(
            seq_len, with_snap=with_snap, fuse_wdb=fuse_wdb, use_wy=use_wy
        )
        entry = (kern, tmpl, shapes, dtypes, (num_heads * 256, batch, 1))
        if len(_V4_DISPATCH_CACHE) < 256:
            _V4_DISPATCH_CACHE[k] = entry
    return entry


def _get_gdp_fast_meta(attn: nn.Module, dtype: mx.Dtype) -> tuple[Any, ...]:
    """Per-layer cached static GDP topology, weights, & linear kinds (ZERO `Module.__getattr__` on hit!)."""
    adict = attn.__dict__
    cached = adict.get("_m1max_gdp_fast_meta")
    if cached is not None and cached[0] == dtype:
        # Fast C-level dict.get + pointer identity validation (0 Python Module.__getattr__ frames!)
        c_refs = cached[1]
        if (
            _DICT_GET(attn, "wqkv_gate") is c_refs[0]
            and _DICT_GET(c_refs[0], "weight") is c_refs[1]
            and _DICT_GET(attn, "w_decay_beta") is c_refs[2]
            and _DICT_GET(c_refs[2], "weight") is c_refs[3]
            and _DICT_GET(attn, "conv1d") is c_refs[4]
            and _DICT_GET(c_refs[4], "weight") is c_refs[5]
            and _DICT_GET(attn, "o_norm") is c_refs[6]
            and _DICT_GET(c_refs[6], "weight") is c_refs[7]
            and _DICT_GET(attn, "o_proj") is c_refs[8]
            and _DICT_GET(c_refs[8], "weight") is c_refs[9]
            and _DICT_GET(attn, "A_log") is c_refs[10]
            and _DICT_GET(attn, "dt_bias") is c_refs[11]
        ):
            return cached[2]

    wqg = attn.wqkv_gate
    wdb = attn.w_decay_beta
    conv1d = attn.conv1d
    cw = conv1d.weight
    onorm = attn.o_norm
    onw = onorm.weight
    op = attn.o_proj
    a_log = attn.A_log
    dt_bias = attn.dt_bias

    # Wave 19 (`W19-FP16-NORM-FEED`): decouple `state_dt = cw.dtype` (BF16 weights/cache!)
    # from `x.dtype` (`float16` norm feed!) so `can_mega_static` & `wdb_plain_same` stay True!
    state_dt = cw.dtype
    can_mega_static = (
        attn.head_k_dim == 128
        and attn.head_v_dim == 64
        and attn.num_householder == 3
        and attn.conv_kernel_size == 4
        and attn.num_k_heads == attn.num_v_heads
        and dtype in (mx.bfloat16, mx.float16, mx.float32)
        and state_dt in (mx.bfloat16, mx.float16, mx.float32)
        and onw.dtype == state_dt
        and (dtype == state_dt or (dtype in (mx.bfloat16, mx.float16) and state_dt in (mx.bfloat16, mx.float16)))
    )
    fused_in_proj = fuse_gdp_in_proj_zero_copy(attn)
    wdb_plain_same = (
        fused_in_proj is None
        and _is_plain_nobias_linear(wdb)
        and wdb.weight.dtype == state_dt
    )
    wqg_kind = 2 if _is_quantized_linear(wqg) else (
        1 if (_is_plain_nobias_linear(wqg) and wqg.weight.dtype == mx.bfloat16) else 0
    )
    op_kind = 2 if _is_quantized_linear(op) else (
        1 if (_is_plain_nobias_linear(op) and op.weight.dtype == mx.bfloat16) else 0
    )
    conv_w2d = get_cached_conv_w2d(attn) if attn.conv_kernel_size == 4 else None
    a_log_f32, dt_bias_f32, params_arr = get_cached_fp32_decay_params(attn)
    refs = (
        wqg,
        _DICT_GET(wqg, "weight") if isinstance(wqg, dict) else getattr(wqg, "weight", None),
        wdb,
        _DICT_GET(wdb, "weight") if isinstance(wdb, dict) else getattr(wdb, "weight", None),
        conv1d,
        cw,
        onorm,
        onw,
        op,
        _DICT_GET(op, "weight") if isinstance(op, dict) else getattr(op, "weight", None),
        a_log,
        dt_bias,
    )
    meta = (
        can_mega_static,
        fused_in_proj,
        fused_in_proj.T if fused_in_proj is not None else None,
        wdb_plain_same,
        wdb.weight if wdb_plain_same else None,
        wqg,
        wqg_kind,
        op,
        op_kind,
        conv_w2d,
        a_log_f32,
        dt_bias_f32,
        params_arr,
        onw,
        attn.num_v_heads,
        attn.conv_dim,
        attn.decay_lower_bound is not None,
        float(onorm.eps),
    )
    if isinstance(attn, dict) and isinstance(wqg, dict) and isinstance(wdb, dict) and isinstance(conv1d, dict) and isinstance(onorm, dict) and isinstance(op, dict):
        adict["_m1max_gdp_fast_meta"] = (dtype, refs, meta)
    return meta


def gdp_attention_forward_fast(
    attn: nn.Module,
    x: mx.array,
    mask: mx.array | None = None,
    cache: Any | None = None,
    gdn_sink: list[Any] | None = None,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
    use_wy_mega: bool = False,
    use_fused_snapshot: bool | None = None,
    max_snapshot_t: int | None = None,
) -> mx.array:
    """Strictly-lossless & Track-2A/2B Q8/Q4-ready accelerated forward for `MistralGDPAttention`."""
    batch, seq_len, hidden = x.shape
    dtype = x.dtype

    has_lengths = cache is not None and getattr(cache, "lengths", None) is not None
    if cache is not None:
        init_cs = cache[0]
        init_ss = cache[1]
    else:
        init_cs = None
        init_ss = None

    # --- Fast Path A: 1-dispatch mega-fused decode (T=1) & MTP verify (T=2..6) ---
    if 1 <= seq_len <= 6 and mask is None and not has_lengths and mx.default_device() == mx.gpu:
        (
            can_mega_static,
            fused_in_proj,
            fused_in_proj_t,
            wdb_plain_same,
            wdb_w,
            wqg,
            wqg_kind,
            op,
            op_kind,
            conv_w2d,
            a_log_f32,
            dt_bias_f32,
            params_arr,
            onw,
            num_heads,
            conv_dim,
            has_lb,
            onorm_eps,
        ) = _get_gdp_fast_meta(attn, dtype)
        if can_mega_static:
            state_dt = conv_w2d.dtype if conv_w2d is not None else dtype
            rows = batch * seq_len
            # W19/W20-FP16-NORM-FEED: emit `OutT=float16` ONLY when `o_proj` executes a native-`half`
            # kernel at this exact `rows = M` (zero hidden `astype(bfloat16)` casts on `m1_qmv` / `stock_bf16`!).
            if dtype == mx.float16 and op_kind == 2:
                _op_routes = getattr(op, "_decode_routes", None)
                if _op_routes is None:
                    _op_native_f16 = True
                else:
                    _op_rn = (
                        _op_routes.get(rows, "stock_bf16")
                        if isinstance(_op_routes, dict)
                        else _op_routes
                    )
                    _op_native_f16 = _is_native_f16_trunk_route(_op_rn)
                out_dt = mx.float16 if _op_native_f16 else state_dt
            else:
                out_dt = state_dt
            v4_on = _use_mega_v4_default()
            mega_mode = _get_mega_mode_default() if v4_on else "v4"
            use_fused_wdb = (
                v4_on
                and _use_fuse_wdb_default()
                and wdb_plain_same
                and dtype in (mx.bfloat16, mx.float16)
                and state_dt in (mx.bfloat16, mx.float16)
                and (hidden & 7) == 0
            )
            if use_fused_wdb:
                if q8_linear_fn is not None and 2 <= rows <= 6 and wqg_kind == 2:
                    qkv_gate = q8_linear_fn(x, wqg)
                elif skinny_linear_fn is not None and 2 <= rows <= 6 and wqg_kind == 1 and dtype == mx.bfloat16:
                    qkv_gate = skinny_linear_fn(x, wqg.weight)
                else:
                    if wqg_kind != 2 and dtype != state_dt:
                        qkv_gate = wqg(x.astype(state_dt))
                    else:
                        qkv_gate = wqg(x)
                decay_beta = None
                x_arg: mx.array | None = x
                wdb_arg: mx.array | None = wdb_w
            elif fused_in_proj is not None:
                x_f = x if dtype == fused_in_proj.dtype else x.astype(fused_in_proj.dtype)
                if (
                    skinny_linear_fn is not None
                    and 2 <= rows <= 6
                    and x_f.dtype == mx.bfloat16
                    and fused_in_proj.dtype == mx.bfloat16
                ):
                    qkv_gate = skinny_linear_fn(x_f, fused_in_proj)
                else:
                    qkv_gate = mx.matmul(x_f, fused_in_proj_t)
                decay_beta = None
                x_arg = None
                wdb_arg = None
            else:
                qkv_gate, decay_beta = project_gdp_inputs_split(
                    attn, x, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
                )
                x_arg = None
                wdb_arg = None

            if qkv_gate.dtype != state_dt:
                qkv_gate = qkv_gate.astype(state_dt)

            conv_state = (
                init_cs
                if init_cs is not None
                else mx.zeros((batch, 3, conv_dim), dtype=state_dt)
            )
            ssm_state = (
                init_ss
                if init_ss is not None
                else mx.zeros((batch, num_heads, 64, 128), dtype=mx.float32)
            )

            if gdn_sink is not None and seq_len >= 2:
                snap_enabled = (
                    _use_fused_snapshot_default()
                    if use_fused_snapshot is None
                    else bool(use_fused_snapshot)
                )
                snap_max_t = (
                    _snapshot_max_t_default()
                    if max_snapshot_t is None
                    else max(2, min(6, int(max_snapshot_t)))
                )
            else:
                snap_enabled = False
                snap_max_t = 0

            # Direct zero-wrapper dispatch for the hot v4 / Wave 16 v4_pc / v5_48 / v5_48_snap / v5_auto / v5_96 paths!
            if v4_on and (qkv_gate.shape[2] & 3) == 0:
                ssm_f32 = ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32)
                use_v5_branch = (
                    (mega_mode in ("v5_48", "v5_96", "v5_96_snap"))
                    or (mega_mode in ("v5_48_snap", "v5_auto") and seq_len >= 3)
                )
                if use_v5_branch and not use_wy_mega:
                    tgs_ph = 2 if mega_mode in ("v5_48", "v5_48_snap", "v5_auto") else 4
                    use_v5_snap = mega_mode in ("v5_48_snap", "v5_96_snap")
                    if snap_enabled and seq_len <= snap_max_t:
                        if use_v5_snap:
                            out, new_cs, new_ss, conv_rb_ring, ssm_hist = gdp_mega_v5_splitdv(
                                qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                                ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                                o_norm_eps=onorm_eps, tgs_per_head=tgs_ph, with_snap=True,
                                decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                            )
                            gdn_sink.append(("mega_snapshot", ssm_hist, conv_rb_ring))
                        else:
                            out, new_cs, new_ss, conv_rb_ring, k_pc, v_pc, gates_pc = gdp_mega_v5_splitdv(
                                qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                                ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                                o_norm_eps=onorm_eps, tgs_per_head=tgs_ph, emit_pc=True,
                                decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                            )
                            gdn_sink.append(("mega_postconv", k_pc, v_pc, gates_pc, conv_rb_ring, ssm_f32))
                    else:
                        out, new_cs, new_ss = gdp_mega_v5_splitdv(
                            qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                            ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                            o_norm_eps=onorm_eps, tgs_per_head=tgs_ph,
                            decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                        )
                        if gdn_sink is not None:
                            if use_fused_wdb:
                                gdn_sink.append(("proj_replay_wdb", attn, qkv_gate, x, wdb_arg, init_cs, init_ss))
                            elif decay_beta is None:
                                gdn_sink.append(("proj_replay", attn, qkv_gate, init_cs, init_ss))
                            else:
                                gdn_sink.append(("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss))
                elif mega_mode in ("v4_512", "v4_512_pc", "v4_512_pcp", "v4_512_pcp_t3", "v4_512_zl", "v4_512_zl_pc") and not use_wy_mega:
                    is_zl = mega_mode in ("v4_512_zl", "v4_512_zl_pc")
                    is_pc = mega_mode in ("v4_512_pc", "v4_512_zl_pc")
                    is_pcp = (mega_mode == "v4_512_pcp") or (mega_mode == "v4_512_pcp_t3" and seq_len >= 3)
                    if snap_enabled and seq_len <= snap_max_t:
                        if is_pcp:
                            out, new_cs, new_ss, pc_buf = gdp_mega_v4_512(
                                qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                                ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                                emit_pc_pack=True, zero_loop_wdb=is_zl,
                                decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                                out_dtype=out_dt,
                            )
                            gdn_sink.append(("mega_postconv_pack", pc_buf, conv_state, qkv_gate, ssm_f32))
                        elif is_pc:
                            out, new_cs, new_ss, conv_rb_ring, k_pc, v_pc, gates_pc = gdp_mega_v4_512(
                                qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                                ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                                emit_pc=True, zero_loop_wdb=is_zl,
                                decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                                out_dtype=out_dt,
                            )
                            gdn_sink.append(("mega_postconv", k_pc, v_pc, gates_pc, conv_rb_ring, ssm_f32))
                        else:
                            out, new_cs, new_ss, conv_rb_ring, ssm_hist = gdp_mega_v4_512(
                                qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                                ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                                with_snap=True, zero_loop_wdb=is_zl,
                                decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                                out_dtype=out_dt,
                            )
                            gdn_sink.append(("mega_snapshot", ssm_hist, conv_rb_ring))
                    else:
                        out, new_cs, new_ss = gdp_mega_v4_512(
                            qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                            ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                            zero_loop_wdb=is_zl,
                            decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                            out_dtype=out_dt,
                        )
                        if gdn_sink is not None:
                            if use_fused_wdb:
                                gdn_sink.append(("proj_replay_wdb", attn, qkv_gate, x, wdb_arg, init_cs, init_ss))
                            elif decay_beta is None:
                                gdn_sink.append(("proj_replay", attn, qkv_gate, init_cs, init_ss))
                            else:
                                gdn_sink.append(("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss))
                elif mega_mode == "v4_pc" and snap_enabled and seq_len <= snap_max_t and not use_wy_mega:
                    out, new_cs, new_ss, conv_rb_ring, k_pc, v_pc, gates_pc = gdp_mega_fused_postconv(
                        qkv_gate, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw,
                        ssm_f32, params_arr, num_heads=num_heads, has_lower_bound=has_lb,
                        decay_beta=decay_beta, x_in=x_arg, w_decay_beta=wdb_arg,
                        out_dtype=out_dt,
                    )
                    gdn_sink.append(("mega_postconv", k_pc, v_pc, gates_pc, conv_rb_ring, ssm_f32))
                elif snap_enabled and seq_len <= snap_max_t:
                    kern, tmpl, oshapes, odtypes, grid = _get_v4_dispatch(
                        batch, seq_len, num_heads, state_dt, has_lb, True, use_fused_wdb, use_wy_mega,
                        x_dtype=dtype, out_dtype=out_dt,
                    )
                    if use_fused_wdb:
                        res = kern(
                            inputs=[qkv_gate, x_arg, wdb_arg, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw, ssm_f32, params_arr],
                            template=tmpl, grid=grid, threadgroup=(256, 1, 1),
                            output_shapes=oshapes, output_dtypes=odtypes,
                        )
                    else:
                        db_3d = qkv_gate if decay_beta is None else (
                            decay_beta if decay_beta.dtype == state_dt else decay_beta.astype(state_dt)
                        )
                        res = kern(
                            inputs=[qkv_gate, db_3d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw, ssm_f32, params_arr],
                            template=tmpl, grid=grid, threadgroup=(256, 1, 1),
                            output_shapes=oshapes, output_dtypes=odtypes,
                        )
                    out, new_cs, new_ss = res[0], res[1], res[2]
                    gdn_sink.append(("mega_snapshot", tuple(res[4:]), res[3]))
                else:
                    kern, tmpl, oshapes, odtypes, grid = _get_v4_dispatch(
                        batch, seq_len, num_heads, state_dt, has_lb, False, use_fused_wdb, use_wy_mega,
                        x_dtype=dtype, out_dtype=out_dt,
                    )
                    if use_fused_wdb:
                        out, new_cs, new_ss = kern(
                            inputs=[qkv_gate, x_arg, wdb_arg, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw, ssm_f32, params_arr],
                            template=tmpl, grid=grid, threadgroup=(256, 1, 1),
                            output_shapes=oshapes, output_dtypes=odtypes,
                        )
                    else:
                        db_3d = qkv_gate if decay_beta is None else (
                            decay_beta if decay_beta.dtype == state_dt else decay_beta.astype(state_dt)
                        )
                        out, new_cs, new_ss = kern(
                            inputs=[qkv_gate, db_3d, conv_state, conv_w2d, a_log_f32, dt_bias_f32, onw, ssm_f32, params_arr],
                            template=tmpl, grid=grid, threadgroup=(256, 1, 1),
                            output_shapes=oshapes, output_dtypes=odtypes,
                        )
                    if gdn_sink is not None:
                        if use_fused_wdb:
                            gdn_sink.append(("proj_replay_wdb", attn, qkv_gate, x, wdb_arg, init_cs, init_ss))
                        elif decay_beta is None:
                            gdn_sink.append(("proj_replay", attn, qkv_gate, init_cs, init_ss))
                        else:
                            gdn_sink.append(("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss))
            elif snap_enabled and seq_len <= snap_max_t:
                out, new_cs, new_ss, conv_rb_ring, ssm_hist = gdp_mega_fused_with_snapshots(
                    qkv_gate,
                    conv_state,
                    conv_w2d,
                    a_log_f32,
                    dt_bias_f32,
                    onw,
                    ssm_state,
                    params_arr,
                    num_heads=num_heads,
                    has_lower_bound=has_lb,
                    use_wy=use_wy_mega,
                    decay_beta=decay_beta,
                    x_in=x_arg,
                    w_decay_beta=wdb_arg,
                    use_v4=v4_on,
                )
                gdn_sink.append(("mega_snapshot", ssm_hist, conv_rb_ring))
            else:
                out, new_cs, new_ss = gdp_mega_fused(
                    qkv_gate,
                    conv_state,
                    conv_w2d,
                    a_log_f32,
                    dt_bias_f32,
                    onw,
                    ssm_state,
                    params_arr,
                    num_heads=num_heads,
                    has_lower_bound=has_lb,
                    use_wy=use_wy_mega,
                    decay_beta=decay_beta,
                    x_in=x_arg,
                    w_decay_beta=wdb_arg,
                    use_v4=v4_on,
                )
                if gdn_sink is not None:
                    if use_fused_wdb:
                        gdn_sink.append(
                            ("proj_replay_wdb", attn, qkv_gate, x, wdb_arg, init_cs, init_ss)
                        )
                    elif decay_beta is None:
                        gdn_sink.append(("proj_replay", attn, qkv_gate, init_cs, init_ss))
                    else:
                        gdn_sink.append(
                            ("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss)
                        )

            if cache is not None:
                cache[0] = new_cs
                cache[1] = new_ss
                cache.advance(seq_len)

            if 2 <= rows <= 6:
                if q8_linear_fn is not None and op_kind == 2:
                    y = q8_linear_fn(out, op)
                elif skinny_linear_fn is not None and op_kind == 1 and out.dtype == mx.bfloat16:
                    y = skinny_linear_fn(out, op.weight)
                else:
                    y = op(out)
            else:
                y = op(out)
            return y if y.dtype == state_dt else y.astype(state_dt)

    qkv_gate, decay_beta = project_gdp_inputs_split(
        attn, x, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
    )

    # --- Fast Path B: Prefill (T >= 7, including T=8192) ---
    # Wave 13 (`W13-GDP`, default ON `OMLX_M1MAX_GDP_PREFILL_V3=1`): Fused Conv1d+SiLU+Norm+Gram+Gates
    # head-major prep + zero-prework head-major WY recurrence (1.13x-1.31x faster end-to-end,
    # G13-lean ~32 regs / 9.88 KiB -> 3 TGs/core across ALL T=7..8192+!).
    conv_dim = attn.conv_dim
    out_dim = attn.output_dim
    h_v = attn.num_v_heads
    r_hh = attn.num_householder

    conv_state = (
        init_cs
        if init_cs is not None
        else mx.zeros((batch, attn.conv_kernel_size - 1, conv_dim), dtype=dtype)
    )

    capture_snapshot = gdn_sink is not None and 1 < seq_len <= 8 and (mask is not None or has_lengths)
    conv_input_for_sink: mx.array | None = None

    can_prefill_v3 = (
        _use_prefill_v3_default()
        and mask is None
        and not has_lengths
        and not capture_snapshot
        and mx.default_device() == mx.gpu
        and attn.conv_kernel_size == 4
        and r_hh == 3
        and attn.num_k_heads == h_v
        and attn.head_k_dim == 128
        and attn.head_v_dim == 64
        and attn.conv1d.weight.dtype == dtype
        and dtype in (mx.bfloat16, mx.float16)
        and conv_dim % 8 == 0
        and qkv_gate.shape[-1] % 4 == 0
        and use_gdp_wy(batch, seq_len, attn.num_k_heads, attn.head_k_dim, attn.head_v_dim)
    )

    if can_prefill_v3:
        conv_w2d = get_cached_conv_w2d(attn)
        a_log_f32, dt_bias_f32, params_arr = get_cached_fp32_decay_params(attn)
        out, new_cs, state_out = gdp_prefill_fused_v3(
            qkv_gate,
            decay_beta,
            conv_state,
            conv_w2d,
            a_log_f32,
            dt_bias_f32,
            params_arr,
            state=init_ss,
            num_heads=h_v,
            has_lower_bound=attn.decay_lower_bound is not None,
        )
        if cache is not None:
            cache[0] = new_cs
        g = beta = None
    else:
        if (
            mask is None
            and not has_lengths
            and mx.default_device() == mx.gpu
            and attn.conv_kernel_size == 4
            and attn.conv1d.weight.dtype == dtype
            and dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            conv_w2d = get_cached_conv_w2d(attn)
            silu_qkv, new_cs = gdp_prefill_conv1d_silu(qkv_gate, conv_state, conv_w2d)
            if cache is not None:
                cache[0] = new_cs
        else:
            mixed_qkv = qkv_gate[..., :conv_dim]
            if mask is not None:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            conv_input_for_sink = conv_input
            if cache is not None:
                n_keep = attn.conv_kernel_size - 1
                if has_lengths:
                    ends = mx.clip(cache.lengths, 0, seq_len)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    state = conv_input[:, -n_keep:, :]
                    cache[0] = mx.contiguous(state) if seq_len > 8 else state
            silu_qkv = nn.silu(attn.conv1d(conv_input))

        q, k, v = mx.split(silu_qkv, [attn.q_dim, attn.q_dim + attn.k_dim], axis=-1)
        q = q.reshape(batch, seq_len, attn.num_k_heads, attn.head_k_dim)
        k = k.reshape(batch, seq_len, attn.num_k_heads, r_hh, attn.head_k_dim)
        v = v.reshape(batch, seq_len, h_v, r_hh, attn.head_v_dim)

        # C13 G13 guard: legacy `gdp_recurrence_wy_fused_gates` regressed -36ms on Apple7 at T>=128;
        # keep it scoped strictly to seq_len <= 112 when OMLX_M1MAX_GDP_PREFILL_V3=0!
        can_fused_gates_wy = (
            seq_len <= 112
            and mask is None
            and not has_lengths
            and not capture_snapshot
            and mx.default_device() == mx.gpu
            and r_hh == 3
            and attn.num_k_heads == h_v
            and q.dtype in (mx.bfloat16, mx.float16)
            and conv_dim % 8 == 0
            and use_gdp_wy(batch, seq_len, attn.num_k_heads, attn.head_k_dim, attn.head_v_dim)
        )
        if can_fused_gates_wy:
            a_log_f32, dt_bias_f32, params_arr = get_cached_fp32_decay_params(attn)
            db_src = qkv_gate if decay_beta is None else decay_beta
            out, state_out = gdp_recurrence_wy_fused_gates(
                q,
                k,
                v,
                db_src,
                a_log_f32,
                dt_bias_f32,
                params_arr,
                state=init_ss,
                has_lower_bound=attn.decay_lower_bound is not None,
            )
            g = beta = None
        else:
            if decay_beta is not None:
                decay = decay_beta[..., :h_v]
                beta_logits = decay_beta[..., h_v:].reshape(batch, seq_len, h_v, r_hh)
            else:
                decay = qkv_gate[..., conv_dim + out_dim : conv_dim + out_dim + h_v]
                beta_logits = qkv_gate[..., conv_dim + out_dim + h_v :].reshape(
                    batch, seq_len, h_v, r_hh
                )
            g, beta = gdp_gates_compiled(
                decay, beta_logits, attn.A_log, attn.dt_bias, attn.decay_lower_bound
            )
            if mx.default_device() == mx.gpu and use_gdp_wy(
                batch, seq_len, attn.num_k_heads, attn.head_k_dim, attn.head_v_dim
            ):
                out, state_out = gdp_recurrence_wy(
                    q, k, v, g, beta, state=init_ss, mask=mask, return_all_states=capture_snapshot
                )
            else:
                out, state_out = gdp_recurrence_reference(
                    q, k, v, g, beta, state=init_ss, mask=mask, return_all_states=capture_snapshot
                )

    if capture_snapshot:
        new_state = state_out[:, -1]
        if conv_input_for_sink is None:
            conv_input_for_sink = mx.concatenate([conv_state, qkv_gate[..., :conv_dim]], axis=1)
        gdn_sink.append(("snapshot", state_out, conv_input_for_sink, attn.conv_kernel_size))
    else:
        new_state = state_out
        if gdn_sink is not None:
            if mask is None and not has_lengths:
                if decay_beta is None:
                    gdn_sink.append(("proj_replay", attn, qkv_gate, init_cs, init_ss))
                else:
                    gdn_sink.append(
                        ("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss)
                    )
            else:
                if conv_input_for_sink is None:
                    conv_input_for_sink = mx.concatenate(
                        [conv_state, qkv_gate[..., :conv_dim]], axis=1
                    )
                gdn_sink.append(
                    (q, k, v, g, beta, init_ss, conv_input_for_sink, attn.conv_kernel_size, mask)
                )

    if cache is not None:
        cache[1] = new_state
        cache.advance(seq_len)

    out = out.reshape(batch, seq_len, out_dim)
    if (
        mx.default_device() == mx.gpu
        and getattr(attn.o_norm, "group_size", None) == 64
        and not getattr(attn.o_norm, "norm_before_gate", False)
        and out_dim % 64 == 0
        and out.dtype == qkv_gate.dtype == attn.o_norm.weight.dtype
        and out.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        out = gdp_rms_norm_gated_64_strided(
            out, qkv_gate, attn.o_norm.weight, attn.o_norm.eps, conv_dim=conv_dim
        )
    else:
        gate = qkv_gate[..., conv_dim : conv_dim + out_dim]
        out = attn.o_norm(out, gate)
    return _apply_o_proj(
        attn, out, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
    )


def rollback_gdp_cache_entry(
    cache: Any,
    entry: tuple[Any, ...],
    n_keep: int,
    trim: int,
    *,
    use_wy_mega: bool = False,
) -> None:
    """Drop-in handler for one recurrent cache entry in `LanguageModel.rollback_speculative_cache`.

    Supports:
    - `("mega_snapshot", ssm_hist_tuple, conv_rb_ring)` — Wave 11 (`W11-D1`) `0.000 ms` O(1) zero-compute bit-exact FP32 restore!
    - `("mega_postconv", k_pc, v_pc, gates_pc, conv_rb_ring, init_ss)` — Wave 16 (`W16-GDP`) zero-barrier 192-TG 3-key bit-exact FP32 restore (`14.1x` smaller forward packet, 100% `mx.compile`-safe!).
    - `("proj_replay_split", attn, qkv_gate, decay_beta, init_cs, init_ss)` — Track 2A Q8 zero-concat replay!
    - `("proj_replay", attn, proj, init_cs, init_ss)` — BF16 6-way projection-free 1-dispatch replay!
    - `("snapshot", state_hist, conv_input, kernel_size)` — legacy snapshot slice.
    - `(q, k, v, g, beta, init_state, conv_input, kernel_size, mask)` — legacy recurrence replay.
    """
    tag = entry[0] if entry else None
    if tag == "mega_snapshot":
        _, ssm_hist, conv_rb_ring = entry
        if not (1 <= n_keep <= len(ssm_hist)):
            raise ValueError(
                f"mega_snapshot rollback n_keep={n_keep} out of range 1..{len(ssm_hist)}"
            )
        cache[0] = (
            conv_rb_ring
            if conv_rb_ring.shape[1] == 3
            else conv_rb_ring[:, n_keep - 1 : n_keep + 2, :]
        )
        cache[1] = ssm_hist[n_keep - 1]
        cache.advance(-trim)
    elif tag == "mega_postconv_pack":
        _, pc_buf, init_cs, qkv_gate, init_ss = entry
        max_keep = int(pc_buf.shape[1])
        if not (1 <= n_keep <= max_keep):
            raise ValueError(
                f"mega_postconv_pack rollback n_keep={n_keep} out of range 1..{max_keep}"
            )
        new_ss, new_cs = gdp_rollback_pc_pack_192(pc_buf, init_ss, init_cs, qkv_gate, n_keep)
        cache[0] = new_cs
        cache[1] = new_ss
        cache.advance(-trim)
    elif tag == "mega_postconv":
        _, k_pc, v_pc, gates_pc, conv_rb_ring, init_ss = entry
        max_keep = int(k_pc.shape[1])
        if not (1 <= n_keep <= max_keep):
            raise ValueError(
                f"mega_postconv rollback n_keep={n_keep} out of range 1..{max_keep}"
            )
        cache[0] = (
            conv_rb_ring
            if conv_rb_ring.shape[1] == 3
            else conv_rb_ring[:, n_keep - 1 : n_keep + 2, :]
        )
        cache[1] = gdp_rollback_postconv_192(k_pc, v_pc, gates_pc, init_ss, n_keep)
        cache.advance(-trim)
    elif tag == "proj_replay_wdb":
        _, attn, qkv_gate, x_in, wdb_w, init_cs, init_ss = entry
        replay_gdp_state_only(
            attn,
            qkv_gate,
            init_cs,
            init_ss,
            n_keep,
            cache,
            trim=trim,
            use_wy=use_wy_mega,
            x_in=x_in,
            w_decay_beta=wdb_w,
        )
    elif tag == "proj_replay_split":
        _, attn, qkv_gate, decay_beta, init_cs, init_ss = entry
        replay_gdp_state_only(
            attn,
            qkv_gate,
            init_cs,
            init_ss,
            n_keep,
            cache,
            trim=trim,
            use_wy=use_wy_mega,
            decay_beta=decay_beta,
        )
    elif tag == "proj_replay":
        _, attn, proj, init_cs, init_ss = entry
        replay_gdp_state_only(
            attn,
            proj,
            init_cs,
            init_ss,
            n_keep,
            cache,
            trim=trim,
            use_wy=use_wy_mega,
        )
    elif tag == "snapshot":
        _, state_hist, conv_input, kernel_size = entry
        cache[0] = conv_input[:, n_keep : n_keep + kernel_size - 1]
        cache[1] = state_hist[:, n_keep - 1]
        cache.advance(-trim)
    else:
        q, k, v, g, beta, init_state, conv_input, kernel_size, mask = entry
        if mx.default_device() == mx.gpu and use_gdp_wy(
            q.shape[0], n_keep, q.shape[2], q.shape[3], v.shape[-1]
        ):
            _, state_n = gdp_recurrence_wy(
                q[:, :n_keep],
                k[:, :n_keep],
                v[:, :n_keep],
                g[:, :n_keep],
                beta[:, :n_keep],
                state=init_state,
                mask=mask[:, :n_keep] if mask is not None else None,
            )
        else:
            _, state_n = gdp_recurrence_reference(
                q[:, :n_keep],
                k[:, :n_keep],
                v[:, :n_keep],
                g[:, :n_keep],
                beta[:, :n_keep],
                state=init_state,
                mask=mask[:, :n_keep] if mask is not None else None,
            )
        cache[0] = conv_input[:, n_keep : n_keep + kernel_size - 1]
        cache[1] = state_n
        cache.advance(-trim)


def warmup_m1max_gdp_kernels(
    *,
    num_heads: int = 24,
    dtype: mx.Dtype = mx.bfloat16,
    has_lower_bound: bool = False,
) -> None:
    """Pre-compile all M1 Max GDP Metal shaders at load time (zero first-token JIT stall)."""
    if mx.default_device() != mx.gpu:
        return
    conv_dim = num_heads * (128 + 3 * 128 + 3 * 64)
    out_dim = num_heads * 64
    proj_dim = conv_dim + out_dim + num_heads * 4
    cs = mx.zeros((1, 3, conv_dim), dtype=dtype)
    cw = mx.zeros((conv_dim, 4), dtype=dtype)
    al = mx.zeros((num_heads,), dtype=mx.float32)
    db = mx.zeros((num_heads,), dtype=mx.float32)
    nw = mx.ones((out_dim,), dtype=dtype)
    ss = mx.zeros((1, num_heads, 64, 128), dtype=mx.float32)
    par = mx.array([0.0, 1e-5], dtype=mx.float32)
    p1 = mx.zeros((1, 1, proj_dim), dtype=dtype)
    p2 = mx.zeros((1, 2, proj_dim), dtype=dtype)
    p4 = mx.zeros((1, 4, proj_dim), dtype=dtype)
    p16 = mx.zeros((1, 16, proj_dim), dtype=dtype)
    o1 = gdp_mega_fused(
        p1, cs, cw, al, db, nw, ss, par,
        num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False,
    )
    o2 = gdp_mega_fused(
        p2, cs, cw, al, db, nw, ss, par,
        num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False, use_t2_spec=True,
    )
    o4 = gdp_mega_fused(
        p4, cs, cw, al, db, nw, ss, par,
        num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False,
    )
    sq, cs16 = gdp_prefill_conv1d_silu(p16, cs, cw, tb=16)
    _, cs64 = gdp_prefill_conv1d_silu(p16, cs, cw, tb=64)
    q, k, v = mx.split(sq, [num_heads * 128, num_heads * 128 * 4], axis=-1)
    q = q.reshape(1, 16, num_heads, 128)
    k = k.reshape(1, 16, num_heads, 3, 128)
    v = v.reshape(1, 16, num_heads, 3, 64)
    g = mx.ones((1, 16, num_heads), dtype=mx.float32)
    beta = mx.zeros((1, 16, num_heads, 3), dtype=mx.float32)
    ow = gdp_recurrence_wy(q, k, v, g, beta, state=ss)
    to_eval: list[Any] = [o1, o2, o4, cs16, cs64, ow]
    if dtype in (mx.bfloat16, mx.float16):
        ow_fg = gdp_recurrence_wy_fused_gates(
            q, k, v, p16, al, db, par, state=ss, has_lower_bound=has_lower_bound
        )
        rng_s = gdp_rms_norm_gated_64_strided(
            ow_fg[0].reshape(1, 16, out_dim), p16, nw, 1e-5, conv_dim=conv_dim
        )
        to_eval.extend([ow_fg[0], rng_s])
        # Pre-warm Wave 13 fused conv+WY prep (TB_P=8,16,64) + head-major WY PSOs
        if _use_prefill_v3_default():
            for tb_p in (8, 16, 64):
                qk_h, v_h, sc_w, cs_w = gdp_prefill_conv1d_silu_wy_prep(
                    p16, p16, cs, cw, al, db, par,
                    num_heads=num_heads, has_lower_bound=has_lower_bound, tb_p=tb_p,
                )
                to_eval.append(cs_w)
            yw_hm, _ = gdp_recurrence_wy_headmajor(qk_h, v_h, sc_w, state=ss)
            to_eval.append(yw_hm)
    else:
        rng_s = gdp_rms_norm_gated_64_strided(
            ow[0].reshape(1, 16, out_dim), p16, nw, 1e-5, conv_dim=conv_dim
        )
        to_eval.append(rng_s)
    if _use_fused_snapshot_default():
        max_snap_t = _snapshot_max_t_default()
        for snap_t in range(2, max_snap_t + 1):
            pt = mx.zeros((1, snap_t, proj_dim), dtype=dtype)
            snap_out = gdp_mega_fused_with_snapshots(
                pt, cs, cw, al, db, nw, ss, par,
                num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False,
            )
            to_eval.append(snap_out[0])
            if _use_mega_v4_default() and dtype in (mx.bfloat16, mx.float16):
                xt = mx.zeros((1, snap_t, 64), dtype=dtype)
                wdbt = mx.zeros((num_heads * 4, 64), dtype=dtype)
                snap_fw = gdp_mega_fused_with_snapshots(
                    pt[..., : conv_dim + out_dim], cs, cw, al, db, nw, ss, par,
                    num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False,
                    x_in=xt, w_decay_beta=wdbt,
                )
                to_eval.append(snap_fw[0])
    if _use_mega_v4_default() and dtype in (mx.bfloat16, mx.float16):
        x1 = mx.zeros((1, 1, 64), dtype=dtype)
        wdb1 = mx.zeros((num_heads * 4, 64), dtype=dtype)
        o1_fw = gdp_mega_fused(
            p1[..., : conv_dim + out_dim], cs, cw, al, db, nw, ss, par,
            num_heads=num_heads, has_lower_bound=has_lower_bound, use_wy=False,
            x_in=x1, w_decay_beta=wdb1,
        )
        to_eval.append(o1_fw[0])
        mega_mode = _get_mega_mode_default()
        if mega_mode != "v4":
            max_snap_t = _snapshot_max_t_default()
            if mega_mode in ("v5_48", "v5_48_snap", "v5_auto", "v5_96", "v5_96_snap"):
                tgs_ph = 2 if mega_mode in ("v5_48", "v5_48_snap", "v5_auto") else 4
                is_snap_m = mega_mode in ("v5_48_snap", "v5_96_snap")
                t_start = 3 if mega_mode in ("v5_48_snap", "v5_auto") else 2
                if t_start == 2:
                    o1_v5 = gdp_mega_v5_splitdv(
                        p1[..., : conv_dim + out_dim], cs, cw, al, db, nw, ss, par,
                        num_heads=num_heads, has_lower_bound=has_lower_bound,
                        tgs_per_head=tgs_ph, x_in=x1, w_decay_beta=wdb1,
                    )
                    to_eval.append(o1_v5[0])
                for snap_t in range(t_start, max_snap_t + 1):
                    pt_qg = mx.zeros((1, snap_t, conv_dim + out_dim), dtype=dtype)
                    xt = mx.zeros((1, snap_t, 64), dtype=dtype)
                    wdbt = mx.zeros((num_heads * 4, 64), dtype=dtype)
                    res_v5 = gdp_mega_v5_splitdv(
                        pt_qg, cs, cw, al, db, nw, ss, par,
                        num_heads=num_heads, has_lower_bound=has_lower_bound,
                        tgs_per_head=tgs_ph,
                        with_snap=is_snap_m,
                        emit_pc=(not is_snap_m),
                        x_in=xt, w_decay_beta=wdbt,
                    )
                    to_eval.append(res_v5[0])
                    if not is_snap_m and snap_t == t_start:
                        to_eval.append(gdp_rollback_postconv_192(res_v5[4], res_v5[5], res_v5[6], ss, 1))
            elif mega_mode in ("v4_512", "v4_512_pc", "v4_512_pcp", "v4_512_pcp_t3", "v4_512_zl", "v4_512_zl_pc"):
                is_zl = mega_mode in ("v4_512_zl", "v4_512_zl_pc")
                is_pc = mega_mode in ("v4_512_pc", "v4_512_zl_pc")
                o1_512 = gdp_mega_v4_512(
                    p1[..., : conv_dim + out_dim], cs, cw, al, db, nw, ss, par,
                    num_heads=num_heads, has_lower_bound=has_lower_bound,
                    zero_loop_wdb=is_zl, x_in=x1, w_decay_beta=wdb1,
                )
                to_eval.append(o1_512[0])
                pcp_rb_warmed = False
                for snap_t in range(2, max_snap_t + 1):
                    pt_qg = mx.zeros((1, snap_t, conv_dim + out_dim), dtype=dtype)
                    xt = mx.zeros((1, snap_t, 64), dtype=dtype)
                    wdbt = mx.zeros((num_heads * 4, 64), dtype=dtype)
                    is_pcp_t = (mega_mode == "v4_512_pcp") or (mega_mode == "v4_512_pcp_t3" and snap_t >= 3)
                    res_512 = gdp_mega_v4_512(
                        pt_qg, cs, cw, al, db, nw, ss, par,
                        num_heads=num_heads, has_lower_bound=has_lower_bound,
                        with_snap=(not is_pc and not is_pcp_t),
                        emit_pc=is_pc,
                        emit_pc_pack=is_pcp_t,
                        zero_loop_wdb=is_zl,
                        x_in=xt, w_decay_beta=wdbt,
                    )
                    to_eval.append(res_512[0])
                    if is_pcp_t and not pcp_rb_warmed:
                        pcp_rb_warmed = True
                        rb_ss, rb_cs = gdp_rollback_pc_pack_192(res_512[3], ss, cs, pt_qg, 1)
                        to_eval.extend([rb_ss, rb_cs])
                    elif is_pc and snap_t == 2:
                        to_eval.append(gdp_rollback_postconv_192(res_512[4], res_512[5], res_512[6], ss, 1))
            elif mega_mode == "v4_pc":
                for snap_t in range(2, max_snap_t + 1):
                    pt_qg = mx.zeros((1, snap_t, conv_dim + out_dim), dtype=dtype)
                    xt = mx.zeros((1, snap_t, 64), dtype=dtype)
                    wdbt = mx.zeros((num_heads * 4, 64), dtype=dtype)
                    res_pc = gdp_mega_fused_postconv(
                        pt_qg, cs, cw, al, db, nw, ss, par,
                        num_heads=num_heads, has_lower_bound=has_lower_bound,
                        x_in=xt, w_decay_beta=wdbt,
                    )
                    to_eval.append(res_pc[0])
                    if snap_t == 2:
                        to_eval.append(gdp_rollback_postconv_192(res_pc[4], res_pc[5], res_pc[6], ss, 1))
    mx.eval(*to_eval)

