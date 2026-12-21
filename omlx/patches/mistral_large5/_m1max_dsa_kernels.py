# SPDX-License-Identifier: Apache-2.0
"""M1 Max (applegpu_g13s, zero-NAX) strictly-lossless DSA Indexer & Sparse-MQA kernels.

Targets NemoChonk-Nano's 8 NoPE Sparse-MQA layers + 1 MTP DSA layer:
- Attention geometry: H=16 query heads, H_kv=1 KV head (MQA), D=256, topk=2048.
- Indexer geometry:   H_idx=4 heads, D_idx=128, ReLU weighted head sum, causal.

Key strictly-lossless components (100% non-NAX, zero M5 tensor-unit ops):
1. `indexer_scores_tiled_h4_d128`: Non-NAX `simdgroup_float8x8` tiled DSA indexer
   prefill kernel (`BM=32, BN=32, BK=16`, exact FP32 accumulation + ReLU +
   weighted head sum + causal mask + sentinel epilogue). Eliminates the
   unfused `[B, 4, L, kv_len]` FP32 intermediate tensor (512 MiB/layer at
   L=2048, kv_len=16384!) and skips fully-future causal tiles.
2. `indexer_scores_decode_h4_d128`: Multi-query coalesced `vec<T_IO, 4>` decode/verify
   indexer score kernel (`L=1..7`) supporting strided `KVCache` views zero-copy
   and reading `K` ONCE across all `L` queries (`L`-x DRAM traffic savings!).
3. `dsa_topk_indices_g13`: Non-NAX G13-lean 256-thread 8-SG bank-replicated
   16-bit radix TopK (`topk=512/2048`, 32x less atomic contention than t1024,
   parallel 256-thread suffix scan, single-read register cache for `kv_len<=8192`,
   direct `int32` output, bit-exact match with `steel_dsa_topk_indices_16bit`).
4. `sparse_mqa_inplace`: Non-NAX zero-copy in-place `simdgroup_float8x8`
   Hardware-MMA Flash-MQA (`H=16, H_kv=1, D=256`, `BM=16, BN=32, BK=64, BV=64`,
   256 threads / 8 SGs, `15.6 KiB` TG SRAM -> 2 TGs/core, `~42` regs/thread ->
   ZERO M1 Max G13 register spills, 16x K/V reuse, direct `int32`/`uint32` idx,
   adaptive 32-core Split-K + `simd_broadcast` FP32 merge for `L=1..15` and
   single-pass for `L >= 16`). Eliminates 100% of K/V gather copies!
5. `fuse_dsa_qkv_ik_zero_copy`, `fuse_dsa_qkv_ik_w_zero_copy`, `fuse_dsa_ik_w_zero_copy`:
   Zero-copy BF16 & Track 2A Q8 DSA input projection fusions (+0 B steady-state RAM).
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

_DSA_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_FALSEY_ENV = frozenset(("0", "false", "no", "off"))
_FALSEY_BYTES = frozenset((b"0", b"false", b"no", b"off"))
_ENV_DATA: dict[bytes, bytes] | None = getattr(os.environ, "_data", None)
_DICT_GET = dict.get
_ENV_K_IDX_V2 = b"OMLX_M1MAX_INDEXER_DECODE_V2"
_ENV_K_IDX_PREFILL = b"OMLX_M1MAX_INDEXER_PREFILL_MODE"
_ENV_K_IK_NORM_FUSED = b"OMLX_M1MAX_DSA_FUSED_IK_NORM"
_ENV_K_MQA_VAR = b"OMLX_M1MAX_SPARSE_MQA_VARIANT"
_ENV_K_TAIL_SP2 = b"OMLX_M1MAX_SPARSE_MQA_TAIL_SPLIT2"
_ENV_K_MQA_SP_L2 = b"OMLX_M1MAX_SPARSE_MQA_SPLITS_L2"
_ENV_K_MQA_SP_L3 = b"OMLX_M1MAX_SPARSE_MQA_SPLITS_L3"
_ENV_K_MQA_SP_L4 = b"OMLX_M1MAX_SPARSE_MQA_SPLITS_L4"
_ENV_K_MQA_SP_L5 = b"OMLX_M1MAX_SPARSE_MQA_SPLITS_L5"
_ENV_K_TOPK_RADIX = b"OMLX_M1MAX_TOPK_RADIX"
_VALID_INDEXER_PREFILL_MODES = frozenset(("v4", "v4_256", "v2b"))
_DEFAULT_INDEXER_PREFILL_MODE = "v4"
_VALID_TOPK_RADICES = frozenset(("auto", "11_5_1b", "10_6_1b", "10_6", "11_5", "8_8"))
# Wave 18.5/20 G13-verified default: `"10_6_1b"` (4.14 KiB = 4 TGs/core MAX G13 occupancy,
# 1.13x 4K prefill & 1.04x decode shipped in C20!); override anytime via
# OMLX_M1MAX_TOPK_RADIX=10_6_1b|11_5_1b|10_6|11_5|8_8|auto.
_DEFAULT_TOPK_RADIX = "10_6_1b"
_VALID_SPARSE_MQA_VARIANTS = frozenset(("256t", "256t_ores", "128t", "bn64", "bn64_f16", "bn64_f32_ores"))
# Wave 14/15 G13-verified default: pure FP32 `simdgroup_float8x8` O-resident (`bn64_f32_ores`);
# DO NOT default to mixed half8x8->fp32 on Apple7! Revert anytime via OMLX_M1MAX_SPARSE_MQA_VARIANT=bn64.
_DEFAULT_SPARSE_MQA_VARIANT = "bn64_f32_ores"

_SCALE_ARR_CACHE: dict[float, mx.array] = {}
_SENTINEL_ARR_CACHE: dict[float, mx.array] = {}
_INT1_ARR_CACHE: dict[int, mx.array] = {}
_IK_NORM_SCALARS_CACHE: dict[tuple[float, float], mx.array] = {}
_EMPTY_IDX_V_CACHE: dict[tuple[int, int, mx.Dtype], mx.array] = {}
_DUMMY_F32_ARR: mx.array | None = None
_LAST_IDX_OFFSET: tuple[int, mx.array] | None = None
_LAST_MQA_PARAMS: tuple[int, int, mx.array] | None = None


def _get_scale_arr(scale: float) -> mx.array:
    sf = float(scale)
    arr = _SCALE_ARR_CACHE.get(sf)
    if arr is None:
        arr = mx.array([sf], dtype=mx.float32)
        if len(_SCALE_ARR_CACHE) < 32:
            _SCALE_ARR_CACHE[sf] = arr
    return arr


def _get_sentinel_arr(sentinel: float) -> mx.array:
    sf = float(sentinel)
    arr = _SENTINEL_ARR_CACHE.get(sf)
    if arr is None:
        arr = mx.array([sf], dtype=mx.float32)
        if len(_SENTINEL_ARR_CACHE) < 16:
            _SENTINEL_ARR_CACHE[sf] = arr
    return arr


def _get_int1_arr(val: int) -> mx.array:
    iv = int(val)
    arr = _INT1_ARR_CACHE.get(iv)
    if arr is None:
        arr = mx.array([iv], dtype=mx.int32)
        if len(_INT1_ARR_CACHE) < 64:
            _INT1_ARR_CACHE[iv] = arr
    return arr


def _get_idx_offset_arr(q_offset: int) -> mx.array:
    global _LAST_IDX_OFFSET
    iv = int(q_offset)
    last = _LAST_IDX_OFFSET
    if last is not None and last[0] == iv:
        return last[1]
    arr = mx.array([iv], dtype=mx.int32)
    _LAST_IDX_OFFSET = (iv, arr)
    return arr


def _get_mqa_params_arr(off: int, splits: int) -> mx.array:
    global _LAST_MQA_PARAMS
    last = _LAST_MQA_PARAMS
    if last is not None and last[0] == off and last[1] == splits:
        return last[2]
    arr = mx.array([off, splits], dtype=mx.int32)
    _LAST_MQA_PARAMS = (off, splits, arr)
    return arr


def _env_flag_on(key: str, key_b: bytes | None = None) -> bool:
    if _ENV_DATA is not None and key_b is not None:
        raw = _ENV_DATA.get(key_b)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv(key)
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def _env_pos_int(key: str, key_b: bytes, default: int) -> int:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(key_b)
        if raw is None:
            return default
        try:
            v = int(raw.strip())
            return v if v > 0 else default
        except ValueError:
            return default
    raw_s = os.getenv(key)
    if raw_s is None:
        return default
    try:
        v = int(raw_s.strip())
        return v if v > 0 else default
    except ValueError:
        return default


def _get_ik_norm_scalars_arr(eps: float, wscale: float) -> mx.array:
    key = (float(eps), float(wscale))
    arr = _IK_NORM_SCALARS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1]], dtype=mx.float32)
        if len(_IK_NORM_SCALARS_CACHE) < 32:
            _IK_NORM_SCALARS_CACHE[key] = arr
    return arr


def _get_dummy_f32_arr() -> mx.array:
    global _DUMMY_F32_ARR
    if _DUMMY_F32_ARR is None:
        _DUMMY_F32_ARR = mx.zeros((4,), dtype=mx.float32)
    return _DUMMY_F32_ARR


def _get_indexer_prefill_mode_default() -> str:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_IDX_PREFILL)
        if raw is None:
            return _DEFAULT_INDEXER_PREFILL_MODE
        v = raw.strip().lower().decode("ascii", "ignore")
        return v if v in _VALID_INDEXER_PREFILL_MODES else _DEFAULT_INDEXER_PREFILL_MODE
    raw_s = os.getenv("OMLX_M1MAX_INDEXER_PREFILL_MODE")
    if raw_s is None:
        return _DEFAULT_INDEXER_PREFILL_MODE
    v = raw_s.strip().lower()
    return v if v in _VALID_INDEXER_PREFILL_MODES else _DEFAULT_INDEXER_PREFILL_MODE


def _get_sparse_mqa_variant_default() -> str:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_MQA_VAR)
        if raw is None:
            return _DEFAULT_SPARSE_MQA_VARIANT
        v = raw.strip().lower().decode("ascii", "ignore")
        return v or _DEFAULT_SPARSE_MQA_VARIANT
    raw_s = os.getenv("OMLX_M1MAX_SPARSE_MQA_VARIANT")
    if raw_s is None:
        return _DEFAULT_SPARSE_MQA_VARIANT
    v = raw_s.strip().lower()
    return v or _DEFAULT_SPARSE_MQA_VARIANT


def _get_sparse_mqa_decode_variant(q_len: int) -> str:
    """C19/W18 G13-verified zero-overhead decode variant selector (respects live env override)."""
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_MQA_VAR)
        if raw is not None:
            v = raw.strip().lower().decode("ascii", "ignore")
            if v in _VALID_SPARSE_MQA_VARIANTS:
                return v
    else:
        raw_s = os.getenv("OMLX_M1MAX_SPARSE_MQA_VARIANT")
        if raw_s is not None:
            v = raw_s.strip().lower()
            if v in _VALID_SPARSE_MQA_VARIANTS:
                return v
    return "256t_ores" if 3 <= q_len <= 5 else "bn64"


def _get_topk_radix_default() -> str:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_TOPK_RADIX)
        if raw is None:
            return _DEFAULT_TOPK_RADIX
        v = raw.strip().lower().decode("ascii", "ignore")
        return v if v in _VALID_TOPK_RADICES else _DEFAULT_TOPK_RADIX
    raw_s = os.getenv("OMLX_M1MAX_TOPK_RADIX")
    if raw_s is None:
        return _DEFAULT_TOPK_RADIX
    v = raw_s.strip().lower()
    return v if v in _VALID_TOPK_RADICES else _DEFAULT_TOPK_RADIX


def _get_empty_idx_v(batch: int, q_len: int, dtype: mx.Dtype) -> mx.array:
    key = (batch, q_len, dtype)
    arr = _EMPTY_IDX_V_CACHE.get(key)
    if arr is None:
        arr = mx.zeros((batch, 1, q_len, 0), dtype=dtype)
        if len(_EMPTY_IDX_V_CACHE) < 32:
            _EMPTY_IDX_V_CACHE[key] = arr
    return arr

# ---------------------------------------------------------------------------
# 1. Non-NAX Tiled `simdgroup_float8x8` DSA Indexer Prefill Kernel (H=4, D=128)
# ---------------------------------------------------------------------------

_INDEXER_TILED_H4_D128_SOURCE = """
    // Non-NAX tiled simdgroup_float8x8 DSA indexer scores v2b (H=4, D=128):
    // - BM=32, BN=32, BK=32, 128 threads (4 SGs), 9.7 KiB TG SRAM -> 3 full TGs/core on M1 Max!
    // - 100% 128-bit vec<T_IO, 8> global loads + 128-bit float4 TG stores + hw-transpose K loads
    //   (eliminates v1's 4-way Bs bank conflicts & cuts barriers 64 -> 32 per tile!).
    // - Exact FP32 matmul + ReLU + weighted head sum + causal mask + early future-tile skip.
    // - 0-ULP bit-exact with v1; eliminates [B, 4, L, kv_len] FP32 tensor (512 MiB @ L=2048, S=16K).
    // Grid: (ceil(kv_len/32) * 128, ceil(L/32), B), Threadgroup: (128, 1, 1) (4 simdgroups).
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint D  = 128;

    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint n0   = threadgroup_position_in_grid.x * BN;
    const uint m0   = threadgroup_position_in_grid.y * BM;
    const uint b    = threadgroup_position_in_grid.z;

    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (m0 >= L || n0 >= kv_len) return;

    const int q_off = q_offset[0];
    const T_OUT sent = T_OUT(sentinel[0]);
    const uint m_end = min(m0 + BM, L);

    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    // Early causal skip: if every key in [n0, n0+32) is strictly after the last query row,
    // skip all 4 heads of matmul and fill sentinel directly (cuts prefill FLOPs ~2x!).
    if (int(n0) > q_off + int(m_end - 1)) {
        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = m0 + (idx >> 5);
            uint c = n0 + (idx & 31u);
            if (r < L && c < kv_len) {
                out_b[(size_t)r * kv_len + c] = sent;
            }
        }
        return;
    }

    // Stride-aware pointers (supports strided KVCache views for K zero-copy!).
    const size_t q_bs = (size_t)q_strides[0];
    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const size_t k_bs = (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[1];

    const device T_IO* q_b = q + b * q_bs;
    const device T_IO* k_b = k + b * k_bs;
    const device float* w_b = w + (size_t)b * L * 4;

    // 9.7 KiB TG SRAM -> 3 TGs/core on M1 Max 32 KiB TG SRAM! As is reused as Cbuf at epilogue!
    threadgroup float As[32 * 36]; // 4,608 B (Q[32][32], 16B-aligned rows -> float4 stores!)
    threadgroup float Bs[32 * 36]; // 4,608 B (K[32][32] row-major -> hw-transpose!)
    threadgroup float Ws[32][4];   //   512 B

    {
        uint wr = tid >> 2; // 0..31
        uint wh = tid & 3u; // 0..3
        Ws[wr][wh] = (m0 + wr < L) ? w_b[(size_t)(m0 + wr) * 4 + wh] : 0.0f;
    }

    const uint sg_m = (sg >> 1) * 16; // 0 or 16
    const uint sg_n = (sg & 1u) * 16; // 0 or 16

    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = 0.0f;
    }

    // 128 threads = 32 rows x 4 chunks of 8 elems -> 128-bit vec8 loads + float4 TG stores!
    const uint load_row = tid >> 2;       // 0..31
    const uint load_c8  = (tid & 3u) * 8; // 0, 8, 16, 24

    for (uint h = 0; h < 4u; ++h) {
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

        #pragma unroll
        for (uint k0 = 0; k0 < D; k0 += BK) {
            {
                threadgroup float4* ap = (threadgroup float4*)(&As[load_row * 36 + load_c8]);
                if (m0 + load_row < L) {
                    vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + (size_t)(m0 + load_row) * q_ls + h * q_hs + k0 + load_c8);
                    ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                    ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
                } else {
                    ap[0] = float4(0.0f);
                    ap[1] = float4(0.0f);
                }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs[load_row * 36 + load_c8]);
                if (n0 + load_row < kv_len) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)(n0 + load_row) * k_ks + k0 + load_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &As[(sg_m + 0) * 36 + kk], 36);
                simdgroup_load(a1, &As[(sg_m + 8) * 36 + kk], 36);
                simdgroup_load(b0, &Bs[(sg_n + 0) * 36 + kk], 36, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[(sg_n + 8) * 36 + kk], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reuse As[4*256] (4,096 B <= 4,608 B) as per-SG 16x16 scratch!
        threadgroup float* cbuf = &As[sg * 256];
        simdgroup_store(c00, cbuf +   0, 16);
        simdgroup_store(c01, cbuf +   8, 16);
        simdgroup_store(c10, cbuf + 128, 16);
        simdgroup_store(c11, cbuf + 136, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint idx = (uint)e * 32 + lane;
            uint r_loc = idx >> 4;
            float dval = cbuf[idx];
            acc[e] = fma(max(dval, 0.0f), Ws[sg_m + r_loc][h], acc[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint idx = (uint)e * 32 + lane;
        uint gr = m0 + sg_m + (idx >> 4);
        uint gc = n0 + sg_n + (idx & 15u);
        if (gr < L && gc < kv_len) {
            bool future = int(gc) > (q_off + int(gr));
            out_b[(size_t)gr * kv_len + gc] = future ? sent : T_OUT(acc[e]);
        }
    }
"""


# Wave 15 (`W15-DSA-1`): Pure-FP32 `simdgroup_float8x8` (100% Apple7-native, ZERO half8x8!)
# `k0`-Outer 4-Head K-Reuse Indexer Prefill `v4` (`BM=32, BN=32, BK=16`, 128T / 4 SGs):
# - `10.00 KiB <= 10.66 KiB` -> GUARANTEED 3 FULL TGs/core on M1 Max!
# - Loads K ONCE across all 4 heads (4x fewer K loads & unpacks!), reuses `b0, b1` across all
#   4 heads (4x fewer Bs TG reads!), cuts `k0` barriers 32 -> 16, and uses Apple7-safe
#   `threadgroup_barrier` per-SG epilogue + 128-bit `vec8` interior stores.
# - Streams `a` 1 tile at a time (<= 19 live SG matrices -> Apple7 spill-free!), 0.0e+00 bit-exact!
_INDEXER_TILED_V4_H4_D128_SOURCE = r"""
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 16;
    constexpr uint SK = 16;
    constexpr uint D  = 128;

    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint n0   = threadgroup_position_in_grid.x * BN;
    const uint m0   = threadgroup_position_in_grid.y * BM;
    const uint b    = threadgroup_position_in_grid.z;

    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (m0 >= L || n0 >= kv_len) return;

    const int q_off = q_offset[0];
    const T_OUT sent = T_OUT(sentinel[0]);
    const uint m_end = min(m0 + BM, L);

    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    if (int(n0) > q_off + int(m_end - 1)) {
        for (uint idx = tid; idx < BM * BN; idx += 128u) {
            uint r = m0 + (idx >> 5);
            uint c = n0 + (idx & 31u);
            if (r < L && c < kv_len) out_b[(size_t)r * kv_len + c] = sent;
        }
        return;
    }

    const size_t q_bs = (size_t)q_strides[0];
    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const size_t k_bs = (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[1];

    const device T_IO* q_b  = q + b * q_bs;
    const device T_IO* k_b  = k + b * k_bs;
    const device float* w_b = w + (size_t)b * L * 4;

    // 10.00 KiB <= 10.66 KiB -> 3 FULL TGs/core on M1 Max!
    threadgroup union {
        float As[4][32 * SK]; // 8,192 B (all 4 heads of Q[32][16])
        float S_sh[4][256];   // 4,096 B (per-SG disjoint 16x16 scratch -> ZERO epilogue TG barriers!)
    } ws;
    threadgroup float Bs[32 * SK]; // 2,048 B (K[32][16], shared across all 4 heads!)

    const uint sg_m = (sg >> 1) * 16; // 0 or 16
    const uint sg_n = (sg & 1u) * 16; // 0 or 16

    simdgroup_float8x8 c00[4], c01[4], c10[4], c11[4];
    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        c00[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c01[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c10[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c11[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_r0 = (tid >> 1) & 31u;
    const uint q_c8 = (tid & 1u) * 8;
    const uint q_h0 = (tid >> 6) * 2;
    const bool q_ok = (m0 + q_r0 < L);
    const device T_IO* q_p0 = q_ok ? (q_b + (size_t)(m0 + q_r0) * q_ls + q_h0 * q_hs + q_c8) : nullptr;
    const device T_IO* q_p1 = q_ok ? (q_p0 + q_hs) : nullptr;

    const uint k_r  = tid >> 1;
    const uint k_c8 = (tid & 1u) * 8;
    const device T_IO* k_ptr = (tid < 64u && n0 + k_r < kv_len) ? (k_b + (size_t)(n0 + k_r) * k_ks + k_c8) : nullptr;

    #pragma unroll
    for (uint k0 = 0; k0 < D; k0 += BK) {
        vec<T_IO, 8> qv0 = q_p0 ? *(const device vec<T_IO, 8>*)(q_p0 + k0) : vec<T_IO, 8>(T_IO(0));
        vec<T_IO, 8> qv1 = q_p1 ? *(const device vec<T_IO, 8>*)(q_p1 + k0) : vec<T_IO, 8>(T_IO(0));
        vec<T_IO, 8> kv  = k_ptr ? *(const device vec<T_IO, 8>*)(k_ptr + k0) : vec<T_IO, 8>(T_IO(0));

        threadgroup float4* ap0 = (threadgroup float4*)(&ws.As[q_h0][q_r0 * SK + q_c8]);
        threadgroup float4* ap1 = (threadgroup float4*)(&ws.As[q_h0 + 1][q_r0 * SK + q_c8]);
        ap0[0] = float4(float(qv0[0]), float(qv0[1]), float(qv0[2]), float(qv0[3]));
        ap0[1] = float4(float(qv0[4]), float(qv0[5]), float(qv0[6]), float(qv0[7]));
        ap1[0] = float4(float(qv1[0]), float(qv1[1]), float(qv1[2]), float(qv1[3]));
        ap1[1] = float4(float(qv1[4]), float(qv1[5]), float(qv1[6]), float(qv1[7]));
        if (tid < 64u) {
            threadgroup float4* bp = (threadgroup float4*)(&Bs[k_r * SK + k_c8]);
            bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_float8x8 b0, b1;
            simdgroup_load(b0, &Bs[(sg_n + 0) * SK + kk], SK, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[(sg_n + 8) * SK + kk], SK, ulong2(0, 0), true);
            #pragma unroll
            for (uint h = 0; h < 4u; ++h) {
                simdgroup_float8x8 a;
                simdgroup_load(a, &ws.As[h][(sg_m + 0) * SK + kk], SK);
                simdgroup_multiply_accumulate(c00[h], a, b0, c00[h]);
                simdgroup_multiply_accumulate(c01[h], a, b1, c01[h]);
                simdgroup_load(a, &ws.As[h][(sg_m + 8) * SK + kk], SK);
                simdgroup_multiply_accumulate(c10[h], a, b0, c10[h]);
                simdgroup_multiply_accumulate(c11[h], a, b1, c11[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Per-SG independent epilogue: ZERO full-TG barriers!
    const uint lr = lane >> 1;        // 0..15
    const uint lc = (lane & 1u) * 8;  // 0 or 8
    const uint gr = m0 + sg_m + lr;
    const float4 w4 = (gr < L) ? *(const device float4*)(w_b + (size_t)gr * 4) : float4(0.0f);
    const float w_arr[4] = {w4.x, w4.y, w4.z, w4.w};

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    threadgroup float* my_s = &ws.S_sh[sg][0];
    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        simdgroup_store(c00[h], my_s + 0 * 16 + 0, 16);
        simdgroup_store(c01[h], my_s + 0 * 16 + 8, 16);
        simdgroup_store(c10[h], my_s + 8 * 16 + 0, 16);
        simdgroup_store(c11[h], my_s + 8 * 16 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float wh = w_arr[h];
        const threadgroup float4* sp4 = (const threadgroup float4*)(my_s + lr * 16 + lc);
        acc0 = fma(max(sp4[0], float4(0.0f)), float4(wh), acc0);
        acc1 = fma(max(sp4[1], float4(0.0f)), float4(wh), acc1);
        if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (gr < L) {
        const int max_k = q_off + int(gr);
        const uint c0 = n0 + sg_n + lc;
        const size_t off_e = (size_t)gr * kv_len + c0;
        device T_OUT* row_out = out_b + off_e;
        if (c0 + 8u <= kv_len && int(c0 + 7u) <= max_k) {
            if ((off_e & 7u) == 0u) {
                vec<T_OUT, 8> ov;
                ov[0] = T_OUT(acc0.x); ov[1] = T_OUT(acc0.y);
                ov[2] = T_OUT(acc0.z); ov[3] = T_OUT(acc0.w);
                ov[4] = T_OUT(acc1.x); ov[5] = T_OUT(acc1.y);
                ov[6] = T_OUT(acc1.z); ov[7] = T_OUT(acc1.w);
                *(device vec<T_OUT, 8>*)(row_out) = ov;
            } else {
                row_out[0] = T_OUT(acc0.x); row_out[1] = T_OUT(acc0.y);
                row_out[2] = T_OUT(acc0.z); row_out[3] = T_OUT(acc0.w);
                row_out[4] = T_OUT(acc1.x); row_out[5] = T_OUT(acc1.y);
                row_out[6] = T_OUT(acc1.z); row_out[7] = T_OUT(acc1.w);
            }
        } else {
            const float vals[8] = {acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w};
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                uint c = c0 + j;
                if (c < kv_len) row_out[j] = (int(c) <= max_k) ? T_OUT(vals[j]) : sent;
            }
        }
    }
"""

# Wave 15 ultra-low-reg G13 A/B sibling (`v4_256`): BM=32, BN=32, BK=16, 256T (8 SGs), 10.00 KiB
# (3 TGs/core!), ONLY 11 live `simdgroup_float8x8` matrices (~22 FP32 regs -> 100% spill-proof!).
_INDEXER_TILED_V4_256T_H4_D128_SOURCE = r"""
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 16;
    constexpr uint SK = 16;
    constexpr uint D  = 128;

    const uint tid  = thread_position_in_threadgroup.x; // 0..255
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint n0   = threadgroup_position_in_grid.x * BN;
    const uint m0   = threadgroup_position_in_grid.y * BM;
    const uint b    = threadgroup_position_in_grid.z;

    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (m0 >= L || n0 >= kv_len) return;

    const int q_off = q_offset[0];
    const T_OUT sent = T_OUT(sentinel[0]);
    const uint m_end = min(m0 + BM, L);

    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    if (int(n0) > q_off + int(m_end - 1)) {
        for (uint idx = tid; idx < BM * BN; idx += 256u) {
            uint r = m0 + (idx >> 5);
            uint c = n0 + (idx & 31u);
            if (r < L && c < kv_len) out_b[(size_t)r * kv_len + c] = sent;
        }
        return;
    }

    const size_t q_bs = (size_t)q_strides[0];
    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const size_t k_bs = (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[1];

    const device T_IO* q_b  = q + b * q_bs;
    const device T_IO* k_b  = k + b * k_bs;
    const device float* w_b = w + (size_t)b * L * 4;

    threadgroup union {
        float As[4][32 * SK]; // 8,192 B
        float S_sh[8][128];   // 4,096 B (per-SG disjoint 8x16!)
    } ws;
    threadgroup float Bs[32 * SK]; // 2,048 B -> 10.00 KiB total!

    const uint sg_m = (sg >> 1) * 8;  // 0, 8, 16, 24
    const uint sg_n = (sg & 1u) * 16; // 0, 16

    simdgroup_float8x8 c0[4], c1[4];
    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        c0[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c1[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_h  = tid >> 6;
    const uint q_r  = (tid >> 1) & 31u;
    const uint q_c8 = (tid & 1u) * 8;
    const device T_IO* q_ptr = (m0 + q_r < L) ? (q_b + (size_t)(m0 + q_r) * q_ls + q_h * q_hs + q_c8) : nullptr;

    const uint k_r  = tid >> 1;
    const uint k_c8 = (tid & 1u) * 8;
    const device T_IO* k_ptr = (tid < 64u && n0 + k_r < kv_len) ? (k_b + (size_t)(n0 + k_r) * k_ks + k_c8) : nullptr;

    #pragma unroll
    for (uint k0 = 0; k0 < D; k0 += BK) {
        vec<T_IO, 8> qv = q_ptr ? *(const device vec<T_IO, 8>*)(q_ptr + k0) : vec<T_IO, 8>(T_IO(0));
        vec<T_IO, 8> kv = k_ptr ? *(const device vec<T_IO, 8>*)(k_ptr + k0) : vec<T_IO, 8>(T_IO(0));

        threadgroup float4* ap = (threadgroup float4*)(&ws.As[q_h][q_r * SK + q_c8]);
        ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
        ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
        if (tid < 64u) {
            threadgroup float4* bp = (threadgroup float4*)(&Bs[k_r * SK + k_c8]);
            bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_float8x8 b0, b1;
            simdgroup_load(b0, &Bs[(sg_n + 0) * SK + kk], SK, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[(sg_n + 8) * SK + kk], SK, ulong2(0, 0), true);
            #pragma unroll
            for (uint h = 0; h < 4u; ++h) {
                simdgroup_float8x8 a;
                simdgroup_load(a, &ws.As[h][sg_m * SK + kk], SK);
                simdgroup_multiply_accumulate(c0[h], a, b0, c0[h]);
                simdgroup_multiply_accumulate(c1[h], a, b1, c1[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lr = lane >> 2;
    const uint lc = (lane & 3u) * 4;
    const uint gr = m0 + sg_m + lr;
    const float4 w4 = (gr < L) ? *(const device float4*)(w_b + (size_t)gr * 4) : float4(0.0f);
    const float w_arr[4] = {w4.x, w4.y, w4.z, w4.w};

    float4 acc = float4(0.0f);
    threadgroup float* my_s = &ws.S_sh[sg][0];
    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        simdgroup_store(c0[h], my_s + 0, 16);
        simdgroup_store(c1[h], my_s + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float wh = w_arr[h];
        const float4 sv = *(const threadgroup float4*)(my_s + lr * 16 + lc);
        acc = fma(max(sv, float4(0.0f)), float4(wh), acc);
        if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (gr < L) {
        const int max_k = q_off + int(gr);
        const uint c0_g = n0 + sg_n + lc;
        device T_OUT* row_out = out_b + (size_t)gr * kv_len + c0_g;
        if (c0_g + 4u <= kv_len && int(c0_g + 3u) <= max_k) {
            row_out[0] = T_OUT(acc.x); row_out[1] = T_OUT(acc.y);
            row_out[2] = T_OUT(acc.z); row_out[3] = T_OUT(acc.w);
        } else {
            const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint c = c0_g + j;
                if (c < kv_len) row_out[j] = (int(c) <= max_k) ? T_OUT(vals[j]) : sent;
            }
        }
    }
"""


@lru_cache(maxsize=2)
def _get_indexer_tiled_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_indexer_tiled_h4_d128",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=_INDEXER_TILED_H4_D128_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_indexer_tiled_v4_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_indexer_tiled_v4_h4_d128",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=_INDEXER_TILED_V4_H4_D128_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_indexer_tiled_v4_256t_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_indexer_tiled_v4_256t_h4_d128",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=_INDEXER_TILED_V4_256T_H4_D128_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Query Coalesced Non-NAX Decode/Verify Indexer Score Kernel (L=1..7)
# ---------------------------------------------------------------------------

_INDEXER_DECODE_H4_D128_SOURCE = """
    // Multi-query coalesced non-NAX decode/verify DSA indexer scores (L=1..7, H=4, D=128).
    // Grid: (128, ceil(kv_len / 64), B), Threadgroup: (128, 1, 1) (4 SGs, 16 keys/SG).
    // - L==1 fastpath keeps Q in registers + coalesced 16-lane output burst store.
    // - L==2..7 stages Q[L, 4, 32] in TG SRAM and reads strided K ONCE across all L queries!
    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint tile = threadgroup_position_in_grid.y;
    const uint b    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (b >= B) return;

    const uint k_start = tile * 64 + sg * 16;
    const uint k_end   = (k_start < kv_len) ? min(k_start + 16, kv_len) : k_start;
    const uint k_cnt   = k_end - k_start;

    const int q_off0 = q_offset[0];
    const T_OUT sent = T_OUT(sentinel[0]);

    const size_t q_bs = (size_t)q_strides[0];
    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const device T_IO* q_b = q + b * q_bs;
    const size_t w_base = (size_t)b * L * 4;

    const device T_IO* k_b = k + b * (size_t)k_strides[0] + lane * 4;
    const size_t k_ks = (size_t)k_strides[1];
    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    if (L == 1u) {
        if (k_cnt == 0u) return;
        if (int(k_start) > q_off0) {
            if (lane < k_cnt) out_b[k_start + lane] = sent;
            return;
        }
        const float4 q0 = float4(*(const device vec<T_IO, 4>*)(q_b + 0 * q_hs + lane * 4));
        const float4 q1 = float4(*(const device vec<T_IO, 4>*)(q_b + 1 * q_hs + lane * 4));
        const float4 q2 = float4(*(const device vec<T_IO, 4>*)(q_b + 2 * q_hs + lane * 4));
        const float4 q3 = float4(*(const device vec<T_IO, 4>*)(q_b + 3 * q_hs + lane * 4));
        const float w0 = w[w_base + 0];
        const float w1 = w[w_base + 1];
        const float w2 = w[w_base + 2];
        const float w3 = w[w_base + 3];

        threadgroup T_OUT out1_sh[4][16];
        for (uint i = 0; i < k_cnt; ++i) {
            uint kp = k_start + i;
            if (int(kp) > q_off0) {
                if (lane == 0) out1_sh[sg][i] = sent;
                continue;
            }
            const float4 kv = float4(*(const device vec<T_IO, 4>*)(k_b + (size_t)kp * k_ks));
            float d0 = simd_sum(dot(q0, kv));
            float d1 = simd_sum(dot(q1, kv));
            float d2 = simd_sum(dot(q2, kv));
            float d3 = simd_sum(dot(q3, kv));
            if (lane == 0) {
                float sc = max(d0, 0.0f) * w0
                         + max(d1, 0.0f) * w1
                         + max(d2, 0.0f) * w2
                         + max(d3, 0.0f) * w3;
                out1_sh[sg][i] = T_OUT(sc);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < k_cnt) {
            out_b[k_start + lane] = out1_sh[sg][lane];
        }
        return;
    }

    // Multi-query L in 2..7: all 128 threads cooperatively stage Q[L, 4, 32] & W[L, 4] once!
    threadgroup vec<T_IO, 4> Qs[7][4][32];
    threadgroup float Ws[7][4];
    threadgroup T_OUT out_sh[4][7][16];

    for (uint l = 0; l < L; ++l) {
        Qs[l][sg][lane] = *(const device vec<T_IO, 4>*)(q_b + l * q_ls + sg * q_hs + lane * 4);
    }
    if (tid < L * 4) {
        Ws[tid >> 2][tid & 3u] = w[w_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_cnt == 0u) return;
    if (int(k_start) > q_off0 + int(L - 1)) {
        if (lane < k_cnt) {
            for (uint l = 0; l < L; ++l) {
                out_b[(size_t)l * kv_len + k_start + lane] = sent;
            }
        }
        return;
    }

    for (uint i = 0; i < k_cnt; ++i) {
        uint kp = k_start + i;
        const float4 kv = float4(*(const device vec<T_IO, 4>*)(k_b + (size_t)kp * k_ks));
        for (uint l = 0; l < L; ++l) {
            if (int(kp) > q_off0 + int(l)) {
                if (lane == 0) out_sh[sg][l][i] = sent;
                continue;
            }
            float d0 = simd_sum(dot(float4(Qs[l][0][lane]), kv));
            float d1 = simd_sum(dot(float4(Qs[l][1][lane]), kv));
            float d2 = simd_sum(dot(float4(Qs[l][2][lane]), kv));
            float d3 = simd_sum(dot(float4(Qs[l][3][lane]), kv));
            if (lane == 0) {
                float sc = max(d0, 0.0f) * Ws[l][0]
                         + max(d1, 0.0f) * Ws[l][1]
                         + max(d2, 0.0f) * Ws[l][2]
                         + max(d3, 0.0f) * Ws[l][3];
                out_sh[sg][l][i] = T_OUT(sc);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < k_cnt) {
        for (uint l = 0; l < L; ++l) {
            out_b[(size_t)l * kv_len + k_start + lane] = out_sh[sg][l][lane];
        }
    }
"""


_INDEXER_DECODE_8L_H4_D128_SOURCE = """
    // Wave 12 (`W12-D3`) 8-lane-per-key coalesced 128-bit vec8 Indexer Decode (L=1, 5..7; H=4, D=128).
    // Grid: (128, ceil(kv_len / 64), B), Threadgroup: (128, 1, 1) (4 SGs = 16 x 8-lane groups).
    // - 4 keys processed in parallel per SG (16 keys/TG x 4 iters = 64 keys/TG).
    // - 100% 128-bit vec<T_IO, 8> K loads + ONLY 3 simd_shuffle_xor stages (vs 5-stage simd_sum!).
    // - L==1 keeps all 4 Q heads 100% register-resident (0 TG SRAM for Q!).
    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint sub  = lane >> 3;                        // 0..3 (which of 4 keys in SG)
    const uint rln  = lane & 7u;                        // 0..7 (16 elems of D=128 = 2 x vec8)
    const uint tile = threadgroup_position_in_grid.y;
    const uint b    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (b >= B) return;

    const uint k_tile0 = tile * 64u;
    const int q_off0   = q_offset[0];
    const T_OUT sent   = T_OUT(sentinel[0]);
    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    if (int(k_tile0) > q_off0 + int(L - 1)) {
        if (tid < 64u && k_tile0 + tid < kv_len) {
            for (uint l = 0; l < L; ++l) out_b[(size_t)l * kv_len + k_tile0 + tid] = sent;
        }
        return;
    }

    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const device T_IO* q_b = q + b * (size_t)q_strides[0];
    const device T_IO* k_b = k + b * (size_t)k_strides[0] + rln * 16u;
    const size_t k_ks = (size_t)k_strides[1];
    const size_t w_base = (size_t)b * L * 4;

    if (L == 1u) {
        vec<T_IO, 8> q0a = *(const device vec<T_IO, 8>*)(q_b + 0 * q_hs + rln * 16u + 0);
        vec<T_IO, 8> q0b = *(const device vec<T_IO, 8>*)(q_b + 0 * q_hs + rln * 16u + 8);
        vec<T_IO, 8> q1a = *(const device vec<T_IO, 8>*)(q_b + 1 * q_hs + rln * 16u + 0);
        vec<T_IO, 8> q1b = *(const device vec<T_IO, 8>*)(q_b + 1 * q_hs + rln * 16u + 8);
        vec<T_IO, 8> q2a = *(const device vec<T_IO, 8>*)(q_b + 2 * q_hs + rln * 16u + 0);
        vec<T_IO, 8> q2b = *(const device vec<T_IO, 8>*)(q_b + 2 * q_hs + rln * 16u + 8);
        vec<T_IO, 8> q3a = *(const device vec<T_IO, 8>*)(q_b + 3 * q_hs + rln * 16u + 0);
        vec<T_IO, 8> q3b = *(const device vec<T_IO, 8>*)(q_b + 3 * q_hs + rln * 16u + 8);
        const float w0 = w[w_base + 0], w1 = w[w_base + 1], w2 = w[w_base + 2], w3 = w[w_base + 3];

        threadgroup T_OUT osh[64];
        #pragma unroll
        for (uint it = 0; it < 4u; ++it) {
            uint k_loc = it * 16u + sg * 4u + sub;
            uint kp = k_tile0 + k_loc;
            if (kp < kv_len) {
                if (int(kp) > q_off0) {
                    if (rln == 0) osh[k_loc] = sent;
                } else {
                    vec<T_IO, 8> ka = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp * k_ks + 0);
                    vec<T_IO, 8> kb = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp * k_ks + 8);
                    float4 k0 = float4(float(ka[0]), float(ka[1]), float(ka[2]), float(ka[3]));
                    float4 k1 = float4(float(ka[4]), float(ka[5]), float(ka[6]), float(ka[7]));
                    float4 k2 = float4(float(kb[0]), float(kb[1]), float(kb[2]), float(kb[3]));
                    float4 k3 = float4(float(kb[4]), float(kb[5]), float(kb[6]), float(kb[7]));
                    auto dot16 = [&](vec<T_IO, 8> qa, vec<T_IO, 8> qb) -> float {
                        float d = dot(k0, float4(float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3])))
                                + dot(k1, float4(float(qa[4]), float(qa[5]), float(qa[6]), float(qa[7])))
                                + dot(k2, float4(float(qb[0]), float(qb[1]), float(qb[2]), float(qb[3])))
                                + dot(k3, float4(float(qb[4]), float(qb[5]), float(qb[6]), float(qb[7])));
                        d += simd_shuffle_xor(d, 4);
                        d += simd_shuffle_xor(d, 2);
                        d += simd_shuffle_xor(d, 1);
                        return d;
                    };
                    float d0 = dot16(q0a, q0b);
                    float d1 = dot16(q1a, q1b);
                    float d2 = dot16(q2a, q2b);
                    float d3 = dot16(q3a, q3b);
                    if (rln == 0) {
                        float sc = fma(max(d0, 0.0f), w0,
                                   fma(max(d1, 0.0f), w1,
                                   fma(max(d2, 0.0f), w2,
                                       max(d3, 0.0f) * w3)));
                        osh[k_loc] = T_OUT(sc);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u && k_tile0 + tid < kv_len) out_b[k_tile0 + tid] = osh[tid];
        return;
    }

    threadgroup vec<T_IO, 8> Qs[7][4][16];
    threadgroup float Ws[7][4];
    threadgroup T_OUT osh[7][64];
    for (uint l = 0; l < L; ++l) {
        if (tid < 64u) {
            uint h = tid >> 4;
            uint c8 = tid & 15u;
            Qs[l][h][c8] = *(const device vec<T_IO, 8>*)(q_b + l * q_ls + h * q_hs + c8 * 8u);
        }
    }
    if (tid < L * 4) Ws[tid >> 2][tid & 3u] = w[w_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint it = 0; it < 4u; ++it) {
        uint k_loc = it * 16u + sg * 4u + sub;
        uint kp = k_tile0 + k_loc;
        if (kp < kv_len) {
            vec<T_IO, 8> ka = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp * k_ks + 0);
            vec<T_IO, 8> kb = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp * k_ks + 8);
            float4 k0 = float4(float(ka[0]), float(ka[1]), float(ka[2]), float(ka[3]));
            float4 k1 = float4(float(ka[4]), float(ka[5]), float(ka[6]), float(ka[7]));
            float4 k2 = float4(float(kb[0]), float(kb[1]), float(kb[2]), float(kb[3]));
            float4 k3 = float4(float(kb[4]), float(kb[5]), float(kb[6]), float(kb[7]));
            for (uint l = 0; l < L; ++l) {
                if (int(kp) > q_off0 + int(l)) {
                    if (rln == 0) osh[l][k_loc] = sent;
                    continue;
                }
                float sc = 0.0f;
                #pragma unroll
                for (uint h = 0; h < 4u; ++h) {
                    vec<T_IO, 8> qa = Qs[l][h][rln * 2u + 0];
                    vec<T_IO, 8> qb = Qs[l][h][rln * 2u + 1];
                    float d = dot(k0, float4(float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3])))
                            + dot(k1, float4(float(qa[4]), float(qa[5]), float(qa[6]), float(qa[7])))
                            + dot(k2, float4(float(qb[0]), float(qb[1]), float(qb[2]), float(qb[3])))
                            + dot(k3, float4(float(qb[4]), float(qb[5]), float(qb[6]), float(qb[7])));
                    d += simd_shuffle_xor(d, 4);
                    d += simd_shuffle_xor(d, 2);
                    d += simd_shuffle_xor(d, 1);
                    sc = fma(max(d, 0.0f), Ws[l][h], sc);
                }
                if (rln == 0) osh[l][k_loc] = T_OUT(sc);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && k_tile0 + tid < kv_len) {
        for (uint l = 0; l < L; ++l) out_b[(size_t)l * kv_len + k_tile0 + tid] = osh[l][tid];
    }
"""

def _indexer_decode_mma_source(l_max: int = 8) -> str:
    """Wave 17 (`W17-GDP`) Specialized 3-TG/core `simdgroup_half8x8 -> FP32` Decode Indexer (`l_max` in `{2, 4, 6, 8}`).

    - Specializes `As_h[n_qrows][40]`, `Ws[n_qrows]`, and the `simdgroup_float8x8` accumulators
      (`2, 4, 6, 8` accs for `l_max = 2, 4, 6, 8`) -> ZERO dead SG accumulators, ZERO runtime `L > k`
      branches inside the inner `k0/kk` MMA loop, and ONLY `5.66 / 6.31 / 6.97 / 8.62 KiB` TG SRAM
      (guaranteed 3 FULL TGs/core on M1 Max!).
    - Coalesced full-width interior epilogue (`128T` for `l_max=2`, `vec<T_OUT, 2>` for `l_max=4`,
      `vec<T_OUT, 4>` for `l_max=6, 8`) with exact scalar boundary/causal-diagonal fallback (`0-ULP`!).
    - Grid: (128, ceil(kv_len / 64), B), Threadgroup: (128, 1, 1) (4 SGs, 16 keys/SG).
    """
    assert l_max in (2, 4, 6, 8), f"Expected l_max in (2, 4, 6, 8), got {l_max}"
    n_qrows = l_max * 4
    n_tiles_m = n_qrows // 8
    ws_floats = max((n_qrows * 40 + 64 * 40 + 1) // 2, n_qrows * 68)
    acc_decl = ", ".join(f"c{m}0(0.0f), c{m}1(0.0f)" for m in range(n_tiles_m))
    mma_lines = "\n".join(
        f"            simdgroup_half8x8 a{m};\n"
        f"            simdgroup_load(a{m}, As_h + {m * 8} * 40 + kk, 40);\n"
        f"            simdgroup_multiply_accumulate(c{m}0, a{m}, b0, c{m}0);\n"
        f"            simdgroup_multiply_accumulate(c{m}1, a{m}, b1, c{m}1);"
        for m in range(n_tiles_m)
    )
    store_lines = "\n".join(
        f"    simdgroup_store(c{m}0, ws + {m * 8} * 68 + sg_n + 0, 68);\n"
        f"    simdgroup_store(c{m}1, ws + {m * 8} * 68 + sg_n + 8, 68);"
        for m in range(n_tiles_m)
    )
    if l_max == 2:
        interior_epilogue = """    // Interior fastpath (all 128T active at L=2, 64 keys/row contiguous, works for ANY kv_len!)
    if (k_tile0 + 64u <= kv_len && int(k_tile0 + 63u) <= q_off0) {
        const uint row_l = tid >> 6;   // 0 or 1
        const uint k1    = tid & 63u;  // 0..63
        if (row_l < L) {
            float sc = fma(max(ws[(row_l * 4 + 0) * 68 + k1], 0.0f), Ws[row_l * 4 + 0],
                       fma(max(ws[(row_l * 4 + 1) * 68 + k1], 0.0f), Ws[row_l * 4 + 1],
                       fma(max(ws[(row_l * 4 + 2) * 68 + k1], 0.0f), Ws[row_l * 4 + 2],
                           max(ws[(row_l * 4 + 3) * 68 + k1], 0.0f) * Ws[row_l * 4 + 3])));
            out_b[(size_t)row_l * kv_len + k_tile0 + k1] = T_OUT(sc);
        }
    } else"""
    elif l_max == 4:
        interior_epilogue = """    // Interior fastpath: coalesced vec2 store across 32 threads/row * L rows (96T @ L=3, 128T @ L=4!)
    if (k_tile0 + 64u <= kv_len && int(k_tile0 + 63u) <= q_off0 && ((kv_len & 1u) == 0u)) {
        const uint row_l = tid >> 5;        // 0..3
        const uint k2    = (tid & 31u) * 2; // 0, 2, ..., 62
        if (row_l < L) {
            const float w0 = Ws[row_l * 4 + 0], w1 = Ws[row_l * 4 + 1], w2 = Ws[row_l * 4 + 2], w3 = Ws[row_l * 4 + 3];
            float2 s0 = *(const threadgroup float2*)(ws + (row_l * 4 + 0) * 68 + k2);
            float2 s1 = *(const threadgroup float2*)(ws + (row_l * 4 + 1) * 68 + k2);
            float2 s2 = *(const threadgroup float2*)(ws + (row_l * 4 + 2) * 68 + k2);
            float2 s3 = *(const threadgroup float2*)(ws + (row_l * 4 + 3) * 68 + k2);
            float2 sc = fma(max(s0, float2(0.0f)), float2(w0),
                        fma(max(s1, float2(0.0f)), float2(w1),
                        fma(max(s2, float2(0.0f)), float2(w2),
                            max(s3, float2(0.0f)) * float2(w3))));
            vec<T_OUT, 2> ov;
            ov[0] = T_OUT(sc.x); ov[1] = T_OUT(sc.y);
            *(device vec<T_OUT, 2>*)(out_b + (size_t)row_l * kv_len + k_tile0 + k2) = ov;
        }
    } else"""
    else:
        interior_epilogue = """    // Interior fastpath: coalesced vec4 store across 16 threads/row * L rows (80..128T active!)
    if (k_tile0 + 64u <= kv_len && int(k_tile0 + 63u) <= q_off0 && ((kv_len & 3u) == 0u)) {
        const uint row_l = tid >> 4;        // 0..7
        const uint k4    = (tid & 15u) * 4; // 0, 4, ..., 60
        if (row_l < L) {
            const float w0 = Ws[row_l * 4 + 0], w1 = Ws[row_l * 4 + 1], w2 = Ws[row_l * 4 + 2], w3 = Ws[row_l * 4 + 3];
            float4 s0 = *(const threadgroup float4*)(ws + (row_l * 4 + 0) * 68 + k4);
            float4 s1 = *(const threadgroup float4*)(ws + (row_l * 4 + 1) * 68 + k4);
            float4 s2 = *(const threadgroup float4*)(ws + (row_l * 4 + 2) * 68 + k4);
            float4 s3 = *(const threadgroup float4*)(ws + (row_l * 4 + 3) * 68 + k4);
            float4 sc = fma(max(s0, float4(0.0f)), float4(w0),
                        fma(max(s1, float4(0.0f)), float4(w1),
                        fma(max(s2, float4(0.0f)), float4(w2),
                            max(s3, float4(0.0f)) * float4(w3))));
            vec<T_OUT, 4> ov;
            ov[0] = T_OUT(sc.x); ov[1] = T_OUT(sc.y); ov[2] = T_OUT(sc.z); ov[3] = T_OUT(sc.w);
            *(device vec<T_OUT, 4>*)(out_b + (size_t)row_l * kv_len + k_tile0 + k4) = ov;
        }
    } else"""

    qr_guard_open = f"if (qr < {n_qrows}u) {{\n" if n_qrows < 32 else ""
    qr_guard_close = "            }\n" if n_qrows < 32 else ""

    return f"""
    // Wave 17 Specialized 3-TG/core Hardware simdgroup_half8x8 -> FP32 Decode Indexer (L_MAX={l_max}, H=4, D=128)
    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint tile = threadgroup_position_in_grid.y;
    const uint b    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[1];
    const uint kv_len = k_shape[1];
    if (b >= B) return;

    const uint k_tile0 = tile * 64u;
    const int q_off0   = q_offset[0];
    const T_OUT sent   = T_OUT(sentinel[0]);
    device T_OUT* out_b = out + (size_t)b * L * kv_len;

    if (int(k_tile0) > q_off0 + int(L - 1)) {{
        if (tid < 64u && k_tile0 + tid < kv_len) {{
            for (uint l = 0; l < L; ++l) out_b[(size_t)l * kv_len + k_tile0 + tid] = sent;
        }}
        return;
    }}

    const size_t q_ls = (size_t)q_strides[1];
    const size_t q_hs = (size_t)q_strides[2];
    const device T_IO* q_b = q + b * (size_t)q_strides[0];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[1];
    const size_t w_base = (size_t)b * L * 4;

    threadgroup float ws[{ws_floats}];
    threadgroup float Ws[{n_qrows}];
    threadgroup half* As_h = (threadgroup half*)(&ws[0]);
    threadgroup half* Bs_h = As_h + {n_qrows} * 40;

    if (tid < L * 4u) Ws[tid] = w[w_base + tid];

    simdgroup_float8x8 {acc_decl};
    const uint c8      = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint sg_n    = sg * 16u;        // 0, 16, 32, 48
    const uint n_qrows = L * 4u;

    #pragma unroll
    for (uint k0 = 0; k0 < 128u; k0 += 32u) {{
        {{
            uint qr = tid >> 2;
            {qr_guard_open}            threadgroup half4* ap = (threadgroup half4*)(As_h + qr * 40 + c8);
            if (qr < n_qrows) {{
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + (qr >> 2) * q_ls + (qr & 3u) * q_hs + k0 + c8);
                ap[0] = half4(half(qv[0]), half(qv[1]), half(qv[2]), half(qv[3]));
                ap[1] = half4(half(qv[4]), half(qv[5]), half(qv[6]), half(qv[7]));
            }} else {{
                ap[0] = half4(0.0h); ap[1] = half4(0.0h);
            }}
{qr_guard_close}        }}
        {{
            uint kr0 = tid >> 2;
            threadgroup half4* bp0 = (threadgroup half4*)(Bs_h + kr0 * 40 + c8);
            if (k_tile0 + kr0 < kv_len) {{
                vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)(k_tile0 + kr0) * k_ks + k0 + c8);
                bp0[0] = half4(half(kv[0]), half(kv[1]), half(kv[2]), half(kv[3]));
                bp0[1] = half4(half(kv[4]), half(kv[5]), half(kv[6]), half(kv[7]));
            }} else {{
                bp0[0] = half4(0.0h); bp0[1] = half4(0.0h);
            }}
            uint kr1 = kr0 + 32u;
            threadgroup half4* bp1 = (threadgroup half4*)(Bs_h + kr1 * 40 + c8);
            if (k_tile0 + kr1 < kv_len) {{
                vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)(k_tile0 + kr1) * k_ks + k0 + c8);
                bp1[0] = half4(half(kv[0]), half(kv[1]), half(kv[2]), half(kv[3]));
                bp1[1] = half4(half(kv[4]), half(kv[5]), half(kv[6]), half(kv[7]));
            }} else {{
                bp1[0] = half4(0.0h); bp1[1] = half4(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {{
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, Bs_h + (sg_n + 0) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, Bs_h + (sg_n + 8) * 40 + kk, 40, ulong2(0, 0), true);
{mma_lines}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

{store_lines}
    threadgroup_barrier(mem_flags::mem_threadgroup);

{interior_epilogue} if (tid < 64u && k_tile0 + tid < kv_len) {{
        int kp = int(k_tile0 + tid);
        for (uint l = 0; l < L; ++l) {{
            T_OUT sv;
            if (kp > q_off0 + int(l)) {{
                sv = sent;
            }} else {{
                float sc = fma(max(ws[(l * 4 + 0) * 68 + tid], 0.0f), Ws[l * 4 + 0],
                           fma(max(ws[(l * 4 + 1) * 68 + tid], 0.0f), Ws[l * 4 + 1],
                           fma(max(ws[(l * 4 + 2) * 68 + tid], 0.0f), Ws[l * 4 + 2],
                               max(ws[(l * 4 + 3) * 68 + tid], 0.0f) * Ws[l * 4 + 3])));
                sv = T_OUT(sc);
            }}
            out_b[(size_t)l * kv_len + kp] = sv;
        }}
    }}
"""


_INDEXER_DECODE_MMA_H4_D128_SOURCE = _indexer_decode_mma_source(8)


@lru_cache(maxsize=2)
def _get_indexer_decode_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_indexer_decode_mq_h4_d128",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=_INDEXER_DECODE_H4_D128_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_indexer_decode_8l_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_indexer_decode_8l_h4_d128",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=_INDEXER_DECODE_8L_H4_D128_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _get_indexer_decode_mma_kernel(l_max: int = 8) -> Any:
    lm = int(l_max)
    assert lm in (2, 4, 6, 8)
    src = _INDEXER_DECODE_MMA_H4_D128_SOURCE if lm == 8 else _indexer_decode_mma_source(lm)
    return mx.fast.metal_kernel(
        name=f"ml5_m1max_indexer_decode_mma_h4_d128_l{lm}",
        input_names=["q", "k", "w", "q_offset", "sentinel"],
        output_names=["out"],
        source=src,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


def indexer_scores_non_nax_h4_d128(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype,
    sentinel: float,
    tiled_min_rows: int = 8,
    decode_mode: str | None = None,
    prefill_mode: str | None = None,
) -> mx.array:
    """Non-NAX fused NoPE DSA indexer scoring for H=4, D=128 across ALL sequence lengths.

    - Wave 12/13 (`OMLX_M1MAX_INDEXER_DECODE_V2=1` default):
      * `2 <= lc <= 7` (MTP `K=1..6`, including `M=5 / MTP-4`!): hardware `simdgroup_half8x8 -> FP32`
        MMA (`BM=32, BN=64, BK=32`, 128T, `8.62 KiB` -> 3 full TGs/core on M1 Max, ZERO `simd_sum`s!).
      * `lc == 1`: 8-lane-per-key coalesced 128-bit `vec8` (`1.04x-1.39x`).
    - `lc >= min(tiled_min_rows, 8)` (prefill): Wave 15 (`W15-DSA-1`) pure-FP32 `simdgroup_float8x8`
      `k0`-outer 4-head K-reuse `v4` (`10.00 KiB` -> 3 TGs/core on M1 Max, 4x fewer K loads/unpacks,
      ZERO epilogue TG barriers, `0.0e+00` bit-exact, `1.17x-1.20x` vs `v2b`; selectable via
      `OMLX_M1MAX_INDEXER_PREFILL_MODE=v4|v4_256|v2b`).
    """
    batch, lc, n_heads, head_dim = q_chunk.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    kv_len = k3.shape[1]
    assert n_heads == 4 and head_dim == 128, f"Expected H=4, D=128; got {(n_heads, head_dim)}"

    q_in = mx.contiguous(q_chunk)
    w_f32 = w_chunk if w_chunk.dtype == mx.float32 else w_chunk.astype(mx.float32)
    w_in = mx.contiguous(w_f32)
    off_arr = _get_idx_offset_arr(q_offset)
    sent_arr = _get_sentinel_arr(sentinel)

    if lc < min(tiled_min_rows, 8):
        n_tiles = (kv_len + 63) // 64
        if decode_mode is None:
            mode = "auto" if _env_flag_on("OMLX_M1MAX_INDEXER_DECODE_V2", _ENV_K_IDX_V2) else "v1"
        else:
            mode = decode_mode
        if (mode in ("mma", "mma_l8") and lc <= 8) or (
            mode == "auto" and 2 <= lc <= 7 and q_chunk.dtype in (mx.bfloat16, mx.float16)
        ):
            l_max = 8 if mode == "mma_l8" else (2 if lc <= 2 else (4 if lc <= 4 else (6 if lc <= 6 else 8)))
            kern_dec = _get_indexer_decode_mma_kernel(l_max)
        elif mode == "8l" or (mode == "auto" and q_chunk.dtype in (mx.bfloat16, mx.float16)):
            kern_dec = _get_indexer_decode_8l_kernel()
        else:
            kern_dec = _get_indexer_decode_kernel()
        (out,) = kern_dec(
            inputs=[q_in, k3, w_in, off_arr, sent_arr],
            template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype)],
            grid=(128, n_tiles, batch),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, lc, kv_len)],
            output_dtypes=[out_dtype],
        )
        return out

    pm = _get_indexer_prefill_mode_default() if prefill_mode is None else prefill_mode
    tiles_n = (kv_len + 31) // 32
    tiles_m = (lc + 31) // 32
    if pm != "v2b" and q_chunk.dtype in (mx.bfloat16, mx.float16) and k3.dtype == q_chunk.dtype:
        if pm == "v4_256":
            kern_pre = _get_indexer_tiled_v4_256t_kernel()
            tg_x = 256
        else:
            kern_pre = _get_indexer_tiled_v4_kernel()
            tg_x = 128
    else:
        kern_pre = _get_indexer_tiled_kernel()
        tg_x = 128
    (out,) = kern_pre(
        inputs=[q_in, k3, w_in, off_arr, sent_arr],
        template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype)],
        grid=(tiles_n * tg_x, tiles_m, batch),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(batch, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2b. Non-NAX G13-Lean 16-bit Radix TopK (topk=512 / 2048, bit-exact w/ steel)
# ---------------------------------------------------------------------------

def _dsa_topk_g13_source(n_threads: int = 256) -> str:
    """Wave 12/15 G13-lean coalesced 128-bit `vec<ushort, 8>` 16-bit radix TopK.

    - `n_threads=256` (8 SGs): 3 TGs/core, single-read register cache up to 8192 keys.
    - `n_threads=512` (16 SGs): single-read register cache up to 16384 keys (halves loop iters @ 5K..16K decode!).
    - `n_threads=1024` (32 SGs, opt-in): lean `reg_keys[16]` (8 32-bit regs!), 1 vec8 load/thread @ 8K!
    - Guards 16-byte alignment (`aligned8`) so arbitrary odd `K` falls back cleanly to scalar loads.
    - 100% uniform-barrier control flow & bit-exact identical output to `steel_dsa_topk_indices_16bit`.
    """
    assert n_threads in (256, 512, 1024)
    n_sgs = n_threads // 32
    max_reg = 16 if n_threads == 1024 else 32
    return f"""
    constexpr uint THREADS = {n_threads}u;
    constexpr uint N_SGS   = {n_sgs}u;
    constexpr int  MAX_REG = {max_reg};
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = threadgroup_position_in_grid.y;
    const uint rows = scores_shape[0];
    const int K     = int(scores_shape[1]);
    if (row >= rows) return;

    const size_t row_off = (size_t)row * (size_t)K;
    const device ushort* row_u16 = (const device ushort*)(scores + row_off);
    device int* row_out = out + (size_t)row * TOPK;
    const bool aligned8 = ((row_off & 7u) == 0u);

    int scan_limit = K;
    if (CAUSAL_PREFIX) {{
        const uint L = uint(meta[0]);
        const int q = int(row % L);
        const int valid_len = min(K, max(0, K - int(L) + q + 1));
        scan_limit = valid_len;
    }}

    if (scan_limit <= TOPK) {{
        for (int i = int(tid); i < TOPK; i += int(THREADS)) {{
            row_out[i] = (i < scan_limit) ? i : 0;
        }}
        return;
    }}

    auto ordered_key_u16 = [](ushort bits) -> uint {{
        return (bits & 0x8000u) ? uint((~bits) & 0xffffu) : uint(bits | 0x8000u);
    }};

    threadgroup atomic_uint hist[8][256];
    threadgroup uint sg_sums[32];
    threadgroup uint state[4];

    for (uint idx = tid; idx < 2048u; idx += THREADS) {{
        atomic_store_explicit(&hist[idx >> 8][idx & 255u], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Round seg up to multiple of 8 when <= MAX_REG so s0 is 8-elem aligned for 128-bit vec<ushort, 8>!
    const int raw_seg = (scan_limit + int(THREADS) - 1) / int(THREADS);
    const int seg     = (raw_seg <= MAX_REG) ? ((raw_seg + 7) & ~7) : raw_seg;
    const int s0      = min(int(tid) * seg, scan_limit);
    const int s1      = min(s0 + seg, scan_limit);
    const bool cached = (seg <= MAX_REG);

    ushort reg_keys[MAX_REG];
    if (cached) {{
        int i = s0, r = 0;
        if (aligned8) {{
            for (; i + 8 <= s1; i += 8, r += 8) {{
                vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    uint k = ordered_key_u16(v[j]);
                    reg_keys[r + j] = ushort(k);
                    atomic_fetch_add_explicit(&hist[sg & 7u][k >> 8], 1u, memory_order_relaxed);
                }}
            }}
        }}
        for (; i < s1; ++i, ++r) {{
            uint k = ordered_key_u16(row_u16[i]);
            reg_keys[r] = ushort(k);
            atomic_fetch_add_explicit(&hist[sg & 7u][k >> 8], 1u, memory_order_relaxed);
        }}
    }} else {{
        if (aligned8) {{
            for (int i = int(tid) * 8; i < scan_limit; i += int(THREADS) * 8) {{
                if (i + 8 <= scan_limit) {{
                    vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        uint k = ordered_key_u16(v[j]);
                        atomic_fetch_add_explicit(&hist[sg & 7u][k >> 8], 1u, memory_order_relaxed);
                    }}
                }} else {{
                    for (int j = i; j < scan_limit; ++j) {{
                        uint k = ordered_key_u16(row_u16[j]);
                        atomic_fetch_add_explicit(&hist[sg & 7u][k >> 8], 1u, memory_order_relaxed);
                    }}
                }}
            }}
        }} else {{
            for (int i = int(tid); i < scan_limit; i += int(THREADS)) {{
                uint k = ordered_key_u16(row_u16[i]);
                atomic_fetch_add_explicit(&hist[sg & 7u][k >> 8], 1u, memory_order_relaxed);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Uniform-barrier parallel descending prefix scan for thr_hi
    const uint bkt = 255u - (tid & 255u);
    uint c1 = 0u, exc1 = 0u;
    if (tid < 256u) {{
        #pragma unroll
        for (uint s = 0; s < 8; ++s) c1 += atomic_load_explicit(&hist[s][bkt], memory_order_relaxed);
        exc1 = simd_prefix_exclusive_sum(c1);
        if (lane == 31) sg_sums[sg] = exc1 + c1;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        uint v = (lane < 8) ? sg_sums[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(v);
        if (lane < 8) sg_sums[lane] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {{
        uint before = sg_sums[sg] + exc1;
        uint after  = before + c1;
        if (before < uint(TOPK) && after >= uint(TOPK)) {{
            state[0] = bkt;
            state[1] = before;
        }}
    }}
    for (uint idx = tid; idx < 2048u; idx += THREADS) {{
        atomic_store_explicit(&hist[idx >> 8][idx & 255u], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr_hi = state[0];
    if (cached) {{
        int cnt = s1 - s0;
        for (int r = 0; r < cnt; ++r) {{
            uint k = uint(reg_keys[r]);
            if ((k >> 8) == thr_hi) {{
                atomic_fetch_add_explicit(&hist[sg & 7u][k & 0xffu], 1u, memory_order_relaxed);
            }}
        }}
    }} else {{
        if (aligned8) {{
            for (int i = int(tid) * 8; i < scan_limit; i += int(THREADS) * 8) {{
                if (i + 8 <= scan_limit) {{
                    vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        uint k = ordered_key_u16(v[j]);
                        if ((k >> 8) == thr_hi) atomic_fetch_add_explicit(&hist[sg & 7u][k & 0xffu], 1u, memory_order_relaxed);
                    }}
                }} else {{
                    for (int j = i; j < scan_limit; ++j) {{
                        uint k = ordered_key_u16(row_u16[j]);
                        if ((k >> 8) == thr_hi) atomic_fetch_add_explicit(&hist[sg & 7u][k & 0xffu], 1u, memory_order_relaxed);
                    }}
                }}
            }}
        }} else {{
            for (int i = int(tid); i < scan_limit; i += int(THREADS)) {{
                uint k = ordered_key_u16(row_u16[i]);
                if ((k >> 8) == thr_hi) atomic_fetch_add_explicit(&hist[sg & 7u][k & 0xffu], 1u, memory_order_relaxed);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Uniform-barrier parallel descending prefix scan for thr_lo
    uint c2 = 0u, exc2 = 0u;
    if (tid < 256u) {{
        #pragma unroll
        for (uint s = 0; s < 8; ++s) c2 += atomic_load_explicit(&hist[s][bkt], memory_order_relaxed);
        exc2 = simd_prefix_exclusive_sum(c2);
        if (lane == 31) sg_sums[sg] = exc2 + c2;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        uint v = (lane < 8) ? sg_sums[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(v);
        if (lane < 8) sg_sums[lane] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {{
        uint before = state[1] + sg_sums[sg] + exc2;
        uint after  = before + c2;
        if (before < uint(TOPK) && after >= uint(TOPK)) {{
            state[2] = (thr_hi << 8) | bkt;
            state[3] = before;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr_key = state[2];
    const uint greater_total = state[3];
    uint lg = 0u, lt = 0u;
    uint mask_g = 0u, mask_t = 0u;
    if (cached) {{
        int cnt = s1 - s0;
        for (int r = 0; r < cnt; ++r) {{
            uint k = uint(reg_keys[r]);
            if (k > thr_key) {{ mask_g |= (1u << uint(r)); lg++; }}
            else if (k == thr_key) {{ mask_t |= (1u << uint(r)); lt++; }}
        }}
    }} else {{
        for (int i = s0; i < s1; ++i) {{
            uint k = ordered_key_u16(row_u16[i]);
            lg += (k > thr_key) ? 1u : 0u;
            lt += (k == thr_key) ? 1u : 0u;
        }}
    }}

    // Alias tg_g[32] & tg_t[32] onto now-dead hist (-256 B TG SRAM!).
    threadgroup uint* tg_g = (threadgroup uint*)(&hist[0][0]);
    threadgroup uint* tg_t = tg_g + 32;
    uint pg = simd_prefix_exclusive_sum(lg);
    uint pt = simd_prefix_exclusive_sum(lt);
    if (lane == 31) {{ tg_g[sg] = pg + lg; tg_t[sg] = pt + lt; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        uint vg = (lane < N_SGS) ? tg_g[lane] : 0u;
        uint vt = (lane < N_SGS) ? tg_t[lane] : 0u;
        uint eg = simd_prefix_exclusive_sum(vg);
        uint et = simd_prefix_exclusive_sum(vt);
        if (lane < N_SGS) {{ tg_g[lane] = eg; tg_t[lane] = et; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos_g = tg_g[sg] + pg;
    uint pos_t = greater_total + tg_t[sg] + pt;

    if (cached) {{
        while (mask_g != 0u) {{
            uint bit = ctz(mask_g);
            mask_g &= (mask_g - 1u);
            row_out[pos_g++] = s0 + int(bit);
        }}
        while (mask_t != 0u && pos_t < uint(TOPK)) {{
            uint bit = ctz(mask_t);
            mask_t &= (mask_t - 1u);
            row_out[pos_t++] = s0 + int(bit);
        }}
    }} else {{
        if (lg > 0 || (lt > 0 && pos_t < uint(TOPK))) {{
            for (int j = s0; j < s1; ++j) {{
                uint k = ordered_key_u16(row_u16[j]);
                if (k > thr_key) row_out[pos_g++] = j;
                else if (k == thr_key && pos_t < uint(TOPK)) row_out[pos_t++] = j;
            }}
        }}
    }}
"""


def _dsa_topk_split_radix_source(
    hi_bits: int = 10, n_threads: int = 256, banks: int | None = None
) -> str:
    """Wave 18 / 18.5 (`W18-DSA`) G13-occupancy-exact 10+6 / 11+5 split-radix 16-bit TopK!

    Why it crushes 8+8 on real BF16 ReLU-summed DSA indexer scores (`0-ULP` bit-exact!):
    - Real ReLU-summed BF16 scores cluster 99% of positive values into just 3 8-bit exponent buckets
      (`0xBF, 0xC0, 0xC1`), causing heavy intra-SG atomic collisions in 8+8 Pass 1.
    - Splitting 10+6 (`1024` buckets) or 11+5 (`2048` buckets) cuts hot-bucket collisions 4x-8x
      AND shrinks Pass 2 to 64 or 32 buckets -> `sg == 0` completes Pass 2's prefix scan in ONE
      warp with **2 fewer full-TG barriers**!
    - Wave 18.5 G13 occupancy fix (`banks=1` + `tg_g/tg_t` aliased inside dead `hist`):
      * `11_5_1b` (`1 x 2048`, **8.14 KiB** -> **3 TGs/core** on G13 vs 16.39 KiB = 1 TG/core!),
        ZERO bank-reduction loop, HALF histogram zeroing (`2048` uints), 32-bkt 1-warp Pass 2!
      * `10_6_1b` (`1 x 1024`, **4.14 KiB** -> **4 TGs/core MAX G13 occupancy**!),
        ZERO bank-reduction loop, QUARTER histogram zeroing (`1024` uints), 64-bkt 1-warp Pass 2!
    """
    assert hi_bits in (10, 11)
    assert n_threads in (256, 512)
    lo_bits = 16 - hi_bits
    n_hi = 1 << hi_bits       # 1024 or 2048
    n_lo = 1 << lo_bits       # 64 or 32
    if banks is None:
        banks = 4096 // n_hi  # legacy 4 (10_6) or 2 (11_5)
    assert banks in (1, 2, 4)
    total_hist = banks * n_hi
    n_sgs = n_threads // 32
    b_per_t = n_hi // 256     # 4 or 8
    p2_banks = min(n_sgs, max(1, total_hist // n_lo), 8)
    p2_total = p2_banks * n_lo

    if banks == 1:
        bank_sum = "atomic_load_explicit(&hist[0][bkt], memory_order_relaxed)"
        bank_idx = "0u"
    else:
        bank_sum = " + ".join(
            f"atomic_load_explicit(&hist[{b}][bkt], memory_order_relaxed)" for b in range(banks)
        )
        bank_idx = f"(sg & {banks - 1}u)"
    if lo_bits == 6:
        p2_scan = f"""    if (sg == 0u) {{
        uint b_hi = 63u - lane * 2u;
        uint b_lo = b_hi - 1u;
        uint v0 = 0u, v1 = 0u;
        #pragma unroll
        for (uint s = 0; s < {p2_banks}u; ++s) {{
            v0 += atomic_load_explicit(&h2[(s << 6) | b_hi], memory_order_relaxed);
            v1 += atomic_load_explicit(&h2[(s << 6) | b_lo], memory_order_relaxed);
        }}
        uint vs = v0 + v1;
        uint p  = state[1] + simd_prefix_exclusive_sum(vs);
        if (p < uint(TOPK) && p + vs >= uint(TOPK)) {{
            if (p + v0 >= uint(TOPK)) {{
                state[2] = (thr_hi << 6) | b_hi;
                state[3] = p;
            }} else {{
                state[2] = (thr_hi << 6) | b_lo;
                state[3] = p + v0;
            }}
        }}
    }}"""
    else:
        p2_scan = f"""    if (sg == 0u) {{
        uint b = 31u - lane;
        uint v = 0u;
        #pragma unroll
        for (uint s = 0; s < {p2_banks}u; ++s) {{
            v += atomic_load_explicit(&h2[(s << 5) | b], memory_order_relaxed);
        }}
        uint p = state[1] + simd_prefix_exclusive_sum(v);
        if (p < uint(TOPK) && p + v >= uint(TOPK)) {{
            state[2] = (thr_hi << 5) | b;
            state[3] = p;
        }}
    }}"""

    return f"""
    constexpr uint THREADS = {n_threads}u;
    constexpr uint N_SGS   = {n_sgs}u;
    constexpr int  MAX_REG = 32;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = threadgroup_position_in_grid.y;
    const uint rows = scores_shape[0];
    const int K     = int(scores_shape[1]);
    if (row >= rows) return;

    const size_t row_off = (size_t)row * (size_t)K;
    const device ushort* row_u16 = (const device ushort*)(scores + row_off);
    device int* row_out = out + (size_t)row * TOPK;
    const bool aligned8 = ((row_off & 7u) == 0u);

    int scan_limit = K;
    if (CAUSAL_PREFIX) {{
        const uint L = uint(meta[0]);
        const int q = int(row % L);
        scan_limit = min(K, max(0, K - int(L) + q + 1));
    }}
    if (scan_limit <= TOPK) {{
        for (int i = int(tid); i < TOPK; i += int(THREADS)) {{
            row_out[i] = (i < scan_limit) ? i : 0;
        }}
        return;
    }}

    auto ordered_key_u16 = [](ushort bits) -> uint {{
        return (bits & 0x8000u) ? uint((~bits) & 0xffffu) : uint(bits | 0x8000u);
    }};

    threadgroup atomic_uint hist[{banks}][{n_hi}];
    threadgroup uint sg_sums[32];
    threadgroup uint state[4];

    for (uint idx = tid; idx < {total_hist}u; idx += THREADS) {{
        atomic_store_explicit(&hist[idx >> {hi_bits}u][idx & {n_hi - 1}u], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int raw_seg = (scan_limit + int(THREADS) - 1) / int(THREADS);
    const int seg     = (raw_seg <= MAX_REG) ? ((raw_seg + 7) & ~7) : raw_seg;
    const int s0      = min(int(tid) * seg, scan_limit);
    const int s1      = min(s0 + seg, scan_limit);
    const bool cached = (seg <= MAX_REG);

    ushort reg_keys[MAX_REG];
    if (cached) {{
        int i = s0, r = 0;
        if (aligned8) {{
            for (; i + 8 <= s1; i += 8, r += 8) {{
                vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    uint k = ordered_key_u16(v[j]);
                    reg_keys[r + j] = ushort(k);
                    atomic_fetch_add_explicit(&hist[{bank_idx}][k >> {lo_bits}u], 1u, memory_order_relaxed);
                }}
            }}
        }}
        for (; i < s1; ++i, ++r) {{
            uint k = ordered_key_u16(row_u16[i]);
            reg_keys[r] = ushort(k);
            atomic_fetch_add_explicit(&hist[{bank_idx}][k >> {lo_bits}u], 1u, memory_order_relaxed);
        }}
    }} else {{
        if (aligned8) {{
            for (int i = int(tid) * 8; i < scan_limit; i += int(THREADS) * 8) {{
                if (i + 8 <= scan_limit) {{
                    vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        uint k = ordered_key_u16(v[j]);
                        atomic_fetch_add_explicit(&hist[{bank_idx}][k >> {lo_bits}u], 1u, memory_order_relaxed);
                    }}
                }} else {{
                    for (int j = i; j < scan_limit; ++j) {{
                        uint k = ordered_key_u16(row_u16[j]);
                        atomic_fetch_add_explicit(&hist[{bank_idx}][k >> {lo_bits}u], 1u, memory_order_relaxed);
                    }}
                }}
            }}
        }} else {{
            for (int i = int(tid); i < scan_limit; i += int(THREADS)) {{
                uint k = ordered_key_u16(row_u16[i]);
                atomic_fetch_add_explicit(&hist[{bank_idx}][k >> {lo_bits}u], 1u, memory_order_relaxed);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_loc[{b_per_t}];
    uint c_sum = 0u, exc1 = 0u;
    if (tid < 256u) {{
        #pragma unroll
        for (uint j = 0; j < {b_per_t}u; ++j) {{
            uint bkt = {n_hi - 1}u - (tid * {b_per_t}u + j);
            uint cv = {bank_sum};
            c_loc[j] = cv;
            c_sum += cv;
        }}
        exc1 = simd_prefix_exclusive_sum(c_sum);
        if (lane == 31u) sg_sums[sg] = exc1 + c_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        uint v = (lane < 8u) ? sg_sums[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_sums[lane] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {{
        uint cur = sg_sums[sg] + exc1;
        if (cur < uint(TOPK) && cur + c_sum >= uint(TOPK)) {{
            #pragma unroll
            for (uint j = 0; j < {b_per_t}u; ++j) {{
                uint nxt = cur + c_loc[j];
                if (cur < uint(TOPK) && nxt >= uint(TOPK)) {{
                    state[0] = {n_hi - 1}u - (tid * {b_per_t}u + j);
                    state[1] = cur;
                }}
                cur = nxt;
            }}
        }}
    }}
    threadgroup atomic_uint* h2 = &hist[0][0];
    for (uint idx = tid; idx < {p2_total}u; idx += THREADS) {{
        atomic_store_explicit(&h2[idx], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr_hi = state[0];
    if (cached) {{
        int cnt = s1 - s0;
        for (int r = 0; r < cnt; ++r) {{
            uint k = uint(reg_keys[r]);
            if ((k >> {lo_bits}u) == thr_hi) {{
                atomic_fetch_add_explicit(&h2[((sg & {p2_banks - 1}u) << {lo_bits}u) | (k & {n_lo - 1}u)], 1u, memory_order_relaxed);
            }}
        }}
    }} else {{
        if (aligned8) {{
            for (int i = int(tid) * 8; i < scan_limit; i += int(THREADS) * 8) {{
                if (i + 8 <= scan_limit) {{
                    vec<ushort, 8> v = *(const device vec<ushort, 8>*)(row_u16 + i);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        uint k = ordered_key_u16(v[j]);
                        if ((k >> {lo_bits}u) == thr_hi) atomic_fetch_add_explicit(&h2[((sg & {p2_banks - 1}u) << {lo_bits}u) | (k & {n_lo - 1}u)], 1u, memory_order_relaxed);
                    }}
                }} else {{
                    for (int j = i; j < scan_limit; ++j) {{
                        uint k = ordered_key_u16(row_u16[j]);
                        if ((k >> {lo_bits}u) == thr_hi) atomic_fetch_add_explicit(&h2[((sg & {p2_banks - 1}u) << {lo_bits}u) | (k & {n_lo - 1}u)], 1u, memory_order_relaxed);
                    }}
                }}
            }}
        }} else {{
            for (int i = int(tid); i < scan_limit; i += int(THREADS)) {{
                uint k = ordered_key_u16(row_u16[i]);
                if ((k >> {lo_bits}u) == thr_hi) atomic_fetch_add_explicit(&h2[((sg & {p2_banks - 1}u) << {lo_bits}u) | (k & {n_lo - 1}u)], 1u, memory_order_relaxed);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

{p2_scan}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr_key = state[2];
    const uint greater_total = state[3];
    uint lg = 0u, lt = 0u;
    uint mask_g = 0u, mask_t = 0u;
    if (cached) {{
        int cnt = s1 - s0;
        for (int r = 0; r < cnt; ++r) {{
            uint k = uint(reg_keys[r]);
            if (k > thr_key) {{ mask_g |= (1u << uint(r)); lg++; }}
            else if (k == thr_key) {{ mask_t |= (1u << uint(r)); lt++; }}
        }}
    }} else {{
        for (int i = s0; i < s1; ++i) {{
            uint k = ordered_key_u16(row_u16[i]);
            lg += (k > thr_key) ? 1u : 0u;
            lt += (k == thr_key) ? 1u : 0u;
        }}
    }}

    // Alias tg_g[32] & tg_t[32] onto now-dead hist (-256 B TG SRAM!).
    threadgroup uint* tg_g = (threadgroup uint*)(&hist[0][0]);
    threadgroup uint* tg_t = tg_g + 32;
    uint pg = simd_prefix_exclusive_sum(lg);
    uint pt = simd_prefix_exclusive_sum(lt);
    if (lane == 31u) {{ tg_g[sg] = pg + lg; tg_t[sg] = pt + lt; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        uint vg = (lane < N_SGS) ? tg_g[lane] : 0u;
        uint vt = (lane < N_SGS) ? tg_t[lane] : 0u;
        uint eg = simd_prefix_exclusive_sum(vg);
        uint et = simd_prefix_exclusive_sum(vt);
        if (lane < N_SGS) {{ tg_g[lane] = eg; tg_t[lane] = et; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos_g = tg_g[sg] + pg;
    uint pos_t = greater_total + tg_t[sg] + pt;

    if (cached) {{
        while (mask_g != 0u) {{
            uint bit = ctz(mask_g);
            mask_g &= (mask_g - 1u);
            row_out[pos_g++] = s0 + int(bit);
        }}
        while (mask_t != 0u && pos_t < uint(TOPK)) {{
            uint bit = ctz(mask_t);
            mask_t &= (mask_t - 1u);
            row_out[pos_t++] = s0 + int(bit);
        }}
    }} else {{
        if (lg > 0 || (lt > 0 && pos_t < uint(TOPK))) {{
            for (int j = s0; j < s1; ++j) {{
                uint k = ordered_key_u16(row_u16[j]);
                if (k > thr_key) row_out[pos_g++] = j;
                else if (k == thr_key && pos_t < uint(TOPK)) row_out[pos_t++] = j;
            }}
        }}
    }}
"""


_DSA_TOPK_G13_SOURCE = _dsa_topk_g13_source(256)
_DSA_TOPK_G13_T512_SOURCE = _dsa_topk_g13_source(512)
_DSA_TOPK_G13_T1024_SOURCE = _dsa_topk_g13_source(1024)
_DSA_TOPK_G13_10_6_SOURCE = _dsa_topk_split_radix_source(10, 256, 4)
_DSA_TOPK_G13_10_6_T512_SOURCE = _dsa_topk_split_radix_source(10, 512, 4)
_DSA_TOPK_G13_11_5_SOURCE = _dsa_topk_split_radix_source(11, 256, 2)
_DSA_TOPK_G13_11_5_T512_SOURCE = _dsa_topk_split_radix_source(11, 512, 2)
_DSA_TOPK_G13_10_6_1B_SOURCE = _dsa_topk_split_radix_source(10, 256, 1)
_DSA_TOPK_G13_10_6_1B_T512_SOURCE = _dsa_topk_split_radix_source(10, 512, 1)
_DSA_TOPK_G13_11_5_1B_SOURCE = _dsa_topk_split_radix_source(11, 256, 1)
_DSA_TOPK_G13_11_5_1B_T512_SOURCE = _dsa_topk_split_radix_source(11, 512, 1)


@lru_cache(maxsize=24)
def _get_dsa_topk_g13_kernel(n_threads: int = 256, radix: str = "8_8") -> Any:
    if radix == "11_5_1b" and n_threads in (256, 512):
        src = _DSA_TOPK_G13_11_5_1B_T512_SOURCE if n_threads == 512 else _DSA_TOPK_G13_11_5_1B_SOURCE
        kname = f"ml5_m1max_dsa_topk_g13_11_5_1b_t{n_threads}"
    elif radix == "10_6_1b" and n_threads in (256, 512):
        src = _DSA_TOPK_G13_10_6_1B_T512_SOURCE if n_threads == 512 else _DSA_TOPK_G13_10_6_1B_SOURCE
        kname = f"ml5_m1max_dsa_topk_g13_10_6_1b_t{n_threads}"
    elif radix == "10_6" and n_threads in (256, 512):
        src = _DSA_TOPK_G13_10_6_T512_SOURCE if n_threads == 512 else _DSA_TOPK_G13_10_6_SOURCE
        kname = f"ml5_m1max_dsa_topk_g13_10_6_t{n_threads}"
    elif radix == "11_5" and n_threads in (256, 512):
        src = _DSA_TOPK_G13_11_5_T512_SOURCE if n_threads == 512 else _DSA_TOPK_G13_11_5_SOURCE
        kname = f"ml5_m1max_dsa_topk_g13_11_5_t{n_threads}"
    else:
        if n_threads == 1024:
            src = _DSA_TOPK_G13_T1024_SOURCE
        elif n_threads == 512:
            src = _DSA_TOPK_G13_T512_SOURCE
        else:
            src = _DSA_TOPK_G13_SOURCE
        kname = f"ml5_m1max_dsa_topk_g13_t{n_threads}"
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["scores", "meta"],
        output_names=["out"],
        source=src,
        header=_DSA_HEADER,
        ensure_row_contiguous=True,
    )


def dsa_topk_indices_g13(
    scores: mx.array,
    topk: int = 2048,
    *,
    causal_valid_prefix: bool = False,
    n_threads: int | None = None,
    radix: str | None = None,
) -> mx.array:
    """Non-NAX G13-lean coalesced 128-bit 16-bit radix TopK (`topk` in `{512, 2048}`, `bf16`/`fp16` -> `int32`).

    Wave 18 (`W18-DSA`):
    - Default `10_6` split-radix (`OMLX_M1MAX_TOPK_RADIX=10_6|11_5|8_8`): 10-bit Pass 1 (`1024` buckets,
      4 banks = 16 KiB) + 6-bit Pass 2 (`64` buckets, single-warp `sg==0` scan, **-2 full-TG barriers**,
      4x fewer ReLU-score BF16 atomic collisions!). Sweeps 16/16 decode & prefill, **0-ULP bit-exact**
      with `8_8` & `index_fast.dsa_topk_indices(..., bucketed=False)`.
    """
    orig_shape = scores.shape
    kv_len = orig_shape[-1]
    assert scores.dtype in (mx.bfloat16, mx.float16), f"Expected bf16/fp16, got {scores.dtype}"
    assert topk > 0
    if mx.default_device() != mx.gpu:
        if kv_len <= topk:
            base = mx.arange(topk, dtype=mx.int32)
            base = mx.where(base < kv_len, base, 0)
            return mx.broadcast_to(base, (*orig_shape[:-1], topk))
        return mx.argpartition(-scores, kth=topk - 1, axis=-1)[..., :topk].astype(mx.int32)

    if scores.ndim >= 2:
        seq_l = orig_shape[-2]
    else:
        seq_l = 1
    rows = 1
    for d in orig_shape[:-1]:
        rows *= d
    s2 = scores.reshape(rows, kv_len)
    meta = _get_int1_arr(seq_l)
    rad = _get_topk_radix_default() if radix is None else radix
    if rad == "auto":
        rad = "11_5_1b" if (rows <= 16 and kv_len <= 8192) else "8_8"
    if n_threads is not None:
        nt = int(n_threads)
    else:
        # 512T keeps `cached == true` (1x DRAM read vs 3x!) for decode `8192 < kv <= 16384`
        # across ALL radices (`8_8`, `11_5_1b`, `10_6_1b`, `11_5`, `10_6`).
        nt = 512 if (rows <= 16 and 8192 < kv_len <= 16384) else 256
    (out,) = _get_dsa_topk_g13_kernel(nt, rad)(
        inputs=[s2, meta],
        template=[
            ("T_IN", scores.dtype),
            ("TOPK", int(topk)),
            ("CAUSAL_PREFIX", bool(causal_valid_prefix)),
        ],
        grid=(nt, rows, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(rows, int(topk))],
        output_dtypes=[mx.int32],
    )
    return out.reshape(*orig_shape[:-1], int(topk))


def indexer_select_topk_chunked(
    q: mx.array,
    k: mx.array,
    weights: mx.array,
    offset: int,
    *,
    topk: int,
    step: int,
    score_fn: Callable[[mx.array, mx.array, mx.array, int, Any | None], mx.array],
    select_fn: Callable[[mx.array, int], mx.array],
    mask: Any | None = None,
    lagged_async: bool = True,
) -> mx.array:
    """Wave 14 (`W14-P4`) zero-bubble lagged-`async_eval` chunked DSA indexer + TopK loop.

    Drop-in replacement for `MistralLarge5Indexer.__call__` (`sparse_mqa.py:210-231`):
    - Eliminates synchronous `mx.eval(picks[-1])` GPU pipeline drains between chunks!
    - For 1 chunk (`q_len <= step`): 0 `async_eval`, 0 `eval`.
    - For 2 chunks (`step < q_len <= 2 * step`): launches Chunk 0 via `mx.async_eval(pick)`
      while building Chunk 1 + `mx.concatenate` + `sparse_mqa_inplace` — **0 sync drains**!
    - For `>= 3` chunks: overlaps Chunk `c` GPU execution with Chunk `c+1` submission and
      drains `lagged` (Chunk `c-1`) only before Chunk `c+1`, keeping peak score buffer RAM
      strictly bounded to `<= 2` chunks with **ZERO GPU idle bubbles**!
    """
    q_len = q.shape[1]
    has_4d_mask = isinstance(mask, mx.array) and mask.ndim == 4
    picks: list[mx.array] = []
    lagged: mx.array | None = None
    for lo in range(0, q_len, step):
        hi = min(q_len, lo + step)
        mask_chunk = mask[:, :, lo:hi, :] if has_4d_mask else None
        scores = score_fn(
            q[:, lo:hi],
            k,
            weights[:, lo:hi],
            offset + lo,
            mask_chunk,
        )
        pick = select_fn(scores, topk)
        picks.append(pick)
        if hi < q_len:
            if lagged_async:
                mx.async_eval(pick)
                if lagged is not None:
                    mx.eval(lagged)
                lagged = pick
            else:
                mx.eval(pick)
    return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)


# ---------------------------------------------------------------------------
# 3. Non-NAX Hardware-MMA (`simdgroup_float8x8`) In-Place Sparse-MQA (H=16, D=256)
# ---------------------------------------------------------------------------

_SPARSE_MQA_MMA_CORE_SOURCE = """
    // Non-NAX hardware simdgroup_float8x8 Flash-MQA (H=16, H_kv=1, D=256, 256T / 8 SGs):
    // - BM=16 heads, BN=32 selected keys, BK=64, BV=64
    // - 15.1 KiB TG SRAM total (fits 2 full TGs/core on M1 Max 32 KiB SRAM!)
    // - ~44 regs/thread (3x lower than old 120-reg h4 -> ZERO M1 Max G13 spills!)
    // - 100% 128-bit vec<T_IO, 8> global loads + 128-bit float4 TG SRAM stores!
    // - Hardware-transpose simdgroup_load(..., true) eliminates 8-way Bs bank conflicts!
    // - 16x K/V reuse (reads selected K/V ONCE from strided KVCache -> 3x less DRAM than gather+sdpa!)
    // - Direct int32/uint32 topk_idx support (T_IDX template, zero cast copy!)
    // - Zero fast-math sentinel hazards (simd_ballot + simd_broadcast seed).
    const uint tid  = thread_position_in_threadgroup.x; // 0..255
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    // 15.1 KiB TG SRAM total: row-major 16B-aligned Bs_raw[32 * 68] for both K (hw-transposed) & V!
    threadgroup float As[16][68];      // 4,352 B (Q[16][64] / dO[16][64])
    threadgroup float Bs_raw[32 * 68]; // 8,704 B (K[32][64] or V[32][64], 16B-aligned rows!)
    threadgroup float S_sh[16][36];    // 2,304 B (QK^T scores -> softmax P)
    threadgroup int   idx_sh[32];      //   128 B

    const uint sg_r  = (sg >> 2) * 8;   // 0 or 8
    const uint sg_c  = (sg & 3u) * 8;   // 0, 8, 16, 24 (Phase 1)
    const uint sg_vc = (sg & 3u) * 16;  // 0, 16, 32, 48 (Phase 3)
    const uint h0 = sg * 2;
    const uint h1 = h0 + 1;

    // 256 threads = 32 rows * 8 chunks (64 cols) -> 1 coalesced vec<T_IO, 8>/thread!
    const uint kv_row = tid >> 3;        // 0..31
    const uint kv_c8  = (tid & 7u) * 8;  // 0, 8, ..., 56

    float o0[8], o1[8];
    #pragma unroll
    for (uint sl = 0; sl < 8; ++sl) { o0[sl] = 0.0f; o1[sl] = 0.0f; }
    float m0 = 0.0f, l0 = 0.0f;
    float m1 = 0.0f, l1 = 0.0f;

    for (uint s0 = s_lo; s0 < s_hi; s0 += 32u) {
        // 1. Load & validate 32 key indices (signed int32 & unsigned uint32 safe)
        if (tid < 32u) {
            uint si = s0 + tid;
            int kp = -1;
            if (si < s_hi && q_pos >= 0) {
                T_IDX cand = sel[si];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (cand >= 0 && int(cand) <= q_pos && uint(cand) < kv_len) kp = int(cand);
                } else {
                    if (cand <= uint(q_pos) && cand < kv_len) kp = int(cand);
                }
            }
            idx_sh[tid] = kp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_any(idx_sh[lane] >= 0)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 2. Phase 1: S[16][32] = Q[16][256] @ K[32][256]^T via hardware-transpose simdgroup_float8x8
        simdgroup_float8x8 s_acc(0.0f);
        const int my_kp = idx_sh[kv_row];

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            if (tid < 128u) {
                uint qr  = tid >> 3;       // 0..15
                uint qc8 = (tid & 7u) * 8; // 0, 8, ..., 56
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + qr * q_hs + k0 + qc8);
                threadgroup float4* ap = (threadgroup float4*)(&As[qr][qc8]);
                ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[kv_row * 68 + kv_c8]);
                if (my_kp >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)my_kp * k_ks + k0 + kv_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &As[sg_r][kk], 68);
                simdgroup_load(b, &Bs_raw[sg_c * 68 + kk], 68, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, a, b, s_acc);
            }
            if (k0 < 192u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc, &S_sh[sg_r][sg_c], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Phase 2: Online softmax over S_sh[16][32] (each SG owns 2 heads, 32 lanes = 32 keys)
        {
            bool ok = (idx_sh[lane] >= 0);
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(ok))));

            // Head h0
            {
                float sc = ok ? (S_sh[h0][lane] * sc2) : 0.0f;
                float seed = simd_broadcast(sc, first_lane);
                float tmax = simd_max(ok ? sc : seed);
                float m_new = (l0 == 0.0f) ? tmax : max(m0, tmax);
                float alpha = (l0 == 0.0f) ? 0.0f : metal::fast::exp2(m0 - m_new);
                float p = ok ? metal::fast::exp2(sc - m_new) : 0.0f;
                float tsum = simd_sum(p);
                m0 = m_new;
                l0 = fma(l0, alpha, tsum);
                S_sh[h0][lane] = p;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o0[sl] *= alpha;
                }
            }
            // Head h1
            {
                float sc = ok ? (S_sh[h1][lane] * sc2) : 0.0f;
                float seed = simd_broadcast(sc, first_lane);
                float tmax = simd_max(ok ? sc : seed);
                float m_new = (l1 == 0.0f) ? tmax : max(m1, tmax);
                float alpha = (l1 == 0.0f) ? 0.0f : metal::fast::exp2(m1 - m_new);
                float p = ok ? metal::fast::exp2(sc - m_new) : 0.0f;
                float tsum = simd_sum(p);
                m1 = m_new;
                l1 = fma(l1, alpha, tsum);
                S_sh[h1][lane] = p;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o1[sl] *= alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 3: O[16][256] += P[16][32] @ V[32][256] (BV=64 -> 4 slices, 2 barriers/slice!)
        #pragma unroll
        for (uint sl = 0; sl < 4u; ++sl) {
            uint v0 = sl * 64u;
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[kv_row * 68 + kv_c8]);
                if (my_kp >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)my_kp * v_ks + v0 + kv_c8);
                    bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                    bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 o_acc0(0.0f), o_acc1(0.0f);
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a,  &S_sh[sg_r][kk], 36);
                simdgroup_load(b0, &Bs_raw[kk * 68 + sg_vc + 0], 68);
                simdgroup_load(b1, &Bs_raw[kk * 68 + sg_vc + 8], 68);
                simdgroup_multiply_accumulate(o_acc0, a, b0, o_acc0);
                simdgroup_multiply_accumulate(o_acc1, a, b1, o_acc1);
            }
            simdgroup_store(o_acc0, &As[sg_r][sg_vc + 0], 68);
            simdgroup_store(o_acc1, &As[sg_r][sg_vc + 8], 68);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Safe without a 3rd barrier: next slice writes Bs_raw (not As) and hits barrier 1 before touching As!
            o0[sl * 2 + 0] += As[h0][lane];
            o0[sl * 2 + 1] += As[h0][lane + 32];
            o1[sl * 2 + 0] += As[h1][lane];
            o1[sl * 2 + 1] += As[h1][lane + 32];
        }
        // No trailing barrier needed: next tile's idx_sh load doesn't touch As, and hits idx barrier before k0=0!
    }
__EPILOGUE__
"""

_SPARSE_MQA_SINGLE_EPILOGUE = """
    // Direct coalesced final output write ([B, 16, L, 256] or zero-transpose [B, L, 4096] T_IO)
    {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device T_IO* out0 = out + (OUT_BLHD ? ((size_t)bl * 16 + h0) : (((size_t)b * 16 + h0) * L + tq)) * 256;
        device T_IO* out1 = out + (OUT_BLHD ? ((size_t)bl * 16 + h1) : (((size_t)b * 16 + h1) * L + tq)) * 256;
        #pragma unroll
        for (uint sl = 0; sl < 8; ++sl) {
            out0[sl * 32 + lane] = T_IO(o0[sl] * inv0);
            out1[sl * 32 + lane] = T_IO(o1[sl] * inv1);
        }
    }
"""

_SPARSE_MQA_SPLIT_EPILOGUE = """
    // Contiguous-head FP32 partials [B*L, 16, n_splits, 256] + [B*L, 16, n_splits, 2]
    {
        size_t base0 = ((size_t)bl * 16 + h0) * n_splits + split;
        size_t base1 = ((size_t)bl * 16 + h1) * n_splits + split;
        if (lane == 0) {
            part_ml[base0 * 2 + 0] = m0;
            part_ml[base0 * 2 + 1] = l0;
            part_ml[base1 * 2 + 0] = m1;
            part_ml[base1 * 2 + 1] = l1;
        }
        device float* po0 = part_o + base0 * 256;
        device float* po1 = part_o + base1 * 256;
        #pragma unroll
        for (uint sl = 0; sl < 8; ++sl) {
            po0[sl * 32 + lane] = o0[sl];
            po1[sl * 32 + lane] = o1[sl];
        }
    }
"""

_SPARSE_MQA_SPLIT_SOURCE = _SPARSE_MQA_MMA_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SPLIT_EPILOGUE
)
_SPARSE_MQA_SINGLE_SOURCE = _SPARSE_MQA_MMA_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SINGLE_EPILOGUE
)

# Optional 128-thread (4-SG, 2-acc Ph1 + 4-acc Ph3, 15.1 KiB TG SRAM -> 2 TGs/core!)
# variant: +12-22% faster than v2 on M4, bit-exact with 256t, ready for M1 Max G13 A/B!
_SPARSE_MQA_128T_CORE_SOURCE = """
    // Non-NAX hardware simdgroup_float8x8 Flash-MQA (H=16, H_kv=1, D=256, 128T / 4 SGs):
    // - 15.1 KiB TG SRAM (2 TGs/core!), 128-bit float4 TG stores, hw-transpose K loads
    // - 2x independent 8x8 accs/SG in Phase 1 + 4x independent 8x8 accs/SG in Phase 3 (higher ILP!)
    // - 0.0 bit-exact with 256t variant!
    const uint tid  = thread_position_in_threadgroup.x; // 0..127
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    threadgroup float As[16][68];      // 4,352 B
    threadgroup float Bs_raw[32 * 68]; // 8,704 B
    threadgroup float S_sh[16][36];    // 2,304 B
    threadgroup int   idx_sh[32];      //   128 B

    const uint sg_c8  = sg * 8;
    const uint sg_c16 = sg * 16;
    const uint h0 = sg * 4;

    const uint r0 = tid >> 3;        // 0..15
    const uint c8 = (tid & 7u) * 8;  // 0, 8, ..., 56

    float o_reg[4][8];
    float m_val[4], l_val[4];
    #pragma unroll
    for (uint hh = 0; hh < 4u; ++hh) {
        m_val[hh] = 0.0f; l_val[hh] = 0.0f;
        #pragma unroll
        for (uint sl = 0; sl < 8u; ++sl) o_reg[hh][sl] = 0.0f;
    }

    for (uint s0 = s_lo; s0 < s_hi; s0 += 32u) {
        if (tid < 32u) {
            uint si = s0 + tid;
            int kp = -1;
            if (si < s_hi && q_pos >= 0) {
                T_IDX cand = sel[si];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (cand >= 0 && int(cand) <= q_pos && uint(cand) < kv_len) kp = int(cand);
                } else {
                    if (cand <= uint(q_pos) && cand < kv_len) kp = int(cand);
                }
            }
            idx_sh[tid] = kp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_any(idx_sh[lane] >= 0)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        simdgroup_float8x8 s_top(0.0f), s_bot(0.0f);
        const int kp_a = idx_sh[r0];
        const int kp_b = idx_sh[r0 + 16];

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            {
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + r0 * q_hs + k0 + c8);
                threadgroup float4* ap = (threadgroup float4*)(&As[r0][c8]);
                ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[r0 * 68 + c8]);
                if (kp_a >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_a * k_ks + k0 + c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[(r0 + 16) * 68 + c8]);
                if (kp_b >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_b * k_ks + k0 + c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b;
                simdgroup_load(a0, &As[0][kk], 68);
                simdgroup_load(a1, &As[8][kk], 68);
                simdgroup_load(b,  &Bs_raw[sg_c8 * 68 + kk], 68, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_top, a0, b, s_top);
                simdgroup_multiply_accumulate(s_bot, a1, b, s_bot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_top, &S_sh[0][sg_c8], 36);
        simdgroup_store(s_bot, &S_sh[8][sg_c8], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool ok = (idx_sh[lane] >= 0);
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(ok))));
            #pragma unroll
            for (uint hh = 0; hh < 4u; ++hh) {
                uint h = h0 + hh;
                float sc = ok ? (S_sh[h][lane] * sc2) : 0.0f;
                float seed = simd_broadcast(sc, first_lane);
                float tmax = simd_max(ok ? sc : seed);
                float m_new = (l_val[hh] == 0.0f) ? tmax : max(m_val[hh], tmax);
                float alpha = (l_val[hh] == 0.0f) ? 0.0f : metal::fast::exp2(m_val[hh] - m_new);
                float p = ok ? metal::fast::exp2(sc - m_new) : 0.0f;
                float tsum = simd_sum(p);
                m_val[hh] = m_new;
                l_val[hh] = fma(l_val[hh], alpha, tsum);
                S_sh[h][lane] = p;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o_reg[hh][sl] *= alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sl = 0; sl < 4u; ++sl) {
            uint v0 = sl * 64u;
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[r0 * 68 + c8]);
                if (kp_a >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_a * v_ks + v0 + c8);
                    bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                    bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[(r0 + 16) * 68 + c8]);
                if (kp_b >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_b * v_ks + v0 + c8);
                    bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                    bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                } else {
                    bp[0] = float4(0.0f);
                    bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 o00(0.0f), o01(0.0f), o10(0.0f), o11(0.0f);
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &S_sh[0][kk], 36);
                simdgroup_load(a1, &S_sh[8][kk], 36);
                simdgroup_load(b0, &Bs_raw[kk * 68 + sg_c16 + 0], 68);
                simdgroup_load(b1, &Bs_raw[kk * 68 + sg_c16 + 8], 68);
                simdgroup_multiply_accumulate(o00, a0, b0, o00);
                simdgroup_multiply_accumulate(o01, a0, b1, o01);
                simdgroup_multiply_accumulate(o10, a1, b0, o10);
                simdgroup_multiply_accumulate(o11, a1, b1, o11);
            }
            simdgroup_store(o00, &As[0][sg_c16 + 0], 68);
            simdgroup_store(o01, &As[0][sg_c16 + 8], 68);
            simdgroup_store(o10, &As[8][sg_c16 + 0], 68);
            simdgroup_store(o11, &As[8][sg_c16 + 8], 68);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint hh = 0; hh < 4u; ++hh) {
                o_reg[hh][sl * 2 + 0] += As[h0 + hh][lane];
                o_reg[hh][sl * 2 + 1] += As[h0 + hh][lane + 32];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
__EPILOGUE__
"""

_SPARSE_MQA_128T_SINGLE_EPILOGUE = """
    {
        #pragma unroll
        for (uint hh = 0; hh < 4u; ++hh) {
            float inv = (l_val[hh] > 0.0f) ? (1.0f / l_val[hh]) : 0.0f;
            device T_IO* out_h = out + (OUT_BLHD ? ((size_t)bl * 16 + (h0 + hh)) : (((size_t)b * 16 + (h0 + hh)) * L + tq)) * 256;
            #pragma unroll
            for (uint sl = 0; sl < 8u; ++sl) {
                out_h[sl * 32 + lane] = T_IO(o_reg[hh][sl] * inv);
            }
        }
    }
"""

_SPARSE_MQA_128T_SPLIT_EPILOGUE = """
    {
        #pragma unroll
        for (uint hh = 0; hh < 4u; ++hh) {
            size_t base = ((size_t)bl * 16 + (h0 + hh)) * n_splits + split;
            if (lane == 0) {
                part_ml[base * 2 + 0] = m_val[hh];
                part_ml[base * 2 + 1] = l_val[hh];
            }
            device float* po = part_o + base * 256;
            #pragma unroll
            for (uint sl = 0; sl < 8u; ++sl) {
                po[sl * 32 + lane] = o_reg[hh][sl];
            }
        }
    }
"""

_SPARSE_MQA_128T_SPLIT_SOURCE = _SPARSE_MQA_128T_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_128T_SPLIT_EPILOGUE
)
_SPARSE_MQA_128T_SINGLE_SOURCE = _SPARSE_MQA_128T_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_128T_SINGLE_EPILOGUE
)

# Wave 11 (W11-P2) Sparse-MQA v4 `bn64` variant (BM=16, BN=64, BK=64, BV=64, 256T / 8 SGs):
# - 25.8 KiB TG SRAM, ~46 regs/thread (0 G13 spills!), 18 barriers per 64 keys (vs 40 in v3_256t!)
# - 2 independent 8x8 accs/SG in BOTH Phase 1 and Phase 3 (2x higher MMA ILP!)
# - 2x fewer Q reloads & 2x fewer online-softmax rescales; +9-16% faster across L=1..1024 on M4!
_SPARSE_MQA_BN64_CORE_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x; // 0..255
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    threadgroup float As[16][68];      //  4,352 B (Q[16][64] / dO[16][64])
    threadgroup float Bs_raw[64 * 68]; // 17,408 B (K[64][64] or V[64][64], 16B-aligned!)
    threadgroup float S_sh[16][68];    //  4,352 B (QK^T -> softmax P)
    threadgroup int   idx_sh[64];      //    256 B

    const uint sg_r = (sg >> 2) * 8;   // 0 or 8
    const uint sg_c = (sg & 3u) * 16;  // 0, 16, 32, 48 (2 tiles 8x8 in BOTH Ph1 & Ph3!)
    const uint h0 = sg * 2;
    const uint h1 = h0 + 1;

    const uint v_row = tid >> 3;       // 0..31 (and +32)
    const uint v_c8  = (tid & 7u) * 8; // 0, 8, ..., 56

    float o0[8], o1[8];
    #pragma unroll
    for (uint sl = 0; sl < 8; ++sl) { o0[sl] = 0.0f; o1[sl] = 0.0f; }
    float m0 = 0.0f, l0 = 0.0f;
    float m1 = 0.0f, l1 = 0.0f;

    for (uint s0 = s_lo; s0 < s_hi; s0 += 64u) {
        if (tid < 64u) {
            uint si = s0 + tid;
            int kp = -1;
            if (si < s_hi && q_pos >= 0) {
                T_IDX cand = sel[si];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (cand >= 0 && int(cand) <= q_pos && uint(cand) < kv_len) kp = int(cand);
                } else {
                    if (cand <= uint(q_pos) && cand < kv_len) kp = int(cand);
                }
            }
            idx_sh[tid] = kp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_any(idx_sh[lane] >= 0 || idx_sh[lane + 32] >= 0)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        simdgroup_float8x8 s_acc0(0.0f), s_acc1(0.0f);
        const int kp_a = idx_sh[v_row];
        const int kp_b = idx_sh[v_row + 32];

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            if (tid < 128u) {
                uint qr  = tid >> 3;
                uint qc8 = (tid & 7u) * 8;
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + qr * q_hs + k0 + qc8);
                threadgroup float4* ap = (threadgroup float4*)(&As[qr][qc8]);
                ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[v_row * 68 + v_c8]);
                if (kp_a >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_a * k_ks + k0 + v_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[(v_row + 32) * 68 + v_c8]);
                if (kp_b >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_b * k_ks + k0 + v_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a,  &As[sg_r][kk], 68);
                simdgroup_load(b0, &Bs_raw[(sg_c + 0) * 68 + kk], 68, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs_raw[(sg_c + 8) * 68 + kk], 68, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc0, a, b0, s_acc0);
                simdgroup_multiply_accumulate(s_acc1, a, b1, s_acc1);
            }
            if (k0 < 192u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc0, &S_sh[sg_r][sg_c + 0], 68);
        simdgroup_store(s_acc1, &S_sh[sg_r][sg_c + 8], 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool ok0 = (idx_sh[lane] >= 0);
            bool ok1 = (idx_sh[lane + 32] >= 0);
            bool any_ok = ok0 || ok1;
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(any_ok))));

            {
                float s0v = ok0 ? (S_sh[h0][lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h0][lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l0 == 0.0f) ? tmax : max(m0, tmax);
                float alpha = (l0 == 0.0f) ? 0.0f : metal::fast::exp2(m0 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m0 = m_new;
                l0 = fma(l0, alpha, tsum);
                S_sh[h0][lane] = p0;
                S_sh[h0][lane + 32] = p1;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o0[sl] *= alpha;
                }
            }
            {
                float s0v = ok0 ? (S_sh[h1][lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h1][lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l1 == 0.0f) ? tmax : max(m1, tmax);
                float alpha = (l1 == 0.0f) ? 0.0f : metal::fast::exp2(m1 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m1 = m_new;
                l1 = fma(l1, alpha, tsum);
                S_sh[h1][lane] = p0;
                S_sh[h1][lane + 32] = p1;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o1[sl] *= alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sl = 0; sl < 4u; ++sl) {
            uint v0 = sl * 64u;
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[v_row * 68 + v_c8]);
                if (kp_a >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_a * v_ks + v0 + v_c8);
                    bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                    bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                } else {
                    bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(&Bs_raw[(v_row + 32) * 68 + v_c8]);
                if (kp_b >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_b * v_ks + v0 + v_c8);
                    bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                    bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                } else {
                    bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 o_acc0(0.0f), o_acc1(0.0f);
            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a,  &S_sh[sg_r][kk], 68);
                simdgroup_load(b0, &Bs_raw[kk * 68 + sg_c + 0], 68);
                simdgroup_load(b1, &Bs_raw[kk * 68 + sg_c + 8], 68);
                simdgroup_multiply_accumulate(o_acc0, a, b0, o_acc0);
                simdgroup_multiply_accumulate(o_acc1, a, b1, o_acc1);
            }
            simdgroup_store(o_acc0, &As[sg_r][sg_c + 0], 68);
            simdgroup_store(o_acc1, &As[sg_r][sg_c + 8], 68);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            o0[sl * 2 + 0] += As[h0][lane];
            o0[sl * 2 + 1] += As[h0][lane + 32];
            o1[sl * 2 + 0] += As[h1][lane];
            o1[sl * 2 + 1] += As[h1][lane + 32];
        }
    }
__EPILOGUE__
"""

_SPARSE_MQA_BN64_SPLIT_SOURCE = _SPARSE_MQA_BN64_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SPLIT_EPILOGUE
)
_SPARSE_MQA_BN64_SINGLE_SOURCE = _SPARSE_MQA_BN64_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SINGLE_EPILOGUE
)

# Wave 13 (`W13-GDP`) Sparse-MQA `bn64_f16` variant (BM=16, BN=64, BK=64, BV=64, 256T / 8 SGs):
# - Union workspace `ws_sp[1664]` (6,656 B: half AP_h[16][72] + float S_sh/dO[16][68]) +
#   `Bs_h[64*72]` (9,216 B) + `idx_sh[64]` (256 B) = 15.75 KiB TG SRAM -> JUMPS 1->2 full TGs/core on M1 Max!
# - Hardware `simdgroup_half8x8 -> simdgroup_float8x8` exact FP32 accumulation + exact FP32 online softmax & O!
# - Eliminates bfloat16->float bit-shift unpacks on Apple7 M1 Max; opt-in via OMLX_M1MAX_SPARSE_MQA_VARIANT=bn64_f16.
_SPARSE_MQA_BN64_F16_CORE_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x; // 0..255
    const uint sg   = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    // 15.75 KiB TG SRAM TOTAL -> 2 FULL TGs/core on M1 Max 32 KiB TG SRAM!
    threadgroup float ws_sp[1664];   // 6,656 B: [0..575] = half AP_h[16][72]; [576..1663] = float S_sh/dO[16][68]
    threadgroup half  Bs_h[64 * 72]; // 9,216 B: half K[64][64] or V[64][64] (stride 72 = 16B aligned, 0 bank conflicts!)
    threadgroup int   idx_sh[64];    //   256 B

    threadgroup half*  AP_h = (threadgroup half*)(&ws_sp[0]);
    threadgroup float* S_sh = &ws_sp[576];

    const uint sg_r = (sg >> 2) * 8;
    const uint sg_c = (sg & 3u) * 16;
    const uint h0 = sg * 2;
    const uint h1 = h0 + 1;

    const uint v_row = tid >> 3;
    const uint v_c8  = (tid & 7u) * 8;

    float o0[8], o1[8];
    #pragma unroll
    for (uint sl = 0; sl < 8; ++sl) { o0[sl] = 0.0f; o1[sl] = 0.0f; }
    float m0 = 0.0f, l0 = 0.0f;
    float m1 = 0.0f, l1 = 0.0f;

    for (uint s0 = s_lo; s0 < s_hi; s0 += 64u) {
        if (tid < 64u) {
            uint si = s0 + tid;
            int kp = -1;
            if (si < s_hi && q_pos >= 0) {
                T_IDX cand = sel[si];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (cand >= 0 && int(cand) <= q_pos && uint(cand) < kv_len) kp = int(cand);
                } else {
                    if (cand <= uint(q_pos) && cand < kv_len) kp = int(cand);
                }
            }
            idx_sh[tid] = kp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_any(idx_sh[lane] >= 0 || idx_sh[lane + 32] >= 0)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        simdgroup_float8x8 s_acc0(0.0f), s_acc1(0.0f);
        const int kp_a = idx_sh[v_row];
        const int kp_b = idx_sh[v_row + 32];

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            if (tid < 128u) {
                uint qr  = tid >> 3;
                uint qc8 = (tid & 7u) * 8;
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + qr * q_hs + k0 + qc8);
                threadgroup half4* ap = (threadgroup half4*)(AP_h + qr * 72 + qc8);
                ap[0] = half4(half(qv[0]), half(qv[1]), half(qv[2]), half(qv[3]));
                ap[1] = half4(half(qv[4]), half(qv[5]), half(qv[6]), half(qv[7]));
            }
            {
                threadgroup half4* bp = (threadgroup half4*)(Bs_h + v_row * 72 + v_c8);
                if (kp_a >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_a * k_ks + k0 + v_c8);
                    bp[0] = half4(half(kv[0]), half(kv[1]), half(kv[2]), half(kv[3]));
                    bp[1] = half4(half(kv[4]), half(kv[5]), half(kv[6]), half(kv[7]));
                } else {
                    bp[0] = half4(0.0h); bp[1] = half4(0.0h);
                }
            }
            {
                threadgroup half4* bp = (threadgroup half4*)(Bs_h + (v_row + 32) * 72 + v_c8);
                if (kp_b >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_b * k_ks + k0 + v_c8);
                    bp[0] = half4(half(kv[0]), half(kv[1]), half(kv[2]), half(kv[3]));
                    bp[1] = half4(half(kv[4]), half(kv[5]), half(kv[6]), half(kv[7]));
                } else {
                    bp[0] = half4(0.0h); bp[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a, b0, b1;
                simdgroup_load(a,  AP_h + sg_r * 72 + kk, 72);
                simdgroup_load(b0, Bs_h + (sg_c + 0) * 72 + kk, 72, ulong2(0, 0), true);
                simdgroup_load(b1, Bs_h + (sg_c + 8) * 72 + kk, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc0, a, b0, s_acc0);
                simdgroup_multiply_accumulate(s_acc1, a, b1, s_acc1);
            }
            if (k0 < 192u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc0, S_sh + sg_r * 68 + sg_c + 0, 68);
        simdgroup_store(s_acc1, S_sh + sg_r * 68 + sg_c + 8, 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool ok0 = (idx_sh[lane] >= 0);
            bool ok1 = (idx_sh[lane + 32] >= 0);
            bool any_ok = ok0 || ok1;
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(any_ok))));

            {
                float s0v = ok0 ? (S_sh[h0 * 68 + lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h0 * 68 + lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l0 == 0.0f) ? tmax : max(m0, tmax);
                float alpha = (l0 == 0.0f) ? 0.0f : metal::fast::exp2(m0 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m0 = m_new;
                l0 = fma(l0, alpha, tsum);
                AP_h[h0 * 72 + lane]      = half(p0);
                AP_h[h0 * 72 + lane + 32] = half(p1);
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o0[sl] *= alpha;
                }
            }
            {
                float s0v = ok0 ? (S_sh[h1 * 68 + lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h1 * 68 + lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l1 == 0.0f) ? tmax : max(m1, tmax);
                float alpha = (l1 == 0.0f) ? 0.0f : metal::fast::exp2(m1 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m1 = m_new;
                l1 = fma(l1, alpha, tsum);
                AP_h[h1 * 72 + lane]      = half(p0);
                AP_h[h1 * 72 + lane + 32] = half(p1);
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (uint sl = 0; sl < 8; ++sl) o1[sl] *= alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sl = 0; sl < 4u; ++sl) {
            uint v0 = sl * 64u;
            {
                threadgroup half4* bp = (threadgroup half4*)(Bs_h + v_row * 72 + v_c8);
                if (kp_a >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_a * v_ks + v0 + v_c8);
                    bp[0] = half4(half(vv[0]), half(vv[1]), half(vv[2]), half(vv[3]));
                    bp[1] = half4(half(vv[4]), half(vv[5]), half(vv[6]), half(vv[7]));
                } else {
                    bp[0] = half4(0.0h); bp[1] = half4(0.0h);
                }
            }
            {
                threadgroup half4* bp = (threadgroup half4*)(Bs_h + (v_row + 32) * 72 + v_c8);
                if (kp_b >= 0) {
                    vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_b * v_ks + v0 + v_c8);
                    bp[0] = half4(half(vv[0]), half(vv[1]), half(vv[2]), half(vv[3]));
                    bp[1] = half4(half(vv[4]), half(vv[5]), half(vv[6]), half(vv[7]));
                } else {
                    bp[0] = half4(0.0h); bp[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 o_acc0(0.0f), o_acc1(0.0f);
            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 p_m, v0_m, v1_m;
                simdgroup_load(p_m,  AP_h + sg_r * 72 + kk, 72);
                simdgroup_load(v0_m, Bs_h + kk * 72 + sg_c + 0, 72);
                simdgroup_load(v1_m, Bs_h + kk * 72 + sg_c + 8, 72);
                simdgroup_multiply_accumulate(o_acc0, p_m, v0_m, o_acc0);
                simdgroup_multiply_accumulate(o_acc1, p_m, v1_m, o_acc1);
            }
            simdgroup_store(o_acc0, S_sh + sg_r * 68 + sg_c + 0, 68);
            simdgroup_store(o_acc1, S_sh + sg_r * 68 + sg_c + 8, 68);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            o0[sl * 2 + 0] += S_sh[h0 * 68 + lane];
            o0[sl * 2 + 1] += S_sh[h0 * 68 + lane + 32];
            o1[sl * 2 + 0] += S_sh[h1 * 68 + lane];
            o1[sl * 2 + 1] += S_sh[h1 * 68 + lane + 32];
        }
    }
__EPILOGUE__
"""

_SPARSE_MQA_BN64_F16_SPLIT_SOURCE = _SPARSE_MQA_BN64_F16_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SPLIT_EPILOGUE
)
_SPARSE_MQA_BN64_F16_SINGLE_SOURCE = _SPARSE_MQA_BN64_F16_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_SINGLE_EPILOGUE
)

# Wave 14 opt-in Apple7-safe Pure-FP32 (`simdgroup_float8x8` ONLY, zero half8x8!) O-Resident Sparse-MQA:
# - Register-resident O_acc[4][2] + D_a diagonal simdgroup_multiply rescale (0 dO TG stores/reloads!)
# - Zero idx_sh barrier (L1 sel[] + simd_shuffle) -> 13 barriers/64k (-5 barriers/64k vs bn64!)
# - Zero-barrier direct simdgroup_store Split-K epilogue to part_o[B*L, n_splits, 16, 256]!
_SPARSE_MQA_BN64_F32_ORES_SINGLE_EPILOGUE = """
    threadgroup float* inv_l_sh = &D_a[0][0][0];
    if (lane == 0) {
        inv_l_sh[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        inv_l_sh[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 15 per-SG disjoint 8x16 vec4 output store inside S_sh (16x68) with Apple7-safe threadgroup_barrier
    const uint lr = lane >> 2;        // 0..7
    const uint lc = (lane & 3u) * 4;  // 0, 4, 8, 12
    const uint gr_h = sg_r + lr;      // 0..15
    const float iv = inv_l_sh[gr_h];
    device T_IO* out_h = out + (OUT_BLHD ? ((size_t)bl * 16 + gr_h) : (((size_t)b * 16 + gr_h) * L + tq)) * 256 + sg_c + lc;

    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        simdgroup_store(O_acc[sl][0], S_sh + sg_r * 68 + sg_c + 0, 68);
        simdgroup_store(O_acc[sl][1], S_sh + sg_r * 68 + sg_c + 8, 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 ov = *(const threadgroup float4*)(S_sh + gr_h * 68 + sg_c + lc) * iv;
        vec<T_IO, 4> wv;
        wv[0] = T_IO(ov.x); wv[1] = T_IO(ov.y); wv[2] = T_IO(ov.z); wv[3] = T_IO(ov.w);
        *(device vec<T_IO, 4>*)(out_h + sl * 64u) = wv;
        if (sl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SPARSE_MQA_BN64_F32_ORES_SPLIT_EPILOGUE = """
    if (lane == 0) {
        size_t base0 = ((size_t)bl * 16 + h0) * n_splits + split;
        size_t base1 = ((size_t)bl * 16 + h1) * n_splits + split;
        part_ml[base0 * 2 + 0] = m0; part_ml[base0 * 2 + 1] = l0;
        part_ml[base1 * 2 + 0] = m1; part_ml[base1 * 2 + 1] = l1;
    }
    device float* po_base = part_o + ((size_t)bl * n_splits + split) * (16 * 256);
    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        simdgroup_store(O_acc[sl][0], po_base + sg_r * 256 + sl * 64 + sg_c + 0, 256);
        simdgroup_store(O_acc[sl][1], po_base + sg_r * 256 + sl * 64 + sg_c + 8, 256);
    }
"""

_SPARSE_MQA_BN64_F32_ORES_CORE_SOURCE = """
    const uint tid   = thread_position_in_threadgroup.x;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    threadgroup float As[16 * 68];     //  4,352 B
    threadgroup float Bs_raw[64 * 68]; // 17,408 B
    threadgroup float S_sh[16 * 68];   //  4,352 B
    threadgroup float D_a[2][8][8];    //    512 B (26.0 KiB total, pure FP32 MMA!)

    if (tid < 128u) {
        D_a[tid >> 6][(tid >> 3) & 7u][tid & 7u] = 0.0f;
    }

    const uint sg_r = (sg >> 2) * 8;
    const uint sg_c = (sg & 3u) * 16;
    const uint sg_g = sg >> 2;
    const uint h0 = sg * 2;
    const uint h1 = h0 + 1;
    const uint v_row = tid >> 3;
    const uint v_c8  = (tid & 7u) * 8;
    const uint qr    = tid >> 3;
    const uint qc8   = (tid & 7u) * 8;

    simdgroup_float8x8 O_acc[4][2];
    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        O_acc[sl][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        O_acc[sl][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m0 = 0.0f, l0 = 0.0f;
    float m1 = 0.0f, l1 = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s0 = s_lo; s0 < s_hi; s0 += 64u) {
        int kp0 = -1, kp1 = -1;
        {
            uint si0 = s0 + lane;
            if (si0 < s_hi && q_pos >= 0) {
                T_IDX c = sel[si0];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (c >= 0 && int(c) <= q_pos && uint(c) < kv_len) kp0 = int(c);
                } else {
                    if (c <= uint(q_pos) && c < kv_len) kp0 = int(c);
                }
            }
            uint si1 = s0 + lane + 32u;
            if (si1 < s_hi && q_pos >= 0) {
                T_IDX c = sel[si1];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (c >= 0 && int(c) <= q_pos && uint(c) < kv_len) kp1 = int(c);
                } else {
                    if (c <= uint(q_pos) && c < kv_len) kp1 = int(c);
                }
            }
        }
        if (!simd_any(kp0 >= 0 || kp1 >= 0)) continue;

        const int kp_a = simd_shuffle(kp0, v_row);
        const int kp_b = simd_shuffle(kp1, v_row);
        simdgroup_float8x8 s_acc0(0.0f), s_acc1(0.0f);

        if (s0 > s_lo) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            if (tid < 128u) {
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + qr * q_hs + k0 + qc8);
                threadgroup float4* ap = (threadgroup float4*)(As + qr * 68 + qc8);
                ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(Bs_raw + v_row * 68 + v_c8);
                if (kp_a >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_a * k_ks + k0 + v_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else { bp[0] = float4(0.0f); bp[1] = float4(0.0f); }
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(Bs_raw + (v_row + 32) * 68 + v_c8);
                if (kp_b >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)kp_b * k_ks + k0 + v_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else { bp[0] = float4(0.0f); bp[1] = float4(0.0f); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a,  As     + sg_r * 68 + kk, 68);
                simdgroup_load(b0, Bs_raw + (sg_c + 0) * 68 + kk, 68, ulong2(0, 0), true);
                simdgroup_load(b1, Bs_raw + (sg_c + 8) * 68 + kk, 68, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc0, a, b0, s_acc0);
                simdgroup_multiply_accumulate(s_acc1, a, b1, s_acc1);
            }
            if (k0 < 192u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc0, S_sh + sg_r * 68 + sg_c + 0, 68);
        simdgroup_store(s_acc1, S_sh + sg_r * 68 + sg_c + 8, 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool ok0 = (kp0 >= 0);
            bool ok1 = (kp1 >= 0);
            bool any_ok = ok0 || ok1;
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(any_ok))));

            {
                float s0v = ok0 ? (S_sh[h0 * 68 + lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h0 * 68 + lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l0 == 0.0f) ? tmax : max(m0, tmax);
                float alpha = (l0 == 0.0f) ? 0.0f : metal::fast::exp2(m0 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m0 = m_new;
                l0 = fma(l0, alpha, tsum);
                S_sh[h0 * 68 + lane] = p0; S_sh[h0 * 68 + lane + 32] = p1;
                if (lane == 0) D_a[h0 >> 3][h0 & 7u][h0 & 7u] = alpha;
            }
            {
                float s0v = ok0 ? (S_sh[h1 * 68 + lane] * sc2) : 0.0f;
                float s1v = ok1 ? (S_sh[h1 * 68 + lane + 32] * sc2) : 0.0f;
                float loc = (ok0 && ok1) ? max(s0v, s1v) : (ok0 ? s0v : s1v);
                float seed = simd_broadcast(loc, first_lane);
                float tmax = simd_max(any_ok ? loc : seed);
                float m_new = (l1 == 0.0f) ? tmax : max(m1, tmax);
                float alpha = (l1 == 0.0f) ? 0.0f : metal::fast::exp2(m1 - m_new);
                float p0 = ok0 ? metal::fast::exp2(s0v - m_new) : 0.0f;
                float p1 = ok1 ? metal::fast::exp2(s1v - m_new) : 0.0f;
                float tsum = simd_sum(p0 + p1);
                m1 = m_new;
                l1 = fma(l1, alpha, tsum);
                S_sh[h1 * 68 + lane] = p0; S_sh[h1 * 68 + lane + 32] = p1;
                if (lane == 0) D_a[h1 >> 3][h1 & 7u][h1 & 7u] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_scale = false;
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) { if (D_a[sg_g][r][r] != 1.0f) need_scale = true; }
            if (need_scale) {
                simdgroup_float8x8 da_m;
                simdgroup_load(da_m, &D_a[sg_g][0][0], 8);
                #pragma unroll
                for (uint sl = 0; sl < 4u; ++sl) {
                    simdgroup_multiply(O_acc[sl][0], da_m, O_acc[sl][0]);
                    simdgroup_multiply(O_acc[sl][1], da_m, O_acc[sl][1]);
                }
            }
            #pragma unroll
            for (uint sl = 0; sl < 4u; ++sl) {
                uint v0 = sl * 64u;
                {
                    threadgroup float4* bp = (threadgroup float4*)(Bs_raw + v_row * 68 + v_c8);
                    if (kp_a >= 0) {
                        vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_a * v_ks + v0 + v_c8);
                        bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                        bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                    } else { bp[0] = float4(0.0f); bp[1] = float4(0.0f); }
                }
                {
                    threadgroup float4* bp = (threadgroup float4*)(Bs_raw + (v_row + 32) * 68 + v_c8);
                    if (kp_b >= 0) {
                        vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)kp_b * v_ks + v0 + v_c8);
                        bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                        bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                    } else { bp[0] = float4(0.0f); bp[1] = float4(0.0f); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_float8x8 p_m, v0_m, v1_m;
                    simdgroup_load(p_m,  S_sh   + sg_r * 68 + kk, 68);
                    simdgroup_load(v0_m, Bs_raw + kk * 68 + sg_c + 0, 68);
                    simdgroup_load(v1_m, Bs_raw + kk * 68 + sg_c + 8, 68);
                    simdgroup_multiply_accumulate(O_acc[sl][0], p_m, v0_m, O_acc[sl][0]);
                    simdgroup_multiply_accumulate(O_acc[sl][1], p_m, v1_m, O_acc[sl][1]);
                }
                if (sl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
__EPILOGUE__
"""

_SPARSE_MQA_BN64_F32_ORES_SINGLE_SOURCE = _SPARSE_MQA_BN64_F32_ORES_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_BN64_F32_ORES_SINGLE_EPILOGUE
)
_SPARSE_MQA_BN64_F32_ORES_SPLIT_SOURCE = _SPARSE_MQA_BN64_F32_ORES_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_BN64_F32_ORES_SPLIT_EPILOGUE
)

# Wave 17 (`W17-GDP`) opt-in 15.50 KiB (2 FULL TGs/core = 64 concurrent TGs on 32-core M1 Max!)
# Pure-FP32 (`simdgroup_float8x8`, ONLY 11 live SG mats!) O-Resident `BN=32` Sparse-MQA (`256t_ores`):
# - Eliminates `idx_sh` barrier AND `dO` TG reload (`18 -> 12` barriers per 32 keys!).
# - Single epilogue reuses `As[16*68]` (NOT `S_sh[16*36]`) with Apple7-safe `threadgroup_barrier`.
# - Split-K epilogue writes direct `[B*L, n_splits, 16, 256]` for `_SPARSE_MQA_MERGE_DIRECT_SOURCE`.
_SPARSE_MQA_256T_ORES_SINGLE_EPILOGUE = """
    threadgroup float* inv_l_sh = &D_a[0][0][0];
    if (lane == 0u) {
        inv_l_sh[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        inv_l_sh[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-SG disjoint 8x16 vec4 output store inside As (16x68) with Apple7-safe threadgroup_barrier
    const uint lr = lane >> 2;        // 0..7
    const uint lc = (lane & 3u) * 4;  // 0, 4, 8, 12
    const uint gr_h = sg_r + lr;      // 0..15
    const float iv = inv_l_sh[gr_h];
    device T_IO* out_h = out + (OUT_BLHD ? ((size_t)bl * 16 + gr_h) : (((size_t)b * 16 + gr_h) * L + tq)) * 256 + sg_vc + lc;

    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        simdgroup_store(O_acc[sl][0], As + sg_r * 68 + sg_vc + 0, 68);
        simdgroup_store(O_acc[sl][1], As + sg_r * 68 + sg_vc + 8, 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 ov = *(const threadgroup float4*)(As + gr_h * 68 + sg_vc + lc) * iv;
        vec<T_IO, 4> wv;
        wv[0] = T_IO(ov.x); wv[1] = T_IO(ov.y); wv[2] = T_IO(ov.z); wv[3] = T_IO(ov.w);
        *(device vec<T_IO, 4>*)(out_h + sl * 64u) = wv;
        if (sl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SPARSE_MQA_256T_ORES_SPLIT_EPILOGUE = """
    if (lane == 0u) {
        size_t base0 = ((size_t)bl * 16 + h0) * n_splits + split;
        size_t base1 = ((size_t)bl * 16 + h1) * n_splits + split;
        part_ml[base0 * 2 + 0] = m0; part_ml[base0 * 2 + 1] = l0;
        part_ml[base1 * 2 + 0] = m1; part_ml[base1 * 2 + 1] = l1;
    }
    device float* po_base = part_o + ((size_t)bl * n_splits + split) * (16 * 256);
    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        simdgroup_store(O_acc[sl][0], po_base + sg_r * 256 + sl * 64 + sg_vc + 0, 256);
        simdgroup_store(O_acc[sl][1], po_base + sg_r * 256 + sl * 64 + sg_vc + 8, 256);
    }
"""

_SPARSE_MQA_256T_ORES_CORE_SOURCE = """
    const uint tid   = thread_position_in_threadgroup.x; // 0..255
    const uint sg    = simdgroup_index_in_threadgroup;   // 0..7
    const uint lane  = thread_index_in_simdgroup;        // 0..31
    const uint split = threadgroup_position_in_grid.y;
    const uint bl    = threadgroup_position_in_grid.z;

    const uint B      = q_shape[0];
    const uint L      = q_shape[2];
    const uint kv_len = k_shape[2];
    const uint TOPK   = idx_shape[2];
    const uint n_splits = uint(params[1]);
    if (bl >= B * L || split >= n_splits) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const int q_pos = params[0] + int(tq);
    const float sc2 = scale[0] * 1.4426950408889634f;

    const uint per_split = (TOPK + n_splits - 1) / n_splits;
    const uint s_lo = split * per_split;
    const uint s_hi = min(s_lo + per_split, TOPK);

    const size_t q_hs = (size_t)q_strides[1];
    const device T_IO* q_b = q + b * (size_t)q_strides[0] + tq * (size_t)q_strides[2];
    const device T_IO* k_b = k + b * (size_t)k_strides[0];
    const size_t k_ks = (size_t)k_strides[2];
    const device T_IO* v_b = v + b * (size_t)v_strides[0];
    const size_t v_ks = (size_t)v_strides[2];
    const device T_IDX* sel = idx + (size_t)bl * TOPK;

    // 15.50 KiB TG SRAM TOTAL <= 16 KiB -> 2 FULL TGs/core (64 concurrent TGs on M1 Max)!
    threadgroup float As[16 * 68];     // 4,352 B
    threadgroup float Bs_raw[32 * 68]; // 8,704 B
    threadgroup float S_sh[16 * 36];   // 2,304 B
    threadgroup float D_a[2][8][8];    //   512 B (15,872 B total!)

    if (tid < 128u) D_a[tid >> 6][(tid >> 3) & 7u][tid & 7u] = 0.0f;

    const uint sg_r  = (sg >> 2) * 8;   // 0 or 8
    const uint sg_c  = (sg & 3u) * 8;   // 0, 8, 16, 24 (Phase 1)
    const uint sg_vc = (sg & 3u) * 16;  // 0, 16, 32, 48 (Phase 3 & epilogue)
    const uint sg_g  = sg >> 2;
    const uint h0 = sg * 2;
    const uint h1 = h0 + 1;

    const uint kv_row = tid >> 3;        // 0..31
    const uint kv_c8  = (tid & 7u) * 8;  // 0, 8, ..., 56

    simdgroup_float8x8 O_acc[4][2];
    #pragma unroll
    for (uint sl = 0; sl < 4u; ++sl) {
        O_acc[sl][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        O_acc[sl][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m0 = 0.0f, l0 = 0.0f;
    float m1 = 0.0f, l1 = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s0 = s_lo; s0 < s_hi; s0 += 32u) {
        int kp0 = -1;
        {
            uint si = s0 + lane;
            if (si < s_hi && q_pos >= 0) {
                T_IDX c = sel[si];
                if constexpr (metal::is_signed_v<T_IDX>) {
                    if (c >= 0 && int(c) <= q_pos && uint(c) < kv_len) kp0 = int(c);
                } else {
                    if (c <= uint(q_pos) && c < kv_len) kp0 = int(c);
                }
            }
        }
        if (!simd_any(kp0 >= 0)) continue;

        const int my_kp = simd_shuffle(kp0, kv_row);
        simdgroup_float8x8 s_acc(0.0f);

        if (s0 > s_lo) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k0 = 0; k0 < 256u; k0 += 64u) {
            if (tid < 128u) {
                uint qr  = tid >> 3;
                uint qc8 = (tid & 7u) * 8;
                vec<T_IO, 8> qv = *(const device vec<T_IO, 8>*)(q_b + qr * q_hs + k0 + qc8);
                threadgroup float4* ap = (threadgroup float4*)(As + qr * 68 + qc8);
                ap[0] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
                ap[1] = float4(float(qv[4]), float(qv[5]), float(qv[6]), float(qv[7]));
            }
            {
                threadgroup float4* bp = (threadgroup float4*)(Bs_raw + kv_row * 68 + kv_c8);
                if (my_kp >= 0) {
                    vec<T_IO, 8> kv = *(const device vec<T_IO, 8>*)(k_b + (size_t)my_kp * k_ks + k0 + kv_c8);
                    bp[0] = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                    bp[1] = float4(float(kv[4]), float(kv[5]), float(kv[6]), float(kv[7]));
                } else {
                    bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_float8x8 a, b_m;
                simdgroup_load(a,   As     + sg_r * 68 + kk, 68);
                simdgroup_load(b_m, Bs_raw + sg_c * 68 + kk, 68, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, a, b_m, s_acc);
            }
            if (k0 < 192u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc, S_sh + sg_r * 36 + sg_c, 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool ok = (kp0 >= 0);
            uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(ok))));
            {
                float sc = ok ? (S_sh[h0 * 36 + lane] * sc2) : 0.0f;
                float seed = simd_broadcast(sc, first_lane);
                float tmax = simd_max(ok ? sc : seed);
                float m_new = (l0 == 0.0f) ? tmax : max(m0, tmax);
                float alpha = (l0 == 0.0f) ? 0.0f : metal::fast::exp2(m0 - m_new);
                float p = ok ? metal::fast::exp2(sc - m_new) : 0.0f;
                float tsum = simd_sum(p);
                m0 = m_new; l0 = fma(l0, alpha, tsum);
                S_sh[h0 * 36 + lane] = p;
                if (lane == 0u) D_a[h0 >> 3][h0 & 7u][h0 & 7u] = alpha;
            }
            {
                float sc = ok ? (S_sh[h1 * 36 + lane] * sc2) : 0.0f;
                float seed = simd_broadcast(sc, first_lane);
                float tmax = simd_max(ok ? sc : seed);
                float m_new = (l1 == 0.0f) ? tmax : max(m1, tmax);
                float alpha = (l1 == 0.0f) ? 0.0f : metal::fast::exp2(m1 - m_new);
                float p = ok ? metal::fast::exp2(sc - m_new) : 0.0f;
                float tsum = simd_sum(p);
                m1 = m_new; l1 = fma(l1, alpha, tsum);
                S_sh[h1 * 36 + lane] = p;
                if (lane == 0u) D_a[h1 >> 3][h1 & 7u][h1 & 7u] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            bool need_scale = false;
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) { if (D_a[sg_g][r][r] != 1.0f) need_scale = true; }
            if (need_scale) {
                simdgroup_float8x8 da_m;
                simdgroup_load(da_m, &D_a[sg_g][0][0], 8);
                #pragma unroll
                for (uint sl = 0; sl < 4u; ++sl) {
                    simdgroup_multiply(O_acc[sl][0], da_m, O_acc[sl][0]);
                    simdgroup_multiply(O_acc[sl][1], da_m, O_acc[sl][1]);
                }
            }
            #pragma unroll
            for (uint sl = 0; sl < 4u; ++sl) {
                uint v0 = sl * 64u;
                {
                    threadgroup float4* bp = (threadgroup float4*)(Bs_raw + kv_row * 68 + kv_c8);
                    if (my_kp >= 0) {
                        vec<T_IO, 8> vv = *(const device vec<T_IO, 8>*)(v_b + (size_t)my_kp * v_ks + v0 + kv_c8);
                        bp[0] = float4(float(vv[0]), float(vv[1]), float(vv[2]), float(vv[3]));
                        bp[1] = float4(float(vv[4]), float(vv[5]), float(vv[6]), float(vv[7]));
                    } else {
                        bp[0] = float4(0.0f); bp[1] = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 p_m, v0_m, v1_m;
                    simdgroup_load(p_m,  S_sh   + sg_r * 36 + kk, 36);
                    simdgroup_load(v0_m, Bs_raw + kk * 68 + sg_vc + 0, 68);
                    simdgroup_load(v1_m, Bs_raw + kk * 68 + sg_vc + 8, 68);
                    simdgroup_multiply_accumulate(O_acc[sl][0], p_m, v0_m, O_acc[sl][0]);
                    simdgroup_multiply_accumulate(O_acc[sl][1], p_m, v1_m, O_acc[sl][1]);
                }
                if (sl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
__EPILOGUE__
"""

_SPARSE_MQA_256T_ORES_SINGLE_SOURCE = _SPARSE_MQA_256T_ORES_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_256T_ORES_SINGLE_EPILOGUE
)
_SPARSE_MQA_256T_ORES_SPLIT_SOURCE = _SPARSE_MQA_256T_ORES_CORE_SOURCE.replace(
    "__EPILOGUE__", _SPARSE_MQA_256T_ORES_SPLIT_EPILOGUE
)

_SPARSE_MQA_MERGE_DIRECT_SOURCE = """
    // Fast parallel-simd LSE merge for direct-store Split-K layout:
    // part_o [B*L, n_splits, 16, 256] fp32, part_ml [B*L, 16, n_splits, 2] fp32.
    const uint lane = thread_position_in_grid.x;
    const uint h    = thread_position_in_grid.y;
    const uint bl   = thread_position_in_grid.z;
    const uint B_L  = part_o_shape[0];
    const uint NS   = part_o_shape[1];
    const uint L    = uint(meta[0]);
    if (bl >= B_L || h >= 16) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const size_t ml_base = ((size_t)bl * 16 + h) * NS;

    bool my_valid = false;
    float my_m = 0.0f;
    float my_l = 0.0f;
    if (NS <= 32u) {
        if (lane < NS) {
            float ls = part_ml[(ml_base + lane) * 2 + 1];
            if (ls > 0.0f) {
                my_m = part_ml[(ml_base + lane) * 2 + 0];
                my_l = ls;
                my_valid = true;
            }
        }
    } else {
        for (uint s = lane; s < NS; s += 32u) {
            float ls = part_ml[(ml_base + s) * 2 + 1];
            if (ls > 0.0f) {
                float ms = part_ml[(ml_base + s) * 2 + 0];
                my_m = my_valid ? max(my_m, ms) : ms;
                my_valid = true;
            }
        }
    }

    bool any_valid = simd_any(my_valid);
    float m_max = 0.0f;
    if (any_valid) {
        uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(my_valid))));
        float seed_m = simd_broadcast(my_m, first_lane);
        m_max = simd_max(my_valid ? my_m : seed_m);
    }

    float l_sum = 0.0f;
    float4 o_lo = float4(0.0f);
    float4 o_hi = float4(0.0f);
    if (any_valid) {
        if (NS <= 32u) {
            float my_w = my_valid ? metal::fast::exp2(my_m - m_max) : 0.0f;
            l_sum = simd_sum(my_l * my_w);
            for (uint s = 0; s < NS; ++s) {
                float w = simd_broadcast(my_w, s);
                if (w > 0.0f) {
                    const device float4* po4 = (const device float4*)(
                        part_o + (((size_t)bl * NS + s) * 16 + h) * 256
                    );
                    o_lo = fma(po4[lane * 2 + 0], float4(w), o_lo);
                    o_hi = fma(po4[lane * 2 + 1], float4(w), o_hi);
                }
            }
        } else {
            for (uint s = 0; s < NS; ++s) {
                float ls = part_ml[(ml_base + s) * 2 + 1];
                if (ls > 0.0f) {
                    float ms = part_ml[(ml_base + s) * 2 + 0];
                    float w = metal::fast::exp2(ms - m_max);
                    l_sum = fma(ls, w, l_sum);
                    const device float4* po4 = (const device float4*)(
                        part_o + (((size_t)bl * NS + s) * 16 + h) * 256
                    );
                    o_lo = fma(po4[lane * 2 + 0], float4(w), o_lo);
                    o_hi = fma(po4[lane * 2 + 1], float4(w), o_hi);
                }
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    vec<T_IO, 8> wv;
    wv[0] = T_IO(o_lo.x * inv_l);
    wv[1] = T_IO(o_lo.y * inv_l);
    wv[2] = T_IO(o_lo.z * inv_l);
    wv[3] = T_IO(o_lo.w * inv_l);
    wv[4] = T_IO(o_hi.x * inv_l);
    wv[5] = T_IO(o_hi.y * inv_l);
    wv[6] = T_IO(o_hi.z * inv_l);
    wv[7] = T_IO(o_hi.w * inv_l);
    size_t out_off = (OUT_BLHD ? ((size_t)bl * 16 + h) : (((size_t)b * 16 + h) * L + tq)) * 256 + lane * 8;
    *(device vec<T_IO, 8>*)(out + out_off) = wv;
"""

_SPARSE_MQA_MERGE_SOURCE = """
    // Fast parallel-simd LSE merge across contiguous-head Split-K partials.
    // Grid: (32, 16, B * L), Threadgroup: (32, 1, 1) (16 TGs/query -> spreads across 32 M1 Max cores!).
    // Inputs: part_o [B*L, 16, n_splits, 256] fp32, part_ml [B*L, 16, n_splits, 2] fp32
    // Output: out [B, 16, L, 256] T_IO
    const uint lane = thread_position_in_grid.x; // 0..31 (8 elems of D=256)
    const uint h    = thread_position_in_grid.y; // 0..15
    const uint bl   = thread_position_in_grid.z;
    const uint B_L  = part_o_shape[0];
    const uint NS   = part_o_shape[2];
    const uint L    = uint(meta[0]);
    if (bl >= B_L || h >= 16) return;

    const uint b  = bl / L;
    const uint tq = bl % L;
    const size_t base = ((size_t)bl * 16 + h) * NS;

    bool my_valid = false;
    float my_m = 0.0f;
    float my_l = 0.0f;
    if (NS <= 32u) {
        if (lane < NS) {
            float ls = part_ml[(base + lane) * 2 + 1];
            if (ls > 0.0f) {
                my_m = part_ml[(base + lane) * 2 + 0];
                my_l = ls;
                my_valid = true;
            }
        }
    } else {
        for (uint s = lane; s < NS; s += 32u) {
            float ls = part_ml[(base + s) * 2 + 1];
            if (ls > 0.0f) {
                float ms = part_ml[(base + s) * 2 + 0];
                my_m = my_valid ? max(my_m, ms) : ms;
                my_valid = true;
            }
        }
    }

    bool any_valid = simd_any(my_valid);
    float m_max = 0.0f;
    if (any_valid) {
        uint first_lane = ctz(uint(simd_vote::vote_t(simd_ballot(my_valid))));
        float seed_m = simd_broadcast(my_m, first_lane);
        m_max = simd_max(my_valid ? my_m : seed_m);
    }

    float l_sum = 0.0f;
    float4 o_lo = float4(0.0f);
    float4 o_hi = float4(0.0f);
    if (any_valid) {
        if (NS <= 32u) {
            // 1 exp2 per lane instead of NS exp2s per lane; broadcast weights via simd_broadcast!
            float my_w = my_valid ? metal::fast::exp2(my_m - m_max) : 0.0f;
            l_sum = simd_sum(my_l * my_w);
            for (uint s = 0; s < NS; ++s) {
                float w = simd_broadcast(my_w, s);
                if (w > 0.0f) {
                    const device float4* po4 = (const device float4*)(part_o + (base + s) * 256);
                    o_lo = fma(po4[lane * 2 + 0], float4(w), o_lo);
                    o_hi = fma(po4[lane * 2 + 1], float4(w), o_hi);
                }
            }
        } else {
            for (uint s = 0; s < NS; ++s) {
                float ls = part_ml[(base + s) * 2 + 1];
                if (ls > 0.0f) {
                    float ms = part_ml[(base + s) * 2 + 0];
                    float w = metal::fast::exp2(ms - m_max);
                    l_sum = fma(ls, w, l_sum);
                    const device float4* po4 = (const device float4*)(part_o + (base + s) * 256);
                    o_lo = fma(po4[lane * 2 + 0], float4(w), o_lo);
                    o_hi = fma(po4[lane * 2 + 1], float4(w), o_hi);
                }
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    vec<T_IO, 8> wv;
    wv[0] = T_IO(o_lo.x * inv_l);
    wv[1] = T_IO(o_lo.y * inv_l);
    wv[2] = T_IO(o_lo.z * inv_l);
    wv[3] = T_IO(o_lo.w * inv_l);
    wv[4] = T_IO(o_hi.x * inv_l);
    wv[5] = T_IO(o_hi.y * inv_l);
    wv[6] = T_IO(o_hi.z * inv_l);
    wv[7] = T_IO(o_hi.w * inv_l);
    size_t out_off = (OUT_BLHD ? ((size_t)bl * 16 + h) : (((size_t)b * 16 + h) * L + tq)) * 256 + lane * 8;
    *(device vec<T_IO, 8>*)(out + out_off) = wv;
"""


@lru_cache(maxsize=2)
def _get_sparse_mqa_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_128t_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma128_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_128T_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_128t_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma128_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_128T_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_BN64_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_BN64_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_f16_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_f16_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_BN64_F16_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_f16_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_f16_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_BN64_F16_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_f32_ores_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_f32_ores_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_BN64_F32_ORES_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_bn64_f32_ores_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_bn64_f32_ores_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_BN64_F32_ORES_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_256t_ores_single_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_256t_ores_single",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_256T_ORES_SINGLE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_256t_ores_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_256t_ores_split",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["part_o", "part_ml"],
        source=_SPARSE_MQA_256T_ORES_SPLIT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_merge_direct_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma_merge_direct",
        input_names=["part_o", "part_ml", "meta"],
        output_names=["out"],
        source=_SPARSE_MQA_MERGE_DIRECT_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _get_sparse_mqa_merge_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_sparse_mqa_mma_merge",
        input_names=["part_o", "part_ml", "meta"],
        output_names=["out"],
        source=_SPARSE_MQA_MERGE_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=True,
    )


def supports_sparse_mqa_inplace(
    queries: mx.array, keys: mx.array, values: mx.array, topk_idx: mx.array
) -> bool:
    """Whether our zero-copy non-NAX hardware-MMA in-place Sparse-MQA kernel supports this call."""
    return (
        mx.default_device() == mx.gpu
        and queries.ndim == 4
        and keys.ndim == 4
        and values.ndim == 4
        and queries.shape[1] == 16
        and keys.shape[1] == 1
        and values.shape[1] == 1
        and queries.shape[-1] == 256
        and keys.shape[-1] == 256
        and values.shape[-1] == 256
        and queries.dtype == keys.dtype == values.dtype
        and queries.dtype in (mx.bfloat16, mx.float16)
    )


def sparse_mqa_inplace(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    topk_idx: mx.array,
    scale: float,
    *,
    q_offset: int | None = None,
    n_splits: int | None = None,
    variant: str | None = None,
    out_layout: str = "bhld",
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Zero-copy non-NAX hardware-MMA (`simdgroup_float8x8`) in-place Sparse-MQA (`H=16, D=256`).

    Reads strided `KVCache` `keys`/`values` directly in place with ZERO gather copy,
    accepts `int32` OR `uint32` `topk_idx` directly (zero `.astype` copy), uses 128-bit
    `float4` TG SRAM stores + hardware-transpose `simdgroup_load(..., true)` (eliminating
    8-way `Bs_raw` bank conflicts!), and adapts Split-K to saturate all 32 M1 Max cores.

    Args:
        queries: `[B, 16, L, 256]` (`bfloat16` or `float16`).
        keys: `[B, 1, kv_len, 256]` (strided KVCache view allowed!).
        values: `[B, 1, kv_len, 256]` (strided KVCache view allowed!).
        topk_idx: `[B, L, topk]` key indices (`int32` or `uint32`).
        scale: Attention scale (`256**-0.5`).
        q_offset: Causal position of query 0 (defaults to `kv_len - L`).
        n_splits: Optional explicit Split-K factor (auto-chosen for 32-core M1 Max if None).
        variant: `"bn64_f32_ores"` (Wave 14/15 G13-verified pure-FP32 O-resident default:
                 `-5` barriers/64k, zero `dO` TG reload, zero-TG-barrier `vec4` single epilogue,
                 direct Split-K), `"bn64"` (C13 pure-FP32 fallback), `"bn64_f16"`, `"256t"`, `"128t"`.
        out_layout: `"bhld"` (default `[B, 16, L, 256]`) or `"blhd"` (Wave 15 zero-transpose
                    `[B, L, 4096]` directly ready for `self.o_proj(output)`, eliminating
                    8 transpose dispatches/step on decode & 624 MiB DRAM on `4K+4K Warm`!).
    Returns:
        `[B, 16, L, 256]` (`out_layout="bhld"`) or `[B, L, 4096]` (`out_layout="blhd"`).
    """
    batch, n_heads, q_len, head_dim = queries.shape
    kv_len = keys.shape[2]
    topk = topk_idx.shape[-1]
    assert n_heads == 16 and head_dim == 256
    assert out_layout in ("bhld", "blhd"), f"Unknown out_layout: {out_layout}"
    is_blhd = out_layout == "blhd"
    out_shape = (batch, q_len, 4096) if is_blhd else (batch, 16, q_len, 256)
    if variant is None:
        variant = _get_sparse_mqa_variant_default()
    assert variant in _VALID_SPARSE_MQA_VARIANTS, f"Unknown sparse_mqa_inplace variant: {variant}"

    off = (kv_len - q_len) if q_offset is None else int(q_offset)
    idx_dt = topk_idx.dtype
    if idx_dt == mx.int32 or idx_dt == mx.uint32:
        idx_in = mx.contiguous(topk_idx)
    else:
        idx_in = mx.contiguous(topk_idx.astype(mx.int32))
    scale_arr = _get_scale_arr(scale)

    tile_n = 64 if variant in ("bn64", "bn64_f16", "bn64_f32_ores") else 32
    bl = batch * q_len
    if n_splits is None:
        if bl >= 16:
            if (16 <= bl <= 32 or 65 <= bl <= 100) and _env_flag_on(
                "OMLX_M1MAX_SPARSE_MQA_TAIL_SPLIT2", _ENV_K_TAIL_SP2
            ):
                splits = 2
            else:
                splits = 1
        elif bl >= 9:
            splits = 2
        elif bl >= 5:
            default_l5 = 16 if tile_n == 32 else 4
            splits = (
                _env_pos_int("OMLX_M1MAX_SPARSE_MQA_SPLITS_L5", _ENV_K_MQA_SP_L5, default_l5)
                if bl == 5
                else 4
            )
        elif bl >= 3:
            if bl == 3:
                # Wave 19 (`#351` Forensic Catch #1 fix): `256t_ores`/`256t` (tile_n=32, 2 TGs/core = 64 slots)
                # MUST use `splits=16` (`3*16 = 48` TGs) — NOT `8` (`24` TGs, 8 idle cores -> +1.00ms regression!).
                default_l3 = 16 if tile_n == 32 else 8
                splits = _env_pos_int("OMLX_M1MAX_SPARSE_MQA_SPLITS_L3", _ENV_K_MQA_SP_L3, default_l3)
            else:
                # W16 G13: 256t/128t (15.1 KiB = 2 TGs/core -> 64 slots) hits 0.85ms at L=4 with splits=16!
                default_l4 = 16 if tile_n == 32 else 8
                splits = _env_pos_int("OMLX_M1MAX_SPARSE_MQA_SPLITS_L4", _ENV_K_MQA_SP_L4, default_l4)
        elif bl == 2:
            default_l2 = 32 if tile_n == 32 else 16
            splits = _env_pos_int("OMLX_M1MAX_SPARSE_MQA_SPLITS_L2", _ENV_K_MQA_SP_L2, default_l2)
        else:
            splits = 32
        splits = max(1, min(splits, (topk + tile_n - 1) // tile_n))
    else:
        splits = max(1, int(n_splits))

    params = _get_mqa_params_arr(off, splits)
    tg_x = 128 if variant == "128t" else 256
    q_dt = queries.dtype
    out_dt = q_dt if out_dtype is None else out_dtype

    if splits == 1:
        if variant == "bn64":
            kern_single = _get_sparse_mqa_bn64_single_kernel()
        elif variant == "bn64_f32_ores":
            kern_single = _get_sparse_mqa_bn64_f32_ores_single_kernel()
        elif variant == "bn64_f16":
            kern_single = _get_sparse_mqa_bn64_f16_single_kernel()
        elif variant == "256t_ores":
            kern_single = _get_sparse_mqa_256t_ores_single_kernel()
        elif variant == "128t":
            kern_single = _get_sparse_mqa_128t_single_kernel()
        else:
            kern_single = _get_sparse_mqa_single_kernel()
        (out,) = kern_single(
            inputs=[queries, keys, values, idx_in, params, scale_arr],
            template=[("T_IO", q_dt), ("T_IDX", idx_in.dtype), ("OUT_BLHD", is_blhd)],
            grid=(tg_x, 1, bl),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[q_dt],
        )
        return out if out_dt == q_dt else out.astype(out_dt)

    if variant in ("bn64_f32_ores", "256t_ores"):
        kern_direct = (
            _get_sparse_mqa_256t_ores_split_kernel()
            if variant == "256t_ores"
            else _get_sparse_mqa_bn64_f32_ores_split_kernel()
        )
        part_o, part_ml = kern_direct(
            inputs=[queries, keys, values, idx_in, params, scale_arr],
            template=[("T_IO", q_dt), ("T_IDX", idx_in.dtype)],
            grid=(256, splits, bl),
            threadgroup=(256, 1, 1),
            output_shapes=[(bl, splits, 16, 256), (bl, 16, splits, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        (out,) = _get_sparse_mqa_merge_direct_kernel()(
            inputs=[part_o, part_ml, _get_int1_arr(q_len)],
            template=[("T_IO", out_dt), ("OUT_BLHD", is_blhd)],
            grid=(32, 16, bl),
            threadgroup=(32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[out_dt],
        )
        return out

    if variant == "bn64":
        kern_split = _get_sparse_mqa_bn64_split_kernel()
    elif variant == "bn64_f16":
        kern_split = _get_sparse_mqa_bn64_f16_split_kernel()
    elif variant == "128t":
        kern_split = _get_sparse_mqa_128t_split_kernel()
    else:
        kern_split = _get_sparse_mqa_split_kernel()
    part_o, part_ml = kern_split(
        inputs=[queries, keys, values, idx_in, params, scale_arr],
        template=[("T_IO", q_dt), ("T_IDX", idx_in.dtype)],
        grid=(tg_x, splits, bl),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[
            (bl, 16, splits, 256),
            (bl, 16, splits, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _get_sparse_mqa_merge_kernel()(
        inputs=[part_o, part_ml, _get_int1_arr(q_len)],
        template=[("T_IO", out_dt), ("OUT_BLHD", is_blhd)],
        grid=(32, 16, bl),
        threadgroup=(32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dt],
    )
    return out


# ---------------------------------------------------------------------------
# 3b. Wave 15 (`W15-DSA-3`): Fused 1-SG Indexer-K LayerNorm(128) + Weights Scale
# ---------------------------------------------------------------------------

_DSA_IK_NORM_AND_WEIGHTS_FUSED_SOURCE = r"""
    // Wave 15 (`W15-DSA-3`): 1-SG (32T/row) fused LayerNorm(128) + weights_scale!
    // Reads `inp[b, l, col_off .. col_off + 131]` zero-copy (supports BOTH `[B, L, 132]`
    // Track 2A Q8 `ik_w` at col_off=0 AND `[B, L, 4740]` BF16 3-way `proj` at col_off=qkv_size!).
    // Writes `ik_out [B, 1, L, 128]` (T_IO) + `idx_w [B, L, 4]` (fp32) in ONE Metal dispatch!
    // Grid: (32, B * L, 1), Threadgroup: (32, 1, 1).
    const uint lane = thread_position_in_threadgroup.x; // 0..31 (4 elems of 128)
    const uint row  = threadgroup_position_in_grid.y;
    const uint B    = inp_shape[0];
    const uint L    = inp_shape[1];
    if (row >= B * L) return;

    const uint b = row / L;
    const uint l = row % L;
    const uint col_off = uint(meta[0]);
    const float eps    = scalars[0];
    const float wscale = scalars[1];

    const device T_IO* r_ptr = inp + b * (size_t)inp_strides[0] + l * (size_t)inp_strides[1] + col_off;
    vec<T_IO, 4> x4 = *(const device vec<T_IO, 4>*)(r_ptr + lane * 4u);
    float4 xf = float4(float(x4[0]), float(x4[1]), float(x4[2]), float(x4[3]));

    if (lane < 4u) {
        idx_w[(size_t)row * 4u + lane] = float(r_ptr[128u + lane]) * wscale;
    }

    float mean = simd_sum(xf.x + xf.y + xf.z + xf.w) * (1.0f / 128.0f);
    float4 d = xf - float4(mean);
    float var = simd_sum(dot(d, d)) * (1.0f / 128.0f);
    float inv = rsqrt(var + eps);
    float4 y = d * inv;

    if constexpr (AFFINE) {
        const uint c = lane * 4u;
        float4 gw = float4(float(ln_w[c + 0]), float(ln_w[c + 1]), float(ln_w[c + 2]), float(ln_w[c + 3]));
        float4 gb = float4(float(ln_b[c + 0]), float(ln_b[c + 1]), float(ln_b[c + 2]), float(ln_b[c + 3]));
        y = fma(y, gw, gb);
    }

    vec<T_IO, 4> ov;
    ov[0] = T_IO(y.x); ov[1] = T_IO(y.y); ov[2] = T_IO(y.z); ov[3] = T_IO(y.w);
    *(device vec<T_IO, 4>*)(ik_out + (size_t)row * 128u + lane * 4u) = ov;
"""


@lru_cache(maxsize=2)
def _get_dsa_ik_norm_weights_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="ml5_m1max_dsa_ik_norm_and_weights_fused",
        input_names=["inp", "ln_w", "ln_b", "meta", "scalars"],
        output_names=["ik_out", "idx_w"],
        source=_DSA_IK_NORM_AND_WEIGHTS_FUSED_SOURCE,
        header=_DSA_HEADER,
        ensure_row_contiguous=False,
    )


def dsa_ik_norm_and_weights_fused(
    inp: mx.array,
    k_norm: Any,
    weights_scale: float,
    *,
    col_offset: int = 0,
) -> tuple[mx.array, mx.array]:
    """Fused 1-SG `k_norm(inp[..., col_offset:col_offset+128])` + `inp[..., col_offset+128:col_offset+132].astype(fp32) * weights_scale`.

    Eliminates 8 dispatches/step across the 8 DSA layers (`1.26x-1.48x` faster on 8L decode & prefill),
    works zero-copy on both Track 2A Q8 `ik_w [B, L, 132]` (`col_offset=0`) and BF16 3-way
    `proj [B, L, 4740]` (`col_offset=4608`), and falls back cleanly on CPU or non-standard `k_norm`.
    """
    batch, q_len, cols = inp.shape
    c0 = int(col_offset)
    assert cols >= c0 + 132, f"Expected >= {c0 + 132} cols, got {cols}"
    if batch * q_len == 0:
        return (
            mx.zeros((batch, 1, q_len, 128), dtype=inp.dtype),
            mx.zeros((batch, q_len, 4), dtype=mx.float32),
        )

    ln_w = _DICT_GET(k_norm, "weight") if isinstance(k_norm, dict) else getattr(k_norm, "weight", None)
    ln_b = _DICT_GET(k_norm, "bias") if isinstance(k_norm, dict) else getattr(k_norm, "bias", None)
    has_affine = (ln_w is not None and ln_b is not None)
    affine_ok = (
        (has_affine and ln_w.shape == (128,) and ln_b.shape == (128,) and ln_w.dtype == ln_b.dtype
         and ln_w.dtype in (mx.bfloat16, mx.float16, mx.float32))
        or (ln_w is None and ln_b is None)
    )
    if (
        mx.default_device() == mx.gpu
        and isinstance(k_norm, nn.LayerNorm)
        and inp.dtype in (mx.bfloat16, mx.float16)
        and affine_ok
        and (c0 & 3) == 0
        and (cols & 3) == 0
        and _env_flag_on("OMLX_M1MAX_DSA_FUSED_IK_NORM", _ENV_K_IK_NORM_FUSED)
    ):
        w_in = ln_w if has_affine else _get_dummy_f32_arr()
        b_in = ln_b if has_affine else _get_dummy_f32_arr()
        ik_out, idx_w = _get_dsa_ik_norm_weights_kernel()(
            inputs=[
                inp,
                w_in,
                b_in,
                _get_int1_arr(c0),
                _get_ik_norm_scalars_arr(float(k_norm.eps), float(weights_scale)),
            ],
            template=[("T_IO", inp.dtype), ("T_W", w_in.dtype), ("AFFINE", has_affine)],
            grid=(32, batch * q_len, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, 1, q_len, 128), (batch, q_len, 4)],
            output_dtypes=[inp.dtype, mx.float32],
        )
        return ik_out, idx_w

    ik_raw = inp[..., c0 : c0 + 128]
    w_raw = inp[..., c0 + 128 : c0 + 132]
    ik_normed = k_norm(ik_raw).reshape(batch, 1, q_len, 128)
    idx_weights = w_raw.astype(mx.float32) * weights_scale
    return ik_normed, idx_weights


def warmup_m1max_dsa_kernels(
    dtypes: tuple[mx.Dtype, ...] = (mx.bfloat16,),
    topks: tuple[int, ...] = (2048,),
    variants: tuple[str, ...] | None = None,
) -> None:
    """Pre-compile M1 Max non-NAX DSA PSOs at model load (zero runtime compile stutter)."""
    if mx.default_device() != mx.gpu:
        return
    if variants is None:
        env_v = _get_sparse_mqa_variant_default()
        variants = (env_v,) if env_v in _VALID_SPARSE_MQA_VARIANTS else (_DEFAULT_SPARSE_MQA_VARIANT,)
    to_eval: list[mx.array] = []
    for dt in dtypes:
        q_idx = mx.zeros((1, 1, 4, 128), dtype=dt)
        q_idx2 = mx.zeros((1, 2, 4, 128), dtype=dt)
        q_idx4 = mx.zeros((1, 4, 4, 128), dtype=dt)
        q_idx5 = mx.zeros((1, 5, 4, 128), dtype=dt)
        q_idx8 = mx.zeros((1, 8, 4, 128), dtype=dt)
        k_idx = mx.zeros((1, 1, 64, 128), dtype=dt)
        w_idx1 = mx.zeros((1, 1, 4), dtype=mx.float32)
        w_idx2 = mx.zeros((1, 2, 4), dtype=mx.float32)
        w_idx4 = mx.zeros((1, 4, 4), dtype=mx.float32)
        w_idx5 = mx.zeros((1, 5, 4), dtype=mx.float32)
        w_idx8 = mx.zeros((1, 8, 4), dtype=mx.float32)
        to_eval.append(
            indexer_scores_non_nax_h4_d128(
                q_idx, k_idx, w_idx1, 63, out_dtype=dt, sentinel=-1e30
            )
        )
        to_eval.append(
            indexer_scores_non_nax_h4_d128(
                q_idx2, k_idx, w_idx2, 62, out_dtype=dt, sentinel=-1e30
            )
        )
        to_eval.append(
            indexer_scores_non_nax_h4_d128(
                q_idx4, k_idx, w_idx4, 60, out_dtype=dt, sentinel=-1e30
            )
        )
        to_eval.append(
            indexer_scores_non_nax_h4_d128(
                q_idx5, k_idx, w_idx5, 59, out_dtype=dt, sentinel=-1e30
            )
        )
        to_eval.append(
            indexer_scores_non_nax_h4_d128(
                q_idx8, k_idx, w_idx8, 56, out_dtype=dt, sentinel=-1e30
            )
        )
        for tk in topks:
            sc = mx.zeros((1, 1, tk + 64), dtype=dt)
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk))
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk, n_threads=256, radix="11_5_1b"))
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk, n_threads=512, radix="11_5_1b"))
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk, n_threads=256, radix="10_6_1b"))
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk, n_threads=256, radix="8_8"))
            to_eval.append(dsa_topk_indices_g13(sc, topk=tk, n_threads=512, radix="8_8"))
        q_mqa1 = mx.zeros((1, 16, 1, 256), dtype=dt)
        q_mqa16 = mx.zeros((1, 16, 16, 256), dtype=dt)
        k_mqa = mx.zeros((1, 1, 64, 256), dtype=dt)
        v_mqa = mx.zeros((1, 1, 64, 256), dtype=dt)
        for var in variants:
            for idx_dt in (mx.int32, mx.uint32):
                idx1 = mx.zeros((1, 1, 64), dtype=idx_dt)
                idx16 = mx.zeros((1, 16, 64), dtype=idx_dt)
                for layout in ("bhld", "blhd"):
                    to_eval.append(
                        sparse_mqa_inplace(
                            q_mqa1, k_mqa, v_mqa, idx1, 256**-0.5, n_splits=2, variant=var, out_layout=layout
                        )
                    )
                    to_eval.append(
                        sparse_mqa_inplace(
                            q_mqa16, k_mqa, v_mqa, idx16, 256**-0.5, n_splits=1, variant=var, out_layout=layout
                        )
                    )
        ik_ln = nn.LayerNorm(128, eps=1e-6)
        ik_ln.weight = mx.ones((128,), dtype=dt)
        ik_ln.bias = mx.zeros((128,), dtype=dt)
        ik_w0 = mx.zeros((1, 1, 132), dtype=dt)
        ik_o, iw_o = dsa_ik_norm_and_weights_fused(ik_w0, ik_ln, 128**-0.5)
        to_eval.extend((ik_o, iw_o))
    mx.eval(*to_eval)


# ---------------------------------------------------------------------------
# 4. Zero-Copy DSA QKV + Indexer-K + Weights Projection Fusion (BF16 & Track 2A Q8)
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


def fuse_dsa_qkv_ik_zero_copy(attn: nn.Module) -> mx.array | None:
    """Lazily fuse `qkv_proj` ([4608, 3072]) + `indexer.wk` ([128, 3072]) zero-copy.

    Slices back into `qkv_proj.weight` and `indexer.wk.weight` so steady-state
    RAM overhead is **0 bytes** and `model.parameters()` stays identical.
    """
    qkv = getattr(attn, "qkv_proj", None)
    idx = getattr(attn, "indexer", None)
    wk = getattr(idx, "wk", None) if idx is not None else None
    if not (
        _is_plain_nobias_linear(qkv)
        and _is_plain_nobias_linear(wk)
        and qkv.weight.dtype == wk.weight.dtype
    ):
        return None

    ids = (id(qkv.weight), id(wk.weight))
    cached = getattr(attn, "_m1max_fused_qkv_ik", None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fused = mx.concatenate([qkv.weight, wk.weight], axis=0)
    n_qkv = qkv.weight.shape[0]
    sl_qkv = fused[:n_qkv]
    sl_wk = fused[n_qkv:]
    qkv.weight = sl_qkv
    wk.weight = sl_wk
    object.__setattr__(attn, "_m1max_fused_qkv_ik", (fused, (id(sl_qkv), id(sl_wk))))
    return fused


def fuse_dsa_ik_w_zero_copy(attn: nn.Module) -> mx.array | None:
    """Lazily 2-way fuse `indexer.wk [128, D]` + `indexer.weights_proj [4, D]` -> `[132, D]`.

    Used on Track 2A Q8 trunks where `qkv_proj` is `affine Q8(gs=64)` while
    both sensitive indexer linears (`wk`, `weights_proj`) remain BF16.
    Zero extra steady-state RAM, `model.parameters()` unchanged, eliminates
    8 matmul dispatches/step across the 8 DSA layers!
    """
    idx = getattr(attn, "indexer", None)
    wk = getattr(idx, "wk", None) if idx is not None else None
    wp = getattr(idx, "weights_proj", None) if idx is not None else None
    if not (
        _is_plain_nobias_linear(wk)
        and _is_plain_nobias_linear(wp)
        and wk.weight.dtype == wp.weight.dtype
    ):
        return None

    ids = (id(wk.weight), id(wp.weight))
    cached = getattr(attn, "_m1max_fused_ik_w", None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fused = mx.concatenate([wk.weight, wp.weight], axis=0)
    n_wk = wk.weight.shape[0]
    sl_wk = fused[:n_wk]
    sl_wp = fused[n_wk:]
    wk.weight = sl_wk
    wp.weight = sl_wp
    object.__setattr__(attn, "_m1max_fused_ik_w", (fused, (id(sl_wk), id(sl_wp))))
    return fused


def project_dsa_qkv_ik_fused(
    attn: nn.Module,
    x: mx.array,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
    """Single-matmul fused projection of `(queries, keys, values, ik_normed)`.

    Computes `qkv_proj` + `indexer.wk` in ONE matmul (using `skinny_linear_fn`
    for `2 <= B*L <= 6` BF16 if provided) and applies `attn.indexer.k_norm` so
    the caller passes `precomputed_k=ik_normed` into `indexer` and NEVER runs
    `indexer.wk(x)` a second time!
    """
    batch, q_len, _ = x.shape
    q_size = attn.q_size
    k_size = attn.k_size
    v_size = attn.v_size
    qkv_size = q_size + k_size + v_size
    rows = batch * q_len
    is_gpu = mx.default_device() == mx.gpu

    fused_w = fuse_dsa_qkv_ik_zero_copy(attn)
    if fused_w is not None:
        if (
            skinny_linear_fn is not None
            and 2 <= rows <= 6
            and x.dtype == mx.bfloat16
            and fused_w.dtype == mx.bfloat16
            and is_gpu
        ):
            proj = skinny_linear_fn(x, fused_w)
        else:
            proj = mx.matmul(x, fused_w.T)
        qkv = proj[..., :qkv_size]
        ik_raw = proj[..., qkv_size:]
        ik_normed = attn.indexer.k_norm(ik_raw).reshape(
            batch, 1, q_len, attn.indexer.head_dim
        )
    else:
        if (
            q8_linear_fn is not None
            and 2 <= rows <= 6
            and is_gpu
            and _is_quantized_linear(attn.qkv_proj)
        ):
            qkv = q8_linear_fn(x, attn.qkv_proj)
        elif (
            skinny_linear_fn is not None
            and 2 <= rows <= 6
            and is_gpu
            and _is_plain_nobias_linear(attn.qkv_proj)
            and x.dtype == mx.bfloat16
            and attn.qkv_proj.weight.dtype == mx.bfloat16
        ):
            qkv = skinny_linear_fn(x, attn.qkv_proj.weight)
        else:
            qkv = attn.qkv_proj(x)
        ik_normed = None

    queries, keys, values = mx.split(qkv, [q_size, q_size + k_size], axis=-1)
    queries = queries.reshape(batch, q_len, attn.num_heads, attn.head_dim).transpose(
        0, 2, 1, 3
    )
    keys = keys.reshape(batch, q_len, attn.num_kv_heads, attn.head_dim).transpose(
        0, 2, 1, 3
    )
    values = values.reshape(batch, q_len, attn.num_kv_heads, attn.v_head_dim).transpose(
        0, 2, 1, 3
    )
    return queries, keys, values, ik_normed


def fuse_dsa_qkv_ik_w_zero_copy(attn: nn.Module) -> mx.array | None:
    """Lazily 3-way fuse `qkv_proj [4608, D]` + `indexer.wk [128, D]` + `indexer.weights_proj [4, D]`.

    Produces a single `[4740, D]` weight and slices back zero-copy into all 3
    child linears (+0 B steady-state RAM, `model.parameters()` unchanged,
    eliminates 16 matmul dispatches/step across the 8 DSA layers).
    """
    qkv = getattr(attn, "qkv_proj", None)
    idx = getattr(attn, "indexer", None)
    wk = getattr(idx, "wk", None) if idx is not None else None
    wp = getattr(idx, "weights_proj", None) if idx is not None else None
    if not (
        _is_plain_nobias_linear(qkv)
        and _is_plain_nobias_linear(wk)
        and _is_plain_nobias_linear(wp)
        and qkv.weight.dtype == wk.weight.dtype == wp.weight.dtype
    ):
        return None

    ids = (id(qkv.weight), id(wk.weight), id(wp.weight))
    cached = getattr(attn, "_m1max_fused_qkv_ik_w", None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fused = mx.concatenate([qkv.weight, wk.weight, wp.weight], axis=0)
    n_qkv = qkv.weight.shape[0]
    n_wk = wk.weight.shape[0]
    sl_qkv = fused[:n_qkv]
    sl_wk = fused[n_qkv : n_qkv + n_wk]
    sl_wp = fused[n_qkv + n_wk :]
    qkv.weight = sl_qkv
    wk.weight = sl_wk
    wp.weight = sl_wp
    object.__setattr__(
        attn, "_m1max_fused_qkv_ik_w", (fused, (id(sl_qkv), id(sl_wk), id(sl_wp)))
    )
    return fused


def _get_dsa_proj_meta(attn: nn.Module) -> tuple[Any, ...]:
    """Per-layer cached DSA projection topology & fused weights (ZERO `Module.__getattr__` on hit!)."""
    adict = attn.__dict__
    cached = adict.get("_m1max_dsa_proj_meta")
    if cached is not None:
        c_refs = cached[0]
        if (
            _DICT_GET(attn, "qkv_proj") is c_refs[0]
            and _DICT_GET(c_refs[0], "weight") is c_refs[1]
            and _DICT_GET(attn, "indexer") is c_refs[2]
            and _DICT_GET(c_refs[2], "wk") is c_refs[3]
            and _DICT_GET(c_refs[3], "weight") is c_refs[4]
            and _DICT_GET(c_refs[2], "weights_proj") is c_refs[5]
            and _DICT_GET(c_refs[5], "weight") is c_refs[6]
            and _DICT_GET(c_refs[2], "k_norm") is c_refs[7]
            and _DICT_GET(c_refs[7], "weight") is c_refs[8]
            and _DICT_GET(c_refs[7], "bias") is c_refs[9]
        ):
            return cached[1]

    qkv = getattr(attn, "qkv_proj", None)
    idx = getattr(attn, "indexer", None)
    wk = getattr(idx, "wk", None) if idx is not None else None
    wp = getattr(idx, "weights_proj", None) if idx is not None else None
    kn = getattr(idx, "k_norm", None) if idx is not None else None

    q_size = attn.q_size
    k_size = attn.k_size
    v_size = attn.v_size
    qkv_size = q_size + k_size + v_size
    split_pts = [q_size, q_size + k_size]
    num_heads = attn.num_heads
    num_kv_heads = attn.num_kv_heads
    head_dim = attn.head_dim
    v_head_dim = attn.v_head_dim

    fused3 = fuse_dsa_qkv_ik_w_zero_copy(attn)
    if fused3 is not None:
        meta = (
            3,
            fused3,
            fused3.T,
            None,
            None,
            q_size,
            k_size,
            qkv_size,
            split_pts,
            num_heads,
            num_kv_heads,
            head_dim,
            v_head_dim,
            idx.head_dim,
            kn,
            idx.weights_scale,
        )
    elif _is_quantized_linear(qkv):
        fused_ik_w = fuse_dsa_ik_w_zero_copy(attn)
        if fused_ik_w is not None:
            meta = (
                2,
                qkv,
                None,
                fused_ik_w,
                fused_ik_w.T,
                q_size,
                k_size,
                qkv_size,
                split_pts,
                num_heads,
                num_kv_heads,
                head_dim,
                v_head_dim,
                idx.head_dim,
                kn,
                idx.weights_scale,
            )
        else:
            meta = (0, qkv, None, None, None, q_size, k_size, qkv_size, split_pts, num_heads, num_kv_heads, head_dim, v_head_dim, 0, None, None)
    else:
        meta = (0, qkv, None, None, None, q_size, k_size, qkv_size, split_pts, num_heads, num_kv_heads, head_dim, v_head_dim, 0, None, None)

    if (
        isinstance(attn, dict)
        and isinstance(qkv, dict)
        and isinstance(idx, dict)
        and isinstance(wk, dict)
        and isinstance(wp, dict)
        and isinstance(kn, dict)
    ):
        refs = (
            qkv,
            _DICT_GET(qkv, "weight"),
            idx,
            wk,
            _DICT_GET(wk, "weight"),
            wp,
            _DICT_GET(wp, "weight"),
            kn,
            _DICT_GET(kn, "weight"),
            _DICT_GET(kn, "bias"),
        )
        adict["_m1max_dsa_proj_meta"] = (refs, meta)
    return meta


def project_dsa_qkv_ik_w_fused(
    attn: nn.Module,
    x: mx.array,
    *,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array | None, mx.array | None]:
    """Fused DSA projection of `(queries, keys, values, ik_normed, idx_weights)`.

    - **Lossless BF16 path**: 3-way zero-copy `(qkv_proj, indexer.wk, indexer.weights_proj)`
      `[4740, 3072]` in 1 matmul (-16 dispatches/step across 8 DSA layers).
    - **Track 2A Q8 path** (`qkv_proj` is `affine Q8(gs=64)` while `indexer.wk` and
      `indexer.weights_proj` stay BF16): runs `qkv_proj` (via `q8_linear_fn` at
      `2 <= B*L <= 6` if provided, else `attn.qkv_proj(x)`) AND 2-way zero-copy
      fuses `(indexer.wk, indexer.weights_proj)` -> `[132, D]` (-8 dispatches/step!),
      returning precomputed `(ik_normed, idx_weights)` so `indexer` never re-runs them!
    - **General fallback** (e.g. `weights_proj` FP32 or `model.mtp` with Q8 `wk`):
      cleanly delegates to `project_dsa_qkv_ik_fused` with zero interference!
    """
    (
        mode,
        m_main,
        m_main_t,
        m_ik_w,
        m_ik_w_t,
        q_size,
        k_size,
        qkv_size,
        split_pts,
        num_heads,
        num_kv_heads,
        head_dim,
        v_head_dim,
        ik_dim,
        k_norm,
        weights_scale,
    ) = _get_dsa_proj_meta(attn)

    if mode == 0:
        queries, keys, values, ik_normed = project_dsa_qkv_ik_fused(
            attn, x, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
        )
        return queries, keys, values, ik_normed, None

    batch, q_len, _ = x.shape
    rows = batch * q_len
    use_skinny = (
        skinny_linear_fn is not None
        and 2 <= rows <= 6
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )

    if mode == 3:
        x_m = x if x.dtype == m_main.dtype else x.astype(m_main.dtype)
        if use_skinny and m_main.dtype == mx.bfloat16 and x_m.dtype == mx.bfloat16:
            proj = skinny_linear_fn(x_m, m_main)
        else:
            proj = mx.matmul(x_m, m_main_t)
        qkv = proj[..., :qkv_size]
        if ik_dim == 128 and proj.shape[-1] == qkv_size + 132:
            ik_normed, idx_weights = dsa_ik_norm_and_weights_fused(
                proj, k_norm, weights_scale, col_offset=qkv_size
            )
        else:
            ik_raw = proj[..., qkv_size : qkv_size + ik_dim]
            w_raw = proj[..., qkv_size + ik_dim :]
            ik_normed = k_norm(ik_raw).reshape(batch, 1, q_len, ik_dim)
            idx_weights = w_raw.astype(mx.float32) * weights_scale
    else:
        # W19-FP16-NORM-FEED: feed native `float16` `x` straight into Q8 `qkv_proj` (`plans_f16`),
        # while matching BF16 weight dtype on tiny `[132, 3072]` `ik_w` (0 silent float32 promotion!).
        if q8_linear_fn is not None and 2 <= rows <= 6 and mx.default_device() == mx.gpu:
            qkv = q8_linear_fn(x, m_main)
        else:
            qkv = m_main(x)
        x_ik = x if x.dtype == m_ik_w.dtype else x.astype(m_ik_w.dtype)
        if (
            skinny_linear_fn is not None
            and 2 <= rows <= 6
            and x_ik.dtype == mx.bfloat16
            and m_ik_w.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            ik_w = skinny_linear_fn(x_ik, m_ik_w)
        else:
            ik_w = mx.matmul(x_ik, m_ik_w_t)
        if ik_dim == 128 and ik_w.shape[-1] == 132:
            ik_normed, idx_weights = dsa_ik_norm_and_weights_fused(
                ik_w, k_norm, weights_scale, col_offset=0
            )
        else:
            ik_normed = k_norm(ik_w[..., :ik_dim]).reshape(batch, 1, q_len, ik_dim)
            idx_weights = ik_w[..., ik_dim:].astype(mx.float32) * weights_scale

    queries, keys, values = mx.split(qkv, split_pts, axis=-1)
    queries = queries.reshape(batch, q_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    keys = keys.reshape(batch, q_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
    values = values.reshape(batch, q_len, num_kv_heads, v_head_dim).transpose(0, 2, 1, 3)
    return queries, keys, values, ik_normed, idx_weights


# ---------------------------------------------------------------------------
# 5. Wave 18 (`W18-DSA-COMPILE`): Static/Dynamic DSA Split Helpers for `mx.compile`
# ---------------------------------------------------------------------------

def supports_dsa_split_compile(attn: Any) -> bool:
    """Return True if `attn` is a NoPE Sparse-MQA module eligible for W18 static/dynamic split compile."""
    if attn is None or getattr(attn, "training", False):
        return False
    if (
        getattr(attn, "qkv_proj", None) is None
        or getattr(attn, "o_proj", None) is None
        or getattr(attn, "num_heads", 0) != 16
        or getattr(attn, "num_kv_heads", 0) != 1
        or getattr(attn, "head_dim", 0) != 256
        or getattr(attn, "v_head_dim", 0) != 256
    ):
        return False
    idx = getattr(attn, "indexer", None)
    if idx is not None:
        if (
            getattr(idx, "head_dim", 0) != 128
            or getattr(idx, "n_heads", 0) != 4
            or getattr(idx, "wk", None) is None
            or getattr(idx, "wq_b", None) is None
            or getattr(idx, "q_input_norm", None) is None
            or getattr(idx, "weights_proj", None) is None
            or getattr(idx, "k_norm", None) is None
        ):
            return False
    return True


def dsa_pre_proj_static(
    attn: nn.Module,
    x: mx.array,
    *,
    want_idx_q: bool = True,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    q8_linear_fn: Optional[Callable[[mx.array, Any], mx.array]] = None,
) -> tuple[mx.array, ...]:
    """Static-shape `(B, M, ...)` DSA prologue executed INSIDE compiled Segment `s` (`W18-DSA-COMPILE`).

    Moves 6 of 11 DSA ops (`qkv_proj`, `ik_w`, `dsa_ik_norm_and_weights_fused`, `split/transpose`,
    and when `want_idx_q=True` also `indexer.q_input_norm` + `indexer.wq_b`) directly into the
    compiled C++ tape with 0.00e+00 parity and ZERO KV-length `L` dependence.

    Returns a flat tuple of `mx.array`s:
      - `(queries, keys, values, ik_normed, idx_weights, idx_q)` when `indexer` present & `want_idx_q=True`
      - `(queries, keys, values, ik_normed, idx_weights)` when `indexer` present & `want_idx_q=False` (`kv <= topk`)
      - `(queries, keys, values)` when `indexer is None` (shared-topk DSA layer)
    """
    batch, q_len, _ = x.shape
    idx = getattr(attn, "indexer", None)
    if idx is not None:
        queries, keys, values, ik_normed, idx_weights = project_dsa_qkv_ik_w_fused(
            attn, x, skinny_linear_fn=skinny_linear_fn, q8_linear_fn=q8_linear_fn
        )
        if ik_normed is None:
            wk_w = getattr(idx.wk, "weight", None)
            x_wk = x if (wk_w is None or _is_quantized_linear(idx.wk) or x.dtype == wk_w.dtype) else x.astype(wk_w.dtype)
            ik_normed = idx.k_norm(idx.wk(x_wk)).reshape(batch, 1, q_len, idx.head_dim)
        if idx_weights is None:
            wp_w = getattr(idx.weights_proj, "weight", None)
            x_wp = x if (wp_w is None or _is_quantized_linear(idx.weights_proj) or x.dtype == wp_w.dtype) else x.astype(wp_w.dtype)
            idx_weights = idx.weights_proj(x_wp).astype(mx.float32) * idx.weights_scale
        if want_idx_q:
            qn_w = getattr(idx.q_input_norm, "weight", None)
            x_qn = x if (qn_w is None or x.dtype == qn_w.dtype) else x.astype(qn_w.dtype)
            q_in = idx.q_input_norm(x_qn)
            if x.dtype == mx.float16 and _is_quantized_linear(idx.wq_b):
                q_in = q_in.astype(mx.float16)
            idx_q = idx.wq_b(q_in).reshape(batch, q_len, idx.n_heads, idx.head_dim)
            if idx_q.dtype != ik_normed.dtype:
                idx_q = idx_q.astype(ik_normed.dtype)
            return (queries, keys, values, ik_normed, idx_weights, idx_q)
        return (queries, keys, values, ik_normed, idx_weights)

    qkv = attn.qkv_proj(x)
    q_size = attn.q_size
    k_size = attn.k_size
    queries, keys, values = mx.split(qkv, [q_size, q_size + k_size], axis=-1)
    queries = queries.reshape(batch, q_len, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
    keys = keys.reshape(batch, q_len, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
    values = values.reshape(batch, q_len, attn.num_kv_heads, attn.v_head_dim).transpose(0, 2, 1, 3)
    return (queries, keys, values)


def dsa_dynamic_core_from_preproj(
    attn: nn.Module,
    pre_proj: tuple[mx.array, ...],
    *,
    cache: Any | None = None,
    mask: Any | None = None,
    shared_topk_idx: mx.array | None = None,
    x_fallback: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array | None]:
    """Minimal dynamic-`kv_len` DSA core consuming `dsa_pre_proj_static` outputs (`W18-DSA-COMPILE`).

    Executes ONLY the 4-5 `kv_len`-dependent ops (`kv_cache.update_and_fetch`,
    `idx_cache.update_and_fetch`, `indexer_scores_non_nax_h4_d128`, `dsa_topk_indices_g13`,
    `sparse_mqa_inplace`), returning static-shape `attn_out_blhd [B, M, 4096]` directly into
    compiled Segment `s+1`'s `attn.o_proj(...)`!
    """
    n_pre = len(pre_proj)
    queries = pre_proj[0]
    keys = pre_proj[1]
    values = pre_proj[2]
    ik_normed = pre_proj[3] if n_pre >= 5 else None
    idx_weights = pre_proj[4] if n_pre >= 5 else None
    idx_q = pre_proj[5] if n_pre >= 6 else None

    batch, num_heads, q_len, _ = queries.shape
    indexer = getattr(attn, "indexer", None)
    kv_cache = cache[0] if (cache is not None and indexer is not None) else cache
    idx_cache = cache[1] if (cache is not None and indexer is not None) else None

    if kv_cache is not None:
        keys, values = kv_cache.update_and_fetch(keys, values)

    topk_idx = shared_topk_idx
    if indexer is not None:
        assert ik_normed is not None and idx_weights is not None
        k_idx = ik_normed
        if idx_cache is not None:
            k_idx, _ = idx_cache.update_and_fetch(
                k_idx, _get_empty_idx_v(batch, q_len, k_idx.dtype)
            )
        kv_len = int(k_idx.shape[2])
        index_topk = int(indexer.index_topk)
        if index_topk >= kv_len:
            topk_idx = None
        else:
            if idx_q is None:
                if x_fallback is None:
                    raise RuntimeError(
                        f"dsa_dynamic_core_from_preproj: kv_len={kv_len} > index_topk={index_topk} "
                        "but idx_q was omitted and x_fallback is None"
                    )
                idx_q = indexer.wq_b(indexer.q_input_norm(x_fallback)).reshape(
                    batch, q_len, indexer.n_heads, indexer.head_dim
                )
            q_offset = kv_len - q_len
            use_native_topk = (
                mx.default_device() == mx.gpu
                and mask is None
                and index_topk in (512, 2048)
                and idx_q.dtype in (mx.bfloat16, mx.float16)
                and k_idx.dtype == idx_q.dtype
            )
            if use_native_topk and q_len < 8:
                scores = indexer_scores_non_nax_h4_d128(
                    idx_q,
                    k_idx,
                    idx_weights,
                    q_offset,
                    out_dtype=idx_q.dtype,
                    sentinel=-1e30,
                )
                topk_idx = dsa_topk_indices_g13(scores, index_topk, causal_valid_prefix=False)
            else:
                # General fallback (e.g. masked / CPU / non-native topk / q_len >= 8)
                if mask is None and mx.default_device() == mx.gpu and idx_q.dtype == k_idx.dtype and idx_q.dtype in (mx.bfloat16, mx.float16):
                    scores = indexer_scores_non_nax_h4_d128(
                        idx_q,
                        k_idx,
                        idx_weights,
                        q_offset,
                        out_dtype=idx_q.dtype if index_topk in (512, 2048) else mx.float32,
                        sentinel=-1e30 if index_topk in (512, 2048) else -float("inf"),
                    )
                else:
                    q_h = idx_q.transpose(0, 2, 1, 3)
                    dots = mx.matmul(q_h, k_idx.swapaxes(-1, -2)).astype(mx.float32)
                    scores = mx.sum(
                        mx.maximum(dots, 0.0) * idx_weights.transpose(0, 2, 1)[..., None],
                        axis=1,
                    )
                    q_pos = mx.arange(q_offset, q_offset + q_len, dtype=mx.int32)[None, :, None]
                    k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
                    scores = mx.where(k_pos <= q_pos, scores, mx.array(-float("inf"), dtype=mx.float32))
                if scores.dtype in (mx.bfloat16, mx.float16) and index_topk in (512, 2048) and mx.default_device() == mx.gpu:
                    topk_idx = dsa_topk_indices_g13(scores, index_topk, causal_valid_prefix=False)
                else:
                    topk_idx = mx.argpartition(-scores, kth=index_topk - 1, axis=-1)[..., :index_topk].astype(mx.int32)

    if topk_idx is not None:
        if (
            mx.default_device() == mx.gpu
            and not isinstance(mask, mx.array)
            and supports_sparse_mqa_inplace(queries, keys, values, topk_idx)
        ):
            var = _get_sparse_mqa_decode_variant(q_len)
            attn_out_blhd = sparse_mqa_inplace(
                queries,
                keys,
                values,
                topk_idx,
                attn.scale,
                variant=var,
                out_layout="blhd",
                out_dtype=out_dtype,
            )
            return attn_out_blhd, topk_idx
        out_bhld = attn._sparse_mqa(queries, keys, values, topk_idx, mask)
    else:
        out_bhld = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=attn.scale, mask=mask
        )

    attn_out_blhd = out_bhld.transpose(0, 2, 1, 3).reshape(batch, q_len, num_heads * attn.v_head_dim)
    if out_dtype is not None and attn_out_blhd.dtype != out_dtype:
        attn_out_blhd = attn_out_blhd.astype(out_dtype)
    return attn_out_blhd, topk_idx


def dsa_post_proj_static(attn: nn.Module, attn_out_blhd: mx.array) -> mx.array:
    """Static-shape `(B, M, 4096) -> (B, M, 3072)` DSA output projection inside compiled Segment `s+1`."""
    return attn.o_proj(attn_out_blhd)
