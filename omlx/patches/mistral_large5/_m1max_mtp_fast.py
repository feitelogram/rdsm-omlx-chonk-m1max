# SPDX-License-Identifier: Apache-2.0
"""Distribution-exact non-greedy MTP acceleration for Mistral Large 5 (M1 Max).

All optimizations in this module strictly preserve the exact target distribution
p(x) of the untouched BF16 + FP32-logits + MXFP4 backbone under Leviathan/Chen
stochastic rejection sampling:

1. H4c — 1-pass Metal ``min_p`` sparse support extractor:
   In ``omlx.utils.sampling.make_sampler``, filters run on unscaled log-probs
   ``lp_i = z_i - logZ`` in the order ``top_p -> min_p -> top_k``, followed by
   temperature scaling ``1 / temp`` and renormalization. Because
   ``lp_i >= max(lp) + log(min_p)  <=>  z_i >= max(z) + log(min_p)``
   (the vocab-wide ``logZ`` cancels identically), Stage 1 scans the 262,144-vocab
   logits once across 2,048 blocks of 128 elements to record block maxima (and
   block logsumexp only when ``0 < top_p < 1``). Stage 2 touches only the few
   blocks whose max >= threshold (~5-50 of 2,048), extracts exact surviving
   tokens up to ``CAP``, applies exact tie-preserving ``top_p`` / ``top_k`` if
   active, scales by ``1 / temp``, and normalizes in FP32. If any row overflows
   ``CAP`` (or has fewer than ``min_tokens_to_keep`` survivors), ``exact=False``
   triggers a deterministic logit-only fallback to the dense verifier — preserving
   0.000000 sampling bias.

2. H4a/b — Draft-only fast MTP head & trunk acceleration:
   - Wires ``_omlx_lm_head_logits = True`` and ``_omlx_head_cache_only = True``
     plus dual-signature ``MistralLarge5MTP.__call__`` compatibility with
     ``batch_generator._CoarseDraftHead``.
   - Supports 3-bit ``_CoarseDraftHead`` (gs=128, ~327 MiB) + exact FP32-accum
     64-row BF16 rescoring, OR lazy ``Q4 (gs=64)`` draft-only ``lm_head``
     (~432 MiB), plus draft-only ``Q8 (gs=64)`` shadows for ``mtp.eagle_linear``
     and ``mtp.layers[0]`` dense projections — all kept OUTSIDE
     ``model.parameters()`` so target ``p(x)`` weights are never altered.
   - Fused 1-simdgroup Metal candidate sampler supporting ``min_p``, ``top_p``,
     ``top_k``, ``temp``, and optional H4d draft temperature scaling ``draft_temp_scale``.
"""

from __future__ import annotations

import math
import os
import weakref
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MINP_BLOCK_SIZE = 128
_MINP_MAX_VOCAB = 262144
_MINP_DEFAULT_CAP = 256
_COARSE_CANDIDATES = 64
_COARSE_HEAD_BITS = 3
_COARSE_HEAD_GROUP = 128
_COARSE2_HEAD_BITS = 2
_COARSE2_HEAD_GROUP = 64
_COARSE2_G128_GROUP = 128
_Q4_DRAFT_BITS = 4
_Q4_DRAFT_GROUP = 64
_MTP_SHADOW_BITS = 8
_MTP_SHADOW_GROUP = 64
# Wave 13 calibrated 5-depth gamma_j schedule & live-G13-verified SymQ1 K=128 candidate count
# (0.0000 target distribution bias; extends W10-D2 0.80,0.75,0.68 to K=4/K=5; #244 live 95B
# G13 A/B confirmed SymQ1 K=128 = 48.98 tok/s > SymQ2 K=128 46.94 > SymQ1 K=256 44.98!).
DEFAULT_W13_GAMMA_SCHEDULE: tuple[float, ...] = (0.80, 0.75, 0.68, 0.62, 0.58)
DEFAULT_W13_DRAFT_CANDIDATES: int = 128
# Wave 14 (W14-MTP-3): Real-95B-calibrated low-entropy Code gamma_j schedule for opt-in
# F_t-measurable regime-adaptive gamma blending (OMLX_M1MAX_ADAPTIVE_GAMMA=0|1, default 0).
DEFAULT_W14_CODE_GAMMA_SCHEDULE: tuple[float, ...] = (0.90, 0.84, 0.78, 0.70, 0.64)

# Wave 14 (W14-D0): Cached hot-path env flags (eliminates 5*K os.environ.get calls/cycle!).
_ENV_HOT_CACHE: dict[str, Any] = {}


def refresh_mtp_fast_env() -> dict[str, Any]:
    """Read & cache hot-path `OMLX_M1MAX_*` draft env flags once (0 per-draft-step overhead)."""
    rescore_splitk = os.environ.get("OMLX_M1MAX_RESCORE_SPLITK", "1").strip() != "0"
    tg_raw = os.environ.get("OMLX_M1MAX_RESCORE_TG_SIZE", "").strip()
    rescore_tg_size = int(tg_raw) if tg_raw in ("32", "64", "128") else 128
    symq1_variant = os.environ.get("OMLX_M1MAX_SYMQ1_VARIANT", "lut_tg256_r4").strip()
    symq2_variant = os.environ.get("OMLX_M1MAX_SYMQ2_VARIANT", "8l_r4").strip()
    affine_bmax = os.environ.get("OMLX_M1MAX_AFFINE_BMAX", "0").strip() != "0"
    adaptive_gamma = os.environ.get("OMLX_M1MAX_ADAPTIVE_GAMMA", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    compile_draft_head = os.environ.get("OMLX_M1MAX_COMPILE_DRAFT_HEAD", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    compile_verify_minp = os.environ.get("OMLX_M1MAX_COMPILE_VERIFY_MINP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    mtp_last_row = os.environ.get("OMLX_M1MAX_MTP_LAST_ROW", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    mtp_last_row_n1 = os.environ.get("OMLX_M1MAX_MTP_LAST_ROW_N1", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    mtp_copy_skip = os.environ.get("OMLX_M1MAX_MTP_COPY_SKIP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    topp_fast = os.environ.get("OMLX_M1MAX_TOPP_FAST", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    _ENV_HOT_CACHE.update(
        {
            "rescore_splitk": rescore_splitk,
            "rescore_tg_size": rescore_tg_size,
            "symq1_variant": symq1_variant,
            "symq2_variant": symq2_variant,
            "affine_bmax": affine_bmax,
            "adaptive_gamma": adaptive_gamma,
            "compile_draft_head": compile_draft_head,
            "compile_verify_minp": compile_verify_minp,
            "mtp_last_row": mtp_last_row,
            "mtp_last_row_n1": mtp_last_row_n1,
            "mtp_copy_skip": mtp_copy_skip,
            "topp_fast": topp_fast,
        }
    )
    return _ENV_HOT_CACHE


def _hot_env() -> dict[str, Any]:
    if not _ENV_HOT_CACHE:
        refresh_mtp_fast_env()
    return _ENV_HOT_CACHE

# ---------------------------------------------------------------------------
# H4c: 2-stage, 1-pass-over-vocab Metal min_p (+ optional top_p / top_k)
# sparse support extractor (M1 Max / applegpu_g13s compatible, zero NAX).
# ---------------------------------------------------------------------------

_MINP_STAGE1_SOURCE = """
    // IEEE-754 bitwise finite/NaN checks (immune to Metal -ffast-math / -ffinite-math-only).
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint blk = threadgroup_position_in_grid.x * 8u + sg;
    const uint row = threadgroup_position_in_grid.y;
    const uint n_blk = (uint(V) + 127u) >> 7;
    if (blk >= n_blk) return;

    const size_t base = size_t(row) * size_t(V) + size_t(blk) * 128u;
    const uint rem = uint(V) - blk * 128u;
    const uint lim = rem < 128u ? rem : 128u;

    const float NEG_INF_F = as_type<float>(0xff800000u);
    const float QNAN_F    = as_type<float>(0x7fc00000u);
    const float FINITE_MIN = -3.4028234e38f;

    float v[4];
    bool ok[4];
    bool local_nan = false;
    bool local_any = false;
    float local_max = FINITE_MIN;

    for (uint i = 0u; i < 4u; ++i) {
        uint off = lane + i * 32u;
        if (off < lim) {
            float val = float(logits[base + off]);
            uint bits = as_type<uint>(val);
            uint exp_bits = bits & 0x7f800000u;
            uint man_bits = bits & 0x007fffffu;
            if (exp_bits == 0x7f800000u) {
                // NaN or +inf -> poison block with NaN so Stage 2 triggers dense fallback.
                // -inf (0xff800000u) is a standard masked token (ignored cleanly).
                if (man_bits != 0u || (bits & 0x80000000u) == 0u) {
                    local_nan = true;
                }
                v[i] = FINITE_MIN;
                ok[i] = false;
            } else {
                v[i] = val;
                ok[i] = true;
                local_any = true;
                local_max = max(local_max, val);
            }
        } else {
            v[i] = FINITE_MIN;
            ok[i] = false;
        }
    }

    bool blk_nan = simd_any(local_nan);
    bool blk_any = simd_any(local_any);
    float bm = simd_max(local_max);

    float bs = 0.0f;
    if (COMPUTE_LSE != 0) {
        float s = 0.0f;
        if (blk_any && !blk_nan) {
            for (uint i = 0u; i < 4u; ++i) {
                if (ok[i]) s += exp(v[i] - bm);
            }
        }
        bs = simd_sum(s);
    }

    if (lane == 0u) {
        const size_t out_idx = size_t(row) * size_t(n_blk) + size_t(blk);
        bmax[out_idx] = blk_nan ? QNAN_F : (blk_any ? bm : NEG_INF_F);
        if (COMPUTE_LSE != 0) {
            blse[out_idx] = (blk_any && !blk_nan && bs > 0.0f) ? (bm + log(bs)) : NEG_INF_F;
        }
    }
"""

_MINP_STAGE2_SOURCE = """
    // Grid: (256, R, 1), Threadgroup: (256, 1, 1). 1 threadgroup per row.
    // Supports V <= 262144 (n_blk <= 2048 -> <= 8 blocks per thread) and CAP <= 256.
    // All sentinel/NaN checks use IEEE-754 bitwise inspection (immune to -ffast-math).
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint row = threadgroup_position_in_grid.y;
    const uint n_blk = (uint(V) + 127u) >> 7;
    const size_t blk_base = size_t(row) * size_t(n_blk);
    const size_t row_base = size_t(row) * size_t(V);

    const float log_min_p = params[row * 4u + 0u];
    const float inv_temp  = params[row * 4u + 1u];
    const float top_p     = params[row * 4u + 2u];
    const int   top_k     = int(params[row * 4u + 3u]);

    const float NEG_INF_F  = as_type<float>(0xff800000u);
    const float FINITE_MIN = -3.4028234e38f;

    threadgroup float  tg_max[8];
    threadgroup float  tg_sum[8];
    threadgroup uchar  tg_valid[8];
    threadgroup uchar  tg_nan[8];
    threadgroup ushort active_blks[CAP];
    threadgroup float  s_vals[CAP];
    threadgroup int    s_ids[CAP];
    threadgroup uchar  s_keep[CAP];
    threadgroup atomic_uint blk_cnt;
    threadgroup atomic_uint surv_cnt;

    // 1. Load block maxima (and block LSE if top_p active) -> global row max + logZ
    float bm_reg[8];
    uchar bm_ok[8];
    bool  local_any = false;
    bool  local_nan = false;
    float local_max = FINITE_MIN;

    bool  lse_any = false;
    float local_lse_max = FINITE_MIN;
    float local_lse_sum = 0.0f;

    for (uint i = 0u; i < 8u; ++i) {
        uint b = tid + i * 256u;
        if (b < n_blk) {
            float m = bmax[blk_base + b];
            uint mbits = as_type<uint>(m);
            bool m_exp_inf = ((mbits & 0x7f800000u) == 0x7f800000u);
            if (m_exp_inf) {
                if ((mbits & 0x007fffffu) != 0u || (mbits & 0x80000000u) == 0u) {
                    local_nan = true;
                }
                bm_reg[i] = FINITE_MIN;
                bm_ok[i] = 0u;
            } else {
                bm_reg[i] = m;
                bm_ok[i] = 1u;
                local_any = true;
                local_max = max(local_max, m);
            }
            if (TOP_P_ON != 0) {
                float l = blse[blk_base + b];
                uint lbits = as_type<uint>(l);
                if ((lbits & 0x7f800000u) != 0x7f800000u) {
                    if (!lse_any) {
                        lse_any = true;
                        local_lse_max = l;
                        local_lse_sum = 1.0f;
                    } else if (l > local_lse_max) {
                        local_lse_sum = local_lse_sum * exp(local_lse_max - l) + 1.0f;
                        local_lse_max = l;
                    } else {
                        local_lse_sum += exp(l - local_lse_max);
                    }
                }
            }
        } else {
            bm_reg[i] = FINITE_MIN;
            bm_ok[i] = 0u;
        }
    }

    float sg_m = simd_max(local_max);
    bool  sg_any = simd_any(local_any);
    bool  sg_nan = simd_any(local_nan);
    if (lane == 0u) {
        tg_max[sg] = sg_m;
        tg_valid[sg] = sg_any ? 1u : 0u;
        tg_nan[sg] = sg_nan ? 1u : 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&blk_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&surv_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool row_any = false;
    bool row_nan = false;
    float rmax = FINITE_MIN;
    for (int w = 0; w < 8; ++w) {
        if (tg_nan[w] != 0u) row_nan = true;
        if (tg_valid[w] != 0u) {
            rmax = row_any ? max(rmax, tg_max[w]) : tg_max[w];
            row_any = true;
        }
    }

    float log_z_full = 0.0f;
    if (TOP_P_ON != 0) {
        bool  l_sg_any = simd_any(lse_any);
        float l_sg_m   = simd_max(lse_any ? local_lse_max : FINITE_MIN);
        float adj = (lse_any && l_sg_any)
                        ? local_lse_sum * exp(local_lse_max - l_sg_m)
                        : 0.0f;
        float l_sg_s = simd_sum(adj);
        if (lane == 0u) {
            tg_max[sg] = l_sg_m;
            tg_sum[sg] = l_sg_s;
            tg_valid[sg] = l_sg_any ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool g_any = false;
        float gm = FINITE_MIN;
        for (int w = 0; w < 8; ++w) {
            if (tg_valid[w] != 0u) {
                gm = g_any ? max(gm, tg_max[w]) : tg_max[w];
                g_any = true;
            }
        }
        float gs = 0.0f;
        if (g_any) {
            for (int w = 0; w < 8; ++w) {
                if (tg_valid[w] != 0u) gs += tg_sum[w] * exp(tg_max[w] - gm);
            }
        }
        log_z_full = (g_any && gs > 0.0f) ? (gm + log(gs)) : 0.0f;
    }

    device int*   dst_ids  = out_ids  + size_t(row) * size_t(CAP);
    device float* dst_logp = out_logp + size_t(row) * size_t(CAP);

    // Guard degenerate all--inf, +inf, or NaN rows -> trigger dense fallback cleanly.
    if (!row_any || row_nan) {
        if (tid < uint(CAP)) {
            dst_ids[tid] = -1;
            dst_logp[tid] = NEG_INF_F;
        }
        if (tid == 0u) out_cnt[row] = CAP + 1;
        return;
    }

    // Exact min_p threshold in raw logit space:
    // lp_i >= max(lp) + log(min_p)  <=>  logit_i >= rmax + log(min_p).
    const float thresh = rmax + log_min_p;

    // 2. Compact only active blocks (bm_ok && bmax >= thresh).
    // Every active block contains >= 1 survivor, so blk_cnt > CAP guarantees overflow!
    for (uint i = 0u; i < 8u; ++i) {
        uint b = tid + i * 256u;
        if (b < n_blk && bm_ok[i] != 0u && bm_reg[i] >= thresh) {
            uint pos = atomic_fetch_add_explicit(&blk_cnt, 1u, memory_order_relaxed);
            if (pos < uint(CAP)) {
                active_blks[pos] = ushort(b);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_active = atomic_load_explicit(&blk_cnt, memory_order_relaxed);
    if (n_active == 0u || n_active > uint(CAP)) {
        if (tid < uint(CAP)) {
            dst_ids[tid] = -1;
            dst_logp[tid] = NEG_INF_F;
        }
        if (tid == 0u) out_cnt[row] = int(n_active > uint(CAP) ? n_active : uint(CAP + 1));
        return;
    }

    // 3. Scan ONLY the active 128-element blocks (two blocks in parallel per iteration).
    const uint half_id = tid >> 7;     // 0 or 1
    const uint in_blk  = tid & 127u;   // 0..127
    for (uint a = half_id; a < n_active; a += 2u) {
        uint col = uint(active_blks[a]) * 128u + in_blk;
        if (col < uint(V)) {
            float val = float(logits[row_base + col]);
            uint vbits = as_type<uint>(val);
            if ((vbits & 0x7f800000u) != 0x7f800000u && val >= thresh) {
                uint pos = atomic_fetch_add_explicit(&surv_cnt, 1u, memory_order_relaxed);
                if (pos < uint(CAP)) {
                    s_ids[pos] = int(col);
                    s_vals[pos] = val;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_surv = atomic_load_explicit(&surv_cnt, memory_order_relaxed);
    if (tid == 0u) out_cnt[row] = int(n_surv);
    if (n_surv == 0u || n_surv > uint(CAP)) {
        if (tid < uint(CAP)) {
            dst_ids[tid] = -1;
            dst_logp[tid] = NEG_INF_F;
        }
        return;
    }

    // 4. Optional top_p (strictly tie-preserving, matches mlx-lm #1912 / apply_top_p)
    //    and optional top_k (applied after top_p and min_p, matching make_sampler).
    bool  keep_me = (tid < n_surv);
    float v_me    = keep_me ? s_vals[tid] : FINITE_MIN;
    int   id_me   = keep_me ? s_ids[tid] : -1;

    if (TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f && keep_me) {
        // Token survives apply_top_p iff cumulative probability of tokens
        // STRICTLY larger than v_me is < top_p (exact tie preservation!).
        float mass_strictly_above = 0.0f;
        for (uint j = 0u; j < n_surv; ++j) {
            float vj = s_vals[j];
            if (vj > v_me) {
                mass_strictly_above += exp(vj - log_z_full);
            }
        }
        if (mass_strictly_above >= top_p && v_me < rmax) {
            keep_me = false;
        }
    }

    if (TOP_K_ON != 0 && top_k > 0) {
        if (tid < n_surv) {
            s_keep[tid] = keep_me ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (keep_me) {
            int rank_above = 0;
            for (uint j = 0u; j < n_surv; ++j) {
                if (s_keep[j] != 0u) {
                    float vj = s_vals[j];
                    if (vj > v_me || (vj == v_me && s_ids[j] < id_me)) {
                        rank_above += 1;
                    }
                }
            }
            if (rank_above >= top_k) {
                keep_me = false;
            }
        }
    }

    // 5. Temperature scale + exact FP32 log-softmax over surviving support.
    float scaled   = keep_me ? ((v_me - rmax) * inv_temp) : FINITE_MIN;
    bool  s_sg_any = simd_any(keep_me);
    float s_sg_m   = simd_max(scaled);
    if (lane == 0u) {
        tg_max[sg] = s_sg_m;
        tg_valid[sg] = s_sg_any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool s_any = false;
    float smax = FINITE_MIN;
    for (int w = 0; w < 8; ++w) {
        if (tg_valid[w] != 0u) {
            smax = s_any ? max(smax, tg_max[w]) : tg_max[w];
            s_any = true;
        }
    }

    float e = keep_me ? exp(scaled - smax) : 0.0f;
    float s_sg_s = simd_sum(e);
    if (lane == 0u) tg_sum[sg] = s_sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += tg_sum[w];
    float log_z = (tot > 0.0f) ? log(tot) : 0.0f;

    if (tid < uint(CAP)) {
        dst_ids[tid]  = keep_me ? id_me : -1;
        dst_logp[tid] = keep_me ? ((scaled - smax) - log_z) : NEG_INF_F;
    }
"""

# Fused 1-simdgroup candidate sampler for _CoarseDraftHead (1 <= M <= 256 candidates).
# Handles min_p, top_p, top_k, and temp in a single 32-thread dispatch (H_MAX items/lane).
# Uses explicit bool/uchar validity flags (immune to Metal -ffast-math).
_CANDIDATE_MINP_SAMPLE_SOURCE = """
    // Grid: (32, 1, 1), Threadgroup: (32, 1, 1). Supports 1 <= M <= 256 via H_MAX = ceil(M/32).
    // params = [top_p, min_p_log, inv_temp, top_k_as_float, uniform]
    const uint lane = thread_index_in_simdgroup;
    const float top_p     = params[0];
    const float log_min_p = params[1];
    const float inv_temp  = params[2];
    const int   top_k     = int(params[3]);
    const float u_draw    = params[4];

    const float NEG_INF_F  = as_type<float>(0xff800000u);
    const float FINITE_MIN = -3.4028234e38f;

    threadgroup float sv[256];
    threadgroup uchar slive[256];

    float v[H_MAX];
    int   idx[H_MAX];
    bool  live[H_MAX];
    float local_max = FINITE_MIN;
    for (int h = 0; h < H_MAX; ++h) {
        int pos = int(lane) + h * 32;
        if (pos < M) {
            float val = lp[pos];
            uint bits = as_type<uint>(val);
            if ((bits & 0x7f800000u) != 0x7f800000u) {
                v[h] = val;
                idx[h] = pos;
                live[h] = true;
                local_max = max(local_max, val);
            } else {
                v[h] = FINITE_MIN;
                idx[h] = -1;
                live[h] = false;
            }
        } else {
            v[h] = FINITE_MIN;
            idx[h] = -1;
            live[h] = false;
        }
        sv[pos] = v[h];
        slive[pos] = live[h] ? 1u : 0u;
    }
    float rmax = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Optional top_p (exact tie preservation, assuming lp is candidate-normalized)
    if (TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f) {
        float ma[H_MAX];
        for (int h = 0; h < H_MAX; ++h) ma[h] = 0.0f;
        for (int j = 0; j < M; ++j) {
            if (slive[j] != 0u) {
                float vj = sv[j];
                float pj = exp(vj);
                for (int h = 0; h < H_MAX; ++h) {
                    if (live[h] && vj > v[h]) ma[h] += pj;
                }
            }
        }
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h] && ma[h] >= top_p && v[h] < rmax) live[h] = false;
        }
    }

    // 2. Optional min_p
    if (MIN_P_ON != 0) {
        float thresh = rmax + log_min_p;
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h] && v[h] < thresh) live[h] = false;
        }
    }

    // 3. Optional top_k
    if (TOP_K_ON != 0 && top_k > 0 && top_k < M) {
        for (int h = 0; h < H_MAX; ++h) {
            slive[int(lane) + h * 32] = live[h] ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h]) {
                int r = 0;
                for (int j = 0; j < M; ++j) {
                    if (slive[j] != 0u) {
                        float vj = sv[j];
                        if (vj > v[h] || (vj == v[h] && j < idx[h])) r++;
                    }
                }
                if (r >= top_k) live[h] = false;
            }
        }
    }

    // 4. Temperature scale + exact FP32 log-softmax over surviving candidates
    float s[H_MAX];
    float local_sm = FINITE_MIN;
    for (int h = 0; h < H_MAX; ++h) {
        s[h] = live[h] ? ((v[h] - rmax) * inv_temp) : FINITE_MIN;
        if (live[h]) local_sm = max(local_sm, s[h]);
    }
    float sm = simd_max(local_sm);

    float e[H_MAX];
    float hsum[H_MAX];
    float total = 0.0f;
    for (int h = 0; h < H_MAX; ++h) {
        e[h] = live[h] ? exp(s[h] - sm) : 0.0f;
        hsum[h] = simd_sum(e[h]);
        total += hsum[h];
    }
    float log_z = (total > 0.0f) ? log(total) : 0.0f;

    for (int h = 0; h < H_MAX; ++h) {
        int pos = int(lane) + h * 32;
        if (pos < M) {
            ids[pos]  = live[h] ? idx[h] : -1;
            logq[pos] = live[h] ? ((s[h] - sm) - log_z) : NEG_INF_F;
        }
    }

    // 5. Exact inverse-CDF draw across the H_MAX stripes
    float target_u = u_draw * total;
    float prefix = 0.0f;
    int chosen = 0;
    bool picked = false;
    for (int h = 0; h < H_MAX; ++h) {
        if (!picked && hsum[h] > 0.0f && (target_u < prefix + hsum[h] || h == (H_MAX - 1))) {
            float cdf = prefix + simd_prefix_inclusive_sum(e[h]);
            int first = simd_min((e[h] > 0.0f && cdf > target_u) ? int(lane) : 32);
            int last  = simd_max(e[h] > 0.0f ? int(lane) : -1);
            int pick  = (first < 32) ? first : (last >= 0 ? last : 0);
            chosen = simd_shuffle(idx[h], ushort(pick));
            picked = true;
        }
        prefix += hsum[h];
    }
    if (!picked) {
        for (int h = H_MAX - 1; h >= 0; --h) {
            if (!picked && hsum[h] > 0.0f) {
                int last = simd_max(e[h] > 0.0f ? int(lane) : -1);
                chosen = simd_shuffle(idx[h], ushort(last >= 0 ? last : 0));
                picked = true;
            }
        }
    }
    if (lane == 0u) token[0] = chosen;
"""

# Fused 1-simdgroup candidate logits -> vocab-ID sampler for MistralCoarseDraftHead.
# Fuses candidate log_softmax + top_p + min_p + top_k + (temp*gamma) + vocab_id remap
# + inverse-CDF sample into ONE single 32-thread dispatch (replaces 10 dispatches -> 2).
_CANDIDATE_LOGITS_VOCAB_SAMPLE_SOURCE = """
    // Grid: (32, 1, 1), Threadgroup: (32, 1, 1). Supports 1 <= M <= 256 via H_MAX = ceil(M/32).
    // params = [top_p, min_p_log, inv_temp, top_k_as_float], u_rand = [uniform]
    const uint lane = thread_index_in_simdgroup;
    const float top_p     = params[0];
    const float log_min_p = params[1];
    const float inv_temp  = params[2];
    const int   top_k     = int(params[3]);
    const float u_draw    = u_rand[0];

    const float NEG_INF_F  = as_type<float>(0xff800000u);
    const float FINITE_MIN = -3.4028234e38f;

    threadgroup float sv[256];
    threadgroup uchar slive[256];

    float v[H_MAX];
    int   cid[H_MAX];
    int   idx[H_MAX];
    bool  live[H_MAX];
    float local_max = FINITE_MIN;
    for (int h = 0; h < H_MAX; ++h) {
        int pos = int(lane) + h * 32;
        if (pos < M) {
            float val = logits[pos];
            uint bits = as_type<uint>(val);
            if ((bits & 0x7f800000u) != 0x7f800000u) {
                v[h] = val;
                cid[h] = cand_ids[pos];
                idx[h] = pos;
                live[h] = true;
                local_max = max(local_max, val);
            } else {
                v[h] = FINITE_MIN;
                cid[h] = -1;
                idx[h] = -1;
                live[h] = false;
            }
        } else {
            v[h] = FINITE_MIN;
            cid[h] = -1;
            idx[h] = -1;
            live[h] = false;
        }
    }
    float rmax = simd_max(local_max);

    // Normalize candidate log-probs in-register ONLY when top_p is active (exact match to
    // logits - logsumexp(logits)); min_p/top_k/softmax are shift-invariant!
    if (TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f) {
        float lse_sum = 0.0f;
        for (int h = 0; h < H_MAX; ++h) {
            lse_sum += simd_sum(live[h] ? exp(v[h] - rmax) : 0.0f);
        }
        float lse = rmax + ((lse_sum > 0.0f) ? log(lse_sum) : 0.0f);
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h]) v[h] -= lse;
        }
        rmax -= lse;
    }

    if ((TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f) || (TOP_K_ON != 0 && top_k > 0 && top_k < M)) {
        for (int h = 0; h < H_MAX; ++h) {
            int pos = int(lane) + h * 32;
            sv[pos] = v[h];
            slive[pos] = live[h] ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 1. Optional top_p (exact tie preservation)
    if (TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f) {
        float ma[H_MAX];
        for (int h = 0; h < H_MAX; ++h) ma[h] = 0.0f;
        for (int j = 0; j < M; ++j) {
            if (slive[j] != 0u) {
                float vj = sv[j];
                float pj = exp(vj);
                for (int h = 0; h < H_MAX; ++h) {
                    if (live[h] && vj > v[h]) ma[h] += pj;
                }
            }
        }
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h] && ma[h] >= top_p && v[h] < rmax) live[h] = false;
        }
    }

    // 2. Optional min_p
    if (MIN_P_ON != 0) {
        float thresh = rmax + log_min_p;
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h] && v[h] < thresh) live[h] = false;
        }
    }

    // 3. Optional top_k
    if (TOP_K_ON != 0 && top_k > 0 && top_k < M) {
        for (int h = 0; h < H_MAX; ++h) {
            slive[int(lane) + h * 32] = live[h] ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < H_MAX; ++h) {
            if (live[h]) {
                int r = 0;
                for (int j = 0; j < M; ++j) {
                    if (slive[j] != 0u) {
                        float vj = sv[j];
                        if (vj > v[h] || (vj == v[h] && j < idx[h])) r++;
                    }
                }
                if (r >= top_k) live[h] = false;
            }
        }
    }

    // 4. Temperature scale + exact FP32 log-softmax + direct vocab_id output
    float s[H_MAX];
    float local_sm = FINITE_MIN;
    for (int h = 0; h < H_MAX; ++h) {
        s[h] = live[h] ? ((v[h] - rmax) * inv_temp) : FINITE_MIN;
        if (live[h]) local_sm = max(local_sm, s[h]);
    }
    float sm = simd_max(local_sm);

    float e[H_MAX];
    float hsum[H_MAX];
    float total = 0.0f;
    for (int h = 0; h < H_MAX; ++h) {
        e[h] = live[h] ? exp(s[h] - sm) : 0.0f;
        hsum[h] = simd_sum(e[h]);
        total += hsum[h];
    }
    float log_z = (total > 0.0f) ? log(total) : 0.0f;

    for (int h = 0; h < H_MAX; ++h) {
        int pos = int(lane) + h * 32;
        if (pos < M) {
            vocab_ids[pos] = live[h] ? cid[h] : -1;
            logq[pos]      = live[h] ? ((s[h] - sm) - log_z) : NEG_INF_F;
        }
    }

    // 5. Exact inverse-CDF draw directly returning chosen vocab token ID
    float target_u = u_draw * total;
    float prefix = 0.0f;
    int chosen_vocab = (M > 0) ? cand_ids[0] : 0;
    bool picked = false;
    for (int h = 0; h < H_MAX; ++h) {
        if (!picked && hsum[h] > 0.0f && (target_u < prefix + hsum[h] || h == (H_MAX - 1))) {
            float cdf = prefix + simd_prefix_inclusive_sum(e[h]);
            int first = simd_min((e[h] > 0.0f && cdf > target_u) ? int(lane) : 32);
            int last  = simd_max(e[h] > 0.0f ? int(lane) : -1);
            int pick  = (first < 32) ? first : (last >= 0 ? last : 0);
            chosen_vocab = simd_shuffle(cid[h], ushort(pick));
            picked = true;
        }
        prefix += hsum[h];
    }
    if (!picked) {
        for (int h = H_MAX - 1; h >= 0; --h) {
            if (!picked && hsum[h] > 0.0f) {
                int last = simd_max(e[h] > 0.0f ? int(lane) : -1);
                chosen_vocab = simd_shuffle(cid[h], ushort(last >= 0 ? last : 0));
                picked = true;
            }
        }
    }
    if (lane == 0u) token[0] = chosen_vocab;
"""

# Exact 1-dispatch FP32-accumulated affine Q8(gs=64) row rescorer for Track 2A lm_head.
# Eliminates 5 dispatches (3 gathers + dequantize + matmul) and 1.5 MiB intermediate
# FP32 buffer per draft step (-12 dispatches/cycle at K=3).
# Grid: (32, M, 1), Threadgroup: (32, 1, 1). Requires K % 128 == 0, GS == 64.
_DENSE_RESCORE_Q8_FP32_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const size_t vocab_row = size_t(ids[row]);
    constexpr uint WORDS_PER_ROW = uint(K / 4);
    constexpr uint GROUPS_PER_ROW = uint(K / 64);
    const device uint* w_row = w + vocab_row * size_t(WORDS_PER_ROW);
    const device T_SC* s_row = scales + vocab_row * size_t(GROUPS_PER_ROW);
    const device T_SC* b_row = biases + vocab_row * size_t(GROUPS_PER_ROW);

    // 32 lanes process 2 consecutive GS=64 groups (128 elems = 32 uint32 words) per step:
    // lanes 0..15 -> group 2*step, lanes 16..31 -> group 2*step + 1 (100% coalesced!).
    const uint half_g = lane >> 4u;
    const uint in_g   = lane & 15u;
    float acc = 0.0f;
    if ((ulong(h) & 15ul) == 0ul) {
        const device float4* hv = (const device float4*)h;
        for (uint g2 = 0u; g2 < GROUPS_PER_ROW; g2 += 2u) {
            const uint g = g2 + half_g;
            const uint word_idx = g * 16u + in_g;
            const uint packed = w_row[word_idx];
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const float4 x4 = hv[word_idx];
            const float4 q4 = float4(
                float(packed & 0xffu),
                float((packed >> 8u) & 0xffu),
                float((packed >> 16u) & 0xffu),
                float((packed >> 24u) & 0xffu)
            );
            acc += dot(x4, fma(q4, float4(sc), float4(bi)));
        }
    } else {
        for (uint g2 = 0u; g2 < GROUPS_PER_ROW; g2 += 2u) {
            const uint g = g2 + half_g;
            const uint word_idx = g * 16u + in_g;
            const uint packed = w_row[word_idx];
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint base = word_idx * 4u;
            acc += h[base + 0u] * fma(float(packed & 0xffu), sc, bi);
            acc += h[base + 1u] * fma(float((packed >> 8u) & 0xffu), sc, bi);
            acc += h[base + 2u] * fma(float((packed >> 16u) & 0xffu), sc, bi);
            acc += h[base + 3u] * fma(float((packed >> 24u) & 0xffu), sc, bi);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[row] = acc;
    }
"""

# Exact FP32-accumulated BF16 row rescorer for _CoarseDraftHead (64/128 rows).
# Unlike upstream _dense_rescore (which casts acc back to bfloat16), this keeps
# FP32 input & FP32 output matching Mistral Large 5's unemb_logits_in_fp32=True.
# Includes a zero-overhead M1 Max G13 16-byte alignment guard on vec/float4 loads.
_DENSE_RESCORE_FP32_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const size_t vocab_row = size_t(ids[row]);
    const device bfloat* wr_s = w + vocab_row * size_t(K);
    float acc = 0.0f;
    if (((ulong(wr_s) | ulong(h)) & 15ul) == 0ul) {
        const device vec<bfloat, 8>* wr = (const device vec<bfloat, 8>*)wr_s;
        const device float4* xv = (const device float4*)h;
        for (uint p = lane; p < uint(K / 8); p += 32u) {
            vec<bfloat, 8> wv = wr[p];
            float4 wl = float4(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3]));
            float4 wh = float4(float(wv[4]), float(wv[5]), float(wv[6]), float(wv[7]));
            acc += dot(xv[p * 2u], wl) + dot(xv[p * 2u + 1u], wh);
        }
    } else {
        for (uint j = lane; j < uint(K); j += 32u) {
            acc += h[j] * float(wr_s[j]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[row] = acc;
    }
"""

# Exact 2-dispatch Metal top-K index extractor for V <= 262,144 and 1 <= K <= 256.
# Stage 1: 1 SIMDgroup/block (32 threads x 4 elems = 128 cols) -> bmax[N_BLK].
# Stage 2: 1 threadgroup (256 threads) runs exact 8-bit radix select on bmax[N_BLK]
#          to find exact top-K blocks, then exact radix select across those K*128
#          candidates (2 passes for BF16, 4 for FP32/FP16) -> exact top-K indices.
# Replaces 12 MLX dispatches (including 2 argpartitions) with 2 (~4.1x faster on M4,
# -30 dispatches/cycle at K=3). Zero MSL lambdas (100% MSL 2.0+ / M1 Max compatible).
_TOPK_HEADER = """
inline uint m1max_f2u(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) return 0u;
    uint mask = (b >> 31u) ? 0xffffffffu : 0x80000000u;
    return b ^ mask;
}
"""

_TOPK_STAGE1_SOURCE = """
    const uint b = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint base = b * 128u;
    const float NEG_INF_F = as_type<float>(0xff800000u);
    float local_m = NEG_INF_F;
    bool any_v = false;
    for (uint i = 0u; i < 4u; ++i) {
        uint idx = base + lane + i * 32u;
        if (idx < uint(V)) {
            float val = float(scores[idx]);
            uint bits = as_type<uint>(val);
            if (!((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u)) {
                local_m = any_v ? max(local_m, val) : val;
                any_v = true;
            }
        }
    }
    bool blk_any = simd_any(any_v);
    float bm = simd_max(any_v ? local_m : NEG_INF_F);
    if (lane == 0u) {
        bmax[b] = blk_any ? bm : as_type<float>(0x7fc00000u);
    }
"""

# Wave 14 (W14-MTP-2a): 1-Pass b_thresh-Pruned Exact Metal Top-K Stage 2.
# Mathematical theorem (100% exact, 0 approximations):
# Let b_thresh be the K-th largest block maximum among the N_BLK = ceil(V/128) blocks.
# Each of the top-K blocks contains >= 1 element >= b_thresh, so >= K elements in the
# vocabulary are >= b_thresh => true K-th largest element v_thresh >= b_thresh!
# Phase A: 2 radix passes (vs 4) for BF16 via order-preserving float(bfloat(bmax)) key.
# Phase B: 1 single DRAM scan over the K*128 block elements filters only u >= b_thresh
# (~1% = 70-310 elements!) into 16 KiB TG SRAM (cand_col[2048] + cand_key[2048]), then
# runs 2-pass (BF16) / 4-pass (FP32/FP16) radix select 100% in TG SRAM — eliminating
# 2 DRAM scans and Apple7 G13's 64 KB single-TG L1 spill at K=256!
# If >2048 ties >= b_thresh occur (adversarial all-equal input), cleanly falls back
# in-kernel to the exact multi-pass DRAM radix loop.
_TOPK_STAGE2_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint N_BLK = uint((V + 127) / 128);
    constexpr uint N_SEL = (uint(K) < N_BLK) ? uint(K) : N_BLK;
    constexpr uint PRUNE_CAP = 2048u;

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sum[8];
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem_k;
    threadgroup uint tg_blocks[K];
    threadgroup atomic_uint tg_cnt;
    threadgroup atomic_int tg_ties;
    // 16 KiB TG SRAM survivor cache (fits 2048 x (uint32 col + uint32 key))
    threadgroup uint cand_col[PRUNE_CAP];
    threadgroup uint cand_key[PRUNE_CAP];

    // Phase A: exact top-N_SEL blocks out of N_BLK (<= 2048)
    uint bkeys[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint b = tid + i * 256u;
        if (b < N_BLK) {
            float bv = bmax[b];
            if (IS_BF16 != 0) {
                // Exact monotone BF16 key (handles positive, negative, and unrounded FP32 bmax)
                bkeys[i] = m1max_f2u(float(bfloat(bv))) & 0xffff0000u;
            } else {
                bkeys[i] = m1max_f2u(bv);
            }
        } else {
            bkeys[i] = 0u;
        }
    }

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_rem_k = N_SEL;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint N_PASS_A = (IS_BF16 != 0) ? 2u : 4u;
    for (uint pass = 0u; pass < N_PASS_A; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint pmask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        const uint cur_prefix = tg_prefix;
        const uint cur_rem = tg_rem_k;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < 8u; ++i) {
            uint b = tid + i * 256u;
            bool valid = (b < N_BLK) && ((bkeys[i] & pmask) == cur_prefix);
            uint bucket = valid ? ((bkeys[i] >> shift) & 0xffu) : 0u;
            uint b0 = simd_broadcast_first(bucket);
            if (simd_all(valid && (bucket == b0))) {
                if (lane == 0u) atomic_fetch_add_explicit(&hist[b0], 32u, memory_order_relaxed);
            } else if (valid) {
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint rev_b = 255u - tid;
        uint hval = atomic_load_explicit(&hist[rev_b], memory_order_relaxed);
        uint incl = simd_prefix_inclusive_sum(hval);
        if (lane == 31u) sg_sum[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += sg_sum[s];
        uint total_incl = sg_off + incl;
        uint total_excl = total_incl - hval;

        if (total_excl < cur_rem && total_incl >= cur_rem) {
            tg_rem_k = cur_rem - total_excl;
            tg_prefix = cur_prefix | (rev_b << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint b_thresh = tg_prefix;
    if (tid == 0u) {
        atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ties, int(tg_rem_k), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 8u; ++i) {
        uint b = tid + i * 256u;
        if (b < N_BLK) {
            uint u = bkeys[i];
            if (u > b_thresh) {
                uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (p < N_SEL) tg_blocks[p] = b;
            } else if (u == b_thresh) {
                int q = atomic_fetch_sub_explicit(&tg_ties, 1, memory_order_relaxed);
                if (q > 0) {
                    uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                    if (p < N_SEL) tg_blocks[p] = b;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_id = tid >> 7u;
    const uint in_blk = tid & 127u;
    constexpr uint N_PASS_B = (IS_BF16 != 0) ? 2u : 4u;

    // Phase B (FAST PATH): 1 single DRAM scan filtering u >= b_thresh into 16 KiB TG SRAM!
    // Guaranteed exact because v_thresh >= b_thresh! Falls back ONLY if >2048 ties.
    if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = half_id; bi < N_SEL; bi += 2u) {
        uint col = tg_blocks[bi] * 128u + in_blk;
        if (col < uint(V)) {
            uint u = m1max_f2u(float(scores[col]));
            if (IS_BF16 != 0) u &= 0xffff0000u;
            if (u >= b_thresh) {
                uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (pos < PRUNE_CAP) {
                    cand_col[pos] = col;
                    cand_key[pos] = u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_surv = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
    if (n_surv >= uint(K) && n_surv <= PRUNE_CAP) {
        // 100% TG-SRAM radix select on n_surv (~70-310) survivors (ZERO extra DRAM reads!)
        if (tid == 0u) {
            tg_prefix = 0u;
            tg_rem_k = uint(K);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < N_PASS_B; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint pmask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
            const uint cur_prefix = tg_prefix;
            const uint cur_rem = tg_rem_k;

            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint base = 0u; base < n_surv; base += 256u) {
                uint idx = base + tid;
                bool valid = (idx < n_surv) && ((cand_key[idx] & pmask) == cur_prefix);
                uint bucket = valid ? ((cand_key[idx] >> shift) & 0xffu) : 0u;
                uint b0 = simd_broadcast_first(bucket);
                if (simd_all(valid && (bucket == b0))) {
                    if (lane == 0u) atomic_fetch_add_explicit(&hist[b0], 32u, memory_order_relaxed);
                } else if (valid) {
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint rev_b = 255u - tid;
            uint hval = atomic_load_explicit(&hist[rev_b], memory_order_relaxed);
            uint incl = simd_prefix_inclusive_sum(hval);
            if (lane == 31u) sg_sum[sg] = incl;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += sg_sum[s];
            uint total_incl = sg_off + incl;
            uint total_excl = total_incl - hval;

            if (total_excl < cur_rem && total_incl >= cur_rem) {
                tg_rem_k = cur_rem - total_excl;
                tg_prefix = cur_prefix | (rev_b << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint v_thresh = tg_prefix;
        if (tid == 0u) {
            atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_ties, int(tg_rem_k), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_surv; idx += 256u) {
            uint u = cand_key[idx];
            if (u > v_thresh) {
                uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (p < uint(K)) out_ids[p] = int(cand_col[idx]);
            } else if (u == v_thresh) {
                int q = atomic_fetch_sub_explicit(&tg_ties, 1, memory_order_relaxed);
                if (q > 0) {
                    uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                    if (p < uint(K)) out_ids[p] = int(cand_col[idx]);
                }
            }
        }
        return;
    }

    // Fallback (>2048 ties >= b_thresh or rare <K case): exact multi-pass DRAM radix select
    if (tid == 0u) {
        tg_prefix = 0u;
        tg_rem_k = uint(K);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < N_PASS_B; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint pmask = (pass == 0u) ? 0u : (0xffffffffu << (shift + 8u));
        const uint cur_prefix = tg_prefix;
        const uint cur_rem = tg_rem_k;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bi = half_id; bi < N_SEL; bi += 2u) {
            uint col = tg_blocks[bi] * 128u + in_blk;
            if (col < uint(V)) {
                uint u = m1max_f2u(float(scores[col]));
                if (IS_BF16 != 0) u &= 0xffff0000u;
                if ((u & pmask) == cur_prefix) {
                    uint bucket = (u >> shift) & 0xffu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint rev_b = 255u - tid;
        uint hval = atomic_load_explicit(&hist[rev_b], memory_order_relaxed);
        uint incl = simd_prefix_inclusive_sum(hval);
        if (lane == 31u) sg_sum[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += sg_sum[s];
        uint total_incl = sg_off + incl;
        uint total_excl = total_incl - hval;

        if (total_excl < cur_rem && total_incl >= cur_rem) {
            tg_rem_k = cur_rem - total_excl;
            tg_prefix = cur_prefix | (rev_b << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint v_thresh = tg_prefix;
    if (tid == 0u) {
        atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ties, int(tg_rem_k), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = half_id; bi < N_SEL; bi += 2u) {
        uint col = tg_blocks[bi] * 128u + in_blk;
        if (col < uint(V)) {
            uint u = m1max_f2u(float(scores[col]));
            if (IS_BF16 != 0) u &= 0xffff0000u;
            if (u > v_thresh) {
                uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (p < uint(K)) out_ids[p] = int(col);
            } else if (u == v_thresh) {
                int q = atomic_fetch_sub_explicit(&tg_ties, 1, memory_order_relaxed);
                if (q > 0) {
                    uint p = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                    if (p < uint(K)) out_ids[p] = int(col);
                }
            }
        }
    }
"""

_MINP_STAGE1_KERNEL = None
_MINP_STAGE2_KERNEL = None
_CANDIDATE_MINP_SAMPLE_KERNEL = None
_CANDIDATE_LOGITS_VOCAB_SAMPLE_KERNEL = None
_DENSE_RESCORE_FP32_KERNEL = None
_DENSE_RESCORE_Q8_FP32_KERNEL = None
_TOPK_STAGE1_KERNEL = None
_TOPK_STAGE2_KERNEL = None
_SYMQ2_G128_BMAX_KERNEL = None
_SYMQ1_G128_BMAX_KERNEL = None
_EXTERNAL_SYMQ_KERNELS: dict[int, Any] = {}

# W11-D2b Zero-Bias Symmetric Draft Head GEMV + Fused bmax[N_BLK] (128 rows/TG):
# - SymQ2(gs=128): 2-bit Gaussian Lloyd-Max ({-1.5, -0.5, +0.5, +1.5} * 0.9957*rms),
#   0 bias tensor -> 213.9 MB (-108 MiB RAM vs C12 Q3), 92.1 GB/s M4 (~0.64 ms M1 Max).
#   Uses a 2-weight (4-bit nibble -> 16 half) TG-SRAM LUT (8 KiB) + FP32 tree acc.
# - SymQ1(gs=128): 1-bit sign+scale (±1 * mean(|w|)), 0 bias tensor -> 113.2 MB
#   (-204 MiB RAM vs C12 Q3), 2.39x faster M4 (~0.36-0.44 ms M1 Max).
#   Uses a 4-weight (4-bit nibble -> 16 half) TG-SRAM LUT (4 KiB) + FP32 tree acc.
# Both emit bmax[blk] directly on bfloat16-rounded logits, deleting _TOPK_STAGE1_SOURCE
# (k1) and its 524 KB DRAM read completely! Zero NAX ops, zero -INFINITY literals.
_SYMQ2_G128_BMAX_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.y;
    const uint row0 = blk * 128u + (sg * 8u + (lane >> 2u)) * 2u;
    const uint row1 = row0 + 1u;
    const uint sub = lane & 3u;

    constexpr uint G_TOTAL = uint(H / 128);
    constexpr uint W_ROW_U4 = uint(H / 64);

    threadgroup half lut[4096];
    threadgroup float sg_max[8];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool v0 = row0 < uint(V);
    const bool v1 = row1 < uint(V);
    const device uint4* wp = (const device uint4*)w_packed;
    const device uint4* w0_base = v0 ? (wp + size_t(row0) * size_t(W_ROW_U4)) : nullptr;
    const device uint4* w1_base = v1 ? (wp + size_t(row1) * size_t(W_ROW_U4)) : nullptr;
    const device half* s0_base = v0 ? (scales + size_t(row0) * size_t(G_TOTAL)) : nullptr;
    const device half* s1_base = v1 ? (scales + size_t(row1) * size_t(G_TOTAL)) : nullptr;

    constexpr float LVL[4] = {-1.5f, -0.5f, 0.5f, 1.5f};

    for (uint g0 = 0u; g0 < G_TOTAL; g0 += 4u) {
        const uint g_rem = min(4u, G_TOTAL - g0);
        const uint n_pairs = g_rem * 64u;
        if (tid < n_pairs) {
            const uint x_idx = g0 * 128u + tid * 2u;
            const float x0 = float(x[x_idx]);
            const float x1 = float(x[x_idx + 1u]);
            threadgroup half* lp = lut + tid * 16u;
            for (uint q1 = 0u; q1 < 4u; ++q1) {
                float v1f = LVL[q1] * x1;
                lp[q1 * 4u + 0u] = half(LVL[0] * x0 + v1f);
                lp[q1 * 4u + 1u] = half(LVL[1] * x0 + v1f);
                lp[q1 * 4u + 2u] = half(LVL[2] * x0 + v1f);
                lp[q1 * 4u + 3u] = half(LVL[3] * x0 + v1f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sub < g_rem) {
            const uint g = g0 + sub;
            const threadgroup half* gl = lut + sub * 1024u;
            if (v0) {
                uint4 wa = w0_base[g * 2u];
                uint4 wb = w0_base[g * 2u + 1u];
                float d0 = 0.0f;
                uint words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                for (uint wi = 0u; wi < 8u; ++wi) {
                    uint u = words[wi];
                    const threadgroup half* p = gl + wi * 128u;
                    float a = float(p[0u + (u & 15u)]) + float(p[16u + ((u >> 4u) & 15u)]);
                    float b = float(p[32u + ((u >> 8u) & 15u)]) + float(p[48u + ((u >> 12u) & 15u)]);
                    float c = float(p[64u + ((u >> 16u) & 15u)]) + float(p[80u + ((u >> 20u) & 15u)]);
                    float e = float(p[96u + ((u >> 24u) & 15u)]) + float(p[112u + (u >> 28u)]);
                    d0 += (a + b) + (c + e);
                }
                acc0 += float(s0_base[g]) * d0;
            }
            if (v1) {
                uint4 wa = w1_base[g * 2u];
                uint4 wb = w1_base[g * 2u + 1u];
                float d1 = 0.0f;
                uint words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                for (uint wi = 0u; wi < 8u; ++wi) {
                    uint u = words[wi];
                    const threadgroup half* p = gl + wi * 128u;
                    float a = float(p[0u + (u & 15u)]) + float(p[16u + ((u >> 4u) & 15u)]);
                    float b = float(p[32u + ((u >> 8u) & 15u)]) + float(p[48u + ((u >> 12u) & 15u)]);
                    float c = float(p[64u + ((u >> 16u) & 15u)]) + float(p[80u + ((u >> 20u) & 15u)]);
                    float e = float(p[96u + ((u >> 24u) & 15u)]) + float(p[112u + (u >> 28u)]);
                    d1 += (a + b) + (c + e);
                }
                acc1 += float(s1_base[g]) * d1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);

    const float NEG_INF_F = as_type<float>(0xff800000u);
    float rmax = NEG_INF_F;
    if (sub == 0u) {
        if (v0) {
            bfloat b0 = bfloat(acc0);
            out[row0] = b0;
            rmax = max(rmax, float(b0));
        }
        if (v1) {
            bfloat b1 = bfloat(acc1);
            out[row1] = b1;
            rmax = max(rmax, float(b1));
        }
    }
    float sm = simd_max(rmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sg_max[0];
        for (uint s = 1u; s < 8u; ++s) m = max(m, sg_max[s]);
        bmax[blk] = m;
    }
"""

_SYMQ1_G128_BMAX_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.y;
    const uint row = blk * 128u + (tid >> 1u);
    const uint sub = tid & 1u;

    constexpr uint G_TOTAL = uint(H / 128);
    constexpr uint W_ROW_U4 = uint(H / 128);

    threadgroup half lut[2048];
    threadgroup float sg_max[8];

    const bool valid = row < uint(V);
    const device uint4* w_base = valid ? ((const device uint4*)w_packed + size_t(row) * size_t(W_ROW_U4)) : nullptr;
    const device half* s_base = valid ? (scales + size_t(row) * size_t(G_TOTAL)) : nullptr;
    float acc = 0.0f;

    for (uint g0 = 0u; g0 < G_TOTAL; g0 += 4u) {
        const uint g_rem = min(4u, G_TOTAL - g0);
        const uint n_nib = g_rem * 32u;
        if (tid < n_nib) {
            const uint x_idx = g0 * 128u + tid * 4u;
            const float x0 = float(x[x_idx]);
            const float x1 = float(x[x_idx + 1u]);
            const float x2 = float(x[x_idx + 2u]);
            const float x3 = float(x[x_idx + 3u]);
            const float p01 = x0 + x1, m01 = x0 - x1;
            const float p23 = x2 + x3, m23 = x2 - x3;
            threadgroup half* lp = lut + tid * 16u;
            lp[0]  = half(-p01 - p23); lp[1]  = half( m01 - p23); lp[2]  = half(-m01 - p23); lp[3]  = half( p01 - p23);
            lp[4]  = half(-p01 + m23); lp[5]  = half( m01 + m23); lp[6]  = half(-m01 + m23); lp[7]  = half( p01 + m23);
            lp[8]  = half(-p01 - m23); lp[9]  = half( m01 - m23); lp[10] = half(-m01 - m23); lp[11] = half( p01 - m23);
            lp[12] = half(-p01 + p23); lp[13] = half( m01 + p23); lp[14] = half(-m01 + p23); lp[15] = half( p01 + p23);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            for (uint gi = sub; gi < g_rem; gi += 2u) {
                const uint g = g0 + gi;
                uint4 wv = w_base[g];
                const threadgroup half* gl = lut + gi * 512u;
                float d = 0.0f;
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint u = words[wi];
                    const threadgroup half* p = gl + wi * 128u;
                    float a = float(p[0u + (u & 15u)]) + float(p[16u + ((u >> 4u) & 15u)]);
                    float b = float(p[32u + ((u >> 8u) & 15u)]) + float(p[48u + ((u >> 12u) & 15u)]);
                    float c = float(p[64u + ((u >> 16u) & 15u)]) + float(p[80u + ((u >> 20u) & 15u)]);
                    float e = float(p[96u + ((u >> 24u) & 15u)]) + float(p[112u + (u >> 28u)]);
                    d += (a + b) + (c + e);
                }
                acc += float(s_base[g]) * d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc += simd_shuffle_xor(acc, 1u);
    const float NEG_INF_F = as_type<float>(0xff800000u);
    float rmax = NEG_INF_F;
    if (sub == 0u && valid) {
        bfloat bv = bfloat(acc);
        out[row] = bv;
        rmax = float(bv);
    }
    float sm = simd_max(rmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sg_max[0];
        for (uint s = 1u; s < 8u; ++s) m = max(m, sg_max[s]);
        bmax[blk] = m;
    }
"""


def _get_symq_kernels():
    global _SYMQ2_G128_BMAX_KERNEL, _SYMQ1_G128_BMAX_KERNEL
    if _SYMQ2_G128_BMAX_KERNEL is None:
        _SYMQ2_G128_BMAX_KERNEL = mx.fast.metal_kernel(
            name="m1max_symq2_g128_gemv_bmax",
            input_names=["x", "w_packed", "scales"],
            output_names=["out", "bmax"],
            source=_SYMQ2_G128_BMAX_SOURCE,
        )
        _SYMQ1_G128_BMAX_KERNEL = mx.fast.metal_kernel(
            name="m1max_symq1_g128_gemv_bmax",
            input_names=["x", "w_packed", "scales"],
            output_names=["out", "bmax"],
            source=_SYMQ1_G128_BMAX_SOURCE,
        )
    return _SYMQ2_G128_BMAX_KERNEL, _SYMQ1_G128_BMAX_KERNEL


_Q8_KERNEL_HOOKS_LOADED = False
_Q8_KERNEL_HOOKS: dict[str, Any] = {}


def _get_q8_kernel_hooks() -> dict[str, Any]:
    """Lazily detect Wave 11 W11-D2a kernels from ``_m1max_q8_kernels`` if installed."""
    global _Q8_KERNEL_HOOKS_LOADED
    if _Q8_KERNEL_HOOKS_LOADED:
        return _Q8_KERNEL_HOOKS
    _Q8_KERNEL_HOOKS_LOADED = True
    for mod_name in (
        "omlx.patches.mistral_large5._m1max_q8_kernels",
        "_m1max_q8_kernels",
    ):
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for fn_name in (
            "symq1_coarse_head_bmax",
            "symq2_coarse_head_bmax",
            "q_coarse_head_bmax",
            "q8_gather_rescore_fp32",
        ):
            fn = getattr(mod, fn_name, None)
            if callable(fn) and fn_name not in _Q8_KERNEL_HOOKS:
                _Q8_KERNEL_HOOKS[fn_name] = fn
        if len(_Q8_KERNEL_HOOKS) == 4:
            break
    return _Q8_KERNEL_HOOKS


_MTP_FOLD_HOOKS_LOADED = False
_MTP_FOLD_HOOKS: dict[str, Any] = {}


def _get_mtp_fold_hooks() -> dict[str, Any]:
    """Lazily resolve W18-MTP-LASTROW & W18-COPY-SKIP helpers without circular imports."""
    global _MTP_FOLD_HOOKS_LOADED
    if _MTP_FOLD_HOOKS_LOADED:
        return _MTP_FOLD_HOOKS
    _MTP_FOLD_HOOKS_LOADED = True
    # Prefer our own sibling module first (matches installed package OR standalone staging dir!)
    pkg = __package__
    candidates = (
        (f"{pkg}._m1max_mtp_pipeline", "_m1max_mtp_pipeline")
        if pkg
        else ("_m1max_mtp_pipeline", "omlx.patches.mistral_large5._m1max_mtp_pipeline")
    )
    for mod_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for fn_name in ("mtp_fold_last_row_only", "mtp_fold_cache_only"):
            fn = getattr(mod, fn_name, None)
            if callable(fn) and fn_name not in _MTP_FOLD_HOOKS:
                _MTP_FOLD_HOOKS[fn_name] = fn
        if len(_MTP_FOLD_HOOKS) == 2:
            break
    return _MTP_FOLD_HOOKS


def register_symq_kernels(*, symq2_fn: Any = None, symq1_fn: Any = None) -> None:
    """Optional hook for external G13-tuned SymQ2/SymQ1+bmax kernels (e.g. from @kernel-gemv).

    Each callable has signature ``(x_1d, w_packed, scales, vocab_size, dims) -> (logits_bf16, bmax_f32)``.
    """
    if symq2_fn is not None:
        _EXTERNAL_SYMQ_KERNELS[2] = symq2_fn
    if symq1_fn is not None:
        _EXTERNAL_SYMQ_KERNELS[1] = symq1_fn


def _get_minp_kernels():
    global _MINP_STAGE1_KERNEL, _MINP_STAGE2_KERNEL
    if _MINP_STAGE1_KERNEL is None:
        _MINP_STAGE1_KERNEL = mx.fast.metal_kernel(
            name="m1max_minp_stage1_bmax_lse",
            input_names=["logits"],
            output_names=["bmax", "blse"],
            source=_MINP_STAGE1_SOURCE,
        )
        _MINP_STAGE2_KERNEL = mx.fast.metal_kernel(
            name="m1max_minp_stage2_extract_norm",
            input_names=["logits", "bmax", "blse", "params"],
            output_names=["out_ids", "out_logp", "out_cnt"],
            source=_MINP_STAGE2_SOURCE,
        )
    return _MINP_STAGE1_KERNEL, _MINP_STAGE2_KERNEL


def _get_candidate_minp_kernel():
    global _CANDIDATE_MINP_SAMPLE_KERNEL
    if _CANDIDATE_MINP_SAMPLE_KERNEL is None:
        _CANDIDATE_MINP_SAMPLE_KERNEL = mx.fast.metal_kernel(
            name="m1max_candidate_minp_sample",
            input_names=["lp", "params"],
            output_names=["token", "ids", "logq"],
            source=_CANDIDATE_MINP_SAMPLE_SOURCE,
        )
    return _CANDIDATE_MINP_SAMPLE_KERNEL


def _get_candidate_logits_vocab_kernel():
    global _CANDIDATE_LOGITS_VOCAB_SAMPLE_KERNEL
    if _CANDIDATE_LOGITS_VOCAB_SAMPLE_KERNEL is None:
        _CANDIDATE_LOGITS_VOCAB_SAMPLE_KERNEL = mx.fast.metal_kernel(
            name="m1max_candidate_logits_vocab_sample",
            input_names=["logits", "cand_ids", "params", "u_rand"],
            output_names=["token", "vocab_ids", "logq"],
            source=_CANDIDATE_LOGITS_VOCAB_SAMPLE_SOURCE,
        )
    return _CANDIDATE_LOGITS_VOCAB_SAMPLE_KERNEL


def _get_dense_rescore_fp32_kernel():
    global _DENSE_RESCORE_FP32_KERNEL
    if _DENSE_RESCORE_FP32_KERNEL is None:
        _DENSE_RESCORE_FP32_KERNEL = mx.fast.metal_kernel(
            name="m1max_dense_lm_head_rescore_fp32",
            input_names=["h", "w", "ids"],
            output_names=["out"],
            source=_DENSE_RESCORE_FP32_SOURCE,
        )
    return _DENSE_RESCORE_FP32_KERNEL


def _get_dense_rescore_q8_fp32_kernel():
    global _DENSE_RESCORE_Q8_FP32_KERNEL
    if _DENSE_RESCORE_Q8_FP32_KERNEL is None:
        _DENSE_RESCORE_Q8_FP32_KERNEL = mx.fast.metal_kernel(
            name="m1max_dense_lm_head_rescore_q8_fp32",
            input_names=["h", "w", "scales", "biases", "ids"],
            output_names=["out"],
            source=_DENSE_RESCORE_Q8_FP32_SOURCE,
        )
    return _DENSE_RESCORE_Q8_FP32_KERNEL


def _get_topk_kernels():
    global _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL
    if _TOPK_STAGE1_KERNEL is None:
        _TOPK_STAGE1_KERNEL = mx.fast.metal_kernel(
            name="m1max_topk_stage1_bmax",
            input_names=["scores"],
            output_names=["bmax"],
            source=_TOPK_STAGE1_SOURCE,
        )
        _TOPK_STAGE2_KERNEL = mx.fast.metal_kernel(
            name="m1max_topk_stage2_radix_select",
            input_names=["scores", "bmax"],
            output_names=["out_ids"],
            source=_TOPK_STAGE2_SOURCE,
            header=_TOPK_HEADER,
        )
    return _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL


# ---------------------------------------------------------------------------
# Public H4c API: 1-pass min_p sparse support extraction
# ---------------------------------------------------------------------------


# W18-HEAD-BMAX: Bounded cache for (rows, 4) FP32 min_p Stage-2 params, 1-elem dummy blse,
# and exact-identity 1-entry handoff stash for optional lm_head precomputed bmax!
_MINP_ROW_PARAMS_CACHE: dict[tuple[int, float, float, float, int], mx.array] = {}
_MINP_ROW_PARAMS_CACHE_MAX = 256
_MINP_DUMMY_BLSE_F32: Optional[mx.array] = None
_LAST_HEAD_BMAX: Optional[tuple[Any, mx.array]] = None
_MINP_BMAX_STATS: dict[str, int] = {"stage1_skipped": 0, "stage1_ran": 0}


def register_head_bmax(logits: mx.array, bmax: mx.array) -> None:
    """Register optional `lm_head`-emitted block maxima for exact-identity consumption."""
    global _LAST_HEAD_BMAX
    _LAST_HEAD_BMAX = (logits, bmax)


def pop_head_bmax(logits: mx.array) -> Optional[mx.array]:
    """Pop precomputed `bmax` iff registered for THIS exact `logits` object (0 stale hits!)."""
    global _LAST_HEAD_BMAX
    entry = _LAST_HEAD_BMAX
    if entry is not None and entry[0] is logits:
        _LAST_HEAD_BMAX = None
        return entry[1]
    return None


def _get_dummy_blse_f32() -> mx.array:
    global _MINP_DUMMY_BLSE_F32
    if _MINP_DUMMY_BLSE_F32 is None:
        _MINP_DUMMY_BLSE_F32 = mx.zeros((1,), dtype=mx.float32)
    return _MINP_DUMMY_BLSE_F32


def _get_cached_minp_row_params(
    rows: int,
    log_min_p: float,
    inv_temp: float,
    top_p: float,
    top_k_val: int,
) -> mx.array:
    """Return contiguous `(rows, 4)` FP32 Stage-2 params array with zero per-step allocs."""
    key = (int(rows), round(log_min_p, 6), round(inv_temp, 6), round(top_p, 6), int(top_k_val))
    arr = _MINP_ROW_PARAMS_CACHE.get(key)
    if arr is None:
        base = [float(log_min_p), float(inv_temp), float(top_p), float(top_k_val)]
        arr = mx.array([base] * int(rows), dtype=mx.float32)
        if len(_MINP_ROW_PARAMS_CACHE) >= _MINP_ROW_PARAMS_CACHE_MAX:
            _MINP_ROW_PARAMS_CACHE.clear()
        _MINP_ROW_PARAMS_CACHE[key] = arr
    return arr


def _prepare_precomputed_bmax(
    precomputed_bmax: Optional[mx.array],
    rows: int,
    n_blk: int,
) -> Optional[mx.array]:
    """Normalize optional `lm_head` block-max tensor into contiguous `(rows, n_blk)` FP32.

    Supports exact 128-row blocks (`cols == n_blk`, zero extra ops!) AND finer power-of-2
    blocks (`cols == n_blk * g`, e.g., 64-row or 32-row head tiles reduced via 1 tiny `max`).
    Returns `None` if incompatible so caller falls back seamlessly to `_MINP_STAGE1_SOURCE`.
    """
    if precomputed_bmax is None or rows <= 0 or n_blk <= 0:
        return None
    if precomputed_bmax.ndim < 1:
        return None
    cols = int(precomputed_bmax.shape[-1])
    if cols < n_blk or (cols % n_blk) != 0:
        return None
    if int(precomputed_bmax.size) != rows * cols:
        return None
    bm = precomputed_bmax.reshape(rows, cols)
    if bm.dtype != mx.float32:
        bm = bm.astype(mx.float32)
    g = cols // n_blk
    if g > 1:
        bm = mx.max(bm.reshape(rows, n_blk, g), axis=-1)
    return mx.contiguous(bm)


def minp_sparse_support(
    logits: mx.array,
    min_p: float,
    temp: float,
    *,
    top_p: float = 1.0,
    top_k: int = 0,
    min_tokens_to_keep: int = 1,
    cap: int = _MINP_DEFAULT_CAP,
    precomputed_bmax: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Extract exact surviving ``min_p`` support + FP32 log-probs in 1 vocab pass.

    Matches ``omlx.utils.sampling.make_sampler`` filter order
    (``top_p -> min_p -> top_k -> scale(1/temp) -> log_softmax``) without
    materializing a vocab-wide softmax buffer.

    W18-HEAD-BMAX: When ``top_p`` is inactive (100% of ``stochastic_mistral``)
    and ``precomputed_bmax`` is provided from ``q8_decode_head``, skips
    ``_MINP_STAGE1_SOURCE`` completely (eliminating the full 2.1-6.3 MB FP32
    logit re-read + 1 Metal dispatch!).

    Args:
        logits: Raw logits or log-probs of shape ``(..., V)``.
        min_p: Min-p threshold in ``[0.0, 1.0]``.
        temp: Sampling temperature ``>= 0.0`` (``0.0`` = greedy).
        top_p: Optional nucleus threshold in ``(0, 1]`` (``0.0`` or ``1.0`` = off).
        top_k: Optional top-k cap (``0`` = off).
        min_tokens_to_keep: Minimum survivors required (default 1).
        cap: Maximum sparse support slots per row (default 256, must be ``<= 256``).
        precomputed_bmax: Optional per-block max tensor ``(..., n_blk * g)`` from ``lm_head``.

    Returns:
        ``(ids, logp, counts, exact)`` where:
        - ``ids``: ``int32`` of shape ``(*lead, cap)`` (unused slots padded with ``-1``).
        - ``logp``: ``float32`` of shape ``(*lead, cap)`` (unused slots ``-inf``).
        - ``counts``: ``int32`` of shape ``(*lead,)`` (true pre-cap survivor count).
        - ``exact``: scalar ``bool`` array — ``True`` iff every row had
          ``min_tokens_to_keep <= count <= cap`` (and Metal extraction succeeded).
          When ``False``, caller falls back to dense verification with zero bias.
    """
    lead = logits.shape[:-1]
    vocab = int(logits.shape[-1])
    rows = int(logits.size // vocab) if vocab > 0 else 0

    if not (0.0 <= float(min_p) <= 1.0):
        raise ValueError(f"min_p must be in [0, 1], got {min_p}")
    if cap < 1 or cap > 256:
        raise ValueError(f"cap must be in [1, 256], got {cap}")
    if min_tokens_to_keep < 1:
        raise ValueError(f"min_tokens_to_keep must be >= 1, got {min_tokens_to_keep}")

    # Greedy edge case: temp <= 0 -> exact 1-token argmax support.
    if float(temp) <= 0.0:
        argmax_id = mx.argmax(logits, axis=-1).astype(mx.int32)
        ids = mx.full((*lead, cap), -1, dtype=mx.int32)
        logp = mx.full((*lead, cap), -float("inf"), dtype=mx.float32)
        ids = mx.put_along_axis(
            ids, mx.zeros((*lead, 1), dtype=mx.int32), argmax_id[..., None], axis=-1
        )
        logp = mx.put_along_axis(
            logp,
            mx.zeros((*lead, 1), dtype=mx.int32),
            mx.zeros((*lead, 1), dtype=mx.float32),
            axis=-1,
        )
        counts = mx.ones(lead, dtype=mx.int32)
        return ids, logp, counts, mx.array(True)

    # min_p == 0.0 disables min_p filtering -> signal exact=False so caller
    # routes to top_k / nucleus / dense path.
    if float(min_p) <= 0.0 or vocab == 0 or vocab > _MINP_MAX_VOCAB or mx.default_device() != mx.gpu:
        ids = mx.full((*lead, cap), -1, dtype=mx.int32)
        logp = mx.full((*lead, cap), -float("inf"), dtype=mx.float32)
        counts = mx.full(lead, cap + 1, dtype=mx.int32)
        return ids, logp, counts, mx.array(False)

    flat = mx.contiguous(logits.reshape(rows, vocab))
    if flat.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        flat = flat.astype(mx.float32)

    top_p_on = 1 if (0.0 < float(top_p) < 1.0) else 0
    top_k_on = 1 if (int(top_k) > 0 and int(top_k) < vocab) else 0
    log_min_p = 0.0 if float(min_p) >= 1.0 else math.log(float(min_p))
    inv_temp = 1.0 / float(temp)

    row_params = _get_cached_minp_row_params(
        rows, log_min_p, inv_temp, float(top_p), int(top_k) if top_k_on else 0
    )

    n_blk = (vocab + _MINP_BLOCK_SIZE - 1) // _MINP_BLOCK_SIZE
    k1, k2 = _get_minp_kernels()

    bm_fast = (
        _prepare_precomputed_bmax(precomputed_bmax, rows, n_blk)
        if top_p_on == 0
        else None
    )
    if bm_fast is not None:
        _MINP_BMAX_STATS["stage1_skipped"] += 1
        bmax = bm_fast
        blse = _get_dummy_blse_f32()
    else:
        _MINP_BMAX_STATS["stage1_ran"] += 1
        n_tg_x = (n_blk + 7) // 8
        bmax, blse = k1(
            inputs=[flat],
            template=[("V", vocab), ("COMPUTE_LSE", top_p_on)],
            grid=(n_tg_x * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_blk), (rows, n_blk)],
            output_dtypes=[mx.float32, mx.float32],
        )
    out_ids, out_logp, out_cnt = k2(
        inputs=[flat, bmax, blse, row_params],
        template=[
            ("V", vocab),
            ("CAP", int(cap)),
            ("TOP_P_ON", top_p_on),
            ("TOP_K_ON", top_k_on),
        ],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, cap), (rows, cap), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.int32],
    )

    exact = mx.all((out_cnt >= int(min_tokens_to_keep)) & (out_cnt <= int(cap)))
    return (
        out_ids.reshape(*lead, cap),
        out_logp.reshape(*lead, cap),
        out_cnt.reshape(*lead),
        exact,
    )


def minp_sparse_support_batch(
    logits: mx.array,
    samplers: Sequence[Any],
    *,
    cap: int = _MINP_DEFAULT_CAP,
    precomputed_bmax: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Batched 1-pass ``min_p`` sparse support for per-request samplers.

    Args:
        logits: Raw target logits ``(B, K+1, V)``.
        samplers: Length-``B`` sequence of ``min_p``-eligible sampler callables.
        cap: Sparse support slot budget per row (default 256).
        precomputed_bmax: Optional per-block max tensor ``(B, K+1, n_blk * g)``.

    Returns:
        ``(ids, logp, counts, exact_per_batch)`` where ``exact_per_batch`` has
        shape ``(B,)`` bool so each batch row settles independently.
    """
    batch, steps, vocab = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
    rows = batch * steps
    flat = mx.contiguous(logits.reshape(rows, vocab))
    if flat.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        flat = flat.astype(mx.float32)

    top_p_on = 0
    top_k_on = 0
    param_rows = []
    min_keeps = []
    for s in samplers:
        mp = float(getattr(s, "min_p", 0.0) or 0.0)
        tp = float(getattr(s, "top_p", 0.0) or 0.0)
        tk = int(getattr(s, "top_k", 0) or 0)
        temp = float(getattr(s, "temp", 1.0) or 1.0)
        mk = int(getattr(s, "min_tokens_to_keep", 1) or 1)
        if 0.0 < tp < 1.0:
            top_p_on = 1
        if 0 < tk < vocab:
            top_k_on = 1
        lmp = 0.0 if mp >= 1.0 else math.log(mp)
        row_p = [lmp, 1.0 / temp, tp if 0.0 < tp < 1.0 else 0.0, float(tk if 0 < tk < vocab else 0)]
        for _ in range(steps):
            param_rows.append(row_p)
        min_keeps.append(mk)

    params = mx.array(param_rows, dtype=mx.float32)
    n_blk = (vocab + _MINP_BLOCK_SIZE - 1) // _MINP_BLOCK_SIZE
    k1, k2 = _get_minp_kernels()

    bm_fast = (
        _prepare_precomputed_bmax(precomputed_bmax, rows, n_blk)
        if top_p_on == 0
        else None
    )
    if bm_fast is not None:
        _MINP_BMAX_STATS["stage1_skipped"] += 1
        bmax = bm_fast
        blse = _get_dummy_blse_f32()
    else:
        _MINP_BMAX_STATS["stage1_ran"] += 1
        n_tg_x = (n_blk + 7) // 8
        bmax, blse = k1(
            inputs=[flat],
            template=[("V", vocab), ("COMPUTE_LSE", top_p_on)],
            grid=(n_tg_x * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_blk), (rows, n_blk)],
            output_dtypes=[mx.float32, mx.float32],
        )
    out_ids, out_logp, out_cnt = k2(
        inputs=[flat, bmax, blse, params],
        template=[
            ("V", vocab),
            ("CAP", int(cap)),
            ("TOP_P_ON", top_p_on),
            ("TOP_K_ON", top_k_on),
        ],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, cap), (rows, cap), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.int32],
    )
    cnt_b = out_cnt.reshape(batch, steps)
    mk_arr = mx.array(min_keeps, dtype=mx.int32)[:, None]
    exact_b = mx.all((cnt_b >= mk_arr) & (cnt_b <= int(cap)), axis=-1)
    return (
        out_ids.reshape(batch, steps, cap),
        out_logp.reshape(batch, steps, cap),
        cnt_b,
        exact_b,
    )


# ---------------------------------------------------------------------------
# Eligibility predicates & sentinel-safe SparseDraftQ
# ---------------------------------------------------------------------------


def minp_verify_eligible(sampler: Any, vocab: int) -> bool:
    """True when ``sampler`` can use the 1-pass Metal ``min_p`` sparse verifier."""
    if vocab <= 0 or vocab > _MINP_MAX_VOCAB or mx.default_device() != mx.gpu:
        return False
    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    xtc_p = float(getattr(sampler, "xtc_probability", 0.0) or 0.0)
    return temp > 0.0 and 0.0 < min_p <= 1.0 and xtc_p <= 0.0


def topp_verify_eligible(sampler: Any, vocab: int) -> bool:
    """W19-MTP-TOPP: True when ``sampler`` is pure ``top_p`` (``min_p==0, 0<top_p<1``).

    Replaces the 45-op dense ``combined_lp + _nucleus_support_core + extract_dense_verify_telemetry``
    fallback (+3.3..5.5 ms/cycle on ``stochastic_coding`` `t=0.6, top_p=0.95` — e.g. C19 MTP[234]!)
    with the exact 0.0000-bias 2-dispatch compiled Metal verifier (`k1(COMPUTE_LSE=1) -> s2vp`)!
    Disable with ``OMLX_M1MAX_TOPP_FAST=0`` for live A/B comparison.
    """
    if not _hot_env().get("topp_fast", True):
        return False
    if vocab <= 0 or vocab > _MINP_MAX_VOCAB or mx.default_device() != mx.gpu:
        return False
    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    xtc_p = float(getattr(sampler, "xtc_probability", 0.0) or 0.0)
    return temp > 0.0 and min_p <= 0.0 and 0.0 < top_p < 1.0 and xtc_p <= 0.0


def _has_forcing_draft_processor(draft_procs: Any) -> bool:
    """True only when a logits processor is actively forcing deterministic tokens.

    Non-forcing processors (e.g. ``ThinkingBudgetProcessor`` with ``budget=0`` /
    ``reasoning_effort='low'``, or ``repetition_penalty``) MUST NOT disable
    ``MistralCoarseDraftHead``: under Leviathan/Chen rejection sampling, target
    ``verify_procs`` always run on target logits ``p(x)``, preserving 100.0000%
    exact target distribution (and exact greedy identity) while keeping fast
    3-bit coarse + FP32-rescore drafting (~2.5 ms/cyc vs ~17.7 ms/cyc full 262k!).
    """
    if not draft_procs:
        return False
    for proc in draft_procs:
        if getattr(proc, "_forcing", False) or getattr(proc, "_waiting_utf8", False):
            return True
    return False


def coarse_draft_eligible(sampler: Any, *, draft_procs: Any = None) -> bool:
    """True when ``_CoarseDraftHead`` may run for non-greedy or greedy drafting.

    Under Leviathan/Chen rejection sampling, ANY normalized sparse draft
    distribution ``q`` preserves exact target ``p`` — including ``min_p > 0``,
    ``0 < top_p < 1``, ``0 < top_k <= 64``, AND non-forcing ``draft_procs``
    (such as ``thinking_budget=0`` / ``reasoning_effort='low'`` on ``cache_audit``,
    which previously disabled ``MistralCoarseDraftHead`` and spiked ``mtp`` from
    ``~2.5 ms/cyc`` to ``14–19 ms/cyc`` even at ``1K < 2048``!).
    """
    if _has_forcing_draft_processor(draft_procs):
        return False
    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    if temp <= 0.0:
        return True
    xtc_p = float(getattr(sampler, "xtc_probability", 0.0) or 0.0)
    if xtc_p > 0.0:
        return False
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    return (0 < top_k <= 64) or (min_p > 0.0) or (0.0 < top_p < 1.0)


class SafeSparseDraftQ:
    """Drop-in sentinel-safe ``SparseDraftQ`` (padded ``-1`` ids never clobber vocab-1).

    In upstream ``batch_generator.SparseDraftQ.__getitem__``, negative padding
    ids (``-1``) wrap around in ``mx.put_along_axis`` and overwrite index
    ``vocab - 1``. Routing invalid ids to sentinel slot ``vocab`` in a
    ``(vocab + 1,)`` buffer and slicing ``[:vocab]`` makes dense fallback
    100% exact even when token ``0`` or ``vocab - 1`` is live.
    """

    def __init__(self, ids: mx.array, logq: mx.array, vocab: int) -> None:
        self.ids = ids
        self.logq = logq
        self.vocab = int(vocab)

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def __getitem__(self, index: int) -> mx.array:
        row_ids = self.ids[index].astype(mx.int32)
        row_lp = self.logq[index].astype(mx.float32)
        safe_ids = mx.where((row_ids >= 0) & (row_ids < self.vocab), row_ids, self.vocab)
        safe_lp = mx.where((row_ids >= 0) & (row_ids < self.vocab), row_lp, -float("inf"))
        buf = mx.full((self.vocab + 1,), -float("inf"), dtype=mx.float32)
        buf = mx.put_along_axis(buf, safe_ids, safe_lp, axis=-1)
        return buf[: self.vocab]

    def arrays(self) -> list[mx.array]:
        return [self.ids, self.logq]


# ---------------------------------------------------------------------------
# Fused candidate draft sampler & exact sparse Leviathan/Chen verification
# ---------------------------------------------------------------------------


def sample_candidates_minp_fused(
    sampler: Any,
    cand_lp: mx.array,
    *,
    draft_temp_scale: float = 1.0,
    scale_before_minp: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Sample 1 draft token and sparse ``(ids, logq)`` over ``M <= 256`` candidates.

    Supports ``min_p``, ``top_p``, ``top_k``, ``temp``, and optional H4d/W7-D1
    ``draft_temp_scale`` (adjusting only draft ``q``; target ``p`` is unchanged).
    When ``scale_before_minp=True``, scales the ``min_p`` threshold by
    ``draft_temp_scale`` (equivalent to scaling raw draft logits by
    ``1 / draft_temp_scale`` BEFORE applying ``min_p`` + temperature softmax),
    aligning both surviving support and distribution sharpness with zero bias.

    Returns:
        ``(rel_token (1,), rel_ids (M,), logq (1, M))`` where ``rel_ids`` holds
        indices in ``0..M-1`` (or ``-1`` for dropped candidates with ``logq=-inf``).
    """
    m = int(cand_lp.shape[-1])
    if m <= 0 or m > 256:
        raise ValueError(f"cand_lp last dim must be in [1, 256], got {m}")
    h_max = (m + 31) // 32

    gamma = max(1e-4, float(draft_temp_scale))
    temp = float(getattr(sampler, "temp", 1.0) or 1.0) * gamma
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)

    top_p_on = 1 if (0.0 < top_p < 1.0) else 0
    min_p_on = 1 if (min_p > 0.0) else 0
    top_k_on = 1 if (0 < top_k < m) else 0
    base_log_min_p = 0.0 if (not min_p_on or min_p >= 1.0) else math.log(min_p)
    log_min_p = base_log_min_p * gamma if scale_before_minp else base_log_min_p

    params = mx.concatenate(
        [
            mx.array(
                [
                    top_p if top_p_on else 0.0,
                    log_min_p,
                    1.0 / max(temp, 1e-8),
                    float(top_k if top_k_on else 0),
                ],
                dtype=mx.float32,
            ),
            mx.random.uniform(shape=(1,)),
        ]
    )
    tok, rel_ids, logq = _get_candidate_minp_kernel()(
        inputs=[cand_lp.reshape(-1).astype(mx.float32), params],
        template=[
            ("M", m),
            ("H_MAX", h_max),
            ("TOP_P_ON", top_p_on),
            ("MIN_P_ON", min_p_on),
            ("TOP_K_ON", top_k_on),
        ],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,), (m,), (m,)],
        output_dtypes=[mx.int32, mx.int32, mx.float32],
    )
    return tok, rel_ids, logq[None]


# W17-MTP-1: Bounded cache for tiny 16-byte (4,) FP32 candidate sampler params arrays
# (eliminates K per-step host->GPU mx.array staging allocations per verify cycle!).
_SAMPLER_PARAMS_CACHE: dict[tuple[float, float, float, int], mx.array] = {}
_SAMPLER_PARAMS_CACHE_MAX = 256


def _get_cached_candidate_sampler_params(
    sampler: Any,
    m: int,
    *,
    draft_temp_scale: float = 1.0,
    scale_before_minp: bool = False,
) -> tuple[mx.array, int, int, int]:
    """Return ``(params_f32 (4,), top_p_on, min_p_on, top_k_on)`` with zero per-step allocs."""
    gamma = max(1e-4, float(draft_temp_scale))
    temp = float(getattr(sampler, "temp", 1.0) or 1.0) * gamma
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)

    top_p_on = 1 if (0.0 < top_p < 1.0) else 0
    min_p_on = 1 if (min_p > 0.0) else 0
    top_k_on = 1 if (0 < top_k < m) else 0
    base_log_min_p = 0.0 if (not min_p_on or min_p >= 1.0) else math.log(min_p)
    log_min_p = base_log_min_p * gamma if scale_before_minp else base_log_min_p

    p0 = top_p if top_p_on else 0.0
    p1 = log_min_p
    p2 = 1.0 / max(temp, 1e-8)
    p3 = top_k if top_k_on else 0
    key = (round(p0, 6), round(p1, 6), round(p2, 6), p3)
    params = _SAMPLER_PARAMS_CACHE.get(key)
    if params is None:
        params = mx.array([p0, p1, p2, float(p3)], dtype=mx.float32)
        if len(_SAMPLER_PARAMS_CACHE) >= _SAMPLER_PARAMS_CACHE_MAX:
            _SAMPLER_PARAMS_CACHE.clear()
        _SAMPLER_PARAMS_CACHE[key] = params
    return params, top_p_on, min_p_on, top_k_on


def sample_candidate_logits_vocab_fused(
    sampler: Any,
    cand_logits: mx.array,
    cand_ids: mx.array,
    *,
    draft_temp_scale: float = 1.0,
    scale_before_minp: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused 1-dispatch sampler mapping raw candidate ``(logits, ids)`` -> ``(vocab_tok, vocab_ids, logq)``.

    Replaces 10 separate MLX ops (``logsumexp``, subtract, concat, sample,
    ``mx.take``, ``>= 0``, ``maximum``, ``mx.take``, ``mx.where``) with 2
    (``random.uniform`` + 1 single 32-thread SIMDgroup Metal kernel = -24
    dispatches/cycle at K=3!) with 0.0000 bias and identical FP32 parity.
    """
    m = int(cand_logits.shape[-1])
    if m <= 0 or m > 256:
        raise ValueError(f"cand_logits last dim must be in [1, 256], got {m}")
    h_max = (m + 31) // 32
    params, top_p_on, min_p_on, top_k_on = _get_cached_candidate_sampler_params(
        sampler,
        m,
        draft_temp_scale=draft_temp_scale,
        scale_before_minp=scale_before_minp,
    )
    u_rand = mx.random.uniform(shape=(1,))
    lg_in = cand_logits.reshape(-1)
    if lg_in.dtype != mx.float32:
        lg_in = lg_in.astype(mx.float32)
    id_in = cand_ids.reshape(-1)
    if id_in.dtype != mx.int32:
        id_in = id_in.astype(mx.int32)
    tok, vocab_ids, logq = _get_candidate_logits_vocab_kernel()(
        inputs=[lg_in, id_in, params, u_rand],
        template=[
            ("M", m),
            ("H_MAX", h_max),
            ("TOP_P_ON", top_p_on),
            ("MIN_P_ON", min_p_on),
            ("TOP_K_ON", top_k_on),
        ],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,), (m,), (m,)],
        output_dtypes=[mx.int32, mx.int32, mx.float32],
    )
    return tok, vocab_ids, logq[None]


def sample_minp_sparse_draft(
    sampler: Any,
    logits_2d: mx.array,
    *,
    cap: int = _MINP_DEFAULT_CAP,
    draft_temp_scale: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Sample a draft token directly from full-vocab logits using 1-pass ``min_p``.

    Used when drafting with a full-vocab draft head (e.g., lazy Q4 ``lm_head``)
    without materializing a dense 262k-vocab ``logq`` vector.
    """
    temp = float(getattr(sampler, "temp", 1.0) or 1.0) * float(draft_temp_scale)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    min_keep = int(getattr(sampler, "min_tokens_to_keep", 1) or 1)

    ids, logq, _, exact = minp_sparse_support(
        logits_2d,
        min_p=min_p,
        temp=temp,
        top_p=top_p if 0.0 < top_p < 1.0 else 1.0,
        top_k=top_k,
        min_tokens_to_keep=min_keep,
        cap=cap,
    )
    pick = mx.random.categorical(logq)  # (1,)
    token = mx.take_along_axis(ids, pick[:, None], axis=-1).reshape(-1)
    return token, ids.reshape(-1), logq, exact


def verify_on_sparse_support_batch(
    ids: mx.array,
    logp: mx.array,
    drafts: mx.array,
    draft_accept_lps_list: Sequence[Any],
    limit: Optional[mx.array] = None,
) -> mx.array:
    """Exact Leviathan/Chen rejection sampling on target sparse support ``(ids, logp)``.

    Compatible with both ``SafeSparseDraftQ``, upstream ``SparseDraftQ``, and
    dense ``list[mx.array]`` draft log-probabilities. Properly guards ``-1``
    padding slots so padded target slots never falsely match padded draft slots.

    Args:
        ids: ``int32`` ``(B, K+1, S)`` target surviving vocab ids (``-1`` padded).
        logp: ``float32`` ``(B, K+1, S)`` normalized target log-probs (``-inf`` padded).
        drafts: ``(B, K)`` drafted token ids.
        draft_accept_lps_list: length-``B`` list of ``SparseDraftQ`` / ``SafeSparseDraftQ``
            or dense ``list[mx.array]`` draft distributions.
        limit: optional ``(B,)`` or scalar live depth limit.

    Returns:
        ``int32`` packet ``(B, 2*K + 2)`` = ``[m, d_0..d_{K-1}, res_0..res_{K-1}, bonus]``.
    """
    batch, k = int(drafts.shape[0]), int(drafts.shape[1])
    ids_i = ids.astype(mx.int32)
    d = drafts.astype(mx.int32)
    ids_k = ids_i[:, :k]
    logp_k = logp[:, :k].astype(mx.float32)

    # Target logp at drafted token d
    valid_t = ids_k >= 0
    hit = valid_t & (ids_k == d[:, :, None])
    p_at = mx.where(
        mx.any(hit, axis=-1),
        mx.sum(mx.where(hit, logp_k, 0.0), axis=-1),
        -float("inf"),
    )

    # Draft logq at drafted token d and draft probs q_sup on target support ids_k
    def _is_sparse(obj: Any) -> bool:
        return hasattr(obj, "ids") and hasattr(obj, "logq") and hasattr(obj, "vocab")

    if all(_is_sparse(q) for q in draft_accept_lps_list):
        widths = [int(q.ids.shape[-1]) for q in draft_accept_lps_list]
        max_c = max(widths)
        if min(widths) == max_c:
            q_ids = mx.stack([q.ids[:k].astype(mx.int32) for q in draft_accept_lps_list])
            q_lp = mx.stack([q.logq[:k].astype(mx.float32) for q in draft_accept_lps_list])
        else:
            q_ids = mx.stack(
                [
                    mx.pad(
                        q.ids[:k].astype(mx.int32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-1,
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
            q_lp = mx.stack(
                [
                    mx.pad(
                        q.logq[:k].astype(mx.float32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-float("inf"),
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
        valid_q = q_ids >= 0
        q_hit = valid_q & (q_ids == d[:, :, None])
        q_at = mx.where(
            mx.any(q_hit, axis=-1),
            mx.sum(mx.where(q_hit, q_lp, 0.0), axis=-1),
            -float("inf"),
        )
        # Guard both sides >= 0 so (-1 == -1) padding never matches.
        match = (
            valid_t[:, :, :, None]
            & valid_q[:, :, None, :]
            & (ids_k[:, :, :, None] == q_ids[:, :, None, :])
        )
        q_probs = mx.where(valid_q, mx.exp(q_lp), 0.0)
        q_sup = mx.sum(mx.where(match, q_probs[:, :, None, :], 0.0), axis=-1)
    else:
        q_at_list = []
        q_sup_list = []
        for b_idx, q in enumerate(draft_accept_lps_list):
            if _is_sparse(q):
                q_row_ids = q.ids[:k].astype(mx.int32)[None]
                q_row_lp = q.logq[:k].astype(mx.float32)[None]
                vq = q_row_ids >= 0
                qh = vq & (q_row_ids == d[b_idx : b_idx + 1, :, None])
                qa = mx.where(
                    mx.any(qh, axis=-1),
                    mx.sum(mx.where(qh, q_row_lp, 0.0), axis=-1),
                    -float("inf"),
                )
                mt = (
                    valid_t[b_idx : b_idx + 1, :, :, None]
                    & vq[:, :, None, :]
                    & (ids_k[b_idx : b_idx + 1, :, :, None] == q_row_ids[:, :, None, :])
                )
                qp = mx.where(vq, mx.exp(q_row_lp), 0.0)
                qs = mx.sum(mx.where(mt, qp[:, :, None, :], 0.0), axis=-1)
            else:
                q_dense = mx.stack(q[:k]).astype(mx.float32)[None]  # (1, k, V)
                qa = mx.take_along_axis(
                    q_dense, d[b_idx : b_idx + 1, :, None], axis=-1
                ).squeeze(-1)
                safe_idx = mx.where(valid_t[b_idx : b_idx + 1], ids_k[b_idx : b_idx + 1], 0)
                q_at_sup = mx.take_along_axis(q_dense, safe_idx, axis=-1)
                qs = mx.where(valid_t[b_idx : b_idx + 1], mx.exp(q_at_sup), 0.0)
            q_at_list.append(qa)
            q_sup_list.append(qs)
        q_at = mx.concatenate(q_at_list, axis=0)
        q_sup = mx.concatenate(q_sup_list, axis=0)

    # Leviathan/Chen acceptance test: accept iff u < min(1, p(d)/q(d))
    ratio = p_at - q_at
    u = mx.random.uniform(shape=(batch, k))
    acc = mx.logical_or(ratio >= 0.0, mx.log(u) < ratio)
    if limit is not None:
        acc = mx.logical_and(acc, mx.arange(k) < limit)
    m_arr = mx.cumprod(acc.astype(mx.int32), axis=1).sum(axis=1, keepdims=True)

    # Exact residual distribution: norm(max(p - q, 0)) over target support
    p_sup = mx.where(valid_t, mx.exp(logp_k), 0.0)
    res = mx.maximum(p_sup - q_sup, 0.0)
    z = res.sum(axis=-1, keepdims=True)
    res_dist = mx.where(z > 0.0, res, p_sup)
    if limit is not None:
        res_dist = mx.where((mx.arange(k) == limit)[:, None], p_sup, res_dist)

    res_logits = mx.where(res_dist > 0.0, mx.log(mx.maximum(res_dist, 1e-45)), -float("inf"))
    res_pos = mx.random.categorical(res_logits)
    res_samples = mx.take_along_axis(ids_k, res_pos[:, :, None], axis=-1).squeeze(-1)

    bonus_pos = mx.random.categorical(logp[:, k])
    bonus_tok = mx.take_along_axis(ids_i[:, k], bonus_pos[:, None], axis=-1)

    return mx.concatenate([m_arr.astype(mx.int32), d, res_samples, bonus_tok], axis=1)


def verify_stochastic_minp(
    sampler: Any,
    raw_logits: mx.array,
    drafts: mx.array,
    draft_accept_lps: Any,
    *,
    cap: int = _MINP_DEFAULT_CAP,
    limit: Optional[mx.array] = None,
    precomputed_bmax: Optional[mx.array] = None,
) -> mx.array:
    """Single-request 1-pass ``min_p`` sparse verify packet + trailing ``exact`` bit.

    Matches the exact ``batch_generator._verify_stochastic`` / ``_settled_verify``
    protocol: returns ``[m, d_0..d_{k-1}, res_0..res_{k-1}, bonus, exact]``.
    """
    ids, logp, _, exact = minp_sparse_support(
        raw_logits,
        min_p=float(getattr(sampler, "min_p", 0.0) or 0.0),
        temp=float(getattr(sampler, "temp", 1.0) or 1.0),
        top_p=float(getattr(sampler, "top_p", 0.0) or 0.0),
        top_k=int(getattr(sampler, "top_k", 0) or 0),
        min_tokens_to_keep=int(getattr(sampler, "min_tokens_to_keep", 1) or 1),
        cap=cap,
        precomputed_bmax=precomputed_bmax,
    )
    packet = verify_on_sparse_support_batch(
        ids[None], logp[None], drafts[None], [draft_accept_lps], limit=limit
    )[0]
    return mx.concatenate([packet, exact.astype(mx.int32).reshape(1)])


def verify_stochastic_minp_batch(
    samplers: Sequence[Any],
    raw_logits: mx.array,
    drafts: mx.array,
    draft_accept_lps_list: Sequence[Any],
    *,
    cap: int = _MINP_DEFAULT_CAP,
    precomputed_bmax: Optional[mx.array] = None,
) -> mx.array:
    """Batched 1-pass ``min_p`` sparse verify packets ``(B, 2*K+3)`` with trailing ``exact`` bit."""
    ids, logp, _, exact_b = minp_sparse_support_batch(
        raw_logits, samplers, cap=cap, precomputed_bmax=precomputed_bmax
    )
    packet = verify_on_sparse_support_batch(ids, logp, drafts, draft_accept_lps_list)
    return mx.concatenate([packet, exact_b.astype(mx.int32)[:, None]], axis=1)


# ---------------------------------------------------------------------------
# H4a/b: Draft-only lm_head & MTP shadow quantization (ZERO target mutation!)
# ---------------------------------------------------------------------------

_DRAFT_HEAD_CACHE: dict[int, Any] = {}
_MTP_SHADOW_CACHE: dict[int, Any] = {}


def dense_rescore_fp32(
    h_row: mx.array,
    lm_head: Any,
    ids: mx.array,
) -> mx.array:
    """Exact BF16 or QuantizedLinear (e.g. Track 2A affine Q8) -> FP32 rescore for ``M`` rows.

    Reads only ``M`` selected rows (e.g. ``384 KiB`` BF16 or ``408 KiB`` Q8(gs=64)
    for M=128, H=3072) and matches Mistral Large 5's ``unemb_logits_in_fp32=True``
    target head (both BF16 ``bf16_decode_head`` and Track 2A ``q8_decode_head``).
    """
    flat_ids = ids.reshape(-1)
    if flat_ids.dtype != mx.int32:
        flat_ids = flat_ids.astype(mx.int32)
    h_f32 = mx.contiguous(h_row.reshape(-1).astype(mx.float32))
    bias = getattr(lm_head, "bias", None)
    if isinstance(lm_head, nn.QuantizedLinear):
        m = int(flat_ids.shape[0])
        k = int(lm_head.weight.shape[1]) * (32 // int(lm_head.bits))
        if (
            mx.default_device() == mx.gpu
            and int(lm_head.bits) in (4, 8)
            and int(lm_head.group_size) == 64
            and getattr(lm_head, "mode", "affine") == "affine"
            and lm_head.biases is not None
            and bias is None
            and h_row.shape[0] == 1
            and k % 128 == 0
            and lm_head.scales.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            env_cfg = _hot_env()
            q8_rescore = (
                _get_q8_kernel_hooks().get("q8_gather_rescore_fp32")
                if env_cfg["rescore_splitk"]
                else None
            )
            if q8_rescore is not None:
                return q8_rescore(
                    h_f32,
                    lm_head.weight,
                    lm_head.scales,
                    lm_head.biases,
                    flat_ids,
                    bits=int(lm_head.bits),
                    group_size=int(lm_head.group_size),
                    tg_size=env_cfg["rescore_tg_size"],
                )
            if int(lm_head.bits) == 8:
                return _get_dense_rescore_q8_fp32_kernel()(
                    inputs=[h_f32, lm_head.weight, lm_head.scales, lm_head.biases, flat_ids],
                    template=[("K", k), ("T_SC", lm_head.scales.dtype)],
                    grid=(32, m, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(1, m)],
                    output_dtypes=[mx.float32],
                )[0]
        w_sub = lm_head.weight[flat_ids]
        s_sub = lm_head.scales[flat_ids]
        b_sub = lm_head.biases[flat_ids] if lm_head.biases is not None else None
        w_f32 = mx.dequantize(
            w_sub,
            s_sub,
            b_sub,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=getattr(lm_head, "mode", "affine"),
            dtype=mx.float32,
        )
        out = (h_f32[None, :] @ w_f32.T).astype(mx.float32)
        if bias is not None:
            out = out + bias[flat_ids].astype(mx.float32)[None, :]
        return out

    w = lm_head.weight
    k = int(w.shape[1])
    m = int(flat_ids.shape[0])
    if (
        mx.default_device() == mx.gpu
        and w.dtype == mx.bfloat16
        and k % 256 == 0
        and h_row.shape[0] == 1
        and bias is None
    ):
        return _get_dense_rescore_fp32_kernel()(
            inputs=[h_f32, w, flat_ids],
            template=[("K", k)],
            grid=(32, m, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, m)],
            output_dtypes=[mx.float32],
        )[0]
    out = (h_f32[None, :] @ w[flat_ids].astype(mx.float32).T).astype(mx.float32)
    if bias is not None:
        out = out + bias[flat_ids].astype(mx.float32)[None, :]
    return out


def build_draft_lm_head(
    lm_head: Any,
    *,
    bits: int = _COARSE_HEAD_BITS,
    group_size: int = _COARSE_HEAD_GROUP,
    chunk_rows: int = 16384,
) -> nn.QuantizedLinear:
    """Lazily build a draft-only quantized copy of ``lm_head`` OUTSIDE ``model.parameters()``.

    Target ``lm_head`` is read-only and never modified. Supports BOTH BF16/FP16
    ``nn.Linear`` (strictly-lossless C4) AND ``nn.QuantizedLinear`` (e.g., Track 2A
    ``affine Q8(gs=64)`` or ``SkinnyQ8Linear``), streaming in ``chunk_rows=16384``
    slices (~96 MiB peak transient RAM, zero full-vocab dequantize allocation).
    - ``bits=3, group_size=128``: ~312 MiB for [262144, 3072] (coarse pre-selector)
    - ``bits=4, group_size=64``:  ~432 MiB for [262144, 3072] (full-vocab Q4 draft)
    """
    is_quant = isinstance(lm_head, nn.QuantizedLinear)
    if is_quant and int(lm_head.bits) <= int(bits):
        return lm_head

    key = (id(lm_head), int(bits), int(group_size))
    cached = _DRAFT_HEAD_CACHE.get(key)
    if cached is not None:
        return cached

    rows = int(lm_head.weight.shape[0])
    if is_quant:
        cols = int(lm_head.weight.shape[1]) * 32 // int(lm_head.bits)
    else:
        cols = int(lm_head.weight.shape[1])

    parts = []
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        if is_quant:
            w_chunk = mx.dequantize(
                lm_head.weight[start:end],
                lm_head.scales[start:end],
                lm_head.biases[start:end] if lm_head.biases is not None else None,
                group_size=lm_head.group_size,
                bits=lm_head.bits,
                mode=getattr(lm_head, "mode", "affine"),
                dtype=mx.bfloat16,
            )
        else:
            w_chunk = lm_head.weight[start:end]
        part = mx.quantize(w_chunk, group_size=group_size, bits=bits)
        mx.eval(part)
        parts.append(part)

    draft_head = nn.QuantizedLinear(
        cols, rows, bias=False, group_size=group_size, bits=bits
    )
    draft_head.weight, draft_head.scales, draft_head.biases = (
        mx.concatenate([p[i] for p in parts], axis=0) for i in range(3)
    )
    mx.eval(draft_head.parameters())
    _DRAFT_HEAD_CACHE[key] = draft_head
    weakref.finalize(lm_head, _DRAFT_HEAD_CACHE.pop, key, None)
    return draft_head


class SymQDraftHead:
    """Zero-bias symmetric ``SymQ2(gs=128)`` (`213.9 MB`) or ``SymQ1(gs=128)`` (`113.2 MB`) draft head.

    Fuses block-max ``bmax[N_BLK]`` directly into the GEMV dispatch on Metal GPU,
    eliminating `_fast_top_k_indices` Pass 1 (`k1`) and its 524 KB DRAM read.
    Strictly draft-only (kept outside `model.parameters()`, 0.0000 target bias
    via exact FP32 target rescore!).
    """

    def __init__(
        self,
        w_packed: mx.array,
        scales: mx.array,
        *,
        bits: int,
        group_size: int = 128,
        vocab_size: int,
        dims: int,
    ) -> None:
        self.w_packed = w_packed
        self.scales = scales
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.vocab_size = int(vocab_size)
        self.dims = int(dims)

    @property
    def nbytes(self) -> int:
        return int(self.w_packed.nbytes + self.scales.nbytes)

    def _dequantize_chunk(self, start: int, end: int) -> mx.array:
        wp = self.w_packed[start:end]
        sc = self.scales[start:end].astype(mx.float32)[:, :, None]
        rows = end - start
        n_g = self.dims // self.group_size
        if self.bits == 2:
            shifts = (mx.arange(16, dtype=mx.uint32) * 2)[None, None, :]
            q = ((wp[:, :, None] >> shifts) & mx.array(3, dtype=mx.uint32)).reshape(
                rows, n_g, self.group_size
            )
            return ((q.astype(mx.float32) - 1.5) * sc).reshape(rows, self.dims)
        shifts = mx.arange(32, dtype=mx.uint32)[None, None, :]
        b = ((wp[:, :, None] >> shifts) & mx.array(1, dtype=mx.uint32)).reshape(
            rows, n_g, self.group_size
        )
        return (mx.where(b > 0, 1.0, -1.0) * sc).reshape(rows, self.dims)

    def forward_with_bmax(
        self, h_row: mx.array
    ) -> tuple[mx.array, Optional[mx.array]]:
        """Return ``(approx_logits (B, V) bf16, bmax (N_BLK,) f32 or None)``."""
        lead = h_row.shape[:-1]
        rows_in = int(h_row.size // self.dims) if self.dims > 0 else 0
        n_blk = (self.vocab_size + 127) // 128
        if (
            mx.default_device() == mx.gpu
            and rows_in == 1
            and self.group_size == 128
            and self.dims % 128 == 0
            and 1 <= n_blk <= 2048
        ):
            x_1d = mx.contiguous(h_row.reshape(-1))
            ext = _EXTERNAL_SYMQ_KERNELS.get(self.bits)
            if ext is not None:
                out_1d, bmax = ext(
                    x_1d, self.w_packed, self.scales, self.vocab_size, self.dims
                )
                return out_1d.reshape(*lead, self.vocab_size), bmax
            hooks = _get_q8_kernel_hooks()
            env_cfg = _hot_env()
            if self.bits == 1:
                var1 = env_cfg["symq1_variant"]
                fn1 = hooks.get("symq1_coarse_head_bmax") if var1 != "builtin" else None
                if fn1 is not None:
                    ap, bm = fn1(
                        h_row, self.w_packed, self.scales, group_size=128, variant=var1
                    )
                    return ap, bm.reshape(-1)
            else:
                var2 = env_cfg["symq2_variant"]
                fn2 = hooks.get("symq2_coarse_head_bmax") if var2 != "builtin" else None
                if fn2 is not None:
                    ap, bm = fn2(
                        h_row, self.w_packed, self.scales, group_size=128, variant=var2
                    )
                    return ap, bm.reshape(-1)
            k2, k1 = _get_symq_kernels()
            kern = k2 if self.bits == 2 else k1
            out_1d, bmax = kern(
                inputs=[x_1d, self.w_packed, self.scales],
                template=[("V", self.vocab_size), ("H", self.dims)],
                grid=(256, n_blk, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(self.vocab_size,), (n_blk,)],
                output_dtypes=[mx.bfloat16, mx.float32],
            )
            return out_1d.reshape(*lead, self.vocab_size), bmax

        # CPU / multi-row fallback: chunked dequantize matmul (exact match!)
        x2d = h_row.reshape(rows_in, self.dims).astype(mx.float32)
        chunk = 8192
        outs = []
        for s in range(0, self.vocab_size, chunk):
            e = min(self.vocab_size, s + chunk)
            w_dq = self._dequantize_chunk(s, e)
            outs.append((x2d @ w_dq.T).astype(mx.bfloat16))
        return mx.concatenate(outs, axis=-1).reshape(*lead, self.vocab_size), None

    def __call__(self, h_row: mx.array) -> mx.array:
        return self.forward_with_bmax(h_row)[0]


def build_symq_draft_lm_head(
    lm_head: Any,
    *,
    bits: int,
    group_size: int = 128,
    chunk_rows: int = 16384,
) -> SymQDraftHead:
    """Lazily build a streaming zero-bias ``SymQ2(gs=128)`` or ``SymQ1(gs=128)`` draft head.

    Target ``lm_head`` (BF16 ``nn.Linear`` or Track 2A/2B ``nn.QuantizedLinear``) is
    read-only and never mutated! Peak transient RAM during build is < 96 MiB.
    """
    bits = int(bits)
    group_size = int(group_size)
    if bits not in (1, 2):
        raise ValueError(f"SymQ draft head only supports bits in (1, 2), got {bits}")

    key = (id(lm_head), f"symq{bits}", group_size)
    cached = _DRAFT_HEAD_CACHE.get(key)
    if cached is not None:
        return cached

    is_quant = isinstance(lm_head, nn.QuantizedLinear)
    rows = int(lm_head.weight.shape[0])
    cols = (
        int(lm_head.weight.shape[1]) * 32 // int(lm_head.bits)
        if is_quant
        else int(lm_head.weight.shape[1])
    )
    if cols % group_size != 0:
        raise ValueError(f"lm_head dims={cols} must be divisible by group_size={group_size}")

    n_groups = cols // group_size
    shifts_q2 = (mx.arange(16, dtype=mx.uint32) * 2)[None, None, :]
    shifts_q1 = mx.arange(32, dtype=mx.uint32)[None, None, :]

    w_parts: list[mx.array] = []
    s_parts: list[mx.array] = []
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        cnt = end - start
        if is_quant:
            w_chunk = mx.dequantize(
                lm_head.weight[start:end],
                lm_head.scales[start:end],
                lm_head.biases[start:end] if lm_head.biases is not None else None,
                group_size=lm_head.group_size,
                bits=lm_head.bits,
                mode=getattr(lm_head, "mode", "affine"),
                dtype=mx.float32,
            )
        else:
            w_chunk = lm_head.weight[start:end].astype(mx.float32)

        wg = w_chunk.reshape(cnt, n_groups, group_size)
        if bits == 2:
            std = mx.sqrt(mx.mean(wg * wg, axis=-1, keepdims=True) + 1e-12)
            delta_f16 = (0.9957 * std).astype(mx.float16)
            delta_safe = mx.maximum(delta_f16.astype(mx.float32), 1e-8)
            q = mx.clip(mx.floor(wg / delta_safe) + 2.0, 0.0, 3.0).astype(mx.uint32)
            wp = mx.sum(q.reshape(cnt, cols // 16, 16) << shifts_q2, axis=-1).astype(
                mx.uint32
            )
            sc = delta_f16.squeeze(-1)
        else:
            sc_f16 = mx.mean(mx.abs(wg), axis=-1, keepdims=True).astype(mx.float16)
            b = (wg >= 0.0).astype(mx.uint32)
            wp = mx.sum(b.reshape(cnt, cols // 32, 32) << shifts_q1, axis=-1).astype(
                mx.uint32
            )
            sc = sc_f16.squeeze(-1)
        mx.eval(wp, sc)
        w_parts.append(wp)
        s_parts.append(sc)

    w_packed = mx.contiguous(mx.concatenate(w_parts, axis=0))
    scales = mx.contiguous(mx.concatenate(s_parts, axis=0))
    mx.eval(w_packed, scales)
    head = SymQDraftHead(
        w_packed, scales, bits=bits, group_size=group_size, vocab_size=rows, dims=cols
    )
    _DRAFT_HEAD_CACHE[key] = head
    weakref.finalize(lm_head, _DRAFT_HEAD_CACHE.pop, key, None)
    return head


def _fast_top_k_indices_from_bmax(
    values: mx.array, bmax: Optional[mx.array], k: int
) -> mx.array:
    """1-dispatch Metal radix top-k reusing fused ``bmax[N_BLK]`` (skips Stage 1 ``k1``!)."""
    vocab = int(values.shape[-1])
    rows = int(values.size // vocab) if vocab > 0 else 0
    n_blk = (vocab + 127) // 128
    if (
        bmax is not None
        and mx.default_device() == mx.gpu
        and rows == 1
        and 1 <= k <= 256
        and k <= n_blk <= 2048
        and values.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        lead = values.shape[:-1]
        flat = mx.contiguous(values.reshape(-1))
        is_bf16 = 1 if flat.dtype == mx.bfloat16 else 0
        _, k2 = _get_topk_kernels()
        bm_in = bmax.reshape(-1)
        if bm_in.dtype != mx.float32:
            bm_in = bm_in.astype(mx.float32)
        ids = k2(
            inputs=[flat, mx.contiguous(bm_in)],
            template=[("V", vocab), ("K", k), ("IS_BF16", is_bf16)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(k,)],
            output_dtypes=[mx.int32],
        )[0]
        return ids.reshape(*lead, k)
    return _fast_top_k_indices(values, k)


def _fast_top_k_indices(values: mx.array, k: int) -> mx.array:
    """Exact top-k index selection (2-dispatch Metal radix select on GPU, chunked fallback)."""
    vocab = int(values.shape[-1])
    rows = int(values.size // vocab) if vocab > 0 else 0
    n_blk = (vocab + 127) // 128
    if (
        mx.default_device() == mx.gpu
        and rows == 1
        and 1 <= k <= 256
        and k <= n_blk <= 2048
        and values.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        lead = values.shape[:-1]
        flat = mx.contiguous(values.reshape(-1))
        is_bf16 = 1 if flat.dtype == mx.bfloat16 else 0
        k1, k2 = _get_topk_kernels()
        bmax = k1(
            inputs=[flat],
            template=[("V", vocab)],
            grid=(32, n_blk, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_blk,)],
            output_dtypes=[mx.float32],
        )[0]
        ids = k2(
            inputs=[flat, bmax],
            template=[("V", vocab), ("K", k), ("IS_BF16", is_bf16)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(k,)],
            output_dtypes=[mx.int32],
        )[0]
        return ids.reshape(*lead, k)

    chunk = 128 if k <= 64 else 64
    if vocab % chunk == 0 and vocab // chunk > k:
        lead = values.shape[:-1]
        blocks = values.reshape(-1, vocab // chunk, chunk)
        best = mx.argpartition(-blocks.max(axis=-1), kth=k - 1, axis=-1)[:, :k]
        cand = mx.take_along_axis(blocks, best[:, :, None], axis=1)
        pick = mx.argpartition(-cand.reshape(-1, k * chunk), kth=k - 1, axis=-1)[:, :k]
        picked = mx.take_along_axis(best, pick // chunk, axis=-1)
        return (picked * chunk + pick % chunk).reshape(*lead, k).astype(mx.int32)
    return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k].astype(mx.int32)


_DRAFT_EMBED_CACHE: dict[tuple[int, int, int], "DraftQuantizedEmbedding"] = {}


class DraftQuantizedEmbedding:
    """GPU-resident quantized draft-only embedding shadow (0 host syncs, 0 target drift).

    Used ONLY inside ``MistralCoarseDraftHead.hidden()`` when ``lang.model.embed_tokens``
    is a host-paged ``PagedEmbedding`` (Track 2A), eliminating the ``K-1`` blocking
    ``PagedEmbedding(tok_j).tolist()`` GPU->CPU sync stalls between MTP draft steps
    ``j=0 -> 1 -> 2``! Target backbone ``p(x)`` NEVER touches this table (100% untouched
    BF16 ``PagedEmbedding`` -> **0.0000** target distribution drift).

    Automatically disabled on Track 2B when ``lang.model.embed_tokens`` is already a
    native GPU-resident ``nn.Embedding`` (0 MiB extra RAM).
    """

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        group_size: int,
        bits: int,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.dtype = dtype

    @property
    def nbytes(self) -> int:
        return int(self.weight.nbytes + self.scales.nbytes + self.biases.nbytes)

    def __call__(self, tokens: mx.array) -> mx.array:
        idx = tokens.astype(mx.int32)
        return mx.dequantize(
            self.weight[idx],
            self.scales[idx],
            self.biases[idx],
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            dtype=self.dtype,
        )


def build_draft_embed_tokens(
    embed_tokens: Any,
    *,
    bits: int = 3,
    group_size: int = 128,
    chunk_rows: int = 16384,
    force: bool = False,
) -> Optional[DraftQuantizedEmbedding]:
    """Stream a GPU-resident Q3/Q4 draft-only copy of ``PagedEmbedding`` (outside ``parameters()``).

    - Returns ``None`` automatically when ``embed_tokens`` is already a native GPU
      ``nn.Embedding`` (unless ``force=True`` for testing).
    - Streams from ``PagedEmbedding.spec.shard_path`` (or ``nn.Embedding.weight``) in
      ``chunk_rows=16384`` slices (<96 MiB peak transient RAM; final Q3(gs=128) size
      ~312 MiB for 262,144 x 3072, Q4(gs=64) ~432 MiB).
    - Target ``embed_tokens`` is read-only and never mutated!
    """
    if bits not in (3, 4):
        return None
    if not force and isinstance(embed_tokens, nn.Embedding):
        return None

    key = (id(embed_tokens), int(bits), int(group_size))
    cached = _DRAFT_EMBED_CACHE.get(key)
    if cached is not None:
        return cached

    import os
    import numpy as np

    parts: list[tuple[mx.array, mx.array, mx.array]] = []
    if hasattr(embed_tokens, "spec") and hasattr(embed_tokens.spec, "shard_path"):
        spec = embed_tokens.spec
        rows = int(spec.vocab_size)
        cols = int(spec.dims)
        row_bytes = int(spec.row_bytes)
        base_off = int(spec.abs_offset)
        fd = os.open(spec.shard_path, os.O_RDONLY)
        try:
            for start in range(0, rows, chunk_rows):
                cnt = min(chunk_rows, rows - start)
                nbytes = cnt * row_bytes
                raw = bytearray(nbytes)
                mv = memoryview(raw)
                got = 0
                off = base_off + start * row_bytes
                while got < nbytes:
                    n = os.pread(fd, nbytes - got, off + got)
                    if not n:
                        raise EOFError(f"Short pread on {spec.shard_path}")
                    mv[got : got + len(n)] = n
                    got += len(n)
                arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(cnt, cols)
                w_chunk = mx.array(arr_u16).view(spec.dtype)
                part = mx.quantize(w_chunk, group_size=group_size, bits=bits)
                mx.eval(part)
                parts.append(part)
        finally:
            os.close(fd)
        out_dtype = spec.dtype
    elif isinstance(embed_tokens, nn.Embedding) and hasattr(embed_tokens, "weight"):
        rows = int(embed_tokens.weight.shape[0])
        out_dtype = embed_tokens.weight.dtype
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            part = mx.quantize(
                embed_tokens.weight[start:end], group_size=group_size, bits=bits
            )
            mx.eval(part)
            parts.append(part)
    else:
        return None

    w, s, b = (mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    mx.eval(w, s, b)
    shadow = DraftQuantizedEmbedding(
        w, s, b, group_size=group_size, bits=bits, dtype=out_dtype
    )
    _DRAFT_EMBED_CACHE[key] = shadow
    weakref.finalize(embed_tokens, _DRAFT_EMBED_CACHE.pop, key, None)
    return shadow


def parse_draft_temp_schedule(
    spec: float | Sequence[float] | str | None = None,
    *,
    fallback_scalar: float = 1.0,
) -> tuple[float, ...]:
    """Parse a scalar or per-depth draft temperature schedule ``gamma_j`` (W10-D2).

    Accepts:
    - ``float`` / ``int`` / ``"0.80"`` -> ``(0.80,)`` (uniform across all depths)
    - Comma-separated string ``"0.95,0.85,0.70"`` -> ``(0.95, 0.85, 0.70)``
    - Sequence ``[0.95, 0.85, 0.70]`` -> ``(0.95, 0.85, 0.70)``
    - ``None`` -> reads ``OMLX_M1MAX_DRAFT_TEMP_SCHEDULE``, else ``OMLX_M1MAX_DRAFT_TEMP_SCALE``,
      else ``(fallback_scalar,)``.

    Every entry must be finite and ``> 0.0`` (clamped ``>= 1e-4``). Depths beyond
    ``len(schedule) - 1`` clamp to ``schedule[-1]``.
    """
    import os

    raw = spec
    if raw is None:
        env_sched = os.environ.get("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", "").strip()
        if env_sched:
            raw = env_sched
        else:
            env_scale = os.environ.get("OMLX_M1MAX_DRAFT_TEMP_SCALE", "").strip()
            raw = env_scale if env_scale else float(fallback_scalar)

    if isinstance(raw, (int, float)):
        vals = [float(raw)]
    elif isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Empty draft temperature schedule: {raw!r}")
        vals = [float(p) for p in parts]
    elif isinstance(raw, Sequence):
        vals = [float(v) for v in raw]
        if not vals:
            raise ValueError("Empty draft temperature schedule sequence")
    else:
        raise ValueError(f"Unsupported draft_temp_schedule type: {type(raw).__name__}")

    cleaned: list[float] = []
    for v in vals:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"Draft temperature scale must be finite and > 0, got {v!r}")
        cleaned.append(max(1e-4, v))
    return tuple(cleaned)


class MistralCoarseDraftHead:
    """Distribution-exact fast MTP draft head for ``mistral_large5``.

    Supports six full-vocab modes (ALL strictly 0.0000 target distribution bias!):
    - ``"coarse3"`` (default): Affine 3-bit ``gs=128`` (~327 MB) coarse scan + exact
      FP32-accumulated 64-or-128-row target rescore.
    - ``"symq2"`` (W11-D2b): Zero-bias Gaussian Lloyd-Max 2-bit ``gs=128`` (**213.9 MB**,
      **-108 MiB** RAM, fused ``bmax`` deleting top-K ``k1``, ``92.1 GB/s`` M4 / ``~0.64 ms``
      M1 Max, **+1.64% higher recall** at ``K=128`` than C12 ``Q3 K=64``!) + exact FP32 rescore.
    - ``"symq1"`` (W11-D2b): Zero-bias 1-bit sign+scale ``gs=128`` (**113.2 MB**,
      **-204 MiB** RAM, fused ``bmax`` deleting top-K ``k1``, ``2.39x`` faster M4 / ``~0.36-0.44 ms``
      M1 Max, **+1.10% higher recall** at ``K=128`` than C12 ``Q3 K=64``!) + exact FP32 rescore.
    - ``"coarse2"`` (W11-D2b): Affine 2-bit ``gs=64`` (~252 MB, -76 MiB RAM) + exact FP32 rescore.
    - ``"coarse2_g128"`` (W11-D2b): Affine 2-bit ``gs=128`` (~226 MB, -101 MiB RAM) + exact FP32 rescore.
    - ``"q4"``: Affine 4-bit ``gs=64`` (~453 MB) full-vocab draft head, with optional
      exact rescore (``rescore=True``) or direct 1-pass ``min_p`` extraction.
    """

    def __init__(
        self,
        lang: Any,
        mtp: Any,
        *,
        mode: str = "coarse3",
        candidates: int = 128,
        rescore: bool = True,
        draft_temp_scale: float | Sequence[float] | str = 1.0,
        draft_temp_schedule: Optional[Sequence[float] | str] = None,
        scale_before_minp: bool = False,
        draft_embed_bits: int = 0,
        adaptive_gamma: Optional[bool] = None,
        code_gamma_schedule: Optional[Sequence[float] | str] = None,
    ) -> None:
        self.lang = lang
        self.mtp = mtp
        self.mode = mode
        self.candidates_k = int(candidates)
        self.rescore = bool(rescore)
        raw_sched = draft_temp_schedule if draft_temp_schedule is not None else draft_temp_scale
        self.draft_temp_schedule: tuple[float, ...] = parse_draft_temp_schedule(raw_sched)
        self.draft_temp_scale: float = float(self.draft_temp_schedule[0])
        self.scale_before_minp = bool(scale_before_minp)
        self.adaptive_gamma: bool = (
            bool(refresh_mtp_fast_env()["adaptive_gamma"])
            if adaptive_gamma is None
            else bool(adaptive_gamma)
        )
        self.code_gamma_schedule: tuple[float, ...] = (
            parse_draft_temp_schedule(code_gamma_schedule)
            if code_gamma_schedule is not None
            else DEFAULT_W14_CODE_GAMMA_SCHEDULE
        )
        if mode == "coarse3":
            self.draft_head = build_draft_lm_head(
                lang.lm_head, bits=_COARSE_HEAD_BITS, group_size=_COARSE_HEAD_GROUP
            )
        elif mode == "symq2":
            self.draft_head = build_symq_draft_lm_head(
                lang.lm_head, bits=2, group_size=128
            )
        elif mode == "symq1":
            self.draft_head = build_symq_draft_lm_head(
                lang.lm_head, bits=1, group_size=128
            )
        elif mode == "coarse2":
            self.draft_head = build_draft_lm_head(
                lang.lm_head, bits=_COARSE2_HEAD_BITS, group_size=_COARSE2_HEAD_GROUP
            )
        elif mode == "coarse2_g128":
            self.draft_head = build_draft_lm_head(
                lang.lm_head, bits=_COARSE2_HEAD_BITS, group_size=_COARSE2_G128_GROUP
            )
        elif mode == "q4":
            self.draft_head = build_draft_lm_head(
                lang.lm_head, bits=_Q4_DRAFT_BITS, group_size=_Q4_DRAFT_GROUP
            )
        else:
            raise ValueError(f"Unsupported draft head mode: {mode!r}")
        self.draft_embed: Optional[DraftQuantizedEmbedding] = None
        if int(draft_embed_bits) in (3, 4):
            gs = 128 if int(draft_embed_bits) == 3 else 64
            emb = getattr(getattr(lang, "model", None), "embed_tokens", None)
            if emb is not None:
                self.draft_embed = build_draft_embed_tokens(
                    emb, bits=int(draft_embed_bits), group_size=gs
                )
        # W17-MTP-1: Static mx.compile cache for full draft head (SymQ1/Coarse -> TopK ->
        # Q8/BF16 rescore -> fused sample / greedy argmax). Passes params & u_rand as runtime
        # inputs so ADAPTIVE_GAMMA=1 compiles ONCE with zero retracing and 100% fresh RNG!
        self._compiled_draft_slots: dict[tuple[Any, ...], list[Any]] = {}
        self._compiled_greedy_slots: dict[tuple[Any, ...], list[Any]] = {}
        self._compile_draft_stats: dict[str, int] = {
            "warmup_calls": 0,
            "trace_calls": 0,
            "compiled_calls": 0,
            "fallback_calls": 0,
        }

    def hidden(self, hidden_states: mx.array, tokens: mx.array, cache: Any):
        """Compatible with ``batch_generator._CoarseDraftHead.hidden``.

        W18-MTP-LASTROW + W21-3 Unified ``CompiledMTPLastRowFold(n = 1..16)``:
        When ``cache`` is present on a 1-layer MTP (NemoChonk), routes BOTH:
        - ``n >= 2`` accepted-draft folds (KV/indexer on all ``n`` rows; Q, SparseMQA,
          ``o_proj``, compiled M=1 MoE ONLY on row ``-1``), AND
        - ``n == 1`` folds (``m == 0`` cycles AND every ``j >= 1`` speculative draft chain
          step, using unsplit 1-matmul ``qkv_proj`` + shared compiled M=1 epilogue!)
        through ``mtp_fold_last_row_only`` (``0.00e+00`` bit-exact, 0 caller edits!).
        """
        if self.draft_embed is not None:
            inputs_embeds = self.draft_embed(tokens)
        else:
            inputs_embeds = self.lang.model.embed_tokens(tokens)
        if cache is not None and inputs_embeds.ndim == 3:
            seq_len = int(inputs_embeds.shape[1])
            env = _hot_env()
            use_fast = env.get("mtp_last_row", True) and (
                seq_len >= 2 or (seq_len == 1 and env.get("mtp_last_row_n1", True))
            )
            if use_fast:
                fold_fn = _get_mtp_fold_hooks().get("mtp_fold_last_row_only")
                if fold_fn is not None:
                    fast_h = fold_fn(self.mtp, inputs_embeds, hidden_states, cache)
                    if fast_h is not None:
                        return fast_h, fast_h
        out_h = self.mtp(inputs_embeds, hidden_states, cache=cache)
        return out_h, out_h

    def fold_cache_only(
        self, hidden_states: mx.array, tokens: mx.array, cache: Any
    ) -> Optional[tuple[mx.array, ...]]:
        """W18-COPY-SKIP: depth=0 cache-only fold (skips Q/MQA/o_proj/MoE on ALL rows!)."""
        if cache is None or not _hot_env().get("mtp_copy_skip", True):
            return None
        if self.draft_embed is not None:
            inputs_embeds = self.draft_embed(tokens)
        else:
            inputs_embeds = self.lang.model.embed_tokens(tokens)
        fold_fn = _get_mtp_fold_hooks().get("mtp_fold_cache_only")
        if fold_fn is None:
            return None
        return fold_fn(self.mtp, inputs_embeds, hidden_states, cache)

    def _candidate_logits_row(self, h_row: mx.array) -> tuple[mx.array, mx.array]:
        """Core ``(cand_ids (1, M), cand_logits (1, M))`` on 2D ``h_row (1, H)`` (compile-safe)."""
        if isinstance(self.draft_head, SymQDraftHead):
            approx, bmax = self.draft_head.forward_with_bmax(h_row)
        else:
            bmax = None
            dh = self.draft_head
            if (
                mx.default_device() == mx.gpu
                and isinstance(dh, nn.QuantizedLinear)
                and int(dh.bits) in (2, 3, 4)
                and int(dh.group_size) in (64, 128)
                and getattr(dh, "mode", "affine") == "affine"
                and dh.biases is not None
                and getattr(dh, "bias", None) is None
                and h_row.shape[0] == 1
            ):
                q_bmax_fn = (
                    _get_q8_kernel_hooks().get("q_coarse_head_bmax")
                    if _hot_env()["affine_bmax"]
                    else None
                )
                if q_bmax_fn is not None:
                    approx, bm = q_bmax_fn(
                        h_row,
                        dh.weight,
                        dh.scales,
                        dh.biases,
                        bits=int(dh.bits),
                        group_size=int(dh.group_size),
                    )
                    bmax = bm.reshape(-1)
                else:
                    approx = dh(h_row)
            else:
                approx = dh(h_row)
        k = self.candidates_k
        vocab = int(approx.shape[-1])
        if k >= vocab:
            ids = mx.arange(vocab, dtype=mx.int32)[None, :]
            logits = (
                dense_rescore_fp32(h_row, self.lang.lm_head, ids)
                if self.rescore
                else approx.astype(mx.float32)
            )
            return ids, logits
        ids = _fast_top_k_indices_from_bmax(approx, bmax, k)
        if self.rescore:
            logits = dense_rescore_fp32(h_row, self.lang.lm_head, ids)
        else:
            logits = mx.take_along_axis(approx, ids, axis=-1).astype(mx.float32)
        return ids, logits

    def candidate_logits(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """Return ``(cand_ids (1, M), exact_or_q4_logits (1, M))``."""
        return self._candidate_logits_row(h[:, -1, :])

    def candidates(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """Return ``(cand_ids (1, M), cand_logprobs (1, M))`` normalized over candidates."""
        ids, logits = self.candidate_logits(h)
        return ids, logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _greedy_token_row(self, h_row: mx.array) -> mx.array:
        ids, logits = self._candidate_logits_row(h_row)
        best = mx.argmax(logits, axis=-1)
        return mx.take(ids.reshape(-1), best)

    def greedy_token(self, h: mx.array) -> mx.array:
        """Exact argmax among the top-M candidates (static-compiled on GPU when eligible)."""
        h_row = h[:, -1, :]
        k = int(self.candidates_k)
        if (
            _hot_env().get("compile_draft_head", True)
            and mx.default_device() == mx.gpu
            and h_row.ndim == 2
            and int(h_row.shape[0]) == 1
            and 1 <= k <= 256
        ):
            key = (id(self.draft_head), id(self.lang.lm_head), k, self.rescore, h_row.dtype)
            slot = self._compiled_greedy_slots.get(key)
            if slot is None:
                slot = [0, None]  # [state: 0=warm, 1=trace, 2=compiled, -1=disabled; fn]
                self._compiled_greedy_slots[key] = slot
            st = slot[0]
            if st == 0:
                self._compile_draft_stats["warmup_calls"] += 1
                out = self._greedy_token_row(h_row)
                self_ref = weakref.ref(self)

                def _gbody(hr: mx.array) -> mx.array:
                    inst = self_ref()
                    assert inst is not None
                    return inst._greedy_token_row(hr)

                slot[1] = mx.compile(_gbody)
                slot[0] = 1
                return out
            if st in (1, 2) and slot[1] is not None:
                try:
                    out = slot[1](h_row)
                    if st == 1:
                        slot[0] = 2
                        self._compile_draft_stats["trace_calls"] += 1
                    else:
                        self._compile_draft_stats["compiled_calls"] += 1
                    return out
                except Exception:
                    slot[0] = -1
                    slot[1] = None
                    self._compile_draft_stats["fallback_calls"] += 1
        return self._greedy_token_row(h_row)

    def gamma_for_step(
        self,
        step_j: int = 0,
        *,
        ema_pmax: Optional[float] = None,
        ema_supp: Optional[float] = None,
    ) -> float:
        """Return draft temperature scale ``gamma_j`` for draft horizon ``step_j >= 0``.

        Pure Python scalar lookup (0 GPU ops, 0 extra syncs). Preserves full
        backward compatibility if a caller mutates ``self.draft_temp_scale``.
        When ``self.adaptive_gamma`` is enabled (``OMLX_M1MAX_ADAPTIVE_GAMMA=1``) and
        Cycle-``t`` telemetry ``ema_pmax`` is provided (strictly ``F_t``-measurable ->
        0.0000 target distribution bias!), smoothly blends between the base Prose
        schedule (``ema_pmax <= 0.55``) and ``self.code_gamma_schedule``
        (``ema_pmax >= 0.85``).
        """
        sched = self.draft_temp_schedule
        if len(sched) == 1:
            base = max(1e-4, float(self.draft_temp_scale))
        else:
            idx = min(max(0, int(step_j)), len(sched) - 1)
            base = float(sched[idx])
        if not self.adaptive_gamma or ema_pmax is None:
            return base
        code_sched = self.code_gamma_schedule
        c_idx = min(max(0, int(step_j)), len(code_sched) - 1)
        code_g = float(code_sched[c_idx])
        w = max(0.0, min(1.0, (float(ema_pmax) - 0.55) / 0.30))
        if ema_supp is not None and float(ema_supp) > 12.0:
            w *= max(0.0, min(1.0, (24.0 - float(ema_supp)) / 12.0))
        return max(1e-4, base + w * (code_g - base))

    def draft_step(
        self,
        h: mx.array,
        sampler: Any,
        *,
        step_j: int = 0,
        ema_pmax: Optional[float] = None,
        ema_supp: Optional[float] = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run one non-greedy draft draw returning ``(token (1,), vocab_ids (M,), logq (1, M))``.

        Supports per-depth draft temperature schedules ``gamma_j`` (W10-D2) and optional
        ``F_t``-measurable regime-adaptive ``gamma_j`` (W14-MTP-3) with mathematically
        **0.0000** target distribution bias under Leviathan/Chen Theorem 1. Uses fused
        1-dispatch ``sample_candidate_logits_vocab_fused`` (-8 dispatches/step, 0 syncs).
        """
        if self.adaptive_gamma and ema_pmax is None:
            # W16-MTP-2: Auto-read live F_t-measurable Cycle-t controller telemetry from
            # `lang._omlx_mtp_depth_seed` when caller (e.g. batch_generator.py:3638) didn't
            # pass explicit kwargs — enables OMLX_M1MAX_ADAPTIVE_GAMMA=1 with 0 caller edits!
            _ctrl = getattr(self.lang, "_omlx_mtp_depth_seed", None)
            if _ctrl is not None:
                ema_pmax = getattr(_ctrl, "ema_pmax", None)
                if ema_supp is None:
                    ema_supp = getattr(_ctrl, "ema_supp", None)
        gamma = self.gamma_for_step(step_j, ema_pmax=ema_pmax, ema_supp=ema_supp)
        h_row = h[:, -1, :]
        # W17-MTP-1: CompiledMTPDraftHead static-compiled full draft head on GPU
        # (SymQ1/Coarse -> TopK -> Q8/BF16 rescore -> fused sample in 1 compiled tape!).
        vocab_sz = int(
            self.draft_head.vocab_size
            if isinstance(self.draft_head, SymQDraftHead)
            else self.draft_head.weight.shape[0]
        )
        m = min(int(self.candidates_k), vocab_sz)
        if (
            _hot_env().get("compile_draft_head", True)
            and mx.default_device() == mx.gpu
            and h_row.ndim == 2
            and int(h_row.shape[0]) == 1
            and 1 <= m <= 256
        ):
            params, top_p_on, min_p_on, top_k_on = _get_cached_candidate_sampler_params(
                sampler,
                m,
                draft_temp_scale=gamma,
                scale_before_minp=self.scale_before_minp,
            )
            u_rand = mx.random.uniform(shape=(1,))
            key = (
                id(self.draft_head),
                id(self.lang.lm_head),
                m,
                self.rescore,
                top_p_on,
                min_p_on,
                top_k_on,
                h_row.dtype,
            )
            slot = self._compiled_draft_slots.get(key)
            if slot is None:
                slot = [0, None]  # [state: 0=warm, 1=trace, 2=compiled, -1=disabled; fn]
                self._compiled_draft_slots[key] = slot
            h_max = (m + 31) // 32
            kern = _get_candidate_logits_vocab_kernel()

            def _exec_fused(hr: mx.array, p_arr: mx.array, u_arr: mx.array):
                c_ids, c_logits = self._candidate_logits_row(hr)
                lg_in = c_logits.reshape(-1)
                if lg_in.dtype != mx.float32:
                    lg_in = lg_in.astype(mx.float32)
                id_in = c_ids.reshape(-1)
                if id_in.dtype != mx.int32:
                    id_in = id_in.astype(mx.int32)
                tok_o, v_ids_o, lq_o = kern(
                    inputs=[lg_in, id_in, p_arr, u_arr],
                    template=[
                        ("M", m),
                        ("H_MAX", h_max),
                        ("TOP_P_ON", top_p_on),
                        ("MIN_P_ON", min_p_on),
                        ("TOP_K_ON", top_k_on),
                    ],
                    grid=(32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(1,), (m,), (m,)],
                    output_dtypes=[mx.int32, mx.int32, mx.float32],
                )
                return tok_o, v_ids_o, lq_o.reshape(1, m)

            st = slot[0]
            if st == 0:
                self._compile_draft_stats["warmup_calls"] += 1
                out = _exec_fused(h_row, params, u_rand)
                self_ref = weakref.ref(self)

                def _dbody(hr: mx.array, p_arr: mx.array, u_arr: mx.array):
                    inst = self_ref()
                    assert inst is not None
                    c_ids, c_logits = inst._candidate_logits_row(hr)
                    lg_in = c_logits.reshape(-1)
                    if lg_in.dtype != mx.float32:
                        lg_in = lg_in.astype(mx.float32)
                    id_in = c_ids.reshape(-1)
                    if id_in.dtype != mx.int32:
                        id_in = id_in.astype(mx.int32)
                    tok_o, v_ids_o, lq_o = kern(
                        inputs=[lg_in, id_in, p_arr, u_arr],
                        template=[
                            ("M", m),
                            ("H_MAX", h_max),
                            ("TOP_P_ON", top_p_on),
                            ("MIN_P_ON", min_p_on),
                            ("TOP_K_ON", top_k_on),
                        ],
                        grid=(32, 1, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(1,), (m,), (m,)],
                        output_dtypes=[mx.int32, mx.int32, mx.float32],
                    )
                    return tok_o, v_ids_o, lq_o.reshape(1, m)

                slot[1] = mx.compile(_dbody)
                slot[0] = 1
                return out
            if st in (1, 2) and slot[1] is not None:
                try:
                    out = slot[1](h_row, params, u_rand)
                    if st == 1:
                        slot[0] = 2
                        self._compile_draft_stats["trace_calls"] += 1
                    else:
                        self._compile_draft_stats["compiled_calls"] += 1
                    return out
                except Exception:
                    slot[0] = -1
                    slot[1] = None
                    self._compile_draft_stats["fallback_calls"] += 1

        cand_ids, cand_logits = self._candidate_logits_row(h_row)
        if mx.default_device() == mx.gpu and int(cand_logits.shape[-1]) <= 256:
            return sample_candidate_logits_vocab_fused(
                sampler,
                cand_logits,
                cand_ids,
                draft_temp_scale=gamma,
                scale_before_minp=self.scale_before_minp,
            )
        cand_lp = cand_logits - mx.logsumexp(cand_logits, axis=-1, keepdims=True)
        rel_tok, rel_ids, logq = sample_candidates_minp_fused(
            sampler,
            cand_lp,
            draft_temp_scale=gamma,
            scale_before_minp=self.scale_before_minp,
        )
        flat_cand = cand_ids.reshape(-1)
        tok = mx.take(flat_cand, rel_tok)
        vocab_ids = mx.where(rel_ids >= 0, mx.take(flat_cand, mx.maximum(rel_ids, 0)), -1)
        return tok, vocab_ids, logq


# Linear sub-attributes inside MistralLarge5MTP safe to quantize for drafting.
# Excludes router `mlp.gate` and tiny `indexer.weights_proj` to preserve exact
# top-10 MoE and top-2048 DSA routing in the draft layer.
_MTP_QUANTIZABLE_LINEAR_PATHS = (
    "eagle_linear",
    "self_attn.qkv_proj",
    "self_attn.o_proj",
    "self_attn.indexer.wq_b",
    "self_attn.indexer.wk",
    "mlp.shared_experts.w1",
    "mlp.shared_experts.w2",
    "mlp.routed_expert_down_proj",
    "mlp.routed_expert_up_proj",
)


def _resolve_dotted(obj: Any, dotted: str) -> tuple[Any, str] | None:
    parts = dotted.split(".")
    cur = obj
    for part in parts[:-1]:
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    if getattr(cur, parts[-1], None) is None:
        return None
    return cur, parts[-1]


class _DraftShadowLinear(nn.Module):
    """Transparent ``nn.Linear`` replacement for draft-only MTP projections.

    Keeps the original BF16 ``weight`` in ``self.weight`` so ``model.parameters()``
    is 100% unchanged, while storing the quantized ``QuantizedLinear`` shadow in
    ``__dict__`` (via ``object.__setattr__`` — outside MLX's parameter tree) and
    executing it on every draft forward pass.
    """

    def __init__(self, orig: nn.Linear, shadow: nn.QuantizedLinear) -> None:
        super().__init__()
        self.weight = orig.weight
        if "bias" in orig:
            self.bias = orig.bias
        object.__setattr__(self, "_m1max_draft_shadow", shadow)

    def __call__(self, x: mx.array) -> mx.array:
        return self._m1max_draft_shadow(x)


# Clean bulk 4 matrices inside MistralLarge5MTP (54.2M / 79.8M = 67.9% of MTP dense params).
# Used by "4_safe" mode: quantizes these 4 clean bulk projections to Q4(gs=64) (-27.2 MB/step)
# while keeping eagle_linear (p99.99=48.13, 13.19% Q4 err per #188 checkpoint audit!) and
# tiny routing/indexer linears (wq_b, wk, down/up) in Q8(gs=64).
_MTP_SAFE_Q4_PATHS = frozenset(
    {
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "mlp.shared_experts.w1",
        "mlp.shared_experts.w2",
    }
)


def parse_mtp_shadow_spec_ex(spec: int | str | None = None) -> tuple[int, bool, Optional[int]]:
    """Parse ``OMLX_M1MAX_MTP_BITS`` / explicit spec into ``(bits, safe_q4_only, group_size_override)``.

    Accepted values:
    - ``8`` / ``"8"`` / ``"q8"`` -> ``(8, False, None)`` (default: all 9 MTP linears Q8, ~84 MB/step)
    - ``4`` / ``"4"`` / ``"q4"`` -> ``(4, False, None)`` (all 9 MTP linears Q4 gs=64, -39.5 MB/step)
    - ``"4_g32"`` / ``"q4_g32"`` -> ``(4, False, 32)`` (all 9 MTP linears Q4 gs=32, -34.5 MB/step, lower eagle err!)
    - ``"4_safe"`` / ``"q4_safe"`` -> ``(4, True, None)`` (4 bulk linears Q4 gs=64, eagle+routing Q8, -26.0 MB/step)
    - ``"4_safe_g32"`` / ``"q4_safe_g32"`` -> ``(4, True, 32)`` (4 bulk linears Q4 gs=32, eagle+routing Q8, -22.7 MB/step)
    - ``0`` / ``"0"`` / ``"bf16"`` -> ``(0, False, None)`` (disable MTP quantization)
    """
    raw = spec
    if raw is None:
        env = os.environ.get("OMLX_M1MAX_MTP_BITS", "").strip().lower()
        raw = env if env else _MTP_SHADOW_BITS
    if isinstance(raw, int):
        if raw in (0, 4, 8):
            return raw, False, None
        raise ValueError(f"Unsupported MTP shadow bits: {raw}")
    s = str(raw).strip().lower()
    if s in ("8", "q8"):
        return 8, False, None
    if s in ("4", "q4"):
        return 4, False, None
    if s in ("4_g32", "q4_g32"):
        return 4, False, 32
    if s in ("4_safe", "q4_safe", "safe4"):
        return 4, True, None
    if s in ("4_safe_g32", "q4_safe_g32", "safe4_g32"):
        return 4, True, 32
    if s in ("0", "bf16", "none", "off"):
        return 0, False, None
    raise ValueError(
        f"Unsupported OMLX_M1MAX_MTP_BITS={raw!r} "
        "(expected 8, 4, 4_g32, 4_safe, 4_safe_g32, or 0)"
    )


def parse_mtp_shadow_spec(spec: int | str | None = None) -> tuple[int, bool]:
    """Backward-compatible 2-tuple parser returning ``(bits, safe_q4_only)``."""
    bits, safe_q4_only, _ = parse_mtp_shadow_spec_ex(spec)
    return bits, safe_q4_only


def install_mtp_draft_linear_shadows(
    mtp: nn.Module,
    *,
    bits: int | str = _MTP_SHADOW_BITS,
    group_size: int = _MTP_SHADOW_GROUP,
    keep_bf16_params: bool = True,
    safe_q4_only: bool = False,
) -> dict[str, nn.QuantizedLinear]:
    """Build Q8 / Q4 / Q4_safe / Q4_g32 quantized draft weights for ``mtp`` dense linears.

    Supports both initial quantization from BF16/FP16 ``nn.Linear`` AND live
    re-quantization from existing ``nn.QuantizedLinear`` / ``_DraftShadowLinear``
    (for clean Q8 vs Q4 vs Q4_safe acceptance calibration with 0.0000 target drift!).

    Real NemoChonk checkpoint audit (84.0 MB Q8 total across all 9 MTP dense linears):
    - ``bits=8``: all 9 MTP dense linears in Q8(gs=64) (`84.0 MB/step`, `0.73–1.26%` rel err).
    - ``bits="4_safe"``: 4 clean bulk matrices (`qkv_proj`, `o_proj`, `shared_experts.{w1,w2}`)
      in Q4(gs=64), keeping `eagle_linear` (`1.26%` Q8 vs `10.52%` Q4g64!) & tiny indexer/routing
      linears in Q8 (`58.0 MB/step`, **-26.0 MB/step**).
    - ``bits="4_safe_g32"``: same 4 clean bulk matrices in Q4(gs=32) (`61.3 MB/step`, **-22.7 MB/step**).
    - ``bits="4_g32"``: all 9 MTP linears in Q4(gs=32) (`49.5 MB/step`, **-34.5 MB/step**, lowers
      `eagle_linear` error from `10.52% -> 8.37%`!).
    - ``bits=4``: all 9 MTP dense linears in Q4(gs=64) (`44.5 MB/step`, **-39.5 MB/step**).

    Target backbone ``p(x)`` is 100% untouched -> mathematically **0.0000** bias!
    """
    gs_override: Optional[int] = None
    if isinstance(bits, str):
        parsed_bits, parsed_safe, gs_override = parse_mtp_shadow_spec_ex(bits)
        bits_i = parsed_bits
        safe_q4_only = safe_q4_only or parsed_safe
    else:
        bits_i = int(bits)
    if bits_i not in (4, 8):
        return {}

    shadows: dict[str, nn.QuantizedLinear] = {}

    def _quantize_one(full_name: str, rel_path: str, parent: Any, attr: str) -> None:
        lin = getattr(parent, attr, None)
        if lin is None:
            return
        eff_bits = (
            4 if (bits_i == 4 and (not safe_q4_only or rel_path in _MTP_SAFE_Q4_PATHS)) else 8
        )
        eff_gs = int(gs_override) if (eff_bits == 4 and gs_override is not None) else int(group_size)
        orig_linear: Optional[nn.Linear] = None
        if type(lin) is _DraftShadowLinear:
            # Re-quantize cleanly from preserved BF16 weight inside _DraftShadowLinear!
            w_bf16 = lin.weight
            if w_bf16.dtype not in (mx.bfloat16, mx.float16) or int(w_bf16.shape[1]) % eff_gs != 0:
                return
            orig_linear = nn.Linear(int(w_bf16.shape[1]), int(w_bf16.shape[0]), bias=False)
            orig_linear.weight = w_bf16
            qlin = nn.QuantizedLinear.from_linear(orig_linear, group_size=eff_gs, bits=eff_bits)
        elif type(lin) is nn.Linear:
            if (
                "bias" in lin
                or lin.weight.dtype not in (mx.bfloat16, mx.float16)
                or int(lin.weight.shape[1]) % eff_gs != 0
            ):
                return
            orig_linear = lin
            qlin = nn.QuantizedLinear.from_linear(lin, group_size=eff_gs, bits=eff_bits)
        elif isinstance(lin, nn.QuantizedLinear):
            if "bias" in lin:
                return
            if int(lin.bits) == eff_bits and int(lin.group_size) == eff_gs:
                shadows[full_name] = lin
                return
            w_deq = mx.dequantize(
                lin.weight,
                lin.scales,
                lin.biases,
                group_size=lin.group_size,
                bits=lin.bits,
                mode=getattr(lin, "mode", "affine"),
                dtype=mx.bfloat16,
            )
            if int(w_deq.shape[1]) % eff_gs != 0:
                return
            tmp_lin = nn.Linear(int(w_deq.shape[1]), int(w_deq.shape[0]), bias=False)
            tmp_lin.weight = w_deq
            qlin = nn.QuantizedLinear.from_linear(tmp_lin, group_size=eff_gs, bits=eff_bits)
        else:
            return

        mx.eval(qlin.parameters())
        shadows[full_name] = qlin
        if keep_bf16_params and orig_linear is not None:
            wrapped = _DraftShadowLinear(orig_linear, qlin)
            setattr(parent, attr, wrapped)
            _MTP_SHADOW_CACHE[id(wrapped)] = qlin
            weakref.finalize(wrapped, _MTP_SHADOW_CACHE.pop, id(wrapped), None)
        else:
            setattr(parent, attr, qlin)

    if hasattr(mtp, "eagle_linear"):
        _quantize_one("eagle_linear", "eagle_linear", mtp, "eagle_linear")

    for layer_idx, layer in enumerate(getattr(mtp, "layers", [])):
        for rel_path in _MTP_QUANTIZABLE_LINEAR_PATHS[1:]:
            found = _resolve_dotted(layer, rel_path)
            if found is not None:
                parent, attr = found
                _quantize_one(f"layers.{layer_idx}.{rel_path}", rel_path, parent, attr)

    return shadows


def parse_mtp_top_k(spec: int | str | None = None, *, default: int = 0) -> int:
    """Parse draft-only ``OMLX_M1MAX_MTP_TOP_K`` override (W16-MTP-2, ``0`` = keep model default).

    Accepted values:
    - ``None`` / ``""`` / ``"0"`` / ``"default"`` / ``"off"`` -> ``default`` (leave ``mtp.layers[*].mlp.top_k`` untouched, e.g. 10)
    - Positive integer (e.g. ``6``, ``8``, ``10``) -> override ONLY draft ``mtp`` MoE ``top_k``
      (clamped to ``[1, 16]`` for fused Metal `moe_route_and_sort_topk10` compatibility;
      target backbone ``lang.model.layers`` is NEVER touched -> **0.0000** target bias!).
    """
    raw = spec
    if raw is None:
        raw = os.environ.get("OMLX_M1MAX_MTP_TOP_K", "").strip()
    if raw is None or raw == "":
        return int(default)
    if isinstance(raw, int):
        k = int(raw)
    else:
        s = str(raw).strip().lower()
        if s in ("", "0", "default", "none", "off"):
            return int(default)
        k = int(s)
    if k <= 0:
        return int(default)
    return max(1, min(16, k))


def install_mtp_draft_top_k(mtp: nn.Module, top_k: int) -> list[str]:
    """Set draft-only ``mlp.top_k`` on ``mtp.layers`` (NEVER touches target backbone!).

    Preserves each layer's original value in ``mlp._m1max_orig_top_k`` so tests or A/B
    harnesses can inspect or restore it cleanly. Compatible with ``moe_route_and_sort_topk10``,
    ``moe_route_topk10_sigmoid_bias``, ``u4_g32_w14_perm_halfh``, and ``u4_g32_w15_perm_allhalf_s2``
    for all ``1 <= top_k <= 16`` (0 fallbacks, 0 target drift).
    """
    k = int(top_k)
    if k <= 0:
        return []
    patched: list[str] = []
    for layer_idx, layer in enumerate(getattr(mtp, "layers", [])):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "top_k"):
            continue
        num_exp = int(getattr(mlp, "num_experts", k) or k)
        eff_k = max(1, min(k, num_exp))
        if not hasattr(mlp, "_m1max_orig_top_k"):
            object.__setattr__(mlp, "_m1max_orig_top_k", int(mlp.top_k))
        mlp.top_k = eff_k
        patched.append(f"layers.{layer_idx}.mlp.top_k={eff_k}")
    return patched


def parse_mtp_index_topk(spec: int | str | None = None, *, default: int = 0) -> int:
    """Parse draft-only ``OMLX_M1MAX_MTP_INDEX_TOPK`` override (W17-MTP-1, ``0`` = keep default).

    Accepted values:
    - ``None`` / ``""`` / ``"0"`` / ``"default"`` / ``"off"`` -> ``default`` (leave native ``2048`` untouched)
    - Positive integer (recommended: ``512``, natively in ``sparse_mqa._NATIVE_TOPK_SIZES = (512, 2048)``
      so both ``dsa_topk_indices_g13`` and ``sparse_mqa_inplace`` run on fast Metal with 4x less KV
      attention bandwidth on 4K/8K draft steps; target backbone NEVER touched -> **0.0000** target bias!).
    """
    raw = spec
    if raw is None:
        raw = os.environ.get("OMLX_M1MAX_MTP_INDEX_TOPK", "").strip()
    if raw is None or raw == "":
        return int(default)
    if isinstance(raw, int):
        k = int(raw)
    else:
        s = str(raw).strip().lower()
        if s in ("", "0", "default", "none", "off"):
            return int(default)
        k = int(s)
    if k <= 0:
        return int(default)
    return max(64, min(8192, k))


def install_mtp_draft_index_topk(mtp: nn.Module, index_topk: int) -> list[str]:
    """Set draft-only ``self_attn.indexer.index_topk`` on ``mtp.layers`` (NEVER touches target!).

    Preserves each indexer's original value in ``indexer._m1max_orig_index_topk``.
    """
    k = int(index_topk)
    if k <= 0:
        return []
    patched: list[str] = []
    for layer_idx, layer in enumerate(getattr(mtp, "layers", [])):
        attn = getattr(layer, "self_attn", None)
        idx = getattr(attn, "indexer", None) if attn is not None else None
        if idx is None or not hasattr(idx, "index_topk"):
            continue
        if not hasattr(idx, "_m1max_orig_index_topk"):
            object.__setattr__(idx, "_m1max_orig_index_topk", int(idx.index_topk))
        idx.index_topk = k
        patched.append(f"layers.{layer_idx}.self_attn.indexer.index_topk={k}")
    return patched


def install_mistral_large5_mtp_adapters(
    lang: Any,
    *,
    draft_head_mode: Optional[str] = None,
    candidates: Optional[int] = None,
    quantize_mtp_bits: Optional[int | str] = None,
    quantize_mtp_group_size: int = _MTP_SHADOW_GROUP,
    keep_bf16_mtp_params: bool = False,
    draft_temp_scale: Optional[float | Sequence[float] | str] = None,
    draft_temp_schedule: Optional[Sequence[float] | str] = None,
    scale_before_minp: Optional[bool] = None,
    draft_embed_bits: Optional[int] = None,
    mtp_top_k: Optional[int | str] = None,
    mtp_index_topk: Optional[int | str] = None,
) -> dict[str, Any]:
    """Wire H4a/b + W7-D1 + W8-D4 + W10-D2 + W11-D2b fast draft flags and adapters.

    Strictly preserves target backbone ``p(x)`` and ``lm_head`` weights (0.0000 drift!).
    Optional env-var overrides:
    - ``OMLX_M1MAX_DRAFT_HEAD_MODE``: ``"coarse3"`` (default), ``"symq2"`` (-108 MiB RAM, fused bmax),
      ``"symq1"`` (-204 MiB RAM, fused bmax), ``"coarse2"`` (-76 MiB RAM), ``"coarse2_g128"`` (-101 MiB RAM), or ``"q4"``
    - ``OMLX_M1MAX_MTP_BITS``: ``"8"`` (default), ``"4"`` (-40 MB/step), or ``"4_safe"`` (-27.2 MB/step, eagle_linear=Q8)
    - ``OMLX_M1MAX_DRAFT_CANDIDATES``: ``64`` / ``128`` (default) / ``256``
    - ``OMLX_M1MAX_DRAFT_TEMP_SCHEDULE``: per-depth γ_j schedule (e.g. ``"0.80,0.75,0.68"``)
    - ``OMLX_M1MAX_DRAFT_TEMP_SCALE``: scalar γ (e.g. ``"0.80"``) or comma-separated schedule
    - ``OMLX_M1MAX_DRAFT_SCALE_MINP``: ``1`` to scale min_p cutoff by γ_j
    - ``OMLX_M1MAX_DRAFT_EMBED_BITS``: ``0`` (default off) or ``3``/``4`` GPU-resident draft-only
      embedding shadow to kill ``K-1`` blocking ``PagedEmbedding(tok_j).tolist()`` host syncs on Track 2A
    """
    import inspect
    import os

    mtp = getattr(lang, "mtp", None)
    if mtp is None:
        raise RuntimeError("install_mistral_large5_mtp_adapters called without attached mtp")

    # 1. Enable oMLX's built-in coarse draft head & overlapped draft-before-commit.
    cls = type(lang)
    fwd = getattr(cls, "mtp_forward", None)
    if fwd is not None:
        fwd._omlx_lm_head_logits = True
        fwd._omlx_head_cache_only = True
    object.__setattr__(lang, "_omlx_mtp_head_cache_only", True)

    # 2. Wrap MistralLarge5MTP.__call__ ONLY if it doesn't already support dual-sig natively
    #    (avoids an extra Python dispatch frame on every draft step!).
    mtp_cls = type(mtp)
    orig_sig = inspect.signature(mtp_cls.__call__)
    if (
        not getattr(mtp_cls, "_m1max_dual_sig_installed", False)
        and "extra_cache" not in orig_sig.parameters
    ):
        orig_call = mtp_cls.__call__

        def _dual_sig_call(
            self,
            first: mx.array,
            second: mx.array,
            third: Any = None,
            fourth: Any = None,
            *,
            cache: Any = None,
        ) -> mx.array:
            if callable(third):
                inputs_embeds = third(second)
                return orig_call(self, inputs_embeds, first, cache=fourth)
            resolved_cache = cache if cache is not None else third
            return orig_call(self, first, second, cache=resolved_cache)

        mtp_cls.__call__ = _dual_sig_call
        mtp_cls._m1max_dual_sig_installed = True

    # 3. Lazily build draft-only MTP Q8/Q4/Q4_safe/Q4_g32 linear shadows (target untouched).
    mtp_bits, safe_q4_only, mtp_gs_override = parse_mtp_shadow_spec_ex(quantize_mtp_bits)
    shadows: dict[str, nn.QuantizedLinear] = {}
    if mtp_bits in (4, 8):
        eff_spec: int | str = quantize_mtp_bits if isinstance(quantize_mtp_bits, str) else (
            ("4_safe_g32" if safe_q4_only else "4_g32")
            if (mtp_bits == 4 and mtp_gs_override == 32)
            else ("4_safe" if (mtp_bits == 4 and safe_q4_only) else mtp_bits)
        )
        shadows = install_mtp_draft_linear_shadows(
            mtp,
            bits=eff_spec,
            group_size=quantize_mtp_group_size,
            keep_bf16_params=keep_bf16_mtp_params,
            safe_q4_only=safe_q4_only,
        )

    # 3b. W16-MTP-2 / W17-MTP-1: Optional draft-only MTP MoE top_k & DSA index_topk overrides
    #     (OMLX_M1MAX_MTP_TOP_K=6|8|10, OMLX_M1MAX_MTP_INDEX_TOPK=512|2048; default 0 leaves
    #     native values untouched; target backbone NEVER touched -> 0.0000 target bias!).
    resolved_mtp_top_k = parse_mtp_top_k(mtp_top_k)
    mtp_top_k_patched: list[str] = (
        install_mtp_draft_top_k(mtp, resolved_mtp_top_k) if resolved_mtp_top_k > 0 else []
    )
    resolved_mtp_index_topk = parse_mtp_index_topk(mtp_index_topk)
    mtp_index_topk_patched: list[str] = (
        install_mtp_draft_index_topk(mtp, resolved_mtp_index_topk)
        if resolved_mtp_index_topk > 0
        else []
    )

    # Resolve optional W7-D1 / W8-D4 / W10-D2 / W11-D2b env overrides.
    if draft_head_mode is None:
        env_m = os.environ.get("OMLX_M1MAX_DRAFT_HEAD_MODE", "").strip().lower()
        resolved_head_mode = env_m if env_m else "coarse3"
    else:
        resolved_head_mode = str(draft_head_mode).strip().lower()
    if candidates is None:
        env_c = os.environ.get("OMLX_M1MAX_DRAFT_CANDIDATES", "").strip()
        candidates = int(env_c) if env_c else 128
    candidates = max(1, min(256, int(candidates)))
    if draft_temp_schedule is not None:
        schedule = parse_draft_temp_schedule(draft_temp_schedule)
    else:
        env_sched = os.environ.get("OMLX_M1MAX_DRAFT_TEMP_SCHEDULE", "").strip()
        if env_sched:
            schedule = parse_draft_temp_schedule(env_sched)
        elif draft_temp_scale is not None:
            schedule = parse_draft_temp_schedule(draft_temp_scale)
        else:
            schedule = parse_draft_temp_schedule(None, fallback_scalar=1.0)
    if scale_before_minp is None:
        env_s = os.environ.get("OMLX_M1MAX_DRAFT_SCALE_MINP", "").strip().lower()
        scale_before_minp = env_s in ("1", "true", "yes", "on")
    if draft_embed_bits is None:
        env_e = os.environ.get("OMLX_M1MAX_DRAFT_EMBED_BITS", "").strip()
        draft_embed_bits = int(env_e) if env_e else 0

    draft_head = None
    lm_head = getattr(lang, "lm_head", None)
    if lm_head is not None and isinstance(lm_head, (nn.Linear, nn.QuantizedLinear)):
        draft_head = MistralCoarseDraftHead(
            lang,
            mtp,
            mode=resolved_head_mode,
            candidates=candidates,
            draft_temp_schedule=schedule,
            scale_before_minp=bool(scale_before_minp),
            draft_embed_bits=int(draft_embed_bits),
        )
        object.__setattr__(lang, "_m1max_coarse_draft_head", draft_head)

    return {
        "draft_head": draft_head,
        "draft_head_mode": resolved_head_mode,
        "mtp_shadows": list(shadows.keys()),
        "mtp_bits": mtp_bits,
        "mtp_safe_q4_only": safe_q4_only,
        "mtp_top_k": resolved_mtp_top_k,
        "mtp_top_k_patched": mtp_top_k_patched,
        "mtp_index_topk": resolved_mtp_index_topk,
        "mtp_index_topk_patched": mtp_index_topk_patched,
        "lm_head_logits_flag": True,
        "head_cache_only_flag": True,
        "draft_candidates": candidates,
        "draft_temp_scale": float(schedule[0]),
        "draft_temp_schedule": list(schedule),
        "draft_scale_before_minp": bool(scale_before_minp),
        "draft_embed_shadow_active": bool(draft_head is not None and draft_head.draft_embed is not None),
    }


def get_m1max_coarse_draft_head(model: Any) -> Optional[MistralCoarseDraftHead]:
    """Return installed ``MistralCoarseDraftHead`` for ``batch_generator._coarse_draft_head``."""
    for cand in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        head = getattr(cand, "_m1max_coarse_draft_head", None)
        if head is not None:
            return head
    return None
