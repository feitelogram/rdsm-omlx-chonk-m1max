# SPDX-License-Identifier: Apache-2.0
"""Wave 3 W3-5: Strictly-lossless confidence-gated adaptive MTP depth (K = 1..5, M = 2..6).

Lifts ``mistral_large5/language.py:316``'s ``max_depth=3`` clamp while preserving:
1. **Strictly 1 GPU->CPU sync per MTP cycle (ZERO extra syncs)**:
   Piggybacks 4 compact ``int32`` telemetry scalars onto the EXISTING verify
   packet before its single ``.tolist()`` readback (+16 bytes, ~0.000 ms):
   - ``alpha_rb_bp``: Rao-Blackwellized expected acceptance rate
     ``mean_{j<=min(m,K-1)} sum_x min(p_j(x), q_j(x))`` in basis points ``[0, 10000]``.
   - ``alpha_last_bp``: deepest on-path step overlap ``alpha_{min(m,K-1)}`` in bp.
   - ``frontier_pmax_bp``: target peak probability ``max_x p_m(x)`` at the newly
     committed frontier position ``m`` in basis points ``[0, 10000]``.
   - ``frontier_supp``: exact surviving target support count ``|supp(p_m)|`` under
     the request's active ``(temp, top_p, min_p, top_k)`` filter.
2. **Mathematically 0.0000 target distribution bias**:
   The next cycle's draft depth ``K_{t+1}`` is a deterministic function of Cycle
   ``t``'s ``F_t``-measurable history/telemetry (chosen BEFORE Cycle ``t+1``
   drafts or verifies a single token). By Leviathan/Chen Theorem 1 and the Law
   of Total Probability, conditioned on ``F_t`` every cycle emits tokens from
   the exact untouched target distribution ``p(x)``.
3. **Regime-optimal depth selection on M1 Max**:
   - High-entropy prose (``supp ~ 60..110``, ``alpha ~ 0.65``): stays strictly
     at ``K = 2..3`` (never wastes verify compute / MoE misses on ``K = 4..5``).
   - Medium-entropy mixed (``supp ~ 20..40``, ``alpha ~ 0.78``): tracks ``K = 3``.
   - Predictable code / JSON / boilerplate (``supp ~ 1..10``, ``alpha >= 0.90``):
     ramps smoothly ``3 -> 4 -> 5`` (``M = 5..6``) for +10-25% code decode gain,
     and snaps back down in 1 cycle the instant prose resumes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import mlx.core as mx

try:
    from ._m1max_mtp_fast import (
        _MINP_BLOCK_SIZE,
        _MINP_BMAX_STATS,
        _MINP_DEFAULT_CAP,
        _MINP_MAX_VOCAB,
        SafeSparseDraftQ,
        _get_cached_minp_row_params,
        _get_dummy_blse_f32,
        _get_minp_kernels,
        _hot_env,
        minp_sparse_support,
        minp_sparse_support_batch,
    )
except ImportError:
    from _m1max_mtp_fast import (  # type: ignore[no-redef]
        _MINP_BLOCK_SIZE,
        _MINP_BMAX_STATS,
        _MINP_DEFAULT_CAP,
        _MINP_MAX_VOCAB,
        SafeSparseDraftQ,
        _get_cached_minp_row_params,
        _get_dummy_blse_f32,
        _get_minp_kernels,
        _hot_env,
        minp_sparse_support,
        minp_sparse_support_batch,
    )

# Telemetry packing constants (4 trailing int32 fields on the verify packet)
_TELEMETRY_FIELDS = 4
_BP_SCALE = 10_000.0
_DEFAULT_MAX_ADAPTIVE_DEPTH = 5

# W13-MTP-1: Fused 1-dispatch 256-thread Metal Leviathan/Chen sparse verifier + telemetry.
# Replaces 35 MLX ops + O(B * K * S * M) (~1.05-1.31 MB at K=4..5, S=M=256) broadcast
# intermediates + 2x mx.random.categorical calls with 1 dispatch (~20 us vs ~385 us M4!).
# Strictly applegpu_g13s compatible: zero NAX, zero -INFINITY literals (IEEE-754 bitwise),
# zero MSL lambdas, exact FP32 inverse-CDF draws, 0.0000 target distribution bias!
_SPARSE_VERIFY_TELEMETRY_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint b    = threadgroup_position_in_grid.y;

    const size_t t_b_base = size_t(b) * size_t(K + 1) * size_t(S);
    const size_t q_b_base = size_t(b) * size_t(K) * size_t(M);
    const size_t d_b_base = size_t(b) * size_t(K);
    const size_t u_b_base = size_t(b) * size_t(2 * K + 1);
    const size_t p_b_base = size_t(b) * size_t(2 * K + 2);
    const size_t tel_base = size_t(b) * 4u;

    threadgroup int         tg_qids[256];
    threadgroup float       tg_qp[256];
    threadgroup atomic_uint tg_nq;
    threadgroup int         tg_tids[256];
    threadgroup float       tg_sg[8];
    threadgroup int         tg_sgi[8];
    threadgroup int         tg_sgi2[8];
    threadgroup uchar       tg_acc[8];
    threadgroup float       tg_alpha[8];
    threadgroup int         tg_m;

    for (uint j = 0u; j < uint(K); ++j) {
        const int d_j = drafts[d_b_base + j];
        if (tid == 0u) {
            atomic_store_explicit(&tg_nq, 0u, memory_order_relaxed);
            packet[p_b_base + 1u + j] = d_j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Compact valid draft slots (qid >= 0) into TG SRAM + extract exact q(d_j)
        bool  local_qh = false;
        float local_qa = 0.0f;
        if (tid < uint(M)) {
            const size_t q_off = q_b_base + size_t(j) * size_t(M) + size_t(tid);
            const int   qid = q_ids[q_off];
            const float qlp = q_lp[q_off];
            const uint  qb  = as_type<uint>(qlp);
            const bool  qf  = ((qb & 0x7f800000u) != 0x7f800000u);
            if (qid >= 0) {
                const float qp = qf ? exp(qlp) : 0.0f;
                const uint slot = atomic_fetch_add_explicit(&tg_nq, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    tg_qids[slot] = qid;
                    tg_qp[slot]   = qp;
                }
                if (qid == d_j && qf) {
                    local_qh = true;
                    local_qa = qlp;
                }
            }
        }
        float sg_qa = simd_sum(local_qa);
        int   sg_qh = simd_any(local_qh) ? 1 : 0;
        if (lane == 0u) {
            tg_sg[sg]  = sg_qa;
            tg_sgi[sg] = sg_qh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nq = min(atomic_load_explicit(&tg_nq, memory_order_relaxed), 256u);
        float q_at = 0.0f;
        bool  has_q = false;
        for (uint s = 0u; s < 8u; ++s) {
            q_at += tg_sg[s];
            if (tg_sgi[s] != 0) has_q = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Load target support row j, match compact draft slots, compute p(d_j), residual, overlap
        int   tid_v  = -1;
        float p_here = 0.0f;
        float q_here = 0.0f;
        bool  local_ph = false;
        float local_pa = 0.0f;
        if (tid < uint(S)) {
            const size_t t_off = t_b_base + size_t(j) * size_t(S) + size_t(tid);
            tid_v = ids[t_off];
            const float lp = logp[t_off];
            const uint  lb = as_type<uint>(lp);
            const bool  lf = ((lb & 0x7f800000u) != 0x7f800000u);
            if (tid_v >= 0) {
                p_here = lf ? exp(lp) : 0.0f;
                for (uint qi = 0u; qi < nq; ++qi) {
                    if (tg_qids[qi] == tid_v) q_here += tg_qp[qi];
                }
                if (tid_v == d_j && lf) {
                    local_ph = true;
                    local_pa = lp;
                }
            }
        }
        tg_tids[tid] = tid_v;

        // Reduce p_at + has_p
        float sg_pa = simd_sum(local_pa);
        int   sg_ph = simd_any(local_ph) ? 1 : 0;
        if (lane == 0u) {
            tg_sg[sg]  = sg_pa;
            tg_sgi[sg] = sg_ph;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float p_at = 0.0f;
        bool  has_p = false;
        for (uint s = 0u; s < 8u; ++s) {
            p_at += tg_sg[s];
            if (tg_sgi[s] != 0) has_p = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reduce z_res = sum(max(p - q, 0)) and alpha_j = sum(min(p, q))
        const float res_raw = max(p_here - q_here, 0.0f);
        const float ov_here = min(p_here, q_here);
        float sg_zres = simd_sum(res_raw);
        if (lane == 0u) tg_sg[sg] = sg_zres;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float z_res = 0.0f;
        for (uint s = 0u; s < 8u; ++s) z_res += tg_sg[s];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sg_ov = simd_sum(ov_here);
        if (lane == 0u) tg_sg[sg] = sg_ov;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha_j = 0.0f;
        for (uint s = 0u; s < 8u; ++s) alpha_j += tg_sg[s];
        alpha_j = clamp(alpha_j, 0.0f, 1.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact Leviathan/Chen accept decision (4-case immune to -ffast-math NaN/inf!)
        if (tid == 0u) {
            bool acc_j = false;
            if (has_p && has_q) {
                const float ratio = p_at - q_at;
                const float u_a = u_rand[u_b_base + j];
                acc_j = (ratio >= 0.0f) || (log(max(u_a, 1e-38f)) < ratio);
            } else if (has_p && !has_q) {
                acc_j = true;
            } else {
                acc_j = false;
            }
            tg_acc[j]   = acc_j ? 1u : 0u;
            tg_alpha[j] = alpha_j;
        }

        // 3. Exact 256-thread FP32 inverse-CDF draw for residual token res_samples[j]
        const float dist = (z_res > 0.0f) ? res_raw : p_here;
        float sg_inc = simd_prefix_inclusive_sum(dist);
        if (lane == 31u) tg_sg[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sg_off = 0.0f;
        float z_dist = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) sg_off += tg_sg[s];
            z_dist += tg_sg[s];
        }
        const float cdf = sg_off + sg_inc;
        const float target_u = u_rand[u_b_base + uint(K) + j] * z_dist;

        const int local_first = (dist > 0.0f && cdf > target_u) ? int(tid) : 256;
        const int local_last  = (dist > 0.0f) ? int(tid) : -1;
        int sg_first = simd_min(local_first);
        int sg_last  = simd_max(local_last);
        if (lane == 0u) {
            tg_sgi[sg]  = sg_first;
            tg_sgi2[sg] = sg_last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int first_i = 256;
            int last_i  = -1;
            for (uint s = 0u; s < 8u; ++s) {
                first_i = min(first_i, tg_sgi[s]);
                last_i  = max(last_i, tg_sgi2[s]);
            }
            int pick = (first_i < 256) ? first_i : (last_i >= 0 ? last_i : 0);
            packet[p_b_base + 1u + uint(K) + j] = tg_tids[pick];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Cumulative accept count m + Rao-Blackwellized alpha_rb / alpha_last
    if (tid == 0u) {
        int m = 0;
        for (uint j = 0u; j < uint(K); ++j) {
            if (tg_acc[j] != 0u) m++;
            else break;
        }
        tg_m = m;
        packet[p_b_base + 0u] = m;

        const int last_on = min(m, int(K) - 1);
        float a_sum = 0.0f;
        for (int j = 0; j <= last_on; ++j) a_sum += tg_alpha[j];
        const float alpha_rb   = a_sum / float(last_on + 1);
        const float alpha_last = tg_alpha[last_on];
        telemetry[tel_base + 0u] = int(rint(alpha_rb * 10000.0f));
        telemetry[tel_base + 1u] = int(rint(alpha_last * 10000.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Bonus row j == K: exact 256-thread FP32 inverse-CDF draw
    int   bon_id = -1;
    float bon_p  = 0.0f;
    if (tid < uint(S)) {
        const size_t b_off = t_b_base + size_t(K) * size_t(S) + size_t(tid);
        bon_id = ids[b_off];
        const float blp = logp[b_off];
        const uint  bb  = as_type<uint>(blp);
        if (bon_id >= 0 && (bb & 0x7f800000u) != 0x7f800000u) {
            bon_p = exp(blp);
        }
    }
    tg_tids[tid] = bon_id;
    float b_inc = simd_prefix_inclusive_sum(bon_p);
    if (lane == 31u) tg_sg[sg] = b_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b_off_sg = 0.0f;
    float z_bon    = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) b_off_sg += tg_sg[s];
        z_bon += tg_sg[s];
    }
    const float b_cdf = b_off_sg + b_inc;
    const float b_target = u_rand[u_b_base + uint(2 * K)] * z_bon;
    int b_first = simd_min((bon_p > 0.0f && b_cdf > b_target) ? int(tid) : 256);
    int b_last  = simd_max((bon_p > 0.0f) ? int(tid) : -1);
    if (lane == 0u) {
        tg_sgi[sg]  = b_first;
        tg_sgi2[sg] = b_last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int fi = 256, li = -1;
        for (uint s = 0u; s < 8u; ++s) {
            fi = min(fi, tg_sgi[s]);
            li = max(li, tg_sgi2[s]);
        }
        int pick = (fi < 256) ? fi : (li >= 0 ? li : 0);
        packet[p_b_base + 1u + uint(2 * K)] = tg_tids[pick];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Frontier row m (in [0, K]): exact frontier_pmax & frontier_supp
    const int fm = tg_m;
    float fp = 0.0f;
    int   fv = 0;
    if (tid < uint(S)) {
        const size_t f_off = t_b_base + size_t(fm) * size_t(S) + size_t(tid);
        const int fid = ids[f_off];
        if (fid >= 0) {
            fv = 1;
            const float flp = logp[f_off];
            const uint  fb  = as_type<uint>(flp);
            if ((fb & 0x7f800000u) != 0x7f800000u) {
                fp = exp(flp);
            }
        }
    }
    float sg_fmax = simd_max(fp);
    int   sg_fcnt = simd_sum(fv);
    if (lane == 0u) {
        tg_sg[sg]  = sg_fmax;
        tg_sgi[sg] = sg_fcnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fmax = 0.0f;
        int   fcnt = 0;
        for (uint s = 0u; s < 8u; ++s) {
            fmax = max(fmax, tg_sg[s]);
            fcnt += tg_sgi[s];
        }
        telemetry[tel_base + 2u] = int(rint(clamp(fmax, 0.0f, 1.0f) * 10000.0f));
        telemetry[tel_base + 3u] = max(fcnt, 1);
    }
"""

_SPARSE_VERIFY_TELEMETRY_KERNEL = None
_MINP_STAGE2_VERIFY_PACK_KERNEL = None

# W18-HEAD-BMAX: Single-TG 256-thread fused min_p Stage-2 + Leviathan/Chen Verify +
# Telemetry + Packet Pack kernel (0.0000 bias, Apple7 G13 safe: 0 simdgroup_barrier,
# 0 NAX, 0 -INFINITY literals, ~6.2 KiB TG SRAM!).
# Eliminates out_ids/out_logp/out_cnt DRAM writes, exact-reduction dispatch, second
# verify dispatch, and concatenate dispatch:
#   - With precomputed_bmax (top_p_on==0): 1 SINGLE Metal dispatch total!
#   - Without precomputed_bmax: 2 Metal dispatches total (k1 -> stage2_verify_pack)!
_MINP_STAGE2_VERIFY_PACK_SOURCE = """
    // Grid: (256, 1, 1), Threadgroup: (256, 1, 1).
    // Supports 1 <= K <= 8, 1 <= M <= 256, 1 <= CAP <= 256, V <= 262144 (n_blk <= 2048).
    // params = [log_min_p, inv_temp, top_p, top_k_as_float] (4 floats).
    // Output out_pkt (2*K + 7 ints):
    //   [m, d_0..d_{K-1}, res_0..res_{K-1}, bonus, exact,
    //    alpha_rb_bp, alpha_last_bp, frontier_pmax_bp, frontier_supp]
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint n_blk = (uint(V) + 127u) >> 7u;

    const float log_min_p = params[0];
    const float inv_temp  = params[1];
    const float top_p     = params[2];
    const int   top_k     = int(params[3]);

    const float NEG_INF_F  = as_type<float>(0xff800000u);
    const float FINITE_MIN = -3.4028234e38f;

    threadgroup float       tg_max[8];
    threadgroup float       tg_sum[8];
    threadgroup uchar       tg_valid[8];
    threadgroup uchar       tg_nan[8];
    threadgroup int         tg_sgi[8];
    threadgroup int         tg_sgi2[8];
    threadgroup ushort      active_blks[CAP];
    threadgroup float       s_vals[CAP];
    threadgroup int         s_ids[CAP];
    threadgroup uchar       s_keep[CAP];
    threadgroup int         tg_qids[256];
    threadgroup float       tg_qp[256];
    threadgroup int         tg_tids[256];
    threadgroup atomic_uint blk_cnt;
    threadgroup atomic_uint surv_cnt;
    threadgroup atomic_uint tg_nq;
    threadgroup uchar       tg_acc[8];
    threadgroup float       tg_alpha[8];
    threadgroup float       tg_fpmax[9];
    threadgroup int         tg_fsupp[9];

    bool all_exact = true;

    for (uint row = 0u; row <= uint(K); ++row) {
        const size_t blk_base = size_t(row) * size_t(n_blk);
        const size_t row_base = size_t(row) * size_t(V);

        // 1. Load block maxima (and block LSE if TOP_P_ON) -> row max + log_z_full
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
                float m = FINITE_MIN;
                bool  any_m = false;
                bool  nan_m = false;
                if (BMAX_G == 1) {
                    float mv = bmax[blk_base + b];
                    uint mbits = as_type<uint>(mv);
                    if ((mbits & 0x7f800000u) == 0x7f800000u) {
                        if ((mbits & 0x007fffffu) != 0u || (mbits & 0x80000000u) == 0u) {
                            nan_m = true;
                        }
                    } else {
                        m = mv;
                        any_m = true;
                    }
                } else {
                    // Fused sub-block reduction (e.g. bmax_block_size=32 -> BMAX_G=4) in 0 extra dispatches!
                    const size_t sub_base = (blk_base + size_t(b)) * size_t(BMAX_G);
                    for (uint g = 0u; g < uint(BMAX_G); ++g) {
                        float mv = bmax[sub_base + g];
                        uint mbits = as_type<uint>(mv);
                        if ((mbits & 0x7f800000u) == 0x7f800000u) {
                            if ((mbits & 0x007fffffu) != 0u || (mbits & 0x80000000u) == 0u) {
                                nan_m = true;
                            }
                        } else {
                            m = any_m ? max(m, mv) : mv;
                            any_m = true;
                        }
                    }
                }
                if (nan_m) {
                    local_nan = true;
                    bm_reg[i] = FINITE_MIN;
                    bm_ok[i] = 0u;
                } else if (any_m) {
                    bm_reg[i] = m;
                    bm_ok[i] = 1u;
                    local_any = true;
                    local_max = max(local_max, m);
                } else {
                    bm_reg[i] = FINITE_MIN;
                    bm_ok[i] = 0u;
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
            atomic_store_explicit(&tg_nq, 0u, memory_order_relaxed);
            if (row < uint(K)) {
                out_pkt[1u + row] = drafts[row];
            }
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

        bool row_ok = (row_any && !row_nan);
        uint n_surv = 0u;
        if (row_ok) {
            // In min_p mode (PURE_TOPP_MODE == 0): exact cutoff is rmax + log(min_p).
            // In W19 pure top_p mode (PURE_TOPP_MODE == 1, TOP_P_ON == 1): extract all
            // tokens with p_i >= exp(log_p_floor) <=> logit_i >= min(log_z_full + log_p_floor, rmax).
            // Exactness Theorem: if |S| <= CAP and sum_{i in S} p_i >= top_p + 1e-4, then
            // 100% of the true tie-preserving apply_top_p nucleus is guaranteed inside S!
            const float thresh = (PURE_TOPP_MODE != 0)
                ? min(log_z_full + log_min_p, rmax)
                : (rmax + log_min_p);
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
                row_ok = false;
            } else {
                const uint half_id = tid >> 7u;
                const uint in_blk  = tid & 127u;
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
                n_surv = atomic_load_explicit(&surv_cnt, memory_order_relaxed);
                if (n_surv < uint(MIN_KEEP) || n_surv > uint(CAP)) {
                    row_ok = false;
                } else if (PURE_TOPP_MODE != 0) {
                    // Exactness certification: sum_{i in S} exp(v_i - log_z_full) >= top_p + 1e-4
                    float p_in = (tid < n_surv) ? exp(s_vals[tid] - log_z_full) : 0.0f;
                    float sg_pin = simd_sum(p_in);
                    if (lane == 0u) tg_sum[sg] = sg_pin;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float mass_in = 0.0f;
                    for (int w = 0; w < 8; ++w) mass_in += tg_sum[w];
                    const float req_mass = min(top_p + 1e-4f, 0.99999f);
                    if (mass_in < req_mass) {
                        row_ok = false;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (!row_ok) {
            all_exact = false;
            if (tid == 0u) {
                tg_fpmax[row] = 0.0f;
                tg_fsupp[row] = 1;
                if (row < uint(K)) {
                    tg_acc[row] = 0u;
                    tg_alpha[row] = 0.0f;
                    out_pkt[1u + uint(K) + row] = 0;
                } else {
                    out_pkt[1u + 2u * uint(K)] = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 2. Optional top_p (tie-preserving) + top_k + FP32 softmax directly in registers
        bool  keep_me = (tid < n_surv);
        float v_me    = keep_me ? s_vals[tid] : FINITE_MIN;
        int   id_me   = keep_me ? s_ids[tid] : -1;

        if (TOP_P_ON != 0 && top_p > 0.0f && top_p < 1.0f && keep_me) {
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
        int   s_sg_c = simd_sum(keep_me ? 1 : 0);
        if (lane == 0u) {
            tg_sum[sg] = s_sg_s;
            tg_sgi[sg] = s_sg_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        int   row_supp = 0;
        for (int w = 0; w < 8; ++w) {
            tot += tg_sum[w];
            row_supp += tg_sgi[w];
        }
        const float log_z = (tot > 0.0f) ? log(tot) : 0.0f;
        const float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        const float lp_me = keep_me ? ((scaled - smax) - log_z) : NEG_INF_F;
        const float p_here = keep_me ? (e * inv_tot) : 0.0f;
        const int   tid_v  = keep_me ? id_me : -1;
        tg_tids[tid] = tid_v;

        // Frontier pmax = exp(0 - log_z) = inv_tot since max(scaled - smax) == 0.0!
        if (tid == 0u) {
            tg_fpmax[row] = clamp(s_any ? inv_tot : 0.0f, 0.0f, 1.0f);
            tg_fsupp[row] = max(row_supp, 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < uint(K)) {
            // 3a. Draft step row: compact valid draft slots + exact Leviathan/Chen accept + residual
            const int d_j = drafts[row];
            bool  local_qh = false;
            float local_qa = 0.0f;
            if (tid < uint(M)) {
                const size_t q_off = size_t(row) * size_t(M) + size_t(tid);
                const int   qid = q_ids[q_off];
                const float qlp = q_lp[q_off];
                const uint  qb  = as_type<uint>(qlp);
                const bool  qf  = ((qb & 0x7f800000u) != 0x7f800000u);
                if (qid >= 0) {
                    const float qp = qf ? exp(qlp) : 0.0f;
                    const uint slot = atomic_fetch_add_explicit(&tg_nq, 1u, memory_order_relaxed);
                    if (slot < 256u) {
                        tg_qids[slot] = qid;
                        tg_qp[slot]   = qp;
                    }
                    if (qid == d_j && qf) {
                        local_qh = true;
                        local_qa = qlp;
                    }
                }
            }
            float sg_qa = simd_sum(local_qa);
            int   sg_qh = simd_any(local_qh) ? 1 : 0;
            if (lane == 0u) {
                tg_sum[sg] = sg_qa;
                tg_sgi[sg] = sg_qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nq = min(atomic_load_explicit(&tg_nq, memory_order_relaxed), 256u);
            float q_at = 0.0f;
            bool  has_q = false;
            for (uint s = 0u; s < 8u; ++s) {
                q_at += tg_sum[s];
                if (tg_sgi[s] != 0) has_q = true;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float q_here = 0.0f;
            bool  local_ph = false;
            float local_pa = 0.0f;
            if (tid_v >= 0) {
                for (uint qi = 0u; qi < nq; ++qi) {
                    if (tg_qids[qi] == tid_v) q_here += tg_qp[qi];
                }
                if (tid_v == d_j) {
                    local_ph = true;
                    local_pa = lp_me;
                }
            }

            float sg_pa = simd_sum(local_pa);
            int   sg_ph = simd_any(local_ph) ? 1 : 0;
            if (lane == 0u) {
                tg_sum[sg] = sg_pa;
                tg_sgi[sg] = sg_ph;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float p_at = 0.0f;
            bool  has_p = false;
            for (uint s = 0u; s < 8u; ++s) {
                p_at += tg_sum[s];
                if (tg_sgi[s] != 0) has_p = true;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float res_raw = max(p_here - q_here, 0.0f);
            const float ov_here = min(p_here, q_here);
            float sg_zres = simd_sum(res_raw);
            float sg_ov   = simd_sum(ov_here);
            if (lane == 0u) {
                tg_sum[sg] = sg_zres;
                tg_max[sg] = sg_ov;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float z_res = 0.0f;
            float alpha_j = 0.0f;
            for (uint s = 0u; s < 8u; ++s) {
                z_res   += tg_sum[s];
                alpha_j += tg_max[s];
            }
            alpha_j = clamp(alpha_j, 0.0f, 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                bool acc_j = false;
                if (has_p && has_q) {
                    const float ratio = p_at - q_at;
                    const float u_a = u_rand[row];
                    acc_j = (ratio >= 0.0f) || (log(max(u_a, 1e-38f)) < ratio);
                } else if (has_p && !has_q) {
                    acc_j = true;
                } else {
                    acc_j = false;
                }
                tg_acc[row]   = acc_j ? 1u : 0u;
                tg_alpha[row] = alpha_j;
            }

            // Exact 256-thread FP32 inverse-CDF draw for residual token
            const float dist = (z_res > 0.0f) ? res_raw : p_here;
            float sg_inc = simd_prefix_inclusive_sum(dist);
            if (lane == 31u) tg_sum[sg] = sg_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sg_off = 0.0f;
            float z_dist = 0.0f;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) sg_off += tg_sum[s];
                z_dist += tg_sum[s];
            }
            const float cdf = sg_off + sg_inc;
            const float target_u = u_rand[uint(K) + row] * z_dist;

            const int local_first = (dist > 0.0f && cdf > target_u) ? int(tid) : 256;
            const int local_last  = (dist > 0.0f) ? int(tid) : -1;
            int sg_first = simd_min(local_first);
            int sg_last  = simd_max(local_last);
            if (lane == 0u) {
                tg_sgi[sg]  = sg_first;
                tg_sgi2[sg] = sg_last;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                int first_i = 256;
                int last_i  = -1;
                for (uint s = 0u; s < 8u; ++s) {
                    first_i = min(first_i, tg_sgi[s]);
                    last_i  = max(last_i, tg_sgi2[s]);
                }
                int pick = (first_i < 256) ? first_i : (last_i >= 0 ? last_i : 0);
                out_pkt[1u + uint(K) + row] = tg_tids[pick];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // 3b. Bonus row (row == K): exact 256-thread FP32 inverse-CDF draw
            float b_inc = simd_prefix_inclusive_sum(p_here);
            if (lane == 31u) tg_sum[sg] = b_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float b_off = 0.0f;
            float b_tot = 0.0f;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) b_off += tg_sum[s];
                b_tot += tg_sum[s];
            }
            const float b_cdf = b_off + b_inc;
            const float b_u   = u_rand[2u * uint(K)] * b_tot;

            const int bf_loc = (p_here > 0.0f && b_cdf > b_u) ? int(tid) : 256;
            const int bl_loc = (p_here > 0.0f) ? int(tid) : -1;
            int bf_sg = simd_min(bf_loc);
            int bl_sg = simd_max(bl_loc);
            if (lane == 0u) {
                tg_sgi[sg]  = bf_sg;
                tg_sgi2[sg] = bl_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                int first_b = 256;
                int last_b  = -1;
                for (uint s = 0u; s < 8u; ++s) {
                    first_b = min(first_b, tg_sgi[s]);
                    last_b  = max(last_b, tg_sgi2[s]);
                }
                int b_pick = (first_b < 256) ? first_b : (last_b >= 0 ? last_b : 0);
                out_pkt[1u + 2u * uint(K)] = tg_tids[b_pick];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Final pack: cumulative m, exact flag, and 4 telemetry ints
    if (tid == 0u) {
        int m = 0;
        for (uint j = 0u; j < uint(K); ++j) {
            if (tg_acc[j] != 0u) m++;
            else break;
        }
        out_pkt[0u] = m;
        out_pkt[2u * uint(K) + 2u] = all_exact ? 1 : 0;

        const int last_on = min(m, int(K) - 1);
        float a_sum = 0.0f;
        for (int j = 0; j <= last_on; ++j) a_sum += tg_alpha[j];
        const float alpha_rb   = a_sum / float(last_on + 1);
        const float alpha_last = tg_alpha[last_on];

        out_pkt[2u * uint(K) + 3u] = int(rint(alpha_rb * 10000.0f));
        out_pkt[2u * uint(K) + 4u] = int(rint(alpha_last * 10000.0f));
        out_pkt[2u * uint(K) + 5u] = int(rint(tg_fpmax[m] * 10000.0f));
        out_pkt[2u * uint(K) + 6u] = tg_fsupp[m];
    }
"""


def _get_minp_stage2_verify_pack_kernel():
    global _MINP_STAGE2_VERIFY_PACK_KERNEL
    if _MINP_STAGE2_VERIFY_PACK_KERNEL is None:
        _MINP_STAGE2_VERIFY_PACK_KERNEL = mx.fast.metal_kernel(
            name="m1max_minp_stage2_verify_pack",
            input_names=["logits", "bmax", "blse", "params", "drafts", "q_ids", "q_lp", "u_rand"],
            output_names=["out_pkt"],
            source=_MINP_STAGE2_VERIFY_PACK_SOURCE,
        )
    return _MINP_STAGE2_VERIFY_PACK_KERNEL


def _get_sparse_verify_telemetry_kernel():
    global _SPARSE_VERIFY_TELEMETRY_KERNEL
    if _SPARSE_VERIFY_TELEMETRY_KERNEL is None:
        _SPARSE_VERIFY_TELEMETRY_KERNEL = mx.fast.metal_kernel(
            name="m1max_sparse_verify_telemetry_k",
            input_names=["ids", "logp", "drafts", "q_ids", "q_lp", "u_rand"],
            output_names=["packet", "telemetry"],
            source=_SPARSE_VERIFY_TELEMETRY_SOURCE,
        )
    return _SPARSE_VERIFY_TELEMETRY_KERNEL


# ---------------------------------------------------------------------------
# Wave 14 (W14-MTP-2b): Tile-Max-Pruned 3-Dispatch Metal Dense Verify Telemetry
#
# Replaces 18-24 MLX ops + ~35 MB DRAM traffic in `extract_dense_verify_telemetry`
# (called on every `stochastic_coding t=0.6, top_p=0.95` and `greedy t=0.0` cycle!)
# and the frontier `pmax/supp` scan in `verify_greedy_with_telemetry` with 3 compact
# Metal kernels:
#   - Native input dtype (float32 / bfloat16 / float16): ZERO 5.24 MB fp32 cast copy!
#   - GPU-indexed `m = m_arr[0]` (0 host syncs!): immediately skips ALL rejected
#     suffix rows `r > m` (and skips ALL rows `r != m` when `ONLY_M=1` / greedy!).
#   - Tile-max pruning in Stage 2: every tile `b` with `tile_max[r, b] < thresh`
#     exits at line 5 with 0 DRAM reads (skips 85-99% of Pass-2 DRAM traffic on
#     coding / top_p-masked rows!).
#   - Zero `-INFINITY` literals (IEEE-754 bit constant `0xff800000u`), zero NAX ops.
# ---------------------------------------------------------------------------

_DENSE_TEL_STAGE1_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint b    = threadgroup_position_in_grid.y;
    const float NEG_INF = as_type<float>(0xff800000u);

    const int m_val = clamp(m_arr[0], 0, K);
    const uint out_row = (ONLY_M != 0) ? 0u : threadgroup_position_in_grid.z;
    const int  r       = (ONLY_M != 0) ? m_val : int(out_row);

    if (ONLY_M == 0 && r > m_val) {
        if (tid == 0u) tile_max[out_row * uint(N_TILES) + b] = NEG_INF;
        return;
    }

    const uint tile_len = (uint(V) + uint(N_TILES) - 1u) / uint(N_TILES);
    const uint start    = b * tile_len;
    const uint end      = min(start + tile_len, uint(V));
    const float scale   = params[0];
    const size_t row_off = size_t(r) * size_t(V);

    float local_m = NEG_INF;
    for (uint col = start + tid; col < end; col += 256u) {
        const float v = float(lp[row_off + col]) * scale;
        if (v > local_m) local_m = v;
    }

    threadgroup float tg_sg[8];
    const float sg_m = simd_max(local_m);
    if (lane == 0u) tg_sg[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bm = tg_sg[0];
        for (uint s = 1u; s < 8u; ++s) bm = max(bm, tg_sg[s]);
        tile_max[out_row * uint(N_TILES) + b] = bm;
    }
"""

_DENSE_TEL_STAGE2_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint b    = threadgroup_position_in_grid.y;
    const float NEG_INF = as_type<float>(0xff800000u);

    const int m_val = clamp(m_arr[0], 0, K);
    const uint out_row = (ONLY_M != 0) ? 0u : threadgroup_position_in_grid.z;
    const int  r       = (ONLY_M != 0) ? m_val : int(out_row);
    const uint slot    = out_row * uint(N_TILES) + b;

    if (ONLY_M == 0 && r > m_val) {
        if (tid == 0u) {
            tile_z[slot] = 0.0f;
            tile_supp[slot] = 0u;
            if (b == 0u) row_max_out[out_row] = NEG_INF;
        }
        return;
    }

    threadgroup float tg_sg[8];
    threadgroup uint  tg_sgu[8];

    const float tm_in = (tid < uint(N_TILES)) ? tile_max[out_row * uint(N_TILES) + tid] : NEG_INF;
    const float sg_tm = simd_max(tm_in);
    if (lane == 0u) tg_sg[sg] = sg_tm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = tg_sg[0];
    for (uint s = 1u; s < 8u; ++s) rmax = max(rmax, tg_sg[s]);
    if (b == 0u && tid == 0u) row_max_out[out_row] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool  r_fin  = ((as_type<uint>(rmax) & 0x7f800000u) != 0x7f800000u);
    const float thresh = rmax + params[1];
    const float my_tm  = tile_max[slot];
    const bool  my_fin = ((as_type<uint>(my_tm) & 0x7f800000u) != 0x7f800000u);

    // Tile-max early exit: skips 85-99% of DRAM reads on coding / top_p-masked rows!
    if (!r_fin || !my_fin || (FULL_Z == 0 && my_tm < thresh)) {
        if (tid == 0u) {
            tile_z[slot] = 0.0f;
            tile_supp[slot] = 0u;
        }
        return;
    }

    const uint tile_len = (uint(V) + uint(N_TILES) - 1u) / uint(N_TILES);
    const uint start    = b * tile_len;
    const uint end      = min(start + tile_len, uint(V));
    const float scale   = params[0];
    const size_t row_off = size_t(r) * size_t(V);

    float local_z = 0.0f;
    uint  local_s = 0u;
    for (uint col = start + tid; col < end; col += 256u) {
        const float v = float(lp[row_off + col]) * scale;
        if ((as_type<uint>(v) & 0x7f800000u) != 0x7f800000u) {
            if (v >= thresh) {
                local_s += 1u;
                local_z += exp(v - rmax);
            } else if (FULL_Z != 0) {
                local_z += exp(v - rmax);
            }
        }
    }

    const float sg_z = simd_sum(local_z);
    const uint  sg_s = simd_sum(local_s);
    if (lane == 0u) {
        tg_sg[sg]  = sg_z;
        tg_sgu[sg] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tz = 0.0f;
        uint  ts = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            tz += tg_sg[s];
            ts += tg_sgu[s];
        }
        tile_z[slot] = tz;
        tile_supp[slot] = ts;
    }
"""

_DENSE_TEL_STAGE3_SOURCE = """
    const uint tid  = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;

    const int m_val = clamp(m_arr[0], 0, K);
    const uint f_row = (ONLY_M != 0) ? 0u : uint(m_val);
    const int last_on = min(m_val, K - 1);

    threadgroup float tg_sg[8];
    threadgroup uint  tg_sgu[8];

    // 1. Frontier row m: sum tile_z and tile_supp
    const float fz_in = (tid < uint(N_TILES)) ? tile_z[f_row * uint(N_TILES) + tid] : 0.0f;
    const uint  fs_in = (tid < uint(N_TILES)) ? tile_supp[f_row * uint(N_TILES) + tid] : 0u;
    const float sg_fz = simd_sum(fz_in);
    const uint  sg_fs = simd_sum(fs_in);
    if (lane == 0u) {
        tg_sg[sg]  = sg_fz;
        tg_sgu[sg] = sg_fs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f_z = 0.0f;
    uint  f_s = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        f_z += tg_sg[s];
        f_s += tg_sgu[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    f_z = max(f_z, 1.0f);
    f_s = max(f_s, 1u);
    const float frontier_pmax = clamp(1.0f / f_z, 0.0f, 1.0f);

    if (HAS_Q == 0) {
        if (tid == 0u) {
            const float alpha_rb   = float(m_val) / float(last_on + 1);
            const float alpha_last = (last_on < m_val) ? 1.0f : 0.0f;
            out_tel[0] = int(rint(alpha_rb * 10000.0f));
            out_tel[1] = int(rint(alpha_last * 10000.0f));
            out_tel[2] = int(rint(frontier_pmax * 10000.0f));
            out_tel[3] = int(f_s);
        }
        return;
    }

    // 2. HAS_Q != 0: on-path Rao-Blackwell overlap for rows r = 0..last_on
    const float scale = params[0];
    const float log_min_p = params[1];
    float alpha_sum  = 0.0f;
    float alpha_last = 0.0f;

    for (int r = 0; r <= last_on; ++r) {
        const float rz_in = (tid < uint(N_TILES)) ? tile_z[uint(r) * uint(N_TILES) + tid] : 0.0f;
        const float sg_rz = simd_sum(rz_in);
        if (lane == 0u) tg_sg[sg] = sg_rz;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_z = 0.0f;
        for (uint s = 0u; s < 8u; ++s) r_z += tg_sg[s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        r_z = max(r_z, 1.0f);

        const float rmax   = row_max_in[r];
        const bool  r_fin  = ((as_type<uint>(rmax) & 0x7f800000u) != 0x7f800000u);
        const float thresh = rmax + log_min_p;
        const size_t row_off = size_t(r) * size_t(V);
        const size_t q_off   = size_t(r) * size_t(M_Q);

        float local_ov = 0.0f;
        for (uint c = tid; c < uint(M_Q); c += 256u) {
            const int qid = q_ids[q_off + c];
            if (qid >= 0 && qid < V && r_fin) {
                const float p_raw = float(lp[row_off + size_t(qid)]) * scale;
                const bool  p_fin = ((as_type<uint>(p_raw) & 0x7f800000u) != 0x7f800000u);
                const float p_q   = (p_fin && p_raw >= thresh) ? (exp(p_raw - rmax) / r_z) : 0.0f;
                const float qlp   = q_logq[q_off + c];
                const bool  q_fin = ((as_type<uint>(qlp) & 0x7f800000u) != 0x7f800000u);
                const float q_p   = q_fin ? exp(qlp) : 0.0f;
                local_ov += min(p_q, q_p);
            }
        }

        const float sg_ov = simd_sum(local_ov);
        if (lane == 0u) tg_sg[sg] = sg_ov;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov = 0.0f;
        for (uint s = 0u; s < 8u; ++s) ov += tg_sg[s];
        const float a_r = clamp(ov, 0.0f, 1.0f);
        alpha_sum += a_r;
        if (r == last_on) alpha_last = a_r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float alpha_rb = alpha_sum / float(last_on + 1);
        out_tel[0] = int(rint(alpha_rb * 10000.0f));
        out_tel[1] = int(rint(alpha_last * 10000.0f));
        out_tel[2] = int(rint(frontier_pmax * 10000.0f));
        out_tel[3] = int(f_s);
    }
"""

_DENSE_TEL_STAGE1_KERNEL = None
_DENSE_TEL_STAGE2_KERNEL = None
_DENSE_TEL_STAGE3_KERNEL = None
_DENSE_TEL_DUMMY_QIDS: Optional[mx.array] = None
_DENSE_TEL_DUMMY_QLP: Optional[mx.array] = None


def _get_dense_tel_kernels():
    global _DENSE_TEL_STAGE1_KERNEL, _DENSE_TEL_STAGE2_KERNEL, _DENSE_TEL_STAGE3_KERNEL
    global _DENSE_TEL_DUMMY_QIDS, _DENSE_TEL_DUMMY_QLP
    if _DENSE_TEL_STAGE1_KERNEL is None:
        _DENSE_TEL_STAGE1_KERNEL = mx.fast.metal_kernel(
            name="m1max_dense_tel_stage1",
            input_names=["lp", "m_arr", "params"],
            output_names=["tile_max"],
            source=_DENSE_TEL_STAGE1_SOURCE,
        )
        _DENSE_TEL_STAGE2_KERNEL = mx.fast.metal_kernel(
            name="m1max_dense_tel_stage2",
            input_names=["lp", "m_arr", "params", "tile_max"],
            output_names=["tile_z", "tile_supp", "row_max_out"],
            source=_DENSE_TEL_STAGE2_SOURCE,
        )
        _DENSE_TEL_STAGE3_KERNEL = mx.fast.metal_kernel(
            name="m1max_dense_tel_stage3",
            input_names=["lp", "m_arr", "params", "tile_z", "tile_supp", "row_max_in", "q_ids", "q_logq"],
            output_names=["out_tel"],
            source=_DENSE_TEL_STAGE3_SOURCE,
        )
        _DENSE_TEL_DUMMY_QIDS = mx.zeros((1, 1), dtype=mx.int32)
        _DENSE_TEL_DUMMY_QLP = mx.zeros((1, 1), dtype=mx.float32)
    return (
        _DENSE_TEL_STAGE1_KERNEL,
        _DENSE_TEL_STAGE2_KERNEL,
        _DENSE_TEL_STAGE3_KERNEL,
        _DENSE_TEL_DUMMY_QIDS,
        _DENSE_TEL_DUMMY_QLP,
    )


def _dense_verify_telemetry_metal(
    combined_lp: mx.array,
    m_1d: mx.array,
    k_int: int,
    *,
    scale: float,
    log_ref_min_p: float,
    q_ids: Optional[mx.array] = None,
    q_logq: Optional[mx.array] = None,
    full_z: bool = False,
) -> mx.array:
    """Run W14-MTP-2b tile-max-pruned 3-dispatch Metal dense telemetry."""
    k1, k2, k3, dummy_qids, dummy_qlp = _get_dense_tel_kernels()
    lp_c = mx.contiguous(combined_lp)
    vocab = int(lp_c.shape[-1])
    n_tiles = min(64, max(1, (vocab + 255) // 256))
    has_q = 1 if (q_ids is not None and q_logq is not None) else 0
    only_m = 0 if has_q else 1
    out_rows = 1 if only_m else (k_int + 1)
    m_q = int(q_ids.shape[-1]) if has_q else 1
    full_z_i = 1 if full_z else 0
    params = mx.array([float(scale), float(log_ref_min_p)], dtype=mx.float32)
    m_c = mx.contiguous(m_1d.reshape(1).astype(mx.int32))

    tile_max = k1(
        inputs=[lp_c, m_c, params],
        template=[
            ("T", lp_c.dtype),
            ("V", vocab),
            ("K", k_int),
            ("N_TILES", n_tiles),
            ("ONLY_M", only_m),
        ],
        grid=(256, n_tiles, out_rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(out_rows, n_tiles)],
        output_dtypes=[mx.float32],
    )[0]

    tile_z, tile_supp, row_max = k2(
        inputs=[lp_c, m_c, params, tile_max],
        template=[
            ("T", lp_c.dtype),
            ("V", vocab),
            ("K", k_int),
            ("N_TILES", n_tiles),
            ("ONLY_M", only_m),
            ("FULL_Z", full_z_i),
        ],
        grid=(256, n_tiles, out_rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(out_rows, n_tiles), (out_rows, n_tiles), (out_rows,)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32],
    )

    q_ids_c = mx.contiguous(q_ids[:k_int].astype(mx.int32)) if has_q else dummy_qids
    q_lp_c = mx.contiguous(q_logq[:k_int].astype(mx.float32)) if has_q else dummy_qlp

    out_tel = k3(
        inputs=[lp_c, m_c, params, tile_z, tile_supp, row_max, q_ids_c, q_lp_c],
        template=[
            ("T", lp_c.dtype),
            ("V", vocab),
            ("K", k_int),
            ("N_TILES", n_tiles),
            ("ONLY_M", only_m),
            ("HAS_Q", has_q),
            ("M_Q", m_q),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(4,)],
        output_dtypes=[mx.int32],
    )[0]
    return out_tel


@dataclass(frozen=True)
class VerifyTelemetry:
    """Zero-sync telemetry unpacked from the trailing 4 int32s of a verify packet."""

    exact: bool
    alpha_rb: float  # Rao-Blackwellized expected acceptance rate on on-path steps [0, 1]
    alpha_last: float  # Deepest on-path step overlap [0, 1]
    frontier_pmax: float  # Target max_x p_m(x) at newly committed frontier m [0, 1]
    frontier_supp: int  # Target surviving support size |supp(p_m)| (>= 1)


def _compute_sparse_verify_and_telemetry_batch(
    ids: mx.array,
    logp: mx.array,
    drafts: mx.array,
    draft_accept_lps_list: Sequence[Any],
    limit: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Exact Leviathan/Chen verification + 4-int telemetry tensor, 100% on GPU.

    Uses the W13-MTP-1 fused 1-dispatch 256-thread Metal kernel when eligible
    (``all_sparse``, ``1 <= K <= 8``, ``S <= 256``, ``M <= 256``, ``limit is None``),
    eliminating 34 dispatches, 1.05+ MB ``(B, K, S, M)`` broadcast intermediates,
    and 2x ``mx.random.categorical`` calls (~18x faster, 0.0000 bias!).

    Returns:
        ``(packet (B, 2*K + 2), telemetry_i32 (B, 4))`` where ``telemetry_i32``
        holds ``[alpha_rb_bp, alpha_last_bp, frontier_pmax_bp, frontier_supp]``.
    """
    batch, k = int(drafts.shape[0]), int(drafts.shape[1])
    if k <= 0:
        raise ValueError(f"drafts must have k >= 1, got shape {drafts.shape}")
    ids_i = ids.astype(mx.int32)
    d = drafts.astype(mx.int32)

    all_sparse = all(
        hasattr(q, "ids") and hasattr(q, "logq") for q in draft_accept_lps_list
    )
    s_dim = int(ids_i.shape[-1])
    if (
        limit is None
        and all_sparse
        and mx.default_device() == mx.gpu
        and 1 <= k <= 8
        and 1 <= s_dim <= 256
    ):
        m_dims = {int(q.ids.shape[-1]) for q in draft_accept_lps_list}
        if len(m_dims) == 1:
            m_dim = next(iter(m_dims))
            if 1 <= m_dim <= 256:
                q_ids = mx.contiguous(
                    mx.stack(
                        [q.ids[:k].astype(mx.int32) for q in draft_accept_lps_list],
                        axis=0,
                    )
                )
                q_lp = mx.contiguous(
                    mx.stack(
                        [q.logq[:k].astype(mx.float32) for q in draft_accept_lps_list],
                        axis=0,
                    )
                )
                u_rand = mx.random.uniform(shape=(batch, 2 * k + 1), dtype=mx.float32)
                packet, telemetry = _get_sparse_verify_telemetry_kernel()(
                    inputs=[
                        mx.contiguous(ids_i),
                        mx.contiguous(logp.astype(mx.float32)),
                        mx.contiguous(d),
                        q_ids,
                        q_lp,
                        u_rand,
                    ],
                    template=[("K", k), ("S", s_dim), ("M", m_dim)],
                    grid=(256, batch, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(batch, 2 * k + 2), (batch, 4)],
                    output_dtypes=[mx.int32, mx.int32],
                )
                return packet, telemetry

    ids_k = ids_i[:, :k]  # (B, K, S)
    logp_k = logp[:, :k].astype(mx.float32)  # (B, K, S)
    valid_t = ids_k >= 0

    # Target log p(d_j) for each drafted token d_j
    t_hit = valid_t & (ids_k == d[:, :, None])
    p_at = mx.where(
        mx.any(t_hit, axis=-1),
        mx.sum(mx.where(t_hit, logp_k, 0.0), axis=-1),
        -float("inf"),
    )

    # Draft log q(d_j) and q(x) on target support ids_k
    if all_sparse and len({int(q.ids.shape[-1]) for q in draft_accept_lps_list}) == 1:
        q_ids = mx.stack(
            [q.ids[:k].astype(mx.int32) for q in draft_accept_lps_list], axis=0
        )  # (B, K, M)
        q_lp = mx.stack(
            [q.logq[:k].astype(mx.float32) for q in draft_accept_lps_list], axis=0
        )
        valid_q = q_ids >= 0
        q_hit = valid_q & (q_ids == d[:, :, None])
        q_at = mx.where(
            mx.any(q_hit, axis=-1),
            mx.sum(mx.where(q_hit, q_lp, 0.0), axis=-1),
            -float("inf"),
        )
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
            if hasattr(q, "ids") and hasattr(q, "logq"):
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
                q_dense = mx.stack(q[:k]).astype(mx.float32)[None]
                qa = mx.take_along_axis(
                    q_dense, d[b_idx : b_idx + 1, :, None], axis=-1
                ).squeeze(-1)
                safe_idx = mx.where(
                    valid_t[b_idx : b_idx + 1], ids_k[b_idx : b_idx + 1], 0
                )
                q_at_sup = mx.take_along_axis(q_dense, safe_idx, axis=-1)
                qs = mx.where(valid_t[b_idx : b_idx + 1], mx.exp(q_at_sup), 0.0)
            q_at_list.append(qa)
            q_sup_list.append(qs)
        q_at = mx.concatenate(q_at_list, axis=0)
        q_sup = mx.concatenate(q_sup_list, axis=0)

    # Exact Leviathan/Chen acceptance test: accept iff u < min(1, p(d)/q(d))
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

    res_logits = mx.where(
        res_dist > 0.0, mx.log(mx.maximum(res_dist, 1e-45)), -float("inf")
    )
    res_pos = mx.random.categorical(res_logits)
    res_samples = mx.take_along_axis(ids_k, res_pos[:, :, None], axis=-1).squeeze(-1)

    bonus_pos = mx.random.categorical(logp[:, k])
    bonus_tok = mx.take_along_axis(ids_i[:, k], bonus_pos[:, None], axis=-1)

    packet = mx.concatenate([m_arr.astype(mx.int32), d, res_samples, bonus_tok], axis=1)

    # --- Zero-sync piggybacked telemetry (pure GPU, ~4 us, 0 extra syncs!) ---
    # 1. Exact Rao-Blackwellized per-step overlap: alpha_j = sum_x min(p_j(x), q_j(x))
    alpha_step = mx.clip(mx.sum(mx.minimum(p_sup, q_sup), axis=-1), 0.0, 1.0)  # (B, K)
    # On-path steps are j <= min(m, K - 1) (all accepted steps + first rejection)
    last_on_path = mx.minimum(m_arr, k - 1)  # (B, 1)
    on_path_mask = mx.arange(k)[None, :] <= last_on_path  # (B, K)
    on_path_count = mx.maximum(
        mx.sum(on_path_mask.astype(mx.float32), axis=-1), 1.0
    )  # (B,)
    alpha_rb = mx.sum(mx.where(on_path_mask, alpha_step, 0.0), axis=-1) / on_path_count
    alpha_last = mx.take_along_axis(alpha_step, last_on_path, axis=-1).squeeze(-1)

    # 2. Frontier target peak probability & exact surviving support at position m
    frontier_idx = m_arr[:, :, None]  # (B, 1, 1) in [0, K]
    frontier_ids = mx.take_along_axis(ids_i, frontier_idx, axis=1).squeeze(1)  # (B, S)
    frontier_logp = mx.take_along_axis(
        logp.astype(mx.float32), frontier_idx, axis=1
    ).squeeze(1)
    frontier_valid = frontier_ids >= 0
    frontier_p = mx.where(frontier_valid, mx.exp(frontier_logp), 0.0)
    frontier_pmax = mx.clip(mx.max(frontier_p, axis=-1), 0.0, 1.0)  # (B,)
    frontier_supp = mx.maximum(
        mx.sum(frontier_valid.astype(mx.int32), axis=-1), 1
    )  # (B,)

    telemetry = mx.stack(
        [
            mx.round(alpha_rb * _BP_SCALE).astype(mx.int32),
            mx.round(alpha_last * _BP_SCALE).astype(mx.int32),
            mx.round(frontier_pmax * _BP_SCALE).astype(mx.int32),
            frontier_supp.astype(mx.int32),
        ],
        axis=-1,
    )  # (B, 4)

    return packet, telemetry


# W18-HEAD-BMAX: Static per-K mx.compile slots for verify_stochastic_minp_with_telemetry
# (eliminates ~15 eager wrapper ops & redundant mx.stack/contiguous copies, plus skips
# _MINP_STAGE1_SOURCE completely whenever precomputed_bmax is supplied & top_p_on == 0!).
_COMPILED_VERIFY_MINP_SLOTS: dict[tuple[Any, ...], list[Any]] = {}
_COMPILE_VERIFY_MINP_STATS: dict[str, int] = {
    "warmup_calls": 0,
    "trace_calls": 0,
    "compiled_calls": 0,
    "fallback_calls": 0,
    "bmax_fast_calls": 0,
}


def verify_stochastic_minp_with_telemetry(
    sampler: Any,
    raw_logits: mx.array,
    drafts: mx.array,
    draft_accept_lps: Any,
    *,
    cap: int = _MINP_DEFAULT_CAP,
    limit: Optional[mx.array] = None,
    precomputed_bmax: Optional[mx.array] = None,
) -> mx.array:
    """Single-row 1-pass ``min_p`` verify packet + ``exact`` + 4 telemetry ints.

    W18-HEAD-BMAX: Compiles ``(optional Stage1 ->) Stage2 -> exact -> fused verify+telemetry
    -> concat`` into 1 static per-``K`` ``mx.compile`` tape on GPU (passes fresh ``u_rand``
    and cached ``row_params`` as runtime inputs -> **0.0000** target distribution bias!).
    When ``precomputed_bmax`` is provided from ``lm_head`` and ``top_p`` is off, deletes
    ``_MINP_STAGE1_SOURCE`` completely (-2.1..6.3 MB FP32 logit re-read + -1 dispatch!).

    Layout (length ``2*K + 7``, single ``int32`` readback -> 0 extra syncs):
    ``[m, d_0..d_{K-1}, res_0..res_{K-1}, bonus, exact,
       alpha_rb_bp, alpha_last_bp, frontier_pmax_bp, frontier_supp]``
    """
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    temp = float(getattr(sampler, "temp", 1.0) or 1.0)
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    min_keep = int(getattr(sampler, "min_tokens_to_keep", 1) or 1)

    if (
        limit is None
        and _hot_env().get("compile_verify_minp", True)
        and mx.default_device() == mx.gpu
        and raw_logits.ndim == 2
        and drafts.ndim == 1
        and temp > 0.0
        and 0.0 < min_p <= 1.0
        and 1 <= int(cap) <= 256
        and hasattr(draft_accept_lps, "ids")
        and hasattr(draft_accept_lps, "logq")
    ):
        k = int(drafts.shape[0])
        rows, vocab = int(raw_logits.shape[0]), int(raw_logits.shape[1])
        m_dim = int(draft_accept_lps.ids.shape[-1])
        if (
            1 <= k <= 8
            and rows == k + 1
            and 1 <= vocab <= _MINP_MAX_VOCAB
            and 1 <= m_dim <= 256
            and int(draft_accept_lps.ids.shape[0]) >= k
            and raw_logits.dtype in (mx.float32, mx.bfloat16, mx.float16)
        ):
            top_p_on = 1 if (0.0 < top_p < 1.0) else 0
            top_k_on = 1 if (0 < top_k < vocab) else 0
            log_min_p = 0.0 if min_p >= 1.0 else math.log(min_p)
            inv_temp = 1.0 / temp
            n_blk = (vocab + _MINP_BLOCK_SIZE - 1) // _MINP_BLOCK_SIZE
            n_tg_x = (n_blk + 7) // 8

            # Validate optional precomputed_bmax geometry (only skips Stage 1 when top_p_on == 0)
            bmax_g = 0
            bm_in: Optional[mx.array] = None
            if top_p_on == 0 and precomputed_bmax is not None and precomputed_bmax.ndim >= 1:
                b_cols = int(precomputed_bmax.shape[-1])
                if (
                    b_cols >= n_blk
                    and (b_cols % n_blk) == 0
                    and int(precomputed_bmax.size) == rows * b_cols
                ):
                    bmax_g = b_cols // n_blk
                    bm_in = precomputed_bmax
                    _COMPILE_VERIFY_MINP_STATS["bmax_fast_calls"] += 1

            has_bmax = bm_in is not None
            row_params = _get_cached_minp_row_params(
                1, log_min_p, inv_temp, top_p, top_k if top_k_on else 0
            )[0]
            q_ids = draft_accept_lps.ids[:k]
            q_lp = draft_accept_lps.logq[:k]
            u_rand = mx.random.uniform(shape=(2 * k + 1,), dtype=mx.float32)

            k1, _k2 = _get_minp_kernels()
            s2vp = _get_minp_stage2_verify_pack_kernel()
            dummy_blse = _get_dummy_blse_f32()
            cap_i = int(cap)
            out_len = 2 * k + 7

            def _exec_no_bmax(
                lg_in: mx.array,
                d_in: mx.array,
                qi_in: mx.array,
                ql_in: mx.array,
                p_in: mx.array,
                u_in: mx.array,
            ) -> mx.array:
                flat = mx.contiguous(lg_in)
                bmax, blse = k1(
                    inputs=[flat],
                    template=[("V", vocab), ("COMPUTE_LSE", top_p_on)],
                    grid=(n_tg_x * 256, rows, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(rows, n_blk), (rows, n_blk)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                d_i32 = mx.contiguous(
                    d_in if d_in.dtype == mx.int32 else d_in.astype(mx.int32)
                )
                qi_c = mx.contiguous(
                    qi_in if qi_in.dtype == mx.int32 else qi_in.astype(mx.int32)
                )
                ql_c = mx.contiguous(
                    ql_in if ql_in.dtype == mx.float32 else ql_in.astype(mx.float32)
                )
                return s2vp(
                    inputs=[flat, bmax, blse, p_in, d_i32, qi_c, ql_c, u_in],
                    template=[
                        ("V", vocab),
                        ("K", k),
                        ("M", m_dim),
                        ("CAP", cap_i),
                        ("MIN_KEEP", min_keep),
                        ("TOP_P_ON", top_p_on),
                        ("TOP_K_ON", top_k_on),
                        ("PURE_TOPP_MODE", 0),
                        ("BMAX_G", 1),
                    ],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(out_len,)],
                    output_dtypes=[mx.int32],
                )[0]

            def _exec_with_bmax(
                lg_in: mx.array,
                bmax_raw: mx.array,
                d_in: mx.array,
                qi_in: mx.array,
                ql_in: mx.array,
                p_in: mx.array,
                u_in: mx.array,
            ) -> mx.array:
                flat = mx.contiguous(lg_in)
                bm = bmax_raw.reshape(rows, n_blk * bmax_g)
                if bm.dtype != mx.float32:
                    bm = bm.astype(mx.float32)
                if bmax_g in (1, 2, 4):
                    bmax_g_tpl = bmax_g
                else:
                    bm = mx.max(bm.reshape(rows, n_blk, bmax_g), axis=-1)
                    bmax_g_tpl = 1
                bm = mx.contiguous(bm)
                d_i32 = mx.contiguous(
                    d_in if d_in.dtype == mx.int32 else d_in.astype(mx.int32)
                )
                qi_c = mx.contiguous(
                    qi_in if qi_in.dtype == mx.int32 else qi_in.astype(mx.int32)
                )
                ql_c = mx.contiguous(
                    ql_in if ql_in.dtype == mx.float32 else ql_in.astype(mx.float32)
                )
                return s2vp(
                    inputs=[flat, bm, dummy_blse, p_in, d_i32, qi_c, ql_c, u_in],
                    template=[
                        ("V", vocab),
                        ("K", k),
                        ("M", m_dim),
                        ("CAP", cap_i),
                        ("MIN_KEEP", min_keep),
                        ("TOP_P_ON", 0),
                        ("TOP_K_ON", top_k_on),
                        ("PURE_TOPP_MODE", 0),
                        ("BMAX_G", bmax_g_tpl),
                    ],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(out_len,)],
                    output_dtypes=[mx.int32],
                )[0]

            key = (
                k,
                vocab,
                m_dim,
                cap_i,
                top_p_on,
                top_k_on,
                min_keep,
                raw_logits.dtype,
                drafts.dtype,
                q_ids.dtype,
                q_lp.dtype,
                has_bmax,
                bmax_g,
                bm_in.dtype if bm_in is not None else None,
            )
            slot = _COMPILED_VERIFY_MINP_SLOTS.get(key)
            if slot is None:
                slot = [0, None]
                _COMPILED_VERIFY_MINP_SLOTS[key] = slot

            if has_bmax:
                _MINP_BMAX_STATS["stage1_skipped"] += 1
                args: tuple[Any, ...] = (
                    raw_logits,
                    bm_in,
                    drafts,
                    q_ids,
                    q_lp,
                    row_params,
                    u_rand,
                )
                body_fn: Any = _exec_with_bmax
            else:
                _MINP_BMAX_STATS["stage1_ran"] += 1
                args = (raw_logits, drafts, q_ids, q_lp, row_params, u_rand)
                body_fn = _exec_no_bmax

            st = slot[0]
            if st == 0:
                _COMPILE_VERIFY_MINP_STATS["warmup_calls"] += 1
                out = body_fn(*args)
                slot[1] = mx.compile(body_fn)
                slot[0] = 1
                return out
            if st in (1, 2) and slot[1] is not None:
                try:
                    out = slot[1](*args)
                    if st == 1:
                        slot[0] = 2
                        _COMPILE_VERIFY_MINP_STATS["trace_calls"] += 1
                    else:
                        _COMPILE_VERIFY_MINP_STATS["compiled_calls"] += 1
                    return out
                except Exception:
                    slot[0] = -1
                    slot[1] = None
                    _COMPILE_VERIFY_MINP_STATS["fallback_calls"] += 1

    ids, logp, _, exact = minp_sparse_support(
        raw_logits,
        min_p=min_p,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_tokens_to_keep=min_keep,
        cap=cap,
        precomputed_bmax=precomputed_bmax,
    )
    packet, telemetry = _compute_sparse_verify_and_telemetry_batch(
        ids[None], logp[None], drafts[None], [draft_accept_lps], limit=limit
    )
    return mx.concatenate(
        [packet[0], exact.astype(mx.int32).reshape(1), telemetry[0]], axis=0
    )


def verify_stochastic_topp_with_telemetry(
    sampler: Any,
    raw_logits: mx.array,
    drafts: mx.array,
    draft_accept_lps: Any,
    *,
    cap: int = _MINP_DEFAULT_CAP,
) -> Optional[mx.array]:
    """W19-MTP-TOPP: Exact 0.0000-bias 2-dispatch compiled Metal pure-``top_p`` verifier + telemetry.

    Targets ``stochastic_coding`` (``t=0.6, top_p=0.95, min_p=0.0``), where C19 forensic audit
    found ``MTP[234]`` & all 15 coding turns paying +3.3..5.5 ms/cycle in ``presubmit_next_verify``
    via dense ``combined_lp + _nucleus_support_core + extract_dense_verify_telemetry``.

    Exactness Theorem: extracts ``S = {i : p_i >= p_floor}`` using ``k1(COMPUTE_LSE=1)``'s exact
    ``log_z_full``. Whenever ``|S| <= cap`` AND ``sum_{i in S} p_i >= top_p + 1e-4``, 100% of the
    tie-preserving ``apply_top_p`` nucleus is certified inside ``S``; otherwise sets ``exact = 0``
    so ``_settled_verify`` transparently runs an exact dense redraw (**0.0000 bias**!).

    Returns ``None`` if ineligible (caller falls back cleanly to dense ``verify_stochastic_fn``).
    """
    temp = float(getattr(sampler, "temp", 1.0) or 1.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    min_keep = int(getattr(sampler, "min_tokens_to_keep", 1) or 1)

    if not (
        mx.default_device() == mx.gpu
        and raw_logits.ndim == 2
        and drafts.ndim == 1
        and temp > 0.0
        and min_p <= 0.0
        and 0.0 < top_p < 1.0
        and 1 <= int(cap) <= 256
        and hasattr(draft_accept_lps, "ids")
        and hasattr(draft_accept_lps, "logq")
    ):
        return None

    k = int(drafts.shape[0])
    rows, vocab = int(raw_logits.shape[0]), int(raw_logits.shape[1])
    m_dim = int(draft_accept_lps.ids.shape[-1])
    if not (
        1 <= k <= 8
        and rows == k + 1
        and 1 <= vocab <= _MINP_MAX_VOCAB
        and 1 <= m_dim <= 256
        and int(draft_accept_lps.ids.shape[0]) >= k
        and raw_logits.dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        return None

    top_k_on = 1 if (0 < top_k < vocab) else 0
    # Adaptive probability floor: 0.0005 at top_p=0.95 captures >= top_p mass in <= 256 tokens
    # even on broader coding/reasoning tails (by pigeonhole, missing >=5% below 0.0005 requires >=100
    # extra tail tokens -> genuinely flat distribution that should trigger exact=0 dense redraw!).
    p_floor = min(0.0005, max(1e-5, (1.0 - top_p) / 100.0))
    log_p_floor = math.log(p_floor)
    inv_temp = 1.0 / temp
    n_blk = (vocab + _MINP_BLOCK_SIZE - 1) // _MINP_BLOCK_SIZE
    n_tg_x = (n_blk + 7) // 8
    cap_i = int(cap)
    out_len = 2 * k + 7

    row_params = _get_cached_minp_row_params(
        1, log_p_floor, inv_temp, top_p, top_k if top_k_on else 0
    )[0]
    q_ids = draft_accept_lps.ids[:k]
    q_lp = draft_accept_lps.logq[:k]
    u_rand = mx.random.uniform(shape=(2 * k + 1,), dtype=mx.float32)

    k1, _ = _get_minp_kernels()
    s2vp = _get_minp_stage2_verify_pack_kernel()

    def _exec_topp(
        lg_in: mx.array,
        d_in: mx.array,
        qi_in: mx.array,
        ql_in: mx.array,
        p_in: mx.array,
        u_in: mx.array,
    ) -> mx.array:
        flat = mx.contiguous(lg_in)
        bmax, blse = k1(
            inputs=[flat],
            template=[("V", vocab), ("COMPUTE_LSE", 1)],
            grid=(n_tg_x * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_blk), (rows, n_blk)],
            output_dtypes=[mx.float32, mx.float32],
        )
        d_i32 = mx.contiguous(d_in if d_in.dtype == mx.int32 else d_in.astype(mx.int32))
        qi_c = mx.contiguous(qi_in if qi_in.dtype == mx.int32 else qi_in.astype(mx.int32))
        ql_c = mx.contiguous(ql_in if ql_in.dtype == mx.float32 else ql_in.astype(mx.float32))
        return s2vp(
            inputs=[flat, bmax, blse, p_in, d_i32, qi_c, ql_c, u_in],
            template=[
                ("V", vocab),
                ("K", k),
                ("M", m_dim),
                ("CAP", cap_i),
                ("MIN_KEEP", min_keep),
                ("TOP_P_ON", 1),
                ("TOP_K_ON", top_k_on),
                ("PURE_TOPP_MODE", 1),
                ("BMAX_G", 1),
            ],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(out_len,)],
            output_dtypes=[mx.int32],
        )[0]

    args = (raw_logits, drafts, q_ids, q_lp, row_params, u_rand)
    if not _hot_env().get("compile_verify_minp", True):
        return _exec_topp(*args)

    key = (
        "topp",
        k,
        vocab,
        m_dim,
        cap_i,
        top_k_on,
        min_keep,
        raw_logits.dtype,
        drafts.dtype,
        q_ids.dtype,
        q_lp.dtype,
    )
    slot = _COMPILED_VERIFY_MINP_SLOTS.get(key)
    if slot is None:
        slot = [0, None]
        _COMPILED_VERIFY_MINP_SLOTS[key] = slot

    st = slot[0]
    if st == 0:
        _COMPILE_VERIFY_MINP_STATS["warmup_calls"] += 1
        out = _exec_topp(*args)
        slot[1] = mx.compile(_exec_topp)
        slot[0] = 1
        return out
    if st in (1, 2) and slot[1] is not None:
        try:
            out = slot[1](*args)
            if st == 1:
                slot[0] = 2
                _COMPILE_VERIFY_MINP_STATS["trace_calls"] += 1
            else:
                _COMPILE_VERIFY_MINP_STATS["compiled_calls"] += 1
            return out
        except Exception:
            slot[0] = -1
            slot[1] = None
            _COMPILE_VERIFY_MINP_STATS["fallback_calls"] += 1
    return _exec_topp(*args)


def verify_stochastic_minp_batch_with_telemetry(
    samplers: Sequence[Any],
    raw_logits: mx.array,
    drafts: mx.array,
    draft_accept_lps_list: Sequence[Any],
    *,
    cap: int = _MINP_DEFAULT_CAP,
    precomputed_bmax: Optional[mx.array] = None,
) -> mx.array:
    """Batched 1-pass ``min_p`` verify packets ``(B, 2*K + 7)`` with telemetry."""
    ids, logp, _, exact_b = minp_sparse_support_batch(
        raw_logits, samplers, cap=cap, precomputed_bmax=precomputed_bmax
    )
    packet, telemetry = _compute_sparse_verify_and_telemetry_batch(
        ids, logp, drafts, draft_accept_lps_list
    )
    return mx.concatenate(
        [packet, exact_b.astype(mx.int32)[:, None], telemetry], axis=1
    )


def verify_greedy_with_telemetry(
    raw_logits: mx.array,
    drafts: mx.array,
    *,
    ref_min_p: float = 0.005,
) -> mx.array:
    """Greedy (temp=0) single-row verify packet + 4 telemetry ints in 1 sync.

    Layout (length ``K + 7``):
    ``[m, top1_0..top1_K, exact=1, alpha_rb_bp, alpha_last_bp, frontier_pmax_bp, frontier_supp]``
    """
    k = int(drafts.shape[0])
    d = drafts.astype(mx.int32)
    top1 = mx.argmax(raw_logits, axis=-1).astype(mx.int32)  # (K+1,)
    matches = top1[:k] == d
    m_arr = mx.cumprod(matches.astype(mx.int32), axis=0).sum().reshape(1)

    if (
        mx.default_device() == mx.gpu
        and raw_logits.ndim == 2
        and 1 <= k <= 8
        and int(raw_logits.shape[0]) >= k + 1
        and int(raw_logits.shape[1]) > 0
        and raw_logits.dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        tel4 = _dense_verify_telemetry_metal(
            raw_logits,
            m_arr,
            k,
            scale=1.0,
            log_ref_min_p=math.log(max(ref_min_p, 1e-6)),
            full_z=True,
        )
        telemetry = mx.concatenate([mx.array([1], dtype=mx.int32), tel4], axis=0)
        return mx.concatenate([m_arr.astype(mx.int32), top1, telemetry], axis=0)

    logits_f32 = raw_logits.astype(mx.float32)  # (K+1, V)
    # On-path acceptance rate (greedy: exact 1/0 match on steps 0..min(m, k-1))
    last_on_path = mx.minimum(m_arr, k - 1)
    on_path = mx.arange(k) <= last_on_path
    alpha_rb = mx.sum(mx.where(on_path, matches.astype(mx.float32), 0.0)) / mx.maximum(
        mx.sum(on_path.astype(mx.float32)), 1.0
    )
    alpha_last = mx.take(matches.astype(mx.float32), last_on_path).squeeze(0)

    # Frontier row peak probability & effective support under reference min_p
    frontier_logits = mx.take(logits_f32, m_arr, axis=0).squeeze(0)  # (V,)
    lmax = mx.max(frontier_logits)
    lse = lmax + mx.log(mx.sum(mx.exp(frontier_logits - lmax)))
    frontier_pmax = mx.clip(mx.exp(lmax - lse), 0.0, 1.0)
    thresh = lmax + math.log(max(ref_min_p, 1e-6))
    frontier_supp = mx.maximum(
        mx.sum((frontier_logits >= thresh).astype(mx.int32)), 1
    )

    telemetry = mx.stack(
        [
            mx.array(1, dtype=mx.int32),  # exact=1
            mx.round(alpha_rb * _BP_SCALE).astype(mx.int32),
            mx.round(alpha_last * _BP_SCALE).astype(mx.int32),
            mx.round(frontier_pmax * _BP_SCALE).astype(mx.int32),
            frontier_supp.astype(mx.int32),
        ]
    )
    return mx.concatenate([m_arr.astype(mx.int32), top1, telemetry], axis=0)


def _extract_dense_verify_telemetry_ref(
    combined_lp: mx.array,
    m_arr: mx.array,
    k: int,
    draft_accept_lps: Any = None,
    *,
    temp: float = 1.0,
    ref_min_p: float = 0.005,
) -> mx.array:
    """Reference MLX implementation of `extract_dense_verify_telemetry` (CPU/fallback/tests)."""
    k_int = max(1, int(k))
    m_1d = m_arr.reshape(1).astype(mx.int32)
    lp_f32 = combined_lp.astype(mx.float32)  # (K+1, V)

    # 1. Frontier row m: filtered target peak probability & effective min_p support
    frontier_lp = mx.take(lp_f32, m_1d, axis=0).squeeze(0)  # (V,)
    scale = 1.0 / max(float(temp), 1e-6) if float(temp) > 0.0 else 1.0
    log_ref_min_p = math.log(max(ref_min_p, 1e-6))
    f_scaled = frontier_lp * scale
    f_max = mx.max(f_scaled)
    f_keep = f_scaled >= (f_max + log_ref_min_p)
    f_z = mx.maximum(mx.sum(mx.where(f_keep, mx.exp(f_scaled - f_max), 0.0)), 1.0)
    frontier_pmax = mx.clip(1.0 / f_z, 0.0, 1.0)
    frontier_supp = mx.maximum(mx.sum(f_keep.astype(mx.int32)), 1)

    # 2. On-path Rao-Blackwell overlap (if sparse draft q available) or exact accepted match
    last_on_path = mx.minimum(m_1d, k_int - 1)
    on_path = mx.arange(k_int) <= last_on_path
    if (
        float(temp) > 0.0
        and draft_accept_lps is not None
        and hasattr(draft_accept_lps, "ids")
        and hasattr(draft_accept_lps, "logq")
    ):
        q_ids = draft_accept_lps.ids[:k_int].astype(mx.int32)  # (K, M)
        q_lp = draft_accept_lps.logq[:k_int].astype(mx.float32)  # (K, M)
        valid_q = q_ids >= 0
        safe_ids = mx.maximum(q_ids, 0)
        lp_k = lp_f32[:k_int] * scale
        lmax_k = mx.max(lp_k, axis=-1, keepdims=True)
        k_thresh = lmax_k + log_ref_min_p
        k_keep = lp_k >= k_thresh
        k_z = mx.maximum(
            mx.sum(mx.where(k_keep, mx.exp(lp_k - lmax_k), 0.0), axis=-1, keepdims=True),
            1.0,
        )
        p_raw = mx.take_along_axis(lp_k, safe_ids, axis=-1)
        p_at_q = mx.where(
            valid_q & (p_raw >= k_thresh),
            mx.exp(p_raw - lmax_k) / k_z,
            0.0,
        )
        q_probs = mx.where(valid_q, mx.exp(q_lp), 0.0)
        alpha_step = mx.clip(mx.sum(mx.minimum(p_at_q, q_probs), axis=-1), 0.0, 1.0)
    else:
        alpha_step = (mx.arange(k_int) < m_1d).astype(mx.float32)

    alpha_rb = mx.sum(mx.where(on_path, alpha_step, 0.0)) / mx.maximum(
        mx.sum(on_path.astype(mx.float32)), 1.0
    )
    alpha_last = mx.take(alpha_step, last_on_path).squeeze(0)

    return mx.stack(
        [
            mx.round(alpha_rb * _BP_SCALE).astype(mx.int32),
            mx.round(alpha_last * _BP_SCALE).astype(mx.int32),
            mx.round(frontier_pmax * _BP_SCALE).astype(mx.int32),
            frontier_supp.astype(mx.int32),
        ]
    )


def extract_dense_verify_telemetry(
    combined_lp: mx.array,
    m_arr: mx.array,
    k: int,
    draft_accept_lps: Any = None,
    *,
    temp: float = 1.0,
    ref_min_p: float = 0.005,
) -> mx.array:
    """Zero-sync 4-int telemetry ``[alpha_rb_bp, alpha_last_bp, frontier_pmax_bp, frontier_supp]``
    for non-``min_p`` stochastic (e.g. ``t=0.6, top_p=0.95``) and greedy (``t=0.0``) paths.

    Wave 14 (`W14-MTP-2b`): Dispatches tile-max-pruned 3-kernel Metal reduction on GPU
    (zero fp32 cast copy, skips rejected rows `r > m`, exits early on ~85-99% of Pass-2
    tiles via `tile_max < thresh` -> ~9x less DRAM traffic vs MLX ops, <= 1 bp exact!).
    """
    k_int = max(1, int(k))
    if (
        mx.default_device() == mx.gpu
        and combined_lp.ndim == 2
        and 1 <= k_int <= 8
        and int(combined_lp.shape[0]) >= k_int + 1
        and int(combined_lp.shape[1]) > 0
        and combined_lp.dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        scale = 1.0 / max(float(temp), 1e-6) if float(temp) > 0.0 else 1.0
        log_ref_min_p = math.log(max(ref_min_p, 1e-6))
        q_ids = None
        q_logq = None
        if (
            float(temp) > 0.0
            and draft_accept_lps is not None
            and hasattr(draft_accept_lps, "ids")
            and hasattr(draft_accept_lps, "logq")
        ):
            qi = draft_accept_lps.ids
            ql = draft_accept_lps.logq
            if (
                qi.ndim == 2
                and ql.ndim == 2
                and int(qi.shape[0]) >= k_int
                and int(ql.shape[0]) >= k_int
                and int(qi.shape[1]) > 0
                and int(qi.shape[1]) == int(ql.shape[1])
            ):
                q_ids = qi
                q_logq = ql
        return _dense_verify_telemetry_metal(
            combined_lp,
            m_arr,
            k_int,
            scale=scale,
            log_ref_min_p=log_ref_min_p,
            q_ids=q_ids,
            q_logq=q_logq,
            full_z=False,
        )

    return _extract_dense_verify_telemetry_ref(
        combined_lp,
        m_arr,
        k,
        draft_accept_lps,
        temp=temp,
        ref_min_p=ref_min_p,
    )


def unpack_trailing_telemetry(
    packet: Sequence[int], *, exact: bool = True
) -> tuple[list[int], VerifyTelemetry]:
    """Pop the trailing 4 telemetry ints from ANY verify packet (dense or greedy)."""
    if len(packet) < _TELEMETRY_FIELDS:
        raise ValueError(f"Packet too short for telemetry: len={len(packet)}")
    base = [int(x) for x in packet[:-_TELEMETRY_FIELDS]]
    alpha_rb_bp, alpha_last_bp, pmax_bp, supp = (int(x) for x in packet[-4:])
    tel = VerifyTelemetry(
        exact=bool(exact),
        alpha_rb=min(1.0, max(0.0, alpha_rb_bp / _BP_SCALE)),
        alpha_last=min(1.0, max(0.0, alpha_last_bp / _BP_SCALE)),
        frontier_pmax=min(1.0, max(0.0, pmax_bp / _BP_SCALE)),
        frontier_supp=max(1, supp),
    )
    return base, tel


def unpack_verify_telemetry(
    packet: Sequence[int], k: int
) -> tuple[list[int], VerifyTelemetry]:
    """Split a ``2*K + 7`` stochastic verify packet into ``(base_packet, VerifyTelemetry)``.

    ``base_packet`` has exact length ``2*K + 3`` =
    ``[m, d_0..d_{K-1}, res_0..res_{K-1}, bonus, exact]``, directly compatible
    with ``batch_generator._settled_verify``.
    """
    expected_len = 2 * int(k) + 3 + _TELEMETRY_FIELDS
    if len(packet) != expected_len:
        raise ValueError(
            f"Expected verify packet of length {expected_len} for k={k}, got {len(packet)}"
        )
    base = [int(x) for x in packet[: 2 * int(k) + 3]]
    exact = bool(base[-1])
    alpha_rb_bp, alpha_last_bp, pmax_bp, supp = (int(x) for x in packet[-4:])
    tel = VerifyTelemetry(
        exact=exact,
        alpha_rb=min(1.0, max(0.0, alpha_rb_bp / _BP_SCALE)),
        alpha_last=min(1.0, max(0.0, alpha_last_bp / _BP_SCALE)),
        frontier_pmax=min(1.0, max(0.0, pmax_bp / _BP_SCALE)),
        frontier_supp=max(1, supp),
    )
    return base, tel


# ---------------------------------------------------------------------------
# Confidence-Gated Rao-Blackwellized Adaptive Depth Controller (K = 1..5)
# ---------------------------------------------------------------------------


class M1MaxAdaptiveDepthController:
    """Drop-in ``batch_generator._DepthController`` lifting ``K = 3 -> 4/5`` safely.

    Combines:
    1. **Rao-Blackwellized acceptance tracking** (low-variance ``alpha_rb`` from
       the single verify packet -> reacts in 2-3 cycles to Prose <-> Code shifts).
    2. **Frontier entropy/confidence ceiling** (``frontier_pmax`` & ``frontier_supp``
       ensure high-entropy prose stays at ``K = 2..3`` and never wastes verify
       compute on ``K = 4..5``, while low-entropy code/JSON unlocks ``K = 4..5``).
    3. **Online M1 Max wall-clock throughput optimizer** (``E[tokens(d)] / t_est(d)``
       with asymmetric hysteresis: cautious ramp-up ``+1``/cycle, instant drop-down).

    100% ``F_t``-measurable: ``cur`` for Cycle ``t+1`` depends ONLY on Cycle ``<= t``
    committed telemetry/timings -> mathematically **0.0000** target distribution bias.
    """

    ALPHA_EMA = 0.35  # Fast Rao-Blackwell acceptance EMA (~2-3 cycle response)
    ALPHA_EMA_BINARY = 0.14  # Lower-variance EMA for binary greedy 0/1 telemetry (no whipsaw)
    P_SLOW_EMA = 0.08  # W16-MTP-1: Low-variance stationary per-position acceptance EMA
    P_SLOW_BLEND_MAX = 0.65  # Max stationary Kalman weight (0.0 immediately on >=0.16 regime shift)
    P_SLOW_SHIFT_LO = 0.08  # Stationary band where full P_SLOW_BLEND_MAX applies
    P_SLOW_SHIFT_SPAN = 0.08  # Linear fade-out span (0.08..0.16 -> 0-cycle lag on Prose<->Code shift!)
    P_SLOW_PRIOR_N0 = 3.0  # Empirical-Bayes shrinkage pseudo-count for low-n deeper j>=1 positions
    P_SLOW_MIN_CYCLES = 6  # Activate stationary blend after turn-start warmup
    P_SLOW_SNAP_EMA = 0.50  # Fast catch-up snap for _p_slow after 2 consecutive shifted cycles
    CONF_EMA = 0.40  # Fast frontier confidence/support EMA
    UNOBS_RELAX_BETA = 0.18  # Relax unobserved stale p[j] toward p_eff(j-1)*decay (half-life ~3.5 cyc)
    UNOBS_RELAX_BOOST = 0.25  # Faster recovery when p_eff(j-1)*decay jumped >= +0.15 above stale p[j]
    UNOBS_RELAX_BINARY = 0.08  # Gentler unobserved relaxation under binary greedy feedback
    UNOBS_CLIFF_BETA = 0.03  # Slow re-probe rate for confirmed structural j>=3 depth cliff
    TIME_TAU_MS = 450.0  # Wall-clock timing horizon (ms; symmetric alpha_up == alpha_down ~ 0.08)
    OUTLIER_CLAMP_RATIO = 1.65  # Winsorize >1.65x GC/page-fault spikes without damping bimodal slow cycles
    SPIKE_DAMP = 0.12  # Strong damping on clamped >1.65x spikes (< +0.7 ms shift)
    DOWN_EMA_FAST = 0.08  # Symmetric renewal-mean EMA (#275: eliminates -6.6ms p20(t[1]) bias on bimodal!)
    DOWN_EMA_SNAP = 0.50  # Snap ONLY on confirmed 2-cycle drop, prev>65ms cold spike, or was_stale_low_n
    MIN_DEPTH_GAP_MS = 2.0  # Physical monotonicity: t[d] <= t[d+1] - 2.0 ms
    MAX_DEPTH_STEP_MS = 20.0  # Max credible jump per extra depth above confirmed t[lo]
    STALE_DECAY_CYCLES = 30  # Decay stale low-n (<=6) unobserved t[d] toward floor
    STALE_DECAY_RATE = 0.15  # Per-cycle pull toward extrapolated floor once stale
    UNCONFIRMED_PROBE_INTERVAL = 4  # Re-probe anomalous 1-sample cold spike quickly
    ANCHOR_K1_PROBE_CYCLE = 3  # Fast 1-cycle local K=1 anchor probe when unmeasured
    LOW_N_REPROBE_INTERVAL = 12  # Fast 12-cycle re-probe for local low-n (<=4) >=+10ms deeper rivals (#275)
    STALE_PROBE_INTERVAL = 28  # Bounded-duty bidirectional refresh for stale competitive rivals
    STALE_PROBE_SCORE_RATIO = 0.96  # Only probe stale rival within 4% of cur score
    STALE_AGE_MS = 3000.0
    FLAT_CURVE_MARGINAL_MS = 6.5  # Track 2A zero-offload flat marginal threshold
    FLAT_CURVE_T1_MS = 52.0  # Track 2A zero-offload base t[1] threshold
    UP_HYSTERESIS = 1.02  # Require +2% modeled tok/s to increase depth
    DOWN_HYSTERESIS = 1.002  # Drop depth promptly for K>=3 -> K-1
    K2_DOWN_HYSTERESIS = 1.015  # Symmetric anti-churn hysteresis for K=2 -> K=1 on stochastic prose
    EXIT_STREAK = 8
    EXIT_CONFIRM = 4

    def __init__(
        self,
        max_depth: int = _DEFAULT_MAX_ADAPTIVE_DEPTH,
        *,
        base_depth: int = 3,
        min_depth: int = 1,
        prior_base_ms: float = 30.0,
        prior_marginal_ms: float = 5.5,
        exit_margin: float = 1.05,
        seed: Optional["M1MaxAdaptiveDepthController"] = None,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.min_depth = max(1, min(int(min_depth), self.max_depth))
        self.base_depth = max(self.min_depth, min(int(base_depth), self.max_depth))
        self.prior_base_ms = float(prior_base_ms)
        self.prior_marginal_ms = float(prior_marginal_ms)
        self.EXIT_MARGIN = max(1.0, float(exit_margin))

        # Start at safe K=3 (NOT K=5!) so high-entropy prose never pays a K=5 warmup tax.
        self.cur: int = self.base_depth
        self._warmup: list[int] = []  # Compatible with batch_generator._maybe_finish_mtp_reentry_probe
        self.observe_before_draft: bool = False

        # Per-position acceptance probabilities p[0..max_depth-1] + structural cliff counter (j>=3)
        self.p: list[Optional[float]] = [0.72] + [None] * (self.max_depth - 1)
        self._p_cliff_hits: list[int] = [0] * self.max_depth
        # W16-MTP-1: Low-variance stationary per-position tracker (eliminates MTP[164]-class
        # K=1 whipsaw and MTP[230] post-rejection p[1] censoring with 0-cycle shift lag!)
        self._p_slow: list[Optional[float]] = [0.72] + [None] * (self.max_depth - 1)
        self._p_slow_n: list[int] = [0] * self.max_depth
        self._p_shift_streak: int = 0
        self._p_shift_dir: int = 0
        self._last_tel_binary: bool = False
        # Fast Rao-Blackwellized regime estimators (log2 support = Hartley entropy bits
        # so Prose <-> Code transitions respond symmetrically in 2-3 cycles!)
        self.ema_alpha_rb: float = 0.72
        self.ema_alpha_last: float = 0.70
        self.ema_pmax: float = 0.45
        self._ema_log2_supp: float = math.log2(28.0)

        # Outlier-resistant online wall-clock timing estimates t[d] (ms)
        self.t: dict[int, float] = {}
        self.t_n: dict[int, int] = {}
        self._t_boot: dict[int, list[float]] = {}
        self._t_boot_inherited: set[int] = set()
        self._inherited_t: dict[int, float] = {}
        self._high_streak: dict[int, int] = {}
        self._last_high_ms: dict[int, float] = {}
        self._low_streak: dict[int, int] = {}
        self._last_low_ms: dict[int, float] = {}
        self.t_age: dict[int, float] = {}
        self.t_unobs_cycles: dict[int, int] = {}
        self._cycles_since_probe: int = 0
        self._pending_probe: Optional[int] = None
        # C12 #220 2-turn confirmed probe-ratio memory (t[d]/t[1], confirm_count):
        # Prevents Groundhog-Day re-probing K=2/K=3 on 57/87 Prose turns once 2 turns
        # agree on the hardware curve, while a 1-turn VM spike (count==1) ALWAYS re-probes!
        self._probed_ratio: dict[int, tuple[float, int]] = {}
        self._probed_anchor_t1: float = 0.0
        self._probed_turns: int = 0
        self.cycles: int = 0
        self.exit_streak: int = 0
        self._streak_spec: int = 0
        self._telemetry_applied_cycle: bool = False

        if seed is not None and isinstance(seed, M1MaxAdaptiveDepthController):
            self._adopt(seed)

    @property
    def ema_supp(self) -> float:
        """Geometric-mean effective support size ``2 ** ema_log2_supp``."""
        return float(2.0**self._ema_log2_supp)

    def _adopt(self, seed: "M1MaxAdaptiveDepthController") -> None:
        """Carry forward confirmed M1 Max per-depth timings (never 1-sample spikes or unmeasured deeper phantoms)."""
        eligible = [
            d
            for d in seed.t
            if d <= self.max_depth and seed.t_n.get(d, 0) >= 2
        ]
        if not eligible:
            return
        anchor = max(
            eligible,
            key=lambda d: (
                int(seed.t_age.get(d, 0.0) < self.STALE_AGE_MS),
                seed.t_n.get(d, 0),
                -d,
            ),
        )
        seed_depths: list[int] = []
        anchor_n = seed.t_n.get(anchor, 0)
        anchor_t = float(seed.t[anchor])
        for d in eligible:
            # C10 #187/#188 fix: NEVER carry forward an unmeasured (t_age == inf) deeper
            # depth (d > anchor) across turns! One transient VM spike at uid=142 otherwise
            # propagates phantom t[2]=t[1]+20ms (n=2) forever across 90+ subsequent turns.
            if d > anchor and seed.t_age.get(d, 0.0) == math.inf:
                continue
            v = float(seed.t[d])
            # #260 fix: NEVER carry forward an unconfirmed inherited-hold depth across
            # turns, and cap low-n (<=3) steep spikes above a confirmed anchor (n>=8)
            # instead of propagating a 1-turn +15..25ms Cycle-1/drain spike!
            if d > anchor and anchor_n >= 8:
                if d in seed._t_boot_inherited:
                    continue
                if seed.t_n.get(d, 0) <= 3:
                    v = min(v, anchor_t + 12.0 * (d - anchor))
            # C9 #169 defense-in-depth: never carry forward an upward-ratcheted
            # unmeasured lower depth across multi-turn 1K->4K->8K cache_audit sequences.
            if (
                d < anchor
                and seed.t_age.get(d, 0.0) == math.inf
                and d in seed._inherited_t
            ):
                v = min(v, float(seed._inherited_t[d]))
            self.t[d] = v
            self.t_n[d] = 2  # Allow immediate fast down-recovery on warm turn
            self.t_age[d] = math.inf
            self.t_unobs_cycles[d] = 0
            seed_depths.append(d)
        if seed_depths:
            self._enforce_monotonic_times(anchor_d=anchor)
            self._inherited_t = dict(self.t)
            self._t_boot_inherited = set(self.t)

        # Carry forward 2-turn confirmed local probe ratios (t[d] / t[1]) so expensive
        # persistent curves (e.g. C12 warm 37.7/53.8/66.4ms) stop paying wasted K=2/K=3
        # probe cycles on every Prose turn, without ever locking in a 1-turn VM spike!
        # #260 fix: require a confirmed t[1] anchor (n>=4) AND reject unconfirmed
        # inherited-hold depths (d in seed._t_boot_inherited) so 1-sample Cycle-1/drain
        # spikes can NEVER self-confirm into a 25-turn K=1 probe lockout!
        t1_seed = seed.t.get(1)
        if t1_seed is not None and t1_seed > 1.0:
            if (
                seed._probed_ratio
                and seed._probed_turns < 25
                and (
                    seed._probed_anchor_t1 <= 0.0
                    or abs(float(t1_seed) - seed._probed_anchor_t1) / seed._probed_anchor_t1
                    <= 0.15
                )
            ):
                self._probed_ratio = dict(seed._probed_ratio)
                self._probed_anchor_t1 = seed._probed_anchor_t1 or float(t1_seed)
                self._probed_turns = seed._probed_turns + 1
            if seed.t_n.get(1, 0) >= 4:
                for d, td in seed.t.items():
                    if (
                        d > 1
                        and d <= self.max_depth
                        and seed.t_age.get(d, math.inf) < math.inf
                        and d not in seed._t_boot_inherited
                    ):
                        r = float(td) / float(t1_seed)
                        if 1.0 <= r <= 2.2:
                            prev = self._probed_ratio.get(d)
                            if (
                                prev is not None
                                and abs(r - prev[0]) / max(1e-3, prev[0]) <= 0.20
                            ):
                                self._probed_ratio[d] = (
                                    0.5 * (prev[0] + r),
                                    min(4, prev[1] + 1),
                                )
                            else:
                                self._probed_ratio[d] = (r, 1)
                            self._probed_anchor_t1 = float(t1_seed)
                            self._probed_turns = 0

    # --- Outlier-resistant & anchor-driven monotonic timing model ----------

    def _is_stale_or_inherited(self, d: int) -> bool:
        return self.t_age.get(d, 0.0) >= self.STALE_AGE_MS

    def _local_depths(self) -> list[int]:
        """Depths >= 1 directly measured on THIS request (t_age < inf)."""
        return sorted(
            d for d in self.t if d >= 1 and self.t_age.get(d, 0.0) < math.inf
        )

    def _push_gap(self) -> float:
        """Slope floor used when pushing/pulling stale or inherited depths (never 2ms collapse)."""
        local = [
            d for d in self.t if d >= 1 and self.t_age.get(d, 0.0) < self.STALE_AGE_MS
        ]
        if len(local) >= 2:
            lo, hi = min(local), max(local)
            slope = (self.t[hi] - self.t[lo]) / (hi - lo)
            if slope > 0.0:
                return max(self.MIN_DEPTH_GAP_MS, min(self.MAX_DEPTH_STEP_MS, slope))
        return max(self.MIN_DEPTH_GAP_MS, self.prior_marginal_ms)

    def _reconcile_unmeasured_inherited(self) -> None:
        """Re-anchor still-unmeasured (t_age == inf) inherited depths to THIS request's curve.

        Fixes cross-context (1K <-> 8K) contamination:
        - Until >= 2 locally confirmed anchors (n >= 3, t_age < inf) exist: multiplicatively
          rescale unmeasured inherited depths by ``clamp(t[u] / inherited_t[u], 0.4, 2.5)``
          from the strongest local anchor ``u`` so stale ``t[4]`` moves with ``t[3]`` and
          never crushes ``t[3]`` downward (nor can half-blended n=2 samples extrapolate t[1]
          to absurdly low values!).
        - Once >= 2 locally confirmed anchors exist (or K=1 and K>=3 are both locally measured):
          linearly interpolate inside [lo, hi] and extrapolate outside with physical floor.
        """
        unmeasured = sorted(
            d for d in self.t if d >= 1 and self.t_age.get(d, 0.0) == math.inf
        )
        if not unmeasured:
            return
        local = self._local_depths()
        if not local:
            return
        local_confirmed = [d for d in local if self.t_n.get(d, 0) >= 3]
        # Allow immediate piecewise-linear fit once either >= 2 depths are confirmed (n>=3)
        # OR we bracket both ends locally (e.g. K=1 anchor probe + K=3 confirmed).
        use_linear = len(local_confirmed) >= 2 or (
            len(local) >= 2 and 1 in local and len(local_confirmed) >= 1
        )
        if not use_linear:
            u = max(local, key=lambda d: (self.t_n.get(d, 0), -d))
            base_u = self._inherited_t.get(u)
            if base_u is None or base_u <= 1e-3:
                return
            ratio = max(0.4, min(2.5, self.t[u] / base_u))
            for d in unmeasured:
                base_d = self._inherited_t.get(d)
                if base_d is not None and base_d > 0.0:
                    if d < u and ratio > 1.0:
                        # C9 #169 fix: verify batch size scales as (d + 1) vs (u + 1),
                        # so shallower unmeasured depths (t[1], t[2]) absorb only their
                        # physical batch share (d + 1)/(u + 1) of context growth (50% for
                        # t[1] vs t[3]: 37.6->42.8ms on 4K cache_audit, 30->47.1ms on 8K
                        # steep!) and NEVER inflate upward to 61-64ms!
                        share = (d + 1.0) / (u + 1.0)
                        eff_ratio = 1.0 + share * (ratio - 1.0)
                        self.t[d] = max(
                            1.0,
                            min(
                                base_d * eff_ratio,
                                self.t[u] - self._push_gap() * (u - d),
                            ),
                        )
                    else:
                        self.t[d] = max(1.0, base_d * ratio)
            return

        anchors = local_confirmed if len(local_confirmed) >= 2 else local
        lo_all, hi_all = anchors[0], anchors[-1]
        overall_slope = (self.t[hi_all] - self.t[lo_all]) / (hi_all - lo_all)
        overall_slope = max(
            self.MIN_DEPTH_GAP_MS, min(self.MAX_DEPTH_STEP_MS, overall_slope)
        )
        for d in unmeasured:
            if d < lo_all:
                val = self.t[lo_all] - overall_slope * (lo_all - d)
                # Physical floor: downward extrapolation must never collapse below
                # half of the lowest local anchor (or below proportionally scaled seed).
                floor = 0.5 * self.t[lo_all]
                base_d = self._inherited_t.get(d)
                base_lo = self._inherited_t.get(lo_all)
                if base_d and base_lo and base_lo > 0.0:
                    floor = max(floor, 0.70 * self.t[lo_all] * (base_d / base_lo))
                self.t[d] = max(1.0, floor, val)
            elif d > hi_all:
                # C11 #198 + #265 fix: do NOT blindly project a single odd-M=3 cliff
                # (anchors==[1,2]) linearly out to t[3]=63..74ms when true t[3] is ~48ms;
                # cap [1,2]-only upward extrapolation at 8.0 ms/depth while t_n[2]<=6
                # (stops u163 pushing unmeasured t[3] 49.8->63.1ms!), 12.0 ms/depth once confirmed.
                if lo_all == 1 and hi_all == 2:
                    cap_slope = 8.0 if self.t_n.get(2, 0) <= 6 else 12.0
                    up_slope = min(cap_slope, overall_slope)
                else:
                    up_slope = overall_slope
                self.t[d] = max(1.0, self.t[hi_all] + up_slope * (d - hi_all))
            else:
                l_d = max(x for x in anchors if x < d)
                r_d = min(x for x in anchors if x > d)
                frac = (d - l_d) / (r_d - l_d)
                self.t[d] = max(
                    1.0, self.t[l_d] + frac * (self.t[r_d] - self.t[l_d])
                )

    def _enforce_monotonic_times(self, anchor_d: Optional[int] = None) -> None:
        """Anchor-driven physical monotonicity ``t[d] <= t[d+1] - MIN_DEPTH_GAP_MS`` & jump caps.

        Fixes BOTH live failure modes simultaneously:
        1. **C7 #141 bug** (stale ``t[4]=66.1(n=2)`` crushing live ``t[3]=81.4(n=77)`` down
           to ``64.1`` and collapsing ``t_ms`` to 2ms spacing): freshly measured ``anchor_d``
           NEVER gets pulled down by stale/unconfirmed higher depths; instead stale higher
           depths are pushed UP by ``_push_gap()``!
        2. **C5 #117 soft-pressure poisoning** (``{1:77.5(n=2), 2:56.7(n=61), 3:98.2(n=4),
           4:83.0(n=2), 5:136.1(n=2)}``): a faster well-confirmed higher depth pulls poisoned
           lower depths DOWN, and unconfirmed upward jumps (``n <= 4``) above confirmed lower
           depths are capped to ``MAX_DEPTH_STEP_MS`` per depth.
        """
        spec_depths = sorted(d for d in self.t if d >= 1)
        if len(spec_depths) < 2:
            return

        if anchor_d is not None and anchor_d in self.t and anchor_d >= 1:
            anchor = anchor_d
        else:
            anchor = max(
                spec_depths,
                key=lambda d: (
                    int(not self._is_stale_or_inherited(d)),
                    self.t_n.get(d, 0),
                    -d,
                ),
            )

        # Step 1: If anchor itself is a weak unconfirmed spike (n <= 2) contradicted by a
        # strong locally fresh higher depth (n >= 3, fresh), cap anchor down & switch anchor.
        if self.t_n.get(anchor, 0) <= 2:
            for hi in spec_depths:
                if (
                    hi > anchor
                    and self.t_n.get(hi, 0) >= 3
                    and not self._is_stale_or_inherited(hi)
                ):
                    cap = max(1.0, self.t[hi] - self.MIN_DEPTH_GAP_MS * (hi - anchor))
                    if self.t[anchor] > cap:
                        self.t[anchor] = cap
                        anchor = hi
                    break

        # Step 1b (W15-MTP-1 #275): Symmetric guard! A weak/low-n higher probe (n <= 4,
        # e.g. a fast-mode K=2 sample at 31.7ms) MUST NEVER crush a much more strongly
        # confirmed lower depth (n >= max(5, 3*n_anchor), fresh, e.g. t[1] = 38.0ms n=90)!
        anchor_n = self.t_n.get(anchor, 0)
        if anchor_n <= 4:
            min_lo_n = max(5, 3 * anchor_n)
            for lo in reversed(spec_depths):
                if (
                    lo < anchor
                    and self.t_n.get(lo, 0) >= min_lo_n
                    and not self._is_stale_or_inherited(lo)
                ):
                    floor = self.t[lo] + self.MIN_DEPTH_GAP_MS * (anchor - lo)
                    if self.t[anchor] < floor:
                        anchor = lo
                    break

        # Step 2 (backward below anchor): faster anchor physically proves slower lower depths
        # were poisoned -> pull slower lower depths DOWN (NEVER pull lower depths UP!).
        below = [d for d in spec_depths if d <= anchor]
        for idx in range(len(below) - 2, -1, -1):
            d = below[idx]
            nxt = below[idx + 1]
            min_gap = self.MIN_DEPTH_GAP_MS * (nxt - d)
            if self.t[d] > self.t[nxt] - min_gap:
                gap = (
                    self._push_gap()
                    if self._is_stale_or_inherited(d)
                    else self.MIN_DEPTH_GAP_MS
                )
                self.t[d] = max(1.0, self.t[nxt] - gap * (nxt - d))

        # Step 3 (forward jump-cap): cap impossible upward spikes ONLY on unconfirmed/low-n
        # depths (n <= 4), NEVER clamping a confirmed anchor_d (n >= 3).
        for d in spec_depths:
            if d <= 1:
                continue
            if d == anchor and self.t_n.get(d, 0) >= 3:
                continue
            if self.t_n.get(d, 0) > 4:
                continue
            for lo in range(d - 1, 0, -1):
                if lo not in self.t:
                    continue
                lo_confirmed = (
                    self.t_n.get(lo, 0) >= 3 and not self._is_stale_or_inherited(lo)
                )
                lo_adj = lo == d - 1 and not self._is_stale_or_inherited(lo)
                if lo_confirmed or lo_adj:
                    max_cred = self.t[lo] + self.MAX_DEPTH_STEP_MS * (d - lo)
                    if self.t[d] > max_cred:
                        self.t[d] = max_cred
                    if lo_confirmed:
                        break

        # Step 4 (forward push-up above anchor): freshly measured anchor pushes stale/slower
        # higher depths UP (NEVER crushing anchor downward!).
        above = [d for d in spec_depths if d >= anchor]
        for idx in range(1, len(above)):
            prev_d = above[idx - 1]
            d = above[idx]
            min_gap = self.MIN_DEPTH_GAP_MS * (d - prev_d)
            if self.t[d] < self.t[prev_d] + min_gap:
                gap = (
                    self._push_gap()
                    if self._is_stale_or_inherited(d)
                    else self.MIN_DEPTH_GAP_MS
                )
                self.t[d] = self.t[prev_d] + gap * (d - prev_d)
                self.t_age[d] = max(self.t_age.get(d, 0.0), self.STALE_AGE_MS)

    def _decay_stale_times(self, used: int) -> None:
        """Gradually pull stale low-sample (n<=4) unobserved ``t[d]`` toward extrapolated floor."""
        if not self.t:
            return
        for d in list(self.t):
            if d == used:
                self.t_unobs_cycles[d] = 0
            else:
                self.t_unobs_cycles[d] = self.t_unobs_cycles.get(d, 0) + 1

        # Anchor on the most-sampled locally measured depth >= 1 (e.g. K=2 with n=61)
        spec_depths = [d for d in self.t if d >= 1]
        if not spec_depths:
            return
        anchor = max(
            spec_depths,
            key=lambda d: (
                int(not self._is_stale_or_inherited(d)),
                self.t_n.get(d, 0),
                -d,
            ),
        )
        if self.t_n.get(anchor, 0) < 3:
            return
        changed = False
        for d in spec_depths:
            if d <= anchor or d == used:
                continue
            if (
                self.t_n.get(d, 0) <= 6
                and self.t_unobs_cycles.get(d, 0) >= self.STALE_DECAY_CYCLES
            ):
                # Estimate true hardware slope from OTHER locally measured depths
                # (excluding suspect d) so genuine steep curves (46/62/81 ms) are NEVER
                # falsely crushed! However, if d is pinned at the +20ms MAX_DEPTH_STEP_MS
                # ceiling (C10 #187/#188 MTP[224] phantom lock), ignore unmeasured/low-n
                # phantoms so they cannot circularly shield each other at +20ms!
                pinned_at_cap = self.t[d] >= self.t[anchor] + (
                    self.MAX_DEPTH_STEP_MS - 1.0
                ) * (d - anchor)
                local_others = sorted(
                    x
                    for x in spec_depths
                    if x != d
                    and self.t_age.get(x, 0.0) < math.inf
                    and (not pinned_at_cap or self.t_n.get(x, 0) >= 5)
                )
                if len(local_others) >= 2:
                    others = local_others
                elif pinned_at_cap:
                    others = []
                else:
                    others = sorted(x for x in spec_depths if x != d)
                if len(others) >= 2:
                    lo_o, hi_o = others[0], others[-1]
                    slope_ref = (self.t[hi_o] - self.t[lo_o]) / (hi_o - lo_o)
                    slope_ref = max(
                        self.prior_marginal_ms,
                        min(self.MAX_DEPTH_STEP_MS, slope_ref),
                    )
                else:
                    slope_ref = min(12.0, max(self.prior_marginal_ms, 8.0))
                extrap = max(1.0, self.t[anchor] + slope_ref * (d - anchor))
                if self.t[d] > extrap * 1.08:
                    self.t[d] = (
                        1.0 - self.STALE_DECAY_RATE
                    ) * self.t[d] + self.STALE_DECAY_RATE * extrap
                    changed = True
        if changed:
            self._enforce_monotonic_times(anchor_d=anchor)

    def _update_time(self, used: int, cycle_ms: float) -> None:
        """Outlier-resistant, anchor-monotonic EWMA with median-of-3 bootstrap.

        Prevents cold-boot spikes (244 ms), soft-pressure non-monotonic poisoning, AND
        stale-seed cross-context clamping (C7 #141).
        """
        cycle_ms = max(0.0, float(cycle_ms))
        if cycle_ms <= 0.0 or not math.isfinite(cycle_ms):
            return

        prev = self.t.get(used)
        n_prev = self.t_n.get(used, 0)

        # Inherited seed sample (t_age == inf, 1st local sample):
        # - Faster sample (<= prev): snap down immediately to warm hardware floor.
        # - Small upward drift (<= 1.15 * prev): blend 50/50 for gentle thermal tracking.
        # - Large jump (> 1.15 * prev, e.g. C12 #222 Cycle-0 post-prefill drain OR a real
        #   1K->8K context shift): HOLD prev until Sample #2 confirms! Keeps ``used`` in
        #   ``_t_boot_inherited`` so Priority 2b/2c probes are NOT blocked and ``_adopt``
        #   never records ``_probed_ratio`` from a 1-sample spike, while a real 1K->8K
        #   shift (two agreeing samples) snaps cleanly on Sample #2!
        if (
            prev is not None
            and self.t_age.get(used) == math.inf
            and used not in self._t_boot
        ):
            if cycle_ms <= prev:
                self.t[used] = cycle_ms
            elif cycle_ms <= 1.15 * prev:
                self.t[used] = 0.50 * prev + 0.50 * cycle_ms
            else:
                self.t[used] = prev
            self.t_n[used] = 2
            self._t_boot[used] = [prev, cycle_ms]
            self._t_boot_inherited.add(used)
            self._high_streak[used] = 0
            self._low_streak[used] = 0
            self.t_age[used] = 0.0
            self.t_unobs_cycles[used] = 0
            self._reconcile_unmeasured_inherited()
            self._enforce_monotonic_times(anchor_d=used)
            return

        # Bootstrap phase (first 3 samples for this depth)
        if prev is None or n_prev == 0:
            self.t[used] = cycle_ms
            self.t_n[used] = 1
            self._t_boot[used] = [cycle_ms]
            self._t_boot_inherited.discard(used)
            self.t_age[used] = 0.0
            self.t_unobs_cycles[used] = 0
            self._reconcile_unmeasured_inherited()
            self._enforce_monotonic_times(anchor_d=used)
            return

        if n_prev < 3:
            boot = self._t_boot.setdefault(used, [prev])
            boot.append(cycle_ms)
            self.t_n[used] = n_prev + 1
            self.t_age[used] = 0.0
            self.t_unobs_cycles[used] = 0
            if len(boot) == 2:
                # Sample #2: physical hardware can't randomly beat its own floor,
                # so a much lower sample proves sample #1 was a cold spike -> snap down!
                if cycle_ms < prev:
                    self.t[used] = cycle_ms
                elif cycle_ms > self.OUTLIER_CLAMP_RATIO * prev:
                    # Sample #2 is an outlier spike -> reject it, keep sample #1
                    self.t[used] = prev
                else:
                    self.t[used] = 0.5 * (prev + cycle_ms)
            elif used in self._t_boot_inherited:
                # 2nd local sample on an inherited depth: boot = [inherited_prev, c1, c2].
                # If both local samples agree within 1.35x (e.g. 81ms & 81ms on 8K prompt),
                # snap immediately to local truth; otherwise median rejects a single spike!
                inh_prev, c1, c2 = boot[0], boot[1], boot[2]
                lo_c, hi_c = min(c1, c2), max(c1, c2)
                if c2 <= inh_prev:
                    self.t[used] = c2 if c1 > 1.35 * c2 else 0.5 * (c1 + c2)
                elif hi_c <= 1.35 * lo_c:
                    self.t[used] = 0.5 * (c1 + c2)
                else:
                    s = sorted((inh_prev, c1, c2))
                    self.t[used] = min(s[1], 2.0 * inh_prev)
                self._t_boot_inherited.discard(used)
            else:
                # Fresh depth Sample #3: median-of-first-3 (use min ONLY if 2 of first 3
                # were genuine >65ms cold-boot spikes like [244, 190, 44], never throwing away
                # normal bimodal slow samples [31.7, 45.3, 46.4] -> which crushed t[1]!)
                s = sorted(boot[:3])
                self.t[used] = s[0] if (s[1] > 65.0 and s[0] < 0.75 * s[1]) else s[1]
            self._reconcile_unmeasured_inherited()
            self._enforce_monotonic_times(anchor_d=used)
            return

        # Steady-state (n >= 3): W15-MTP-1 symmetric unbiased renewal-mean EMA (#275).
        # Renewal throughput E[tok]/E[T] requires unbiased mean E[T], NOT p20(T[1]) vs p75(T[2])!
        # Inside [0.55*prev, 2.0*prev], alpha_down == alpha_up == base_a (~0.08), while fast
        # downward snap ONLY fires on: (a) stale/re-probed low-n rivals (was_stale_low_n),
        # (b) cold-boot/offloaded prev > 65ms spikes, or (c) confirmed 2-cycle drops (_low_streak>=2).
        was_stale_low_n = (
            n_prev <= 6
            and (
                self.t_age.get(used, 0.0) >= self.STALE_AGE_MS
                or self.t_unobs_cycles.get(used, 0) >= self.STALE_PROBE_INTERVAL
                or (
                    n_prev <= 4
                    and self.t_unobs_cycles.get(used, 0) >= self.LOW_N_REPROBE_INTERVAL
                )
            )
        )
        self.t_n[used] = n_prev + 1
        self.t_age[used] = 0.0
        self.t_unobs_cycles[used] = 0
        base_a = 1.0 - math.exp(-cycle_ms / self.TIME_TAU_MS)
        if cycle_ms < prev:
            self._high_streak[used] = 0
            if cycle_ms < 0.78 * prev:
                prev_lo = self._last_low_ms.get(used, 0.0)
                lstreak = self._low_streak.get(used, 0) + 1
                self._low_streak[used] = lstreak
                self._last_low_ms[used] = cycle_ms
                confirmed_drop = (
                    lstreak >= 3
                    and prev_lo > 0.0
                    and max(prev_lo, cycle_ms) <= 1.25 * min(prev_lo, cycle_ms)
                )
            else:
                self._low_streak[used] = 0
                confirmed_drop = False

            if was_stale_low_n and cycle_ms < 0.92 * prev:
                a = 0.75
            elif (
                confirmed_drop
                or cycle_ms < 0.55 * prev
                or (prev > 65.0 and cycle_ms < 0.75 * prev)
            ):
                a = max(base_a, self.DOWN_EMA_SNAP)
            else:
                # Strictly symmetric renewal-mean EMA (alpha_down == alpha_up == base_a)
                # inside [0.55*prev, 1.65*prev] so bimodal latencies converge to true E[T]!
                a = base_a
            self.t[used] = (1.0 - a) * prev + a * cycle_ms
        elif cycle_ms > self.OUTLIER_CLAMP_RATIO * prev:
            self._low_streak[used] = 0
            prev_hi = self._last_high_ms.get(used, 0.0)
            streak = self._high_streak.get(used, 0) + 1
            self._high_streak[used] = streak
            self._last_high_ms[used] = cycle_ms
            if (
                streak >= 2
                and prev_hi > 0.0
                and max(prev_hi, cycle_ms) <= 1.45 * min(prev_hi, cycle_ms)
            ):
                # 2+ consistent consecutive high samples prove a real latency regime shift
                # (NOT a 1-cycle GC/page-fault spike) -> snap cleanly to new steady floor!
                self.t[used] = 0.45 * prev + 0.55 * cycle_ms
            else:
                # Single >2x spike: winsorize + strongly damp (< +1-2 ms shift)
                eff_ms = self.OUTLIER_CLAMP_RATIO * prev
                a = min(base_a, 0.25) * self.SPIKE_DAMP
                self.t[used] = (1.0 - a) * prev + a * eff_ms
        else:
            self._high_streak[used] = 0
            self._low_streak[used] = 0
            self.t[used] = (1.0 - base_a) * prev + base_a * cycle_ms
        self._reconcile_unmeasured_inherited()
        self._enforce_monotonic_times(anchor_d=used)

    def _confirmed_depths(self) -> list[int]:
        """Depths >= 1 with >= 2 samples (excluding unconfirmed 1-sample cold spikes)."""
        return sorted(d for d in self.t if d >= 1 and self.t_n.get(d, 0) >= 2)

    def _marginal_est(self) -> float:
        # Prefer depths locally measured on THIS request over stale inherited seeds!
        local_strong = sorted(
            d
            for d in self.t
            if d >= 1
            and self.t_n.get(d, 0) >= 3
            and self.t_age.get(d, 0.0) < math.inf
        )
        local_any = self._local_depths()
        strong = sorted(d for d in self.t if d >= 1 and self.t_n.get(d, 0) >= 3)
        if len(local_strong) >= 2:
            depths = local_strong
        elif len(local_any) >= 2:
            depths = local_any
        elif len(strong) >= 2:
            depths = strong
        else:
            depths = self._confirmed_depths()
        if len(depths) < 2:
            depths = sorted(d for d in self.t if d >= 1)
        if len(depths) >= 2:
            lo, hi = depths[0], depths[-1]
            slope = (self.t[hi] - self.t[lo]) / (hi - lo)
            if slope > 0.0:
                return max(self.MIN_DEPTH_GAP_MS, min(self.MAX_DEPTH_STEP_MS, slope))
        return self.prior_marginal_ms

    def _t_est_from_confirmed(self, d: int) -> Optional[float]:
        """Extrapolate t[d] from confirmed (n>=2) depths only, or None."""
        confirmed = self._confirmed_depths()
        if not confirmed:
            return None
        ref = min(confirmed, key=lambda x: abs(x - d))
        return max(1.0, self.t[ref] + self._marginal_est() * (d - ref))

    def _t_est(self, d: int) -> float:
        if d in self.t:
            val = self.t[d]
            # Guard against a single unconfirmed cold-boot spike (n==1) locking out depth d
            if self.t_n.get(d, 0) == 1:
                extrap = self._t_est_from_confirmed(d)
                if extrap is not None and val > extrap * self.OUTLIER_CLAMP_RATIO:
                    return extrap * 1.15
            return val
        if not self.t:
            return self.prior_base_ms + self.prior_marginal_ms * d
        if d == 0:
            return min(self.t.values())
        pr = self._probed_ratio.get(d)
        if pr is not None and pr[1] >= 2 and 1 in self.t:
            return max(1.0, self.t[1] * pr[0])
        confirmed = self._confirmed_depths()
        pool = confirmed if confirmed else list(self.t)
        ref = min(pool, key=lambda x: abs(x - d))
        return max(1.0, self.t[ref] + self._marginal_est() * (d - ref))

    def _is_flat_cost_curve(self) -> bool:
        """Return True on Zero-Offload Track 2A flat latency curves (t[1]~34ms, ~4.5-6ms/depth)."""
        return (
            self._marginal_est() <= self.FLAT_CURVE_MARGINAL_MS
            and self._t_est(1) <= self.FLAT_CURVE_T1_MS
        )

    # --- Acceptance & confidence gating ------------------------------------

    def _step_decay(self) -> float:
        """Confidence-informed geometric decay for unvisited deeper positions."""
        if self.ema_alpha_rb >= 0.90 and (self.ema_supp <= 12.0 or self.ema_pmax >= 0.72):
            return 0.98
        if self.ema_alpha_rb >= 0.80 and (self.ema_supp <= 24.0 or self.ema_pmax >= 0.55):
            return 0.95
        return 0.90

    def _stationarity_weight(self) -> float:
        """Continuous weight in ``[0, P_SLOW_BLEND_MAX]`` on low-variance ``_p_slow``.

        - Active ONLY for continuous stochastic telemetry (binary greedy already uses
          smooth ``ALPHA_EMA_BINARY = 0.14``), after turn-start warmup (``cycles >= 6``),
          and outside ultra-peaked code ramp-up (``ema_alpha_rb < 0.88``).
        - Apples-to-apples comparison ``|p[0] - _p_slow[0]|`` drops smoothly to ``0.0``
          the VERY cycle a genuine Prose <-> Code shift exceeds ``0.16`` (0-cycle lag!).
        """
        if (
            self._last_tel_binary
            or self.cycles < self.P_SLOW_MIN_CYCLES
            or self.ema_alpha_rb >= 0.88
            or self._p_slow[0] is None
            or self.p[0] is None
        ):
            return 0.0
        shift = abs(self.p[0] - self._p_slow[0])
        if shift <= self.P_SLOW_SHIFT_LO:
            return self.P_SLOW_BLEND_MAX
        if shift >= self.P_SLOW_SHIFT_LO + self.P_SLOW_SHIFT_SPAN:
            return 0.0
        return self.P_SLOW_BLEND_MAX * (
            1.0 - (shift - self.P_SLOW_SHIFT_LO) / self.P_SLOW_SHIFT_SPAN
        )

    def _p_slow_est(self, j: int) -> Optional[float]:
        """Empirical-Bayes shrunk low-variance estimate for position ``j``."""
        if self._p_slow[0] is None:
            return None
        decay = self._step_decay()
        cur = float(self._p_slow[0])
        for i in range(1, j + 1):
            prior_i = max(0.05, min(0.995, cur * decay))
            val_i = self._p_slow[i]
            n_i = self._p_slow_n[i]
            if val_i is None or n_i <= 0:
                cur = prior_i
            else:
                cur = (n_i * float(val_i) + self.P_SLOW_PRIOR_N0 * prior_i) / (
                    n_i + self.P_SLOW_PRIOR_N0
                )
        return max(0.05, min(0.995, cur))

    def _p_eff(self, j: int) -> float:
        decay = self._step_decay()
        val = self.p[j]
        if val is not None:
            fast_v = val
        else:
            k = j - 1
            steps = 1
            while k >= 0 and self.p[k] is None:
                k -= 1
                steps += 1
            base = self.p[k] if k >= 0 and self.p[k] is not None else self.ema_alpha_rb
            fast_v = max(0.05, min(0.995, base * (decay**steps)))

        # Apply stationary Kalman blend strictly inside native MTP-3 horizon (j < 3);
        # keep extrapolated K=4..5 ramp-up & j>=3 structural cliffs 100% fast!
        if j >= 3:
            return fast_v
        w = self._stationarity_weight()
        if w <= 0.0:
            return fast_v
        slow_v = self._p_slow_est(j)
        if slow_v is None:
            return fast_v
        return max(0.05, min(0.995, (1.0 - w) * fast_v + w * slow_v))

    def _expected_tokens(self, d: int) -> float:
        expected = 1.0
        run = 1.0
        for j in range(d):
            run *= self._p_eff(j)
            expected += run
        return expected

    def _score(self, d: int) -> float:
        return self._expected_tokens(d) / max(1e-3, self._t_est(d))

    def confidence_ceiling(self) -> int:
        """Maximum depth unlocked by current frontier confidence + cost curve regime.

        - High-entropy prose (``supp >= 35`` or ``pmax < 0.35`` or ``alpha_rb < 0.74``):
          strictly capped at ``K <= 3`` (``K <= 2`` for very flat prose ``supp >= 60``
          & ``alpha_rb < 0.68`` & ``pmax < 0.25``) on BOTH offloaded C4 and Track 2A!
        - Predictable code / JSON: unlocks ``K = 4..5`` on BOTH offloaded C4 and Track 2A.
        - Reasoning / semi-structured (``alpha_rb >= 0.80``, ``supp <= 22`` or
          ``pmax >= 0.55``): unlocks ``K = 4..5`` automatically when running on
          Zero-Offload Track 2A's flat cost curve (``marginal <= 6.5 ms``, ``t[1] <= 52 ms``).
        """
        if self.max_depth <= 3:
            if self.ema_supp >= 60.0 and self.ema_alpha_rb < 0.68 and self.ema_pmax < 0.25:
                return min(2, self.max_depth)
            return self.max_depth

        # High-entropy prose: strictly prevent wasteful K=4/5 drafting on ALL profiles!
        if self.ema_supp >= 60.0 and self.ema_alpha_rb < 0.68 and self.ema_pmax < 0.25:
            return min(2, self.max_depth)
        if self.ema_supp >= 35.0 or self.ema_pmax < 0.35 or self.ema_alpha_rb < 0.74:
            return min(3, self.max_depth)

        flat_curve = self._is_flat_cost_curve()
        # W13-MTP-1: Cliff-guarded depth-decay hysteresis hold for K=4/K=5.
        # Entry stays strictly identical to C13 (zero extra probes on Prose/Mixed/Steep/Cliff),
        # while holding K=4/K=5 avoids self-eviction when alpha_last shifts from j=2 -> j=3
        # (~0.92x natural MTP decay) unless a j>=3 structural cliff is observed!
        no_cliff_4 = self.max_depth > 4 and self._p_cliff_hits[4] == 0
        no_cliff_3 = self.max_depth > 3 and self._p_cliff_hits[3] == 0

        # High-confidence code / JSON (or strong reasoning on flat Track 2A): unlock K=5
        if (
            self.ema_alpha_rb >= 0.91
            and self.ema_alpha_last >= (0.82 if (self.cur >= 5 and no_cliff_4) else 0.88)
            and (self.ema_supp <= 10.0 or self.ema_pmax >= 0.78)
        ):
            return min(5, self.max_depth)
        if (
            flat_curve
            and self.ema_alpha_rb >= 0.86
            and self.ema_alpha_last >= (0.74 if (self.cur >= 5 and no_cliff_4) else 0.83)
            and (self.ema_supp <= 16.0 or self.ema_pmax >= 0.65)
        ):
            return min(5, self.max_depth)

        # Moderately high-confidence code / Track 2A reasoning: unlock K=4
        if (
            self.ema_alpha_rb >= 0.85
            and self.ema_alpha_last >= (0.74 if (self.cur >= 4 and no_cliff_3) else 0.82)
            and (self.ema_supp <= 14.0 or self.ema_pmax >= 0.65)
        ):
            return min(4, self.max_depth)
        if (
            flat_curve
            and self.ema_alpha_rb >= 0.80
            and self.ema_alpha_last >= (0.68 if (self.cur >= 4 and no_cliff_3) else 0.78)
            and (self.ema_supp <= 22.0 or self.ema_pmax >= 0.55)
        ):
            return min(4, self.max_depth)

        # Default mixed regime: K <= 3
        return min(3, self.max_depth)

    def _maybe_refresh_probe(self, ceil_d: int) -> Optional[int]:
        """Bounded-duty bidirectional 1-cycle probe for cold spikes, unmeasured K=1, and stale rivals."""
        # Auto-expire remembered probe ratios immediately if local t[1] shifts > 15% (1K <-> 4K <-> 8K)
        if (
            self._probed_ratio
            and 1 in self.t
            and self.t_age.get(1, math.inf) < math.inf
            and self._probed_anchor_t1 > 0.0
            and abs(self.t[1] - self._probed_anchor_t1) / self._probed_anchor_t1 > 0.15
        ):
            self._probed_ratio.clear()
            self._probed_anchor_t1 = 0.0
            self._probed_turns = 0

        # Priority 1: unconfirmed 1-sample cold spike sitting anomalously above extrapolated cost
        if self._cycles_since_probe >= self.UNCONFIRMED_PROBE_INTERVAL:
            for d in range(self.min_depth, ceil_d + 1):
                if d != self.cur and self.t_n.get(d, 0) == 1:
                    extrap = self._t_est_from_confirmed(d)
                    if extrap is not None and self.t[d] > extrap * self.OUTLIER_CLAMP_RATIO:
                        self._cycles_since_probe = 0
                        self._pending_probe = d
                        return d

        # Priority 2: fast 1-cycle local K=1 anchor probe so steep curves (46/62/81 ms)
        # never stay blindly locked at K=3 with stale/unmeasured t[1] on low/moderate acceptance!
        k1_unmeasured = 1 not in self.t or self.t_age.get(1, math.inf) == math.inf
        if (
            self.min_depth <= 1 < self.cur
            and k1_unmeasured
            and self.cycles >= self.ANCHOR_K1_PROBE_CYCLE
            and self._cycles_since_probe >= self.ANCHOR_K1_PROBE_CYCLE
            and (
                self.ema_alpha_rb < 0.80
                or (self.ema_alpha_rb < 0.88 and self._t_est(self.cur) > 55.0)
            )
        ):
            self._cycles_since_probe = 0
            self._pending_probe = 1
            return 1

        # Priority 2b: symmetric fast 1-cycle local (cur + 1) probe when (cur + 1) has
        # NEVER been measured on THIS request (e.g. uid=142 VM-spike seed -> uid=143 warm
        # turn, or 8K steep seed -> 1K flat turn!) and would win under a flat marginal cost.
        # C10 #187/#188 fix: lower cand_up==2 threshold from 0.80 -> 0.62 so prose/mixed
        # turns (alpha=0.65-0.78) break inherited +20ms phantom t[2] locks on Cycle 3!
        cand_up = self.cur + 1
        if (
            cand_up <= ceil_d
            and (
                cand_up not in self.t
                or self.t_age.get(cand_up, math.inf) == math.inf
                or cand_up in self._t_boot_inherited
            )
            and self.cycles >= self.ANCHOR_K1_PROBE_CYCLE
            and self._cycles_since_probe >= self.ANCHOR_K1_PROBE_CYCLE
            and (
                (cand_up == 2 and self.ema_alpha_rb >= 0.62)
                or (cand_up == 3 and self.ema_alpha_rb >= 0.70)
                or self.ema_alpha_rb >= 0.80
            )
        ):
            optimistic_t = self._t_est(self.cur) + self.prior_marginal_ms
            pr_up = self._probed_ratio.get(cand_up)
            # W17-MTP-2: Only let prior-turn _probed_ratio suppress Cycle-3 local probing
            # on expensive offloaded / 8K steep curves (t[1] > 34ms, e.g. C12 37.7ms /
            # 8K 46.3ms) or extreme confirmed ratios (> 1.40x). On fast zero-offload
            # C18/C19 turns (t[1] ~ 22-32ms), MoE expert diversity causes t[2] to swing
            # 32-38ms across prompts (u=159->160, u=216->217), so a cheap 1-cycle local
            # t[2] measurement avoids 60-cycle inherited K=1 locks!
            if (
                pr_up is not None
                and pr_up[1] >= 2
                and 1 in self.t
                and (self._t_est(1) > 34.0 or pr_up[0] > 1.40)
            ):
                optimistic_t = max(optimistic_t, self._t_est(1) * pr_up[0] * 0.94)
            if self._expected_tokens(cand_up) / max(1e-3, optimistic_t) > self._score(
                self.cur
            ):
                self._cycles_since_probe = 0
                self._pending_probe = cand_up
                return cand_up

        # Priority 2c (C11 #198 / C13 W11 odd-M=3 cliff probe): if cur in (1, 2) and
        # K=2 was locally measured with a sharp M=2->M=3 cliff (t[2] - t[1] >= 8.5ms)
        # (OR prior confirmed turns already proved K=2 is a valley ratio >= 1.25 while K=3
        # sits right behind it) and K=3 has NEVER been measured on this request, check if
        # K=3 would beat cur under a sub-cliff step (bounded by any 2-turn confirmed t[3]/t[1]
        # ratio so Prose never Groundhog-Day re-probes a confirmed 66ms K=3!).
        k2_local_cliff = (
            1 in self.t
            and 2 in self.t
            and self.t_age.get(2, math.inf) < math.inf
            and (self.t[2] - self.t[1]) >= 6.5
        )
        pr_k2 = self._probed_ratio.get(2)
        pr_k3 = self._probed_ratio.get(3)
        k2_confirmed_valley = (
            self.cur == 1
            and 1 in self.t
            and pr_k2 is not None
            and pr_k2[1] >= 2
            and pr_k2[0] >= 1.25
            and pr_k3 is not None
            and pr_k3[1] >= 2
        )
        if (
            self.cur in (1, 2)
            and 3 <= ceil_d
            and (k2_local_cliff or k2_confirmed_valley)
            and (
                3 not in self.t
                or self.t_age.get(3, math.inf) == math.inf
                or 3 in self._t_boot_inherited
            )
            and self.cycles >= self.ANCHOR_K1_PROBE_CYCLE
            and self._cycles_since_probe >= self.ANCHOR_K1_PROBE_CYCLE
            and self.ema_alpha_rb >= 0.65
        ):
            base_t3 = (
                (self.t[2] + self.MIN_DEPTH_GAP_MS)
                if k2_local_cliff
                else (self._t_est(1) + 2.0 * self.MIN_DEPTH_GAP_MS)
            )
            if pr_k3 is not None and pr_k3[1] >= 2:
                optimistic_t3 = max(base_t3, self._t_est(1) * pr_k3[0] * 0.94)
            else:
                optimistic_t3 = base_t3
            if self._expected_tokens(3) / max(1e-3, optimistic_t3) > self._score(
                self.cur
            ):
                self._cycles_since_probe = 0
                self._pending_probe = 3
                return 3

        # Priority 2d (W15-MTP-1 #275): fast 12-cycle re-probe when a locally measured
        # deeper rival (cur + 1) has low sample count (n <= 4) AND sits at a suspicious
        # >= +10ms jump above cur (breaks 48-tok cache_audit / u154 / u216 locks without
        # waiting 28 cycles, while respecting 2-turn confirmed _probed_ratio so #220 C12
        # and genuine 8K steep curves waste 0 extra probes!).
        pr_up_2d = self._probed_ratio.get(cand_up)
        if (
            cand_up <= ceil_d
            and cand_up in self.t
            and self.cur in self.t
            and self.t_age.get(cand_up, math.inf) < math.inf
            and self.t_n.get(cand_up, 0) <= 4
            and (self.t[cand_up] - self.t[self.cur]) >= 10.0
            and not (
                pr_up_2d is not None
                and pr_up_2d[1] >= 2
                and (self._t_est(1) > 34.0 or pr_up_2d[0] > 1.40)
            )
            and self.t_unobs_cycles.get(cand_up, 0) >= self.LOW_N_REPROBE_INTERVAL
            and self._cycles_since_probe >= self.LOW_N_REPROBE_INTERVAL
            and self.ema_alpha_rb >= 0.58
        ):
            opt_t = self.t[self.cur] + max(
                self.prior_marginal_ms, min(8.0, 0.18 * self.t[self.cur])
            )
            if self._expected_tokens(cand_up) / max(1e-3, opt_t) >= self._score(self.cur) * 1.05:
                self._cycles_since_probe = 0
                self._pending_probe = cand_up
                return cand_up

        # Priority 3: bidirectional staleness probe
        # - Deeper rival (cur + 1): probe when stale and within 10% of cur (OR when stale
        #   low-n <= 4 sits at a suspicious >= +14ms jump and would beat cur by >= 5% under
        #   a healthy marginal cost — breaks intra-turn MTP[224] compressor-spike locks!).
        # - Shallower rival (< cur): ONLY probe when unmeasured on this request (t_age==inf)
        #   or suspiciously close to t[cur] (possible stale high t[cand] hiding a shallower win);
        #   NEVER waste cycles re-probing a cleanly calibrated lower depth during K=5 code!
        if self._cycles_since_probe >= self.STALE_PROBE_INTERVAL:
            rivals: list[int] = []
            if self.cur + 1 <= ceil_d:
                rivals.append(self.cur + 1)
            for sh in (self.cur - 1, 1):
                if sh >= self.min_depth and sh < self.cur and sh not in rivals:
                    sh_unmeasured = sh not in self.t or self.t_age.get(sh, 0.0) == math.inf
                    sh_suspicious = (
                        sh in self.t
                        and self.cur in self.t
                        and self.t_age.get(sh, 0.0) >= self.STALE_AGE_MS
                        and (self.t[self.cur] - self.t[sh])
                        <= self.MIN_DEPTH_GAP_MS * (self.cur - sh) + 1.0
                    )
                    if sh_unmeasured or sh_suspicious:
                        rivals.append(sh)
            cur_score = self._score(self.cur)
            best_rival: Optional[int] = None
            best_score = -1.0
            for cand in rivals:
                cand_stale = (
                    cand not in self.t
                    or self.t_age.get(cand, 0.0) >= self.STALE_AGE_MS
                    or (
                        cand > self.cur
                        and self.t_unobs_cycles.get(cand, 0)
                        >= self.STALE_PROBE_INTERVAL
                    )
                )
                if cand_stale:
                    s = self._score(cand)
                    ratio_req = 0.90 if cand > self.cur else self.STALE_PROBE_SCORE_RATIO
                    phantom_hi = (
                        cand > self.cur
                        and cand in self.t
                        and self.cur in self.t
                        and self.t_n.get(cand, 0) <= 6
                        and (self.t[cand] - self.t[self.cur]) >= 11.5
                    )
                    opt_ok = False
                    if phantom_hi:
                        opt_t = self.t[self.cur] + max(
                            self.prior_marginal_ms, min(8.0, 0.18 * self.t[self.cur])
                        ) * (
                            cand - self.cur
                        )
                        opt_s = self._expected_tokens(cand) / max(1e-3, opt_t)
                        opt_ok = opt_s >= cur_score * 1.05
                    if (s >= cur_score * ratio_req or opt_ok) and s > best_score:
                        best_rival, best_score = cand, s
            if best_rival is not None:
                self._cycles_since_probe = 0
                self._pending_probe = best_rival
                return best_rival
        return None

    def _select_next_depth(self, *, allow_probe: bool = False) -> int:
        ceil_d = max(self.min_depth, min(self.max_depth, self.confidence_ceiling()))
        if (
            allow_probe
            and self._pending_probe is not None
            and self.min_depth <= self._pending_probe <= ceil_d
        ):
            return self._pending_probe
        if allow_probe:
            probe_d = self._maybe_refresh_probe(ceil_d)
            if probe_d is not None:
                return probe_d

        candidates = list(range(self.min_depth, ceil_d + 1))

        best_d = candidates[0]
        best_score = -1.0
        for d in candidates:
            s = self._score(d)
            if s > best_score:
                best_d, best_score = d, s

        # Asymmetric hysteresis: drop down fast when ceiling or score falls,
        # ramp up cautiously (+1 step/cycle, +2% modeled gain).
        if best_d > ceil_d:
            best_d = ceil_d
        if self.cur > ceil_d:
            return min(best_d, ceil_d)
        cur_score = self._score(self.cur)
        if best_d > self.cur:
            if best_score < cur_score * self.UP_HYSTERESIS:
                return self.cur
            # Inside Mistral's native trained MTP-3 horizon (1..3), allow jumping
            # directly over any K=2 latency valley (e.g. odd-M=3 cliff) to min(best_d, 3);
            # keep cautious +1/cycle ramp-up when climbing into extrapolated 4 -> 5.
            if self.cur < 3:
                return min(best_d, 3)
            return min(self.cur + 1, best_d)
        if best_d < self.cur:
            dh = (
                self.K2_DOWN_HYSTERESIS
                if (
                    best_d == 1
                    and (
                        self.cur == 2
                        or (
                            self.cur == 3
                            and not self._last_tel_binary
                            and self._is_flat_cost_curve()
                        )
                    )
                )
                else self.DOWN_HYSTERESIS
            )
            if best_score < cur_score * dh:
                return self.cur
            return best_d
        return self.cur

    def _relax_unobserved_positions(
        self, start_j: int, *, binary: bool = False
    ) -> None:
        """Relax unobserved ``p[j]`` (``j >= start_j``) toward coupled geometric prior.

        Fixes C5 live starvation (``MTP[4]`` locked 110/125 cycles at ``K=1`` with
        ``p=[0.92, 0.32, 0.51]``): when ``cur`` drops to ``K=1``, stale low ``p[1]``
        was never updated again and permanently blocked ``K >= 2``. Exponentially
        relaxing unobserved ``p[j]`` toward ``p_eff(j - 1) * decay`` (ascending ``j``)
        recovers within 2-4 cycles while keeping confirmed ``j >= 3`` structural cliffs
        stably parked via ``UNOBS_CLIFF_BETA``.
        """
        decay = self._step_decay()
        for j in range(max(1, start_j), self.max_depth):
            cur_val = self.p[j]
            if cur_val is None:
                continue
            prior_j = max(0.05, min(0.995, self._p_eff(j - 1) * decay))
            if j >= 3 and self._p_cliff_hits[j] >= 2:
                beta = self.UNOBS_CLIFF_BETA
            elif binary:
                beta = self.UNOBS_RELAX_BINARY
            elif prior_j - cur_val >= 0.15:
                beta = self.UNOBS_RELAX_BOOST
            else:
                beta = self.UNOBS_RELAX_BETA
            self.p[j] = (1.0 - beta) * cur_val + beta * prior_j

    def observe_telemetry(
        self,
        used: int,
        accepted: int,
        telemetry: VerifyTelemetry,
    ) -> int:
        """Update acceptance & confidence immediately after single verify `.tolist()`.

        Call BEFORE ``draft_next()`` so Cycle ``t+1`` immediately reflects Cycle ``t``'s
        confidence/entropy shift with 0-cycle lag and 0 extra syncs.
        """
        used = max(0, min(int(used), self.max_depth))
        accepted = max(0, min(int(accepted), used))
        if self._pending_probe is not None and used == self._pending_probe:
            self._pending_probe = None

        # Detect binary greedy telemetry (alpha_last in {0, 1} and alpha_rb == m/(last_j+1))
        # vs continuous Rao-Blackwellized stochastic telemetry: use smoother EMA on binary
        # feedback so 3 lucky Bernoulli coin flips at K=1 never whipsaw into K=3..4!
        last_j = min(accepted, used - 1) if used > 0 else -1
        emp_bin = accepted / max(1, last_j + 1) if used > 0 else 0.5
        is_binary_tel = (
            telemetry.exact
            and used > 0
            and (telemetry.alpha_last <= 1e-4 or telemetry.alpha_last >= 1.0 - 1e-4)
            and abs(telemetry.alpha_rb - emp_bin) <= 2e-3
        )
        self._last_tel_binary = bool(is_binary_tel)

        # Fast Rao-Blackwellized EMAs (reset faster on first 2 cycles from prior;
        # cap per-position p[j] boost to 0.40 so a single Cycle-0 miss can't crash p[1]).
        if is_binary_tel:
            warm_boost = 0.25 if self.cycles < 2 else self.ALPHA_EMA_BINARY
            p_boost = 0.25 if self.cycles < 2 else self.ALPHA_EMA_BINARY
        else:
            warm_boost = 0.65 if self.cycles < 2 else self.ALPHA_EMA
            p_boost = 0.40 if self.cycles < 2 else self.ALPHA_EMA
        conf_boost = 0.70 if self.cycles < 2 else self.CONF_EMA

        if telemetry.exact:
            self.ema_alpha_rb = (
                1.0 - warm_boost
            ) * self.ema_alpha_rb + warm_boost * telemetry.alpha_rb
            self.ema_alpha_last = (
                1.0 - warm_boost
            ) * self.ema_alpha_last + warm_boost * telemetry.alpha_last
            self.ema_pmax = (
                1.0 - conf_boost
            ) * self.ema_pmax + conf_boost * telemetry.frontier_pmax
            log2_s = math.log2(max(1.0, float(telemetry.frontier_supp)))
            self._ema_log2_supp = (
                1.0 - conf_boost
            ) * self._ema_log2_supp + conf_boost * log2_s
        else:
            # Overflow (>cap=256 survivors) => ultra-high-entropy prose!
            self._ema_log2_supp = max(self._ema_log2_supp, math.log2(256.0))
            self.ema_pmax = min(self.ema_pmax, 0.10)
            emp = accepted / max(1, min(accepted + 1, used)) if used > 0 else 0.5
            self.ema_alpha_rb = (1.0 - warm_boost) * self.ema_alpha_rb + warm_boost * emp

        # Update per-position p[j] blending low-variance Rao-Blackwell overlap + hit.
        # Use exact individual ``alpha_last`` for the deepest on-path step j == last_j
        # so depth-dependent MTP decay is learned accurately without dilution.
        # W16-MTP-1: Also update low-variance stationary _p_slow[j] with 2-cycle shift snap.
        shift_lim = self.P_SLOW_SHIFT_LO + self.P_SLOW_SHIFT_SPAN
        if telemetry.exact and not is_binary_tel and self._p_slow[0] is not None and self.p[0] is not None:
            diff_s = self.p[0] - self._p_slow[0]
            ddir = 1 if diff_s >= shift_lim else (-1 if diff_s <= -shift_lim else 0)
            if ddir != 0 and ddir == self._p_shift_dir:
                self._p_shift_streak += 1
            elif ddir != 0:
                self._p_shift_dir = ddir
                self._p_shift_streak = 1
            else:
                self._p_shift_dir = 0
                self._p_shift_streak = 0
        else:
            self._p_shift_dir = 0
            self._p_shift_streak = 0
        slow_a = self.P_SLOW_SNAP_EMA if self._p_shift_streak >= 2 else self.P_SLOW_EMA

        last_j = min(accepted, used - 1) if used > 0 else -1
        for j in range(used):
            if self.p[j] is None:
                self.p[j] = self._p_eff(j)
            hit = 1.0 if j < accepted else 0.0
            rb_val = telemetry.alpha_last if j == last_j else telemetry.alpha_rb
            obs = 0.70 * rb_val + 0.30 * hit if telemetry.exact else hit
            step_boost = (
                warm_boost if (not is_binary_tel and obs > self.p[j]) else p_boost
            )
            self.p[j] = (1.0 - step_boost) * self.p[j] + step_boost * obs
            # Update low-variance _p_slow[j] (strictly symmetric; Empirical-Bayes shrunk on read)
            self._p_slow_n[j] += 1
            if self._p_slow[j] is None or self._p_slow_n[j] == 1:
                self._p_slow[j] = obs
            else:
                a_j = max(slow_a, 1.0 / (self._p_slow_n[j] + 1.0))
                self._p_slow[j] = (1.0 - a_j) * self._p_slow[j] + a_j * obs
            if j >= 3:
                p0_ref = self.p[0] if self.p[0] is not None else self.ema_alpha_rb
                if obs < 0.60 and p0_ref >= 0.85 and self.ema_alpha_rb >= 0.75:
                    self._p_cliff_hits[j] = min(4, self._p_cliff_hits[j] + 1)
                elif obs >= 0.72:
                    self._p_cliff_hits[j] = 0
            if j >= accepted:
                break

        if self._p_shift_streak >= 2:
            decay = self._step_decay()
            for j in range(max(1, last_j + 1), self.max_depth):
                if self._p_slow[j] is not None and self._p_slow[j - 1] is not None:
                    prior_j = max(0.05, min(0.995, self._p_slow[j - 1] * decay))
                    self._p_slow[j] = 0.55 * self._p_slow[j] + 0.45 * prior_j

        # C6-2: Relax all unobserved positions j > last_j toward coupled geometric prior
        self._relax_unobserved_positions(last_j + 1, binary=is_binary_tel)

        self._telemetry_applied_cycle = True
        self.cur = self._select_next_depth(allow_probe=True)
        return self.cur

    def observe(
        self,
        used: int,
        accepted: int,
        cycle_ms: float,
        time_sample: bool = True,
    ) -> None:
        """Exact ``batch_generator._DepthController.observe`` drop-in method."""
        self.cycles += 1
        self._cycles_since_probe += 1
        used = max(0, min(int(used), self.max_depth))
        accepted = max(0, min(int(accepted), used))
        if self._pending_probe is not None and used == self._pending_probe:
            self._pending_probe = None

        if not self._telemetry_applied_cycle:
            # Fallback when called without observe_telemetry (e.g. standard dense verify)
            a = 0.40 if self.cycles <= 2 else self.ALPHA_EMA
            last_j = min(accepted, used - 1) if used > 0 else -1
            for j in range(used):
                if self.p[j] is None:
                    self.p[j] = self._p_eff(j)
                hit = 1.0 if j < accepted else 0.0
                self.p[j] = (1.0 - a) * self.p[j] + a * hit
                self._p_slow_n[j] += 1
                if self._p_slow[j] is None or self._p_slow_n[j] == 1:
                    self._p_slow[j] = hit
                else:
                    a_j = max(self.P_SLOW_EMA, 1.0 / (self._p_slow_n[j] + 1.0))
                    self._p_slow[j] = (1.0 - a_j) * self._p_slow[j] + a_j * hit
                if j >= 3:
                    p0_ref = self.p[0] if self.p[0] is not None else self.ema_alpha_rb
                    if hit < 0.5 and p0_ref >= 0.85 and self.ema_alpha_rb >= 0.75:
                        self._p_cliff_hits[j] = min(4, self._p_cliff_hits[j] + 1)
                    elif hit >= 0.5:
                        self._p_cliff_hits[j] = 0
                if j >= accepted:
                    break
            emp = accepted / max(1, min(accepted + 1, used)) if used > 0 else 0.5
            self.ema_alpha_rb = (1.0 - a) * self.ema_alpha_rb + a * emp
            self.ema_alpha_last = self.ema_alpha_rb
            self._relax_unobserved_positions(last_j + 1)
        else:
            self._telemetry_applied_cycle = False

        eff_time_sample = bool(
            time_sample and cycle_ms > 0.0 and math.isfinite(cycle_ms)
        )
        if eff_time_sample:
            self._update_time(used, cycle_ms)
        self._decay_stale_times(used if eff_time_sample else -1)
        if eff_time_sample:
            for d in list(self.t_age):
                if d != used:
                    self.t_age[d] += max(0.0, float(cycle_ms))

        # Sustained-loss exit guard (only if t[0] measured and speculation truly loses)
        if 0 in self.t and self._score(0) > 0.0:
            best_spec = max(
                self._score(d) for d in range(self.min_depth, self.max_depth + 1)
            )
            if best_spec < self._score(0) * self.EXIT_MARGIN:
                self.exit_streak += 1
                if used > 0 and eff_time_sample:
                    self._streak_spec += 1
            else:
                self.exit_streak = 0
                self._streak_spec = 0

        self.cur = self._select_next_depth(allow_probe=True)

    def should_exit(self) -> bool:
        return (
            self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec >= self.EXIT_CONFIRM
        )

    def describe(self) -> str:
        t_str = ", ".join(
            f"{d}:{v:.1f}(n={self.t_n.get(d, 0)})" for d, v in sorted(self.t.items())
        )
        p_str = ", ".join("-" if v is None else f"{v:.2f}" for v in self.p)
        return (
            f"cur={self.cur}/{self.max_depth} ceil={self.confidence_ceiling()} "
            f"flat={int(self._is_flat_cost_curve())} cycles={self.cycles} "
            f"alpha_rb={self.ema_alpha_rb:.2f} pmax={self.ema_pmax:.2f} "
            f"supp={self.ema_supp:.1f} p=[{p_str}] t_ms={{{t_str}}}"
        )


def make_m1max_adaptive_depth_controller(
    max_depth: int = _DEFAULT_MAX_ADAPTIVE_DEPTH,
    *,
    seed: Optional[M1MaxAdaptiveDepthController] = None,
) -> M1MaxAdaptiveDepthController:
    """Factory suitable for ``LanguageModel.make_mtp_depth_controller(depth)``."""
    return M1MaxAdaptiveDepthController(max_depth=max_depth, seed=seed)


def lift_mistral_large5_mtp_max_depth(
    lang: Any,
    *,
    enabled: bool = True,
    max_depth: int = _DEFAULT_MAX_ADAPTIVE_DEPTH,
    depth_fixed: bool = False,
) -> int:
    """Lift ``language.py:316``'s ``max_depth=3`` clamp to ``max_depth=5`` safely.

    Attaches ``lang.make_mtp_depth_controller`` so ``batch_generator`` constructs
    ``M1MaxAdaptiveDepthController`` automatically when ``depth_fixed=False``.
    """
    has_head = hasattr(lang, "mtp") and getattr(lang, "mtp", None) is not None
    active = bool(enabled and has_head)
    effective_depth = max(1, min(int(max_depth), _DEFAULT_MAX_ADAPTIVE_DEPTH))
    lang._omlx_mtp_decode_enabled = active
    lang._omlx_mtp_chain = active
    lang._omlx_mtp_head_hidden_normed = True
    lang._omlx_mtp_depth = effective_depth
    lang._omlx_mtp_depth_fixed = bool(depth_fixed)

    if active and not depth_fixed:
        def _factory(depth: int) -> M1MaxAdaptiveDepthController:
            seed = getattr(lang, "_omlx_mtp_depth_seed", None)
            ctrl = make_m1max_adaptive_depth_controller(
                max_depth=depth,
                seed=seed if isinstance(seed, M1MaxAdaptiveDepthController) else None,
            )
            try:
                lang._omlx_mtp_depth_seed = ctrl
            except Exception:
                pass
            return ctrl

        lang.make_mtp_depth_controller = _factory
    return effective_depth
