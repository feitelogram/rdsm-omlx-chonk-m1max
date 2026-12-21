# SPDX-License-Identifier: Apache-2.0
"""Track 2A M1 Max (applegpu_g13s) affine Q8 (bits=8, group_size=64) GEMV & fusion kernels.

Designed for Zero-Offload 100%-in-RAM NemoChonk-Nano 95B-A7B on Apple M1 Max
(affine Q8 gs=64 bulk trunk + 100% untouched MXFP4 routed experts + MTP-3 +
PagedEmbedding = ~50.89 GiB static RAM, ZERO offload, ZERO NVMe, ZERO `.tolist()` syncs):

1. `q8_decode_head(x, weight, scales, biases)`:
   - Unified zero-recompile runtime-M (`M=1..6`) affine Q8(gs=64) -> FP32 logits GEMV
     (ungates upstream `_AFFINE_HEAD` from `is_nax_available()` and extends `M<=4` to
     `M=1..6` for adaptive MTP `K=1..5`!).
   - Accepts BF16, FP32, or FP16 `x` without ever materializing a 3.07 GiB FP32 (or
     1.54 GiB BF16) weight copy! For `7 <= M <= 12` uses chunked Metal calls; for
     `M > 12` uses vocab-chunked FP32 dequant+matmul (`<= 200 MiB` peak).

2. `skinny_q8_gemv(x, weight, scales, biases)`:
   - Register-lean half-split 128-bit coalesced `u8x16` runtime-M (`M=1..6`) affine
     Q8(gs=64) GEMV (4 lanes/group, 8 lanes = 128B full Apple GPU cache line = 2 groups;
     only 2 `float4` dequantized weight vectors live at once -> ~28-32 regs/thread, flat
     95-97 GB/s on M4 and targeting 310-330 GB/s on M1 Max vs stock 257 GB/s!).
   - Smart `M=1` dispatch (configurable; defaults to MLX `quantized_matmul` unless
     overridden or fused), 8-lane (`N >= 512`) vs 32-lane (`N < 512`), G13 16-byte
     uniform alignment guard, and clean MLX fallback for `M >= 7`.

3. `q8_gemv_crelu2(x, weight, scales, biases, clamp_scale=16.0)`:
   - Fused affine Q8(gs=64) GEMV + tanh-clamped squared ReLU in registers (`M=1..6`,
     including `M=1`!) for `shared_experts.w1 [4096, 3072]` & `dense_ffn.w1 [12288, 3072]`.
   - Uses `metal::precise::tanh` + bit-level IEEE-754 NaN check (immune to Metal
     fast-math `tanh(>=62.5) -> NaN`).

4. `q8_gemv_add(x, weight, scales, biases, residual)`:
   - Fused affine Q8(gs=64) GEMV + BF16 residual add in registers (`M=1..6`, including
     `M=1`!) for `routed_expert_up_proj [3072, 768] + shared_out` (-28 dispatches/step).

5. Streaming Quantization & Drop-in Wrappers:
   - `SkinnyQ8Linear(nn.QuantizedLinear)` (preserves `isinstance(..., nn.QuantizedLinear)`
     and exact parameter tree).
   - `quantize_trunk_q8_affine(model, quantize_lm_head=True)` &
     `quantize_layer_q8_affine(layer)` — streams BF16 -> `affine Q8(gs=64)` in place
     with immediate `mx.eval` (0 double-RAM spike), skipping Mistral's sensitive
     `_Q8_FLOAT_EXCLUDE_SUFFIXES` (`w_decay_beta`, `conv1d`, `indexer.wk`,
     `indexer.weights_proj`, `mlp.gate`) and keeping MXFP4 routed experts 100% untouched!
   - `install_skinny_q8_linears(model)` for pre-quantized Q8 checkpoints.

All kernels use ZERO NAX instructions, 64-bit (`size_t`) indexing, pure FP32
accumulation, G13 16-byte uniform alignment guards, and are `mx.compile`-safe.
"""

from __future__ import annotations

import gc
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# Tunable dispatch policy constants (overrideable after M1 Max profiling)
# ---------------------------------------------------------------------------
Q8_BITS: int = 8
Q8_GROUP_SIZE: int = 64
MAX_SKINNY_Q8_M: int = 8
SMALL_N_Q8_32LANE_THRESHOLD: int = 512
DEFAULT_Q8_TG_8LANE: int = 128
DEFAULT_Q8_TG_16LANE: int = 128
DEFAULT_Q8_TG_32LANE: int = 128
Q8_HEAD_NATIVE_F32_MIN_M: int = 4
Q8_HEAD_CHUNK_M_LIMIT: int = 16
Q8_HEAD_VOCAB_CHUNK: int = 16384
# Locked by real M1 Max G13 bench (#131: 1.30x..1.38x at T>=512, 0.95x at T=256)
DEFAULT_G13_PREFILL_MIN_ROWS: int = 512
# Wave 8 (`W8-P3`) fused TG-SRAM non-NAX simdgroup_half8x8 -> float8x8 Q8/Q4 prefill MMA.
# Valid prefill_mode: "dequant" (C7-1 default) | "mma" (W8-P3 fused TG-SRAM MMA, 0 scratch!).
DEFAULT_G13_PREFILL_MODE: str = "dequant"
DEFAULT_Q8_PREFILL_MMA_VARIANT: str = "k16_db_hd"
# Wave 12 (`W12-P1`) ultra-compact <=8.0 KiB (4 TGs/core on M1 Max 32 KiB G13!) &
# `cs_half` 128B coalesced-store Q4/Q8 prefill MMA variants:
#   - "k32_p0_cs"     : BM=64, BN=64, BK=32, pad=0 -> 8.00 KiB EXACTLY (4 TGs/core!), g64-hoisted sc/bi, vec Q4 unpack, cs_half 128B store
#   - "k32_p4_cs"     : BM=64, BN=64, BK=32, pad=4 -> 9.00 KiB (3 TGs/core), zero bank-conflict fallback
#   - "k16_db_p0_cs"  : BM=64, BN=64, BK=16 double-buf, pad=0 -> 8.00 KiB (4 TGs/core!), 1 barrier/step, g64-hoisted
#   - "m32n64_k32_cs" : BM=32, BN=64, BK=32, pad=8 -> 7.50 KiB (4 TGs/core!), 8 accs/SG (16 regs!)
#   - "m64n32_k32_cs" : BM=64, BN=32, BK=32, pad=8 -> 7.50 KiB (4 TGs/core!), 8 accs/SG, 2x weight reuse
#   - "m32n64_k64_cs" : BM=32, BN=64, BK=64, pad=8 -> 13.5 KiB (2 TGs/core), half barriers (1x uint4 = 32 Q4 wts/thread!)
W12_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "k32_p0_cs",
    "k32_p4_cs",
    "k16_db_p0_cs",
    "m32n64_k32_cs",
    "m64n32_k32_cs",
    "m32n64_k64_cs",
)
# Wave 14 (`W14-P1`) non-NAX G13 prefill MMA tiles (`#254/#255`):
#   - "m16n64_k32_cs"  : 5.0 KiB (6 TGs/core!), fixes T=17..127 odd-M warm-tail cliff (1.27-1.73x vs deq+mm!)
#   - "m32n128_k32_cs" : 10.0 KiB (3 TGs/core!), BN=128 zero-shuffle Q4 + Q8, 128-bit loads, exact FP32 store
#   - "m32n128_k32_pf" : 10.0 KiB (3 TGs/core!) + 2-stage software prefetch (analog of G13 5.61 TF/s MoE winner!)
#   - "m64n128_k32_cs" : 12.0 KiB (2 TGs/core, 256T = 16 SGs/core), 2x activation reuse on wide-N (wqkv_gate!)
#   - "m128n64_k32_cs" : 12.0 KiB (2 TGs/core, 256T = 16 SGs/core), 2x weight reuse
#   - "m64n64_k64_cs"  : 16.0 KiB (2 TGs/core), BK=64==gs (half barriers, 128-bit uint4/u8x16 loads!)
#   - "w14_auto"       : T<=127 -> m16n64_k32_cs, T>=128 -> m32n128_k32_cs (overrideable after G13 A/B!)
W14_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "m16n64_k32_cs",
    "m32n128_k32_cs",
    "m32n128_k32_pf",
    "m64n128_k32_cs",
    "m128n64_k32_cs",
    "m64n64_k64_cs",
    "w14_auto",
)
# Wave 15 (`W15-P1`) Apple7 G13 T=512..4096 prefill MMA contenders (0 B dequant scratch,
# streaming 1 b_frag, threadgroup_barrier-safe, g64-hoisted sc/bi, zero-shuffle Q4):
#   - "m64n64_k32_p8"    : 10.0 KiB (3 TG/core), pad=8 (0 bank conflicts), direct bfloat2 store, M-major L2 swizzle
#   - "m64n64_k32_p8_pf" : 10.0 KiB (3 TG/core), pad=8 + 2-stage W-prefetch + direct bfloat2 store
#   - "m64n64_k32_p0_pf" :  8.0 KiB (4 TG/core = 16 SG/core!), 2-stage W-prefetch + direct bfloat2 store
#   - "m64n64_k32_db"    : 16.0 KiB (2 TG/core), true double-buf BK=32 (1 barrier/step!), 1-pass 64x64 Cs store
#   - "w15_auto"         : T<=127 -> m16n64_k32_cs, T>=128 -> m64n64_k32_p8 (overrideable after G13 A/B)
W15_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "m64n64_k32_p8",
    "m64n64_k32_p8_pf",
    "m64n64_k32_p0_pf",
    "m64n64_k32_db",
    "w15_auto",
)
# Wave 16 (`W16-P1`) Apple7 G13 T>=512 prefill MMA contender:
#   - "m32n128_k32_ds" : 10.0 KiB (3 TG/core), 128-bit uint4 Q4 loads, 2-stage W-prefetch,
#                        direct bfloat2 register-to-DRAM store (0 Cs barriers!), M-major L2 swizzle
W16_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "m32n128_k32_ds",
)
Q8_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "k16_db_hd",
    "k16_db_fd",
    "k32_hd",
    "k32_fd",
) + W12_PREFILL_MMA_VARIANTS + W14_PREFILL_MMA_VARIANTS + W15_PREFILL_MMA_VARIANTS + W16_PREFILL_MMA_VARIANTS

# Wave 12 (`W12-D1`) + Wave 14/15/16 (`W14/W15/W16-Trunk`) Q4/Q8 BF16-out trunk decode variants (`M=1..8`):
#   - W12: "r4_fpre" / "r4_hpre" / "r2_hpre" / "r4_qdot" / "r2_qdot" (zero-barrier 128B multi-row GEMV)
#   - W14: "m8n32_k128" / "m8n64_k64" (runtime-M BM=8 non-NAX MMA)
#   - W15: "r4_fpre_sp" (half-split exact FP32, 16 wt regs), "r4_hpre_sp" (half-split FP16, 8 wt regs),
#          "r2_fpre" (2-row exact FP32, 10 acc regs @ M=5), "r2_fpre_q4" (quarter-split Q8 u8x16, ~38 regs),
#          "r2_fpre_u2" / "r2_hpre_u2" (Q4 16-lane 64-bit uint2, half sc/bi loads, 0 redundant x loads!)
#   - W16: 32-lane m1_verify_qmv-class kernels (hoisted 64-bit size_t, 32-bit inner offsets, AGX bitfield-extract
#          unpack, inline uniform alignment guard, auto-VPT=8 for K=768, M=1..8, N>=64, fused crelu2/add/fp32/dual!):
#          "m1_r4_qdot" (RPSG=4, NSG=2, exact FP32), "m1_r4_s4" (RPSG=4, NSG=4, 128T),
#          "m1_r4_pf" (-16 regs pre-FMA half4 + FP32 dot), "m1_r4_hdot" (-16 regs + 2x FP16 ALU),
#          "m1_r4_u4" (Q4 VPT=32 BLOCK=1024 half K-iters & half sc/bi),
#          "m1_r2_qdot" (RPSG=2, NSG=2, exact FP32, 2x TGs for N=768/3072 & M=4,5),
#          "m1_r2_pf" (RPSG=2, NSG=2, pre-FMA half4, -40 regs!)
W14_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "m8n32_k128",
    "m8n64_k64",
)
W15_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "r4_fpre_sp",
    "r4_hpre_sp",
    "r2_fpre",
    "r2_fpre_q4",
    "r2_fpre_u2",
    "r2_hpre_u2",
)
W16_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "m1_r4_qdot",
    "m1_r4_qh16",
    "m1_r4_s4",
    "m1_r4_pf",
    "m1_r4_hdot",
    "m1_r4_u4",
    "m1_r2_qdot",
    "m1_r2_qh16",
    "m1_r2_pf",
)
# Wave 17 (`W17-GEMV`) universal centered 2x Apple7 FP16-ALU Q4+Q8 multi-row decode variants:
#   - `qh16c`: centered `q - 8` on Q4 (`2.8x` tighter biased-x error vs `qh16`!) AND centered
#     exact-exponent-shift `half4(as_type<char4>(w ^ 0x80808080u)) * half(0.0078125h)` on Q8
#     (2x Apple7 FP16 ALU + -6 regs across ALL 2.1 GB/cyc Q8 trunk + lm_head, 0 overflow up to
#     |x|=4096, 0 underflow, `max_logit_err=0.005` & `JSD<1e-6` on 262,144-vocab lm_head!).
#   - `h2` (`m1_r4_qh16c_h2`): 2x8 sub-block split of VPT=16 (-16 wf regs, still BLOCK=512 & half sc/bi loads!).
#   - `v8` (`m1_v8_r4_qh16c`, `m1_v8_r4_qdot`): pure VPT=8 (BLOCK=256, -16 regs, native K=768 routed_up+add!).
#   - `r2` / `s4`: low-reg `RPSG=2` (-30 regs @ M=4,5!) & 4-SG/TG `NSG=4` (`lm_head M=2..4` & `gdp_wqkv M=3`).
W17_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "m1_r4_qh16c",
    "m1_r2_qh16c",
    "m1_r4_qh16c_s4",
    "m1_r4_qh16c_h2",
    "m1_v8_r4_qh16c",
    "m1_r4_qh16_s4",
    "m1_v8_r4_qdot",
    "m1_r4_qh16_eo",
    "m1_r4_qh16_eo_h2",
    "m1_r4_qh16_eo_s4",
    # Wave 17.5 (G13 `#322` VPT=8 + uncentered qh16 / RPSG=2 / NSG=4 follow-through):
    "m1_v8_r4_qh16",
    "m1_v8_r2_qh16",
    "m1_v8_r2_qdot",
    "m1_v8_r2_qh16c",
    "m1_v8_r4_qdot_s4",
)
# Wave 18 (`H18-1`): Zero-`i2f` IEEE-FP16 `0x6400` magic-bias packed `half2` centered Q4+Q8 family!
# Eliminates all scalar uint->half `i2f` conversions (Q4: `as_type<half2>(((w>>sh)&0x000F000F)|0x64006400)-1032.0h`,
# Q8: `fma(as_type<half2>(((w>>sh)&0x00FF00FF)|0x64006400), 2^-7, -9.0h)`), replaces serial `dot(half4)` chains with
# dual independent `half2` FMAs, and adds `r`-outer `x`-hoisted `rx` (ONLY 4 wf regs + 2 sr/br regs, RPSG=4|8!).
W18_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "m1_h2c_r4",
    "m1_h2c_r4_s4",
    "m1_h2c_r4_h2",
    "m1_h2c_r2",
    "m1_h2c_v8_r4",
    "m1_h2c_v8_r4_s4",
    "m1_h2c_v8_r2",
    "m1_h2c_rx_v8_r4",
    "m1_h2c_rx_v8_r4_s4",
    "m1_h2c_rx_v8_r8",
)
# Wave 21 (`W21-1` + `W21-PREDEQ-128B` + `W21-M8-MMA`):
# - `W21-1` (`m1_h2c_rx_v16_*` / `m1_h2c_rx_v32_*`): 32-lane `uint2`/`uint4` `0x5800`/`0x4800`
#   8-elem `x` sub-block GEMV (0 extra `wf` regs, 2x-4x fewer scale/bias loads & FP32 epilogues!).
# - `W21-PREDEQ-128B` (`p16_r2_*`, `p16_r4_*`, `p8_r2_*`): Zero-barrier 16/8-lane `TG=256/128`
#   128B-coalesced `r2`/`r4` pre-dequantized Q4+Q8 (`0x3C00` zero-sub / `u4h4` / exact FP32 `fpre`),
#   <=44 regs even at M=5, zero `xsum`, zero `sr/br` inside M-loop, native `fp16` & `bf16`!
# - `W21-M8-MMA` (`m8_n32_k64_z3c`, `m8_n32_k128_u4`): Skinny `BM=8` hardware `simdgroup_half8x8`
#   with fused `crelu2`/`+add` & native `fp16` for M1 Max G13 `M=3..6` ALU ceiling!
W21_RXW_DECODE_VARIANTS: tuple[str, ...] = (
    "m1_h2c_rx_v16_r4",
    "m1_h2c_rx_v16_r4_s4",
    "m1_h2c_rx_v16_r8",
    "m1_h2c_rx_v32_r4",
    "m1_h2c_rx_v32_r4_s4",
)
# Wave 22 (`C26`): Pure-`bfloat16`-input, 100% exact-FP32-accum (`fpre`, <1e-5 FP32 err, 0 `hacc`,
# 0 FP16 casts, 0 PPL drift!) `PREDEQ-128B` trunk & head kernels across ALL 6 NemoChonk shapes (M=1..5).
# - `f_u4f4` exact-FP32 twins of every C25 G13 winner (`t128`, `p8_r2_u4`, `p16_r4`, `p8_r4_u4_t128`)
# - `f_bfu4` Apple7/G13 native-`bf16` zero-swizzle `uint4`/`uint2` bit-shift unpack (`<< 16u` &
#   `& 0xFFFF0000u`, bit-exact IEEE-754) + direct FP32 `fma` (-20% FP32 ALU ops, <=46 regs even at M=5!).
C26_FPRE_DECODE_VARIANTS: tuple[str, ...] = (
    "p16_r2_fpre",
    "p16_r2_fpre_t128",
    "p8_r2_u4_fpre",
    "p8_r2_u4_fpre_t128",
    "p16_r4_fpre",
    "p16_r4_fpre_t128",
    "p16_r4_u4_fpre",
    "p8_r4_u4_fpre_t128",
    "p16_r2_fpre_bfu4",
    "p16_r2_fpre_t128_bfu4",
    "p8_r2_u4_fpre_bfu4",
    "p8_r2_u4_fpre_t128_bfu4",
    "p16_r4_fpre_bfu4",
    "p16_r4_fpre_t128_bfu4",
)
W21_PREDEQ_DECODE_VARIANTS: tuple[str, ...] = (
    "p16_r2_hacc",
    "p16_r2_hacc_t128",
    "p16_r2_u4h4",
    "p16_r2_fpre",
    "p16_r4_hacc",
    "p16_r4_u4_fpre",
    "p8_r2_u4_hacc",
    "p16_r2_fpre_t128",
    "p8_r2_u4_fpre",
    "p8_r2_u4_fpre_t128",
    "p16_r4_fpre",
    "p16_r4_fpre_t128",
    "p8_r4_u4_fpre_t128",
    "p16_r2_fpre_bfu4",
    "p16_r2_fpre_t128_bfu4",
    "p8_r2_u4_fpre_bfu4",
    "p8_r2_u4_fpre_t128_bfu4",
    "p16_r4_fpre_bfu4",
    "p16_r4_fpre_t128_bfu4",
)
W21_M8_MMA_DECODE_VARIANTS: tuple[str, ...] = (
    "m8_n32_k64_z3c",
    "m8_n32_k128_u4",
)
W21_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    W21_RXW_DECODE_VARIANTS + W21_PREDEQ_DECODE_VARIANTS + W21_M8_MMA_DECODE_VARIANTS
)
NATIVE_F16_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    W16_TRUNK_DECODE_VARIANTS
    + W17_TRUNK_DECODE_VARIANTS
    + W18_TRUNK_DECODE_VARIANTS
    + W21_TRUNK_DECODE_VARIANTS
)
# Wave 17 (`W17-SPARSE-COL`) zero-barrier `simd_ballot + ctz + simd_shuffle` column-major
# activation-sparse `w2_col` decode variants (`4L Q8 dense_w2 [3072, 12288]`: 2.0-3.0x faster at
# live 95B 51-73% ReLU^2 sparsity, 1.06-1.14x even at 0% sparsity, 0 extra RAM, 0 extra quant!).
W17_SPARSE_COL_VARIANTS: tuple[str, ...] = (
    "bal_b128_s4",
    "bal_b128_s8",
    "bal_b256_s4",
    "bal_b256_s8",
    "bal_b64_s4",
    "bal_b64_s8",
)
# Wave 19 (`W19-DENSE-W2-SPARSE`) high-occupancy 32-core M1 Max column-major sparse `w2_col`
# variants (fixes W17's 12-24 TG 32-core starvation -> 48-96+ TGs, 2-way peeled `zl2`,
# per-token 72.9% sparsity `tok_*` [1 dispatch, 4 acc regs] + union `Split-K` `bal_*_sk*`,
# supporting BOTH `bfloat16` & native `float16` `h`!).
W19_SPARSE_COL_VARIANTS: tuple[str, ...] = (
    "tok_b128_s4_z2",
    "tok_b128_s4_mm_z2",
    "tok_b128_s8_z2",
    "tok_b64_s4_z2",
    "bal_b128_s4_sk2",
    "bal_b128_s4_sk4",
    "bal_b128_s8_sk2",
    "bal_b64_s8_z2",
)
W17_COL_PREFILL_MMA_VARIANTS: tuple[str, ...] = (
    "m16n64_k32_col",
    "m32n64_k32_col",
    "m64n64_k32_col",
    "m64n64_k32_col_p8",
)
W12_TRUNK_DECODE_VARIANTS: tuple[str, ...] = (
    "r4_fpre",
    "r4_hpre",
    "r2_hpre",
    "r4_qdot",
    "r2_qdot",
)

# Configurable per-M decode routing for `G13TrunkQ8Linear` (`C8-1` + `W8-D0`).
# Valid route strings:
#   "stock_bf16"  — native nn.QuantizedLinear.__call__ (BF16)
#   "stock_f32"   — mx.quantized_matmul(x.astype(mx.float32), ...).astype(mx.bfloat16)
#   "u8x16_g64"   — W8-D0 group-outer factored sc/bi (0 wl/wh regs, ~26 regs @ M=1..4, 100% FP32!)
#   "u8x16_hw"    — W8-D0 half4 wl/wh (-4 regs) + 128-bit bf16x8 + exact FP32 dot (flat M=1..6!)
#   "u8x16_hdot"  — W8-D0 half4 wl/wh + FP16 dot -> FP32 acc (-8 regs, 2x Apple7 FP16 ALU!)
#   "u8x16_m"     — per-M dedicated compile-time 128-bit half-split u8x16_m{M} (pre-offset x1..x2!)
#   "u8x16_q4"    — per-M dedicated compile-time 128-bit quarter-split u8x16_q4_m{M} (-8 regs!)
#   "u8x16_m123"  — 3-case u8x16 PSO (M=1..3; falls back to u8x16_mloop at M>=4)
#   "u8x16_mloop" — single-PSO runtime-M u8x16
DEFAULT_G13_TRUNK_DECODE_ROUTES: dict[int, str] = {
    1: "u8x16_g64",
    2: "u8x16_g64",
    3: "u8x16_g64",
    4: "u8x16_g64",
    5: "u8x16_hw",
    6: "u8x16_hw",
}

# Real M1 Max (applegpu_g13s) empirical winner (#118):
#   - `q8_decode_head` M=1..3: `"u8x16_m123"` (coalesced 128-bit u8x16, tg=128, ONLY M=1..3
#     unrolled -> 2.61 / 2.72 / 3.02 ms = 328 / 315 / 283 GB/s on M1 Max G13!).
#   - `q8_decode_head` M=4..16: native `mx.quantized_matmul(x.astype(mx.float32), ...)`
#     (3.30 / 3.33 / 3.36 / 3.45 / 3.55 ms flat across M=4..8 on M1 Max G13, 0 3.07 GiB copy!).
#   - Also supports `"u8x16_mloop"`, `"wide_u1"`, `"wide_u0"`, `"wide_s4"`, and Wave 10
#     (`W10-D3`) `Q8_HEAD_W10_VARIANTS` for M1 Max G13 A/B sweeps to flatten M=3..6!
DEFAULT_Q8_HEAD_VARIANT: str = "u8x16_m123"
DEFAULT_Q8_TRUNK_VARIANT: str = "u8x16_m123"

# Wave 10 (`W10-D3`) `lm_head [262144, 3072]` FP32-logits variants designed to smash
# Apple7 G13's L1D LSU wall at M=3..6 (0.0000 quality loss, zero NAX, G13 16B aligned):
#   - "tgx_bf"   : TG-SRAM bf16x8 Xsh[M][64] (tile_k=512, 16x L1D X reduction, 0-ULP bit-exact!)
#   - "tgx_qdot" : TG-SRAM bf16x8 Xsh[M][64] + factored sc/bi (-8 regs, exact FP32 ~4e-6)
#   - "tgx_hw"   : TG-SRAM bf16x8 Xsh[M][64] + half4 wl/wh (-4 regs, exact FP32 dot)
#   - "tgx_r2"   : R_ROW=2 + TG-SRAM Xsh (32x L1D X reduction + 2x fewer TG reads, exact FP32 ~4e-6)
#   - "r2_qdot"  : R_ROW=2 8L u8x16, uniform fast path, 3 base ptrs, 0 barriers (2x fewer X-loads)
#   - "r4_qdot"  : R_ROW=4 16L u8x8, uniform fast path, 3 base ptrs, 0 barriers (4x fewer X-loads)
#   - "mma_f32"  : BM=8, BN=64, BK=32 simdgroup_float8x8 (10.1 KiB SRAM, 10.4 TF/s G13, 1 PSO M=1..8)
#   - "mma_h16"  : BM=8, BN=64, BK=32 simdgroup_half8x8->float8x8 (5.6 KiB SRAM, 1 PSO M=1..8)
# Wave 13 (`W13-GEMV`) zero-barrier 1x pre-dequantized FP32-logits `lm_head` variants
# flattening M=2..6 (incl. M=5 for K=4 MTP verify!) with zero 92 MiB scratch:
#   - "r2_fpre" : half-split 8L u8x16 x 2 rows (100.1 GB/s M4 @ M=4, 99.8 GB/s @ M=5,6, ~46 regs, e=6e-7!)
#   - "r4_fpre" : 16L u8x8 x 4 rows, 1x FP32 pre-dequantized weights (e=5e-7 exact FP32!)
#   - "r4_hpre" : 16L u8x8 x 4 rows, 1x FP16 pre-dequantized weights -> FP32 acc (2x G13 FP16 ALU!)
#   - "r2_hpre" : 8L u8x16 x 2 rows, 1x FP16 pre-dequantized weights -> FP32 acc (~30 regs @ M=5,6!)
W13_HEAD_VARIANTS: tuple[str, ...] = (
    "r4_fpre",
    "r4_hpre",
    "r2_fpre",
    "r2_hpre",
)
# Wave 14 (`W14-Trunk`) `lm_head [262144, 3072]` FP32-logits variants:
#   - "r4_fpre_sp" : half-split exact-FP32 r4_fpre (caps weight regs 32 -> 16 @ M=4..6, <2e-4 exact FP32!)
#   - "m8n32_k128" : runtime-M BM=8xBN=32xBK=128 MMA (10.0 KiB = 3 TG/core, 2 acc regs, 101.3 GB/s M4, 0 recompile!)
W14_HEAD_VARIANTS: tuple[str, ...] = (
    "r4_fpre_sp",
    "m8n32_k128",
)
# Wave 15 (`W15-Trunk`) `lm_head [262144, 3072]` ultra-low-reg FP32-logits contenders (`M=4..6`):
#   - "r2_fpre_q4" : 8-lane u8x16 x 2 rows quarter-split (q0..q3), ~38 total regs @ M=5,6, exact FP32 (<1e-6)!
#   - "r4_hpre_sp" : 16-lane u8x8 x 4 rows half-split FP16 weights -> FP32 acc (~42 regs @ M=5)
W15_HEAD_VARIANTS: tuple[str, ...] = (
    "r2_fpre_q4",
    "r4_hpre_sp",
)
# Wave 16 (`W16-Trunk`) `lm_head [262144, 3072]` direct FP32-logits `m1_verify_qmv`-class variants:
#   - "m1_r4_qdot" : 32-lane RPSG=4 NSG=2 exact FP32 (100.7 GB/s M4 @ M=3, 99.8 GB/s @ M=4, max=1.4e-6!)
#   - "m1_r4_s4"   : 32-lane RPSG=4 NSG=4 exact FP32 (99.8 GB/s M4 @ M=5, max=5.4e-6!)
#   - "m1_r2_qdot" : 32-lane RPSG=2 NSG=2 exact FP32 (-24 regs @ M=5,6)
#   - "m1_r4_pf"   : 32-lane RPSG=4 NSG=2 pre-FMA half4 + FP32 dot (-16 regs @ M=5,6)
W16_HEAD_VARIANTS: tuple[str, ...] = (
    "m1_r4_qdot",
    "m1_r4_s4",
    "m1_r2_qdot",
    "m1_r4_pf",
)
# Wave 17 (`W17-GEMV`) centered 2x Apple7 FP16-ALU Q8 `lm_head [262144, 3072]` direct FP32-logits
# variants (`top1=100%`, `max_logit_err=0.005`, `JSD<1e-6`, `1.20-1.35x` vs stock on M4!):
W17_HEAD_VARIANTS: tuple[str, ...] = (
    "m1_r4_qh16c",
    "m1_r4_qh16c_s4",
    "m1_r4_qh16c_h2",
    "m1_r2_qh16c",
    "m1_v8_r4_qh16c",
    "m1_v8_r4_qdot",
    "m1_v8_r2_qdot",
    "m1_v8_r2_qh16c",
    "m1_v8_r4_qdot_s4",
)
# Wave 18 (`H18-1`) zero-`i2f` `0x6400` magic-bias `half2` direct FP32-logits `lm_head` variants
# (`98-99 GB/s` M4 flat `M=2..5`, beating `m1_v8_r4_qdot` across `M=2..5`!):
W18_HEAD_VARIANTS: tuple[str, ...] = (
    "m1_h2c_r4",
    "m1_h2c_r4_s4",
    "m1_h2c_r4_h2",
    "m1_h2c_v8_r4",
    "m1_h2c_v8_r2",
    "m1_h2c_rx_v8_r4",
)
# Wave 21 (`W21-PREDEQ-128B`) direct FP32-logits `lm_head` variants (100 GB/s M4 = 1.04-1.05x vs
# `r4_fpre_sp`, native `fp16`/`bf16`/`fp32`, and 1-to-1 `TG=256 r_tiles=1` fused `bmax_block_size=32`!):
C26_FPRE_HEAD_VARIANTS: tuple[str, ...] = (
    "p16_r2_fpre",
    "p16_r2_fpre_bfu4",
    "p16_r4_u4_fpre",
)
W21_HEAD_VARIANTS: tuple[str, ...] = (
    "p16_r2_fpre",
    "p16_r2_fpre_bfu4",
    "p16_r2_u4h4",
    "p16_r2_hacc",
    "p16_r4_u4_fpre",
)
Q8_HEAD_W10_VARIANTS: tuple[str, ...] = (
    "tgx_bf",
    "tgx_qdot",
    "tgx_hw",
    "tgx_r2",
    "r2_qdot",
    "r4_qdot",
    "mma_f32",
    "mma_h16",
) + W13_HEAD_VARIANTS + W14_HEAD_VARIANTS + W15_HEAD_VARIANTS + W16_HEAD_VARIANTS + W17_HEAD_VARIANTS + W18_HEAD_VARIANTS + W21_HEAD_VARIANTS
# Optional per-M override map for `q8_decode_head` when `variant is None`.
DEFAULT_Q8_HEAD_PER_M_VARIANTS: dict[int, str] = {
    # Real M1 Max G13 C16 verified exact-FP32 winners (`#263`, b4a1a047, max_err<2e-5, -92 MiB peak RAM):
    # M=3: r4_qdot (2.59ms / 330 GB/s), M=4: r4_fpre_sp (2.662ms / 321 GB/s, 1.03x!), M=5: r4_fpre_sp (3.100ms / 1.02x!).
    3: "r4_qdot",
    4: "r4_fpre_sp",
    5: "r4_fpre_sp",
}

# Wave 11 (`W11-D2a`) valid variant specs for `q_coarse_head_bmax` (draft-only coarse
# pre-selector + fused 128-row `bmax` eliminating `_fast_top_k_indices` Stage-1 `k1`),
# plus zero-bias Gaussian-optimal `SymQ1(gs=128)` (113 MB, -204 MiB RAM!) &
# `SymQ2(gs=128)` (214 MB, -108 MiB RAM!) draft heads (`#210`).
Q_COARSE_HEAD_VARIANTS: dict[int, tuple[str, ...]] = {
    3: ("32l_r4", "32l_r2", "16l_r2", "8l_r2", "tg256_8l_r4"),
    2: ("8l_r2", "8l_r1", "16l_r2", "tg256_8l_r4"),
    4: ("8l_r1", "8l_r2", "16l_r2"),
}
# Wave 13 (`W13-D1`) zero-TG-SRAM, zero-K-barrier, <20-reg, 4-way-ILP precomputed-LUT SymQ1
# variants targeting 0.59 ms (192 GB/s) -> ~0.35 ms (325 GB/s) on M1 Max G13 (100% spill-proof!):
W13_SYMQ1_PRELUT_VARIANTS: tuple[str, ...] = (
    "prelut16_128t_r2",
    "prelut16_256t_r1",
    "prelut8_256t_r1",
    "prelut128_256t_r1",
)
# Wave 14 (`W14-D1`) 100%-TG-SRAM SymQ1 variants (ZERO Apple7 8 KiB L1D misses per `#253/#254`!):
#   - "lut_tg256_r4_ilp" : C13's 0.59ms G13 winner + 4-way ILP h0..h3 (4x shorter latency chain, 9.0 KiB!)
#   - "lut_allk_128r1"   : 1-BARRIER-TOTAL 12.5 KiB (2 TG/core) odd-sym 8-entry TG-SRAM LUT for all K<=3072!
W14_SYMQ1_TG_VARIANTS: tuple[str, ...] = (
    "lut_tg256_r4_ilp",
    "lut_allk_128r1",
)
SYMQ1_COARSE_VARIANTS: tuple[str, ...] = (
    "lut_tg256_r4",
    "h4_tg256_r4",
    "dir_tg128_r2",
) + W13_SYMQ1_PRELUT_VARIANTS + W14_SYMQ1_TG_VARIANTS
SYMQ2_COARSE_VARIANTS: tuple[str, ...] = ("8l_r2", "8l_r1", "8l_r4", "16l_r2")
DEFAULT_G13_PREFILL_MMA_MIN_ROWS: int = 128

# At M=1 on M1 Max, stock MLX affine Q8 hits ~320+ GB/s; keep configurable so
# bench_m1max_q8_cold.py can lock the exact M1 Max winner.
DEFAULT_USE_CUSTOM_M1_Q8_GEMV: bool = False
# For fused crelu2 & residual-add, M=1 eliminates an extra launch + DRAM round-trip.
DEFAULT_USE_CUSTOM_M1_Q8_CRELU2: bool = True
DEFAULT_USE_CUSTOM_M1_Q8_ADD: bool = True

# Sensitive structural modules kept in BF16/FP32 (exact match to mistral_large5/oq.py:110 + router)
Q8_FLOAT_EXCLUDE_SUFFIXES: tuple[str, ...] = (
    ".self_attn.w_decay_beta",
    ".self_attn.conv1d",
    ".indexer.wk",
    ".indexer.weights_proj",
    ".mlp.gate",
)

# W7-D4 Track 2B selective affine Q4(gs=64) bulk-trunk groups (opt-in via
# `OMLX_ML5_TRUNK_Q4_GROUPS`, e.g. "gdp_wqkv" or "gdp_wqkv,shared").
# Never matches `lm_head`, `mtp`, `DSA`, `GDP o_proj`, `MoE down/up`, or sensitive BF16!
# Default is empty () -> 100% pure Q8 Track 2A (zero change to C5/C8).
Q4_TRUNK_GROUPS_ENV: str = "OMLX_ML5_TRUNK_Q4_GROUPS"
Q4_TRUNK_GROUP_SUFFIXES: dict[str, tuple[str, ...]] = {
    "gdp_wqkv": (".self_attn.wqkv_gate",),
    "shared": (".mlp.shared_experts.w1", ".mlp.shared_experts.w2"),
    "shared_w1": (".mlp.shared_experts.w1",),
    "shared_w2": (".mlp.shared_experts.w2",),
    "dense_w1": (".mlp.w1",),
    "dense": (".mlp.w1", ".mlp.w2"),
}

_Q8_ALWAYS_SKIP_TOKENS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "mm_projector",
)

# ---------------------------------------------------------------------------
# Shared Metal header (zero NAX, Apple7+/Metal 3.1+ safe)
# ---------------------------------------------------------------------------
_Q8_HEADER = """
struct bf16x4 {
    metal::vec<bfloat, 4> v;
};

struct bf16x8 {
    metal::vec<bfloat, 4> lo;
    metal::vec<bfloat, 4> hi;
};

struct h16x8 {
    half4 lo;
    half4 hi;
};

struct u8x8 {
    uchar4 q0;
    uchar4 q1;
};

struct u8x16 {
    uchar4 q0;
    uchar4 q1;
    uchar4 q2;
    uchar4 q3;
};

inline float reduce_8lane(float v) {
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline float reduce_16lane(float v) {
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline float allreduce_16lane(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float reduce_32lane(float v) {
    return simd_sum(v);
}

inline bfloat apply_crelu2_bf16(float acc, float sc) {
    float z = float(bfloat(acc));
    if (z <= 0.0f && sc > 0.0f) return bfloat(0.0f);
    float clamped = float(bfloat(sc * metal::precise::tanh(z / sc)));
    bool is_nan = (as_type<uint>(clamped) & 0x7fffffffu) > 0x7f800000u;
    float r = is_nan ? clamped : (clamped > 0.0f ? clamped : 0.0f);
    return bfloat(r * r);
}

// W19-FP16-NORM-FEED: 0-ULP BF16-rounded clamped_relu2 emitted directly as native half
// (`clamped_relu2 in [0, sc^2=256]` is 100% representable in FP16 -> feeds shared_w2/dense_w2 with 0 casts!).
inline half apply_crelu2_fp16(float acc, float sc) {
    return half(float(apply_crelu2_bf16(acc, sc)));
}

// W18-HEAD-BMAX: IEEE-754 bitwise block-max reducer matching _MINP_STAGE1_SOURCE
// bit-for-bit under Metal -ffast-math (no negative-inf literal):
//   - NaN or +inf poisons block to canonical QNAN (0x7fc00000u) -> Stage-2 dense fallback
//   - -inf (0xff800000u) is neutral / ignored (all -inf block -> -inf)
inline float q8_bmax_merge(float a, float b) {
    const uint ab = as_type<uint>(a);
    const uint bb = as_type<uint>(b);
    const bool a_bad = ((ab & 0x7f800000u) == 0x7f800000u) && (ab != 0xff800000u);
    const bool b_bad = ((bb & 0x7f800000u) == 0x7f800000u) && (bb != 0xff800000u);
    if (a_bad || b_bad) return as_type<float>(0x7fc00000u);
    if (ab == 0xff800000u) return b;
    if (bb == 0xff800000u) return a;
    return (a > b) ? a : b;
}

// W21-1: Zero-overflow exact IEEE-FP16 magic-bias packed half2 centered unpack:
// - Q4 `0x5800` = 128.0h (LSB=0.125h): exact 0.125*(q-8) in [-1.0, +0.875] -> 8x overflow headroom!
// - Q8 `0x4800` = 8.0h (LSB=1/128): exact (q-128)/128 in [-1.0, +127/128] with 1 sub (0 mul)!
inline void w21_unpack_q4_u32(uint32_t w0, thread half2* o) {
    o[0] = as_type<half2>((w0 & 0x000F000Fu) | 0x58005800u) - half2(129.0h);
    o[1] = as_type<half2>(((w0 >> 4) & 0x000F000Fu) | 0x58005800u) - half2(129.0h);
    o[2] = as_type<half2>(((w0 >> 8) & 0x000F000Fu) | 0x58005800u) - half2(129.0h);
    o[3] = as_type<half2>(((w0 >> 12) & 0x000F000Fu) | 0x58005800u) - half2(129.0h);
}

inline void w21_unpack_q8_u32(uint32_t w0, thread half2* o) {
    o[0] = as_type<half2>((w0 & 0x00FF00FFu) | 0x48004800u) - half2(9.0h);
    o[1] = as_type<half2>(((w0 >> 8) & 0x00FF00FFu) | 0x48004800u) - half2(9.0h);
}
"""


# ---------------------------------------------------------------------------
# Code generators for M1 Max G13-flat affine Q8(gs=64) (`M = 1..8`)
# ---------------------------------------------------------------------------
def _q8_store_expr(var: str, out_mode: str) -> str:
    if out_mode == "fp32":
        return var
    if out_mode == "bf16":
        return f"bfloat({var})"
    if out_mode == "bf16_add":
        return f"bfloat(float(bfloat({var})) + float(residual[oidx]))"
    return f"apply_crelu2_bf16({var}, clamp_sc)"


def _q8_lane_params(lanes: int) -> tuple[int, int, str]:
    if lanes == 8:
        return 7, 3, "reduce_8lane"
    if lanes == 16:
        return 15, 4, "reduce_16lane"
    if lanes == 32:
        return 31, 5, "simd_sum"
    raise ValueError(f"Unsupported lanes={lanes}; expected 8, 16, or 32")


def _make_q8_wide_tpl_source(
    *,
    lanes: int,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
    sub: int = 8,
    unroll_sc: bool = True,
) -> str:
    """Build an MLX `qmv_wide`-style compile-time `NV` (`1..8`) affine Q8(gs=64) kernel.

    Why this eliminates Apple M1 Max (G13) `M=3..6` register spills (`2.61 -> 4.64 ms`):
    - Dedicated compile-time `NV` (`1..8`, pre-warmed once in `warmup_m1max_q8_kernels()`):
      each `NV` gets exact register allocation for `result[NV]` (no `switch(M)` worst-case
      register footprint and no thread-local stack spill from runtime-indexed `acc[m]`).
    - Group-outer loop (`g = lane; g < K64; g += lanes`): loads `scales[g]` & `biases[g]`
      ONCE per 64-byte group (4x fewer metadata loads) and dequantizes `sub` weights (`8`
      or `4`) reused across all `NV` vectors.
    - Single `x` base pointer (`x + size_t(v) * size_t(K) + k0`): saves `2 * NV` (up to 16)
      32-bit pointer registers vs an `xv[NV]` array.
    - Natural `uint8_t*` + `T_X*` loads: ZERO Apple G13 16-byte unaligned pointer-cast
      truncation hazard on arbitrary slice offsets, and 0-ULP batch invariance across `M=1..8`.
    """
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    assert sub in (4, 8) and (64 % sub == 0)
    n_sc = 64 // sub
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    sc_prag = "#pragma unroll" if unroll_sc else "#pragma clang loop unroll(disable)"
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    store_expr = _q8_store_expr("val", out_mode)

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K = K64 * 64u;
    if (row >= N) return;

{sc_decl}
    const device uint8_t* wrow = (const device uint8_t*)weight + size_t(row) * size_t(K);
    const device T_META* srow = scales + size_t(row) * size_t(K64);
    const device T_META* brow = biases + size_t(row) * size_t(K64);

    float result[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) result[v] = 0.0f;

    for (uint g = lane; g < K64; g += {lanes}u) {{
        const float s = float(srow[g]);
        const float b = float(brow[g]);
        const uint gk = g * 64u;
        {sc_prag}
        for (uint sc_i = 0; sc_i < {n_sc}u; ++sc_i) {{
            const uint k0 = gk + sc_i * {sub}u;
            const device uint8_t* wc = wrow + k0;
            float wd[{sub}];
            #pragma unroll
            for (int i = 0; i < {sub}; ++i) wd[i] = fma(float(wc[i]), s, b);
            #pragma unroll
            for (int v = 0; v < NV; ++v) {{
                const device T_X* xc = x + size_t(v) * size_t(K) + k0;
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < {sub}; ++i) acc += float(xc[i]) * wd[i];
                result[v] += acc;
            }}
        }}
    }}
    #pragma unroll
    for (int v = 0; v < NV; ++v) {{
        const float val = {reduce_fn}(result[v]);
        if (lane == 0) {{
            const size_t oidx = size_t(v) * size_t(N) + size_t(row);
            out[oidx] = {store_expr};
        }}
    }}
"""


def _make_q8_u8x16_per_m_source(
    *,
    lanes: int,
    m_val: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
    quarter_split: bool = False,
) -> str:
    """Build a dedicated compile-time per-M (`m_val=1..8`) coalesced 128-bit `u8x16` Q8 kernel.

    Wave 6 (`C8-1`) M1 Max G13 optimization:
    - Dedicated PSO per `m_val`: ZERO `switch (M)` worst-case register bleed AND ZERO
      thread-local stack spill on `acc[m]` (pure scalar `acc0..acc{m-1}`!).
    - ZERO `x1..x5` 64-bit pointer array: computes `xv[p2 + m*K8]` (or `xv[p4 + m*K4 + q]`)
      inline from a single `xv` base pointer (-10 registers at `M=6`!).
    - `quarter_split=False` (`"u8x16_m"`): half-split `wl, wh` (2x `float4`) + 128-bit `bf16x8`.
    - `quarter_split=True` (`"u8x16_q4"`): quarter-split single `float4 w` + 64-bit `bf16x4`
      (-8 live float registers -> ~26-30 regs/thread even at `M=6` for full G13 occupancy!).
    - Uniform 16-byte Apple G13 alignment guard on `(weight | x)` with scalar fallback.
    - 0-ULP bit-exact batch invariance across all `m_val = 1..8`!
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    unaligned_store = _q8_store_expr("acc", out_mode)
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""

    acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
    reduces = "\n".join(f"    acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
    stores = "\n".join(
        f"        {{ const size_t oidx = {('size_t(row)' if i == 0 else f'size_t({i}) * size_t(N) + size_t(row)')}; "
        f"out[oidx] = {_q8_store_expr(f'acc{i}', out_mode)}; }}"
        for i in range(m_val)
    )

    if x_is_fp32:
        if quarter_split:
            blocks = []
            for q in range(4):
                dots = "\n".join(
                    "            acc" + str(i) + " += dot(xv["
                    + (f"p4 + {q}u" if i == 0 else f"p4 + {i}u * K4 + {q}u")
                    + "], w);"
                    for i in range(m_val)
                )
                blocks.append(f"        {{\n            const float4 w = fma(float4(wq.q{q}), sc, bi);\n{dots}\n        }}")
            main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint K4 = K64 * 16u;
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
{chr(10).join(blocks)}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""
        else:
            d0 = "\n".join(
                "            acc" + str(i) + " += dot(xv["
                + ("p4" if i == 0 else f"p4 + {i}u * K4")
                + "], wl) + dot(xv["
                + ("p4 + 1u" if i == 0 else f"p4 + {i}u * K4 + 1u")
                + "], wh);"
                for i in range(m_val)
            )
            d1 = "\n".join(
                "            acc" + str(i) + " += dot(xv["
                + ("p4 + 2u" if i == 0 else f"p4 + {i}u * K4 + 2u")
                + "], wl) + dot(xv["
                + ("p4 + 3u" if i == 0 else f"p4 + {i}u * K4 + 3u")
                + "], wh);"
                for i in range(m_val)
            )
            main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint K4 = K64 * 16u;
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
        {{
            const float4 wl = fma(float4(wq.q0), sc, bi);
            const float4 wh = fma(float4(wq.q1), sc, bi);
{d0}
        }}
        {{
            const float4 wl = fma(float4(wq.q2), sc, bi);
            const float4 wh = fma(float4(wq.q3), sc, bi);
{d1}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""
    elif quarter_split:
        blocks = []
        for q in range(4):
            dots = "\n".join(
                "            { const bf16x4 a = xv["
                + (f"p4 + {q}u" if i == 0 else f"p4 + {i}u * K4 + {q}u")
                + f"]; acc{i} += dot(float4(a.v), w); }}"
                for i in range(m_val)
            )
            blocks.append(f"        {{\n            const float4 w = fma(float4(wq.q{q}), sc, bi);\n{dots}\n        }}")
        main_body = f"""    const device bf16x4* xv = (const device bf16x4*)x;
    const uint K4 = K64 * 16u;
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
{chr(10).join(blocks)}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""
    else:
        use_ptrs = m_val <= 3
        ptrs = (
            "\n".join(
                f"    const device bf16x8* x{i} = xv + size_t({i}) * size_t(K8);"
                for i in range(1, m_val)
            )
            if use_ptrs
            else ""
        )

        def _x_ref(i: int, p_expr: str) -> str:
            if i == 0:
                return f"xv[{p_expr}]"
            if use_ptrs:
                return f"x{i}[{p_expr}]"
            return f"xv[{p_expr} + {i}u * K8]"

        d0 = "\n".join(
            f"            {{ const bf16x8 a = {_x_ref(i, 'p2')}; "
            f"acc{i} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
            for i in range(m_val)
        )
        d1 = "\n".join(
            f"            {{ const bf16x8 a = {_x_ref(i, 'p2 + 1u')}; "
            f"acc{i} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
            for i in range(m_val)
        )
        main_body = f"""    const device bf16x8* xv = (const device bf16x8*)x;
{ptrs}
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p2 = p * 2u;
        {{
            const float4 wl = fma(float4(wq.q0), sc, bi);
            const float4 wh = fma(float4(wq.q1), sc, bi);
{d0}
        }}
        {{
            const float4 wl = fma(float4(wq.q2), sc, bi);
            const float4 wh = fma(float4(wq.q3), sc, bi);
{d1}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const uint K8 = K64 * 8u;
    if (row >= N) return;

{sc_decl}
    // Apple G13 (M1 Max) silently truncates unaligned 8/16-byte vector pointer casts;
    // uniform branch has 0 overhead on aligned buffers and preserves bit-exactness on offset slices.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const size_t w_u32_base = size_t(row) * size_t(K64 * 16u);
        const size_t s_base = size_t(row) * size_t(K64);
        for (uint m = 0; m < {m_val}u; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint w_i = lane; w_i < K64 * 16u; w_i += {lanes}u) {{
                const uint g = w_i >> 4;
                const uint word = weight[w_u32_base + w_i];
                const float sc = float(scales[s_base + g]);
                const float bi = float(biases[s_base + g]);
                const uint k0 = w_i * 4u;
                acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
{main_body}
"""


def _make_q8_u8x16_g64_source(
    *,
    lanes: int,
    m_val: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
) -> str:
    """Wave 8 (`W8-D0`) group-outer factored-scale 128-bit `u8x16` Q8(gs=64) kernel (`M=1..8`).

    Eliminates M1 Max G13 `M=4` register spills while hitting `95.6-96.8 GB/s` on M4
    (`GDP wqkv_gate [18432, 3072]`):
    - ZERO `float4 wl, wh` dequantized weight registers (-8 regs vs `u8x16_m`!) and ZERO
      per-weight `fma(w, sc, bi)` ALU: computes `acc_m = fma(sc, dot(x, q), fma(bi, sum(x), acc_m))`.
    - Group-outer (`g = lane; g < K64; g += lanes`): loads `scales[g]` & `biases[g]` ONCE per
      64-element group (4x fewer metadata loads) with 4x coalesced 128-bit `u8x16` loads.
    - 100% FP32 zero-overflow math, pre-offset `x1..x2` pointers for `m_val <= 3`,
      `#pragma clang loop unroll(disable)` on `c` for `m_val >= 4`, uniform G13 16B alignment guard.
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    unaligned_store = _q8_store_expr("acc", out_mode)
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
    reduces = "\n".join(f"    acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
    stores = "\n".join(
        f"        {{ const size_t oidx = {('size_t(row)' if i == 0 else f'size_t({i}) * size_t(N) + size_t(row)')}; "
        f"out[oidx] = {_q8_store_expr(f'acc{i}', out_mode)}; }}"
        for i in range(m_val)
    )
    use_ptrs = m_val <= 3
    prag = "#pragma unroll" if m_val <= 3 else "#pragma clang loop unroll(disable)"

    if x_is_fp32:
        ptrs = (
            "\n".join(
                f"    const device float4* xp{i} = xv + size_t({i}) * size_t(K4);"
                for i in range(1, m_val)
            )
            if use_ptrs
            else ""
        )
        m_blocks: list[str] = []
        for i in range(m_val):
            def _f4(off: int) -> str:
                if i == 0:
                    return f"xv[p4 + {off}u]"
                if use_ptrs:
                    return f"xp{i}[p4 + {off}u]"
                return f"xv[p4 + {i}u * K4 + {off}u]"
            m_blocks.append(f"""            {{
                float d, sx;
                {{
                    const float4 v0 = {_f4(0)};
                    const float4 v1 = {_f4(1)};
                    d = dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1));
                    const float4 t = v0 + v1;
                    sx = (t.x + t.y) + (t.z + t.w);
                }}
                {{
                    const float4 v0 = {_f4(2)};
                    const float4 v1 = {_f4(3)};
                    d += dot(v0, float4(wq.q2)) + dot(v1, float4(wq.q3));
                    const float4 t = v0 + v1;
                    sx += (t.x + t.y) + (t.z + t.w);
                }}
                acc{i} = fma(sc, d, fma(bi, sx, acc{i}));
            }}""")
        main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint K4 = K64 * 16u;
{ptrs}
    float {acc_decl};
    for (uint g = lane; g < K64; g += {lanes}u) {{
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p_base = g * 4u;
        {prag}
        for (uint c = 0u; c < 4u; ++c) {{
            const uint p = p_base + c;
            const u8x16 wq = wv[p];
            const uint p4 = p * 4u;
{chr(10).join(m_blocks)}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""
    else:
        ptrs = (
            "\n".join(
                f"    const device bf16x8* xp{i} = xv + size_t({i}) * size_t(K8);"
                for i in range(1, m_val)
            )
            if use_ptrs
            else ""
        )
        m_blocks = []
        for i in range(m_val):
            if i == 0:
                r0, r1 = "xv[p2]", "xv[p2 + 1u]"
            elif use_ptrs:
                r0, r1 = f"xp{i}[p2]", f"xp{i}[p2 + 1u]"
            else:
                r0, r1 = f"xv[p2 + {i}u * K8]", f"xv[p2 + {i}u * K8 + 1u]"
            m_blocks.append(f"""            {{
                float d, sx;
                {{
                    const bf16x8 a = {r0};
                    const float4 v0 = float4(a.lo);
                    const float4 v1 = float4(a.hi);
                    d = dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1));
                    const float4 t = v0 + v1;
                    sx = (t.x + t.y) + (t.z + t.w);
                }}
                {{
                    const bf16x8 a = {r1};
                    const float4 v0 = float4(a.lo);
                    const float4 v1 = float4(a.hi);
                    d += dot(v0, float4(wq.q2)) + dot(v1, float4(wq.q3));
                    const float4 t = v0 + v1;
                    sx += (t.x + t.y) + (t.z + t.w);
                }}
                acc{i} = fma(sc, d, fma(bi, sx, acc{i}));
            }}""")
        main_body = f"""    const device bf16x8* xv = (const device bf16x8*)x;
{ptrs}
    float {acc_decl};
    for (uint g = lane; g < K64; g += {lanes}u) {{
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p_base = g * 4u;
        {prag}
        for (uint c = 0u; c < 4u; ++c) {{
            const uint p = p_base + c;
            const u8x16 wq = wv[p];
            const uint p2 = p * 2u;
{chr(10).join(m_blocks)}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const uint K8 = K64 * 8u;
    if (row >= N) return;

{sc_decl}
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const size_t w_u32_base = size_t(row) * size_t(K64 * 16u);
        const size_t s_base = size_t(row) * size_t(K64);
        for (uint m = 0; m < {m_val}u; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint w_i = lane; w_i < K64 * 16u; w_i += {lanes}u) {{
                const uint g = w_i >> 4;
                const uint word = weight[w_u32_base + w_i];
                const float sc = float(scales[s_base + g]);
                const float bi = float(biases[s_base + g]);
                const uint k0 = w_i * 4u;
                acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
{main_body}
"""


def _make_q8_u8x16_halfw_source(
    *,
    lanes: int,
    m_val: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
    fp16_dot: bool = False,
) -> str:
    """Wave 8 (`W8-D0`) half-register 128-bit `u8x16` Q8(gs=64) kernel (`u8x16_hw` / `u8x16_hdot`).

    - Holds `half4 wl, wh` (4x 32-bit regs instead of 8x `float4` regs in `u8x16_m`!) while
      keeping full 128-bit `bf16x8` X loads (avoiding `u8x16_q4`'s 2x X-load penalty).
    - `fp16_dot=False` (`u8x16_hw`): exact FP32 `dot(float4(a), float4(w))` -> flat M=1..6!
    - `fp16_dot=True` (`u8x16_hdot`): FP16 `dot(half4(float4(a)), w)` -> 2x Apple7 G13 FP16 ALU
      and -8 live regs vs `u8x16_m` (for normal LLM activations `|x| < 65504`).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    unaligned_store = _q8_store_expr("acc", out_mode)
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
    reduces = "\n".join(f"    acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
    stores = "\n".join(
        f"        {{ const size_t oidx = {('size_t(row)' if i == 0 else f'size_t({i}) * size_t(N) + size_t(row)')}; "
        f"out[oidx] = {_q8_store_expr(f'acc{i}', out_mode)}; }}"
        for i in range(m_val)
    )

    if x_is_fp32:
        def _f32_dot(i: int, off_lo: int, off_hi: int) -> str:
            idx_lo = f"p4 + {off_lo}u" if i == 0 else f"p4 + {i}u * K4 + {off_lo}u"
            idx_hi = f"p4 + {off_hi}u" if i == 0 else f"p4 + {i}u * K4 + {off_hi}u"
            if fp16_dot:
                return f"            acc{i} += float(dot(half4(xv[{idx_lo}]), wl)) + float(dot(half4(xv[{idx_hi}]), wh));"
            return f"            acc{i} += dot(xv[{idx_lo}], float4(wl)) + dot(xv[{idx_hi}], float4(wh));"

        d0 = "\n".join(_f32_dot(i, 0, 1) for i in range(m_val))
        d1 = "\n".join(_f32_dot(i, 2, 3) for i in range(m_val))
        main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint K4 = K64 * 16u;
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
        {{
            const half4 wl = half4(fma(float4(wq.q0), sc, bi));
            const half4 wh = half4(fma(float4(wq.q1), sc, bi));
{d0}
        }}
        {{
            const half4 wl = half4(fma(float4(wq.q2), sc, bi));
            const half4 wh = half4(fma(float4(wq.q3), sc, bi));
{d1}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""
    else:
        use_ptrs = m_val <= 3
        ptrs = (
            "\n".join(
                f"    const device bf16x8* x{i} = xv + size_t({i}) * size_t(K8);"
                for i in range(1, m_val)
            )
            if use_ptrs
            else ""
        )

        def _bf_dot(i: int, p_expr: str) -> str:
            ref = f"xv[{p_expr}]" if i == 0 else (f"x{i}[{p_expr}]" if use_ptrs else f"xv[{p_expr} + {i}u * K8]")
            if fp16_dot:
                return f"            {{ const bf16x8 a = {ref}; acc{i} += float(dot(half4(float4(a.lo)), wl)) + float(dot(half4(float4(a.hi)), wh)); }}"
            return f"            {{ const bf16x8 a = {ref}; acc{i} += dot(float4(a.lo), float4(wl)) + dot(float4(a.hi), float4(wh)); }}"

        d0 = "\n".join(_bf_dot(i, "p2") for i in range(m_val))
        d1 = "\n".join(_bf_dot(i, "p2 + 1u") for i in range(m_val))
        main_body = f"""    const device bf16x8* xv = (const device bf16x8*)x;
{ptrs}
    float {acc_decl};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p2 = p * 2u;
        {{
            const half4 wl = half4(fma(float4(wq.q0), sc, bi));
            const half4 wh = half4(fma(float4(wq.q1), sc, bi));
{d0}
        }}
        {{
            const half4 wl = half4(fma(float4(wq.q2), sc, bi));
            const half4 wh = half4(fma(float4(wq.q3), sc, bi));
{d1}
        }}
    }}
{reduces}
    if (lane == 0) {{
{stores}
    }}"""

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const uint K8 = K64 * 8u;
    if (row >= N) return;

{sc_decl}
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const size_t w_u32_base = size_t(row) * size_t(K64 * 16u);
        const size_t s_base = size_t(row) * size_t(K64);
        for (uint m = 0; m < {m_val}u; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint w_i = lane; w_i < K64 * 16u; w_i += {lanes}u) {{
                const uint g = w_i >> 4;
                const uint word = weight[w_u32_base + w_i];
                const float sc = float(scales[s_base + g]);
                const float bi = float(biases[s_base + g]);
                const uint k0 = w_i * 4u;
                acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
{main_body}
"""


def _make_q8_u8x16_m123_source(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
) -> str:
    """Ultra-lean 128-bit coalesced `u8x16` affine Q8(gs=64) kernel strictly for `M = 1..3`.

    Eliminates `case 4..8` register & stack bloat from the Metal PSO while keeping the
    exact M1 Max G13-proven 128B-coalesced `u8x16` inner loop (`2.61 / 2.72 / 3.02 ms` on
    full `[262144, 3072]` `lm_head`, 328 / 315 / 283 GB/s!). Uniform G13 16B alignment guard.
    """
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    unaligned_store = _q8_store_expr("acc", out_mode)
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""

    def _emit_store(m_idx: int) -> str:
        idx = "size_t(row)" if m_idx == 0 else f"size_t({m_idx}) * size_t(N) + size_t(row)"
        expr = _q8_store_expr(f"acc{m_idx}", out_mode)
        return f"{{ const size_t oidx = {idx}; out[oidx] = {expr}; }}"

    if x_is_fp32:
        loop_store = _q8_store_expr("v", out_mode)
        main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint x_stride = K64 * 16u;
    float acc[3] = {{0.0f, 0.0f, 0.0f}};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
        {{
            const float4 wl = fma(float4(wq.q0), sc, bi);
            const float4 wh = fma(float4(wq.q1), sc, bi);
            for (uint m = 0; m < M; ++m) {{
                const uint off = m * x_stride + p4;
                acc[m] += dot(xv[off], wl) + dot(xv[off + 1u], wh);
            }}
        }}
        {{
            const float4 wl = fma(float4(wq.q2), sc, bi);
            const float4 wh = fma(float4(wq.q3), sc, bi);
            for (uint m = 0; m < M; ++m) {{
                const uint off = m * x_stride + p4 + 2u;
                acc[m] += dot(xv[off], wl) + dot(xv[off + 1u], wh);
            }}
        }}
    }}
    for (uint m = 0; m < M; ++m) {{
        const float v = {reduce_fn}(acc[m]);
        if (lane == 0) {{
            const size_t oidx = size_t(m) * size_t(N) + size_t(row);
            out[oidx] = {loop_store};
        }}
    }}"""
    else:
        cases: list[str] = []
        for m_val in (1, 2, 3):
            hdr = f"case {m_val}:" if m_val < 3 else "default:"
            acc_decl = ", ".join(f"acc{i} = 0.0f" for i in range(m_val))
            ptrs = "\n".join(
                f"            const device bf16x8* x{i} = xv + size_t({i}) * size_t(K8);"
                for i in range(1, m_val)
            )
            dots0 = [
                "                    { bf16x8 a = xv[p2]; acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }",
            ] + [
                f"                    {{ bf16x8 a = x{i}[p2]; acc{i} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
                for i in range(1, m_val)
            ]
            dots1 = [
                "                    { bf16x8 a = xv[p2 + 1u]; acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }",
            ] + [
                f"                    {{ bf16x8 a = x{i}[p2 + 1u]; acc{i} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
                for i in range(1, m_val)
            ]
            reduces = "\n".join(f"            acc{i} = {reduce_fn}(acc{i});" for i in range(m_val))
            stores = "\n".join(f"                {_emit_store(i)}" for i in range(m_val))
            cases.append(
                f"""        {hdr} {{
            float {acc_decl};
{ptrs}
            for (uint p = lane; p < K16; p += {lanes}u) {{
                const uint g = p >> 2;
                const u8x16 wq = wv[p];
                const float sc = float(sc_row[g]);
                const float bi = float(bi_row[g]);
                const uint p2 = p * 2u;
                {{
                    const float4 wl = fma(float4(wq.q0), sc, bi);
                    const float4 wh = fma(float4(wq.q1), sc, bi);
{chr(10).join(dots0)}
                }}
                {{
                    const float4 wl = fma(float4(wq.q2), sc, bi);
                    const float4 wh = fma(float4(wq.q3), sc, bi);
{chr(10).join(dots1)}
                }}
            }}
{reduces}
            if (lane == 0) {{
{stores}
            }}
            break;
        }}"""
            )
        main_body = f"""    const device bf16x8* xv = (const device bf16x8*)x;
    switch (M) {{
{chr(10).join(cases)}
    }}"""

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const uint K8 = K64 * 8u;
    const uint M = x_shape[0];
    if (row >= N) return;

{sc_decl}
    // Apple G13 (M1 Max) silently truncates unaligned 8/16-byte vector pointer casts;
    // uniform branch has 0 overhead on aligned buffers and preserves bit-exactness on offset slices.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const size_t w_u32_base = size_t(row) * size_t(K64 * 16u);
        const size_t s_base = size_t(row) * size_t(K64);
        for (uint m = 0; m < M; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint w_i = lane; w_i < K64 * 16u; w_i += {lanes}u) {{
                const uint g = w_i >> 4;
                const uint word = weight[w_u32_base + w_i];
                const float sc = float(scales[s_base + g]);
                const float bi = float(biases[s_base + g]);
                const uint k0 = w_i * 4u;
                acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
{main_body}
"""


def _make_q8_runtime_m_source(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,  # "bf16" | "fp32" | "crelu2_bf16" | "bf16_add"
) -> str:
    """Build a single-PSO runtime-M (`1..8`) register-lean 128-bit `u8x16` affine Q8(gs=64) kernel.

    - For FP32 `x`: coalesced 4-lanes/group `u8x16` + `float4` with `for (m = 0; m < M; ++m)`
      (tight 512B L1 footprint across 8 lanes; beats group-outer wide by +25% on FP32 `x`
      at `M=4..8`!).
    - For BF16 `x` (`variant="u8x16_mloop"`): unrolled `M=1, 2` scalar accumulators +
      register-lean `for (m = 0; m < M; ++m)` for `M=3..8` (no `case 3..8` register bloat).
    - Uniform 16-byte M1 Max G13 alignment guard on `(weight | x)` with scalar fallback.
    """
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)

    unaligned_store = _q8_store_expr("acc", out_mode)
    loop_store = _q8_store_expr("v", out_mode)

    if x_is_fp32:
        main_body = f"""    const device float4* xv = (const device float4*)x;
    const uint x_stride = K64 * 16u;
    float acc[{MAX_SKINNY_Q8_M}] = {{0.0f}};
    for (uint p = lane; p < K16; p += {lanes}u) {{
        const uint g = p >> 2;
        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
        {{
            const float4 wl = fma(float4(wq.q0), sc, bi);
            const float4 wh = fma(float4(wq.q1), sc, bi);
            for (uint m = 0; m < M; ++m) {{
                const uint off = m * x_stride + p4;
                acc[m] += dot(xv[off], wl) + dot(xv[off + 1u], wh);
            }}
        }}
        {{
            const float4 wl = fma(float4(wq.q2), sc, bi);
            const float4 wh = fma(float4(wq.q3), sc, bi);
            for (uint m = 0; m < M; ++m) {{
                const uint off = m * x_stride + p4 + 2u;
                acc[m] += dot(xv[off], wl) + dot(xv[off + 1u], wh);
            }}
        }}
    }}
    for (uint m = 0; m < M; ++m) {{
        const float v = {reduce_fn}(acc[m]);
        if (lane == 0) {{
            const size_t oidx = size_t(m) * size_t(N) + size_t(row);
            out[oidx] = {loop_store};
        }}
    }}"""
    else:
        store0 = _q8_store_expr("acc0", out_mode)
        store1 = _q8_store_expr("acc1", out_mode)
        main_body = f"""    const device bf16x8* xv = (const device bf16x8*)x;
    if (M == 1u) {{
        float acc0 = 0.0f;
        for (uint p = lane; p < K16; p += {lanes}u) {{
            const uint g = p >> 2;
            const u8x16 wq = wv[p];
            const float sc = float(sc_row[g]);
            const float bi = float(bi_row[g]);
            const uint p2 = p * 2u;
            {{
                const float4 wl = fma(float4(wq.q0), sc, bi);
                const float4 wh = fma(float4(wq.q1), sc, bi);
                const bf16x8 a = xv[p2];
                acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
            }}
            {{
                const float4 wl = fma(float4(wq.q2), sc, bi);
                const float4 wh = fma(float4(wq.q3), sc, bi);
                const bf16x8 a = xv[p2 + 1u];
                acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
            }}
        }}
        acc0 = {reduce_fn}(acc0);
        if (lane == 0) {{
            const size_t oidx = size_t(row);
            out[oidx] = {store0};
        }}
    }} else if (M == 2u) {{
        float acc0 = 0.0f, acc1 = 0.0f;
        const device bf16x8* x1 = xv + size_t(K8);
        for (uint p = lane; p < K16; p += {lanes}u) {{
            const uint g = p >> 2;
            const u8x16 wq = wv[p];
            const float sc = float(sc_row[g]);
            const float bi = float(bi_row[g]);
            const uint p2 = p * 2u;
            {{
                const float4 wl = fma(float4(wq.q0), sc, bi);
                const float4 wh = fma(float4(wq.q1), sc, bi);
                {{ const bf16x8 a = xv[p2]; acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}
                {{ const bf16x8 a = x1[p2]; acc1 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}
            }}
            {{
                const float4 wl = fma(float4(wq.q2), sc, bi);
                const float4 wh = fma(float4(wq.q3), sc, bi);
                {{ const bf16x8 a = xv[p2 + 1u]; acc0 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}
                {{ const bf16x8 a = x1[p2 + 1u]; acc1 += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}
            }}
        }}
        acc0 = {reduce_fn}(acc0);
        acc1 = {reduce_fn}(acc1);
        if (lane == 0) {{
            {{ const size_t oidx = size_t(row); out[oidx] = {store0}; }}
            {{ const size_t oidx = size_t(N) + size_t(row); out[oidx] = {store1}; }}
        }}
    }} else {{
        float acc[{MAX_SKINNY_Q8_M}] = {{0.0f}};
        for (uint p = lane; p < K16; p += {lanes}u) {{
            const uint g = p >> 2;
            const u8x16 wq = wv[p];
            const float sc = float(sc_row[g]);
            const float bi = float(bi_row[g]);
            const uint p2 = p * 2u;
            {{
                const float4 wl = fma(float4(wq.q0), sc, bi);
                const float4 wh = fma(float4(wq.q1), sc, bi);
                for (uint m = 0; m < M; ++m) {{
                    const bf16x8 a = xv[m * K8 + p2];
                    acc[m] += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                }}
            }}
            {{
                const float4 wl = fma(float4(wq.q2), sc, bi);
                const float4 wh = fma(float4(wq.q3), sc, bi);
                for (uint m = 0; m < M; ++m) {{
                    const bf16x8 a = xv[m * K8 + p2 + 1u];
                    acc[m] += dot(float4(a.lo), wl) + dot(float4(a.hi), wh);
                }}
            }}
        }}
        for (uint m = 0; m < M; ++m) {{
            const float v = {reduce_fn}(acc[m]);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {loop_store};
            }}
        }}
    }}"""

    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""

    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4;
    const uint K8 = K64 * 8;
    const uint M = x_shape[0];
    if (row >= N) return;

{sc_decl}
    // Apple G13 (M1 Max) silently truncates unaligned 8/16-byte vector pointer casts;
    // uniform branch has 0 overhead on aligned buffers and preserves bit-exactness on offset slices.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K = K64 * 64;
        const size_t w_u32_base = size_t(row) * size_t(K64 * 16);
        const size_t s_base = size_t(row) * size_t(K64);
        for (uint m = 0; m < M; ++m) {{
            float acc = 0.0f;
            const size_t x_base = size_t(m) * size_t(K);
            for (uint w_i = lane; w_i < K64 * 16; w_i += {lanes}u) {{
                const uint g = w_i >> 4;
                const uint word = weight[w_u32_base + w_i];
                const float sc = float(scales[s_base + g]);
                const float bi = float(biases[s_base + g]);
                const uint k0 = w_i * 4;
                acc = fma(float(x[x_base + k0 + 0]), fma(float(word & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 1]), fma(float((word >> 8) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 2]), fma(float((word >> 16) & 255u), sc, bi), acc);
                acc = fma(float(x[x_base + k0 + 3]), fma(float((word >> 24) & 255u), sc, bi), acc);
            }}
            acc = {reduce_fn}(acc);
            if (lane == 0) {{
                const size_t oidx = size_t(m) * size_t(N) + size_t(row);
                out[oidx] = {unaligned_store};
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
{main_body}
"""


def _make_q8_scalar_source(
    *,
    lanes: int,
    out_mode: str,
) -> str:
    """Address-space-agnostic scalar fallback for tiny buffers (<= 64 B) bound in `constant`."""
    assert out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    lane_mask, row_shift, reduce_fn = _q8_lane_params(lanes)
    store_expr = (
        "acc"
        if out_mode == "fp32"
        else (
            "bfloat(acc)"
            if out_mode == "bf16"
            else (
                "bfloat(float(bfloat(acc)) + float(residual[oidx]))"
                if out_mode == "bf16_add"
                else "apply_crelu2_bf16(acc, clamp_sc)"
            )
        )
    )
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""
    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row = tid >> {row_shift};
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K_U32 = K64 * 16;
    const uint K = K64 * 64;
    const uint M = x_shape[0];
    if (row >= N) return;

{sc_decl}
    const size_t w_base = size_t(row) * size_t(K_U32);
    const size_t s_base = size_t(row) * size_t(K64);
    for (uint m = 0; m < M; ++m) {{
        float acc = 0.0f;
        const size_t x_base = size_t(m) * size_t(K);
        for (uint w_i = lane; w_i < K_U32; w_i += {lanes}u) {{
            const uint g = w_i >> 4;
            const uint word = weight[w_base + w_i];
            const float sc = float(scales[s_base + g]);
            const float bi = float(biases[s_base + g]);
            const uint k0 = w_i * 4;
            acc = fma(float(x[x_base + k0 + 0]), fma(float(word & 255u), sc, bi), acc);
            acc = fma(float(x[x_base + k0 + 1]), fma(float((word >> 8) & 255u), sc, bi), acc);
            acc = fma(float(x[x_base + k0 + 2]), fma(float((word >> 16) & 255u), sc, bi), acc);
            acc = fma(float(x[x_base + k0 + 3]), fma(float((word >> 24) & 255u), sc, bi), acc);
        }}
        acc = {reduce_fn}(acc);
        if (lane == 0) {{
            const size_t oidx = size_t(m) * size_t(N) + size_t(row);
            out[oidx] = {store_expr};
        }}
    }}
"""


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
# Kernel & scalar caches (compiled ONCE per kernel kind, NEVER per M!)
# ---------------------------------------------------------------------------
_Q8_KERNEL_CACHE: dict[str, Any] = {}
_Q8_F32_SCALAR_CACHE: dict[float, mx.array] = {}

# Wave 14 (`W14-D0`): hoisted module-level constants & fast dispatch caches
# (eliminates ~225x/step per-call list/tuple/template allocations & attribute hops!).
_MX_GPU = mx.gpu
_MX_BF16 = mx.bfloat16
_MX_F32 = mx.float32
_MX_F16 = mx.float16
_MX_U32 = mx.uint32
_VALID_META_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_TEMPLATE_T_META: dict[Any, list[tuple[str, Any]]] = {
    mx.bfloat16: [("T_META", mx.bfloat16)],
    mx.float16: [("T_META", mx.float16)],
    mx.float32: [("T_META", mx.float32)],
}
_TEMPLATE_SW_LOG: tuple[list[tuple[str, int]], ...] = (
    [("SW_LOG", 0)],
    [("SW_LOG", 1)],
    [("SW_LOG", 2)],
    [("SW_LOG", 3)],
)
_EMPTY_TPL: list[Any] = []
_OUT_DT_BF16: list[Any] = [mx.bfloat16]
_OUT_DT_F16: list[Any] = [mx.float16]
_OUT_DT_F32: list[Any] = [mx.float32]
_OUT_DT_F32_2: list[Any] = [mx.float32, mx.float32]
_OUT_DT_BF16_2: list[Any] = [mx.bfloat16, mx.bfloat16]
_OUT_DT_BF16_F32: list[Any] = [mx.bfloat16, mx.float32]
_VALID_X_DECODE_DTYPES = (_MX_BF16, _MX_F16)
_TG_32 = (32, 1, 1)
_TG_64 = (64, 1, 1)
_TG_128 = (128, 1, 1)
_TG_256 = (256, 1, 1)
_W12_DISPATCH_CACHE: dict[tuple[Any, ...], tuple[Any, Any, tuple[int, int, int], tuple[int, int, int], list[tuple[int, int]], list[Any]]] = {}
_HEAD_W10_DISPATCH_CACHE: dict[tuple[Any, ...], tuple[Any, Any, tuple[int, int, int], tuple[int, int, int], list[tuple[int, int]]]] = {}
_HEAD_BMAX_DISPATCH_CACHE: dict[tuple[Any, ...], tuple[Any, Any, tuple[int, int, int], tuple[int, int, int], list[tuple[int, int]]]] = {}
_Q8_HEAD_PREDEQ_BMAX_SET: frozenset[str] = frozenset(
    ("r4_fpre_sp", "r4_hpre_sp", "r4_fpre", "r4_hpre", "r2_fpre", "r2_hpre", "r2_fpre_q4")
)


def _qmm_safe(
    x: mx.array,
    w: mx.array,
    s: mx.array,
    b: mx.array,
    *,
    transpose: bool = True,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    mode: str = "affine",
) -> mx.array:
    """Fallback `mx.quantized_matmul` that prevents silent FP32 promotion on W19 `float16` x + `bfloat16` scales."""
    xq = x.astype(s.dtype) if (x.dtype == _MX_F16 and s.dtype == _MX_BF16) else x
    return mx.quantized_matmul(
        xq, w, scales=s, biases=b, transpose=transpose, group_size=group_size, bits=bits, mode=mode
    )


def _x_dtype_tag(dt: Any) -> str:
    if dt == _MX_F16:
        return "f16"
    if dt == _MX_F32:
        return "f32"
    return "bf16"
_W12_TRUNK_DECODE_SET: frozenset[str] = (
    frozenset(W12_TRUNK_DECODE_VARIANTS)
    | frozenset(W14_TRUNK_DECODE_VARIANTS)
    | frozenset(W15_TRUNK_DECODE_VARIANTS)
    | frozenset(W16_TRUNK_DECODE_VARIANTS)
    | frozenset(W17_TRUNK_DECODE_VARIANTS)
    | frozenset(W18_TRUNK_DECODE_VARIANTS)
    | frozenset(W21_TRUNK_DECODE_VARIANTS)
)
_W14_TRUNK_DECODE_SET: frozenset[str] = frozenset(W14_TRUNK_DECODE_VARIANTS)
_W15_TRUNK_DECODE_SET: frozenset[str] = frozenset(W15_TRUNK_DECODE_VARIANTS)
_W16_TRUNK_DECODE_SET: frozenset[str] = (
    frozenset(W16_TRUNK_DECODE_VARIANTS)
    | frozenset(W17_TRUNK_DECODE_VARIANTS)
    | frozenset(W18_TRUNK_DECODE_VARIANTS)
)
_W21_RXW_DECODE_SET: frozenset[str] = frozenset(W21_RXW_DECODE_VARIANTS)
_W21_PREDEQ_DECODE_SET: frozenset[str] = frozenset(W21_PREDEQ_DECODE_VARIANTS)
_W21_M8_MMA_DECODE_SET: frozenset[str] = frozenset(W21_M8_MMA_DECODE_VARIANTS)
_W21_TRUNK_DECODE_SET: frozenset[str] = frozenset(W21_TRUNK_DECODE_VARIANTS)
_W21_HEAD_SET: frozenset[str] = frozenset(W21_HEAD_VARIANTS)
_NATIVE_F16_TRUNK_DECODE_SET: frozenset[str] = _W16_TRUNK_DECODE_SET | _W21_TRUNK_DECODE_SET
_W16_HEAD_SET: frozenset[str] = (
    frozenset(W16_HEAD_VARIANTS)
    | frozenset(W17_HEAD_VARIANTS)
    | frozenset(W18_HEAD_VARIANTS)
)
_W17_SPARSE_COL_SET: frozenset[str] = frozenset(W17_SPARSE_COL_VARIANTS) | frozenset(W19_SPARSE_COL_VARIANTS)
_W19_SPARSE_COL_SET: frozenset[str] = frozenset(W19_SPARSE_COL_VARIANTS)
_W17_COL_PREFILL_MMA_SET: frozenset[str] = frozenset(W17_COL_PREFILL_MMA_VARIANTS)
_Q8_HEAD_W10_SET: frozenset[str] = frozenset(Q8_HEAD_W10_VARIANTS)


def _w16_k_bucket(k_in: int) -> int:
    if (k_in & 1023) == 0:
        return 3
    if (k_in & 511) == 0:
        return 2
    if (k_in & 255) == 0:
        return 1
    return 0


def _fast_m_rows(x: mx.array) -> int:
    nd = x.ndim
    if nd == 3:
        return x.shape[0] * x.shape[1]
    if nd == 2:
        return x.shape[0]
    m = 1
    for d in x.shape[:-1]:
        m *= d
    return m


def _cached_f32_scalar(val: float) -> mx.array:
    key = float(val)
    arr = _Q8_F32_SCALAR_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        _Q8_F32_SCALAR_CACHE[key] = arr
    return arr


def _get_q8_kernel(
    *,
    lanes: int,
    x_is_fp32: bool,
    out_mode: str,
    vectorized: bool,
    variant: str = "u8x16_m123",
    m_val: int = 1,
) -> Any:
    if not vectorized:
        name = f"m1max_q8_gs64_l{lanes}_{out_mode}_scalar"
    elif variant in ("wide_u1", "wide_u0", "wide_s4"):
        name = f"m1max_q8_gs64_l{lanes}_{out_mode}_{variant}"
    elif variant in ("u8x16_m", "u8x16_q4", "u8x16_g64", "u8x16_hw", "u8x16_hdot"):
        x_tag = "f32" if x_is_fp32 else "bf16"
        name = f"m1max_q8_gs64_l{lanes}_{x_tag}_{out_mode}_{variant}{m_val}"
    elif variant in ("u8x16_m123", "u8x16_mloop"):
        x_tag = "f32" if x_is_fp32 else "bf16"
        name = f"m1max_q8_gs64_l{lanes}_{x_tag}_{out_mode}_{variant}"
    else:
        raise ValueError(
            f"Unsupported Q8 variant={variant!r}; expected 'u8x16_g64', 'u8x16_hw', "
            f"'u8x16_hdot', 'u8x16_m', 'u8x16_q4', 'u8x16_m123', 'u8x16_mloop', "
            f"'wide_u1', 'wide_u0', or 'wide_s4'"
        )
    k = _Q8_KERNEL_CACHE.get(name)
    if k is not None:
        return k
    inputs = ["x", "weight", "scales", "biases"]
    if out_mode == "crelu2_bf16":
        inputs.append("clamp_scale")
    elif out_mode == "bf16_add":
        inputs.append("residual")
    if not vectorized:
        source = _make_q8_scalar_source(lanes=lanes, out_mode=out_mode)
    elif variant == "wide_u1":
        source = _make_q8_wide_tpl_source(lanes=lanes, out_mode=out_mode, sub=8, unroll_sc=True)
    elif variant == "wide_u0":
        source = _make_q8_wide_tpl_source(lanes=lanes, out_mode=out_mode, sub=8, unroll_sc=False)
    elif variant == "wide_s4":
        source = _make_q8_wide_tpl_source(lanes=lanes, out_mode=out_mode, sub=4, unroll_sc=False)
    elif variant == "u8x16_m":
        source = _make_q8_u8x16_per_m_source(
            lanes=lanes, m_val=m_val, x_is_fp32=x_is_fp32, out_mode=out_mode, quarter_split=False
        )
    elif variant == "u8x16_q4":
        source = _make_q8_u8x16_per_m_source(
            lanes=lanes, m_val=m_val, x_is_fp32=x_is_fp32, out_mode=out_mode, quarter_split=True
        )
    elif variant == "u8x16_g64":
        source = _make_q8_u8x16_g64_source(
            lanes=lanes, m_val=m_val, x_is_fp32=x_is_fp32, out_mode=out_mode
        )
    elif variant == "u8x16_hw":
        source = _make_q8_u8x16_halfw_source(
            lanes=lanes, m_val=m_val, x_is_fp32=x_is_fp32, out_mode=out_mode, fp16_dot=False
        )
    elif variant == "u8x16_hdot":
        source = _make_q8_u8x16_halfw_source(
            lanes=lanes, m_val=m_val, x_is_fp32=x_is_fp32, out_mode=out_mode, fp16_dot=True
        )
    elif variant == "u8x16_m123":
        source = _make_q8_u8x16_m123_source(lanes=lanes, x_is_fp32=x_is_fp32, out_mode=out_mode)
    else:
        source = _make_q8_runtime_m_source(lanes=lanes, x_is_fp32=x_is_fp32, out_mode=out_mode)
    k = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        source=source,
        header=_Q8_HEADER,
    )
    _Q8_KERNEL_CACHE[name] = k
    return k


def _dispatch_q8_metal(
    x_2d: mx.array,
    w_2d: mx.array,
    s_2d: mx.array,
    b_2d: mx.array,
    *,
    out_mode: str,
    out_dtype: mx.Dtype,
    extra_inputs: list[mx.array] | None = None,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
) -> mx.array:
    m_rows = x_2d.shape[0]
    n_out = w_2d.shape[0]
    x_is_fp32 = x_2d.dtype == mx.float32
    if variant is None:
        if x_is_fp32:
            use_variant = "u8x16_m123" if m_rows <= 3 else "u8x16_mloop"
        else:
            use_variant = DEFAULT_Q8_HEAD_VARIANT if out_mode == "fp32" else DEFAULT_Q8_TRUNK_VARIANT
    else:
        use_variant = variant
    if use_variant == "u8x16_m123" and m_rows > 3:
        use_variant = "u8x16_mloop"
    vectorized = (x_2d.nbytes > 64) and (w_2d.nbytes > 64) and (s_2d.nbytes > 64)
    lanes, tg = _choose_q8_lanes_and_tg(n_out, lane_mode=lane_mode, threadgroup_size=threadgroup_size)
    kernel = _get_q8_kernel(
        lanes=lanes,
        x_is_fp32=x_is_fp32,
        out_mode=out_mode,
        vectorized=vectorized,
        variant=use_variant,
        m_val=m_rows,
    )
    if not vectorized:
        tpl: list[tuple[str, Any]] = []
    elif use_variant in ("wide_u1", "wide_u0", "wide_s4"):
        tpl = [("NV", m_rows), ("T_META", s_2d.dtype), ("T_X", x_2d.dtype)]
    else:
        tpl = [("T_META", s_2d.dtype)]
    inputs = [x_2d, w_2d, s_2d, b_2d]
    if extra_inputs:
        inputs.extend(extra_inputs)
    (out_2d,) = kernel(
        inputs=inputs,
        template=tpl,
        grid=(_pad_grid_x(n_out * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[out_dtype],
    )
    return out_2d


def _clamped_relu2_fallback(x: mx.array, clamp_scale: float) -> mx.array:
    total = x.size
    if total == 0 or mx.default_device() != mx.gpu:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(x.dtype)
        relu = mx.maximum(clamped, 0)
        return relu * relu
    k = _Q8_KERNEL_CACHE.get("m1max_q8_crelu2_fb")
    if k is None:
        k = mx.fast.metal_kernel(
            name="m1max_q8_crelu2_fb",
            input_names=["x", "clamp_scale"],
            output_names=["out"],
            source=_CLAMPED_RELU2_SAFE_SOURCE,
        )
        _Q8_KERNEL_CACHE["m1max_q8_crelu2_fb"] = k
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = k(
        inputs=[mx.contiguous(x.reshape(-1)), _cached_f32_scalar(clamp_scale)],
        template=[("T_IO", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


def _choose_q8_lanes_and_tg(
    n_out: int, lane_mode: str = "auto", threadgroup_size: int | None = None
) -> tuple[int, int]:
    if lane_mode == "8":
        lanes = 8
    elif lane_mode == "16":
        lanes = 16
    elif lane_mode == "32":
        lanes = 32
    elif lane_mode == "auto":
        lanes = 32 if n_out < SMALL_N_Q8_32LANE_THRESHOLD else 8
    else:
        raise ValueError(f"Unsupported lane_mode={lane_mode!r}; expected 'auto', '8', '16', or '32'")
    if threadgroup_size is not None:
        tg = threadgroup_size
    elif lanes == 32:
        tg = DEFAULT_Q8_TG_32LANE
    elif lanes == 16:
        tg = DEFAULT_Q8_TG_16LANE
    else:
        tg = DEFAULT_Q8_TG_8LANE
    return lanes, tg


def _pad_grid_x(total_threads: int, tg: int) -> int:
    return ((total_threads + tg - 1) // tg) * tg


def _is_supported_q8_gs64(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    k_in: int,
    group_size: int,
    bits: int,
) -> bool:
    return (
        bits == Q8_BITS
        and group_size == Q8_GROUP_SIZE
        and k_in > 0
        and (k_in % Q8_GROUP_SIZE) == 0
        and weight.ndim == 2
        and weight.dtype == mx.uint32
        and weight.shape[1] == (k_in // 4)
        and scales.shape == (weight.shape[0], k_in // Q8_GROUP_SIZE)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in (mx.bfloat16, mx.float16, mx.float32)
    )


def should_use_custom_m1_q8(n_out: int, k_in: int) -> bool:
    """Policy hook deciding whether M=1 skinny_q8_gemv uses custom Metal vs MLX."""
    del n_out, k_in
    return DEFAULT_USE_CUSTOM_M1_Q8_GEMV


# ---------------------------------------------------------------------------
# 1. `q8_decode_head` — Zero-Recompile Runtime-M Q8(gs=64) -> FP32 Logits
#    + Wave 10 (`W10-D3`) G13 M=3..6 LSU-Wall-Smashing Variants
# ---------------------------------------------------------------------------
_Q8_HEAD_MMA_HEADER = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct bf16x8 {
    metal::vec<bfloat, 4> lo;
    metal::vec<bfloat, 4> hi;
};

struct h16x8 {
    half4 lo;
    half4 hi;
};

struct u8x16 {
    uchar4 q0;
    uchar4 q1;
    uchar4 q2;
    uchar4 q3;
};

inline short2 sg_frag_coord(ushort lane_id) {
    const short qid = lane_id >> 2;
    const short fm = (qid & 4) + ((lane_id >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((lane_id & 1) << 1);
    return short2(fn, fm);
}
"""


def _make_q8_head_tgx_source(*, m_val: int, mode: str, tile_k: int = 512) -> str:
    """Wave 10 (`W10-D3`) TG-SRAM-cached `bf16x8 Xsh[M][tile_k/8]` FP32-logits `lm_head`.

    Eliminates Apple7 G13's `R_ROW=1` L1D LSU load-issue cliff at `M=3..6`:
    - 16x (`bf`/`qdot`/`hw`) to 32x (`r2`) fewer L1D X-loads, zero L1D W/X cache contention.
    - 4-way simdgroup TG SRAM broadcast (all 4 rows in a simdgroup read identical `Xsh[m][loc2]`),
      bank-conflict-free 32B stride, only `M` KiB TG SRAM (`4 KiB` @ M=4, `6 KiB` @ M=6).
    - `tile_k=512` -> only 6 tile loads across `K=3072`, handles any `K % 64 == 0` & arbitrary `N`.
    - Uniform Apple7 G13 16-byte alignment guard -> exact scalar fallback on offset slices.
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert mode in ("bf", "qdot", "hw", "r2")
    assert tile_k % 64 == 0
    tile_k8 = tile_k // 8
    tile_k16 = tile_k // 16
    tile_iters = tile_k16 // 8

    if mode == "r2":
        acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(2) for m in range(m_val))
        m_body = "\n".join(
            f"""                    {{
                        float d0, d1, sx;
                        {{
                            const bf16x8 a = Xsh[{m}][loc2];
                            const float4 v0 = float4(a.lo);
                            const float4 v1 = float4(a.hi);
                            d0 = dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1));
                            d1 = dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1));
                            const float4 t = v0 + v1;
                            sx = (t.x + t.y) + (t.z + t.w);
                        }}
                        {{
                            const bf16x8 a = Xsh[{m}][loc2 + 1u];
                            const float4 v0 = float4(a.lo);
                            const float4 v1 = float4(a.hi);
                            d0 += dot(v0, float4(wq0.q2)) + dot(v1, float4(wq0.q3));
                            d1 += dot(v0, float4(wq1.q2)) + dot(v1, float4(wq1.q3));
                            const float4 t = v0 + v1;
                            sx += (t.x + t.y) + (t.z + t.w);
                        }}
                        a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                        a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
                    }}"""
            for m in range(m_val)
        )
        inner_body = f"""                    const uint g = p >> 2;
                    const u8x16 wq0 = wv0[p];
                    const u8x16 wq1 = wv1[p];
                    const float s0 = float(sc0[g]), b0 = float(bi0[g]);
                    const float s1 = float(sc1[g]), b1 = float(bi1[g]);
                    const uint loc2 = p_loc * 2u;
{m_body}"""
        reduces = "\n".join(
            f"    a{r}_{m} = reduce_8lane(a{r}_{m});" for r in range(2) for m in range(m_val)
        )
        st0 = "\n".join(
            f"        out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row)] = a0_{m};"
            for m in range(m_val)
        )
        st1 = "\n".join(
            f"            out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row + 1u)] = a1_{m};"
            for m in range(m_val)
        )
        row_expr = "const uint row = (gtid >> 3) * 2u;"
        unaligned_rows = f"""        for (uint dr = 0u; dr < 2u; ++dr) {{
            const uint r = row + dr;
            if (r < N) {{
                const size_t w_base = size_t(r) * size_t(K_U32);
                const size_t s_base = size_t(r) * size_t(K64);
                for (uint m = 0u; m < {m_val}u; ++m) {{
                    float acc = 0.0f;
                    const size_t x_base = size_t(m) * size_t(K);
                    for (uint w_i = lane; w_i < K_U32; w_i += 8u) {{
                        const uint g = w_i >> 4;
                        const uint word = weight[w_base + w_i];
                        const float sc = float(scales[s_base + g]);
                        const float bi = float(biases[s_base + g]);
                        const uint k0 = w_i * 4u;
                        acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
                    }}
                    acc = reduce_8lane(acc);
                    if (lane == 0u) {{
                        out[size_t(m) * size_t(N) + size_t(r)] = acc;
                    }}
                }}
            }}
        }}"""
        ptr_setup = """    const uint valid_r0 = row < N ? row : (N - 1u);
    const uint valid_r1 = (row + 1u) < N ? (row + 1u) : (N - 1u);
    const device u8x16* wv0 = (const device u8x16*)weight + size_t(valid_r0) * size_t(K16);
    const device u8x16* wv1 = (const device u8x16*)weight + size_t(valid_r1) * size_t(K16);
    const device T_META* sc0 = scales + size_t(valid_r0) * size_t(K64);
    const device T_META* bi0 = biases + size_t(valid_r0) * size_t(K64);
    const device T_META* sc1 = scales + size_t(valid_r1) * size_t(K64);
    const device T_META* bi1 = biases + size_t(valid_r1) * size_t(K64);"""
        store_block = f"""    if (lane == 0u) {{
{st0}
        if (row + 1u < N) {{
{st1}
        }}
    }}"""
    else:
        acc_decl = ", ".join(f"acc{m} = 0.0f" for m in range(m_val))
        reduces = "\n".join(f"    acc{m} = reduce_8lane(acc{m});" for m in range(m_val))
        stores = "\n".join(
            f"        out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row)] = acc{m};"
            for m in range(m_val)
        )
        row_expr = "const uint row = gtid >> 3;"
        unaligned_rows = f"""        if (row < N) {{
            const size_t w_base = size_t(row) * size_t(K_U32);
            const size_t s_base = size_t(row) * size_t(K64);
            for (uint m = 0u; m < {m_val}u; ++m) {{
                float acc = 0.0f;
                const size_t x_base = size_t(m) * size_t(K);
                for (uint w_i = lane; w_i < K_U32; w_i += 8u) {{
                    const uint g = w_i >> 4;
                    const uint word = weight[w_base + w_i];
                    const float sc = float(scales[s_base + g]);
                    const float bi = float(biases[s_base + g]);
                    const uint k0 = w_i * 4u;
                    acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                    acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                    acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                    acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
                }}
                acc = reduce_8lane(acc);
                if (lane == 0u) {{
                    out[size_t(m) * size_t(N) + size_t(row)] = acc;
                }}
            }}
        }}"""
        ptr_setup = """    const uint valid_row = row < N ? row : (N - 1u);
    const device u8x16* wv = (const device u8x16*)weight + size_t(valid_row) * size_t(K16);
    const device T_META* sc_row = scales + size_t(valid_row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(valid_row) * size_t(K64);"""
        store_block = f"""    if (lane == 0u) {{
{stores}
    }}"""
        if mode == "qdot":
            m_body = "\n".join(
                f"""                    {{
                        float d, sx;
                        {{
                            const bf16x8 a = Xsh[{m}][loc2];
                            const float4 v0 = float4(a.lo);
                            const float4 v1 = float4(a.hi);
                            d = dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1));
                            const float4 t = v0 + v1;
                            sx = (t.x + t.y) + (t.z + t.w);
                        }}
                        {{
                            const bf16x8 a = Xsh[{m}][loc2 + 1u];
                            const float4 v0 = float4(a.lo);
                            const float4 v1 = float4(a.hi);
                            d += dot(v0, float4(wq.q2)) + dot(v1, float4(wq.q3));
                            const float4 t = v0 + v1;
                            sx += (t.x + t.y) + (t.z + t.w);
                        }}
                        acc{m} = fma(sc, d, fma(bi, sx, acc{m}));
                    }}"""
                for m in range(m_val)
            )
            inner_body = f"""                    const uint g = p >> 2;
                    const u8x16 wq = wv[p];
                    const float sc = float(sc_row[g]);
                    const float bi = float(bi_row[g]);
                    const uint loc2 = p_loc * 2u;
{m_body}"""
        elif mode == "hw":
            d0 = "\n".join(
                f"                        {{ const bf16x8 a = Xsh[{m}][loc2]; acc{m} += dot(float4(a.lo), float4(wl)) + dot(float4(a.hi), float4(wh)); }}"
                for m in range(m_val)
            )
            d1 = "\n".join(
                f"                        {{ const bf16x8 a = Xsh[{m}][loc2 + 1u]; acc{m} += dot(float4(a.lo), float4(wl)) + dot(float4(a.hi), float4(wh)); }}"
                for m in range(m_val)
            )
            inner_body = f"""                    const uint g = p >> 2;
                    const u8x16 wq = wv[p];
                    const float sc = float(sc_row[g]);
                    const float bi = float(bi_row[g]);
                    const uint loc2 = p_loc * 2u;
                    {{
                        const half4 wl = half4(fma(float4(wq.q0), sc, bi));
                        const half4 wh = half4(fma(float4(wq.q1), sc, bi));
{d0}
                    }}
                    {{
                        const half4 wl = half4(fma(float4(wq.q2), sc, bi));
                        const half4 wh = half4(fma(float4(wq.q3), sc, bi));
{d1}
                    }}"""
        else:
            d0 = "\n".join(
                f"                        {{ const bf16x8 a = Xsh[{m}][loc2]; acc{m} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
                for m in range(m_val)
            )
            d1 = "\n".join(
                f"                        {{ const bf16x8 a = Xsh[{m}][loc2 + 1u]; acc{m} += dot(float4(a.lo), wl) + dot(float4(a.hi), wh); }}"
                for m in range(m_val)
            )
            inner_body = f"""                    const uint g = p >> 2;
                    const u8x16 wq = wv[p];
                    const float sc = float(sc_row[g]);
                    const float bi = float(bi_row[g]);
                    const uint loc2 = p_loc * 2u;
                    {{
                        const float4 wl = fma(float4(wq.q0), sc, bi);
                        const float4 wh = fma(float4(wq.q1), sc, bi);
{d0}
                    }}
                    {{
                        const float4 wl = fma(float4(wq.q2), sc, bi);
                        const float4 wh = fma(float4(wq.q3), sc, bi);
{d1}
                    }}"""

    return f"""
    const uint gtid = thread_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint tgsz = threads_per_threadgroup.x;
    const uint lane = lid & 7u;
    {row_expr}
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const uint K8 = K64 * 8u;

    // Uniform Apple G13 16-byte alignment guard (returns before any barrier).
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K_U32 = K64 * 16u;
        const uint K = K64 * 64u;
{unaligned_rows}
        return;
    }}

    threadgroup bf16x8 Xsh[{m_val}][{tile_k8}];
    const device bf16x8* xv = (const device bf16x8*)x;
{ptr_setup}
    float {acc_decl};

    for (uint k16_base = 0u; k16_base < K16; k16_base += {tile_k16}u) {{
        const uint k8_base = k16_base * 2u;
        if (k16_base > 0u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        for (uint idx = lid; idx < {m_val * tile_k8}u; idx += tgsz) {{
            const uint m_i = idx / {tile_k8}u;
            const uint c_i = idx % {tile_k8}u;
            const uint gk8 = k8_base + c_i;
            if (gk8 < K8) {{
                Xsh[m_i][c_i] = xv[size_t(m_i) * size_t(K8) + size_t(gk8)];
            }} else {{
                bf16x8 z;
                z.lo = metal::vec<bfloat, 4>(0);
                z.hi = metal::vec<bfloat, 4>(0);
                Xsh[m_i][c_i] = z;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < N) {{
            #pragma unroll
            for (uint it = 0u; it < {tile_iters}u; ++it) {{
                const uint p_loc = it * 8u + lane;
                const uint p = k16_base + p_loc;
                if (p < K16) {{
{inner_body}
                }}
            }}
        }}
    }}
    if (row >= N) return;
{reduces}
{store_block}
"""


def _make_q8_head_multirow_source(*, m_val: int, r_row: int, x_is_fp32: bool) -> str:
    """Wave 10 (`W10-D3`) zero-barrier multi-row in-register X-reuse FP32-logits `lm_head`.

    - `r_row=2` (`r2_qdot`): 8-lane `u8x16` (128B cache line, 2x fewer X-loads, factored sc/bi).
    - `r_row=4` (`r4_qdot`): 16-lane `u8x8` (128B cache line, 4x fewer X-loads, factored sc/bi).
    - Uniform `if (row0 + (r_row-1) < N)` fast path uses ONLY 3 base pointers (`wv, sc, bi`)
      with compile-time row-stride offsets (zero pointer bloat, zero `dr*K` multiply).
    - Native BF16 & FP32 `x` support + uniform Apple7 G13 16-byte alignment guard.
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert r_row in (2, 4)
    lanes = 8 if r_row == 2 else 16
    lane_mask, group_shift, reduce_fn = _q8_lane_params(lanes)
    w_type = "u8x16" if r_row == 2 else "u8x8"
    k_vec = "K16" if r_row == 2 else "K8"
    g_shift = "2" if r_row == 2 else "3"

    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    reduces = "\n".join(
        f"    a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
    )
    store_lines = []
    for r in range(r_row):
        writes = " ".join(
            f"out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row0 + {r}u)] = a{r}_{m};"
            for m in range(m_val)
        )
        if r == 0:
            store_lines.append(f"        {writes}")
        else:
            store_lines.append(f"        if (row0 + {r}u < N) {{ {writes} }}")
    stores = "\n".join(store_lines)

    if r_row == 2:
        if x_is_fp32:
            x_decl = "    const uint K4 = K64 * 16u;\n    const device float4* xv = (const device float4*)x;"
            m_blocks = "\n".join(
                f"""            {{
                const size_t xoff = {'' if m == 0 else f'size_t({m}) * size_t(K4) + '}size_t(p * 4u);
                const float4 v0 = xv[xoff];
                const float4 v1 = xv[xoff + 1u];
                const float4 v2 = xv[xoff + 2u];
                const float4 v3 = xv[xoff + 3u];
                const float d0 = (dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1)))
                               + (dot(v2, float4(wq0.q2)) + dot(v3, float4(wq0.q3)));
                const float d1 = (dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1)))
                               + (dot(v2, float4(wq1.q2)) + dot(v3, float4(wq1.q3)));
                const float4 t = (v0 + v1) + (v2 + v3);
                const float sx = (t.x + t.y) + (t.z + t.w);
                a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
            }}"""
                for m in range(m_val)
            )
        else:
            x_decl = "    const uint K8 = K64 * 8u;\n    const device bf16x8* xv = (const device bf16x8*)x;"
            m_blocks = "\n".join(
                f"""            {{
                const size_t xoff = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                float d0, d1, sx;
                {{
                    const bf16x8 a = xv[xoff];
                    const float4 v0 = float4(a.lo);
                    const float4 v1 = float4(a.hi);
                    d0 = dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1));
                    d1 = dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1));
                    const float4 t = v0 + v1;
                    sx = (t.x + t.y) + (t.z + t.w);
                }}
                {{
                    const bf16x8 a = xv[xoff + 1u];
                    const float4 v0 = float4(a.lo);
                    const float4 v1 = float4(a.hi);
                    d0 += dot(v0, float4(wq0.q2)) + dot(v1, float4(wq0.q3));
                    d1 += dot(v0, float4(wq1.q2)) + dot(v1, float4(wq1.q3));
                    const float4 t = v0 + v1;
                    sx += (t.x + t.y) + (t.z + t.w);
                }}
                a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
            }}"""
                for m in range(m_val)
            )
        fast_loads = """            const u8x16 wq0 = wv[p];
            const u8x16 wq1 = wv[p + K16];
            const float s0 = float(sc[g]), b0 = float(bi[g]);
            const float s1 = float(sc[g + K64]), b1 = float(bi[g + K64]);"""
        edge_decls = "        const uint dr1 = (row0 + 1u < N) ? 1u : 0u;"
        edge_loads = """            const u8x16 wq0 = wv[p];
            const u8x16 wq1 = wv[p + dr1 * K16];
            const float s0 = float(sc[g]), b0 = float(bi[g]);
            const float s1 = float(sc[g + dr1 * K64]), b1 = float(bi[g + dr1 * K64]);"""
    else:
        if x_is_fp32:
            x_decl = "    const uint K4 = K64 * 16u;\n    const device float4* xv = (const device float4*)x;"
            m_blocks = "\n".join(
                f"""            {{
                const size_t xoff = {'' if m == 0 else f'size_t({m}) * size_t(K4) + '}size_t(p * 2u);
                const float4 v0 = xv[xoff];
                const float4 v1 = xv[xoff + 1u];
                const float4 t = v0 + v1;
                const float sx = (t.x + t.y) + (t.z + t.w);
                a0_{m} = fma(s0, dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1)), fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1)), fma(b1, sx, a1_{m}));
                a2_{m} = fma(s2, dot(v0, float4(wq2.q0)) + dot(v1, float4(wq2.q1)), fma(b2, sx, a2_{m}));
                a3_{m} = fma(s3, dot(v0, float4(wq3.q0)) + dot(v1, float4(wq3.q1)), fma(b3, sx, a3_{m}));
            }}"""
                for m in range(m_val)
            )
        else:
            x_decl = "    const device bf16x8* xv = (const device bf16x8*)x;"
            m_blocks = "\n".join(
                f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo);
                const float4 v1 = float4(a.hi);
                const float4 t = v0 + v1;
                const float sx = (t.x + t.y) + (t.z + t.w);
                a0_{m} = fma(s0, dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1)), fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1)), fma(b1, sx, a1_{m}));
                a2_{m} = fma(s2, dot(v0, float4(wq2.q0)) + dot(v1, float4(wq2.q1)), fma(b2, sx, a2_{m}));
                a3_{m} = fma(s3, dot(v0, float4(wq3.q0)) + dot(v1, float4(wq3.q1)), fma(b3, sx, a3_{m}));
            }}"""
                for m in range(m_val)
            )
        fast_loads = """            const u8x8 wq0 = wv[p];
            const u8x8 wq1 = wv[p + K8];
            const u8x8 wq2 = wv[p + 2u * K8];
            const u8x8 wq3 = wv[p + 3u * K8];
            const float s0 = float(sc[g]), b0 = float(bi[g]);
            const float s1 = float(sc[g + K64]), b1 = float(bi[g + K64]);
            const float s2 = float(sc[g + 2u * K64]), b2 = float(bi[g + 2u * K64]);
            const float s3 = float(sc[g + 3u * K64]), b3 = float(bi[g + 3u * K64]);"""
        edge_decls = """        const uint dr1 = (row0 + 1u < N) ? 1u : 0u;
        const uint dr2 = (row0 + 2u < N) ? 2u : 0u;
        const uint dr3 = (row0 + 3u < N) ? 3u : 0u;"""
        edge_loads = """            const u8x8 wq0 = wv[p];
            const u8x8 wq1 = wv[p + dr1 * K8];
            const u8x8 wq2 = wv[p + dr2 * K8];
            const u8x8 wq3 = wv[p + dr3 * K8];
            const float s0 = float(sc[g]), b0 = float(bi[g]);
            const float s1 = float(sc[g + dr1 * K64]), b1 = float(bi[g + dr1 * K64]);
            const float s2 = float(sc[g + dr2 * K64]), b2 = float(bi[g + dr2 * K64]);
            const float s3 = float(sc[g + dr3 * K64]), b3 = float(bi[g + dr3 * K64]);"""

    k_vec_decl = "const uint K16 = K64 * 4u;" if r_row == 2 else "const uint K8 = K64 * 8u;"
    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & {lane_mask}u;
    const uint row0 = (tid >> {group_shift}) * {r_row}u;
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    {k_vec_decl}
    if (row0 >= N) return;

    // Uniform Apple G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        const uint K_U32 = K64 * 16u;
        const uint K = K64 * 64u;
        for (uint dr = 0u; dr < {r_row}u; ++dr) {{
            const uint r = row0 + dr;
            if (r < N) {{
                const size_t w_base = size_t(r) * size_t(K_U32);
                const size_t s_base = size_t(r) * size_t(K64);
                for (uint m = 0u; m < {m_val}u; ++m) {{
                    float acc = 0.0f;
                    const size_t x_base = size_t(m) * size_t(K);
                    for (uint w_i = lane; w_i < K_U32; w_i += {lanes}u) {{
                        const uint g = w_i >> 4;
                        const uint word = weight[w_base + w_i];
                        const float scv = float(scales[s_base + g]);
                        const float biv = float(biases[s_base + g]);
                        const uint k0 = w_i * 4u;
                        acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), scv, biv), acc);
                        acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), scv, biv), acc);
                        acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), scv, biv), acc);
                        acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), scv, biv), acc);
                    }}
                    acc = {reduce_fn}(acc);
                    if (lane == 0u) {{
                        out[size_t(m) * size_t(N) + size_t(r)] = acc;
                    }}
                }}
            }}
        }}
        return;
    }}

    const device {w_type}* wv = (const device {w_type}*)weight + size_t(row0) * size_t({k_vec});
    const device T_META* sc = scales + size_t(row0) * size_t(K64);
    const device T_META* bi = biases + size_t(row0) * size_t(K64);
{x_decl}
    float {acc_decl};

    if (row0 + {r_row - 1}u < N) {{
        for (uint p = lane; p < {k_vec}; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{fast_loads}
{m_blocks}
        }}
    }} else {{
{edge_decls}
        for (uint p = lane; p < {k_vec}; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{edge_loads}
{m_blocks}
        }}
    }}
{reduces}
    if (lane == 0u) {{
{stores}
    }}
"""


def _make_q8_head_mma_source(*, sram_dtype: str, x_is_fp32: bool) -> str:
    """Wave 10 (`W10-D3`) skinny non-NAX `BM=8, BN=64, BK=32` `simdgroup_*8x8 -> float8x8` head.

    - Single PSO handles ALL `M = 1..8` (zero per-M recompile, zero `BM=32` padding waste!).
    - `WM=1, WN=4` (128 threads): ONLY 2 `8x8` FP32 accumulators (4 floats/thread!), 64x fewer X-loads.
    - `sram_dtype="float"` (`mma_f32`): `10.1 KiB` SRAM (3 TGs/core on G13), full 10.4 TF/s FP32 MMA,
      zero FP16 overflow, exact FP32 logits (`max ~3e-5`).
    - `sram_dtype="half"` (`mma_h16`): `5.6 KiB` SRAM (5 TGs/core on G13), full 10.4 TF/s FP16 MMA.
    - Uniform Apple7 G13 16-byte alignment guard + scalar-pair epilogue (odd-`N` alignment-safe!).
    """
    assert sram_dtype in ("float", "half")
    as_stride = 32 + (8 if sram_dtype == "half" else 4)
    bs_stride = 32 + (8 if sram_dtype == "half" else 4)
    as_elems = 8 * as_stride
    bs_elems = 64 * bs_stride
    elem_b = 2 if sram_dtype == "half" else 4
    sram_u4 = ((as_elems + bs_elems) * elem_b + 15) // 16
    sg_in_t = "simdgroup_half8x8" if sram_dtype == "half" else "simdgroup_float8x8"

    if x_is_fp32:
        x_ptr_decl = "    const uint K4 = K64 * 16u;\n    const device float4* x4 = (const device float4*)x;"
        a_load = """                const size_t xoff = size_t(am_loc) * size_t(K4) + size_t((k_step * 4u + ak8) * 2u);
                const float4 xlo = x4[xoff];
                const float4 xhi = x4[xoff + 1u];"""
    else:
        x_ptr_decl = "    const uint K8 = K64 * 8u;\n    const device bf16x8* x8 = (const device bf16x8*)x;"
        a_load = """                const bf16x8 xv = x8[size_t(am_loc) * size_t(K8) + size_t(k_step * 4u + ak8)];
                const float4 xlo = float4(xv.lo);
                const float4 xhi = float4(xv.hi);"""

    if sram_dtype == "half":
        a_st = """                threadgroup half4* adst = (threadgroup half4*)(As + am_loc * AS_STRIDE + (ak8 << 3));
                adst[0] = half4(xlo);
                adst[1] = half4(xhi);"""
        a_z = "*(threadgroup uint4*)(As + am_loc * AS_STRIDE + (ak8 << 3)) = uint4(0u);"
        b_st = """            threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
            bdst[0] = half4(fma(float4(wq.q0), sc, bi));
            bdst[1] = half4(fma(float4(wq.q1), sc, bi));
            bdst[2] = half4(fma(float4(wq.q2), sc, bi));
            bdst[3] = half4(fma(float4(wq.q3), sc, bi));"""
        b_z = """threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
            bdst[0] = uint4(0u); bdst[1] = uint4(0u);"""
    else:
        a_st = """                threadgroup float4* adst = (threadgroup float4*)(As + am_loc * AS_STRIDE + (ak8 << 3));
                adst[0] = xlo;
                adst[1] = xhi;"""
        a_z = """threadgroup float4* adst = (threadgroup float4*)(As + am_loc * AS_STRIDE + (ak8 << 3));
                adst[0] = float4(0.0f); adst[1] = float4(0.0f);"""
        b_st = """            threadgroup float4* bdst = (threadgroup float4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
            bdst[0] = fma(float4(wq.q0), sc, bi);
            bdst[1] = fma(float4(wq.q1), sc, bi);
            bdst[2] = fma(float4(wq.q2), sc, bi);
            bdst[3] = fma(float4(wq.q3), sc, bi);"""
        b_z = """threadgroup float4* bdst = (threadgroup float4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
            bdst[0] = float4(0.0f); bdst[1] = float4(0.0f); bdst[2] = float4(0.0f); bdst[3] = float4(0.0f);"""

    return f"""
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    const uint M = x_shape[0];
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint n0 = threadgroup_position_in_grid.x * 64u;
    if (n0 >= N) return;

    const uint tid = thread_index_in_threadgroup;

    // Uniform Apple G13 16-byte alignment guard (returns before any barrier).
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        if (tid < 64u) {{
            const uint r = n0 + tid;
            if (r < N) {{
                const uint K_U32 = K64 * 16u;
                const uint K = K64 * 64u;
                const size_t w_base = size_t(r) * size_t(K_U32);
                const size_t s_base = size_t(r) * size_t(K64);
                for (uint m = 0u; m < M; ++m) {{
                    float acc = 0.0f;
                    const size_t x_base = size_t(m) * size_t(K);
                    for (uint w_i = 0u; w_i < K_U32; ++w_i) {{
                        const uint g = w_i >> 4;
                        const uint word = weight[w_base + w_i];
                        const float sc = float(scales[s_base + g]);
                        const float bi = float(biases[s_base + g]);
                        const uint k0 = w_i * 4u;
                        acc = fma(float(x[x_base + k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                        acc = fma(float(x[x_base + k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
                    }}
                    out[size_t(m) * size_t(N) + size_t(r)] = acc;
                }}
            }}
        }}
        return;
    }}

    const uint simd_gid = tid >> 5;
    const uint simd_lid = tid & 31u;
    const uint sg_col0 = simd_gid * 16u;
    const short2 sc_xy = sg_frag_coord(simd_lid);
    const uint fm = uint(sc_xy.y);
    const uint fn = uint(sc_xy.x);

    threadgroup uint4 sram_raw[{sram_u4}];
    threadgroup {sram_dtype}* As = (threadgroup {sram_dtype}*)sram_raw;
    threadgroup {sram_dtype}* Bs = As + {as_elems}u;
{x_ptr_decl}
    const device u8x16* w16 = (const device u8x16*)weight;
    const uint K16 = K64 * 4u;
    const uint K_steps = K64 * 2u;
    const uint bn_loc = tid >> 1;
    const uint bk16 = tid & 1u;
    const uint b_row = n0 + bn_loc;
    const uint am_loc = tid >> 2;
    const uint ak8 = tid & 3u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_step = 0u; k_step < K_steps; ++k_step) {{
        const uint g = k_step >> 1;
        if (k_step > 0u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (tid < 32u) {{
            if (am_loc < M) {{
{a_load}
{a_st}
            }} else {{
                {a_z}
            }}
        }}
        if (b_row < N) {{
            const u8x16 wq = w16[size_t(b_row) * size_t(K16) + size_t(k_step * 2u + bk16)];
            const float sc = float(scales[size_t(b_row) * size_t(K64) + size_t(g)]);
            const float bi = float(biases[size_t(b_row) * size_t(K64) + size_t(g)]);
{b_st}
        }} else {{
            {b_z}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {{
            {sg_in_t} af, bf0, bf1;
            simdgroup_load(af, As + kk, AS_STRIDE);
            simdgroup_load(bf0, Bs + (sg_col0 + 0u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
            simdgroup_load(bf1, Bs + (sg_col0 + 8u) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, af, bf0, acc0);
            simdgroup_multiply_accumulate(acc1, af, bf1, acc1);
        }}
    }}

    if (fm < M) {{
        const size_t row_off = size_t(fm) * size_t(N);
        const uint c0 = n0 + sg_col0 + fn;
        const float2 v0 = reinterpret_cast<thread const float2&>(acc0.thread_elements());
        if (c0 + 1u < N) {{
            out[row_off + size_t(c0)] = v0.x;
            out[row_off + size_t(c0) + 1u] = v0.y;
        }} else if (c0 < N) {{
            out[row_off + size_t(c0)] = v0.x;
        }}
        const uint c1 = c0 + 8u;
        const float2 v1 = reinterpret_cast<thread const float2&>(acc1.thread_elements());
        if (c1 + 1u < N) {{
            out[row_off + size_t(c1)] = v1.x;
            out[row_off + size_t(c1) + 1u] = v1.y;
        }} else if (c1 < N) {{
            out[row_off + size_t(c1)] = v1.x;
        }}
    }}
"""


def _make_q8_head_predeq_source(
    *,
    m_val: int,
    r_row: int,
    use_half: bool,
    x_is_fp32: bool,
    half_split: bool = False,
    quarter_split: bool = False,
    bmax_block_size: int = 0,
    bmax_tg: int = 256,
    x_dtype: str | None = None,
) -> str:
    """Wave 13 (`W13-GEMV`) zero-barrier 128B-coalesced FP32-logits `lm_head` with 1x pre-dequantized weights.

    - `r2_fpre` uses half-split (`q0,q1` then `q2,q3`) so live weight regs stay at 16 (~46 total regs
      even at M=5,6 -> guaranteed zero G13 spill, 100.1 GB/s M4, e~6e-7 exact FP32!).
    - `r4_fpre`, `r4_hpre`, `r2_hpre` eliminate M-times `sx` & `s/b` FMAs (2x G13 FP16 ALU in `hpre`).
    - Uniform Apple7 G13 16-byte alignment scalar guard + odd-N safety + native BF16 & FP32 `x`.
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert r_row in (2, 4)
    lanes = 16 if r_row == 4 else 8
    lane_mask, _, reduce_fn = _q8_lane_params(lanes)
    w_type = "u8x8" if r_row == 4 else "u8x16"
    k_mult = 8 if r_row == 4 else 4
    g_shift = 3 if r_row == 4 else 2
    vt = "half4" if use_half else "float4"
    st = "half" if use_half else "float"

    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    reduces = "\n".join(
        f"    a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
    )
    store_lines = []
    for r in range(r_row):
        writes = " ".join(
            f"out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row0 + {r}u)] = a{r}_{m};"
            for m in range(m_val)
        )
        store_lines.append(f"        {writes}" if r == 0 else f"        if (row0 + {r}u < N) {{ {writes} }}")
    stores = "\n".join(store_lines)

    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        constexpr uint M_VAL = {m_val}u;
        const uint K = K64 * 64u;
        const uint K_u32 = K64 * 16u;
        for (uint rr = 0u; rr < {r_row}u; ++rr) {{
            const uint r_cur = row0 + rr;
            if (r_cur >= N) break;
            float acc_s[M_VAL];
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
            for (uint p = lane; p < K_u32; p += {lanes}u) {{
                const uint word = weight[size_t(r_cur) * size_t(K_u32) + size_t(p)];
                const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const uint k0 = p * 4u;
                for (uint j = 0u; j < 4u; ++j) {{
                    const float wv_j = fma(float((word >> (j * 8u)) & 255u), sc_f, bi_f);
                    for (uint m = 0u; m < M_VAL; ++m)
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                }}
            }}
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
            if (lane == 0u) for (uint m = 0u; m < M_VAL; ++m) out[size_t(m) * size_t(N) + size_t(r_cur)] = acc_s[m];
        }}
        return;
    }}"""

    eff_x_dt = x_dtype if x_dtype is not None else ("f32" if x_is_fp32 else "bf16")
    x_is_f32 = eff_x_dt == "f32"
    x_is_f16 = eff_x_dt == "f16"
    if x_is_f32:
        x_decl = "    const uint K4 = K64 * 16u;\n    const device float4* xv = (const device float4*)x;"
    elif r_row == 2 and quarter_split:
        x_decl = (
            "    const uint K4 = K64 * 16u;\n    const device half4* xv = (const device half4*)x;"
            if x_is_f16
            else "    const uint K4 = K64 * 16u;\n    const device metal::vec<bfloat, 4>* xv = (const device metal::vec<bfloat, 4>*)x;"
        )
    elif x_is_f16:
        x_decl = "    const device h16x8* xv = (const device h16x8*)x;"
    else:
        x_decl = "    const device bf16x8* xv = (const device bf16x8*)x;"

    co, cc = ("float(", ")") if use_half else ("", "")

    if r_row == 2 and quarter_split:
        # Wave 15 (`r2_fpre_q4`): 8-lane u8x16 x 2 rows quarter-split (q0..q3) -> ~38 total regs
        # @ M=5,6, ZERO redundant x loads, exact 128B u8x16 coalescing, exact FP32 (<1e-6)!
        def _r2_q4_body(edge: bool) -> str:
            rw1 = " + dr1 * K_V" if edge else " + K_V"
            rg1 = " + dr1 * K64" if edge else " + K64"
            head = f"""            const u8x16 wq0 = wv[p], wq1 = wv[p{rw1}];
            const {st} s0 = {st}(sc[g]), b0 = {st}(bi[g]);
            const {st} s1 = {st}(sc[g{rg1}]), b1 = {st}(bi[g{rg1}]);"""
            qs = []
            for qi in range(4):
                ms = []
                for m in range(m_val):
                    xo = f"size_t(p * 4u + {qi}u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 4u + {qi}u)"
                    xl = f"const {vt} v = {vt}(xv[{xo}]);"
                    ms.append(f"                {{ {xl} a0_{m} += {co}dot(v, w0){cc}; a1_{m} += {co}dot(v, w1){cc}; }}")
                qs.append(
                    f"""            {{
                const {vt} w0 = fma({vt}(wq0.q{qi}), s0, b0), w1 = fma({vt}(wq1.q{qi}), s1, b1);
{chr(10).join(ms)}
            }}"""
                )
            return head + "\n" + "\n".join(qs)
        body_fast = _r2_q4_body(False)
        body_edge = _r2_q4_body(True)
    elif r_row == 4 and half_split:
        # Wave 14 (`r4_fpre_sp`): half-split q0 then q1 -> caps live FP32 weight regs 32 -> 16
        # while preserving 4x row reuse of x and exact FP32 (<2e-4) precision at M=4..6!
        def _r4_sp_body(edge: bool) -> str:
            ls = "\n".join(
                f"            const u8x8 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const {st} s{r} = {st}(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = {st}(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                for r in range(4)
            )
            halves = []
            for h_idx, qname, xpart in ((0, "q0", "lo"), (1, "q1", "hi")):
                deq = "\n".join(f"                const {vt} w{r} = fma({vt}(wq{r}.{qname}), s{r}, b{r});" for r in range(4))
                ms = []
                for m in range(m_val):
                    if x_is_f32:
                        xo = f"size_t(p * 2u + {h_idx}u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 2u + {h_idx}u)"
                        xl = f"const {vt} v = {vt}(xv[{xo}]);"
                    elif x_is_f16:
                        xo = "size_t(p)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p)"
                        xl = f"const {vt} v = {vt}(xv[{xo}].{xpart});"
                    else:
                        xo = "size_t(p)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p)"
                        xl = f"const {vt} v = {vt}(float4(xv[{xo}].{xpart}));"
                    ms.append(
                        f"                {{ {xl} {' '.join(f'a{r}_{m} += {co}dot(v, w{r}){cc};' for r in range(4))} }}"
                    )
                halves.append("            {\n" + deq + "\n" + "\n".join(ms) + "\n            }")
            return ls + "\n" + "\n".join(halves)
        body_fast = _r4_sp_body(False)
        body_edge = _r4_sp_body(True)
    elif r_row == 4:
        def _loads(edge: bool) -> str:
            ls = []
            for r in range(4):
                rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                ls.append(f"            const u8x8 wq{r} = wv[p{rw}]; const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);")
                ls.append(f"            const {vt} w{r}_0 = fma({vt}(wq{r}.q0), s{r}, b{r}), w{r}_1 = fma({vt}(wq{r}.q1), s{r}, b{r});")
            return "\n".join(ls)
        m_list = []
        for m in range(m_val):
            if x_is_f32:
                xo = "size_t(p * 2u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 2u)"
                xl = f"const {vt} v0 = {vt}(xv[{xo}]), v1 = {vt}(xv[{xo} + 1u]);"
            elif x_is_f16:
                xo = "size_t(p)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p)"
                xl = f"const h16x8 a = xv[{xo}]; const {vt} v0 = {vt}(a.lo), v1 = {vt}(a.hi);"
            else:
                xo = "size_t(p)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p)"
                xl = f"const bf16x8 a = xv[{xo}]; const {vt} v0 = {vt}(float4(a.lo)), v1 = {vt}(float4(a.hi));"
            m_list.append(f"""            {{
                {xl}
{chr(10).join(f'                a{r}_{m} += {co}dot(v0, w{r}_0) + dot(v1, w{r}_1){cc};' for r in range(4))}
            }}""")
        body_fast = f"{_loads(False)}\n" + "\n".join(m_list)
        body_edge = f"{_loads(True)}\n" + "\n".join(m_list)
    else:
        # Half-split r2 (`q0,q1` then `q2,q3`) caps live weight regs at 16 even for FP32 M=5,6!
        def _r2_body(edge: bool) -> str:
            rw1 = " + dr1 * K_V" if edge else " + K_V"
            rg1 = " + dr1 * K64" if edge else " + K64"
            head = f"""            const u8x16 wq0 = wv[p], wq1 = wv[p{rw1}];
            const {st} s0 = {st}(sc[g]), b0 = {st}(bi[g]);
            const {st} s1 = {st}(sc[g{rg1}]), b1 = {st}(bi[g{rg1}]);"""
            halves = []
            for h_idx, (qa, qb) in enumerate((("q0", "q1"), ("q2", "q3"))):
                deq = f"""            {{
                const {vt} w0a = fma({vt}(wq0.{qa}), s0, b0), w0b = fma({vt}(wq0.{qb}), s0, b0);
                const {vt} w1a = fma({vt}(wq1.{qa}), s1, b1), w1b = fma({vt}(wq1.{qb}), s1, b1);"""
                ms = []
                for m in range(m_val):
                    if x_is_f32:
                        xo = f"size_t(p * 4u + {h_idx * 2}u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 4u + {h_idx * 2}u)"
                        xl = f"const {vt} v0 = {vt}(xv[{xo}]), v1 = {vt}(xv[{xo} + 1u]);"
                    elif x_is_f16:
                        xo = f"size_t(p * 2u + {h_idx}u)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p * 2u + {h_idx}u)"
                        xl = f"const h16x8 a = xv[{xo}]; const {vt} v0 = {vt}(a.lo), v1 = {vt}(a.hi);"
                    else:
                        xo = f"size_t(p * 2u + {h_idx}u)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p * 2u + {h_idx}u)"
                        xl = f"const bf16x8 a = xv[{xo}]; const {vt} v0 = {vt}(float4(a.lo)), v1 = {vt}(float4(a.hi));"
                    ms.append(f"""                {{
                    {xl}
                    a0_{m} += {co}dot(v0, w0a) + dot(v1, w0b){cc};
                    a1_{m} += {co}dot(v0, w1a) + dot(v1, w1b){cc};
                }}""")
                halves.append(deq + "\n" + "\n".join(ms) + "\n            }")
            return head + "\n" + "\n".join(halves)
        body_fast = _r2_body(False)
        body_edge = _r2_body(True)

    edge_decls = "\n".join(f"        const uint dr{r} = (row0 + {r}u < N) ? {r}u : 0u;" for r in range(1, r_row))
    if bmax_block_size > 0:
        assert bmax_block_size in (32, 64, 128)
        assert bmax_tg in (128, 256)
        n_grp = bmax_tg // lanes
        grp_shift = 4 if lanes == 16 else 3
        tile_rows = n_grp * r_row
        assert bmax_block_size >= tile_rows and (bmax_block_size % tile_rows) == 0
        r_tiles = bmax_block_size // tile_rows

        bmax_store_lines: list[str] = []
        for m in range(m_val):
            init_gm = "NEG_INF_F" if r_tiles == 1 else f"(rt == 0u) ? NEG_INF_F : tg_bmax[{m}u * {n_grp}u + grp]"
            bmax_store_lines.append(f"                float gm_{m} = {init_gm};")
            for r in range(r_row):
                idxr = f"{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row0 + {r}u)"
                if r == 0:
                    bmax_store_lines.append(f"                out[{idxr}] = a0_{m}; gm_{m} = q8_bmax_merge(gm_{m}, a0_{m});")
                else:
                    bmax_store_lines.append(
                        f"                if (row0 + {r}u < N) {{ out[{idxr}] = a{r}_{m}; gm_{m} = q8_bmax_merge(gm_{m}, a{r}_{m}); }}"
                    )
            bmax_store_lines.append(f"                tg_bmax[{m}u * {n_grp}u + grp] = gm_{m};")
        bmax_stores = "\n".join(bmax_store_lines)
        bmax_reduces = "\n".join(
            f"            a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
        )
        if r_tiles == 1:
            fast_open = f"    {{\n        const uint row0 = blk * {bmax_block_size}u + grp * {r_row}u;"
            fast_else = (
                " else if (lane == 0u) { "
                + " ".join(f"tg_bmax[{m}u * {n_grp}u + grp] = NEG_INF_F;" for m in range(m_val))
                + " }"
            )
            fast_close = "    }"
            unalign_open = f"        {{\n            const uint row0 = blk * {bmax_block_size}u + grp * {r_row}u;"
            unalign_gm_init = "NEG_INF_F"
            unalign_else = f" else if (lane == 0u) {{ for (uint m = 0u; m < M_VAL; ++m) tg_bmax[m * {n_grp}u + grp] = NEG_INF_F; }}"
            unalign_close = "        }"
        else:
            fast_open = (
                f"    #pragma clang loop unroll(disable)\n"
                f"    for (uint rt = 0u; rt < {r_tiles}u; ++rt) {{\n"
                f"        const uint row0 = blk * {bmax_block_size}u + rt * {tile_rows}u + grp * {r_row}u;"
            )
            fast_else = (
                " else if (lane == 0u && rt == 0u) { "
                + " ".join(f"tg_bmax[{m}u * {n_grp}u + grp] = NEG_INF_F;" for m in range(m_val))
                + " }"
            )
            fast_close = "    }"
            unalign_open = (
                f"        #pragma clang loop unroll(disable)\n"
                f"        for (uint rt = 0u; rt < {r_tiles}u; ++rt) {{\n"
                f"            const uint row0 = blk * {bmax_block_size}u + rt * {tile_rows}u + grp * {r_row}u;"
            )
            unalign_gm_init = f"(rt == 0u) ? NEG_INF_F : tg_bmax[m * {n_grp}u + grp]"
            unalign_else = f" else if (lane == 0u && rt == 0u) {{ for (uint m = 0u; m < M_VAL; ++m) tg_bmax[m * {n_grp}u + grp] = NEG_INF_F; }}"
            unalign_close = "        }"
        return f"""
    const uint lid = thread_position_in_threadgroup.x;
    const uint blk = threadgroup_position_in_grid.x;
    const uint grp = lid >> {grp_shift};
    const uint lane = lid & {lane_mask}u;
    const uint N = weight_shape[0];
    const uint n_blk = (N + {bmax_block_size - 1}u) / {bmax_block_size}u;
    if (blk >= n_blk) return;
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
    const uint K_V = K64 * {k_mult}u;
    const float NEG_INF_F = as_type<float>(0xff800000u);

    threadgroup float tg_bmax[{m_val * n_grp}];
    // Uniform Apple7 G13 16-byte alignment guard (also computes exact bmax!).
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        constexpr uint M_VAL = {m_val}u;
        const uint K = K64 * 64u;
        const uint K_u32 = K64 * 16u;
{unalign_open}
            if (row0 < N) {{
                float gm[M_VAL];
                if (lane == 0u) {{
                    for (uint m = 0u; m < M_VAL; ++m) gm[m] = {unalign_gm_init};
                }}
                for (uint rr = 0u; rr < {r_row}u; ++rr) {{
                    const uint r_cur = row0 + rr;
                    if (r_cur >= N) break;
                    float acc_s[M_VAL];
                    for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
                    for (uint p = lane; p < K_u32; p += {lanes}u) {{
                        const uint word = weight[size_t(r_cur) * size_t(K_u32) + size_t(p)];
                        const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                        const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                        const uint k0 = p * 4u;
                        for (uint j = 0u; j < 4u; ++j) {{
                            const float wv_j = fma(float((word >> (j * 8u)) & 255u), sc_f, bi_f);
                            for (uint m = 0u; m < M_VAL; ++m)
                                acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                        }}
                    }}
                    for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
                    if (lane == 0u) {{
                        for (uint m = 0u; m < M_VAL; ++m) {{
                            out[size_t(m) * size_t(N) + size_t(r_cur)] = acc_s[m];
                            gm[m] = q8_bmax_merge(gm[m], acc_s[m]);
                        }}
                    }}
                }}
                if (lane == 0u) {{
                    for (uint m = 0u; m < M_VAL; ++m) tg_bmax[m * {n_grp}u + grp] = gm[m];
                }}
            }}{unalign_else}
{unalign_close}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < M_VAL) {{
            float bm = NEG_INF_F;
            #pragma clang loop unroll(full)
            for (uint g_i = 0u; g_i < {n_grp}u; ++g_i) {{
                bm = q8_bmax_merge(bm, tg_bmax[lid * {n_grp}u + g_i]);
            }}
            bmax[size_t(lid) * size_t(n_blk) + size_t(blk)] = bm;
        }}
        return;
    }}

{x_decl}
{fast_open}
        if (row0 < N) {{
            const device {w_type}* wv = (const device {w_type}*)weight + size_t(row0) * size_t(K_V);
            const device T_META* sc = scales + size_t(row0) * size_t(K64);
            const device T_META* bi = biases + size_t(row0) * size_t(K64);
            float {acc_decl};
            if (row0 + {r_row - 1}u < N) {{
                for (uint p = lane; p < K_V; p += {lanes}u) {{
                    const uint g = p >> {g_shift};
{body_fast}
                }}
            }} else {{
{edge_decls}
                for (uint p = lane; p < K_V; p += {lanes}u) {{
                    const uint g = p >> {g_shift};
{body_edge}
                }}
            }}
{bmax_reduces}
            if (lane == 0u) {{
{bmax_stores}
            }}
        }}{fast_else}
{fast_close}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < {m_val}u) {{
        float bm = NEG_INF_F;
        #pragma clang loop unroll(full)
        for (uint g_i = 0u; g_i < {n_grp}u; ++g_i) {{
            bm = q8_bmax_merge(bm, tg_bmax[lid * {n_grp}u + g_i]);
        }}
        bmax[size_t(lid) * size_t(n_blk) + size_t(blk)] = bm;
    }}
"""
    return f"""
    const uint gid = thread_position_in_grid.x;
    const uint lane = gid & {lane_mask}u;
    const uint row0 = (gid / {lanes}u) * {r_row}u;
    const uint N = weight_shape[0];
    if (row0 >= N) return;
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
    const uint K_V = K64 * {k_mult}u;
{unaligned}

    const device {w_type}* wv = (const device {w_type}*)weight + size_t(row0) * size_t(K_V);
    const device T_META* sc = scales + size_t(row0) * size_t(K64);
    const device T_META* bi = biases + size_t(row0) * size_t(K64);
{x_decl}

    float {acc_decl};
    if (row0 + {r_row - 1}u < N) {{
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{body_fast}
        }}
    }} else {{
{edge_decls}
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{body_edge}
        }}
    }}
{reduces}
    if (lane == 0u) {{
{stores}
    }}
"""


def _make_w14_m8_decode_mma_source(
    *, bn: int, bk: int, bits: int, out_mode: str, x_is_fp32: bool = False
) -> str:
    """Wave 14 (`W14-Trunk`) zero-spill runtime-M (1..8) BM=8 non-NAX `simdgroup_half8x8 -> float8x8` MMA.

    - `m8n32_k128` (`BN=32, BK=128`, `10.0 KiB = 3 TG/core`, 128B exact Q8 cache line, ONLY 1
      `simdgroup_float8x8` = 2 acc regs -> `101.3 GB/s` M4 on `lm_head`, `87.0 GB/s` on `gdp_oproj`!).
    - `m8n64_k64` (`BN=64, BK=64`, `9.0 KiB = 3 TG/core`, zero-shuffle even/odd K-permuted Q4,
      ONLY 2 `simdgroup_float8x8` = 4 acc regs -> zero register growth across `M=1..8`!).
    - Supports `bits in (4, 8)`, `out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")`,
      native BF16 & FP32 `x`, `K % 64 == 0` (incl. `K=64, 192`), odd `N`, uniform Apple7 16B guard,
      and 0-ULP batch invariance across `M=1..8` in ONE PSO (zero per-M recompile!).
    """
    assert (bn, bk) in ((32, 128), (64, 64))
    assert bits in (4, 8) and out_mode in ("bf16", "fp32", "crelu2_bf16", "bf16_add")
    tn = bn // 32  # 1 for bn=32, 2 for bn=64
    sm_n = tn * 8  # 8 or 16
    stride = bk    # 128 or 64 (multiple of 16B)
    a_elems = 8 * stride
    b_elems = bn * stride
    c_halfs = 4 * 8 * sm_n * 2  # 4 SGs * 8 * sm_n floats
    ws_halfs = max(a_elems + b_elems, c_halfs)
    crelu_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""

    def _st_elem(val_expr: str, idx_expr: str) -> str:
        if out_mode == "fp32":
            return f"out[{idx_expr}] = {val_expr};"
        if out_mode == "crelu2_bf16":
            return f"out[{idx_expr}] = apply_crelu2_bf16({val_expr}, clamp_sc);"
        if out_mode == "bf16_add":
            return f"out[{idx_expr}] = bfloat(float(bfloat({val_expr})) + float(residual[{idx_expr}]));"
        return f"out[{idx_expr}] = bfloat({val_expr});"

    # Q4 uses zero-shuffle even/odd K-permutation in BOTH As & Bs (eliminates all scalar shuffles!).
    if bits == 4:
        if x_is_fp32:
            a_cvt = """const float4 v0 = x4[size_t(r) * size_t(K4) + size_t((k8 + c) * 2u)];
                const float4 v1 = x4[size_t(r) * size_t(K4) + size_t((k8 + c) * 2u + 1u)];
                const half4 h0 = half4(v0), h1 = half4(v1);
                dst[0] = half4(h0.xz, h1.xz); dst[1] = half4(h0.yw, h1.yw);"""
        else:
            a_cvt = """const bf16x8 a = x8[size_t(r) * size_t(K8) + size_t(k8 + c)];
                const half4 h0 = half4(float4(a.lo)), h1 = half4(float4(a.hi));
                dst[0] = half4(h0.xz, h1.xz); dst[1] = half4(h0.yw, h1.yw);"""
    else:
        if x_is_fp32:
            a_cvt = """dst[0] = half4(x4[size_t(r) * size_t(K4) + size_t((k8 + c) * 2u)]);
                dst[1] = half4(x4[size_t(r) * size_t(K4) + size_t((k8 + c) * 2u + 1u)]);"""
        else:
            a_cvt = """const bf16x8 a = x8[size_t(r) * size_t(K8) + size_t(k8 + c)];
                dst[0] = half4(float4(a.lo)); dst[1] = half4(float4(a.hi));"""

    if bk == 128:
        # 8 * 16 = 128 bf16x8 -> 1 per thread across 128T!
        load_a = f"""        {{
            const uint r = lid >> 4, c = lid & 15u;
            threadgroup half4* dst = (threadgroup half4*)(As + r * {stride}u + c * 8u);
            if (r < M && (k8 + c) < K8) {{
                {a_cvt}
            }} else {{
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
            }}
        }}"""
    else:
        # 8 * 8 = 64 bf16x8 -> first 64 threads load 1 each!
        load_a = f"""        if (lid < 64u) {{
            const uint r = lid >> 3, c = lid & 7u;
            threadgroup half4* dst = (threadgroup half4*)(As + r * {stride}u + c * 8u);
            if (r < M && (k8 + c) < K8) {{
                {a_cvt}
            }} else {{
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
            }}
        }}"""

    # Load B[bn][bk] across 128 threads: always 32 weights/thread!
    # bn=32, bk=128 -> 4 threads/row (nr=lid>>2, cc=lid&3), 32 wts/T
    # bn=64, bk=64  -> 2 threads/row (nr=lid>>1, cc=lid&1), 32 wts/T
    c_sh_b = 2 if bn == 32 else 1
    c_mk_b = (128 // bn) - 1
    g_expr = "(k0 >> 6) + (cc >> 1)" if bn == 32 else "(k0 >> 6)"
    if bits == 4:
        w_ptr = "    const device uint4* wv = (const device uint4*)weight;"
        kw_d = "    const uint K_W = K64 * 2u;"
        deq_b = """            const uint4 wa = wv[size_t(gn) * size_t(K_W) + size_t((k0 >> 5) + cc)];
            const half sc = half(scales[size_t(gn) * size_t(K64) + size_t(g)]);
            const half bi = half(biases[size_t(gn) * size_t(K64) + size_t(g)]);
            { const uchar4 q=as_type<uchar4>(wa.x); dst[0]=fma(half4(q&uchar4(15)),sc,bi); dst[1]=fma(half4(q>>uchar4(4)),sc,bi); }
            { const uchar4 q=as_type<uchar4>(wa.y); dst[2]=fma(half4(q&uchar4(15)),sc,bi); dst[3]=fma(half4(q>>uchar4(4)),sc,bi); }
            { const uchar4 q=as_type<uchar4>(wa.z); dst[4]=fma(half4(q&uchar4(15)),sc,bi); dst[5]=fma(half4(q>>uchar4(4)),sc,bi); }
            { const uchar4 q=as_type<uchar4>(wa.w); dst[6]=fma(half4(q&uchar4(15)),sc,bi); dst[7]=fma(half4(q>>uchar4(4)),sc,bi); }"""
    else:
        w_ptr = "    const device u8x16* wv = (const device u8x16*)weight;"
        kw_d = "    const uint K_W = K64 * 4u;"
        deq_b = """            const size_t wo = size_t(gn) * size_t(K_W) + size_t((k0 >> 4) + cc * 2u);
            const u8x16 qa = wv[wo], qb = wv[wo + 1u];
            const half sc = half(scales[size_t(gn) * size_t(K64) + size_t(g)]);
            const half bi = half(biases[size_t(gn) * size_t(K64) + size_t(g)]);
            dst[0]=fma(half4(qa.q0),sc,bi); dst[1]=fma(half4(qa.q1),sc,bi); dst[2]=fma(half4(qa.q2),sc,bi); dst[3]=fma(half4(qa.q3),sc,bi);
            dst[4]=fma(half4(qb.q0),sc,bi); dst[5]=fma(half4(qb.q1),sc,bi); dst[6]=fma(half4(qb.q2),sc,bi); dst[7]=fma(half4(qb.q3),sc,bi);"""

    x_ptr = (
        "    const uint K4 = K >> 2;\n    const device float4* x4 = (const device float4*)x;"
        if x_is_fp32
        else "    const device bf16x8* x8 = (const device bf16x8*)x;"
    )
    sc_inner = (
        "for (uint wi = 0u; wi < 8u; ++wi) { const uint w = weight[size_t(gn) * size_t(K64 * 8u) + size_t(g * 8u + wi)]; for (uint j = 0u; j < 8u; ++j) s = fma(float(x[size_t(r) * size_t(K) + size_t(g * 64u + wi * 8u + j)]), fma(float((w >> (j * 4u)) & 15u), sc, bi), s); }"
        if bits == 4
        else "for (uint wi = 0u; wi < 16u; ++wi) { const uint w = weight[size_t(gn) * size_t(K64 * 16u) + size_t(g * 16u + wi)]; for (uint j = 0u; j < 4u; ++j) s = fma(float(x[size_t(r) * size_t(K) + size_t(g * 64u + wi * 4u + j)]), fma(float((w >> (j * 8u)) & 255u), sc, bi), s); }"
    )
    sc_st = _st_elem("s", "size_t(r) * size_t(N) + size_t(gn)")
    fast_st = _st_elem("cs_f[r * SM_N + c]", "size_t(r) * size_t(N) + size_t(gn)")

    return f"""
    constexpr uint BN = {bn}u, BK = {bk}u, STRIDE = {stride}u, SM_N = {sm_n}u;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5, sl = lid & 31u;
    const uint n0 = threadgroup_position_in_grid.x * BN;
    const uint M = x_shape[0], K = x_shape[1], N = weight_shape[0];
    if (n0 >= N) return;
    const uint K64 = scales_shape[1], K8 = K >> 3;
{kw_d}
{crelu_decl}
    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        for (uint idx = lid; idx < M * BN; idx += 128u) {{
            const uint r = idx / BN, c = idx % BN, gn = n0 + c;
            if (gn < N) {{
                float s = 0.0f;
                for (uint g = 0u; g < K64; ++g) {{
                    const float sc = float(scales[size_t(gn) * size_t(K64) + size_t(g)]);
                    const float bi = float(biases[size_t(gn) * size_t(K64) + size_t(g)]);
                    {sc_inner}
                }}
                {sc_st}
            }}
        }}
        return;
    }}

    threadgroup float ws_f[{ws_halfs // 2}];
    threadgroup half* As = (threadgroup half*)ws_f;
    threadgroup half* Bs = As + {a_elems}u;

    simdgroup_float8x8 acc[{tn}];
    #pragma unroll
    for (uint j = 0u; j < {tn}u; ++j)
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

{x_ptr}
{w_ptr}
    const bool full_n = (n0 + BN <= N);

    for (uint k0 = 0u; k0 < K; k0 += BK) {{
        const uint k8 = k0 >> 3;
{load_a}
        {{
            const uint nr = lid >> {c_sh_b}, cc = lid & {c_mk_b}u;
            const uint gn = n0 + nr;
            const uint g = {g_expr};
            threadgroup half4* dst = (threadgroup half4*)(Bs + nr * STRIDE + cc * 32u);
            if ((full_n || gn < N) && g < K64) {{
{deq_b}
            }} else {{
                dst[0]=dst[1]=dst[2]=dst[3]=dst[4]=dst[5]=dst[6]=dst[7]=half4(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {{
            simdgroup_half8x8 ma, mb[{tn}];
            simdgroup_load(ma, As + kk, STRIDE);
            #pragma unroll
            for (uint j = 0u; j < {tn}u; ++j)
                simdgroup_load(mb[j], Bs + (sg * SM_N + j * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint j = 0u; j < {tn}u; ++j)
                simdgroup_multiply_accumulate(acc[j], ma, mb[j], acc[j]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float* cs_f = ws_f + sg * (8u * SM_N);
    #pragma unroll
    for (uint j = 0u; j < {tn}u; ++j)
        simdgroup_store(acc[j], cs_f + j * 8u, SM_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = sl; idx < M * SM_N; idx += 32u) {{
        const uint r = idx / SM_N, c = idx % SM_N;
        const uint gn = n0 + sg * SM_N + c;
        if (gn < N) {{
            {fast_st}
        }}
    }}
"""


def _get_q8_head_w10_kernel(
    *,
    variant: str,
    m_val: int,
    x_is_fp32: bool,
    bmax_block_size: int = 0,
    bmax_tg: int = 256,
    x_dtype: str | None = None,
) -> Any:
    x_tag = x_dtype if x_dtype is not None else ("f32" if x_is_fp32 else "bf16")
    bm_tag = f"_bm{bmax_block_size}_t{bmax_tg}" if bmax_block_size > 0 else ""
    if variant in ("mma_f32", "mma_h16", "m8n32_k128"):
        name = f"m1max_q8_head_w10_{variant}_{x_tag}{bm_tag}"
    else:
        name = f"m1max_q8_head_w10_{variant}_{x_tag}_m{m_val}{bm_tag}"
    k = _Q8_KERNEL_CACHE.get(name)
    if k is not None:
        return k
    if variant.startswith("tgx_"):
        source = _make_q8_head_tgx_source(m_val=m_val, mode=variant[4:], tile_k=512)
        header = _Q8_HEADER
    elif variant == "r2_qdot":
        source = _make_q8_head_multirow_source(m_val=m_val, r_row=2, x_is_fp32=x_is_fp32)
        header = _Q8_HEADER
    elif variant == "r4_qdot":
        source = _make_q8_head_multirow_source(m_val=m_val, r_row=4, x_is_fp32=x_is_fp32)
        header = _Q8_HEADER
    elif variant in W13_HEAD_VARIANTS:
        r_row = 4 if variant.startswith("r4_") else 2
        use_half = variant.endswith("_hpre")
        source = _make_q8_head_predeq_source(
            m_val=m_val,
            r_row=r_row,
            use_half=use_half,
            x_is_fp32=(x_tag == "f32"),
            bmax_block_size=bmax_block_size,
            bmax_tg=bmax_tg,
            x_dtype=x_tag,
        )
        header = _Q8_HEADER
    elif variant in ("r4_fpre_sp", "r4_hpre_sp"):
        source = _make_q8_head_predeq_source(
            m_val=m_val,
            r_row=4,
            use_half=(variant == "r4_hpre_sp"),
            x_is_fp32=(x_tag == "f32"),
            half_split=True,
            bmax_block_size=bmax_block_size,
            bmax_tg=bmax_tg,
            x_dtype=x_tag,
        )
        header = _Q8_HEADER
    elif variant == "r2_fpre_q4":
        source = _make_q8_head_predeq_source(
            m_val=m_val,
            r_row=2,
            use_half=False,
            x_is_fp32=(x_tag == "f32"),
            quarter_split=True,
            bmax_block_size=bmax_block_size,
            bmax_tg=bmax_tg,
            x_dtype=x_tag,
        )
        header = _Q8_HEADER
    elif variant == "m8n32_k128":
        source = _make_w14_m8_decode_mma_source(
            bn=32, bk=128, bits=8, out_mode="fp32", x_is_fp32=x_is_fp32
        )
        header = _Q8_PREFILL_MMA_HEADER
    elif variant in ("mma_f32", "mma_h16"):
        sram_dtype = "float" if variant == "mma_f32" else "half"
        source = _make_q8_head_mma_source(sram_dtype=sram_dtype, x_is_fp32=x_is_fp32)
        header = _Q8_HEAD_MMA_HEADER
    else:
        raise ValueError(f"Unsupported W10 head variant={variant!r}; expected one of {Q8_HEAD_W10_VARIANTS}")
    k = mx.fast.metal_kernel(
        name=name,
        input_names=["x", "weight", "scales", "biases"],
        output_names=["out", "bmax"] if bmax_block_size > 0 else ["out"],
        source=source,
        header=header,
    )
    _Q8_KERNEL_CACHE[name] = k
    return k


def _compute_bmax_fallback(logits: mx.array, block_size: int = 128) -> mx.array:
    """Exact IEEE-754 block-max fallback matching `_MINP_STAGE1_SOURCE` on GPU & CPU.

    - Any `NaN` or `+inf` in a block poisons that block to `NaN` (triggering Stage-2 dense fallback).
    - `-inf` is ignored cleanly (an all-`-inf` block yields `-inf`).
    - Partial tail blocks (`V % block_size != 0`) are padded with `-inf`.
    """
    lead_shape = logits.shape[:-1]
    v_out = int(logits.shape[-1])
    if v_out == 0:
        return mx.zeros((*lead_shape, 0), dtype=mx.float32)
    x = logits if logits.dtype == _MX_F32 else logits.astype(_MX_F32)
    n_blk = (v_out + block_size - 1) // block_size
    rem = v_out % block_size
    if rem != 0:
        pad = block_size - rem
        x = mx.concatenate(
            [x, mx.full((*lead_shape, pad), -float("inf"), dtype=_MX_F32)],
            axis=-1,
        )
    blocks = x.reshape(*lead_shape, n_blk, block_size)
    bad = mx.isnan(blocks) | mx.isposinf(blocks)
    has_bad = mx.any(bad, axis=-1)
    safe_blocks = mx.where(bad, mx.array(-float("inf"), dtype=_MX_F32), blocks)
    bm = mx.max(safe_blocks, axis=-1)
    return mx.where(has_bad, mx.array(float("nan"), dtype=_MX_F32), bm)


def _dispatch_q8_head_w10_bmax(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    variant: str,
    bmax_block_size: int = 128,
    threadgroup_size: int | None = None,
) -> tuple[mx.array, mx.array]:
    """W18-HEAD-BMAX: 1-dispatch fused FP32 logits + `(M, (V+B-1)//B)` FP32 `bmax`."""
    m_rows = x_2d.shape[0]
    n_out = weight.shape[0]
    k_in = x_2d.shape[1]
    x_dt = x_2d.dtype
    x_tag = _x_dtype_tag(x_dt)
    if x_2d.nbytes <= 64 or weight.nbytes <= 64 or scales.nbytes <= 64:
        x_in = x_2d.astype(_MX_F32) if x_dt == _MX_F16 else x_2d
        out_2d = _dispatch_q8_metal(
            x_in, weight, scales, biases, out_mode="fp32", out_dtype=_MX_F32
        )
        return out_2d, _compute_bmax_fallback(out_2d, bmax_block_size)

    if variant in _W16_HEAD_SET:
        kb = _w16_k_bucket(k_in)
        sc_dt = scales.dtype
        rpsg, nsg, _, _, force_vpt, _ = _w16_m1_spec(variant)
        tile_rows = rpsg * nsg
        if (
            (n_out % bmax_block_size) == 0
            and bmax_block_size >= tile_rows
            and (bmax_block_size % tile_rows) == 0
            and (n_out * (k_in >> 2)) < 0x7FFF_0000
            and kb >= 1
        ):
            ckey = (variant, m_rows, n_out, kb, x_dt, sc_dt, bmax_block_size, 0)
            plan = _HEAD_BMAX_DISPATCH_CACHE.get(ckey)
            if plan is None:
                vpt = force_vpt if force_vpt is not None else (16 if kb >= 2 else 8)
                kernel = _get_w16_m1_q_kernel(
                    bits=8,
                    m_val=m_rows,
                    variant=variant,
                    out_mode="fp32",
                    vpt=vpt,
                    u4_2h=False,
                    x_is_fp32=(x_dt == _MX_F32),
                    x_dtype=x_tag,
                    bmax_block_size=bmax_block_size,
                )
                n_blk = n_out // bmax_block_size
                plan = (
                    kernel,
                    _TEMPLATE_T_META[sc_dt],
                    (32, n_blk * nsg, 1),
                    (32, nsg, 1),
                    [(m_rows, n_out), (m_rows, n_blk)],
                )
                _HEAD_BMAX_DISPATCH_CACHE[ckey] = plan
            kernel, tpl, grid, tg_t, osh = plan
            out_2d, bmax_2d = kernel(
                inputs=[x_2d, weight, scales, biases],
                template=tpl,
                grid=grid,
                threadgroup=tg_t,
                output_shapes=osh,
                output_dtypes=_OUT_DT_F32_2,
            )
            return out_2d, bmax_2d
        # Arbitrary/odd N or small K fallback: still fused 1-dispatch via `r4_fpre_sp`!
        variant = "r4_fpre_sp"

    if variant in _W21_HEAD_SET:
        if _w21_can_dispatch(8, variant, n_out, k_in):
            lanes, r_row, def_tg, _, _ = _w21_predeq_spec(variant)
            # `r_row=2` keeps FULL `TG=256` even at `bmax_block_size=32` (`16*2=32`, r_tiles=1)!
            # `r_row=4` shrinks to `TG=128` at `bmax_block_size=32` (`8*4=32`, r_tiles=1).
            if bmax_block_size == 32 and r_row == 4:
                bmax_tg = 128
            elif threadgroup_size == 128:
                bmax_tg = 128
            else:
                bmax_tg = def_tg
            sc_dt = scales.dtype
            ckey = (variant, m_rows, n_out, 1, x_dt, sc_dt, bmax_block_size, bmax_tg)
            plan = _HEAD_BMAX_DISPATCH_CACHE.get(ckey)
            if plan is None:
                kernel = _get_w21_predeq_q_kernel(
                    bits=8,
                    m_val=m_rows,
                    variant=variant,
                    out_mode="fp32",
                    x_dtype=x_tag,
                    tg_size=bmax_tg,
                    bmax_block_size=bmax_block_size,
                )
                n_blk = (n_out + bmax_block_size - 1) // bmax_block_size
                tg_t = _TG_128 if bmax_tg == 128 else _TG_256
                plan = (
                    kernel,
                    _TEMPLATE_T_META[sc_dt],
                    (n_blk * bmax_tg, 1, 1),
                    tg_t,
                    [(m_rows, n_out), (m_rows, n_blk)],
                )
                _HEAD_BMAX_DISPATCH_CACHE[ckey] = plan
            kernel, tpl, grid, tg_t, osh = plan
            out_2d, bmax_2d = kernel(
                inputs=[x_2d, weight, scales, biases],
                template=tpl,
                grid=grid,
                threadgroup=tg_t,
                output_shapes=osh,
                output_dtypes=_OUT_DT_F32_2,
            )
            return out_2d, bmax_2d
        variant = "r4_fpre_sp"

    if variant in _Q8_HEAD_PREDEQ_BMAX_SET:
        if bmax_block_size == 32:
            bmax_tg = 128
        elif threadgroup_size == 128:
            bmax_tg = 128
        else:
            bmax_tg = 256
        sc_dt = scales.dtype
        ckey = (variant, m_rows, n_out, 0, x_dt, sc_dt, bmax_block_size, bmax_tg)
        plan = _HEAD_BMAX_DISPATCH_CACHE.get(ckey)
        if plan is None:
            kernel = _get_q8_head_w10_kernel(
                variant=variant,
                m_val=m_rows,
                x_is_fp32=(x_dt == _MX_F32),
                bmax_block_size=bmax_block_size,
                bmax_tg=bmax_tg,
                x_dtype=x_tag,
            )
            n_blk = (n_out + bmax_block_size - 1) // bmax_block_size
            tg_t = _TG_128 if bmax_tg == 128 else _TG_256
            plan = (
                kernel,
                _TEMPLATE_T_META[sc_dt],
                (n_blk * bmax_tg, 1, 1),
                tg_t,
                [(m_rows, n_out), (m_rows, n_blk)],
            )
            _HEAD_BMAX_DISPATCH_CACHE[ckey] = plan
        kernel, tpl, grid, tg_t, osh = plan
        out_2d, bmax_2d = kernel(
            inputs=[x_2d, weight, scales, biases],
            template=tpl,
            grid=grid,
            threadgroup=tg_t,
            output_shapes=osh,
            output_dtypes=_OUT_DT_F32_2,
        )
        return out_2d, bmax_2d

    x_in = x_2d.astype(_MX_F32) if x_dt == _MX_F16 else x_2d
    out_2d = _dispatch_q8_head_w10(
        x_in, weight, scales, biases, variant=variant, threadgroup_size=threadgroup_size
    )
    return out_2d, _compute_bmax_fallback(out_2d, bmax_block_size)


def _dispatch_q8_head_w10(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    variant: str,
    threadgroup_size: int | None = None,
) -> mx.array:
    m_rows = x_2d.shape[0]
    n_out = weight.shape[0]
    k_in = x_2d.shape[1]
    x_dt = x_2d.dtype
    x_is_fp32 = x_dt == _MX_F32
    x_tag = _x_dtype_tag(x_dt)
    if x_2d.nbytes <= 64 or weight.nbytes <= 64 or scales.nbytes <= 64:
        x_in = x_2d.astype(_MX_F32) if x_dt == _MX_F16 else x_2d
        return _dispatch_q8_metal(
            x_in, weight, scales, biases, out_mode="fp32", out_dtype=_MX_F32
        )
    if x_is_fp32 and variant.startswith("tgx_"):
        fallback_var = "u8x16_m" if variant == "tgx_bf" else "u8x16_g64"
        return _dispatch_q8_metal(
            x_2d, weight, scales, biases,
            out_mode="fp32", out_dtype=_MX_F32,
            threadgroup_size=threadgroup_size, variant=fallback_var,
        )
    if variant in _W16_HEAD_SET:
        kb = _w16_k_bucket(k_in)
        sc_dt = scales.dtype
        ckey = (variant, m_rows, n_out, kb, x_dt, sc_dt, 0)
        plan = _HEAD_W10_DISPATCH_CACHE.get(ckey)
        if plan is None:
            rpsg, nsg, _, _, force_vpt, _ = _w16_m1_spec(variant)
            if (n_out % (rpsg * nsg)) == 0 and (n_out * (k_in >> 2)) < 0x7FFF_0000 and kb >= 1:
                vpt = force_vpt if force_vpt is not None else (16 if kb >= 2 else 8)
                kernel = _get_w16_m1_q_kernel(
                    bits=8, m_val=m_rows, variant=variant, out_mode="fp32",
                    vpt=vpt, u4_2h=False, x_is_fp32=x_is_fp32, x_dtype=x_tag,
                )
                gy = (n_out // (rpsg * nsg)) * nsg
                plan = (kernel, _TEMPLATE_T_META[sc_dt], (32, gy, 1), (32, nsg, 1), [(m_rows, n_out)])
            else:
                fb_var = "r2_fpre" if rpsg == 2 else "r4_fpre_sp"
                kernel = _get_q8_head_w10_kernel(
                    variant=fb_var, m_val=m_rows, x_is_fp32=x_is_fp32, x_dtype=x_tag
                )
                grid = (
                    _pad_grid_x(((n_out + 1) // 2) * 8, 128)
                    if rpsg == 2
                    else _pad_grid_x(((n_out + 3) // 4) * 16, 128),
                    1,
                    1,
                )
                plan = (kernel, _TEMPLATE_T_META[sc_dt], grid, _TG_128, [(m_rows, n_out)])
            _HEAD_W10_DISPATCH_CACHE[ckey] = plan
        kernel, tpl, grid, tg_t, osh = plan
        (out_2d,) = kernel(
            inputs=[x_2d, weight, scales, biases],
            template=tpl,
            grid=grid,
            threadgroup=tg_t,
            output_shapes=osh,
            output_dtypes=_OUT_DT_F32,
        )
        return out_2d
    if variant in _W21_HEAD_SET:
        sc_dt = scales.dtype
        can_w21 = _w21_can_dispatch(8, variant, n_out, k_in)
        _, _, def_tg, _, _ = _w21_predeq_spec(variant)
        eff_tg = def_tg if threadgroup_size is None else (128 if threadgroup_size == 128 else 256)
        ckey = (variant, m_rows, n_out, 1 if can_w21 else 0, x_dt, sc_dt, eff_tg)
        plan = _HEAD_W10_DISPATCH_CACHE.get(ckey)
        if plan is None:
            if can_w21:
                lanes, r_row, _, _, _ = _w21_predeq_spec(variant)
                kernel = _get_w21_predeq_q_kernel(
                    bits=8, m_val=m_rows, variant=variant, out_mode="fp32", x_dtype=x_tag, tg_size=eff_tg
                )
                rows_per_tg = (eff_tg // lanes) * r_row
                n_tgs = (n_out + rows_per_tg - 1) // rows_per_tg
                tg_t = _TG_128 if eff_tg == 128 else _TG_256
                plan = (kernel, _TEMPLATE_T_META[sc_dt], (n_tgs * eff_tg, 1, 1), tg_t, [(m_rows, n_out)])
            else:
                kernel = _get_q8_head_w10_kernel(
                    variant="r4_fpre_sp", m_val=m_rows, x_is_fp32=x_is_fp32, x_dtype=x_tag
                )
                grid = (_pad_grid_x(((n_out + 3) // 4) * 16, 128), 1, 1)
                plan = (kernel, _TEMPLATE_T_META[sc_dt], grid, _TG_128, [(m_rows, n_out)])
            _HEAD_W10_DISPATCH_CACHE[ckey] = plan
        kernel, tpl, grid, tg_t, osh = plan
        (out_2d,) = kernel(
            inputs=[x_2d, weight, scales, biases],
            template=tpl,
            grid=grid,
            threadgroup=tg_t,
            output_shapes=osh,
            output_dtypes=_OUT_DT_F32,
        )
        return out_2d
    if x_dt == _MX_F16 and variant not in _Q8_HEAD_PREDEQ_BMAX_SET:
        x_2d = x_2d.astype(_MX_F32)
        x_dt = _MX_F32
        x_is_fp32 = True
        x_tag = "f32"
    tg = 128 if (threadgroup_size is None or variant in ("mma_f32", "mma_h16", "m8n32_k128")) else threadgroup_size
    sc_dt = scales.dtype
    ckey = (variant, m_rows, n_out, 0, x_dt, sc_dt, tg)
    plan = _HEAD_W10_DISPATCH_CACHE.get(ckey)
    if plan is None:
        kernel = _get_q8_head_w10_kernel(
            variant=variant, m_val=m_rows, x_is_fp32=x_is_fp32, x_dtype=x_tag
        )
        if variant in ("mma_f32", "mma_h16"):
            grid = (((n_out + 63) // 64) * 128, 1, 1)
            tpl = _TEMPLATE_T_META[sc_dt]
            tg_t = _TG_128
        elif variant == "m8n32_k128":
            grid = (((n_out + 31) // 32) * 128, 1, 1)
            tpl = _EMPTY_TPL
            tg_t = _TG_128
        elif variant in ("r4_qdot", "r4_fpre", "r4_hpre", "r4_fpre_sp", "r4_hpre_sp"):
            grid = (_pad_grid_x(((n_out + 3) // 4) * 16, tg), 1, 1)
            tpl = _TEMPLATE_T_META[sc_dt]
            tg_t = _TG_128 if tg == 128 else (_TG_256 if tg == 256 else (tg, 1, 1))
        elif variant in ("r2_qdot", "r2_fpre", "r2_hpre", "r2_fpre_q4", "tgx_r2"):
            grid = (_pad_grid_x(((n_out + 1) // 2) * 8, tg), 1, 1)
            tpl = _TEMPLATE_T_META[sc_dt]
            tg_t = _TG_128 if tg == 128 else (_TG_256 if tg == 256 else (tg, 1, 1))
        else:
            grid = (_pad_grid_x(n_out * 8, tg), 1, 1)
            tpl = _TEMPLATE_T_META[sc_dt]
            tg_t = _TG_128 if tg == 128 else (_TG_256 if tg == 256 else (tg, 1, 1))
        plan = (kernel, tpl, grid, tg_t, [(m_rows, n_out)])
        _HEAD_W10_DISPATCH_CACHE[ckey] = plan
    kernel, tpl, grid, tg_t, osh = plan
    (out_2d,) = kernel(
        inputs=[x_2d, weight, scales, biases],
        template=tpl,
        grid=grid,
        threadgroup=tg_t,
        output_shapes=osh,
        output_dtypes=_OUT_DT_F32,
    )
    return out_2d


def _q8_decode_head_metal(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
    return_bmax: bool = False,
    bmax_block_size: int = 128,
) -> mx.array | tuple[mx.array, mx.array]:
    if return_bmax:
        if variant in _Q8_HEAD_W10_SET:
            return _dispatch_q8_head_w10_bmax(
                x_2d,
                weight,
                scales,
                biases,
                variant=variant,
                bmax_block_size=bmax_block_size,
                threadgroup_size=threadgroup_size,
            )
        out_2d = _dispatch_q8_metal(
            x_2d,
            weight,
            scales,
            biases,
            out_mode="fp32",
            out_dtype=mx.float32,
            lane_mode=lane_mode,
            threadgroup_size=threadgroup_size,
            variant=variant,
        )
        return out_2d, _compute_bmax_fallback(out_2d, bmax_block_size)
    if variant in _Q8_HEAD_W10_SET:
        return _dispatch_q8_head_w10(
            x_2d, weight, scales, biases, variant=variant, threadgroup_size=threadgroup_size
        )
    # mx.fast.metal_kernel enforces row-contiguity natively in C++ (ensure_row_contiguous=True).
    return _dispatch_q8_metal(
        x_2d,
        weight,
        scales,
        biases,
        out_mode="fp32",
        out_dtype=mx.float32,
        lane_mode=lane_mode,
        threadgroup_size=threadgroup_size,
        variant=variant,
    )


def _vocab_chunked_fp32_q8_head(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
) -> mx.array:
    """Memory-safe FP32 logits fallback that never materializes a 3.07 GiB weight copy."""
    x_f32 = x_2d.astype(mx.float32)
    v_out = weight.shape[0]
    if v_out <= Q8_HEAD_VOCAB_CHUNK:
        return mx.quantized_matmul(
            x_f32,
            weight,
            scales=scales.astype(mx.float32),
            biases=biases.astype(mx.float32),
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
    chunks: list[mx.array] = []
    for start in range(0, v_out, Q8_HEAD_VOCAB_CHUNK):
        end = min(start + Q8_HEAD_VOCAB_CHUNK, v_out)
        chunks.append(
            mx.quantized_matmul(
                x_f32,
                weight[start:end],
                scales=scales[start:end].astype(mx.float32),
                biases=biases[start:end].astype(mx.float32),
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode="affine",
            )
        )
    return mx.concatenate(chunks, axis=-1)


def q8_decode_head(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
    per_m_variants: dict[int, str] | None = None,
    return_bmax: bool = False,
    bmax_block_size: int = 128,
) -> mx.array | tuple[mx.array, mx.array]:
    """Project hidden states against affine Q8(gs=64) `lm_head` into exact FP32 logits.

    Supports `M = 1..8` in a single non-NAX Metal dispatch (covering adaptive MTP `K=1..5`
    and `context_copy M=8`, accepting BF16, FP16, or FP32 `x`) with zero FP32/BF16 weight
    materialization and 0-ULP batch invariance across `M = 1..8`.
    For `9 <= M <= 16`, runs chunked Metal calls; for `M > 16`, uses vocab-chunked FP32.

    Supports explicit `variant` (including Wave 10 `W10-D3` `Q8_HEAD_W10_VARIANTS` and
    `"mlx_f32"`) as well as per-M routing via `per_m_variants` / `DEFAULT_Q8_HEAD_PER_M_VARIANTS`.

    Wave 18 (`W18-HEAD-BMAX`): When `return_bmax=True`, returns `(logits, bmax)` where
    `bmax` has shape `(*lead_shape, (V + bmax_block_size - 1) // bmax_block_size)` (default
    `bmax_block_size=128`, also supporting `64` and `32`) and dtype `float32`, fused directly
    into the single `lm_head` Metal dispatch for `r4_fpre_sp` (`_Q8_HEAD_PREDEQ_BMAX_SET`)
    and `m1_h2c_rx_v8_r4` (`_W16_HEAD_SET`) with 0 extra DRAM logit reads and bit-exact
    IEEE-754 parity with `_MINP_STAGE1_SOURCE` (unlocking 1-dispatch `verify_minp`!).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight [V, K//4], got {weight.shape}")
    if return_bmax and bmax_block_size not in (32, 64, 128):
        raise ValueError(f"Unsupported bmax_block_size={bmax_block_size}; expected 32, 64, or 128")
    v_out = weight.shape[0]
    k_in = x.shape[-1]
    lead_shape = x.shape[:-1]
    out_shape = (*lead_shape, v_out)
    n_blk = (v_out + bmax_block_size - 1) // bmax_block_size if v_out > 0 else 0
    bmax_shape = (*lead_shape, n_blk)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or v_out == 0:
        z = mx.zeros(out_shape, dtype=mx.float32)
        return (z, mx.zeros(bmax_shape, dtype=mx.float32)) if return_bmax else z
    if k_in == 0:
        z = mx.zeros(out_shape, dtype=mx.float32)
        return (z, mx.zeros(bmax_shape, dtype=mx.float32)) if return_bmax else z

    x_2d = x.reshape(m_rows, k_in)
    if (
        mx.default_device() != mx.gpu
        or not _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        logits = _vocab_chunked_fp32_q8_head(
            x_2d, weight, scales, biases, group_size=group_size, bits=bits
        ).reshape(out_shape)
        return (logits, _compute_bmax_fallback(logits, bmax_block_size)) if return_bmax else logits

    eff_variant = variant
    if eff_variant is None and lane_mode == "auto" and threadgroup_size is None:
        route_map = DEFAULT_Q8_HEAD_PER_M_VARIANTS if per_m_variants is None else per_m_variants
        if route_map and m_rows in route_map:
            eff_variant = route_map[m_rows]

    if x_2d.dtype not in (mx.bfloat16, mx.float16, mx.float32) or (
        x_2d.dtype == mx.float16
        and eff_variant not in _Q8_HEAD_PREDEQ_BMAX_SET
        and eff_variant not in _W16_HEAD_SET
        and eff_variant not in _W21_HEAD_SET
        and eff_variant not in ("wide_u1", "wide_u0", "wide_s4")
    ):
        x_2d = x_2d.astype(mx.float32)

    if (
        eff_variant == "mlx_f32"
        or (
            Q8_HEAD_NATIVE_F32_MIN_M <= m_rows <= Q8_HEAD_CHUNK_M_LIMIT
            and eff_variant is None
            and lane_mode == "auto"
            and threadgroup_size is None
        )
    ):
        # Real M1 Max G13 default for M=4..16 (#118): native MLX quantized_matmul(x_f32, ...)
        # hits 3.30-3.55 ms (~920 MiB peak, 0 3.07 GiB copy, ~1e-5 FP32 accuracy); overrideable
        # via `DEFAULT_Q8_HEAD_PER_M_VARIANTS` / `variant` after M1 Max W10-D3 A/B!
        logits = mx.quantized_matmul(
            x_2d.astype(mx.float32),
            weight,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        ).reshape(out_shape)
        return (logits, _compute_bmax_fallback(logits, bmax_block_size)) if return_bmax else logits

    if 1 <= m_rows <= MAX_SKINNY_Q8_M:
        if return_bmax:
            out_2d, bm_2d = _q8_decode_head_metal(
                x_2d,
                weight,
                scales,
                biases,
                lane_mode=lane_mode,
                threadgroup_size=threadgroup_size,
                variant=eff_variant,
                return_bmax=True,
                bmax_block_size=bmax_block_size,
            )
            return out_2d.reshape(out_shape), bm_2d.reshape(bmax_shape)
        return _q8_decode_head_metal(
            x_2d, weight, scales, biases,
            lane_mode=lane_mode, threadgroup_size=threadgroup_size, variant=eff_variant,
        ).reshape(out_shape)

    if m_rows <= Q8_HEAD_CHUNK_M_LIMIT:
        if return_bmax:
            l_parts: list[mx.array] = []
            b_parts: list[mx.array] = []
            for s in range(0, m_rows, MAX_SKINNY_Q8_M):
                lp, bp = _q8_decode_head_metal(
                    x_2d[s : min(s + MAX_SKINNY_Q8_M, m_rows)],
                    weight,
                    scales,
                    biases,
                    lane_mode=lane_mode,
                    threadgroup_size=threadgroup_size,
                    variant=eff_variant,
                    return_bmax=True,
                    bmax_block_size=bmax_block_size,
                )
                l_parts.append(lp)
                b_parts.append(bp)
            return (
                mx.concatenate(l_parts, axis=0).reshape(out_shape),
                mx.concatenate(b_parts, axis=0).reshape(bmax_shape),
            )
        parts = [
            _q8_decode_head_metal(
                x_2d[s : min(s + MAX_SKINNY_Q8_M, m_rows)],
                weight, scales, biases,
                lane_mode=lane_mode, threadgroup_size=threadgroup_size, variant=eff_variant,
            )
            for s in range(0, m_rows, MAX_SKINNY_Q8_M)
        ]
        return mx.concatenate(parts, axis=0).reshape(out_shape)

    logits = _vocab_chunked_fp32_q8_head(
        x_2d, weight, scales, biases, group_size=group_size, bits=bits
    ).reshape(out_shape)
    return (logits, _compute_bmax_fallback(logits, bmax_block_size)) if return_bmax else logits


# ---------------------------------------------------------------------------
# 1b. Wave 8 (`W8-P3`): Fused TG-SRAM Non-NAX `simdgroup_half8x8` Q8/Q4 Prefill MMA
# ---------------------------------------------------------------------------
_Q8_PREFILL_MMA_HEADER = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct bf16x8 {
    metal::vec<bfloat, 4> lo;
    metal::vec<bfloat, 4> hi;
};

struct h16x8 {
    half4 lo;
    half4 hi;
};

struct u8x8 {
    uchar4 q0;
    uchar4 q1;
};

struct u8x16 {
    uchar4 q0;
    uchar4 q1;
    uchar4 q2;
    uchar4 q3;
};

inline short2 sg_frag_coord(ushort lane_id) {
    const short qid = lane_id >> 2;
    const short fm = (qid & 4) + ((lane_id >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((lane_id & 1) << 1);
    return short2(fn, fm);
}

inline bfloat apply_crelu2_bf16(float acc, float sc) {
    float z = float(bfloat(acc));
    if (z <= 0.0f && sc > 0.0f) return bfloat(0.0f);
    float clamped = float(bfloat(sc * metal::precise::tanh(z / sc)));
    bool is_nan = (as_type<uint>(clamped) & 0x7fffffffu) > 0x7f800000u;
    float r = is_nan ? clamped : (clamped > 0.0f ? clamped : 0.0f);
    return bfloat(r * r);
}
"""


def _make_q8_prefill_mma_source(
    *,
    variant: str,  # "k16_db_hd" | "k16_db_fd" | "k32_hd" | "k32_fd"
    bits: int,     # 8 | 4
    apply_crelu2: bool,
) -> str:
    """Build Wave 8 (`W8-P3`) non-NAX fused TG-SRAM `simdgroup_half8x8 -> float8x8` Q8/Q4 Prefill MMA.

    Eliminates `G13PrefillQ8Linear`'s 108 MiB BF16 DRAM dequant round-trip (`6.66 GB/chunk`)
    while matching 100%+ of pure non-NAX dense `simdgroup_half8x8` ceiling:
    - `"k16_db_hd"` / `"k16_db_fd"`: `BM=64, BN=64, BK=16`, `WM=2, WN=2` (128 threads, 100%
      balanced 1:1 thread->chunk load, zero load loops), double-buffered `12.0 KiB` TG SRAM
      (2 TGs/core on M1 Max G13, ONLY 1 barrier per K-step), software-pipelined global reads
      issued before MMA of current stage!
    - `"k32_hd"` / `"k32_fd"`: `BM=64, BN=64, BK=32`, single-buffered `10.0 KiB` TG SRAM
      (3 TGs/core on M1 Max G13!), 128-bit coalesced `u8x16` / `u8x8` weight loads.
    - Direct 32-bit `bfloat2` register-to-DRAM epilogue via `sg_frag_coord` (ZERO `Cs` SRAM
      round-trip, +9.4% faster than `Cs` store!), optional fused `clamped_relu2` epilogue,
      adaptive L2/SLC tile swizzle (`SW_LOG` in {0, 1, 2}), and uniform G13 16B alignment guard!
    """
    if variant not in Q8_PREFILL_MMA_VARIANTS:
        raise ValueError(f"Unsupported prefill MMA variant={variant!r}; expected {Q8_PREFILL_MMA_VARIANTS}")
    if bits not in (4, 8):
        raise ValueError(f"Unsupported prefill MMA bits={bits}; expected 4 or 8")

    double_buf = variant.startswith("k16_db")
    half_deq = variant.endswith("_hd")
    bk = 16 if double_buf else 32
    bm, bn = 64, 64
    as_stride = bk + 8  # +16B pad eliminates 32-bank TG SRAM conflicts
    bs_stride = bk + 8
    as_elems = bm * as_stride
    bs_elems = bn * bs_stride
    stage_elems = as_elems + bs_elems
    sram_u4 = ((stage_elems * (2 if double_buf else 1)) * 2 + 15) // 16

    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if apply_crelu2 else ""
    val_x = "apply_crelu2_bf16(v.x, clamp_sc)" if apply_crelu2 else "bfloat(v.x)"
    val_y = "apply_crelu2_bf16(v.y, clamp_sc)" if apply_crelu2 else "bfloat(v.y)"

    def _emit_mma(as_ptr: str, bs_ptr: str) -> str:
        return f"""
            #pragma unroll
            for (uint kk = 0u; kk < {bk}u; kk += 8u) {{
                simdgroup_half8x8 a_frag[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {{
                    simdgroup_load(a_frag[i], {as_ptr} + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                }}
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, {bs_ptr} + (sg_col0 + j * 8) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {{
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                    }}
                }}
            }}"""

    def _emit_store(safe: bool) -> str:
        if not safe:
            return f"""
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
            const size_t r = size_t(m0 + sg_row0 + i * 8 + fm);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                const size_t c = size_t(n0 + sg_col0 + j * 8 + fn);
                const float2 v = reinterpret_cast<thread const float2&>(acc[i][j].thread_elements());
                *(device metal::vec<bfloat, 2>*)(out + r * size_t(N) + c) = metal::vec<bfloat, 2>({val_x}, {val_y});
            }}
        }}"""
        return f"""
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
            const uint r = m0 + uint(sg_row0 + i * 8 + fm);
            if (r < M) {{
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    const uint c = n0 + uint(sg_col0 + j * 8 + fn);
                    const float2 v = reinterpret_cast<thread const float2&>(acc[i][j].thread_elements());
                    const size_t base = size_t(r) * size_t(N) + size_t(c);
                    if ((c + 1u < N) && ((base & 1ul) == 0ul)) {{
                        *(device metal::vec<bfloat, 2>*)(out + base) = metal::vec<bfloat, 2>({val_x}, {val_y});
                    }} else {{
                        if (c < N) out[base] = {val_x};
                        if (c + 1u < N) out[base + 1ul] = {val_y};
                    }}
                }}
            }}
        }}"""

    # Unaligned scalar fallback (Apple G13 safety for arbitrary offset slices)
    if bits == 8:
        scalar_b_fill = """
                if (b_row < N) {
                    const uint g_l = k_step >> 2;
                    const float sc_f = float(scales[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                    const float bi_f = float(biases[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                    const size_t wb = size_t(b_row) * size_t(K64 * 16u) + size_t((k_step * 2u + bk_half) * 2u);
                    const uint w0 = weight[wb];
                    const uint w1 = weight[wb + 1ul];
                    const uchar4 q0 = uchar4(w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, (w0 >> 24) & 255u);
                    const uchar4 q1 = uchar4(w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, (w1 >> 24) & 255u);
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_loc * BS_STRIDE + (bk_half << 3));
                    bdst[0] = half4(fma(float4(q0), sc_f, bi_f));
                    bdst[1] = half4(fma(float4(q1), sc_f, bi_f));
                } else {
                    *(threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (bk_half << 3)) = uint4(0u);
                }"""
    else:
        scalar_b_fill = """
                if (b_row < N) {
                    const uint g_l = k_step >> 2;
                    const float sc_f = float(scales[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                    const float bi_f = float(biases[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                    const uint wq = weight[size_t(b_row) * size_t(K64 * 8u) + size_t(k_step * 2u + bk_half)];
                    const uchar4 n0 = uchar4(wq & 15u, (wq >> 4) & 15u, (wq >> 8) & 15u, (wq >> 12) & 15u);
                    const uchar4 n1 = uchar4((wq >> 16) & 15u, (wq >> 20) & 15u, (wq >> 24) & 15u, (wq >> 28) & 15u);
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_loc * BS_STRIDE + (bk_half << 3));
                    bdst[0] = half4(fma(float4(n0), sc_f, bi_f));
                    bdst[1] = half4(fma(float4(n1), sc_f, bi_f));
                } else {
                    *(threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (bk_half << 3)) = uint4(0u);
                }"""

    scalar_fallback = f"""
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const uint k16_steps = K64 * 4u;
        const uint am_loc = tid >> 1;
        const uint ak_half = tid & 1u;
        const uint a_row = m0 + am_loc;
        const uint bn_loc = tid >> 1;
        const uint bk_half = tid & 1u;
        const uint b_row = n0 + bn_loc;
        for (uint k_step = 0u; k_step < k16_steps; ++k_step) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (a_row < M) {{
                const size_t xb = size_t(a_row) * size_t(K) + size_t(k_step * 16u + ak_half * 8u);
                threadgroup half* ad = As + am_loc * AS_STRIDE + (ak_half << 3);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) ad[i] = half(float(x[xb + i]));
            }} else {{
                *(threadgroup uint4*)(As + am_loc * AS_STRIDE + (ak_half << 3)) = uint4(0u);
            }}
{scalar_b_fill}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                simdgroup_half8x8 a_frag[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {{
                    simdgroup_load(a_frag[i], As + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                }}
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, Bs + (sg_col0 + j * 8) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {{
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                    }}
                }}
            }}
        }}
{_emit_store(True)}
        return;
    }}"""

    if double_buf:
        meta_t = "half" if half_deq else "float"
        if bits == 8:
            w_ptr_decl = "    const device u8x8* w8 = (const device u8x8*)weight;\n    const uint K_w = K64 * 8u;"
            def _load_b(safe: bool, step_expr: str) -> str:
                return f"""
            u8x8 wq_r = {{uchar4(0), uchar4(0)}};
            {meta_t} sc_r = 0, bi_r = 0;
            if ({'b_row < N' if safe else 'true'}) {{
                const uint g_l = ({step_expr}) >> 2;
                wq_r = w8[size_t(b_row) * size_t(K_w) + size_t(({step_expr}) * 2u + bk_half)];
                sc_r = {meta_t}(scales[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                bi_r = {meta_t}(biases[size_t(b_row) * size_t(K64) + size_t(g_l)]);
            }}"""
            def _store_b(bs_ptr: str) -> str:
                if half_deq:
                    return f"""
            {{
                threadgroup half4* bdst = (threadgroup half4*)({bs_ptr} + bn_loc * BS_STRIDE + (bk_half << 3));
                bdst[0] = fma(half4(wq_r.q0), sc_r, bi_r);
                bdst[1] = fma(half4(wq_r.q1), sc_r, bi_r);
            }}"""
                return f"""
            {{
                threadgroup half4* bdst = (threadgroup half4*)({bs_ptr} + bn_loc * BS_STRIDE + (bk_half << 3));
                bdst[0] = half4(fma(float4(wq_r.q0), sc_r, bi_r));
                bdst[1] = half4(fma(float4(wq_r.q1), sc_r, bi_r));
            }}"""
        else:
            w_ptr_decl = "    const device uint* w4 = (const device uint*)weight;\n    const uint K_w = K64 * 8u;"
            def _load_b(safe: bool, step_expr: str) -> str:
                return f"""
            uint wq_r = 0u;
            {meta_t} sc_r = 0, bi_r = 0;
            if ({'b_row < N' if safe else 'true'}) {{
                const uint g_l = ({step_expr}) >> 2;
                wq_r = w4[size_t(b_row) * size_t(K_w) + size_t(({step_expr}) * 2u + bk_half)];
                sc_r = {meta_t}(scales[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                bi_r = {meta_t}(biases[size_t(b_row) * size_t(K64) + size_t(g_l)]);
            }}"""
            def _store_b(bs_ptr: str) -> str:
                e0 = "fma(half4(n0), sc_r, bi_r)" if half_deq else "half4(fma(float4(n0), sc_r, bi_r))"
                e1 = "fma(half4(n1), sc_r, bi_r)" if half_deq else "half4(fma(float4(n1), sc_r, bi_r))"
                return f"""
            {{
                threadgroup half4* bdst = (threadgroup half4*)({bs_ptr} + bn_loc * BS_STRIDE + (bk_half << 3));
                const uchar4 n0 = uchar4(wq_r & 15u, (wq_r >> 4) & 15u, (wq_r >> 8) & 15u, (wq_r >> 12) & 15u);
                const uchar4 n1 = uchar4((wq_r >> 16) & 15u, (wq_r >> 20) & 15u, (wq_r >> 24) & 15u, (wq_r >> 28) & 15u);
                bdst[0] = {e0};
                bdst[1] = {e1};
            }}"""

        def _load_a(safe: bool, step_expr: str) -> str:
            return f"""
            bf16x8 xv_r;
            if ({'a_row < M' if safe else 'true'}) {{
                xv_r = x8[size_t(a_row) * size_t(K8) + size_t(({step_expr}) * 2u + ak_half)];
            }} else {{
                xv_r.lo = metal::vec<bfloat, 4>(0);
                xv_r.hi = metal::vec<bfloat, 4>(0);
            }}"""

        def _store_a(as_ptr: str) -> str:
            return f"""
            {{
                threadgroup half4* adst = (threadgroup half4*)({as_ptr} + am_loc * AS_STRIDE + (ak_half << 3));
                adst[0] = half4(float4(xv_r.lo));
                adst[1] = half4(float4(xv_r.hi));
            }}"""

        def _emit_main_loop(safe: bool) -> str:
            return f"""
        const uint am_loc = tid >> 1;
        const uint ak_half = tid & 1u;
        const uint a_row = m0 + am_loc;
        const uint bn_loc = tid >> 1;
        const uint bk_half = tid & 1u;
        const uint b_row = n0 + bn_loc;
        const uint K_steps = K64 * 4u;
        {{
{_load_a(safe, '0u')}
{_load_b(safe, '0u')}
{_store_a('sram_h')}
{_store_b(f'(sram_h + {as_elems}u)')}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_step = 0u; k_step < K_steps - 1u; ++k_step) {{
            const uint cur = k_step & 1u;
            const uint nxt = cur ^ 1u;
            threadgroup half* As_cur = sram_h + cur * {stage_elems}u;
            threadgroup half* Bs_cur = As_cur + {as_elems}u;
            threadgroup half* As_nxt = sram_h + nxt * {stage_elems}u;
            threadgroup half* Bs_nxt = As_nxt + {as_elems}u;
{_load_a(safe, 'k_step + 1u')}
{_load_b(safe, 'k_step + 1u')}
{_emit_mma('As_cur', 'Bs_cur')}
{_store_a('As_nxt')}
{_store_b('Bs_nxt')}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {{
            const uint last = (K_steps - 1u) & 1u;
            threadgroup half* As_last = sram_h + last * {stage_elems}u;
            threadgroup half* Bs_last = As_last + {as_elems}u;
{_emit_mma('As_last', 'Bs_last')}
        }}"""
    else:
        # Single-buffered BK=32 (10.0 KiB SRAM -> 3 TGs/core on M1 Max G13!)
        if bits == 8:
            w_ptr_decl = "    const device u8x16* w16 = (const device u8x16*)weight;\n    const uint K16 = K64 * 4u;"
            if half_deq:
                b_deq = """
                    const half sc = half(scales[size_t(b_row) * size_t(K64) + size_t(g)]);
                    const half bi = half(biases[size_t(b_row) * size_t(K64) + size_t(g)]);
                    bdst[0] = fma(half4(wq.q0), sc, bi);
                    bdst[1] = fma(half4(wq.q1), sc, bi);
                    bdst[2] = fma(half4(wq.q2), sc, bi);
                    bdst[3] = fma(half4(wq.q3), sc, bi);"""
            else:
                b_deq = """
                    const float sc = float(scales[size_t(b_row) * size_t(K64) + size_t(g)]);
                    const float bi = float(biases[size_t(b_row) * size_t(K64) + size_t(g)]);
                    bdst[0] = half4(fma(float4(wq.q0), sc, bi));
                    bdst[1] = half4(fma(float4(wq.q1), sc, bi));
                    bdst[2] = half4(fma(float4(wq.q2), sc, bi));
                    bdst[3] = half4(fma(float4(wq.q3), sc, bi));"""
            b_inner = f"""
                const u8x16 wq = w16[size_t(b_row) * size_t(K16) + size_t(k_step * 2u + bk16)];
                threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
{b_deq}"""
        else:
            w_ptr_decl = "    const device u8x8* w8 = (const device u8x8*)weight;\n    const uint K16 = K64 * 4u;"
            if half_deq:
                b_deq = """
                    const half sc = half(scales[size_t(b_row) * size_t(K64) + size_t(g)]);
                    const half bi = half(biases[size_t(b_row) * size_t(K64) + size_t(g)]);
                    bdst[0] = fma(half4(a0), sc, bi);
                    bdst[1] = fma(half4(a1), sc, bi);
                    bdst[2] = fma(half4(a2), sc, bi);
                    bdst[3] = fma(half4(a3), sc, bi);"""
            else:
                b_deq = """
                    const float sc = float(scales[size_t(b_row) * size_t(K64) + size_t(g)]);
                    const float bi = float(biases[size_t(b_row) * size_t(K64) + size_t(g)]);
                    bdst[0] = half4(fma(float4(a0), sc, bi));
                    bdst[1] = half4(fma(float4(a1), sc, bi));
                    bdst[2] = half4(fma(float4(a2), sc, bi));
                    bdst[3] = half4(fma(float4(a3), sc, bi));"""
            b_inner = f"""
                const u8x8 wq = w8[size_t(b_row) * size_t(K16) + size_t(k_step * 2u + bk16)];
                threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
                const uchar4 a0 = uchar4(wq.q0.x & 15u, wq.q0.x >> 4, wq.q0.y & 15u, wq.q0.y >> 4);
                const uchar4 a1 = uchar4(wq.q0.z & 15u, wq.q0.z >> 4, wq.q0.w & 15u, wq.q0.w >> 4);
                const uchar4 a2 = uchar4(wq.q1.x & 15u, wq.q1.x >> 4, wq.q1.y & 15u, wq.q1.y >> 4);
                const uchar4 a3 = uchar4(wq.q1.z & 15u, wq.q1.z >> 4, wq.q1.w & 15u, wq.q1.w >> 4);
{b_deq}"""

        def _emit_main_loop(safe: bool) -> str:
            cond_a = "if (m0 + am < M)" if safe else "if (true)"
            cond_b = "if (b_row < N)" if safe else "if (true)"
            return f"""
        const uint bn_loc = tid >> 1;
        const uint bk16 = tid & 1u;
        const uint b_row = n0 + bn_loc;
        const uint K_steps = K64 * 2u;
        for (uint k_step = 0u; k_step < K_steps; ++k_step) {{
            const uint g = k_step >> 1;
            const uint k8_base = k_step * 4u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint idx = tid; idx < 256u; idx += 128u) {{
                const uint am = idx >> 2;
                const uint ak8 = idx & 3u;
                {cond_a} {{
                    const bf16x8 xv = x8[size_t(m0 + am) * size_t(K8) + size_t(k8_base + ak8)];
                    threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak8 << 3));
                    adst[0] = half4(float4(xv.lo));
                    adst[1] = half4(float4(xv.hi));
                }} else {{
                    *(threadgroup uint4*)(As + am * AS_STRIDE + (ak8 << 3)) = uint4(0u);
                }}
            }}
            {cond_b} {{{b_inner}
            }} else {{
                threadgroup uint4* bdst = (threadgroup uint4*)(Bs + bn_loc * BS_STRIDE + (bk16 << 4));
                bdst[0] = uint4(0u);
                bdst[1] = uint4(0u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_emit_mma('As', 'Bs')}
        }}"""

    return f"""
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    const uint M = x_shape[0];
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
{sc_decl}
    const uint tiles_m = (M + 63u) / 64u;
    const uint tiles_n = (N + 63u) / 64u;
    const uint3 tg_pos = threadgroup_position_in_grid;
    const uint tile_m = (tg_pos.y << SW_LOG) + (tg_pos.x & ((1u << SW_LOG) - 1u));
    const uint tile_n = tg_pos.x >> SW_LOG;
    if (tile_m >= tiles_m || tile_n >= tiles_n) return;
    const uint m0 = tile_m * 64u;
    const uint n0 = tile_n * 64u;

    const uint tid = thread_index_in_threadgroup;
    const uint simd_gid = tid >> 5;
    const uint simd_lid = tid & 31u;
    const uint sg_m = simd_gid >> 1;
    const uint sg_n = simd_gid & 1u;
    const short2 sc_xy = sg_frag_coord(simd_lid);
    const short fm = sc_xy.y;
    const short fn = sc_xy.x;
    const short sg_row0 = short(sg_m) * 32;
    const short sg_col0 = short(sg_n) * 32;

    threadgroup uint4 sram_raw[{sram_u4}];
    threadgroup half* sram_h = (threadgroup half*)sram_raw;
    threadgroup half* As = sram_h;
    threadgroup half* Bs = As + {as_elems}u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{scalar_fallback}

    const device bf16x8* x8 = (const device bf16x8*)x;
{w_ptr_decl}

    if (m0 + 64u <= M && n0 + 64u <= N && ((N & 1u) == 0u)) {{
{_emit_main_loop(False)}
{_emit_store(False)}
    }} else {{
{_emit_main_loop(True)}
{_emit_store(True)}
    }}
"""


_W12_PREFILL_MMA_SPECS: dict[str, tuple[int, int, int, int, bool]] = {
    # variant: (BM, BN, BK, pad, double_buf)
    "k32_p0_cs": (64, 64, 32, 0, False),
    "k32_p4_cs": (64, 64, 32, 4, False),
    "k16_db_p0_cs": (64, 64, 16, 0, True),
    "m32n64_k32_cs": (32, 64, 32, 8, False),
    "m64n32_k32_cs": (64, 32, 32, 8, False),
    "m32n64_k64_cs": (32, 64, 64, 8, False),
}


def _make_w12_prefill_mma_source(*, variant: str, bits: int, apply_crelu2: bool) -> str:
    """Build Wave 12 (`W12-P1`) ultra-compact <=8.0 KiB (4 TGs/core G13!) & `cs_half`
    coalesced-128B-store non-NAX Q4/Q8 prefill MMA kernel (`T=32..4096`).

    Key wins over Wave 8 `k32_hd`:
    1. `k32_p0_cs` & `k16_db_p0_cs` hit **8.00 KiB EXACTLY** (`3 -> 4` TGs/core = `+33%` G13
       occupancy!), while `m32n64_k32_cs`/`m64n32_k32_cs` hit **7.50 KiB** (`4` TGs/core + HALF
       accumulator regs!).
    2. `g64`-hoisted `scales`/`biases` (loaded ONCE per 64 K-elements instead of 2-4x!).
    3. Vectorized `uchar4` Q4 nibble unpack (`u & 15`, `u >> 4` -> 2 `half4` FMAs vs 16 scalar shifts!).
    4. Reuses `As+Bs` SRAM for 16-row `cs_half` coalesced 128-byte DRAM writes (zero extra SRAM,
       eliminating partial-line RFO writes) with optional register-fused `clamped_relu2` epilogue!
    5. Uniform Apple7 G13 16-byte alignment scalar fallback + odd-M/odd-N safety + zero neg-inf macros!
    """
    bm, bn, bk, pad, double_buf = _W12_PREFILL_MMA_SPECS[variant]
    assert bits in (4, 8)
    wm, wn = 2, 2
    tg_threads = 128
    tm = bm // (wm * 8)
    tn = bn // (wn * 8)
    as_stride = bk + pad
    bs_stride = bk + pad
    as_elems = bm * as_stride
    bs_elems = bn * bs_stride
    stage_elems = as_elems + bs_elems
    cs_rows = 16
    cs_stride = bn + 4
    ab_bytes = stage_elems * (2 if double_buf else 1) * 2
    sram_bytes = max(ab_bytes, cs_rows * cs_stride * 4)
    sram_u4 = (sram_bytes + 15) // 16

    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if apply_crelu2 else ""
    ep_conv = (
        (lambda expr: f"apply_crelu2_bf16({expr}, clamp_sc)")
        if apply_crelu2
        else (lambda expr: f"bfloat({expr})")
    )

    # Coalesced cs_half 16-row multi-pass epilogue (zero extra SRAM, 128B DRAM writes!)
    n_cs_passes = bm // cs_rows
    cs_vec_chunks = (cs_rows * bn) // 8
    cs_col_chunks = bn // 8
    cs_iters = max(1, cs_vec_chunks // tg_threads)
    cs_guard = f"tid < {cs_vec_chunks}u" if cs_vec_chunks < tg_threads else None

    def _emit_cs_store(safe: bool) -> str:
        passes = []
        for p in range(n_cs_passes):
            rm0 = p * cs_rows
            sg_stores = f"""            #pragma unroll
            for (int i = 0; i < {tm}; ++i) {{
                const uint rg = sg_row0 + uint(i * 8);
                if (rg >= {rm0}u && rg < {rm0 + cs_rows}u) {{
                    const uint rloc = rg - {rm0}u;
                    #pragma unroll
                    for (int j = 0; j < {tn}; ++j) {{
                        simdgroup_store(acc[i][j], Cs + rloc * CS_STRIDE + (sg_col0 + uint(j * 8)), CS_STRIDE);
                    }}
                }}
            }}"""
            drain_lines = []
            for it in range(cs_iters):
                idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
                cond_open = f"if ({cs_guard}) {{" if cs_guard else "{"
                if not safe:
                    drain_body = f"""                    const float4 v0 = *(const threadgroup float4*)(Cs + cr * CS_STRIDE + cc);
                    const float4 v1 = *(const threadgroup float4*)(Cs + cr * CS_STRIDE + cc + 4u);
                    bf16x8 bv;
                    bv.lo = metal::vec<bfloat, 4>({ep_conv('v0.x')}, {ep_conv('v0.y')}, {ep_conv('v0.z')}, {ep_conv('v0.w')});
                    bv.hi = metal::vec<bfloat, 4>({ep_conv('v1.x')}, {ep_conv('v1.y')}, {ep_conv('v1.z')}, {ep_conv('v1.w')});
                    *(device bf16x8*)(out + size_t(gr) * size_t(N) + size_t(gc)) = bv;"""
                else:
                    drain_body = f"""                    if (gr < M) {{
                        const float4 v0 = *(const threadgroup float4*)(Cs + cr * CS_STRIDE + cc);
                        const float4 v1 = *(const threadgroup float4*)(Cs + cr * CS_STRIDE + cc + 4u);
                        const size_t base = size_t(gr) * size_t(N) + size_t(gc);
                        if ((gc + 8u <= N) && ((base & 7ul) == 0ul) && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {{
                            bf16x8 bv;
                            bv.lo = metal::vec<bfloat, 4>({ep_conv('v0.x')}, {ep_conv('v0.y')}, {ep_conv('v0.z')}, {ep_conv('v0.w')});
                            bv.hi = metal::vec<bfloat, 4>({ep_conv('v1.x')}, {ep_conv('v1.y')}, {ep_conv('v1.z')}, {ep_conv('v1.w')});
                            *(device bf16x8*)(out + base) = bv;
                        }} else {{
                            float vals[8] = {{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w}};
                            for (uint c = 0u; c < 8u; ++c) {{
                                if (gc + c < N) out[base + size_t(c)] = {ep_conv('vals[c]')};
                            }}
                        }}
                    }}"""
                drain_lines.append(f"""                {cond_open}
                    const uint idx = {idx_e};
                    const uint cr = idx / {cs_col_chunks}u;
                    const uint cc = (idx % {cs_col_chunks}u) << 3;
                    const uint gr = m0 + {rm0}u + cr;
                    const uint gc = n0 + cc;
{drain_body}
                }}""")
            passes.append(f"""        threadgroup_barrier(mem_flags::mem_threadgroup);
{sg_stores}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(drain_lines)}""")
        return "\n".join(passes)

    # Uniform 16-byte alignment scalar fallback (16 K-elements per step -> fits ANY bk in {16, 32, 64})
    if bits == 8:
        sc_b_body = """                    const uint g_l = k16 >> 2;
                    const float sc_f = float(scales[size_t(br) * size_t(K64) + size_t(g_l)]);
                    const float bi_f = float(biases[size_t(br) * size_t(K64) + size_t(g_l)]);
                    const size_t wb = size_t(br) * size_t(K64 * 16u) + size_t((k16 * 2u + bk_h) * 2u);
                    const uint w0 = weight[wb], w1 = weight[wb + 1ul];
                    const uchar4 q0 = uchar4(w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, (w0 >> 24) & 255u);
                    const uchar4 q1 = uchar4(w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, (w1 >> 24) & 255u);
                    threadgroup half4* bdst = (threadgroup half4*)(Bs_f + bn_l * BS_STRIDE + (bk_h << 3));
                    bdst[0] = half4(fma(float4(q0), sc_f, bi_f));
                    bdst[1] = half4(fma(float4(q1), sc_f, bi_f));"""
    else:
        sc_b_body = """                    const uint g_l = k16 >> 2;
                    const float sc_f = float(scales[size_t(br) * size_t(K64) + size_t(g_l)]);
                    const float bi_f = float(biases[size_t(br) * size_t(K64) + size_t(g_l)]);
                    const uint wq = weight[size_t(br) * size_t(K64 * 8u) + size_t(k16 * 2u + bk_h)];
                    const uchar4 n0 = uchar4(wq & 15u, (wq >> 4) & 15u, (wq >> 8) & 15u, (wq >> 12) & 15u);
                    const uchar4 n1 = uchar4((wq >> 16) & 15u, (wq >> 20) & 15u, (wq >> 24) & 15u, (wq >> 28) & 15u);
                    threadgroup half4* bdst = (threadgroup half4*)(Bs_f + bn_l * BS_STRIDE + (bk_h << 3));
                    bdst[0] = half4(fma(float4(n0), sc_f, bi_f));
                    bdst[1] = half4(fma(float4(n1), sc_f, bi_f));"""

    scalar_fallback = f"""
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        const uint K = K64 * 64u;
        const uint k16_steps = K64 * 4u;
        threadgroup half* As_f = (threadgroup half*)sram;
        threadgroup half* Bs_f = As_f + {as_elems}u;
        for (uint k16 = 0u; k16 < k16_steps; ++k16) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < {bm * 2}u) {{
                const uint am_l = tid >> 1, ak_h = tid & 1u, ar = m0 + am_l;
                threadgroup half* ad = As_f + am_l * AS_STRIDE + (ak_h << 3);
                if (ar < M) {{
                    const size_t xb = size_t(ar) * size_t(K) + size_t(k16 * 16u + ak_h * 8u);
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) ad[i] = half(float(x[xb + i]));
                }} else {{
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) ad[i] = half(0.0h);
                }}
            }}
            if (tid < {bn * 2}u) {{
                const uint bn_l = tid >> 1, bk_h = tid & 1u, br = n0 + bn_l;
                if (br < N) {{
{sc_b_body}
                }} else {{
                    threadgroup half* bd = Bs_f + bn_l * BS_STRIDE + (bk_h << 3);
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) bd[i] = half(0.0h);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                simdgroup_half8x8 a_frag[{tm}];
                #pragma unroll
                for (int i = 0; i < {tm}; ++i)
                    simdgroup_load(a_frag[i], As_f + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                #pragma unroll
                for (int j = 0; j < {tn}; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, Bs_f + (sg_col0 + j * 8) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int i = 0; i < {tm}; ++i)
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                }}
            }}
        }}
{_emit_cs_store(True)}
        return;
    }}"""

    if double_buf:
        # BM=64, BN=64, BK=16 double-buffered (8.00 KiB EXACTLY with pad=0 -> 4 TGs/core!)
        if bits == 4:
            w_ptr_decl = "    const device uchar4* wp = (const device uchar4*)weight;\n    const uint K_w = K64 * 8u;"
            w_t, w_zero = "uchar4", "uchar4(0)"
            def _db_store_b(bs_p: str) -> str:
                return f"""            {{
                threadgroup half4* bdst = (threadgroup half4*)({bs_p} + bn_l * BS_STRIDE + (bk_h << 3));
                const half4 dl = fma(half4(wq_r & uchar4(15)), sc_r, bi_r);
                const half4 dh = fma(half4(wq_r >> uchar4(4)), sc_r, bi_r);
                bdst[0] = half4(dl.x, dh.x, dl.y, dh.y);
                bdst[1] = half4(dl.z, dh.z, dl.w, dh.w);
            }}"""
        else:
            w_ptr_decl = "    const device u8x8* wp = (const device u8x8*)weight;\n    const uint K_w = K64 * 8u;"
            w_t, w_zero = "u8x8", "{uchar4(0), uchar4(0)}"
            def _db_store_b(bs_p: str) -> str:
                return f"""            {{
                threadgroup half4* bdst = (threadgroup half4*)({bs_p} + bn_l * BS_STRIDE + (bk_h << 3));
                bdst[0] = fma(half4(wq_r.q0), sc_r, bi_r);
                bdst[1] = fma(half4(wq_r.q1), sc_r, bi_r);
            }}"""

        def _db_mma(as_p: str, bs_p: str) -> str:
            return f"""            #pragma unroll
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                simdgroup_half8x8 a_frag[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    simdgroup_load(a_frag[i], {as_p} + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, {bs_p} + (sg_col0 + j * 8) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                }}
            }}"""

        def _emit_main_loop(safe: bool) -> str:
            return f"""        const uint am_l = tid >> 1, ak_h = tid & 1u, a_row = m0 + am_l;
        const uint bn_l = tid >> 1, bk_h = tid & 1u, b_row = n0 + bn_l;
        const uint K_steps = K64 * 4u;
        half sc_r = 0, bi_r = 0;
        {{
            bf16x8 xv_r;
            if ({'a_row < M' if safe else 'true'}) {{
                xv_r = x8[size_t(a_row) * size_t(K8) + size_t(ak_h)];
            }} else {{
                xv_r.lo = metal::vec<bfloat, 4>(0); xv_r.hi = metal::vec<bfloat, 4>(0);
            }}
            {w_t} wq_r = {w_zero};
            if ({'b_row < N' if safe else 'true'}) {{
                wq_r = wp[size_t(b_row) * size_t(K_w) + size_t(bk_h)];
                sc_r = half(scales[size_t(b_row) * size_t(K64)]);
                bi_r = half(biases[size_t(b_row) * size_t(K64)]);
            }}
            {{
                threadgroup half4* adst = (threadgroup half4*)(sram_h + am_l * AS_STRIDE + (ak_h << 3));
                adst[0] = half4(float4(xv_r.lo));
                adst[1] = half4(float4(xv_r.hi));
            }}
{_db_store_b(f'(sram_h + {as_elems}u)')}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_step = 0u; k_step < K_steps - 1u; ++k_step) {{
            const uint cur = k_step & 1u;
            const uint nxt = cur ^ 1u;
            threadgroup half* As_c = sram_h + cur * {stage_elems}u;
            threadgroup half* Bs_c = As_c + {as_elems}u;
            threadgroup half* As_n = sram_h + nxt * {stage_elems}u;
            threadgroup half* Bs_n = As_n + {as_elems}u;
            const uint ns = k_step + 1u;
            bf16x8 xv_r;
            if ({'a_row < M' if safe else 'true'}) {{
                xv_r = x8[size_t(a_row) * size_t(K8) + size_t(ns * 2u + ak_h)];
            }} else {{
                xv_r.lo = metal::vec<bfloat, 4>(0); xv_r.hi = metal::vec<bfloat, 4>(0);
            }}
            {w_t} wq_r = {w_zero};
            if ({'b_row < N' if safe else 'true'}) {{
                wq_r = wp[size_t(b_row) * size_t(K_w) + size_t(ns * 2u + bk_h)];
                if ((ns & 3u) == 0u) {{
                    const uint g_l = ns >> 2;
                    sc_r = half(scales[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                    bi_r = half(biases[size_t(b_row) * size_t(K64) + size_t(g_l)]);
                }}
            }}
{_db_mma('As_c', 'Bs_c')}
            {{
                threadgroup half4* adst = (threadgroup half4*)(As_n + am_l * AS_STRIDE + (ak_h << 3));
                adst[0] = half4(float4(xv_r.lo));
                adst[1] = half4(float4(xv_r.hi));
            }}
{_db_store_b('Bs_n')}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {{
            const uint last = (K_steps - 1u) & 1u;
            threadgroup half* As_l = sram_h + last * {stage_elems}u;
            threadgroup half* Bs_l = As_l + {as_elems}u;
{_db_mma('As_l', 'Bs_l')}
        }}"""
    else:
        # Single-buffered BK in {32, 64} with g64-hoisted sc/bi + vectorized Q4 unpack
        a_chunks = bm * (bk // 8)
        a_iters = a_chunks // tg_threads
        ak_chunks = bk // 8
        if bits == 4:
            if (bn * (bk // 32)) % tg_threads == 0 and (bn * (bk // 32)) >= tg_threads:
                b_wts = 32
                w_ptr_decl = "    const device u8x16* wp = (const device u8x16*)weight;\n    const uint K_w = K64 * 2u;"
                w_t = "u8x16"
            elif (bn * (bk // 16)) % tg_threads == 0 and (bn * (bk // 16)) >= tg_threads:
                b_wts = 16
                w_ptr_decl = "    const device u8x8* wp = (const device u8x8*)weight;\n    const uint K_w = K64 * 4u;"
                w_t = "u8x8"
            else:
                b_wts = 8
                w_ptr_decl = "    const device uchar4* wp = (const device uchar4*)weight;\n    const uint K_w = K64 * 8u;"
                w_t = "uchar4"
        else:
            if (bn * (bk // 16)) % tg_threads == 0 and (bn * (bk // 16)) >= tg_threads:
                b_wts = 16
                w_ptr_decl = "    const device u8x16* wp = (const device u8x16*)weight;\n    const uint K_w = K64 * 4u;"
                w_t = "u8x16"
            else:
                b_wts = 8
                w_ptr_decl = "    const device u8x8* wp = (const device u8x8*)weight;\n    const uint K_w = K64 * 8u;"
                w_t = "u8x8"
        b_iters = (bn * (bk // b_wts)) // tg_threads
        bk_chunks = bk // b_wts

        def _q4_deq(var: str, sc_v: str, bi_v: str) -> str:
            def _u4(qe: str, i0: int, i1: int) -> str:
                return f"""
                        {{
                            const half4 dl = fma(half4({qe} & uchar4(15)), {sc_v}, {bi_v});
                            const half4 dh = fma(half4({qe} >> uchar4(4)), {sc_v}, {bi_v});
                            bdst[{i0}] = half4(dl.x, dh.x, dl.y, dh.y);
                            bdst[{i1}] = half4(dl.z, dh.z, dl.w, dh.w);
                        }}"""
            if b_wts == 8:
                return _u4(var, 0, 1)
            if b_wts == 16:
                return _u4(f"{var}.q0", 0, 1) + _u4(f"{var}.q1", 2, 3)
            return _u4(f"{var}.q0", 0, 1) + _u4(f"{var}.q1", 2, 3) + _u4(f"{var}.q2", 4, 5) + _u4(f"{var}.q3", 6, 7)

        def _q8_deq(var: str, sc_v: str, bi_v: str) -> str:
            return "\n".join(
                f"                        bdst[{qi}] = fma(half4({var}.q{qi}), {sc_v}, {bi_v});"
                for qi in range(b_wts // 4)
            )

        def _load_a(safe: bool, k8_e: str) -> str:
            lines = []
            for it in range(a_iters):
                idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
                lines.append(f"""                {{
                    const uint idx = {idx_e};
                    const uint am = idx / {ak_chunks}u, ak = idx % {ak_chunks}u;
                    threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak << 3));
                    if ({'m0 + am < M' if safe else 'true'}) {{
                        const bf16x8 xv = x8[size_t(m0 + am) * size_t(K8) + size_t({k8_e} + ak)];
                        adst[0] = half4(float4(xv.lo));
                        adst[1] = half4(float4(xv.hi));
                    }} else {{
                        adst[0] = half4(0.0h);
                        adst[1] = half4(0.0h);
                    }}
                }}""")
            return "\n".join(lines)

        def _meta_pre(safe: bool) -> str:
            lines = []
            for it in range(b_iters):
                idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
                lines.append(f"""                half sc_{it} = 0, bi_{it} = 0;
                {{
                    const uint br = n0 + (({idx_e}) / {bk_chunks}u);
                    if ({'br < N' if safe else 'true'}) {{
                        sc_{it} = half(scales[size_t(br) * size_t(K64) + size_t(g)]);
                        bi_{it} = half(biases[size_t(br) * size_t(K64) + size_t(g)]);
                    }}
                }}""")
            return "\n".join(lines)

        def _load_b(safe: bool, sub: int) -> str:
            lines = []
            for it in range(b_iters):
                idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
                deq = _q4_deq("wq", f"sc_{it}", f"bi_{it}") if bits == 4 else _q8_deq("wq", f"sc_{it}", f"bi_{it}")
                zs = "\n".join(f"                        bdst[{zi * 2}] = half4(0.0h); bdst[{zi * 2 + 1}] = half4(0.0h);" for zi in range(b_wts // 8))
                kw = f"g * {64 // b_wts}u + {sub * bk_chunks}u + bk_l"
                lines.append(f"""                {{
                    const uint idx = {idx_e};
                    const uint bn_l = idx / {bk_chunks}u, bk_l = idx % {bk_chunks}u;
                    const uint br = n0 + bn_l;
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bn_l * BS_STRIDE + bk_l * {b_wts}u);
                    if ({'br < N' if safe else 'true'}) {{
                        const {w_t} wq = wp[size_t(br) * size_t(K_w) + size_t({kw})];
{deq}
                    }} else {{
{zs}
                    }}
                }}""")
            return "\n".join(lines)

        mma_body = f"""                #pragma unroll
                for (uint kk = 0u; kk < {bk}u; kk += 8u) {{
                    simdgroup_half8x8 a_frag[{tm}];
                    #pragma unroll
                    for (int i = 0; i < {tm}; ++i)
                        simdgroup_load(a_frag[i], As + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                    #pragma unroll
                    for (int j = 0; j < {tn}; ++j) {{
                        simdgroup_half8x8 b_frag;
                        simdgroup_load(b_frag, Bs + (sg_col0 + j * 8) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                        #pragma unroll
                        for (int i = 0; i < {tm}; ++i)
                            simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                    }}
                }}"""

        def _emit_main_loop(safe: bool) -> str:
            if bk == 64:
                return f"""        for (uint g = 0u; g < K64; ++g) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_meta_pre(safe)}
{_load_a(safe, 'g * 8u')}
{_load_b(safe, 0)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
        }}"""
            return f"""        for (uint g = 0u; g < K64; ++g) {{
{_meta_pre(safe)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_load_a(safe, 'g * 8u')}
{_load_b(safe, 0)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_load_a(safe, 'g * 8u + 4u')}
{_load_b(safe, 1)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
        }}"""

    return f"""
    constexpr uint BM = {bm}u;
    constexpr uint BN = {bn}u;
    constexpr uint AS_STRIDE = {as_stride}u;
    constexpr uint BS_STRIDE = {bs_stride}u;
    constexpr uint CS_STRIDE = {cs_stride}u;

    const uint M = x_shape[0];
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
{sc_decl}
    const uint tiles_m = (M + BM - 1u) / BM;
    const uint tiles_n = (N + BN - 1u) / BN;
    const uint3 tg_pos = threadgroup_position_in_grid;
    const uint tile_m = (tg_pos.y << SW_LOG) + (tg_pos.x & ((1u << SW_LOG) - 1u));
    const uint tile_n = tg_pos.x >> SW_LOG;
    if (tile_m >= tiles_m || tile_n >= tiles_n) return;
    const uint m0 = tile_m * BM;
    const uint n0 = tile_n * BN;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_row0 = (sg / {wn}u) * {tm * 8}u;
    const uint sg_col0 = (sg % {wn}u) * {tn * 8}u;

    threadgroup uint4 sram[{sram_u4}];
    threadgroup half* sram_h = (threadgroup half*)sram;
    threadgroup half* As = sram_h;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram;

    simdgroup_float8x8 acc[{tm}][{tn}];
    #pragma unroll
    for (int i = 0; i < {tm}; ++i)
        #pragma unroll
        for (int j = 0; j < {tn}; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{scalar_fallback}

    const device bf16x8* x8 = (const device bf16x8*)x;
{w_ptr_decl}

    const bool fast_tile = (m0 + BM <= M) && (n0 + BN <= N) && ((N & 7u) == 0u) && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul);
    if (fast_tile) {{
{_emit_main_loop(False)}
{_emit_cs_store(False)}
    }} else {{
{_emit_main_loop(True)}
{_emit_cs_store(True)}
    }}
"""


_W14_PREFILL_MMA_SPECS: dict[str, tuple[int, int, int, int, int, str, bool, bool]] = {
    # variant: (BM, BN, BK, tg_threads, pad, mode, direct_store, m_major)
    # Fixed W14-P1 tiles (Apple7 G13 safe: streamed 1 b_frag, uint4 sram, threadgroup_barrier, g64 hoist!):
    "m16n64_k32_cs": (16, 64, 32, 128, 0, "std", False, False),   #  5.0 KiB (6 TG/core!), T=17..127 champion
    "m32n128_k32_cs": (32, 128, 32, 128, 0, "std", False, False), # 10.0 KiB (3 TG/core!), BN=128
    "m32n128_k32_pf": (32, 128, 32, 128, 0, "pf", False, False),  # 10.0 KiB (3 TG/core!) + W-prefetch
    "m64n128_k32_cs": (64, 128, 32, 256, 0, "std", False, False), # 12.0 KiB (2 TG/core = 16 SG/core), 85.3 FLOP/B
    "m128n64_k32_cs": (128, 64, 32, 256, 0, "std", False, False), # 12.0 KiB (2 TG/core = 16 SG/core), 2x B reuse
    "m64n64_k64_cs": (64, 64, 64, 128, 0, "std", False, False),   # 16.0 KiB (2 TG/core), BK=64==gs, 1-pass Cs
    # New W15-P1 Apple7 G13 T=512..4096 contenders (0 B weight dequant scratch!):
    "m64n64_k32_p8": (64, 64, 32, 128, 8, "std", True, True),     # 10.0 KiB (3 TG/core), pad=8, direct bfloat2, M-major
    "m64n64_k32_p8_pf": (64, 64, 32, 128, 8, "pf", True, True),   # 10.0 KiB (3 TG/core), pad=8 + W-prefetch + direct
    "m64n64_k32_p0_pf": (64, 64, 32, 128, 0, "pf", True, True),   #  8.0 KiB (4 TG/core = 16 SG/core!) + W-prefetch
    "m64n64_k32_db": (64, 64, 32, 128, 0, "db", False, False),    # 16.0 KiB (2 TG/core), true double-buf (1 bar/step!)
    # New W16-P1 Apple7 G13 T>=512 contender: BN=128 (128-bit uint4 Q4!) + direct bfloat2 store + M-major L2 swizzle!
    "m32n128_k32_ds": (32, 128, 32, 128, 0, "pf", True, True),    # 10.0 KiB (3 TG/core), 128-bit Q4, 0 Cs barriers!
}


def _make_w14_prefill_mma_source(*, variant: str, bits: int, apply_crelu2: bool) -> str:
    """Build Wave 14/15 (`W14-P1` / `W15-P1`) Apple7-safe non-NAX Q4/Q8(gs=64) Prefill MMA.

    - Streams a SINGLE `simdgroup_half8x8 b_frag` inside `for (j)` (exact W12-P1 & MoE 5.61 TF/s
      pattern -> ZERO Apple7 104-reg `simdgroup_matrix` spill across all `tm=4, tn=4` tiles!).
    - 16-byte-aligned `threadgroup uint4 sram[...]` + `threadgroup_barrier(mem_flags::mem_threadgroup)`
      (never `simdgroup_barrier`!) with either direct `bfloat2` register-to-DRAM epilogue (`W15`
      `m64n64_k32_p8*`/`p0_pf`, 0 `Cs` round-trip!) or 128-bit coalesced `bf16x8` `Cs` drain.
    - `g64`-hoisted `scales`/`biases` (2x fewer metadata loads), zero-shuffle even/odd K-permuted
      Q4 dequant, fast `if (z <= 0.0f && sc > 0.0f)` `crelu2`, uniform Apple7 16B alignment guard!
    """
    assert bits in (4, 8) and variant in _W14_PREFILL_MMA_SPECS
    bm, bn, bk, tg, pad, mode, direct_store, m_major = _W14_PREFILL_MMA_SPECS[variant]
    stride = bk + pad
    if (bm, bn) == (16, 64):
        sg_m_cnt, sg_n_cnt, tm, tn, cs_rows = 1, 4, 2, 2, 16
    elif (bm, bn) == (32, 128):
        sg_m_cnt, sg_n_cnt, tm, tn, cs_rows = 1, 4, 4, 4, 16
    elif (bm, bn) == (64, 128):
        sg_m_cnt, sg_n_cnt, tm, tn, cs_rows = 2, 4, 4, 4, 16
    elif (bm, bn) == (128, 64):
        sg_m_cnt, sg_n_cnt, tm, tn, cs_rows = 4, 2, 4, 4, 32
    else:
        sg_m_cnt, sg_n_cnt, tm, tn = 2, 2, 4, 4
        cs_rows = 64 if (bk == 64 or mode == "db") else 32

    sg_rows, sg_cols = tm * 8, tn * 8
    a_elems = bm * stride
    b_elems = bn * stride
    stage_elems = a_elems + b_elems
    ab_bytes = stage_elems * (4 if mode == "db" else 2)
    cs_bytes = 0 if direct_store else (cs_rows * bn * 4)
    sram_u4 = (max(ab_bytes, cs_bytes) + 15) // 16

    crelu_decl = "    const float clamp_sc = clamp_scale[0];\n" if apply_crelu2 else ""
    if apply_crelu2:
        ep4 = "metal::vec<bfloat, 4>(apply_crelu2_bf16(v.x, clamp_sc), apply_crelu2_bf16(v.y, clamp_sc), apply_crelu2_bf16(v.z, clamp_sc), apply_crelu2_bf16(v.w, clamp_sc))"
        ep1 = "apply_crelu2_bf16(val, clamp_sc)"
        vx = "apply_crelu2_bf16(v.x, clamp_sc)"
        vy = "apply_crelu2_bf16(v.y, clamp_sc)"
    else:
        ep4 = "metal::vec<bfloat, 4>(v)"
        ep1 = "bfloat(val)"
        vx = "bfloat(v.x)"
        vy = "bfloat(v.y)"

    # Zero-shuffle even/odd K-permuted Q4 layout (G13-verified max=0.0020 on m16n64_k32_cs!).
    a_cvt = (
        """const half4 v0 = half4(a_reg.lo), v1 = half4(a_reg.hi);
                adst[0] = half4(v0.xz, v1.xz); adst[1] = half4(v0.yw, v1.yw);"""
        if bits == 4
        else """adst[0] = half4(a_reg.lo); adst[1] = half4(a_reg.hi);"""
    )

    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        for (uint idx = tid; idx < BM * BN; idx += {tg}u) {{
            const uint gm = m0 + idx / BN, gn = n0 + idx % BN;
            if (gm < M && gn < N) {{
                float s = 0.0f;
                for (uint g = 0u; g < K64; ++g) {{
                    const float sc_f = float(scales[size_t(gn) * size_t(K64) + size_t(g)]);
                    const float bi_f = float(biases[size_t(gn) * size_t(K64) + size_t(g)]);
                    {'for (uint wi = 0u; wi < 8u; ++wi) { const uint w = weight[size_t(gn) * size_t(K64 * 8u) + size_t(g * 8u + wi)]; for (uint j = 0u; j < 8u; ++j) s = fma(float(x[size_t(gm) * size_t(K) + size_t(g * 64u + wi * 8u + j)]), fma(float((w >> (j * 4u)) & 15u), sc_f, bi_f), s); }' if bits == 4 else 'for (uint wi = 0u; wi < 16u; ++wi) { const uint w = weight[size_t(gn) * size_t(K64 * 16u) + size_t(g * 16u + wi)]; for (uint j = 0u; j < 4u; ++j) s = fma(float(x[size_t(gm) * size_t(K) + size_t(g * 64u + wi * 4u + j)]), fma(float((w >> (j * 8u)) & 255u), sc_f, bi_f), s); }'}
                }}
                const float val = s;
                out[size_t(gm) * size_t(N) + size_t(gn)] = {ep1};
            }}
        }}
        return;
    }}"""

    # Streaming single `b_frag` MMA body (exact W12-P1 & MoE 5.61 TF/s pattern -> 0 Apple7 SG spill!).
    def _mma_body(as_p: str, bs_p: str) -> str:
        return f"""        #pragma unroll
        for (uint kk = 0u; kk < {bk}u; kk += 8u) {{
            simdgroup_half8x8 a_frag[{tm}];
            #pragma unroll
            for (int i = 0; i < {tm}; ++i)
                simdgroup_load(a_frag[i], {as_p} + (sg_row0 + uint(i * 8)) * STRIDE + kk, STRIDE);
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                simdgroup_half8x8 b_frag;
                simdgroup_load(b_frag, {bs_p} + (sg_col0 + uint(j * 8)) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < {tm}; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
            }}
        }}"""

    # Epilogue: direct `bfloat2` register-to-DRAM (0 Cs round-trip!) OR `threadgroup_barrier` Cs drain.
    if direct_store:
        def _emit_store(fast: bool) -> str:
            if fast:
                return f"""        const short2 fc = sg_frag_coord(ushort(thread_index_in_simdgroup));
        const uint fm = uint(fc.y), fn = uint(fc.x);
        #pragma unroll
        for (int i = 0; i < {tm}; ++i) {{
            const size_t r = size_t(m0 + sg_row0 + uint(i * 8) + fm);
            #pragma unroll
            for (int j = 0; j < {tn}; ++j) {{
                const size_t c = size_t(n0 + sg_col0 + uint(j * 8) + fn);
                const float2 v = reinterpret_cast<thread const float2&>(acc[i][j].thread_elements());
                *(device metal::vec<bfloat, 2>*)(out + r * size_t(N) + c) = metal::vec<bfloat, 2>({vx}, {vy});
            }}
        }}"""
            return f"""        const short2 fc = sg_frag_coord(ushort(thread_index_in_simdgroup));
        const uint fm = uint(fc.y), fn = uint(fc.x);
        #pragma unroll
        for (int i = 0; i < {tm}; ++i) {{
            const uint r = m0 + sg_row0 + uint(i * 8) + fm;
            if (r < M) {{
                #pragma unroll
                for (int j = 0; j < {tn}; ++j) {{
                    const uint c = n0 + sg_col0 + uint(j * 8) + fn;
                    const float2 v = reinterpret_cast<thread const float2&>(acc[i][j].thread_elements());
                    const size_t base = size_t(r) * size_t(N) + size_t(c);
                    if (c < N) out[base] = {vx};
                    if (c + 1u < N) out[base + 1ul] = {vy};
                }}
            }}
        }}"""
    else:
        n_cs_passes = bm // cs_rows
        cs_vec_chunks = (cs_rows * bn) // 8
        cs_col_chunks = bn // 8
        cs_iters = max(1, cs_vec_chunks // tg)

        def _emit_store(fast: bool) -> str:
            passes = []
            for p in range(n_cs_passes):
                rm0 = p * cs_rows
                sg_stores = []
                for r8 in range(0, cs_rows, 8):
                    abs_r = rm0 + r8
                    owner_sgm = abs_r // sg_rows
                    owner_i = (abs_r % sg_rows) // 8
                    cond_sg = f"if (sg_m == {owner_sgm}u) {{" if sg_m_cnt > 1 else "{"
                    sg_stores.append(f"""        {cond_sg}
            #pragma unroll
            for (int j = 0; j < {tn}; ++j)
                simdgroup_store(acc[{owner_i}][j], Cs + {r8}u * BN + (sg_col0 + uint(j * 8)), BN);
        }}""")
                drains = []
                for it in range(cs_iters):
                    idx_e = f"(tid + {it * tg}u)" if it > 0 else "tid"
                    if fast:
                        drains.append(f"""        {{
            const uint idx = {idx_e};
            const uint cr = idx / {cs_col_chunks}u, c8 = idx % {cs_col_chunks}u;
            const threadgroup float4* s4 = (const threadgroup float4*)(Cs + cr * BN + (c8 << 3));
            bf16x8 o8;
            {{ const float4 v = s4[0]; o8.lo = {ep4}; }}
            {{ const float4 v = s4[1]; o8.hi = {ep4}; }}
            out8[size_t(m0 + {rm0}u + cr) * size_t(N8) + size_t((n0 >> 3) + c8)] = o8;
        }}""")
                    else:
                        drains.append(f"""        {{
            const uint idx = {idx_e};
            const uint cr = idx / {cs_col_chunks}u, cc = (idx % {cs_col_chunks}u) << 3;
            const uint gm = m0 + {rm0}u + cr, gc = n0 + cc;
            if (gm < M) {{
                const threadgroup float4* s4 = (const threadgroup float4*)(Cs + cr * BN + cc);
                const float4 v0 = s4[0], v1 = s4[1];
                const float vals[8] = {{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w}};
                const size_t ob = size_t(gm) * size_t(N) + size_t(gc);
                for (uint c = 0u; c < 8u; ++c) {{
                    if (gc + c < N) {{
                        const float val = vals[c];
                        out[ob + size_t(c)] = {ep1};
                    }}
                }}
            }}
        }}""")
                passes.append(f"""        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(sg_stores)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(drains)}""")
            head = "        device bf16x8* out8 = (device bf16x8*)out;\n        const uint N8 = N >> 3;\n" if fast else ""
            return head + "\n".join(passes)

    # A-tile cooperative loader
    cols8_a = bk // 8
    c_sh_a = 2 if cols8_a == 4 else 3
    c_mk_a = cols8_a - 1
    a_vecs = bm * cols8_a

    def _load_a(as_p: str, k8_e: str, edge: bool) -> str:
        if a_vecs < tg:
            body = (
                f"const bf16x8 a_reg = x8[size_t(m0 + r) * size_t(K8) + size_t({k8_e} + c)];\n                {a_cvt}"
                if not edge
                else f"if (m0 + r < M) {{ const bf16x8 a_reg = x8[size_t(m0 + r) * size_t(K8) + size_t({k8_e} + c)]; {a_cvt} }} else {{ adst[0] = half4(0.0h); adst[1] = half4(0.0h); }}"
            )
            return f"""            if (tid < {a_vecs}u) {{
                const uint r = tid >> {c_sh_a}, c = tid & {c_mk_a}u;
                threadgroup half4* adst = (threadgroup half4*)({as_p} + r * STRIDE + (c << 3));
                {body}
            }}"""
        n_it = a_vecs // tg
        r_st = tg // cols8_a
        ls = []
        for it in range(n_it):
            r_e = f"(tid >> {c_sh_a}) + {it * r_st}u" if it else f"(tid >> {c_sh_a})"
            body = (
                f"const bf16x8 a_reg = x8[size_t(m0 + r) * size_t(K8) + size_t({k8_e} + c)];\n                {a_cvt}"
                if not edge
                else f"if (m0 + r < M) {{ const bf16x8 a_reg = x8[size_t(m0 + r) * size_t(K8) + size_t({k8_e} + c)]; {a_cvt} }} else {{ adst[0] = half4(0.0h); adst[1] = half4(0.0h); }}"
            )
            ls.append(f"""            {{
                const uint r = {r_e}, c = tid & {c_mk_a}u;
                threadgroup half4* adst = (threadgroup half4*)({as_p} + r * STRIDE + (c << 3));
                {body}
            }}""")
        return "\n".join(ls)

    # B-tile configuration: w_per_t in {16, 32}
    if (bn, bk) in ((128, 32), (64, 64)) and tg == 128:
        w_per_t, n_b_t = 32, 128
        if bn == 128:
            nr_e, cc_e, coff_e = "tid", "0u", "0u"
        else:
            nr_e, cc_e, coff_e = "(tid >> 1)", "(tid & 1u)", "(c_ch * 32u)"
    else:
        w_per_t, n_b_t = 16, bn * 2
        nr_e, cc_e, coff_e = "(tid >> 1)", "(tid & 1u)", "(c_ch * 16u)"

    if bits == 4:
        if w_per_t == 32:
            w_ptr = "    const device uint4* wv = (const device uint4*)weight;"
            kw_d = "    const uint K_W = K64 * 2u;"
            w_t, w_zero = "uint4", "uint4(0u)"
            def _unpack_b(wv_n: str, sc_n: str, bi_n: str) -> str:
                return f"""                {{ const uchar4 q=as_type<uchar4>({wv_n}.x); bdst[0]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[1]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}
                {{ const uchar4 q=as_type<uchar4>({wv_n}.y); bdst[2]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[3]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}
                {{ const uchar4 q=as_type<uchar4>({wv_n}.z); bdst[4]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[5]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}
                {{ const uchar4 q=as_type<uchar4>({wv_n}.w); bdst[6]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[7]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}"""
            z_b = "bdst[0]=bdst[1]=bdst[2]=bdst[3]=bdst[4]=bdst[5]=bdst[6]=bdst[7]=half4(0.0h);"
        else:
            w_ptr = "    const device uint2* wv = (const device uint2*)weight;"
            kw_d = "    const uint K_W = K64 * 4u;"
            w_t, w_zero = "uint2", "uint2(0u)"
            def _unpack_b(wv_n: str, sc_n: str, bi_n: str) -> str:
                return f"""                {{ const uchar4 q=as_type<uchar4>({wv_n}.x); bdst[0]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[1]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}
                {{ const uchar4 q=as_type<uchar4>({wv_n}.y); bdst[2]=fma(half4(q&uchar4(15)),{sc_n},{bi_n}); bdst[3]=fma(half4(q>>uchar4(4)),{sc_n},{bi_n}); }}"""
            z_b = "bdst[0]=bdst[1]=bdst[2]=bdst[3]=half4(0.0h);"
    else:
        w_ptr = "    const device u8x16* wv = (const device u8x16*)weight;"
        kw_d = "    const uint K_W = K64 * 4u;"
        w_t, w_zero = "u8x16", "{uchar4(0),uchar4(0),uchar4(0),uchar4(0)}"
        if w_per_t == 32:
            def _unpack_b(wv_n: str, sc_n: str, bi_n: str) -> str:
                return f"""                bdst[0]=fma(half4({wv_n}_a.q0),{sc_n},{bi_n}); bdst[1]=fma(half4({wv_n}_a.q1),{sc_n},{bi_n}); bdst[2]=fma(half4({wv_n}_a.q2),{sc_n},{bi_n}); bdst[3]=fma(half4({wv_n}_a.q3),{sc_n},{bi_n});
                bdst[4]=fma(half4({wv_n}_b.q0),{sc_n},{bi_n}); bdst[5]=fma(half4({wv_n}_b.q1),{sc_n},{bi_n}); bdst[6]=fma(half4({wv_n}_b.q2),{sc_n},{bi_n}); bdst[7]=fma(half4({wv_n}_b.q3),{sc_n},{bi_n});"""
            z_b = "bdst[0]=bdst[1]=bdst[2]=bdst[3]=bdst[4]=bdst[5]=bdst[6]=bdst[7]=half4(0.0h);"
        else:
            def _unpack_b(wv_n: str, sc_n: str, bi_n: str) -> str:
                return f"""                bdst[0]=fma(half4({wv_n}.q0),{sc_n},{bi_n}); bdst[1]=fma(half4({wv_n}.q1),{sc_n},{bi_n}); bdst[2]=fma(half4({wv_n}.q2),{sc_n},{bi_n}); bdst[3]=fma(half4({wv_n}.q3),{sc_n},{bi_n});"""
            z_b = "bdst[0]=bdst[1]=bdst[2]=bdst[3]=half4(0.0h);"

    def _w_decl(name: str) -> str:
        if bits == 8 and w_per_t == 32:
            return f"        u8x16 {name}_a = {w_zero}, {name}_b = {w_zero};"
        return f"        {w_t} {name} = {w_zero};"

    def _w_assign(dst_n: str, src_n: str) -> str:
        if bits == 8 and w_per_t == 32:
            return f"            {dst_n}_a = {src_n}_a; {dst_n}_b = {src_n}_b;"
        return f"            {dst_n} = {src_n};"

    def _w_load_step(name: str, step_e: str) -> str:
        if bits == 4 and w_per_t == 32:
            return f"{name} = wv[w_base + size_t({step_e})];"
        if bits == 4 and w_per_t == 16:
            return f"{name} = wv[w_base + size_t(({step_e}) * 2u + c_ch)];"
        if bits == 8 and w_per_t == 32:
            return f"{{ const size_t _wo = w_base + size_t(({step_e}) * 2u); {name}_a = wv[_wo]; {name}_b = wv[_wo + 1u]; }}"
        return f"{name} = wv[w_base + size_t(({step_e}) * 2u + c_ch)];"

    if mode == "db":
        # True double-buffered BM=64, BN=64, BK=32 (16.00 KiB = 2 TG/core, 1 barrier/step, g64-hoisted sc/bi!)
        assert bm == 64 and bn == 64 and bk == 32 and tg == 128 and w_per_t == 16
        def _db_loop(edge: bool) -> str:
            a_ok0 = "(m0 + r0 < M)" if edge else "true"
            a_ok1 = "(m0 + r1 < M)" if edge else "true"
            b_ok = "(gn < N)" if edge else "true"
            a_st = (
                """{ const half4 v0 = half4(xv0.lo), v1 = half4(xv0.hi); adst0[0] = half4(v0.xz, v1.xz); adst0[1] = half4(v0.yw, v1.yw); }
            { const half4 v0 = half4(xv1.lo), v1 = half4(xv1.hi); adst1[0] = half4(v0.xz, v1.xz); adst1[1] = half4(v0.yw, v1.yw); }"""
                if bits == 4
                else """adst0[0] = half4(xv0.lo); adst0[1] = half4(xv0.hi);
            adst1[0] = half4(xv1.lo); adst1[1] = half4(xv1.hi);"""
            )
            return f"""        const uint r0 = tid >> 2, r1 = r0 + 32u, ca = tid & 3u;
        const size_t ab0 = size_t(m0 + r0) * size_t(K8), ab1 = size_t(m0 + r1) * size_t(K8);
        const uint nr = tid >> 1, c_ch = tid & 1u, gn = n0 + nr;
        const size_t w_base = size_t(gn) * size_t(K_W), s_base = size_t(gn) * size_t(K64);
        const bool ok_a0 = {a_ok0}, ok_a1 = {a_ok1}, ok_b = {b_ok};
        const uint K_steps = K64 * 2u;
        half sc_r = ok_b ? half(scales[s_base]) : half(0.0h);
        half bi_r = ok_b ? half(biases[s_base]) : half(0.0h);
        {{
            bf16x8 xv0, xv1;
            if (ok_a0) xv0 = x8[ab0 + size_t(ca)]; else {{ xv0.lo = metal::vec<bfloat, 4>(0); xv0.hi = metal::vec<bfloat, 4>(0); }}
            if (ok_a1) xv1 = x8[ab1 + size_t(ca)]; else {{ xv1.lo = metal::vec<bfloat, 4>(0); xv1.hi = metal::vec<bfloat, 4>(0); }}
            threadgroup half4* adst0 = (threadgroup half4*)(sram_h + r0 * STRIDE + (ca << 3));
            threadgroup half4* adst1 = (threadgroup half4*)(sram_h + r1 * STRIDE + (ca << 3));
            {a_st}
            threadgroup half4* bdst = (threadgroup half4*)(sram_h + {a_elems}u + nr * STRIDE + (c_ch << 4));
            if (ok_b) {{
                {w_t} w_reg;
                {_w_load_step("w_reg", "0u")}
{_unpack_b("w_reg", "sc_r", "bi_r")}
            }} else {{
                {z_b}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < K_steps - 1u; ++step) {{
            const uint cur = step & 1u, nxt = cur ^ 1u, ns = step + 1u;
            threadgroup half* As_c = sram_h + cur * {stage_elems}u;
            threadgroup half* Bs_c = As_c + {a_elems}u;
            threadgroup half* As_n = sram_h + nxt * {stage_elems}u;
            threadgroup half* Bs_n = As_n + {a_elems}u;
            const uint nk8 = (ns << 2) + ca;
            bf16x8 xv0, xv1;
            if (ok_a0) xv0 = x8[ab0 + size_t(nk8)]; else {{ xv0.lo = metal::vec<bfloat, 4>(0); xv0.hi = metal::vec<bfloat, 4>(0); }}
            if (ok_a1) xv1 = x8[ab1 + size_t(nk8)]; else {{ xv1.lo = metal::vec<bfloat, 4>(0); xv1.hi = metal::vec<bfloat, 4>(0); }}
            {w_t} w_reg = {w_zero};
            if (ok_b) {{
                {_w_load_step("w_reg", "ns")}
                if ((ns & 1u) == 0u) {{
                    const uint ng = ns >> 1;
                    sc_r = half(scales[s_base + size_t(ng)]);
                    bi_r = half(biases[s_base + size_t(ng)]);
                }}
            }}
{_mma_body("As_c", "Bs_c")}
            threadgroup half4* adst0 = (threadgroup half4*)(As_n + r0 * STRIDE + (ca << 3));
            threadgroup half4* adst1 = (threadgroup half4*)(As_n + r1 * STRIDE + (ca << 3));
            {a_st}
            threadgroup half4* bdst = (threadgroup half4*)(Bs_n + nr * STRIDE + (c_ch << 4));
            if (ok_b) {{
{_unpack_b("w_reg", "sc_r", "bi_r")}
            }} else {{
                {z_b}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {{
            const uint last = (K_steps - 1u) & 1u;
            threadgroup half* As_l = sram_h + last * {stage_elems}u;
            threadgroup half* Bs_l = As_l + {a_elems}u;
{_mma_body("As_l", "Bs_l")}
        }}"""
        loop_fast, loop_edge = _db_loop(False), _db_loop(True)

    elif mode == "pf":
        # Lean W-only 2-stage software prefetch (exact MoE 5.61 TF/s pattern + g64-hoisted sc/bi + trailing barrier!)
        assert bk == 32 and n_b_t == tg
        def _pf_loop(edge: bool) -> str:
            b_ok = "(gn < N)" if edge else "true"
            return f"""        const uint nr = {nr_e}, c_ch = {cc_e}, gn = n0 + nr;
        const size_t w_base = size_t(gn) * size_t(K_W), s_base = size_t(gn) * size_t(K64);
        const bool ok_b = {b_ok};
        const uint K_steps = K64 * 2u;
        threadgroup half4* bdst = (threadgroup half4*)(Bs + nr * STRIDE + {coff_e});
{_w_decl("w_c")}
        half sc_c = half(0.0h), bi_c = half(0.0h);
        if (ok_b) {{
            {_w_load_step("w_c", "0u")}
            sc_c = half(scales[s_base]); bi_c = half(biases[s_base]);
        }}
        for (uint step = 0u; step < K_steps; ++step) {{
            const uint k8 = step << 2;
{_load_a("As", "k8", edge)}
            if (ok_b) {{
{_unpack_b("w_c", "sc_c", "bi_c")}
            }} else {{
                {z_b}
            }}
{_w_decl("w_n")}
            half sc_n = sc_c, bi_n = bi_c;
            const uint ns = step + 1u;
            if (ns < K_steps && ok_b) {{
                {_w_load_step("w_n", "ns")}
                if ((ns & 1u) == 0u) {{
                    const uint ng = ns >> 1;
                    sc_n = half(scales[s_base + size_t(ng)]);
                    bi_n = half(biases[s_base + size_t(ng)]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_mma_body("As", "Bs")}
{_w_assign("w_c", "w_n")}
            sc_c = sc_n; bi_c = bi_n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""
        loop_fast, loop_edge = _pf_loop(False), _pf_loop(True)

    else:
        # Clean single-buffered g64-hoisted sc/bi loop (BK=32 does 2 sub-steps per g; BK=64 does 1!)
        b_open = f"            if (tid < {n_b_t}u) {{" if n_b_t < tg else "            {"
        def _std_loop(edge: bool) -> str:
            b_ok = "(gn < N)" if edge else "true"
            if bk == 64:
                w_ld_64 = (
                    "w_reg = wv[w_base + size_t(g * 2u + c_ch)];"
                    if bits == 4
                    else "{ const size_t _wo = w_base + size_t(g * 4u + c_ch * 2u); w_reg_a = wv[_wo]; w_reg_b = wv[_wo + 1u]; }"
                )
                return f"""        const uint nr = {nr_e}, c_ch = {cc_e}, gn = n0 + nr;
        const size_t w_base = size_t(gn) * size_t(K_W), s_base = size_t(gn) * size_t(K64);
        const bool ok_b = {b_ok};
        for (uint g = 0u; g < K64; ++g) {{
            const uint k8 = g << 3;
{_load_a("As", "k8", edge)}
{b_open}
                threadgroup half4* bdst = (threadgroup half4*)(Bs + nr * STRIDE + {coff_e});
                if (ok_b) {{
{_w_decl("w_reg")}
                    {w_ld_64}
                    const half sc_r = half(scales[s_base + size_t(g)]);
                    const half bi_r = half(biases[s_base + size_t(g)]);
{_unpack_b("w_reg", "sc_r", "bi_r")}
                }} else {{
                    {z_b}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_mma_body("As", "Bs")}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""
            def _sub(sub: int) -> str:
                k8_e = f"(g << 3){' + 4u' if sub else ''}"
                step_e = f"(g * 2u{' + 1u' if sub else ''})"
                return f"""{_load_a("As", k8_e, edge)}
{b_open}
                threadgroup half4* bdst = (threadgroup half4*)(Bs + nr * STRIDE + {coff_e});
                if (ok_b) {{
{_w_decl("w_reg")}
                    {_w_load_step("w_reg", step_e)}
{_unpack_b("w_reg", "sc_r", "bi_r")}
                }} else {{
                    {z_b}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_mma_body("As", "Bs")}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
            return f"""        const uint nr = {nr_e}, c_ch = {cc_e}, gn = n0 + nr;
        const size_t w_base = size_t(gn) * size_t(K_W), s_base = size_t(gn) * size_t(K64);
        const bool ok_b = ({b_ok}){f' && (tid < {n_b_t}u)' if n_b_t < tg else ''};
        for (uint g = 0u; g < K64; ++g) {{
            const half sc_r = ok_b ? half(scales[s_base + size_t(g)]) : half(0.0h);
            const half bi_r = ok_b ? half(biases[s_base + size_t(g)]) : half(0.0h);
{_sub(0)}
{_sub(1)}
        }}"""
        loop_fast, loop_edge = _std_loop(False), _std_loop(True)

    tile_map = (
        "    const uint tile_m = sw_x >> SW_LOG;\n    const uint tile_n = (sw_y << SW_LOG) | (sw_x & (sw - 1u));"
        if m_major
        else "    const uint tile_n = sw_x >> SW_LOG;\n    const uint tile_m = (sw_y << SW_LOG) | (sw_x & (sw - 1u));"
    )
    cs_decl = "" if direct_store else "    threadgroup float* Cs = (threadgroup float*)sram;\n"
    fast_cond = (
        "(m0 + BM <= M) && (n0 + BN <= N) && ((N & 1u) == 0u) && ((reinterpret_cast<ulong>(out) & 3ul) == 0ul)"
        if direct_store
        else "(m0 + BM <= M) && (n0 + BN <= N) && ((N & 7u) == 0u) && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)"
    )

    return f"""
    constexpr uint BM = {bm}u, BN = {bn}u, STRIDE = {stride}u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_m = sg / {sg_n_cnt}u, sg_n = sg % {sg_n_cnt}u;
    const uint sg_row0 = sg_m * {sg_rows}u;
    const uint sg_col0 = sg_n * {sg_cols}u;
    const uint M = x_shape[0], K = x_shape[1], N = weight_shape[0], K64 = scales_shape[1], K8 = K >> 3;
{kw_d}
{crelu_decl}
    const uint sw_x = threadgroup_position_in_grid.x, sw_y = threadgroup_position_in_grid.y;
    const uint sw = 1u << SW_LOG;
{tile_map}
    const uint m0 = tile_m * BM, n0 = tile_n * BN;
    if (m0 >= M || n0 >= N) return;
{unaligned}

    threadgroup uint4 sram[{sram_u4}];
    threadgroup half* sram_h = (threadgroup half*)sram;
    threadgroup half* As = sram_h;
    threadgroup half* Bs = As + {a_elems}u;
{cs_decl}
    simdgroup_float8x8 acc[{tm}][{tn}];
    #pragma unroll
    for (int i = 0; i < {tm}; ++i)
        #pragma unroll
        for (int j = 0; j < {tn}; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device bf16x8* x8 = (const device bf16x8*)x;
{w_ptr}
    const bool fast_tile = {fast_cond};
    if (fast_tile) {{
{loop_fast}
{_emit_store(True)}
    }} else {{
{loop_edge}
{_emit_store(False)}
    }}
"""


def _get_q8_prefill_mma_kernel(*, variant: str, bits: int, apply_crelu2: bool) -> Any:
    name = f"m1max_q{bits}_prefill_mma_{variant}{'_crelu2' if apply_crelu2 else ''}"
    k = _Q8_KERNEL_CACHE.get(name)
    if k is not None:
        return k
    inputs = ["x", "weight", "scales", "biases"]
    if apply_crelu2:
        inputs.append("clamp_scale")
    if variant in _W14_PREFILL_MMA_SPECS:
        src = _make_w14_prefill_mma_source(variant=variant, bits=bits, apply_crelu2=apply_crelu2)
    elif variant in _W12_PREFILL_MMA_SPECS:
        src = _make_w12_prefill_mma_source(variant=variant, bits=bits, apply_crelu2=apply_crelu2)
    else:
        src = _make_q8_prefill_mma_source(variant=variant, bits=bits, apply_crelu2=apply_crelu2)
    k = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_Q8_PREFILL_MMA_HEADER,
    )
    _Q8_KERNEL_CACHE[name] = k
    return k


def _is_supported_prefill_mma_q_gs64(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    k_in: int,
    group_size: int,
    bits: int,
) -> bool:
    pack = 32 // bits if bits in (4, 8) else 0
    return (
        bits in (4, 8)
        and group_size == Q8_GROUP_SIZE
        and k_in > 0
        and (k_in % Q8_GROUP_SIZE) == 0
        and weight.ndim == 2
        and weight.dtype == _MX_U32
        and weight.shape[1] == (k_in // pack)
        and scales.shape == (weight.shape[0], k_in // Q8_GROUP_SIZE)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in _VALID_META_DTYPES
    )


def _dispatch_q8_prefill_mma(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    variant: str,
    clamp_scale: float | None = None,
) -> mx.array:
    m_rows = x_2d.shape[0]
    n_out = weight.shape[0]
    if variant == "w14_auto":
        eff_var = "m16n64_k32_cs" if m_rows <= 127 else ("m64n32_k32_cs" if int(bits) == 4 else "k32_hd")
    elif variant == "w15_auto":
        eff_var = "m16n64_k32_cs" if m_rows <= 127 else "m64n64_k32_p8"
    else:
        eff_var = variant
    m_major = False
    if eff_var in _W14_PREFILL_MMA_SPECS:
        bm, bn, _, tg, _, _, _, m_major = _W14_PREFILL_MMA_SPECS[eff_var]
        max_sw = 3 if bn == 128 else 2
    elif eff_var in _W12_PREFILL_MMA_SPECS:
        bm, bn, _, _, _ = _W12_PREFILL_MMA_SPECS[eff_var]
        tg, max_sw = 128, 2
    else:
        bm, bn, tg, max_sw = 64, 64, 128, 2
    tiles_m = (m_rows + bm - 1) // bm
    tiles_n = (n_out + bn - 1) // bn
    if m_major:
        sw_log = 2 if tiles_n >= 4 else (1 if tiles_n >= 2 else 0)
        sw = 1 << sw_log
        grid_x = tiles_m * sw
        grid_y = (tiles_n + sw - 1) // sw
    else:
        sw_log = 3 if (max_sw >= 3 and tiles_m >= 8) else (2 if tiles_m >= 4 else (1 if tiles_m >= 2 else 0))
        sw = 1 << sw_log
        grid_y = (tiles_m + sw - 1) // sw
        grid_x = tiles_n * sw
    apply_crelu2 = clamp_scale is not None
    k = _get_q8_prefill_mma_kernel(variant=eff_var, bits=bits, apply_crelu2=apply_crelu2)
    inputs = [x_2d, weight, scales, biases] if not apply_crelu2 else [x_2d, weight, scales, biases, _cached_f32_scalar(float(clamp_scale))]
    (out_2d,) = k(
        inputs=inputs,
        template=_TEMPLATE_SW_LOG[sw_log],
        grid=(grid_x * tg, grid_y, 1),
        threadgroup=_TG_256 if tg == 256 else _TG_128,
        output_shapes=[(m_rows, n_out)],
        output_dtypes=_OUT_DT_BF16,
    )
    return out_2d


def q8_prefill_mma(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bias: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    mode: str = "affine",
    variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
) -> mx.array:
    """Wave 8 (`W8-P3`) fused TG-SRAM non-NAX `simdgroup_half8x8` Q8/Q4 prefill GEMM.

    Dequantizes affine Q8(gs=64) or Q4(gs=64) weight tiles straight into TG SRAM with zero
    108 MiB BF16 DRAM round-trip and zero NAX instructions (`mx.compile`-safe!).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight, got {weight.shape}")
    n_out = weight.shape[0]
    k_in = x.shape[-1]
    lead_shape = x.shape[:-1]
    out_shape = (*lead_shape, n_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0 or k_in == 0:
        out = mx.zeros(out_shape, dtype=x.dtype)
        return (out + bias) if bias is not None else out

    if (
        mx.default_device() != mx.gpu
        or x.dtype not in _VALID_X_DECODE_DTYPES
        or mode != "affine"
        or not _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        out = _qmm_safe(
            x, weight, scales, biases,
            transpose=True, group_size=group_size, bits=bits, mode=mode,
        )
        return (out + bias) if bias is not None else out

    x_bf = x if x.dtype == _MX_BF16 else x.astype(_MX_BF16)
    x_2d = x_bf if x_bf.ndim == 2 else x_bf.reshape(m_rows, k_in)
    out_2d = _dispatch_q8_prefill_mma(
        x_2d, weight, scales, biases, bits=bits, variant=variant, clamp_scale=None
    )
    out = out_2d if x.ndim == 2 else out_2d.reshape(out_shape)
    return (out + bias) if bias is not None else out


def q8_prefill_mma_crelu2(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    clamp_scale: float = 16.0,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    mode: str = "affine",
    variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
    out_dtype: Any = None,
) -> mx.array:
    """Wave 8 (`W8-P3`) fused TG-SRAM Q8/Q4 prefill MMA + register `clamped_relu2` epilogue.

    Eliminates both the `108 MiB` weight dequant round-trip AND the `w1` BF16 activation
    DRAM write+read across `Shared w1` (28L) and `Dense w1` (4L) during prefill!
    """
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be > 0, got {clamp_scale}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight, got {weight.shape}")
    n_out = weight.shape[0]
    k_in = x.shape[-1]
    lead_shape = x.shape[:-1]
    out_shape = (*lead_shape, n_out)

    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    eff_out_dt = out_dtype if out_dtype is not None else (_MX_BF16 if x.dtype == _MX_F16 else x.dtype)
    if m_rows == 0 or n_out == 0 or k_in == 0:
        return mx.zeros(out_shape, dtype=eff_out_dt)

    if (
        mx.default_device() != mx.gpu
        or x.dtype not in _VALID_X_DECODE_DTYPES
        or mode != "affine"
        or not _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        proj = _qmm_safe(
            x, weight, scales, biases,
            transpose=True, group_size=group_size, bits=bits, mode=mode,
        )
        res = _clamped_relu2_fallback(proj, clamp_scale)
        return res.astype(eff_out_dt) if res.dtype != eff_out_dt else res

    x_bf = x if x.dtype == _MX_BF16 else x.astype(_MX_BF16)
    x_2d = x_bf if x_bf.ndim == 2 else x_bf.reshape(m_rows, k_in)
    out_2d = _dispatch_q8_prefill_mma(
        x_2d, weight, scales, biases, bits=bits, variant=variant, clamp_scale=clamp_scale
    )
    out = out_2d if x.ndim == 2 else out_2d.reshape(out_shape)
    return out.astype(eff_out_dt) if out.dtype != eff_out_dt else out


# ---------------------------------------------------------------------------
# 2. `skinny_q8_gemv` & `q8_gemv_add` — Runtime-M Affine Q8(gs=64) Trunk GEMV
# ---------------------------------------------------------------------------
def g13_prefill_q8_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    mode: str = "affine",
    min_rows: int = DEFAULT_G13_PREFILL_MIN_ROWS,
    prefill_mode: str = DEFAULT_G13_PREFILL_MODE,
    mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
) -> mx.array:
    """M1/M2 G13 prefill fast path (`C7-1` `"dequant"` or `W8-P3` fused TG-SRAM `"mma"`).

    - `prefill_mode="dequant"` (default): delays BF16 dequant (`mx.depends`) then `x @ dense.T`
      (`<= 108 MiB` transient scratch, works on Q4/Q6/Q8).
    - `prefill_mode="mma"` (`W8-P3`): fused TG-SRAM `simdgroup_half8x8 -> float8x8` Q8/Q4
      prefill MMA (ZERO BF16 weight scratch, falls back cleanly to `"dequant"` for Q6/non-gs64).
    """
    rows = x.size // x.shape[-1] if (x.ndim >= 2 and x.shape[-1] > 0) else 0
    if (
        rows >= min_rows
        and x.dtype in _VALID_X_DECODE_DTYPES
        and mode == "affine"
        and bits in (4, 6, 8)
        and mx.default_device() == mx.gpu
    ):
        if prefill_mode == "mma" and _is_supported_prefill_mma_q_gs64(
            weight, scales, biases, x.shape[-1], group_size, bits
        ):
            return q8_prefill_mma(
                x,
                weight,
                scales,
                biases,
                group_size=group_size,
                bits=bits,
                mode=mode,
                variant=mma_variant,
            )
        x_bf = x if x.dtype == _MX_BF16 else x.astype(_MX_BF16)
        w = mx.depends(weight, x_bf)
        dense = mx.dequantize(
            w,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.bfloat16,
        )
        return x_bf @ dense.T
    return _qmm_safe(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


def _mlx_q8_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
    prefill_dequant_min_rows: int | None = None,
) -> mx.array:
    if prefill_dequant_min_rows is not None:
        return g13_prefill_q8_matmul(
            x,
            weight,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode="affine",
            min_rows=prefill_dequant_min_rows,
        )
    return _qmm_safe(
        x, weight, scales, biases,
        transpose=True, group_size=group_size, bits=bits, mode="affine",
    )


def skinny_q8_gemv(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    force_custom_m1: bool = False,
    use_custom_m1: bool | None = None,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
) -> mx.array:
    """G13-flat affine Q8(gs=64) GEMV for M=2..8 (smart M=1, MLX fallback M>=9)."""
    if residual is not None and bias is None:
        return q8_gemv_add(
            x, weight, scales, biases, residual,
            group_size=group_size,
            bits=bits,
            force_custom_m1=(
                DEFAULT_USE_CUSTOM_M1_Q8_ADD
                if (use_custom_m1 is None and not force_custom_m1)
                else (True if force_custom_m1 else bool(use_custom_m1))
            ),
            lane_mode=lane_mode,
            threadgroup_size=threadgroup_size,
            variant=variant,
        )

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight [N, K//4], got {weight.shape}")
    n_out = weight.shape[0]
    k_in = x.shape[-1]
    lead_shape = x.shape[:-1]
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

    if (
        variant in _W12_TRUNK_DECODE_SET
        and mx.default_device() == _MX_GPU
        and x.dtype in _VALID_X_DECODE_DTYPES
        and 1 <= m_rows <= MAX_SKINNY_Q8_M
        and not (m_rows == 1 and not force_custom_m1)
        and x.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
        and _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
        out_2d = _dispatch_w12_multirow_q_metal(
            x_2d, weight, scales, biases, bits=bits, variant=variant, out_mode="bf16"
        )
        out = out_2d if x.ndim == 2 else out_2d.reshape(out_shape)
        if bias is not None:
            out = out + bias
        return (out + residual) if residual is not None else out

    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or m_rows > MAX_SKINNY_Q8_M
        or not _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        out = _mlx_q8_matmul(x, weight, scales, biases, group_size=group_size, bits=bits)
        if bias is not None:
            out = out + bias
        return (out + residual) if residual is not None else out

    if m_rows == 1:
        custom_m1 = (
            True
            if force_custom_m1
            else (should_use_custom_m1_q8(n_out, k_in) if use_custom_m1 is None else bool(use_custom_m1))
        )
        if not custom_m1:
            out = _mlx_q8_matmul(x, weight, scales, biases, group_size=group_size, bits=bits)
            if bias is not None:
                out = out + bias
            return (out + residual) if residual is not None else out

    x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
    out_2d = _dispatch_q8_metal(
        x_2d,
        weight,
        scales,
        biases,
        out_mode="bf16",
        out_dtype=mx.bfloat16,
        lane_mode=lane_mode,
        threadgroup_size=threadgroup_size,
        variant=variant,
    )
    out = out_2d if x.ndim == 2 else out_2d.reshape(out_shape)
    if bias is not None:
        out = out + bias
    return (out + residual) if residual is not None else out


def q8_gemv_add(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    residual: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    force_custom_m1: bool = DEFAULT_USE_CUSTOM_M1_Q8_ADD,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
    prefill_dequant_min_rows: int | None = None,
) -> mx.array:
    """Fused affine Q8(gs=64) GEMV + BF16 residual add (`x @ W_q8.T + residual`) for M=1..8.

    Targets `routed_expert_up_proj [3072, 768] + shared_out` across all 28 MoE layers.
    0-ULP bit-identical to `skinny_q8_gemv(..., force_custom_m1=True) + residual`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight [N, K//4], got {weight.shape}")
    n_out = weight.shape[0]
    shp = x.shape
    nd = len(shp)
    if nd == 3:
        m_rows = shp[0] * shp[1]
        k_in = shp[2]
        out_shape = (shp[0], shp[1], n_out)
    elif nd == 2:
        m_rows = shp[0]
        k_in = shp[1]
        out_shape = (m_rows, n_out)
    else:
        k_in = shp[-1]
        m_rows = _fast_m_rows(x)
        out_shape = (*shp[:-1], n_out)
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if k_in == 0:
        return mx.zeros(out_shape, dtype=x.dtype) + residual

    if (
        variant in _W12_TRUNK_DECODE_SET
        and 1 <= m_rows <= MAX_SKINNY_Q8_M
        and not (m_rows == 1 and not force_custom_m1)
        and group_size == Q8_GROUP_SIZE
        and bits in (4, 8)
        and (k_in & 63) == 0
        and x.dtype in _VALID_X_DECODE_DTYPES
        and residual.dtype == _MX_BF16
        and residual.shape == out_shape
        and weight.dtype == _MX_U32
        and weight.shape[1] == (k_in >> (3 if bits == 4 else 2))
        and scales.shape == (n_out, k_in >> 6)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in _VALID_META_DTYPES
        and x.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
        and mx.default_device() == _MX_GPU
    ):
        x_2d = x if nd == 2 else x.reshape(m_rows, k_in)
        r_2d = residual if residual.ndim == 2 else residual.reshape(m_rows, n_out)
        if x_2d.dtype == _MX_BF16:
            kb = _w12_cache_kb(variant, bits, n_out, k_in)
            plan = _W12_DISPATCH_CACHE.get((bits, variant, "bf16_add", m_rows, n_out, kb, scales.dtype, "bf16"))
            if plan is None:
                plan = _get_w12_multirow_q_plan(
                    bits=bits, variant=variant, out_mode="bf16_add",
                    m_rows=m_rows, n_out=n_out, k_in=k_in, scales_dtype=scales.dtype, x_dtype=_MX_BF16,
                )
            kernel, tpl, grid, tg, osh, odt = plan
            (out_2d,) = kernel(
                inputs=[x_2d, weight, scales, biases, r_2d],
                template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt,
            )
        else:
            out_2d = _dispatch_w12_multirow_q_metal(
                x_2d, weight, scales, biases, bits=bits, variant=variant, out_mode="bf16_add", extra_inputs=[r_2d],
            )
        return out_2d if nd == 2 else out_2d.reshape(out_shape)

    if (
        x.dtype != _MX_BF16
        or residual.dtype != _MX_BF16
        or residual.shape != out_shape
        or m_rows > MAX_SKINNY_Q8_M
        or (m_rows == 1 and not force_custom_m1)
        or not _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
        or mx.default_device() != _MX_GPU
    ):
        return (
            _mlx_q8_matmul(
                x, weight, scales, biases,
                group_size=group_size, bits=bits,
                prefill_dequant_min_rows=prefill_dequant_min_rows,
            )
            + residual
        )

    x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
    r_2d = residual if residual.ndim == 2 else residual.reshape(m_rows, n_out)
    out_2d = _dispatch_q8_metal(
        x_2d,
        weight,
        scales,
        biases,
        out_mode="bf16_add",
        out_dtype=mx.bfloat16,
        extra_inputs=[r_2d],
        lane_mode=lane_mode,
        threadgroup_size=threadgroup_size,
        variant=variant,
    )
    return out_2d if x.ndim == 2 else out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 3. `q8_gemv_crelu2` — Fused Affine Q8(gs=64) GEMV + Clamped ReLU^2 (`M=1..8`)
# ---------------------------------------------------------------------------
def _make_q4_crelu2_tgx_source(*, m_val: int, tile_k: int = 512) -> str:
    """Wave 11 (`#210`) weight-reusing TG-SRAM `Q4(gs=64) + crelu2` (`M=1..8`) for Track 2B `shared_experts.w1`."""
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert tile_k % 64 == 0
    tile_k8 = tile_k // 8
    tile_k32 = tile_k // 32
    tile_iters = tile_k32 // 8
    acc_decl = ", ".join(f"acc{m} = 0.0f" for m in range(m_val))
    comps = ("x", "y", "z", "w")
    comp_blocks = []
    for wi, comp in enumerate(comps):
        m_dots = "\n".join(
            f"""                        {{
                            const bf16x8 a = Xsh[{m}][loc4 + {wi}u];
                            const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                            const float4 xe = float4(v0.x, v0.z, v1.x, v1.z);
                            const float4 xo = float4(v0.y, v0.w, v1.y, v1.w);
                            acc{m} += dot(xe, wl) + dot(xo, wh);
                        }}"""
            for m in range(m_val)
        )
        comp_blocks.append(
            f"""                    {{
                        const uchar4 wb = as_type<uchar4>(wq.{comp});
                        const float4 wl = fma(float4(wb & uchar4(0x0f)), sc, bi);
                        const float4 wh = fma(float4(wb >> 4), sc, bi);
{m_dots}
                    }}"""
        )
    reds = "\n".join(f"    acc{m} = reduce_8lane(acc{m});" for m in range(m_val))
    stores = "\n".join(
        f"        out[{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row)] = apply_crelu2_bf16(acc{m}, clamp_sc);"
        for m in range(m_val)
    )
    return f"""
    const uint gtid = thread_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint tgsz = threads_per_threadgroup.x;
    const uint lane = lid & 7u;
    const uint row = gtid >> 3;
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K32 = K64 * 2u;
    const uint K8 = K64 * 8u;
    const float clamp_sc = clamp_scale[0];

    // Uniform Apple7 G13 16-byte alignment guard (returns before any barrier).
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        if (row < N) {{
            const uint K_u32 = K64 * 8u;
            const uint K = K64 * 64u;
            const size_t wb = size_t(row) * size_t(K_u32);
            const size_t sb = size_t(row) * size_t(K64);
            for (uint m = 0u; m < {m_val}u; ++m) {{
                float acc = 0.0f;
                const size_t xb = size_t(m) * size_t(K);
                for (uint w_i = lane; w_i < K_u32; w_i += 8u) {{
                    const uint g = w_i >> 3;
                    const uint word = weight[wb + w_i];
                    const float sc = float(scales[sb + g]);
                    const float bi = float(biases[sb + g]);
                    const uint k0 = w_i * 8u;
                    for (uint j = 0u; j < 8u; ++j) {{
                        acc = fma(float(x[xb + k0 + j]), fma(float((word >> (j * 4u)) & 15u), sc, bi), acc);
                    }}
                }}
                acc = reduce_8lane(acc);
                if (lane == 0u) {{
                    out[size_t(m) * size_t(N) + size_t(row)] = apply_crelu2_bf16(acc, clamp_sc);
                }}
            }}
        }}
        return;
    }}

    threadgroup bf16x8 Xsh[{m_val}][{tile_k8}];
    const device bf16x8* xv = (const device bf16x8*)x;
    const uint valid_row = row < N ? row : (N - 1u);
    const device uint4* wv = (const device uint4*)weight + size_t(valid_row) * size_t(K32);
    const device T_META* sc_row = scales + size_t(valid_row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(valid_row) * size_t(K64);
    float {acc_decl};

    for (uint k32_base = 0u; k32_base < K32; k32_base += {tile_k32}u) {{
        const uint k8_base = k32_base * 4u;
        if (k32_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lid; idx < {m_val * tile_k8}u; idx += tgsz) {{
            const uint m_i = idx / {tile_k8}u;
            const uint c_i = idx % {tile_k8}u;
            const uint gk8 = k8_base + c_i;
            if (gk8 < K8) {{
                Xsh[m_i][c_i] = xv[size_t(m_i) * size_t(K8) + size_t(gk8)];
            }} else {{
                bf16x8 z; z.lo = metal::vec<bfloat, 4>(0); z.hi = metal::vec<bfloat, 4>(0);
                Xsh[m_i][c_i] = z;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < N) {{
            #pragma unroll
            for (uint it = 0u; it < {tile_iters}u; ++it) {{
                const uint p_loc = it * 8u + lane;
                const uint p = k32_base + p_loc;
                if (p < K32) {{
                    const uint g = p >> 1;
                    const uint4 wq = wv[p];
                    const float sc = float(sc_row[g]);
                    const float bi = float(bi_row[g]);
                    const uint loc4 = p_loc * 4u;
{chr(10).join(comp_blocks)}
                }}
            }}
        }}
    }}
    if (row >= N) return;
{reds}
    if (lane == 0u) {{
{stores}
    }}
"""


def _dispatch_q4_crelu2_metal(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    clamp_scale: float,
    *,
    threadgroup_size: int | None = None,
) -> mx.array:
    m_rows = int(x_2d.shape[0])
    n_out = int(weight.shape[0])
    kname = f"m1max_w11_q4_crelu2_tgx_m{m_rows}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "scales", "biases", "clamp_scale"],
            output_names=["out"],
            source=_make_q4_crelu2_tgx_source(m_val=m_rows, tile_k=512),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    tg = 128 if threadgroup_size is None else threadgroup_size
    (out_2d,) = kernel(
        inputs=[x_2d, weight, scales, biases, _cached_f32_scalar(clamp_scale)],
        template=[("T_META", scales.dtype)],
        grid=(_pad_grid_x(n_out * 8, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out_2d


def q8_gemv_crelu2(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    clamp_scale: float = 16.0,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    force_custom_m1: bool = DEFAULT_USE_CUSTOM_M1_Q8_CRELU2,
    lane_mode: str = "auto",
    threadgroup_size: int | None = None,
    variant: str | None = None,
    prefill_dequant_min_rows: int | None = None,
    prefill_mma_min_rows: int | None = None,
    prefill_mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
    out_dtype: Any = None,
) -> mx.array:
    """Fused affine Q8/Q4(gs=64) GEMV + tanh-clamped squared ReLU in registers (`M=1..8`).

    Targets `shared_experts.w1 [4096, 3072]` (28L, both Track 2A Q8 and Track 2B Q4!) &
    `dense_ffn.w1 [12288, 3072]` (4L). When `prefill_mma_min_rows` is set and
    `m_rows >= prefill_mma_min_rows`, dispatches directly to `W8-P3` `q8_prefill_mma_crelu2`.
    Wave 19 (`W19-FP16-NORM-FEED`): accepts native `x.dtype == mx.float16` (0 `bf16->half`
    shifts!) and optional `out_dtype=mx.float16` (0-cast FP16 handoff into `shared_w2`/`dense_w2`!).
    """
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be > 0, got {clamp_scale}")
    if out_dtype is not None and out_dtype not in (_MX_BF16, _MX_F16):
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}; expected None, bfloat16, or float16")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight [N, K_words], got {weight.shape}")
    n_out = weight.shape[0]
    shp = x.shape
    nd = len(shp)
    if nd == 3:
        m_rows = shp[0] * shp[1]
        k_in = shp[2]
        out_shape = (shp[0], shp[1], n_out)
    elif nd == 2:
        m_rows = shp[0]
        k_in = shp[1]
        out_shape = (m_rows, n_out)
    else:
        k_in = shp[-1]
        m_rows = _fast_m_rows(x)
        out_shape = (*shp[:-1], n_out)
    eff_out_dt = out_dtype if out_dtype is not None else (_MX_BF16 if x.dtype == _MX_F16 else x.dtype)
    if m_rows == 0 or n_out == 0 or k_in == 0:
        return mx.zeros(out_shape, dtype=eff_out_dt)

    if (
        prefill_mma_min_rows is not None
        and m_rows >= prefill_mma_min_rows
        and x.dtype in _VALID_X_DECODE_DTYPES
        and _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
        and mx.default_device() == _MX_GPU
    ):
        return q8_prefill_mma_crelu2(
            x,
            weight,
            scales,
            biases,
            clamp_scale,
            group_size=group_size,
            bits=bits,
            variant=prefill_mma_variant,
            out_dtype=eff_out_dt,
        )

    if (
        variant in _W12_TRUNK_DECODE_SET
        and 1 <= m_rows <= MAX_SKINNY_Q8_M
        and not (m_rows == 1 and not force_custom_m1)
        and group_size == Q8_GROUP_SIZE
        and bits in (4, 8)
        and (k_in & 63) == 0
        and x.dtype in _VALID_X_DECODE_DTYPES
        and weight.dtype == _MX_U32
        and weight.shape[1] == (k_in >> (3 if bits == 4 else 2))
        and scales.shape == (n_out, k_in >> 6)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in _VALID_META_DTYPES
        and x.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
        and mx.default_device() == _MX_GPU
    ):
        out_mode = "crelu2_fp16" if eff_out_dt == _MX_F16 else "crelu2_bf16"
        cs_arr = _Q8_F32_SCALAR_CACHE.get(clamp_scale)
        if cs_arr is None:
            cs_arr = _cached_f32_scalar(clamp_scale)
        x_2d = x if nd == 2 else x.reshape(m_rows, k_in)
        if x_2d.dtype == _MX_BF16 and out_mode == "crelu2_bf16":
            kb = _w12_cache_kb(variant, bits, n_out, k_in)
            plan = _W12_DISPATCH_CACHE.get((bits, variant, "crelu2_bf16", m_rows, n_out, kb, scales.dtype, "bf16"))
            if plan is None:
                plan = _get_w12_multirow_q_plan(
                    bits=bits, variant=variant, out_mode="crelu2_bf16",
                    m_rows=m_rows, n_out=n_out, k_in=k_in, scales_dtype=scales.dtype, x_dtype=_MX_BF16,
                )
            kernel, tpl, grid, tg, osh, odt = plan
            (out_2d,) = kernel(
                inputs=[x_2d, weight, scales, biases, cs_arr],
                template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt,
            )
        else:
            out_2d = _dispatch_w12_multirow_q_metal(
                x_2d, weight, scales, biases,
                bits=bits, variant=variant, out_mode=out_mode, extra_inputs=[cs_arr],
            )
        return out_2d if nd == 2 else out_2d.reshape(out_shape)

    if (
        bits == 4
        and 1 <= m_rows <= MAX_SKINNY_Q8_M
        and not (m_rows == 1 and not force_custom_m1)
        and x.dtype == _MX_BF16
        and x.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
        and _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
        and mx.default_device() == _MX_GPU
    ):
        nd = x.ndim
        x_2d = x if nd == 2 else x.reshape(m_rows, k_in)
        out_2d = _dispatch_q4_crelu2_metal(
            x_2d, weight, scales, biases, clamp_scale, threadgroup_size=threadgroup_size
        )
        out = out_2d if nd == 2 else out_2d.reshape(out_shape)
        return out.astype(eff_out_dt) if out.dtype != eff_out_dt else out

    if (
        x.dtype != _MX_BF16
        or m_rows > MAX_SKINNY_Q8_M
        or (m_rows == 1 and not force_custom_m1)
        or not _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
        or mx.default_device() != _MX_GPU
    ):
        proj = _mlx_q8_matmul(
            x, weight, scales, biases,
            group_size=group_size, bits=bits,
            prefill_dequant_min_rows=prefill_dequant_min_rows,
        )
        res = _clamped_relu2_fallback(proj, clamp_scale)
        return res.astype(eff_out_dt) if res.dtype != eff_out_dt else res

    nd = x.ndim
    x_2d = x if nd == 2 else x.reshape(m_rows, k_in)
    out_2d = _dispatch_q8_metal(
        x_2d,
        weight,
        scales,
        biases,
        out_mode="crelu2_bf16",
        out_dtype=_MX_BF16,
        extra_inputs=[_cached_f32_scalar(clamp_scale)],
        lane_mode=lane_mode,
        threadgroup_size=threadgroup_size,
        variant=variant,
    )
    out = out_2d if nd == 2 else out_2d.reshape(out_shape)
    return out.astype(eff_out_dt) if out.dtype != eff_out_dt else out


# ---------------------------------------------------------------------------
# 3b. Wave 12 (`W12-D1`): Zero-Barrier 128B Multi-Row `Q4`/`Q8` BF16-Out Trunk
#     (`r4_fpre`, `r4_hpre`, `r2_hpre`, `r4_qdot`, `r2_qdot`) & Hybrid Dual GDP
# ---------------------------------------------------------------------------
def _w12_multirow_spec(*, bits: int, variant: str) -> tuple[int, int, str]:
    """Return `(lanes, r_row, mode)` for Wave 12/15 multi-row Q4/Q8 trunk GEMV.

    Exact 128B Apple7 G13 coalesced cache lines:
    - `bits == 4`: `uchar4 (4B = 8 wts) x 32 lanes = 128B`, OR `uint2 (8B = 16 wts) x 16 lanes = 128B` (`*_u2`, `r2_fpre_q4`)
    - `bits == 8`: `r_row=4 -> lanes=16, u8x8 (8B)` (`128B`); `r_row=2 -> lanes=8, u8x16 (16B)` (`128B`)
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    valid = (
        "r4_fpre", "r4_hpre", "r2_hpre", "r4_qdot", "r2_qdot",
        "r4_fpre_sp", "r4_hpre_sp", "r2_fpre", "r2_fpre_q4", "r2_fpre_u2", "r2_hpre_u2",
    )
    if variant not in valid:
        raise ValueError(f"Unsupported W12/W15 GEMV decode variant={variant!r}; expected one of {valid}")
    r_row = 4 if variant.startswith("r4_") else 2
    mode = variant.split("_", 1)[1]
    if bits == 4:
        lanes = 16 if mode in ("fpre_u2", "hpre_u2", "fpre_q4") else 32
        return lanes, r_row, mode
    return (16 if r_row == 4 else 8), r_row, mode


def _make_w12_multirow_q_source(*, bits: int, m_val: int, variant: str, out_mode: str) -> str:
    """Build Wave 12/15 (`W12-D1` / `W15-Trunk`) zero-barrier multi-row Q4/Q8(gs=64) BF16-out trunk GEMV.

    Extends Wave 10's proven M1 Max G13 `r4_qdot` (`331/296 GB/s`) with 1x pre-dequantized weights
    (`r4_fpre`, `r4_hpre`, `r2_hpre`, `r2_fpre`), zero-spill half-split (`r4_fpre_sp`, `r4_hpre_sp`),
    quarter-split (`r2_fpre_q4`, ~38 regs @ M=5,6!), and Q4 16-lane 64-bit `uint2` (`r2_fpre_u2`,
    `r2_hpre_u2`, half `sc/bi` loads & 0 redundant `x` loads!), plus fused `crelu2_bf16` & `bf16_add`.
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert out_mode in ("bf16", "crelu2_bf16", "bf16_add")
    lanes, r_row, mode = _w12_multirow_spec(bits=bits, variant=variant)
    lane_mask = lanes - 1
    reduce_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "reduce_32lane"}[lanes]

    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode == "crelu2_bf16" else ""

    def _ep_store(acc_expr: str, idx_expr: str) -> str:
        if out_mode == "crelu2_bf16":
            return f"out[{idx_expr}] = apply_crelu2_bf16({acc_expr}, clamp_sc);"
        if out_mode == "bf16_add":
            return f"out[{idx_expr}] = bfloat(float(bfloat({acc_expr})) + float(residual[{idx_expr}]));"
        return f"out[{idx_expr}] = bfloat({acc_expr});"

    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    reduces = "\n".join(
        f"    a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
    )
    store_lines = []
    for r in range(r_row):
        writes = " ".join(
            _ep_store(f"a{r}_{m}", f"{'' if m == 0 else f'size_t({m}) * size_t(N) + '}size_t(row0 + {r}u)")
            for m in range(m_val)
        )
        store_lines.append(f"        {writes}" if r == 0 else f"        if (row0 + {r}u < N) {{ {writes} }}")
    stores = "\n".join(store_lines)

    # Uniform Apple7 G13 16-byte alignment scalar fallback
    if bits == 4:
        sc_w_expr = """                const uint k_u32 = K64 * 8u;
                const uint word = weight[size_t(r_cur) * size_t(k_u32) + size_t(p)];
                const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                const uint k0 = p * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    const float wv_j = fma(float((word >> (j * 4u)) & 15u), sc_f, bi_f);
                    for (uint m = 0u; m < M_VAL; ++m) {
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                    }
                }"""
        sc_p_lim = "K64 * 8u"
    else:
        sc_w_expr = """                const uint k_u32 = K64 * 16u;
                const uint word = weight[size_t(r_cur) * size_t(k_u32) + size_t(p)];
                const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const uint k0 = p * 4u;
                for (uint j = 0u; j < 4u; ++j) {
                    const float wv_j = fma(float((word >> (j * 8u)) & 255u), sc_f, bi_f);
                    for (uint m = 0u; m < M_VAL; ++m) {
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                    }
                }"""
        sc_p_lim = "K64 * 16u"

    sc_store = _ep_store("acc_s[m]", "size_t(m) * size_t(N) + size_t(r_cur)")
    unaligned_guard = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        constexpr uint M_VAL = {m_val}u;
        const uint K = K64 * 64u;
        for (uint rr = 0u; rr < {r_row}u; ++rr) {{
            const uint r_cur = row0 + rr;
            if (r_cur >= N) break;
            float acc_s[M_VAL];
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
            for (uint p = lane; p < ({sc_p_lim}); p += {lanes}u) {{
{sc_w_expr}
            }}
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
            if (lane == 0u) {{
                for (uint m = 0u; m < M_VAL; ++m) {{
                    {sc_store}
                }}
            }}
        }}
        return;
    }}"""

    x_ptr_decl = "    const device bf16x8* xv = (const device bf16x8*)x;"
    custom_body = False
    if bits == 4:
        if mode in ("fpre_u2", "hpre_u2", "fpre_q4"):
            # Wave 15 Q4 16-lane 64-bit uint2 (128B coalesced, half sc/bi loads, 0 redundant x loads!)
            w_type, k_mult, g_shift = "uint2", 4, 2
            use_half = mode == "hpre_u2"
            vt, st = ("half4", "half") if use_half else ("float4", "float")
            co, cc = ("float(", ")") if use_half else ("", "")
            custom_body = True
            def _body(edge: bool) -> str:
                ls = "\n".join(
                    f"            const uint2 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const {st} s{r} = {st}(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = {st}(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
                hs = []
                for hi, comp in ((0, "x"), (1, "y")):
                    deq = "\n".join(
                        f"                const uchar4 q{r} = as_type<uchar4>(wq{r}.{comp}); const {vt} wl{r} = fma({vt}(q{r} & uchar4(15)), s{r}, b{r}), wh{r} = fma({vt}(q{r} >> uchar4(4)), s{r}, b{r});"
                        for r in range(r_row)
                    )
                    ms = []
                    for m in range(m_val):
                        xo = f"size_t(p * 2u + {hi}u)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p * 2u + {hi}u)"
                        xl = f"const bf16x8 a = xv[{xo}]; const {vt} v0 = {vt}(a.lo), v1 = {vt}(a.hi); const {vt} e0 = {vt}(v0.xz, v1.xz), o0 = {vt}(v0.yw, v1.yw);"
                        ms.append(f"                {{ {xl} {' '.join(f'a{r}_{m} += {co}dot(e0, wl{r}) + dot(o0, wh{r}){cc};' for r in range(r_row))} }}")
                    hs.append("            {\n" + deq + "\n" + "\n".join(ms) + "\n            }")
                return ls + "\n" + "\n".join(hs)
        elif mode in ("fpre_sp", "hpre_sp"):
            # Wave 15 half-split Q4 (even nibbles then odd nibbles -> cuts live weight regs 2x!)
            w_type, k_mult, g_shift = "uchar4", 8, 3
            use_half = mode == "hpre_sp"
            vt, st = ("half4", "half") if use_half else ("float4", "float")
            co, cc = ("float(", ")") if use_half else ("", "")
            custom_body = True
            def _body(edge: bool) -> str:
                ls = "\n".join(
                    f"            const uchar4 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const {st} s{r} = {st}(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = {st}(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
                hs = []
                for mask_op, swiz in (("& uchar4(15)", "xz"), (">> uchar4(4)", "yw")):
                    deq = "\n".join(f"                const {vt} w{r} = fma({vt}(wq{r} {mask_op}), s{r}, b{r});" for r in range(r_row))
                    ms = []
                    for m in range(m_val):
                        xo = "size_t(p)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p)"
                        xl = f"const bf16x8 a = xv[{xo}]; const {vt} v0 = {vt}(a.lo), v1 = {vt}(a.hi); const {vt} vx = {vt}(v0.{swiz}, v1.{swiz});"
                        ms.append(f"                {{ {xl} {' '.join(f'a{r}_{m} += {co}dot(vx, w{r}){cc};' for r in range(r_row))} }}")
                    hs.append("            {\n" + deq + "\n" + "\n".join(ms) + "\n            }")
                return ls + "\n" + "\n".join(hs)
        elif mode in ("fpre", "hpre"):
            w_type, k_mult, g_shift = "uchar4", 8, 3
            vt = "half4" if mode == "hpre" else "float4"
            st = "half" if mode == "hpre" else "float"
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"""            const uchar4 wq{r} = wv[p{rw}];
            const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);
            const {vt} wl{r} = fma({vt}(wq{r} & uchar4(15)), s{r}, b{r});
            const {vt} wh{r} = fma({vt}(wq{r} >> uchar4(4)), s{r}, b{r});""")
                return "\n".join(ls)
            if mode == "hpre":
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const half4 v0 = half4(a.lo), v1 = half4(a.hi);
                const half4 e0 = half4(v0.xz, v1.xz), o0 = half4(v0.yw, v1.yw);
{chr(10).join(f'                a{r}_{m} += float(dot(e0, wl{r}) + dot(o0, wh{r}));' for r in range(r_row))}
            }}"""
                    for m in range(m_val)
                )
            else:
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z);
                const float4 o0 = float4(v0.y, v0.w, v1.y, v1.w);
{chr(10).join(f'                a{r}_{m} += dot(e0, wl{r}) + dot(o0, wh{r});' for r in range(r_row))}
            }}"""
                    for m in range(m_val)
                )
        else:
            w_type, k_mult, g_shift = "uchar4", 8, 3
            # qdot (factored sc/bi exact FP32)
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"            const uchar4 wq{r} = wv[p{rw}]; const float s{r} = float(sc[g{rg}]), b{r} = float(bi[g{rg}]);")
                return "\n".join(ls)
            m_blocks = "\n".join(
                f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z);
                const float4 o0 = float4(v0.y, v0.w, v1.y, v1.w);
                const float4 t = v0 + v1;
                const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                a{r}_{m} = fma(s{r}, dot(e0, float4(wq{r} & uchar4(15))) + dot(o0, float4(wq{r} >> uchar4(4))), fma(b{r}, sx, a{r}_{m}));' for r in range(r_row))}
            }}"""
                for m in range(m_val)
            )
    else:
        w_type = "u8x8" if r_row == 4 else "u8x16"
        k_mult = 8 if r_row == 4 else 4
        g_shift = 3 if r_row == 4 else 2
        n_q = 2 if r_row == 4 else 4
        eff_mode = "fpre" if mode == "fpre_u2" else ("hpre" if mode == "hpre_u2" else mode)
        if r_row == 4 and eff_mode in ("fpre_sp", "hpre_sp"):
            # Wave 15 half-split Q8 r4 (q0 then q1, 0 redundant x loads, caps weight regs 32->16 or 16->8!)
            use_half = eff_mode == "hpre_sp"
            vt, st = ("half4", "half") if use_half else ("float4", "float")
            co, cc = ("float(", ")") if use_half else ("", "")
            x_ptr_decl = "    const uint K4 = K64 * 16u;\n    const device metal::vec<bfloat, 4>* xv = (const device metal::vec<bfloat, 4>*)x;"
            custom_body = True
            def _body(edge: bool) -> str:
                ls = "\n".join(
                    f"            const u8x8 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const {st} s{r} = {st}(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = {st}(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(4)
                )
                hs = []
                for hi, qn in ((0, "q0"), (1, "q1")):
                    deq = "\n".join(f"                const {vt} w{r} = fma({vt}(wq{r}.{qn}), s{r}, b{r});" for r in range(4))
                    ms = []
                    for m in range(m_val):
                        xo = f"size_t(p * 2u + {hi}u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 2u + {hi}u)"
                        ms.append(f"                {{ const {vt} v = {vt}(xv[{xo}]); {' '.join(f'a{r}_{m} += {co}dot(v, w{r}){cc};' for r in range(4))} }}")
                    hs.append("            {\n" + deq + "\n" + "\n".join(ms) + "\n            }")
                return ls + "\n" + "\n".join(hs)
        elif r_row == 2 and eff_mode == "fpre_q4":
            # Wave 15 quarter-split Q8 r2 (q0..q3, ~38 regs @ M=5,6, 0 redundant x loads, exact FP32!)
            x_ptr_decl = "    const uint K4 = K64 * 16u;\n    const device metal::vec<bfloat, 4>* xv = (const device metal::vec<bfloat, 4>*)x;"
            custom_body = True
            def _body(edge: bool) -> str:
                rw1 = " + dr1 * K_V" if edge else " + K_V"
                rg1 = " + dr1 * K64" if edge else " + K64"
                head = f"            const u8x16 wq0 = wv[p], wq1 = wv[p{rw1}]; const float s0 = float(sc[g]), b0 = float(bi[g]), s1 = float(sc[g{rg1}]), b1 = float(bi[g{rg1}]);"
                qs = []
                for qi in range(4):
                    ms = []
                    for m in range(m_val):
                        xo = f"size_t(p * 4u + {qi}u)" if m == 0 else f"size_t({m}) * size_t(K4) + size_t(p * 4u + {qi}u)"
                        ms.append(f"                {{ const float4 v = float4(xv[{xo}]); a0_{m} += dot(v, w0); a1_{m} += dot(v, w1); }}")
                    qs.append(f"            {{\n                const float4 w0 = fma(float4(wq0.q{qi}), s0, b0), w1 = fma(float4(wq1.q{qi}), s1, b1);\n" + "\n".join(ms) + "\n            }")
                return head + "\n" + "\n".join(qs)
        elif r_row == 2 and eff_mode == "fpre":
            # Half-split Q8 r2 exact FP32 (q0,q1 then q2,q3 -> caps weight regs at 16!)
            custom_body = True
            def _body(edge: bool) -> str:
                rw1 = " + dr1 * K_V" if edge else " + K_V"
                rg1 = " + dr1 * K64" if edge else " + K64"
                head = f"            const u8x16 wq0 = wv[p], wq1 = wv[p{rw1}]; const float s0 = float(sc[g]), b0 = float(bi[g]), s1 = float(sc[g{rg1}]), b1 = float(bi[g{rg1}]);"
                hs = []
                for hi, (qa, qb) in enumerate((("q0", "q1"), ("q2", "q3"))):
                    ms = []
                    for m in range(m_val):
                        xo = f"size_t(p * 2u + {hi}u)" if m == 0 else f"size_t({m}) * size_t(K8) + size_t(p * 2u + {hi}u)"
                        ms.append(f"                {{ const bf16x8 a = xv[{xo}]; const float4 v0 = float4(a.lo), v1 = float4(a.hi); a0_{m} += dot(v0, w0a) + dot(v1, w0b); a1_{m} += dot(v0, w1a) + dot(v1, w1b); }}")
                    hs.append(f"            {{\n                const float4 w0a = fma(float4(wq0.{qa}), s0, b0), w0b = fma(float4(wq0.{qb}), s0, b0), w1a = fma(float4(wq1.{qa}), s1, b1), w1b = fma(float4(wq1.{qb}), s1, b1);\n" + "\n".join(ms) + "\n            }")
                return head + "\n" + "\n".join(hs)
        elif eff_mode in ("fpre", "hpre"):
            vt = "half4" if eff_mode == "hpre" else "float4"
            st = "half" if eff_mode == "hpre" else "float"
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"            const {w_type} wq{r} = wv[p{rw}]; const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);")
                    for qi in range(n_q):
                        ls.append(f"            const {vt} w{r}_{qi} = fma({vt}(wq{r}.q{qi}), s{r}, b{r});")
                return "\n".join(ls)
            if r_row == 4:
                cvt = "const half4 v0 = half4(a.lo), v1 = half4(a.hi);" if eff_mode == "hpre" else "const float4 v0 = float4(a.lo), v1 = float4(a.hi);"
                cast_o = "float(" if eff_mode == "hpre" else ""
                cast_c = ")" if eff_mode == "hpre" else ""
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                {cvt}
{chr(10).join(f'                a{r}_{m} += {cast_o}dot(v0, w{r}_0) + dot(v1, w{r}_1){cast_c};' for r in range(4))}
            }}"""
                    for m in range(m_val)
                )
            else:
                cvt0 = "const half4 v0 = half4(a0.lo), v1 = half4(a0.hi); const half4 v2 = half4(a1.lo), v3 = half4(a1.hi);" if eff_mode == "hpre" else "const float4 v0 = float4(a0.lo), v1 = float4(a0.hi); const float4 v2 = float4(a1.lo), v3 = float4(a1.hi);"
                cast_o = "float(" if eff_mode == "hpre" else ""
                cast_c = ")" if eff_mode == "hpre" else ""
                m_blocks = "\n".join(
                    f"""            {{
                const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                const bf16x8 a0 = xv[xo], a1 = xv[xo + 1u];
                {cvt0}
{chr(10).join(f'                a{r}_{m} += {cast_o}(dot(v0, w{r}_0) + dot(v1, w{r}_1)) + (dot(v2, w{r}_2) + dot(v3, w{r}_3)){cast_c};' for r in range(2))}
            }}"""
                    for m in range(m_val)
                )
        else:
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"            const {w_type} wq{r} = wv[p{rw}]; const float s{r} = float(sc[g{rg}]), b{r} = float(bi[g{rg}]);")
                return "\n".join(ls)
            if r_row == 4:
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 t = v0 + v1;
                const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                a{r}_{m} = fma(s{r}, dot(v0, float4(wq{r}.q0)) + dot(v1, float4(wq{r}.q1)), fma(b{r}, sx, a{r}_{m}));' for r in range(4))}
            }}"""
                    for m in range(m_val)
                )
            else:
                m_blocks = "\n".join(
                    f"""            {{
                const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                float d0, d1, sx;
                {{
                    const bf16x8 a = xv[xo];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    d0 = dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1));
                    d1 = dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1));
                    const float4 t = v0 + v1; sx = (t.x + t.y) + (t.z + t.w);
                }}
                {{
                    const bf16x8 a = xv[xo + 1u];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    d0 += dot(v0, float4(wq0.q2)) + dot(v1, float4(wq0.q3));
                    d1 += dot(v0, float4(wq1.q2)) + dot(v1, float4(wq1.q3));
                    const float4 t = v0 + v1; sx += (t.x + t.y) + (t.z + t.w);
                }}
                a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
            }}"""
                    for m in range(m_val)
                )

    loop_fast_body = _body(False) if custom_body else f"{_loads(False)}\n{m_blocks}"
    loop_edge_body = _body(True) if custom_body else f"{_loads(True)}\n{m_blocks}"
    edge_decls = "\n".join(f"        const uint dr{r} = (row0 + {r}u < N) ? {r}u : 0u;" for r in range(1, r_row))
    return f"""
    const uint gid = thread_position_in_grid.x;
    const uint lane = gid & {lane_mask}u;
    const uint row0 = (gid / {lanes}u) * {r_row}u;
    const uint N = weight_shape[0];
    if (row0 >= N) return;
{sc_decl}
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
    const uint K_V = K64 * {k_mult}u;
{unaligned_guard}

    const device {w_type}* wv = (const device {w_type}*)weight + size_t(row0) * size_t(K_V);
    const device T_META* sc = scales + size_t(row0) * size_t(K64);
    const device T_META* bi = biases + size_t(row0) * size_t(K64);
{x_ptr_decl}

    float {acc_decl};
    if (row0 + {r_row - 1}u < N) {{
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{loop_fast_body}
        }}
    }} else {{
{edge_decls}
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{loop_edge_body}
        }}
    }}
{reduces}
    if (lane == 0u) {{
{stores}
    }}
"""


def _w16_m1_spec(variant: str) -> tuple[int, int, str, bool, int | None, str]:
    """Return `(rpsg, nsg, mode, want_u4, force_vpt, sched)` for W16/W17 32-lane `m1_*` kernels.

    Matches `omlx/patches/m1_verify_qmv.py`'s exact zero-branch 32-bit `int` inner loop (`#290`/`#299`
    zero-spill on Apple7 G13's 104-reg file!) while adding:
    - Exact fused `crelu2` (`28L Q4 shared_w1`, `4L Q8 dense_w1`), fused `add` (`28L routed_up` via
      auto-`VPT=8`), direct FP32-logits `lm_head` (`M=2..5`), `N>=64` (`28L routed_down`), `Q8 M=2`,
      and 1-dispatch `wqkv+w_decay_beta` dual GEMV
    - W16.5 `m1_r4_qh16` / `m1_r2_qh16` (`#301`): Q4 `half4` inner `dot(half4(xr[i]), wf[r][i])` + `half acc`
      -> FP32 `sr*float(acc)+br*xsum` ONCE per K-block (**2x Apple7 FP16 ALU + -6 regs**, auto-FP32 on Q8!)
    - W17 `qh16c`: centered `q - 8` on Q4 (`2.8x` tighter biased-x accuracy!) AND centered exact-shift
      `half4(as_type<char4>(w ^ 0x80808080u)) * half(0.0078125h)` on Q8 (**2x Apple7 FP16 ALU + -6 regs
      across ALL 2.1 GB/cyc Q8 trunk + lm_head**, `0` overflow up to `|x|=4096`, `0` underflow, `JSD<1e-6`!).
    - W17 `h2` (`2x8` sub-block of `VPT=16`, `-16` `wf` regs while keeping `BLOCK=512`), `v8` (`VPT=8`,
      `BLOCK=256`, `-16` regs + native `K=768`), `s4` (`NSG=4`), and `r2` (`RPSG=2`, `-30` regs @ `M=4, 5`).
    """
    specs: dict[str, tuple[int, int, str, bool, int | None, str]] = {
        # Wave 16 / 16.5
        "m1_r4_qdot":     (4, 2, "qdot",   False, None, "std"),
        "m1_r4_qh16":     (4, 2, "qh16",   False, None, "std"),
        "m1_r4_s4":       (4, 4, "qdot",   False, None, "std"),
        "m1_r4_pf":       (4, 2, "pf_f32", False, None, "std"),
        "m1_r4_hdot":     (4, 2, "pf_h16", False, None, "std"),
        "m1_r4_u4":       (4, 2, "qdot",   True,  None, "std"),
        "m1_r2_qdot":     (2, 2, "qdot",   False, None, "std"),
        "m1_r2_qh16":     (2, 2, "qh16",   False, None, "std"),
        "m1_r2_pf":       (2, 2, "pf_f32", False, None, "std"),
        # Wave 17 (`W17-GEMV`)
        "m1_r4_qh16c":     (4, 2, "qh16c",  False, None, "std"),
        "m1_r2_qh16c":     (2, 2, "qh16c",  False, None, "std"),
        "m1_r4_qh16c_s4":  (4, 4, "qh16c",  False, None, "std"),
        "m1_r4_qh16c_h2":  (4, 2, "qh16c",  False, None, "h2"),
        "m1_v8_r4_qh16c":  (4, 2, "qh16c",  False, 8,    "std"),
        "m1_r4_qh16_s4":   (4, 4, "qh16",   False, None, "std"),
        "m1_v8_r4_qdot":   (4, 2, "qdot",   False, 8,    "std"),
        "m1_r4_qh16_eo":    (4, 2, "qh16eo", False, None, "std"),
        "m1_r4_qh16_eo_h2": (4, 2, "qh16eo", False, None, "h2"),
        "m1_r4_qh16_eo_s4": (4, 4, "qh16eo", False, None, "std"),
        # Wave 17.5 (G13 `#322` VPT=8 + uncentered qh16 / RPSG=2 / NSG=4 follow-through):
        "m1_v8_r4_qh16":    (4, 2, "qh16",   False, 8,    "std"),
        "m1_v8_r2_qh16":    (2, 2, "qh16",   False, 8,    "std"),
        "m1_v8_r2_qdot":    (2, 2, "qdot",   False, 8,    "std"),
        "m1_v8_r2_qh16c":   (2, 2, "qh16c",  False, 8,    "std"),
        "m1_v8_r4_qdot_s4": (4, 4, "qdot",   False, 8,    "std"),
        # Wave 18 (`H18-1`): Zero-`i2f` `0x6400` magic-bias packed `half2` centered Q4+Q8!
        "m1_h2c_r4":           (4, 2, "h2c",    False, None, "std"),
        "m1_h2c_r4_s4":        (4, 4, "h2c",    False, None, "std"),
        "m1_h2c_r4_h2":        (4, 2, "h2c",    False, None, "h2"),
        "m1_h2c_r2":           (2, 2, "h2c",    False, None, "std"),
        "m1_h2c_v8_r4":        (4, 2, "h2c",    False, 8,    "std"),
        "m1_h2c_v8_r4_s4":     (4, 4, "h2c",    False, 8,    "std"),
        "m1_h2c_v8_r2":        (2, 2, "h2c",    False, 8,    "std"),
        "m1_h2c_rx_v8_r4":     (4, 2, "h2c_rx", False, 8,    "std"),
        "m1_h2c_rx_v8_r4_s4":  (4, 4, "h2c_rx", False, 8,    "std"),
        "m1_h2c_rx_v8_r8":     (8, 2, "h2c_rx", False, 8,    "std"),
    }
    if variant not in specs:
        raise ValueError(
            f"Unsupported W16/W17/W18 m1_* variant={variant!r}; expected one of {W16_TRUNK_DECODE_VARIANTS + W17_TRUNK_DECODE_VARIANTS + W18_TRUNK_DECODE_VARIANTS}"
        )
    return specs[variant]


def _w16_m1_unpack_header(*, bits: int, vpt: int, pre_fma: bool, unpack_mode: str = "raw") -> str:
    v4 = vpt // 4
    if unpack_mode == "h2c":
        n_words = (vpt * bits) // 32
        lines = []
        if bits == 4:
            for j in range(n_words):
                lines.append(f"    const uint32_t w{j} = w[{j}];")
                lines.append(f"    o[{4 * j + 0}] = as_type<half2>((w{j} & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);")
                lines.append(f"    o[{4 * j + 1}] = as_type<half2>(((w{j} >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);")
                lines.append(f"    o[{4 * j + 2}] = as_type<half2>(((w{j} >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);")
                lines.append(f"    o[{4 * j + 3}] = as_type<half2>(((w{j} >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);")
        else:
            for j in range(n_words):
                lines.append(f"    const uint32_t w{j} = w[{j}];")
                lines.append(f"    o[{2 * j + 0}] = fma(as_type<half2>((w{j} & 0x00FF00FFu) | 0x64006400u), half2(0.0078125h), half2(-9.0h));")
                lines.append(f"    o[{2 * j + 1}] = fma(as_type<half2>(((w{j} >> 8) & 0x00FF00FFu) | 0x64006400u), half2(0.0078125h), half2(-9.0h));")
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, thread half2* o) {{\n{chr(10).join(lines)}\n}}\n"
        return _Q8_HEADER + "\n" + fn
    if pre_fma:
        mask = (1 << bits) - 1
        vals = []
        for v in range(vpt):
            w_idx, sh = divmod(v * bits, 32)
            vals.append(f"half((w[{w_idx}] >> {sh}u) & {mask}u)")
        body = "\n".join(
            f"    o[{i}] = fma(half4({', '.join(vals[4 * i : 4 * i + 4])}), sc, bi);"
            for i in range(v4)
        )
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, half sc, half bi, thread half4* o) {{\n{body}\n}}\n"
    elif unpack_mode == "q8c":
        assert bits == 8
        body = "\n".join(
            f"    o[{i}] = half4(as_type<char4>(w[{i}] ^ 0x80808080u)) * half(0.0078125h);"
            for i in range(v4)
        )
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, thread half4* o) {{\n{body}\n}}\n"
    elif unpack_mode == "q4eo":
        assert bits == 4 and (vpt % 8) == 0
        lines = []
        for j in range(vpt // 8):
            lines.append(f"    const uchar4 b{j} = as_type<uchar4>(w[{j}]);")
            lines.append(f"    o[{2 * j}] = half4(b{j} & uchar4(15));")
            lines.append(f"    o[{2 * j + 1}] = half4(b{j} >> uchar4(4));")
        body = "\n".join(lines)
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, thread half4* o) {{\n{body}\n}}\n"
    elif unpack_mode == "q4c":
        assert bits == 4
        vals = []
        for v in range(vpt):
            w_idx, sh = divmod(v * 4, 32)
            vals.append(f"half(int((w[{w_idx}] >> {sh}u) & 15u) - 8)")
        body = "\n".join(
            f"    o[{i}] = half4({', '.join(vals[4 * i : 4 * i + 4])});"
            for i in range(v4)
        )
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, thread half4* o) {{\n{body}\n}}\n"
    else:
        mask = (1 << bits) - 1
        vals = []
        for v in range(vpt):
            w_idx, sh = divmod(v * bits, 32)
            vals.append(f"half((w[{w_idx}] >> {sh}u) & {mask}u)")
        body = "\n".join(
            f"    o[{i}] = half4({', '.join(vals[4 * i : 4 * i + 4])});"
            for i in range(v4)
        )
        fn = f"METAL_FUNC void _w16_unpack(const device uint32_t* w, thread half4* o) {{\n{body}\n}}\n"
    return _Q8_HEADER + "\n" + fn


def _make_w16_m1_q_source(
    *,
    bits: int,
    m_val: int,
    variant: str,
    out_mode: str,
    vpt: int,
    u4_2h: bool,
    x_is_fp32: bool = False,
    bmax_block_size: int = 0,
    x_dtype: str | None = None,
) -> str:
    """Build Wave 16.5/17/18/19 (`W16..W19-GEMV`) zero-branch 32-bit `int` 32-lane `m1_*` Q4/Q8(gs=64) GEMV kernel.

    Instruction-for-instruction faithful to `omlx/patches/m1_verify_qmv.py`'s zero-spill Apple7 G13
    inner loop (zero conditional branches inside `for (int k)`, pure 32-bit `int` indexing, requiring
    8B/16B-aligned `x` and `N % (RPSG * NSG) == 0`, guaranteed by MLX's 256B allocator + Python guard).
    Wave 19 (`W19-FP16-NORM-FEED`): supports native `x_dtype="f16"` (`half4` loads, 0 `bf16->half`
    shifts inside the K-loop!) and `out_mode="crelu2_fp16"` (0-cast FP16 handoff into `shared_w2`/`dense_w2`!).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert bits in (4, 8) and vpt in (8, 16)
    assert out_mode in ("bf16", "crelu2_bf16", "crelu2_fp16", "bf16_add", "fp32")
    rpsg, nsg, raw_mode, _, _, sched = _w16_m1_spec(variant)
    # W16.5 uncentered `qh16` stays FP32 on Q8 (0..255); W17 `qh16c` runs centered 2x FP16 ALU on BOTH Q4 & Q8;
    # W17 `qh16eo` runs zero-shuffle Even/Odd uchar4 unpack on Q4 (12x fewer unpack ops!) and centered `qh16c` on Q8!
    if raw_mode == "qh16" and bits == 8:
        mode = "qdot"
    elif raw_mode == "qh16eo" and bits == 8:
        mode = "qh16c"
    else:
        mode = raw_mode
    use_h2 = bool((not u4_2h) and sched == "h2" and vpt == 16)
    sub_vpt = (vpt // 2) if use_h2 else vpt
    v4 = sub_vpt // 4
    words = (vpt * bits) // 32
    sub_words = (sub_vpt * bits) // 32
    block = (vpt * 2 if u4_2h else vpt) * 32
    pre_fma = mode in ("pf_f32", "pf_h16")

    eff_x_dt = x_dtype if x_dtype is not None else ("f32" if x_is_fp32 else "bf16")
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode in ("crelu2_bf16", "crelu2_fp16") else ""
    if eff_x_dt == "f32":
        x_t, xr_t = "float", "float4"
    elif eff_x_dt == "f16":
        x_t, xr_t = "half", "half4"
    else:
        x_t, xr_t = "bfloat", "metal::vec<bfloat, 4>"

    if mode in ("qh16c", "h2c", "h2c_rx") and bits == 8:
        sr_load = """                const float s0 = float(sc[r * Kg + g]);
                br[r] = fma(128.0f, s0, float(bi[r * Kg + g]));
                sr[r] = s0 * 128.0f;"""
    elif mode in ("qh16c", "h2c", "h2c_rx") and bits == 4:
        sr_load = """                const float s0 = float(sc[r * Kg + g]);
                br[r] = fma(8.0f, s0, float(bi[r * Kg + g]));
                sr[r] = s0;"""
    else:
        sr_load = """                sr[r] = float(sc[r * Kg + g]);
                br[r] = float(bi[r * Kg + g]);"""

    def _store_stmt() -> str:
        idx = "m * N + out_row + r"
        if out_mode == "fp32":
            return f"out[{idx}] = v;"
        if out_mode == "crelu2_bf16":
            return f"out[{idx}] = apply_crelu2_bf16(v, clamp_sc);"
        if out_mode == "crelu2_fp16":
            return f"out[{idx}] = apply_crelu2_fp16(v, clamp_sc);"
        if out_mode == "bf16_add":
            return f"out[{idx}] = bfloat(float(bfloat(v)) + float(residual[{idx}]));"
        return f"out[{idx}] = bfloat(v);"

    def _m_loop(x_extra: str = "") -> str:
        x_ptr = f"const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k{x_extra});"
        if mode == "qdot":
            return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
                float acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = 0.0f;
                float4 xsum4 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const float4 xv = float4(xr[i]);
                    xsum4 += xv;
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xv, float4(wf[r][i]));
                }}
                const float xsum = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * acc[r] + br[r] * xsum;
            }}"""
        if mode == "h2c":
            if bits == 4 and sub_words == 1:
                inner = """                const half4 x0 = half4(xr[0]);
                const half4 x1 = half4(xr[1]);
                const half4 xs = x0 + x1;
                const float xsum = float((xs.x + xs.y) + (xs.z + xs.w));
                const half2 x04 = half2(x0.x, x1.x);
                const half2 x15 = half2(x0.y, x1.y);
                const half2 x26 = half2(x0.z, x1.z);
                const half2 x37 = half2(x0.w, x1.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {
                    half2 a0 = x04 * wf[r][0];
                    half2 a1 = x15 * wf[r][1];
                    a0 = fma(x26, wf[r][2], a0);
                    a1 = fma(x37, wf[r][3], a1);
                    const half2 as = a0 + a1;
                    result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                }"""
            elif bits == 8 and sub_words == 2:
                inner = """                const half4 x0 = half4(xr[0]);
                const half4 x1 = half4(xr[1]);
                const half4 xs = x0 + x1;
                const float xsum = float((xs.x + xs.y) + (xs.z + xs.w));
                const half2 x02_0 = half2(x0.x, x0.z), x13_0 = half2(x0.y, x0.w);
                const half2 x02_1 = half2(x1.x, x1.z), x13_1 = half2(x1.y, x1.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {
                    half2 a0 = x02_0 * wf[r][0];
                    half2 a1 = x13_0 * wf[r][1];
                    a0 = fma(x02_1, wf[r][2], a0);
                    a1 = fma(x13_1, wf[r][3], a1);
                    const half2 as = a0 + a1;
                    result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                }"""
            elif bits == 4:
                inner = f"""                half4 xsum4 = half4(0.0h);
                half2 a0[RPSG], a1[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{ a0[r] = half2(0.0h); a1[r] = half2(0.0h); }}
                #pragma clang loop unroll(full)
                for (int j = 0; j < {sub_words}; ++j) {{
                    const half4 x0 = half4(xr[2 * j]);
                    const half4 x1 = half4(xr[2 * j + 1]);
                    xsum4 += x0 + x1;
                    const half2 x04 = half2(x0.x, x1.x);
                    const half2 x15 = half2(x0.y, x1.y);
                    const half2 x26 = half2(x0.z, x1.z);
                    const half2 x37 = half2(x0.w, x1.w);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{
                        a0[r] = fma(x04, wf[r][4 * j + 0], a0[r]);
                        a1[r] = fma(x15, wf[r][4 * j + 1], a1[r]);
                        a0[r] = fma(x26, wf[r][4 * j + 2], a0[r]);
                        a1[r] = fma(x37, wf[r][4 * j + 3], a1[r]);
                    }}
                }}
                const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    const half2 as = a0[r] + a1[r];
                    result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                }}"""
            else:
                inner = f"""                half4 xsum4 = half4(0.0h);
                half2 a0[RPSG], a1[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{ a0[r] = half2(0.0h); a1[r] = half2(0.0h); }}
                #pragma clang loop unroll(full)
                for (int j = 0; j < {sub_words}; ++j) {{
                    const half4 xv = half4(xr[j]);
                    xsum4 += xv;
                    const half2 x02 = half2(xv.x, xv.z);
                    const half2 x13 = half2(xv.y, xv.w);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{
                        a0[r] = fma(x02, wf[r][2 * j + 0], a0[r]);
                        a1[r] = fma(x13, wf[r][2 * j + 1], a1[r]);
                    }}
                }}
                const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    const half2 as = a0[r] + a1[r];
                    result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                }}"""
            return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
{inner}
            }}"""
        if mode == "qh16eo":
            return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
                half acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                half4 xsum4 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {sub_words}; ++j) {{
                    const half4 x0 = half4(xr[2 * j]);
                    const half4 x1 = half4(xr[2 * j + 1]);
                    xsum4 += x0 + x1;
                    const half4 xe = half4(x0.x, x0.z, x1.x, x1.z);
                    const half4 xo = half4(x0.y, x0.w, x1.y, x1.w);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xe, wf[r][2 * j]) + dot(xo, wf[r][2 * j + 1]);
                }}
                const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * float(acc[r]) + br[r] * xsum;
            }}"""
        if mode in ("qh16", "qh16c"):
            return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
                half acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                half4 xsum4 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const half4 xh = half4(xr[i]);
                    xsum4 += xh;
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xh, wf[r][i]);
                }}
                const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * float(acc[r]) + br[r] * xsum;
            }}"""
        if mode == "pf_f32":
            return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const float4 xv = float4(xr[i]);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) result[m][r] += dot(xv, float4(wf[r][i]));
                }}
            }}"""
        return f"""            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                {x_ptr}
                half acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const half4 xh = half4(xr[i]);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xh, wf[r][i]);
                }}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += float(acc[r]);
            }}"""

    if mode == "h2c_rx":
        ws_lid = "int(simd_lid) * WORDS"
        xp_lid = "int(simd_lid) * VPT"
        if bits == 4:
            x_pack = f"""            half2 xp0[M][{words}], xp1[M][{words}], xp2[M][{words}], xp3[M][{words}];
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k);
                half4 xs = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {words}; ++j) {{
                    const half4 x0 = half4(xr[2 * j]);
                    const half4 x1 = half4(xr[2 * j + 1]);
                    xs += x0 + x1;
                    xp0[m][j] = half2(x0.x, x1.x);
                    xp1[m][j] = half2(x0.y, x1.y);
                    xp2[m][j] = half2(x0.z, x1.z);
                    xp3[m][j] = half2(x0.w, x1.w);
                }}
                xsum[m] = float((xs.x + xs.y) + (xs.z + xs.w));
            }}"""
            fma_rx = [
                "                    half2 a0 = xp0[m][0] * wf[0];",
                "                    half2 a1 = xp1[m][0] * wf[1];",
                "                    a0 = fma(xp2[m][0], wf[2], a0);",
                "                    a1 = fma(xp3[m][0], wf[3], a1);",
            ]
            for j in range(1, words):
                fma_rx.extend([
                    f"                    a0 = fma(xp0[m][{j}], wf[{4*j}], a0);",
                    f"                    a1 = fma(xp1[m][{j}], wf[{4*j+1}], a1);",
                    f"                    a0 = fma(xp2[m][{j}], wf[{4*j+2}], a0);",
                    f"                    a1 = fma(xp3[m][{j}], wf[{4*j+3}], a1);",
                ])
            r_body = f"""                const float sr_v = float(sc[r * Kg + g]);
                const float br_v = fma(8.0f, sr_v, float(bi[r * Kg + g]));
                half2 wf[{vpt // 2}];
                _w16_unpack(ws + r * Kw + kw, wf);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
{chr(10).join(fma_rx)}
                    const half2 as = a0 + a1;
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}"""
        else:
            x_pack = f"""            half2 xp0[M][{words}], xp1[M][{words}];
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k);
                half4 xs = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {words}; ++j) {{
                    const half4 xv = half4(xr[j]);
                    xs += xv;
                    xp0[m][j] = half2(xv.x, xv.z);
                    xp1[m][j] = half2(xv.y, xv.w);
                }}
                xsum[m] = float((xs.x + xs.y) + (xs.z + xs.w));
            }}"""
            fma_rx = [
                "                    half2 a0 = xp0[m][0] * wf[0];",
                "                    half2 a1 = xp1[m][0] * wf[1];",
            ]
            for j in range(1, words):
                fma_rx.extend([
                    f"                    a0 = fma(xp0[m][{j}], wf[{2*j}], a0);",
                    f"                    a1 = fma(xp1[m][{j}], wf[{2*j+1}], a1);",
                ])
            r_body = f"""                const float s0 = float(sc[r * Kg + g]);
                const float br_v = fma(128.0f, s0, float(bi[r * Kg + g]));
                const float sr_v = s0 * 128.0f;
                half2 wf[{vpt // 2}];
                _w16_unpack(ws + r * Kw + kw, wf);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
{chr(10).join(fma_rx)}
                    const half2 as = a0 + a1;
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}"""
        loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
{x_pack}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{r_body}
            }}"""
    elif u4_2h:
        ws_lid = "int(simd_lid) * (WORDS * 2)"
        xp_lid = "int(simd_lid) * 32"
        loop_body = f"""            const int g = (k + int(simd_lid) * 32) >> 6;
            const int kw = (k >> 5) * (WORDS * 2);
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {{
                half4 wf[RPSG][V4];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    _w16_unpack(ws + r * Kw + kw + h * WORDS, wf[r]);
{_m_loop(' + h * 16')}
            }}"""
    elif use_h2:
        ws_lid = "int(simd_lid) * WORDS"
        xp_lid = "int(simd_lid) * VPT"
        wf_decl = f"half2 wf[RPSG][{sub_vpt // 2}];" if mode == "h2c" else "half4 wf[RPSG][V4];"
        loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {{
                {wf_decl}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    _w16_unpack(ws + r * Kw + kw + h * {sub_words}, wf[r]);
{_m_loop(f' + h * {sub_vpt}')}
            }}"""
    else:
        ws_lid = "int(simd_lid) * WORDS"
        xp_lid = "int(simd_lid) * VPT"
        if pre_fma:
            loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r)
                _w16_unpack(ws + r * Kw + kw, half(sc[r * Kg + g]), half(bi[r * Kg + g]), wf[r]);
{_m_loop()}"""
        else:
            wf_decl = f"half2 wf[RPSG][{sub_vpt // 2}];" if mode == "h2c" else "half4 wf[RPSG][V4];"
            loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            {wf_decl}
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                _w16_unpack(ws + r * Kw + kw, wf[r]);
{sr_load}
            }}
{_m_loop()}"""

    if bmax_block_size > 0:
        assert out_mode == "fp32" and bits == 8
        tile_rows = rpsg * nsg
        assert bmax_block_size in (32, 64, 128)
        assert bmax_block_size >= tile_rows and (bmax_block_size % tile_rows) == 0
        r_tiles = bmax_block_size // tile_rows
        if r_tiles == 1:
            rt_open = f"    {{\n        const int out_row = int(blk) * {bmax_block_size} + int(simd_gid) * RPSG;"
            init_sg_m = "NEG_INF_F"
            rt_close = "    }"
        else:
            rt_open = (
                f"    #pragma clang loop unroll(disable)\n"
                f"    for (int rt = 0; rt < {r_tiles}; ++rt) {{\n"
                f"        const int out_row = int(blk) * {bmax_block_size} + rt * (NSG * RPSG) + int(simd_gid) * RPSG;"
            )
            init_sg_m = "(rt == 0) ? NEG_INF_F : tg_bmax[m * NSG + int(simd_gid)]"
            rt_close = "    }"
        return f"""
    constexpr int M = {m_val}, RPSG = {rpsg}, NSG = {nsg}, VPT = {vpt}, V4 = {v4}, WORDS = {words}, BLOCK = {block};
    const int K = x_shape[1], N = weight_shape[0], Kw = weight_shape[1], Kg = scales_shape[1];
    const uint simd_gid = thread_position_in_threadgroup.y;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const uint blk = threadgroup_position_in_grid.y;
    const int n_blk = N / {bmax_block_size};
    const float NEG_INF_F = as_type<float>(0xff800000u);

    threadgroup float tg_bmax[M * NSG];
    const device {x_t}* xp = x + {xp_lid};
{rt_open}
        const device uint32_t* ws = weight + out_row * Kw + {ws_lid};
        const device T_META* sc = scales + out_row * Kg;
        const device T_META* bi = biases + out_row * Kg;
        float result[M][RPSG];
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) result[m][r] = 0.0f;
        for (int k = 0; k < K; k += BLOCK) {{
{loop_body}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {{
            float sg_m = (simd_lid == 0u) ? ({init_sg_m}) : NEG_INF_F;
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(result[m][r]);
                if (simd_lid == 0u) {{
                    out[m * N + out_row + r] = v;
                    sg_m = q8_bmax_merge(sg_m, v);
                }}
            }}
            if (simd_lid == 0u) tg_bmax[m * NSG + int(simd_gid)] = sg_m;
        }}
{rt_close}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u && int(simd_lid) < M) {{
        const int m = int(simd_lid);
        float bm = NEG_INF_F;
        #pragma clang loop unroll(full)
        for (int s = 0; s < NSG; ++s) {{
            bm = q8_bmax_merge(bm, tg_bmax[m * NSG + s]);
        }}
        bmax[m * n_blk + int(blk)] = bm;
    }}
"""

    return f"""
    constexpr int M = {m_val}, RPSG = {rpsg}, NSG = {nsg}, VPT = {vpt}, V4 = {v4}, WORDS = {words}, BLOCK = {block};
    const int K = x_shape[1], N = weight_shape[0], Kw = weight_shape[1], Kg = scales_shape[1];
    const uint simd_gid = thread_position_in_threadgroup.y;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const int out_row = int(threadgroup_position_in_grid.y) * (NSG * RPSG) + int(simd_gid) * RPSG;
{sc_decl}    const device uint32_t* ws = weight + out_row * Kw + {ws_lid};
    const device T_META* sc = scales + out_row * Kg;
    const device T_META* bi = biases + out_row * Kg;
    const device {x_t}* xp = x + {xp_lid};
    float result[M][RPSG];
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m)
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) result[m][r] = 0.0f;
    for (int k = 0; k < K; k += BLOCK) {{
{loop_body}
    }}
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m)
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) {{
            const float v = simd_sum(result[m][r]);
            if (simd_lid == 0u) {{ {_store_stmt()} }}
        }}
"""


def _get_w16_m1_q_kernel(
    *,
    bits: int,
    m_val: int,
    variant: str,
    out_mode: str,
    vpt: int,
    u4_2h: bool,
    x_is_fp32: bool = False,
    bmax_block_size: int = 0,
    x_dtype: str | None = None,
) -> Any:
    x_tag = x_dtype if x_dtype is not None else ("f32" if x_is_fp32 else "bf16")
    u4_tag = "_u4" if u4_2h else ""
    bm_tag = f"_bm{bmax_block_size}" if bmax_block_size > 0 else ""
    kname = f"m1max_w16_q{bits}_{variant}_{out_mode}_{x_tag}_v{vpt}{u4_tag}_m{m_val}{bm_tag}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        _, _, raw_mode, _, _, sched = _w16_m1_spec(variant)
        if raw_mode == "qh16" and bits == 8:
            mode = "qdot"
        elif raw_mode == "qh16eo" and bits == 8:
            mode = "qh16c"
        else:
            mode = raw_mode
        use_h2 = bool((not u4_2h) and sched == "h2" and vpt == 16)
        sub_vpt = (vpt // 2) if use_h2 else vpt
        if mode in ("h2c", "h2c_rx"):
            unpack_mode = "h2c"
        elif mode == "qh16eo":
            unpack_mode = "q4eo"
        elif mode == "qh16c":
            unpack_mode = "q8c" if bits == 8 else "q4c"
        else:
            unpack_mode = "raw"
        in_names = ["x", "weight", "scales", "biases"]
        if out_mode in ("crelu2_bf16", "crelu2_fp16"):
            in_names.append("clamp_scale")
        elif out_mode == "bf16_add":
            in_names.append("residual")
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out", "bmax"] if bmax_block_size > 0 else ["out"],
            source=_make_w16_m1_q_source(
                bits=bits, m_val=m_val, variant=variant, out_mode=out_mode,
                vpt=vpt, u4_2h=u4_2h, x_is_fp32=(x_tag == "f32"),
                bmax_block_size=bmax_block_size, x_dtype=x_tag,
            ),
            header=_w16_m1_unpack_header(
                bits=bits, vpt=sub_vpt, pre_fma=(mode in ("pf_f32", "pf_h16")), unpack_mode=unpack_mode
            ),
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


# ---------------------------------------------------------------------------
# Wave 21 (`W21-1` + `W21-PREDEQ-128B` + `W21-M8-MMA`):
#   1. `m1_h2c_rx_v16_*` / `m1_h2c_rx_v32_*`: 32-lane `uint2`/`uint4` 8-elem `x` sub-block GEMV
#   2. `p16_r2_*` / `p16_r4_*` / `p8_r2_*`: Zero-barrier 128B-coalesced `TG=256/128` pre-dequant
#      Q4+Q8 GEMV & FP32-logits `lm_head` (1-to-1 `TG=256 r_tiles=1` fused `bmax_block_size=32`!)
#   3. `m8_n32_k64_z3c` / `m8_n32_k128_u4`: Skinny `BM=8` hardware `simdgroup_half8x8` (`M=1..8`)
# ---------------------------------------------------------------------------
def _w21_rxw_spec(variant: str) -> tuple[int, int, int, int, str]:
    """Return `(vpt_q4, vpt_q8, rpsg, nsg, sched)` for `W21-1` `m1_h2c_rx_v16`/`v32` variants."""
    specs: dict[str, tuple[int, int, int, int, str]] = {
        "m1_h2c_rx_v16_r4":    (16, 16, 4, 2, "j_sub"),
        "m1_h2c_rx_v16_r4_s4": (16, 16, 4, 4, "j_sub"),
        "m1_h2c_rx_v16_r8":    (16, 16, 8, 2, "r_sub"),
        "m1_h2c_rx_v32_r4":    (32, 16, 4, 2, "j_sub"),
        "m1_h2c_rx_v32_r4_s4": (32, 16, 4, 4, "j_sub"),
    }
    return specs[variant]


def _w21_predeq_spec(variant: str) -> tuple[int, int, int, int, str]:
    """Return `(lanes, r_row, default_tg, w_vec, mode)` for `W21-PREDEQ-128B` & `C26-FPRE` variants."""
    specs: dict[str, tuple[int, int, int, int, str]] = {
        "p16_r2_hacc":            (16, 2, 256, 2, "h_acc"),
        "p16_r2_hacc_t128":       (16, 2, 128, 2, "h_acc"),
        "p16_r2_u4h4":            (16, 2, 256, 2, "h_u4h4"),
        "p16_r2_fpre":            (16, 2, 256, 2, "f_u4f4"),
        "p16_r4_hacc":            (16, 4, 256, 2, "h_acc"),
        "p16_r4_u4_fpre":         (16, 4, 256, 4, "f_u4f4"),
        "p8_r2_u4_hacc":          (8,  2, 256, 4, "h_acc"),
        # C26 pure-bf16 exact-FP32 (`fpre`, 0 hacc, 0 casts, <1e-5 FP32 err) variants:
        "p16_r2_fpre_t128":       (16, 2, 128, 2, "f_u4f4"),
        "p8_r2_u4_fpre":          (8,  2, 256, 4, "f_u4f4"),
        "p8_r2_u4_fpre_t128":     (8,  2, 128, 4, "f_u4f4"),
        "p16_r4_fpre":            (16, 4, 256, 2, "f_u4f4"),
        "p16_r4_fpre_t128":       (16, 4, 128, 2, "f_u4f4"),
        "p8_r4_u4_fpre_t128":     (8,  4, 128, 4, "f_u4f4"),
        "p16_r2_fpre_bfu4":       (16, 2, 256, 2, "f_bfu4"),
        "p16_r2_fpre_t128_bfu4":  (16, 2, 128, 2, "f_bfu4"),
        "p8_r2_u4_fpre_bfu4":     (8,  2, 256, 4, "f_bfu4"),
        "p8_r2_u4_fpre_t128_bfu4": (8, 2, 128, 4, "f_bfu4"),
        "p16_r4_fpre_bfu4":       (16, 4, 256, 2, "f_bfu4"),
        "p16_r4_fpre_t128_bfu4":  (16, 4, 128, 2, "f_bfu4"),
    }
    return specs[variant]


def _w21_m8_mma_spec(variant: str) -> tuple[int, int, int, int, str]:
    """Return `(bn, bk, nsg, pad, unpack)` for `W21-M8-MMA` variants."""
    specs: dict[str, tuple[int, int, int, int, str]] = {
        "m8_n32_k64_z3c":  (32,  64, 2, 4, "z3c00"),
        "m8_n32_k128_u4":  (32, 128, 2, 4, "u4h4"),
    }
    return specs[variant]


def _w21_can_dispatch(bits: int, variant: str, n_out: int, k_in: int) -> bool:
    kw = k_in >> (3 if bits == 4 else 2)
    if (n_out * kw) >= 0x7FFF_0000:
        return False
    if variant in _W21_RXW_DECODE_SET:
        vpt_q4, vpt_q8, rpsg, nsg, _ = _w21_rxw_spec(variant)
        vpt = vpt_q4 if bits == 4 else vpt_q8
        return (n_out % (rpsg * nsg)) == 0 and (k_in % (32 * vpt)) == 0
    if variant in _W21_PREDEQ_DECODE_SET:
        lanes, _, _, w_vec, _ = _w21_predeq_spec(variant)
        vpt = w_vec * (8 if bits == 4 else 4)
        return (k_in % (lanes * vpt)) == 0
    if variant in _W21_M8_MMA_DECODE_SET:
        _, bk, _, _, _ = _w21_m8_mma_spec(variant)
        return (k_in % bk) == 0
    return False


def _w12_cache_kb(variant: str, bits: int, n_out: int, k_in: int) -> int:
    if variant in _W16_TRUNK_DECODE_SET:
        return _w16_k_bucket(k_in)
    if variant in _W21_TRUNK_DECODE_SET:
        return 1 if _w21_can_dispatch(bits, variant, n_out, k_in) else 0
    return 0


def _make_w21_rxw_q_source(
    *,
    bits: int,
    m_val: int,
    variant: str,
    out_mode: str,
    x_dtype: str,
) -> str:
    """Build Wave 21 (`W21-1`) 32-lane `uint2`/`uint4` `0x5800`/`0x4800` 8-elem `x` sub-block GEMV."""
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert bits in (4, 8)
    assert out_mode in ("bf16", "crelu2_bf16", "crelu2_fp16", "bf16_add")
    vpt_q4, vpt_q8, rpsg, nsg, sched = _w21_rxw_spec(variant)
    vpt = vpt_q4 if bits == 4 else vpt_q8
    n_words = (vpt * bits) // 32
    assert n_words in (2, 4)
    w_t = "uint2" if n_words == 2 else "uint4"
    w_shift = 1 if n_words == 2 else 2
    block = 32 * vpt
    x_t = "half" if x_dtype == "f16" else "bfloat"
    xr_t = "half4" if x_dtype == "f16" else "metal::vec<bfloat, 4>"
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode in ("crelu2_bf16", "crelu2_fp16") else ""
    sr_scale = "8.0f" if bits == 4 else "128.0f"
    br_bias = "8.0f" if bits == 4 else "128.0f"
    w_per_u32 = 8 if bits == 4 else 4
    bit_mask = 15 if bits == 4 else 255
    bit_sh = 4 if bits == 4 else 8

    def _st(idx: str) -> str:
        if out_mode == "crelu2_bf16":
            return f"out[{idx}] = apply_crelu2_bf16(v, clamp_sc);"
        if out_mode == "crelu2_fp16":
            return f"out[{idx}] = apply_crelu2_fp16(v, clamp_sc);"
        if out_mode == "bf16_add":
            return f"out[{idx}] = bfloat(float(bfloat(v)) + float(residual[{idx}]));"
        return f"out[{idx}] = bfloat(v);"

    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        const int Kw_u32 = weight_shape[1];
        for (int r = 0; r < RPSG; ++r) {{
            const int r_cur = out_row + r;
            float acc_s[M];
            for (int m = 0; m < M; ++m) acc_s[m] = 0.0f;
            for (int p = int(simd_lid); p < Kw_u32; p += 32) {{
                const uint word = weight[r_cur * Kw_u32 + p];
                const int k0 = p * {w_per_u32};
                const int g = k0 >> 6;
                const float sf = float(scales[r_cur * Kg + g]);
                const float bf = float(biases[r_cur * Kg + g]);
                for (int j = 0; j < {w_per_u32}; ++j) {{
                    const float wv_j = fma(float((word >> (j * {bit_sh})) & {bit_mask}u), sf, bf);
                    for (int m = 0; m < M; ++m)
                        acc_s[m] = fma(float(x[m * K + k0 + j]), wv_j, acc_s[m]);
                }}
            }}
            for (int m = 0; m < M; ++m) {{
                const float v = simd_sum(acc_s[m]);
                if (simd_lid == 0u) {_st('m * N + r_cur')}
            }}
        }}
        return;
    }}"""

    if sched == "j_sub":
        if bits == 4:
            j_body = f"""                half2 xp0[M], xp1[M], xp2[M], xp3[M];
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k + j * 8);
                    const half4 x0 = half4(xr[0]), x1 = half4(xr[1]);
                    xsum4[m] += x0 + x1;
                    xp0[m] = half2(x0.x, x1.x);
                    xp1[m] = half2(x0.y, x1.y);
                    xp2[m] = half2(x0.z, x1.z);
                    xp3[m] = half2(x0.w, x1.w);
                }}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    half2 wf[4];
                    w21_unpack_q4_u32(wq[r][j], wf);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {{
                        acc[m][r] = fma(xp0[m], wf[0], acc[m][r]);
                        acc[m][r] = fma(xp1[m], wf[1], acc[m][r]);
                        acc[m][r] = fma(xp2[m], wf[2], acc[m][r]);
                        acc[m][r] = fma(xp3[m], wf[3], acc[m][r]);
                    }}
                }}"""
        else:
            j_body = f"""                half2 xp0[M], xp1[M];
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k + j * 4);
                    const half4 xv = half4(xr[0]);
                    xsum4[m] += xv;
                    xp0[m] = half2(xv.x, xv.z);
                    xp1[m] = half2(xv.y, xv.w);
                }}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) {{
                    half2 wf[2];
                    w21_unpack_q8_u32(wq[r][j], wf);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {{
                        acc[m][r] = fma(xp0[m], wf[0], acc[m][r]);
                        acc[m][r] = fma(xp1[m], wf[1], acc[m][r]);
                    }}
                }}"""
        loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kwv = k / VPT;
            {w_t} wq[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) wq[r] = wsv[r * Kwv + kwv];
            half4 xsum4[M];
            half2 acc[M][RPSG];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                xsum4[m] = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[m][r] = half2(0.0h);
            }}
            #pragma clang loop unroll(full)
            for (int j = 0; j < {n_words}; ++j) {{
{j_body}
            }}
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) xsum[m] = float((xsum4[m].x + xsum4[m].y) + (xsum4[m].z + xsum4[m].w));
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float s0 = float(sc[r * Kg + g]);
                const float sr_v = s0 * {sr_scale};
                const float br_v = fma({br_bias}, s0, float(bi[r * Kg + g]));
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m)
                    result[m][r] += sr_v * float(acc[m][r].x + acc[m][r].y) + br_v * xsum[m];
            }}"""
    else:
        if bits == 4:
            xr_sum = " + ".join(f"half4(xr[{i}])" for i in range(2 * n_words))
            r_body = f"""                const {w_t} wq = wsv[r * Kwv + kwv];
                const float s0 = float(sc[r * Kg + g]);
                const float sr_v = s0 * {sr_scale};
                const float br_v = fma({br_bias}, s0, float(bi[r * Kg + g]));
                half2 a0[M], a1[M];
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{ a0[m] = half2(0.0h); a1[m] = half2(0.0h); }}
                #pragma clang loop unroll(full)
                for (int j = 0; j < {n_words}; ++j) {{
                    half2 wf[4];
                    w21_unpack_q4_u32(wq[j], wf);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {{
                        const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k + j * 8);
                        const half4 x0 = half4(xr[0]), x1 = half4(xr[1]);
                        a0[m] = fma(half2(x0.x, x1.x), wf[0], a0[m]);
                        a1[m] = fma(half2(x0.y, x1.y), wf[1], a1[m]);
                        a0[m] = fma(half2(x0.z, x1.z), wf[2], a0[m]);
                        a1[m] = fma(half2(x0.w, x1.w), wf[3], a1[m]);
                    }}
                }}
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const half2 as = a0[m] + a1[m];
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}"""
        else:
            xr_sum = " + ".join(f"half4(xr[{i}])" for i in range(n_words))
            r_body = f"""                const {w_t} wq = wsv[r * Kwv + kwv];
                const float s0 = float(sc[r * Kg + g]);
                const float sr_v = s0 * {sr_scale};
                const float br_v = fma({br_bias}, s0, float(bi[r * Kg + g]));
                half2 a0[M], a1[M];
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{ a0[m] = half2(0.0h); a1[m] = half2(0.0h); }}
                #pragma clang loop unroll(full)
                for (int j = 0; j < {n_words}; ++j) {{
                    half2 wf[2];
                    w21_unpack_q8_u32(wq[j], wf);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {{
                        const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k + j * 4);
                        const half4 xv = half4(xr[0]);
                        a0[m] = fma(half2(xv.x, xv.z), wf[0], a0[m]);
                        a1[m] = fma(half2(xv.y, xv.w), wf[1], a1[m]);
                    }}
                }}
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const half2 as = a0[m] + a1[m];
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}"""
        loop_body = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kwv = k / VPT;
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device {xr_t}* xr = (const device {xr_t}*)(xp + m * K + k);
                const half4 xs = {xr_sum};
                xsum[m] = float((xs.x + xs.y) + (xs.z + xs.w));
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{r_body}
            }}"""

    return f"""
    constexpr int M = {m_val}, RPSG = {rpsg}, NSG = {nsg}, VPT = {vpt}, BLOCK = {block};
    const int K = x_shape[1], N = weight_shape[0], Kwv = weight_shape[1] >> {w_shift}, Kg = scales_shape[1];
    const uint simd_gid = thread_position_in_threadgroup.y;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const int out_row = int(threadgroup_position_in_grid.y) * (NSG * RPSG) + int(simd_gid) * RPSG;
{sc_decl}
{unaligned}
    const device {w_t}* wsv = ((const device {w_t}*)weight) + out_row * Kwv + int(simd_lid);
    const device T_META* sc = scales + out_row * Kg;
    const device T_META* bi = biases + out_row * Kg;
    const device {x_t}* xp = x + int(simd_lid) * VPT;

    float result[M][RPSG];
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m)
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) result[m][r] = 0.0f;

    for (int k = 0; k < K; k += BLOCK) {{
{loop_body}
    }}

    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {{
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) {{
            const float v = simd_sum(result[m][r]);
            if (simd_lid == 0u) {_st('m * N + out_row + r')}
        }}
    }}
    """


def _make_w21_predeq_q_source(
    *,
    bits: int,
    m_val: int,
    variant: str,
    out_mode: str,
    x_dtype: str,
    tg_size: int | None = None,
    bmax_block_size: int = 0,
) -> str:
    """Build Wave 21 (`W21-PREDEQ-128B`) zero-barrier 128B-coalesced `r2`/`r4` pre-dequantized Q4/Q8 GEMV.

    Ports `lm_head`'s `338 GB/s` M1 Max G13 `TG=256` 16-lane pre-dequantized engine to ALL Q4 & Q8
    trunk linears (`p16_r2_*`, `p16_r4_*`, `p8_r2_*`) and upgrades `Q8 lm_head` itself with 1-to-1
    `TG=256 r_tiles=1` fused `bmax_block_size=32` (<=44 regs even at M=5, zero `xsum`, zero `sr/br`
    inside M-loop, uniform 16B alignment guard, odd-N safe).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    assert bits in (4, 8)
    assert out_mode in ("bf16", "crelu2_bf16", "crelu2_fp16", "bf16_add", "fp32")
    lanes, r_row, def_tg, w_vec, mode = _w21_predeq_spec(variant)
    eff_tg = def_tg if tg_size is None else tg_size
    assert (eff_tg % lanes) == 0
    groups_per_tg = eff_tg // lanes
    tile_rows = groups_per_tg * r_row
    vpt = w_vec * (8 if bits == 4 else 4)
    block = lanes * vpt
    _, _, red_fn = _q8_lane_params(lanes)
    w_t = "uint2" if w_vec == 2 else "uint4"
    shift_w = 1 if w_vec == 2 else 2
    x_t = "float" if x_dtype == "f32" else ("half" if x_dtype == "f16" else "bfloat")
    xr_t = "float4" if x_dtype == "f32" else ("half4" if x_dtype == "f16" else "metal::vec<bfloat, 4>")
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode in ("crelu2_bf16", "crelu2_fp16") else ""
    w_per_u32 = 8 if bits == 4 else 4
    bit_mask = 15 if bits == 4 else 255
    bit_sh = 4 if bits == 4 else 8

    def _st(idx: str) -> str:
        if out_mode == "fp32":
            return f"out[{idx}] = v;"
        if out_mode == "crelu2_bf16":
            return f"out[{idx}] = apply_crelu2_bf16(v, clamp_sc);"
        if out_mode == "crelu2_fp16":
            return f"out[{idx}] = apply_crelu2_fp16(v, clamp_sc);"
        if out_mode == "bf16_add":
            return f"out[{idx}] = bfloat(float(bfloat(v)) + float(residual[{idx}]));"
        return f"out[{idx}] = bfloat(v);"

    def _emit_k_body(edge: bool) -> str:
        def _rw(r: int) -> str:
            if r == 0:
                return ""
            return f" + dr{r} * Kw_v" if edge else f" + {r} * Kw_v"

        def _rg(r: int) -> str:
            if r == 0:
                return ""
            return f" + dr{r} * Kg" if edge else f" + {r} * Kg"

        w_loads = "\n".join(
            f"                const {w_t} wq{r} = wv[kw_v{_rw(r)}];"
            for r in range(r_row)
        )
        if bits == 4:
            if mode == "h_acc":
                sb_loads = "\n".join(
                    f"                const float sf{r} = float(sc[g{_rg(r)}]); const half2 sc{r} = half2(half(sf{r} * 16.0f)); const half2 bi{r} = half2(half(float(bi[g{_rg(r)}]) - sf{r} * 16.0f));"
                    for r in range(r_row)
                )
                h_init = "                half " + ", ".join(f"h{r}_{m} = 0.0h" for r in range(r_row) for m in range(m_val)) + ";"
                j_blocks = []
                for j in range(w_vec):
                    deq = []
                    for r in range(r_row):
                        deq.append(f"""                    const uint32_t u{r} = wq{r}[{j}];
                    const half4 wa{r} = half4(fma(as_type<half2>(((u{r} << 6) & 0x03C003C0u) | 0x3C003C00u), sc{r}, bi{r}),
                                              fma(as_type<half2>(((u{r} << 2) & 0x03C003C0u) | 0x3C003C00u), sc{r}, bi{r}));
                    const half4 wb{r} = half4(fma(as_type<half2>(((u{r} >> 2) & 0x03C003C0u) | 0x3C003C00u), sc{r}, bi{r}),
                                              fma(as_type<half2>(((u{r} >> 6) & 0x03C003C0u) | 0x3C003C00u), sc{r}, bi{r}));""")
                    m_dots = []
                    for m in range(m_val):
                        m_dots.append(f"""                    {{
                        const device {xr_t}* xr = (const device {xr_t}*)(xp + {m} * K + k + {j * 8});
                        const half4 x0 = half4(xr[0]), x1 = half4(xr[1]);
                        const half4 xa = half4(x0.x, x1.x, x0.y, x1.y);
                        const half4 xb = half4(x0.z, x1.z, x0.w, x1.w);
                        {' '.join(f'h{r}_{m} += dot(xa, wa{r}) + dot(xb, wb{r});' for r in range(r_row))}
                    }}""")
                    j_blocks.append("                {\n" + "\n".join(deq) + "\n" + "\n".join(m_dots) + "\n                }")
                h_flush = "                " + " ".join(f"a{r}_{m} += float(h{r}_{m});" for r in range(r_row) for m in range(m_val))
                return w_loads + "\n" + sb_loads + "\n" + h_init + "\n" + "\n".join(j_blocks) + "\n" + h_flush
            if mode == "h_u4h4":
                sb_loads = "\n".join(
                    f"                const half4 sc{r} = half4(half(sc[g{_rg(r)}])), bi{r} = half4(half(bi[g{_rg(r)}]));"
                    for r in range(r_row)
                )
                h_init = "                half " + ", ".join(f"h{r}_{m} = 0.0h" for r in range(r_row) for m in range(m_val)) + ";"
                j_blocks = []
                for j in range(w_vec):
                    deq = []
                    for r in range(r_row):
                        deq.append(f"""                    const uchar4 b{r} = as_type<uchar4>(wq{r}[{j}]);
                    const half4 we{r} = fma(half4(b{r} & uchar4(15)), sc{r}, bi{r});
                    const half4 wo{r} = fma(half4(b{r} >> uchar4(4)), sc{r}, bi{r});""")
                    m_dots = []
                    for m in range(m_val):
                        m_dots.append(f"""                    {{
                        const device {xr_t}* xr = (const device {xr_t}*)(xp + {m} * K + k + {j * 8});
                        const half4 x0 = half4(xr[0]), x1 = half4(xr[1]);
                        const half4 xe = half4(x0.x, x0.z, x1.x, x1.z);
                        const half4 xo = half4(x0.y, x0.w, x1.y, x1.w);
                        {' '.join(f'h{r}_{m} += dot(xe, we{r}) + dot(xo, wo{r});' for r in range(r_row))}
                    }}""")
                    j_blocks.append("                {\n" + "\n".join(deq) + "\n" + "\n".join(m_dots) + "\n                }")
                h_flush = "                " + " ".join(f"a{r}_{m} += float(h{r}_{m});" for r in range(r_row) for m in range(m_val))
                return w_loads + "\n" + sb_loads + "\n" + h_init + "\n" + "\n".join(j_blocks) + "\n" + h_flush
            if mode == "f_bfu4":
                # C26 Apple7/G13 native-bf16 zero-swizzle 128-bit uint4 bit-shift unpack + direct FP32 FMA!
                # Bit-exact IEEE-754: (xu << 16u) -> even 4 floats, (xu & 0xFFFF0000u) -> odd 4 floats.
                # Identical FMA order for f16/f32 ensures 0-ULP bit-exact parity across bf16/f16/f32!
                # Single-pass for (r_row==2, M<=2) (~28 regs, 1x x-load); even/odd split for M>=3 or r_row==4
                # (keeps live weight regs to 4*r_row <= 16 floats -> <=46 regs even at M=5!).
                sb_loads = "\n".join(
                    f"                const float sc{r} = float(sc[g{_rg(r)}]), bi{r} = float(bi[g{_rg(r)}]);"
                    for r in range(r_row)
                )
                j_blocks = []
                if r_row == 2 and m_val <= 2:
                    for j in range(w_vec):
                        deq = "\n".join(
                            f"                    const uchar4 b{r} = as_type<uchar4>(wq{r}[{j}]); "
                            f"const float4 we{r} = fma(float4(b{r} & uchar4(15)), sc{r}, bi{r}); "
                            f"const float4 wo{r} = fma(float4(b{r} >> uchar4(4)), sc{r}, bi{r});"
                            for r in range(r_row)
                        )
                        m_dots = []
                        for m in range(m_val):
                            fma_ops = " ".join(
                                f"a{r}_{m} = fma(xe.x, we{r}.x, a{r}_{m}); a{r}_{m} = fma(xo.x, wo{r}.x, a{r}_{m}); "
                                f"a{r}_{m} = fma(xe.y, we{r}.y, a{r}_{m}); a{r}_{m} = fma(xo.y, wo{r}.y, a{r}_{m}); "
                                f"a{r}_{m} = fma(xe.z, we{r}.z, a{r}_{m}); a{r}_{m} = fma(xo.z, wo{r}.z, a{r}_{m}); "
                                f"a{r}_{m} = fma(xe.w, we{r}.w, a{r}_{m}); a{r}_{m} = fma(xo.w, wo{r}.w, a{r}_{m});"
                                for r in range(r_row)
                            )
                            if x_dtype == "bf16":
                                x_load = (
                                    f"const uint4 xu = *(const device uint4*)(xp + {m} * K + k + {j * 8});\n"
                                    f"                        const float4 xe = as_type<float4>(xu << 16u);\n"
                                    f"                        const float4 xo = as_type<float4>(xu & 0xFFFF0000u);"
                                )
                            else:
                                x_load = (
                                    f"const device {xr_t}* xr = (const device {xr_t}*)(xp + {m} * K + k + {j * 8});\n"
                                    f"                        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]);\n"
                                    f"                        const float4 xe = float4(x0.x, x0.z, x1.x, x1.z);\n"
                                    f"                        const float4 xo = float4(x0.y, x0.w, x1.y, x1.w);"
                                )
                            m_dots.append(f"""                    {{
                        {x_load}
                        {fma_ops}
                    }}""")
                        j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
                else:
                    for j in range(w_vec):
                        for mask_expr, x_bf_op, x_swiz in (
                            ("b{r} & uchar4(15)", "as_type<float4>(xu << 16u)", "float4(x0.x, x0.z, x1.x, x1.z)"),
                            ("b{r} >> uchar4(4)", "as_type<float4>(xu & 0xFFFF0000u)", "float4(x0.y, x0.w, x1.y, x1.w)"),
                        ):
                            deq = "\n".join(
                                f"                    const uchar4 b{r} = as_type<uchar4>(wq{r}[{j}]); const float4 w{r} = fma(float4({mask_expr.format(r=r)}), sc{r}, bi{r});"
                                for r in range(r_row)
                            )
                            m_dots = []
                            for m in range(m_val):
                                fma_ops = " ".join(
                                    f"a{r}_{m} = fma(xv.x, w{r}.x, a{r}_{m}); a{r}_{m} = fma(xv.y, w{r}.y, a{r}_{m}); "
                                    f"a{r}_{m} = fma(xv.z, w{r}.z, a{r}_{m}); a{r}_{m} = fma(xv.w, w{r}.w, a{r}_{m});"
                                    for r in range(r_row)
                                )
                                if x_dtype == "bf16":
                                    x_load = (
                                        f"const uint4 xu = *(const device uint4*)(xp + {m} * K + k + {j * 8});\n"
                                        f"                        const float4 xv = {x_bf_op};"
                                    )
                                else:
                                    x_load = (
                                        f"const device {xr_t}* xr = (const device {xr_t}*)(xp + {m} * K + k + {j * 8});\n"
                                        f"                        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]);\n"
                                        f"                        const float4 xv = {x_swiz};"
                                    )
                                m_dots.append(f"""                    {{
                        {x_load}
                        {fma_ops}
                    }}""")
                            j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
                return w_loads + "\n" + sb_loads + "\n" + "\n".join(j_blocks)
            # f_u4f4 (exact FP32, or f_bfu4 non-bf16 fallback!)
            sb_loads = "\n".join(
                f"                const float sc{r} = float(sc[g{_rg(r)}]), bi{r} = float(bi[g{_rg(r)}]);"
                for r in range(r_row)
            )
            j_blocks = []
            for j in range(w_vec):
                for mask_expr, x_swiz in (
                    ("b{r} & uchar4(15)", "float4(x0.x, x0.z, x1.x, x1.z)"),
                    ("b{r} >> uchar4(4)", "float4(x0.y, x0.w, x1.y, x1.w)"),
                ):
                    deq = "\n".join(
                        f"                    const uchar4 b{r} = as_type<uchar4>(wq{r}[{j}]); const float4 w{r} = fma(float4({mask_expr.format(r=r)}), sc{r}, bi{r});"
                        for r in range(r_row)
                    )
                    m_dots = []
                    for m in range(m_val):
                        m_dots.append(f"""                    {{
                        const device {xr_t}* xr = (const device {xr_t}*)(xp + {m} * K + k + {j * 8});
                        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]);
                        const float4 xv = {x_swiz};
                        {' '.join(f'a{r}_{m} += dot(xv, w{r});' for r in range(r_row))}
                    }}""")
                    j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
            return w_loads + "\n" + sb_loads + "\n" + "\n".join(j_blocks)
        else:
            if mode == "h_acc":
                sb_loads = "\n".join(
                    f"                const float sf{r} = float(sc[g{_rg(r)}]); const half2 sc{r} = half2(half(sf{r} * 128.0f)); const half2 bi{r} = half2(half(fma(128.0f, sf{r}, float(bi[g{_rg(r)}]))));"
                    for r in range(r_row)
                )
                use_h = out_mode != "fp32"
                h_init = ("                half " + ", ".join(f"h{r}_{m} = 0.0h" for r in range(r_row) for m in range(m_val)) + ";\n") if use_h else ""
                j_blocks = []
                for j in range(w_vec):
                    deq = []
                    for r in range(r_row):
                        deq.append(f"""                    const uint32_t u{r} = wq{r}[{j}];
                    const half4 w{r} = half4(fma(as_type<half2>((u{r} & 0x00FF00FFu) | 0x48004800u) - half2(9.0h), sc{r}, bi{r}),
                                             fma(as_type<half2>(((u{r} >> 8) & 0x00FF00FFu) | 0x48004800u) - half2(9.0h), sc{r}, bi{r}));""")
                    m_dots = []
                    for m in range(m_val):
                        upd = (
                            ' '.join(f'h{r}_{m} += dot(xv, w{r});' for r in range(r_row))
                            if use_h
                            else ' '.join(f'a{r}_{m} += float(dot(xv, w{r}));' for r in range(r_row))
                        )
                        m_dots.append(f"""                    {{
                        const half4 x0 = half4(*(const device {xr_t}*)(xp + {m} * K + k + {j * 4}));
                        const half4 xv = half4(x0.x, x0.z, x0.y, x0.w);
                        {upd}
                    }}""")
                    j_blocks.append("                {\n" + "\n".join(deq) + "\n" + "\n".join(m_dots) + "\n                }")
                h_flush = ("\n                " + " ".join(f"a{r}_{m} += float(h{r}_{m});" for r in range(r_row) for m in range(m_val))) if use_h else ""
                return w_loads + "\n" + sb_loads + "\n" + h_init + "\n".join(j_blocks) + h_flush
            if mode == "h_u4h4":
                sb_loads = "\n".join(
                    f"                const half4 sc{r} = half4(half(sc[g{_rg(r)}])), bi{r} = half4(half(bi[g{_rg(r)}]));"
                    for r in range(r_row)
                )
                use_h = out_mode != "fp32"
                h_init = ("                half " + ", ".join(f"h{r}_{m} = 0.0h" for r in range(r_row) for m in range(m_val)) + ";\n") if use_h else ""
                j_blocks = []
                for j in range(w_vec):
                    deq = "\n".join(
                        f"                    const half4 w{r} = fma(half4(as_type<uchar4>(wq{r}[{j}])), sc{r}, bi{r});"
                        for r in range(r_row)
                    )
                    m_dots = []
                    for m in range(m_val):
                        upd = (
                            ' '.join(f'h{r}_{m} += dot(xv, w{r});' for r in range(r_row))
                            if use_h
                            else ' '.join(f'a{r}_{m} += float(dot(xv, w{r}));' for r in range(r_row))
                        )
                        m_dots.append(f"""                    {{
                        const half4 xv = half4(*(const device {xr_t}*)(xp + {m} * K + k + {j * 4}));
                        {upd}
                    }}""")
                    j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
                h_flush = ("\n                " + " ".join(f"a{r}_{m} += float(h{r}_{m});" for r in range(r_row) for m in range(m_val))) if use_h else ""
                return w_loads + "\n" + sb_loads + "\n" + h_init + "\n".join(j_blocks) + h_flush
            if mode == "f_bfu4":
                # C26 Apple7/G13 native-bf16 64-bit uint2 bit-shift unpack + direct FP32 FMA (-20% ALU ops!).
                # Identical FMA order for f16/f32 ensures 0-ULP bit-exact parity across bf16/f16/f32!
                sb_loads = "\n".join(
                    f"                const float sc{r} = float(sc[g{_rg(r)}]), bi{r} = float(bi[g{_rg(r)}]);"
                    for r in range(r_row)
                )
                j_blocks = []
                for j in range(w_vec):
                    deq = "\n".join(
                        f"                    const float4 w{r} = fma(float4(as_type<uchar4>(wq{r}[{j}])), sc{r}, bi{r});"
                        for r in range(r_row)
                    )
                    m_dots = []
                    for m in range(m_val):
                        fma_ops = " ".join(
                            f"a{r}_{m} = fma(x0, w{r}.x, a{r}_{m}); a{r}_{m} = fma(x1, w{r}.y, a{r}_{m}); "
                            f"a{r}_{m} = fma(x2, w{r}.z, a{r}_{m}); a{r}_{m} = fma(x3, w{r}.w, a{r}_{m});"
                            for r in range(r_row)
                        )
                        if x_dtype == "bf16":
                            x_load = (
                                f"const uint2 xu = *(const device uint2*)(xp + {m} * K + k + {j * 4});\n"
                                f"                        const float x0 = as_type<float>(xu.x << 16u);\n"
                                f"                        const float x1 = as_type<float>(xu.x & 0xFFFF0000u);\n"
                                f"                        const float x2 = as_type<float>(xu.y << 16u);\n"
                                f"                        const float x3 = as_type<float>(xu.y & 0xFFFF0000u);"
                            )
                        else:
                            x_load = (
                                f"const float4 xv = float4(*(const device {xr_t}*)(xp + {m} * K + k + {j * 4}));\n"
                                f"                        const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;"
                            )
                        m_dots.append(f"""                    {{
                        {x_load}
                        {fma_ops}
                    }}""")
                    j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
                return w_loads + "\n" + sb_loads + "\n" + "\n".join(j_blocks)
            sb_loads = "\n".join(
                f"                const float sc{r} = float(sc[g{_rg(r)}]), bi{r} = float(bi[g{_rg(r)}]);"
                for r in range(r_row)
            )
            j_blocks = []
            for j in range(w_vec):
                deq = "\n".join(
                    f"                    const float4 w{r} = fma(float4(as_type<uchar4>(wq{r}[{j}])), sc{r}, bi{r});"
                    for r in range(r_row)
                )
                m_dots = []
                for m in range(m_val):
                    m_dots.append(f"""                    {{
                        const float4 xv = float4(*(const device {xr_t}*)(xp + {m} * K + k + {j * 4}));
                        {' '.join(f'a{r}_{m} += dot(xv, w{r});' for r in range(r_row))}
                    }}""")
                j_blocks.append("                {\n" + deq + "\n" + "\n".join(m_dots) + "\n                }")
            return w_loads + "\n" + sb_loads + "\n" + "\n".join(j_blocks)

    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    dr_decls = "\n".join(
        f"            const int dr{r} = (out_row + {r} < N) ? {r} : 0;"
        for r in range(1, r_row)
    )
    body_fast = _emit_k_body(False)
    body_edge = _emit_k_body(True)

    if bmax_block_size > 0:
        assert out_mode == "fp32" and bits == 8
        assert bmax_block_size in (32, 64, 128)
        assert bmax_block_size >= tile_rows and (bmax_block_size % tile_rows) == 0
        r_tiles = bmax_block_size // tile_rows
        if r_tiles == 1:
            rt_open = f"    {{\n        const int out_row = int(blk) * {bmax_block_size} + grp * {r_row};"
            init_sg = "NEG_INF_F"
            rt_close = "    }"
        else:
            rt_open = (
                f"    #pragma clang loop unroll(disable)\n"
                f"    for (int rt = 0; rt < {r_tiles}; ++rt) {{\n"
                f"        const int out_row = int(blk) * {bmax_block_size} + rt * {tile_rows} + grp * {r_row};"
            )
            init_sg = "(rt == 0) ? NEG_INF_F : tg_bmax[m * G_TG + grp]"
            rt_close = "    }"

        red_bmax_lines = []
        for m in range(m_val):
            red_bmax_lines.append(f"            float sg_m{m} = (lane == 0) ? ({init_sg.replace('m *', f'{m} *')}) : NEG_INF_F;")
            for r in range(r_row):
                cond = f"if (out_row + {r} < N) " if r > 0 else ""
                red_bmax_lines.append(
                    f"            {{ const float v = {red_fn}(a{r}_{m}); if (lane == 0) {{ {cond}{{ out[{m} * N + out_row + {r}] = v; sg_m{m} = q8_bmax_merge(sg_m{m}, v); }} }} }}"
                )
            red_bmax_lines.append(f"            if (lane == 0) tg_bmax[{m} * G_TG + grp] = sg_m{m};")
        else_bmax_lines = "\n".join(
            f"            if (lane == 0) tg_bmax[{m} * G_TG + grp] = {init_sg.replace('m *', f'{m} *')};"
            for m in range(m_val)
        )
        return f"""
    constexpr int M = {m_val}, LANES = {lanes}, VPT = {vpt}, BLOCK = {block}, G_TG = {groups_per_tg};
    const int K = x_shape[1], N = weight_shape[0], Kg = scales_shape[1];
    const int Kw_v = weight_shape[1] >> {shift_w};
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & (LANES - 1);
    const int grp = tid / LANES;
    const uint blk = threadgroup_position_in_grid.x;
    const int n_blk = (N + {bmax_block_size - 1}) / {bmax_block_size};
    const float NEG_INF_F = as_type<float>(0xff800000u);

    threadgroup float tg_bmax[M * G_TG];
    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        const int Kw_u32 = weight_shape[1];
{rt_open}
            float sg_m[M];
            for (int m = 0; m < M; ++m) sg_m[m] = (lane == 0) ? ({init_sg}) : NEG_INF_F;
            for (int rr = 0; rr < {r_row}; ++rr) {{
                const int r_cur = out_row + rr;
                if (r_cur >= N) break;
                float acc_s[M];
                for (int m = 0; m < M; ++m) acc_s[m] = 0.0f;
                for (int p = lane; p < Kw_u32; p += LANES) {{
                    const uint word = weight[r_cur * Kw_u32 + p];
                    const int k0 = p * 4;
                    const int g = k0 >> 6;
                    const float sf = float(scales[r_cur * Kg + g]);
                    const float bf = float(biases[r_cur * Kg + g]);
                    for (int j = 0; j < 4; ++j) {{
                        const float wv_j = fma(float((word >> (j * 8)) & 255u), sf, bf);
                        for (int m = 0; m < M; ++m)
                            acc_s[m] = fma(float(x[m * K + k0 + j]), wv_j, acc_s[m]);
                    }}
                }}
                for (int m = 0; m < M; ++m) {{
                    const float v = {red_fn}(acc_s[m]);
                    if (lane == 0) {{
                        out[m * N + r_cur] = v;
                        sg_m[m] = q8_bmax_merge(sg_m[m], v);
                    }}
                }}
            }}
            if (lane == 0) {{
                for (int m = 0; m < M; ++m) tg_bmax[m * G_TG + grp] = sg_m[m];
            }}
{rt_close}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {{
            float bm = NEG_INF_F;
            for (int g_i = 0; g_i < G_TG; ++g_i) bm = q8_bmax_merge(bm, tg_bmax[tid * G_TG + g_i]);
            bmax[tid * n_blk + int(blk)] = bm;
        }}
        return;
    }}

    const device {x_t}* xp = x + lane * VPT;
{rt_open}
        if (out_row < N) {{
            const device {w_t}* wv = ((const device {w_t}*)weight) + out_row * Kw_v + lane;
            const device T_META* sc = scales + out_row * Kg;
            const device T_META* bi = biases + out_row * Kg;
            float {acc_decl};
            if (out_row + {r_row} <= N) {{
                for (int k = 0; k < K; k += BLOCK) {{
                    const int g = (k + lane * VPT) >> 6;
                    const int kw_v = k / VPT;
{body_fast}
                }}
            }} else {{
{dr_decls}
                for (int k = 0; k < K; k += BLOCK) {{
                    const int g = (k + lane * VPT) >> 6;
                    const int kw_v = k / VPT;
{body_edge}
                }}
            }}
{chr(10).join(red_bmax_lines)}
        }} else {{
{else_bmax_lines}
        }}
{rt_close}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {{
        float bm = NEG_INF_F;
        #pragma clang loop unroll(full)
        for (int g_i = 0; g_i < G_TG; ++g_i) bm = q8_bmax_merge(bm, tg_bmax[tid * G_TG + g_i]);
        bmax[tid * n_blk + int(blk)] = bm;
    }}
    """

    red_stores = []
    for m in range(m_val):
        for r in range(r_row):
            cond = f"if (out_row + {r} < N) " if r > 0 else ""
            red_stores.append(f"    {{ const float v = {red_fn}(a{r}_{m}); if (lane == 0) {{ {cond}{_st(f'{m} * N + out_row + {r}')} }} }}")

    return f"""
    constexpr int M = {m_val}, LANES = {lanes}, VPT = {vpt}, BLOCK = {block}, G_TG = {groups_per_tg};
    const int K = x_shape[1], N = weight_shape[0], Kg = scales_shape[1];
    const int Kw_v = weight_shape[1] >> {shift_w};
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & (LANES - 1);
    const int grp = tid / LANES;
    const int out_row = (int(threadgroup_position_in_grid.x) * G_TG + grp) * {r_row};
    if (out_row >= N) return;
{sc_decl}
    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        const int Kw_u32 = weight_shape[1];
        for (int rr = 0; rr < {r_row}; ++rr) {{
            const int r_cur = out_row + rr;
            if (r_cur >= N) break;
            float acc_s[M];
            for (int m = 0; m < M; ++m) acc_s[m] = 0.0f;
            for (int p = lane; p < Kw_u32; p += LANES) {{
                const uint word = weight[r_cur * Kw_u32 + p];
                const int k0 = p * {w_per_u32};
                const int g = k0 >> 6;
                const float sf = float(scales[r_cur * Kg + g]);
                const float bf = float(biases[r_cur * Kg + g]);
                for (int j = 0; j < {w_per_u32}; ++j) {{
                    const float wv_j = fma(float((word >> (j * {bit_sh})) & {bit_mask}u), sf, bf);
                    for (int m = 0; m < M; ++m)
                        acc_s[m] = fma(float(x[m * K + k0 + j]), wv_j, acc_s[m]);
                }}
            }}
            for (int m = 0; m < M; ++m) {{
                const float v = {red_fn}(acc_s[m]);
                if (lane == 0) {_st('m * N + r_cur')}
            }}
        }}
        return;
    }}

    const device {w_t}* wv = ((const device {w_t}*)weight) + out_row * Kw_v + lane;
    const device T_META* sc = scales + out_row * Kg;
    const device T_META* bi = biases + out_row * Kg;
    const device {x_t}* xp = x + lane * VPT;

    float {acc_decl};
    if (out_row + {r_row} <= N) {{
        for (int k = 0; k < K; k += BLOCK) {{
            const int g = (k + lane * VPT) >> 6;
            const int kw_v = k / VPT;
{body_fast}
        }}
    }} else {{
{dr_decls}
        for (int k = 0; k < K; k += BLOCK) {{
            const int g = (k + lane * VPT) >> 6;
            const int kw_v = k / VPT;
{body_edge}
        }}
    }}

{chr(10).join(red_stores)}
    """


def _make_w21_m8_mma_source(
    *,
    bits: int,
    variant: str,
    out_mode: str,
    x_dtype: str,
) -> str:
    """Build Wave 21 (`W21-M8-MMA`) skinny `BM=8` hardware `simdgroup_half8x8` (`M=1..8`, native `fp16`/`bf16`)."""
    assert bits in (4, 8)
    assert out_mode in ("bf16", "crelu2_bf16", "crelu2_fp16", "bf16_add")
    bn, bk, nsg, pad, unpack = _w21_m8_mma_spec(variant)
    tg_threads = nsg * 32
    tn = bn // (nsg * 8)
    as_stride = bk + pad
    bs_stride = bk + pad
    as_elems = 8 * as_stride
    bs_elems = bn * bs_stride
    cs_stride = bn + 4
    sram_u4 = (max((as_elems + bs_elems) * 2, 8 * cs_stride * 4) + 15) // 16
    sc_decl = "    const float clamp_sc = clamp_scale[0];\n" if out_mode in ("crelu2_bf16", "crelu2_fp16") else ""
    w_per_u32 = 8 if bits == 4 else 4
    bit_mask = 15 if bits == 4 else 255
    bit_sh = 4 if bits == 4 else 8

    def _ep(e: str) -> str:
        if out_mode == "crelu2_bf16":
            return f"apply_crelu2_bf16({e}, clamp_sc)"
        if out_mode == "crelu2_fp16":
            return f"apply_crelu2_fp16({e}, clamp_sc)"
        if out_mode == "bf16_add":
            return f"bfloat(float(bfloat({e})) + float(residual[idx]))"
        return f"bfloat({e})"

    a_chunks_per_row = bk // 8
    a_max_chunks = 8 * a_chunks_per_row
    z_iters = (a_max_chunks + tg_threads - 1) // tg_threads

    if x_dtype == "f16":
        x_ld = """const device half4* xp4 = (const device half4*)(x + am * K + k + ak);
                    const half4 x0 = xp4[0], x1 = xp4[1];"""
    else:
        x_ld = """const device metal::vec<bfloat, 4>* xp4 = (const device metal::vec<bfloat, 4>*)(x + am * K + k + ak);
                    const half4 x0 = half4(float4(xp4[0])), x1 = half4(float4(xp4[1]));"""

    if bits == 4 and unpack == "u4h4":
        a_st = """threadgroup half4* ad4 = (threadgroup half4*)(As + am * AS_STRIDE + ak);
                    ad4[0] = half4(x0.x, x0.z, x1.x, x1.z);
                    ad4[1] = half4(x0.y, x0.w, x1.y, x1.w);"""
    elif bits == 4:
        a_st = """threadgroup half4* ad4 = (threadgroup half4*)(As + am * AS_STRIDE + ak);
                    ad4[0] = half4(x0.x, x1.x, x0.y, x1.y);
                    ad4[1] = half4(x0.z, x1.z, x0.w, x1.w);"""
    elif bits == 8 and unpack == "u4h4":
        a_st = """threadgroup half4* ad4 = (threadgroup half4*)(As + am * AS_STRIDE + ak);
                    ad4[0] = x0;
                    ad4[1] = x1;"""
    else:
        a_st = """threadgroup half4* ad4 = (threadgroup half4*)(As + am * AS_STRIDE + ak);
                    ad4[0] = half4(x0.x, x0.z, x0.y, x0.w);
                    ad4[1] = half4(x1.x, x1.z, x1.y, x1.w);"""

    z_loops = []
    for it in range(z_iters):
        idx_e = "tid" if it == 0 else f"(tid + {it * tg_threads}u)"
        z_loops.append(f"""    {{
        const uint ai = {idx_e};
        if (ai < {a_max_chunks}u) {{
            const uint am = ai / {a_chunks_per_row}u;
            if (am >= M) {{
                const uint ak = (ai % {a_chunks_per_row}u) << 3;
                threadgroup half4* ad4 = (threadgroup half4*)(As + am * AS_STRIDE + ak);
                ad4[0] = half4(0.0h);
                ad4[1] = half4(0.0h);
            }}
        }}
    }}""")

    a_loads = []
    for it in range(z_iters):
        idx_e = "tid" if it == 0 else f"(tid + {it * tg_threads}u)"
        a_loads.append(f"""            {{
                const uint ai = {idx_e};
                if (ai < M * {a_chunks_per_row}u) {{
                    const uint am = ai / {a_chunks_per_row}u;
                    const uint ak = (ai % {a_chunks_per_row}u) << 3;
                    {x_ld}
                    {a_st}
                }}
            }}""")

    if bits == 4:
        b_chunks = bn * (bk // 32)
        b_iters = b_chunks // tg_threads
        b_cols = bk // 32
        elem_c = 32
        if unpack == "z3c00":
            b_core = """                const uint4 wv = ((const device uint4*)(weight + gr * Kw + (k >> 3)))[bc];
                const uint g = (k + bc * 32u) >> 6;
                const float s0 = float(scales[gr * Kg + g]);
                const float s16 = s0 * 16.0f;
                const half2 sc2 = half2(half(s16));
                const half2 bi2 = half2(half(float(biases[gr * Kg + g]) - s16));
                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 32u);
                #pragma clang loop unroll(full)
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t w0 = wv[wj];
                    const half2 q0 = fma(as_type<half2>(((w0 << 6) & 0x03C003C0u) | 0x3C003C00u), sc2, bi2);
                    const half2 q1 = fma(as_type<half2>(((w0 << 2) & 0x03C003C0u) | 0x3C003C00u), sc2, bi2);
                    const half2 q2 = fma(as_type<half2>(((w0 >> 2) & 0x03C003C0u) | 0x3C003C00u), sc2, bi2);
                    const half2 q3 = fma(as_type<half2>(((w0 >> 6) & 0x03C003C0u) | 0x3C003C00u), sc2, bi2);
                    bd[2 * wj + 0] = half4(q0, q1);
                    bd[2 * wj + 1] = half4(q2, q3);
                }"""
        else:
            b_core = """                const uint4 wv = ((const device uint4*)(weight + gr * Kw + (k >> 3)))[bc];
                const uint g = (k + bc * 32u) >> 6;
                const half4 sc4 = half4(half(scales[gr * Kg + g]));
                const half4 bi4 = half4(half(biases[gr * Kg + g]));
                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 32u);
                #pragma clang loop unroll(full)
                for (int wj = 0; wj < 4; ++wj) {
                    const uchar4 b0 = as_type<uchar4>(wv[wj]);
                    bd[2 * wj + 0] = fma(half4(b0 & uchar4(15)), sc4, bi4);
                    bd[2 * wj + 1] = fma(half4(b0 >> uchar4(4)), sc4, bi4);
                }"""
        b_zero = "                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 32u); for (int z = 0; z < 8; ++z) bd[z] = half4(0.0h);"
    else:
        b_chunks = bn * (bk // 16)
        b_iters = b_chunks // tg_threads
        b_cols = bk // 16
        elem_c = 16
        if unpack == "z3c00":
            b_core = """                const uint4 wv = ((const device uint4*)(weight + gr * Kw + (k >> 2)))[bc];
                const uint g = (k + bc * 16u) >> 6;
                const float s0 = float(scales[gr * Kg + g]);
                const float s256 = s0 * 256.0f;
                const half2 sc2 = half2(half(s256));
                const half2 bi2 = half2(half(float(biases[gr * Kg + g]) - s256));
                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 16u);
                #pragma clang loop unroll(full)
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t w0 = wv[wj];
                    const half2 q0 = fma(as_type<half2>(((w0 << 2) & 0x03FC03FCu) | 0x3C003C00u), sc2, bi2);
                    const half2 q1 = fma(as_type<half2>(((w0 >> 6) & 0x03FC03FCu) | 0x3C003C00u), sc2, bi2);
                    bd[wj] = half4(q0, q1);
                }"""
        else:
            b_core = """                const uint4 wv = ((const device uint4*)(weight + gr * Kw + (k >> 2)))[bc];
                const uint g = (k + bc * 16u) >> 6;
                const half4 sc4 = half4(half(scales[gr * Kg + g]));
                const half4 bi4 = half4(half(biases[gr * Kg + g]));
                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 16u);
                #pragma clang loop unroll(full)
                for (int wj = 0; wj < 4; ++wj) {
                    bd[wj] = fma(half4(as_type<uchar4>(wv[wj])), sc4, bi4);
                }"""
        b_zero = "                threadgroup half4* bd = (threadgroup half4*)(Bs + br * BS_STRIDE + bc * 16u); for (int z = 0; z < 4; ++z) bd[z] = half4(0.0h);"

    def _emit_b(safe_n: bool) -> str:
        lines = []
        for it in range(b_iters):
            idx_e = "tid" if it == 0 else f"(tid + {it * tg_threads}u)"
            if safe_n:
                inner = f"if (gr < N) {{\n{b_core}\n                }} else {{\n{b_zero}\n                }}"
            else:
                inner = b_core
            lines.append(f"""            {{
                const uint bi_idx = {idx_e};
                const uint br = bi_idx / {b_cols}u;
                const uint bc = bi_idx % {b_cols}u;
                const uint gr = n0 + br;
                {inner}
            }}""")
        return "\n".join(lines)

    e_total = 8 * bn
    e_iters = (e_total + tg_threads - 1) // tg_threads
    e_loops = []
    for it in range(e_iters):
        idx_e = "tid" if it == 0 else f"(tid + {it * tg_threads}u)"
        e_loops.append(f"""    {{
        const uint ei = {idx_e};
        if (ei < M * {bn}u) {{
            const uint er = ei / {bn}u;
            const uint ec = ei % {bn}u;
            if (n0 + ec < N) {{
                const uint idx = er * N + n0 + ec;
                const float val = Cs[er * CS_STRIDE + ec];
                out[idx] = {_ep('val')};
            }}
        }}
    }}""")

    return f"""
    constexpr uint BN = {bn}u, BK = {bk}u, AS_STRIDE = {as_stride}u, BS_STRIDE = {bs_stride}u, CS_STRIDE = {cs_stride}u;
    const uint M = x_shape[0], K = x_shape[1], N = weight_shape[0], Kw = weight_shape[1], Kg = scales_shape[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint n0 = threadgroup_position_in_grid.x * BN;
{sc_decl}
    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        for (uint ei = tid; ei < M * BN; ei += {tg_threads}u) {{
            const uint er = ei / BN;
            const uint ec = ei % BN;
            const uint gr = n0 + ec;
            if (gr < N) {{
                float acc_s = 0.0f;
                for (uint p = 0u; p < Kw; ++p) {{
                    const uint word = weight[gr * Kw + p];
                    const uint k0 = p * {w_per_u32}u;
                    const uint g = k0 >> 6;
                    const float sf = float(scales[gr * Kg + g]);
                    const float bf = float(biases[gr * Kg + g]);
                    for (uint j = 0u; j < {w_per_u32}u; ++j) {{
                        const float wv_j = fma(float((word >> (j * {bit_sh}u)) & {bit_mask}u), sf, bf);
                        acc_s = fma(float(x[er * K + k0 + j]), wv_j, acc_s);
                    }}
                }}
                const uint idx = er * N + gr;
                out[idx] = {_ep('acc_s')};
            }}
        }}
        return;
    }}

    threadgroup uint4 sram[{sram_u4}];
    threadgroup half* As = (threadgroup half*)sram;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram;

    simdgroup_float8x8 acc[{tn}];
    #pragma clang loop unroll(full)
    for (int j = 0; j < {tn}; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

{chr(10).join(z_loops)}

    if (n0 + BN <= N) {{
        for (uint k = 0u; k < K; k += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(a_loads)}
{_emit_b(False)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {{
                simdgroup_half8x8 a_frag;
                simdgroup_load(a_frag, As + kk, AS_STRIDE);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {tn}; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, Bs + (sg * {tn * 8}u + uint(j * 8)) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[j], a_frag, b_frag, acc[j]);
                }}
            }}
        }}
    }} else {{
        for (uint k = 0u; k < K; k += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(a_loads)}
{_emit_b(True)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {{
                simdgroup_half8x8 a_frag;
                simdgroup_load(a_frag, As + kk, AS_STRIDE);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {tn}; ++j) {{
                    simdgroup_half8x8 b_frag;
                    simdgroup_load(b_frag, Bs + (sg * {tn * 8}u + uint(j * 8)) * BS_STRIDE + kk, BS_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[j], a_frag, b_frag, acc[j]);
                }}
            }}
        }}
    }}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int j = 0; j < {tn}; ++j) {{
        simdgroup_store(acc[j], Cs + sg * {tn * 8}u + uint(j * 8), CS_STRIDE);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(e_loops)}
    """


def _get_w21_rxw_q_kernel(
    *, bits: int, m_val: int, variant: str, out_mode: str, x_dtype: str
) -> Any:
    kname = f"m1max_w21_rxw_q{bits}_{variant}_{out_mode}_m{m_val}_x{x_dtype}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["x", "weight", "scales", "biases"]
        if out_mode in ("crelu2_bf16", "crelu2_fp16"):
            in_names.append("clamp_scale")
        elif out_mode == "bf16_add":
            in_names.append("residual")
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out"],
            source=_make_w21_rxw_q_source(
                bits=bits, m_val=m_val, variant=variant, out_mode=out_mode, x_dtype=x_dtype
            ),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def _get_w21_predeq_q_kernel(
    *,
    bits: int,
    m_val: int,
    variant: str,
    out_mode: str,
    x_dtype: str,
    tg_size: int | None = None,
    bmax_block_size: int = 0,
) -> Any:
    _, _, def_tg, _, _ = _w21_predeq_spec(variant)
    eff_tg = def_tg if tg_size is None else tg_size
    bm_tag = f"_bm{bmax_block_size}" if bmax_block_size > 0 else ""
    kname = f"m1max_w21_pre_q{bits}_{variant}_{out_mode}_m{m_val}_t{eff_tg}_x{x_dtype}{bm_tag}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["x", "weight", "scales", "biases"]
        if out_mode in ("crelu2_bf16", "crelu2_fp16"):
            in_names.append("clamp_scale")
        elif out_mode == "bf16_add":
            in_names.append("residual")
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out", "bmax"] if bmax_block_size > 0 else ["out"],
            source=_make_w21_predeq_q_source(
                bits=bits,
                m_val=m_val,
                variant=variant,
                out_mode=out_mode,
                x_dtype=x_dtype,
                tg_size=eff_tg,
                bmax_block_size=bmax_block_size,
            ),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def _get_w21_m8_mma_kernel(
    *, bits: int, variant: str, out_mode: str, x_dtype: str
) -> Any:
    kname = f"m1max_w21_m8_q{bits}_{variant}_{out_mode}_x{x_dtype}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["x", "weight", "scales", "biases"]
        if out_mode in ("crelu2_bf16", "crelu2_fp16"):
            in_names.append("clamp_scale")
        elif out_mode == "bf16_add":
            in_names.append("residual")
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out"],
            source=_make_w21_m8_mma_source(
                bits=bits, variant=variant, out_mode=out_mode, x_dtype=x_dtype
            ),
            header="#include <metal_simdgroup_matrix>\n" + _Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def _get_w12_multirow_q_plan(
    *,
    bits: int,
    variant: str,
    out_mode: str,
    m_rows: int,
    n_out: int,
    k_in: int = 0,
    scales_dtype: Any,
    x_dtype: Any = _MX_BF16,
) -> tuple[Any, Any, tuple[int, int, int], tuple[int, int, int], list[tuple[int, int]], list[Any]]:
    kb = _w12_cache_kb(variant, bits, n_out, k_in)
    x_tag = "f16" if (x_dtype == _MX_F16 and variant in _NATIVE_F16_TRUNK_DECODE_SET) else "bf16"
    ckey = (bits, variant, out_mode, m_rows, n_out, kb, scales_dtype, x_tag)
    plan = _W12_DISPATCH_CACHE.get(ckey)
    if plan is not None:
        return plan
    if variant in _W21_TRUNK_DECODE_SET:
        if kb >= 1:
            odt = _OUT_DT_F16 if out_mode == "crelu2_fp16" else _OUT_DT_BF16
            if variant in _W21_RXW_DECODE_SET:
                _, _, rpsg, nsg, _ = _w21_rxw_spec(variant)
                kernel = _get_w21_rxw_q_kernel(
                    bits=bits, m_val=m_rows, variant=variant, out_mode=out_mode, x_dtype=x_tag
                )
                gy = (n_out // (rpsg * nsg)) * nsg
                plan = (kernel, _TEMPLATE_T_META[scales_dtype], (32, gy, 1), (32, nsg, 1), [(m_rows, n_out)], odt)
            elif variant in _W21_PREDEQ_DECODE_SET:
                lanes, r_row, def_tg, _, _ = _w21_predeq_spec(variant)
                kernel = _get_w21_predeq_q_kernel(
                    bits=bits, m_val=m_rows, variant=variant, out_mode=out_mode, x_dtype=x_tag, tg_size=def_tg
                )
                rows_per_tg = (def_tg // lanes) * r_row
                n_tgs = (n_out + rows_per_tg - 1) // rows_per_tg
                tg_t = _TG_128 if def_tg == 128 else _TG_256
                plan = (kernel, _TEMPLATE_T_META[scales_dtype], (n_tgs * def_tg, 1, 1), tg_t, [(m_rows, n_out)], odt)
            else:
                bn, _, nsg, _, _ = _w21_m8_mma_spec(variant)
                kernel = _get_w21_m8_mma_kernel(
                    bits=bits, variant=variant, out_mode=out_mode, x_dtype=x_tag
                )
                tg = nsg * 32
                n_tgs = (n_out + bn - 1) // bn
                plan = (kernel, _TEMPLATE_T_META[scales_dtype], (n_tgs * tg, 1, 1), (tg, 1, 1), [(m_rows, n_out)], odt)
            _W12_DISPATCH_CACHE[ckey] = plan
            return plan
        fb_variant = "r2_fpre_u2" if bits == 4 else "r4_qdot"
        fb_out_mode = "crelu2_bf16" if out_mode == "crelu2_fp16" else out_mode
        plan = _get_w12_multirow_q_plan(
            bits=bits, variant=fb_variant, out_mode=fb_out_mode,
            m_rows=m_rows, n_out=n_out, k_in=k_in, scales_dtype=scales_dtype, x_dtype=_MX_BF16,
        )
        _W12_DISPATCH_CACHE[ckey] = plan
        return plan
    if variant in _W16_TRUNK_DECODE_SET:
        rpsg, nsg, _, want_u4, force_vpt, _ = _w16_m1_spec(variant)
        kw_est = k_in >> (3 if bits == 4 else 2)
        if (n_out % (rpsg * nsg)) == 0 and (n_out * kw_est) < 0x7FFF_0000 and kb >= 1:
            u4_2h = bool(want_u4 and bits == 4 and kb >= 3)
            vpt = force_vpt if force_vpt is not None else (16 if (u4_2h or kb >= 2) else 8)
            kernel = _get_w16_m1_q_kernel(
                bits=bits, m_val=m_rows, variant=variant, out_mode=out_mode,
                vpt=vpt, u4_2h=u4_2h, x_is_fp32=False, x_dtype=x_tag,
            )
            gy = (n_out // (rpsg * nsg)) * nsg
            odt = _OUT_DT_F16 if out_mode == "crelu2_fp16" else _OUT_DT_BF16
            plan = (kernel, _TEMPLATE_T_META[scales_dtype], (32, gy, 1), (32, nsg, 1), [(m_rows, n_out)], odt)
            _W12_DISPATCH_CACHE[ckey] = plan
            return plan
        # Non-multiple odd-N or K<256 / K%256!=0 cleanly delegates to exact W12/W15 arbitrary-(N,K64) kernel!
        fb_variant = "r2_fpre_u2" if (bits == 4 and rpsg == 2) else ("r2_fpre" if rpsg == 2 else "r4_qdot")
        fb_out_mode = "crelu2_bf16" if out_mode == "crelu2_fp16" else out_mode
        plan = _get_w12_multirow_q_plan(
            bits=bits, variant=fb_variant, out_mode=fb_out_mode,
            m_rows=m_rows, n_out=n_out, k_in=k_in, scales_dtype=scales_dtype, x_dtype=_MX_BF16,
        )
        _W12_DISPATCH_CACHE[ckey] = plan
        return plan
    if variant in _W14_TRUNK_DECODE_SET:
        bn, bk = (32, 128) if variant == "m8n32_k128" else (64, 64)
        kname = f"m1max_w14_q{bits}_{variant}_{out_mode}"
        kernel = _Q8_KERNEL_CACHE.get(kname)
        if kernel is None:
            in_names = ["x", "weight", "scales", "biases"]
            if out_mode == "crelu2_bf16":
                in_names.append("clamp_scale")
            elif out_mode == "bf16_add":
                in_names.append("residual")
            kernel = mx.fast.metal_kernel(
                name=kname,
                input_names=in_names,
                output_names=["out"],
                source=_make_w14_m8_decode_mma_source(
                    bn=bn, bk=bk, bits=bits, out_mode=out_mode, x_is_fp32=False
                ),
                header=_Q8_PREFILL_MMA_HEADER,
            )
            _Q8_KERNEL_CACHE[kname] = kernel
        grid = (((n_out + bn - 1) // bn) * 128, 1, 1)
        plan = (kernel, _EMPTY_TPL, grid, _TG_128, [(m_rows, n_out)], _OUT_DT_BF16)
        _W12_DISPATCH_CACHE[ckey] = plan
        return plan

    lanes, r_row, _ = _w12_multirow_spec(bits=bits, variant=variant)
    kname = f"m1max_w12_q{bits}_{variant}_{out_mode}_m{m_rows}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["x", "weight", "scales", "biases"]
        if out_mode == "crelu2_bf16":
            in_names.append("clamp_scale")
        elif out_mode == "bf16_add":
            in_names.append("residual")
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out"],
            source=_make_w12_multirow_q_source(
                bits=bits, m_val=m_rows, variant=variant, out_mode=out_mode
            ),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    n_groups = (n_out + r_row - 1) // r_row
    grid = (_pad_grid_x(n_groups * lanes, 128), 1, 1)
    plan = (kernel, _TEMPLATE_T_META[scales_dtype], grid, _TG_128, [(m_rows, n_out)], _OUT_DT_BF16)
    _W12_DISPATCH_CACHE[ckey] = plan
    return plan


def _dispatch_w12_multirow_q_metal(
    x_2d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    variant: str,
    out_mode: str = "bf16",
    extra_inputs: list[mx.array] | None = None,
) -> mx.array:
    m_rows = x_2d.shape[0]
    k_in = x_2d.shape[1]
    n_out = weight.shape[0]
    x_in = x_2d
    if x_2d.dtype == _MX_F16:
        if variant in _W21_TRUNK_DECODE_SET:
            if not _w21_can_dispatch(bits, variant, n_out, k_in):
                x_in = x_2d.astype(_MX_BF16)
        elif variant in _W16_TRUNK_DECODE_SET:
            rpsg, nsg, _, _, _, _ = _w16_m1_spec(variant)
            kw_est = k_in >> (3 if bits == 4 else 2)
            if not ((n_out % (rpsg * nsg)) == 0 and (n_out * kw_est) < 0x7FFF_0000 and _w16_k_bucket(k_in) >= 1):
                x_in = x_2d.astype(_MX_BF16)
        else:
            x_in = x_2d.astype(_MX_BF16)
    kernel, tpl, grid, tg, osh, odt = _get_w12_multirow_q_plan(
        bits=bits, variant=variant, out_mode=out_mode,
        m_rows=m_rows, n_out=n_out, k_in=k_in, scales_dtype=scales.dtype, x_dtype=x_in.dtype,
    )
    inputs = [x_in, weight, scales, biases] if extra_inputs is None else [x_in, weight, scales, biases, *extra_inputs]
    (out_2d,) = kernel(
        inputs=inputs,
        template=tpl,
        grid=grid,
        threadgroup=tg,
        output_shapes=osh,
        output_dtypes=odt,
    )
    if out_mode == "crelu2_fp16" and out_2d.dtype != _MX_F16:
        return out_2d.astype(_MX_F16)
    return out_2d


def skinny_q4_gemv(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bias: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = 4,
    variant: str = "r4_fpre",
    force_custom_m1: bool = True,
    prefill_mma_min_rows: int | None = None,
    prefill_mma_variant: str = "k32_p0_cs",
) -> mx.array:
    """Wave 12 (`W12-D1`) zero-barrier 128B-coalesced multi-row `Q4`/`Q8`(gs=64) BF16-out GEMV (`M=1..8`).

    Targets ALL 88 Track 2B `Q4` layers (`32` `gdp_wqkv_gate [18432,3072]`, `28` `shared_w1`,
    `28` `shared_w2`) and big `Q8` trunk matrices (`gdp.o_proj`, `dense_w1/w2`) at `M=1..6`,
    extending Wave 10's proven G13 `r4_qdot` (`331/296 GB/s`) with 1x pre-dequantized weights
    (`"r4_fpre"`, `"r4_hpre"`, `"r2_hpre"`, `"r4_qdot"`, `"r2_qdot"`). Cleanly falls back to
    `q8_prefill_mma` (when `prefill_mma_min_rows` is set) or `mx.quantized_matmul`.
    """
    if variant not in _W12_TRUNK_DECODE_SET:
        raise ValueError(
            f"Unsupported W12/W14/W15/W16/W17/W18/W21 decode variant={variant!r}; expected {W12_TRUNK_DECODE_VARIANTS + W14_TRUNK_DECODE_VARIANTS + W15_TRUNK_DECODE_VARIANTS + W16_TRUNK_DECODE_VARIANTS + W17_TRUNK_DECODE_VARIANTS + W18_TRUNK_DECODE_VARIANTS + W21_TRUNK_DECODE_VARIANTS}"
        )
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight, got {weight.shape}")
    n_out = weight.shape[0]
    k_in = x.shape[-1]
    lead_shape = x.shape[:-1]
    out_shape = (*lead_shape, n_out)
    m_rows = _fast_m_rows(x)
    if m_rows == 0 or n_out == 0 or k_in == 0:
        out = mx.zeros(out_shape, dtype=x.dtype)
        return (out + bias) if bias is not None else out

    if (
        prefill_mma_min_rows is not None
        and m_rows >= prefill_mma_min_rows
        and x.dtype in _VALID_X_DECODE_DTYPES
        and mx.default_device() == _MX_GPU
        and _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
    ):
        return q8_prefill_mma(
            x, weight, scales, biases,
            bias=bias, group_size=group_size, bits=bits, variant=prefill_mma_variant,
        )

    if (
        x.dtype not in _VALID_X_DECODE_DTYPES
        or m_rows > MAX_SKINNY_Q8_M
        or (m_rows == 1 and not force_custom_m1)
        or x.nbytes <= 64
        or weight.nbytes <= 64
        or scales.nbytes <= 64
        or not _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
        or mx.default_device() != _MX_GPU
    ):
        out = _qmm_safe(
            x, weight, scales, biases,
            transpose=True, group_size=group_size, bits=bits, mode="affine",
        )
        return (out + bias) if bias is not None else out

    x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
    out_2d = _dispatch_w12_multirow_q_metal(
        x_2d, weight, scales, biases, bits=bits, variant=variant, out_mode="bf16"
    )
    out = out_2d if x.ndim == 2 else out_2d.reshape(out_shape)
    return (out + bias) if bias is not None else out


def _make_w12_q_bf16_dual_source(*, bits: int, m_val: int, variant: str) -> str:
    """Build Wave 12 (`W12-D1`) 1-dispatch hybrid-precision `Q4/Q8(gs=64) + BF16` dual GEMV.

    Fuses `wqkv_gate` (`Q4` or `Q8` `[18432, 3072]`) + `w_decay_beta` (exact `BF16` `[96, 3072]`)
    into ONE Metal dispatch (-32 dispatches/cycle across all 32 GDP layers, 0 precision loss on
    `w_decay_beta`, 0 threadgroup divergence on NemoChonk shapes, arbitrary odd N_q/N_b safe!).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    lanes, r_row, mode = _w12_multirow_spec(bits=bits, variant=variant)
    lane_mask = lanes - 1
    reduce_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "reduce_32lane"}[lanes]

    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    reduces = "\n".join(
        f"        a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
    )

    def _stores(out_name: str, row_e: str, n_e: str) -> str:
        ls = []
        for r in range(r_row):
            wr = " ".join(
                f"{out_name}[{'' if m == 0 else f'size_t({m}) * size_t({n_e}) + '}size_t({row_e} + {r}u)] = bfloat(a{r}_{m});"
                for m in range(m_val)
            )
            ls.append(f"            {wr}" if r == 0 else f"            if ({row_e} + {r}u < {n_e}) {{ {wr} }}")
        return "\n".join(ls)

    # Scalar unaligned fallback for BOTH branches
    if bits == 4:
        sc_q_w = """                    const uint word = weight_q[size_t(r_cur) * size_t(K64 * 8u) + size_t(p)];
                    const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                    const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                    const uint k0 = p * 8u;
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wv_j = fma(float((word >> (j * 4u)) & 15u), sc_f, bi_f);
                        for (uint m = 0u; m < M_VAL; ++m)
                            acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                    }"""
        sc_q_lim = "K64 * 8u"
    else:
        sc_q_w = """                    const uint word = weight_q[size_t(r_cur) * size_t(K64 * 16u) + size_t(p)];
                    const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                    const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                    const uint k0 = p * 4u;
                    for (uint j = 0u; j < 4u; ++j) {
                        const float wv_j = fma(float((word >> (j * 8u)) & 255u), sc_f, bi_f);
                        for (uint m = 0u; m < M_VAL; ++m)
                            acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                    }"""
        sc_q_lim = "K64 * 16u"

    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight_q) | reinterpret_cast<ulong>(weight_b)) & 15ul) != 0ul) {{
        constexpr uint M_VAL = {m_val}u;
        const uint K = K64 * 64u;
        if (grp < q_groups) {{
            const uint row0 = grp * {r_row}u;
            for (uint rr = 0u; rr < {r_row}u; ++rr) {{
                const uint r_cur = row0 + rr;
                if (r_cur >= N_q) break;
                float acc_s[M_VAL];
                for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
                for (uint p = lane; p < ({sc_q_lim}); p += {lanes}u) {{
{sc_q_w}
                }}
                for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
                if (lane == 0u) for (uint m = 0u; m < M_VAL; ++m) out_q[size_t(m) * size_t(N_q) + size_t(r_cur)] = bfloat(acc_s[m]);
            }}
        }} else {{
            const uint rb0 = (grp - q_groups) * {r_row}u;
            for (uint rr = 0u; rr < {r_row}u; ++rr) {{
                const uint r_cur = rb0 + rr;
                if (r_cur >= N_b) break;
                float acc_s[M_VAL];
                for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
                for (uint k = lane; k < K; k += {lanes}u) {{
                    const float wv_k = float(weight_b[size_t(r_cur) * size_t(K) + size_t(k)]);
                    for (uint m = 0u; m < M_VAL; ++m)
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k)]), wv_k, acc_s[m]);
                }}
                for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
                if (lane == 0u) for (uint m = 0u; m < M_VAL; ++m) out_b[size_t(m) * size_t(N_b) + size_t(r_cur)] = bfloat(acc_s[m]);
            }}
        }}
        return;
    }}"""

    # Build Q4/Q8 branch body
    if bits == 4:
        w_type, k_mult, g_shift = "uchar4", 8, 3
        if mode in ("fpre", "hpre"):
            vt = "half4" if mode == "hpre" else "float4"
            st = "half" if mode == "hpre" else "float"
            def _qloads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"""                const uchar4 wq{r} = wv[p{rw}];
                const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);
                const {vt} wl{r} = fma({vt}(wq{r} & uchar4(15)), s{r}, b{r});
                const {vt} wh{r} = fma({vt}(wq{r} >> uchar4(4)), s{r}, b{r});""")
                return "\n".join(ls)
            if mode == "hpre":
                q_mblocks = "\n".join(
                    f"""                {{
                    const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                    const half4 e0 = half4(float(a.lo.x), float(a.lo.z), float(a.hi.x), float(a.hi.z));
                    const half4 o0 = half4(float(a.lo.y), float(a.lo.w), float(a.hi.y), float(a.hi.w));
{chr(10).join(f'                    a{r}_{m} += float(dot(e0, wl{r}) + dot(o0, wh{r}));' for r in range(r_row))}
                }}"""
                    for m in range(m_val)
                )
            else:
                q_mblocks = "\n".join(
                    f"""                {{
                    const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z);
                    const float4 o0 = float4(v0.y, v0.w, v1.y, v1.w);
{chr(10).join(f'                    a{r}_{m} += dot(e0, wl{r}) + dot(o0, wh{r});' for r in range(r_row))}
                }}"""
                    for m in range(m_val)
                )
        else:
            def _qloads(edge: bool) -> str:
                return "\n".join(
                    f"                const uchar4 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const float s{r} = float(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = float(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
            q_mblocks = "\n".join(
                f"""                {{
                    const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z);
                    const float4 o0 = float4(v0.y, v0.w, v1.y, v1.w);
                    const float4 t = v0 + v1; const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                    a{r}_{m} = fma(s{r}, dot(e0, float4(wq{r} & uchar4(15))) + dot(o0, float4(wq{r} >> uchar4(4))), fma(b{r}, sx, a{r}_{m}));' for r in range(r_row))}
                }}"""
                for m in range(m_val)
            )
    else:
        w_type = "u8x8" if r_row == 4 else "u8x16"
        k_mult = 8 if r_row == 4 else 4
        g_shift = 3 if r_row == 4 else 2
        n_q = 2 if r_row == 4 else 4
        if mode in ("fpre", "hpre"):
            vt = "half4" if mode == "hpre" else "float4"
            st = "half" if mode == "hpre" else "float"
            def _qloads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"                const {w_type} wq{r} = wv[p{rw}]; const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);")
                    for qi in range(n_q):
                        ls.append(f"                const {vt} w{r}_{qi} = fma({vt}(wq{r}.q{qi}), s{r}, b{r});")
                return "\n".join(ls)
            if r_row == 4:
                cvt = "const half4 v0 = half4(float4(a.lo)), v1 = half4(float4(a.hi));" if mode == "hpre" else "const float4 v0 = float4(a.lo), v1 = float4(a.hi);"
                co, cc = ("float(", ")") if mode == "hpre" else ("", "")
                q_mblocks = "\n".join(
                    f"""                {{
                    const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                    {cvt}
{chr(10).join(f'                    a{r}_{m} += {co}dot(v0, w{r}_0) + dot(v1, w{r}_1){cc};' for r in range(4))}
                }}"""
                    for m in range(m_val)
                )
            else:
                cvt = "const half4 v0 = half4(float4(a0.lo)), v1 = half4(float4(a0.hi)), v2 = half4(float4(a1.lo)), v3 = half4(float4(a1.hi));" if mode == "hpre" else "const float4 v0 = float4(a0.lo), v1 = float4(a0.hi), v2 = float4(a1.lo), v3 = float4(a1.hi);"
                co, cc = ("float(", ")") if mode == "hpre" else ("", "")
                q_mblocks = "\n".join(
                    f"""                {{
                    const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                    const bf16x8 a0 = xv[xo], a1 = xv[xo + 1u];
                    {cvt}
{chr(10).join(f'                    a{r}_{m} += {co}(dot(v0, w{r}_0) + dot(v1, w{r}_1)) + (dot(v2, w{r}_2) + dot(v3, w{r}_3)){cc};' for r in range(2))}
                }}"""
                    for m in range(m_val)
                )
        else:
            def _qloads(edge: bool) -> str:
                return "\n".join(
                    f"                const {w_type} wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const float s{r} = float(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = float(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
            if r_row == 4:
                q_mblocks = "\n".join(
                    f"""                {{
                    const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 t = v0 + v1; const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                    a{r}_{m} = fma(s{r}, dot(v0, float4(wq{r}.q0)) + dot(v1, float4(wq{r}.q1)), fma(b{r}, sx, a{r}_{m}));' for r in range(4))}
                }}"""
                    for m in range(m_val)
                )
            else:
                q_mblocks = "\n".join(
                    f"""                {{
                    const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                    float d0, d1, sx;
                    {{
                        const bf16x8 a = xv[xo]; const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                        d0 = dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1));
                        d1 = dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1));
                        const float4 t = v0 + v1; sx = (t.x + t.y) + (t.z + t.w);
                    }}
                    {{
                        const bf16x8 a = xv[xo + 1u]; const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                        d0 += dot(v0, float4(wq0.q2)) + dot(v1, float4(wq0.q3));
                        d1 += dot(v0, float4(wq1.q2)) + dot(v1, float4(wq1.q3));
                        const float4 t = v0 + v1; sx += (t.x + t.y) + (t.z + t.w);
                    }}
                    a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                    a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
                }}"""
                    for m in range(m_val)
                )

    q_dr = "\n".join(f"            const uint dr{r} = (row0 + {r}u < N_q) ? {r}u : 0u;" for r in range(1, r_row))
    bf_dr = "\n".join(f"        const uint dr{r} = (rb + {r}u < N_b) ? {r}u : 0u;" for r in range(1, r_row))
    bf_loads = "\n".join(
        f"            const bf16x8 wb{r} = bwv[p{'' if r == 0 else f' + dr{r} * K8'}];" for r in range(r_row)
    )
    bf_mblocks = "\n".join(
        f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
{chr(10).join(f'                a{r}_{m} += dot(v0, float4(wb{r}.lo)) + dot(v1, float4(wb{r}.hi));' for r in range(r_row))}
            }}"""
        for m in range(m_val)
    )

    return f"""
    const uint gid = thread_position_in_grid.x;
    const uint lane = gid & {lane_mask}u;
    const uint grp = gid / {lanes}u;
    const uint N_q = weight_q_shape[0];
    const uint N_b = weight_b_shape[0];
    const uint q_groups = (N_q + {r_row - 1}u) / {r_row}u;
    const uint b_groups = (N_b + {r_row - 1}u) / {r_row}u;
    if (grp >= q_groups + b_groups) return;
    const uint K64 = scales_shape[1];
    const uint K8 = K64 * 8u;
    const uint K_V = K64 * {k_mult}u;
{unaligned}

    const device bf16x8* xv = (const device bf16x8*)x;
    if (grp < q_groups) {{
        const uint row0 = grp * {r_row}u;
        const device {w_type}* wv = (const device {w_type}*)weight_q + size_t(row0) * size_t(K_V);
        const device T_META* sc = scales + size_t(row0) * size_t(K64);
        const device T_META* bi = biases + size_t(row0) * size_t(K64);
        float {acc_decl};
        if (row0 + {r_row - 1}u < N_q) {{
            for (uint p = lane; p < K_V; p += {lanes}u) {{
                const uint g = p >> {g_shift};
{_qloads(False)}
{q_mblocks}
            }}
        }} else {{
{q_dr}
            for (uint p = lane; p < K_V; p += {lanes}u) {{
                const uint g = p >> {g_shift};
{_qloads(True)}
{q_mblocks}
            }}
        }}
{reduces}
        if (lane == 0u) {{
{_stores('out_q', 'row0', 'N_q')}
        }}
    }} else {{
        const uint rb = (grp - q_groups) * {r_row}u;
        const device bf16x8* bwv = (const device bf16x8*)weight_b + size_t(rb) * size_t(K8);
{bf_dr}
        float {acc_decl};
        for (uint p = lane; p < K8; p += {lanes}u) {{
{bf_loads}
{bf_mblocks}
        }}
{reduces}
        if (lane == 0u) {{
{_stores('out_b', 'rb', 'N_b')}
        }}
    }}
"""


def _make_w16_m1_dual_source(*, bits: int, m_val: int, variant: str, vpt: int, x_is_f16: bool = False) -> str:
    """Build Wave 16.5/17 (`W16/W17-GEMV`) zero-branch 32-bit `int` 1-dispatch `m1_*` Q4/Q8 + BF16 dual GEMV.

    Fuses `wqkv_gate` (`[18432, 3072]`) + `w_decay_beta` (`BF16 [96, 3072]`) into ONE zero-spill
    `m1_verify_qmv`-class dispatch (-32 dispatches/cycle across all 32 GDP layers!).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M and bits in (4, 8) and vpt in (8, 16)
    rpsg, nsg, raw_mode, _, _, sched = _w16_m1_spec(variant)
    if raw_mode == "qh16" and bits == 8:
        mode = "qdot"
    elif raw_mode == "qh16eo" and bits == 8:
        mode = "qh16c"
    else:
        mode = raw_mode
    use_h2 = bool(sched == "h2" and vpt == 16)
    sub_vpt = (vpt // 2) if use_h2 else vpt
    v4 = sub_vpt // 4
    bf_v4 = vpt // 4
    words = (vpt * bits) // 32
    sub_words = (sub_vpt * bits) // 32
    block = vpt * 32

    if mode in ("qh16c", "h2c", "h2c_rx") and bits == 8:
        sr_load = """                const float s0 = float(sc[r * Kg + g]);
                br[r] = fma(128.0f, s0, float(bi[r * Kg + g]));
                sr[r] = s0 * 128.0f;"""
    elif mode in ("qh16c", "h2c", "h2c_rx") and bits == 4:
        sr_load = """                const float s0 = float(sc[r * Kg + g]);
                br[r] = fma(8.0f, s0, float(bi[r * Kg + g]));
                sr[r] = s0;"""
    else:
        sr_load = """                sr[r] = float(sc[r * Kg + g]);
                br[r] = float(bi[r * Kg + g]);"""

    if mode in ("h2c", "h2c_rx"):
        # Reuse the exact zero-i2f 0x6400 half2 loop (supports both weight-hoisted `h2c` & r-outer `h2c_rx`)!
        if mode == "h2c_rx":
            if bits == 4:
                xp_code = f"""            half2 xp0[M][{words}], xp1[M][{words}], xp2[M][{words}], xp3[M][{words}];
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                half4 xs = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {words}; ++j) {{
                    const half4 x0 = half4(xr[2 * j]), x1 = half4(xr[2 * j + 1]);
                    xs += x0 + x1;
                    xp0[m][j] = half2(x0.x, x1.x); xp1[m][j] = half2(x0.y, x1.y);
                    xp2[m][j] = half2(x0.z, x1.z); xp3[m][j] = half2(x0.w, x1.w);
                }}
                xsum[m] = float((xs.x + xs.y) + (xs.z + xs.w));
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float sr_v = float(sc[r * Kg + g]);
                const float br_v = fma(8.0f, sr_v, float(bi[r * Kg + g]));
                half2 wf[{vpt // 2}];
                _w16_unpack(ws + r * Kw + kw, wf);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    half2 a0 = xp0[m][0] * wf[0], a1 = xp1[m][0] * wf[1];
                    a0 = fma(xp2[m][0], wf[2], a0); a1 = fma(xp3[m][0], wf[3], a1);
                    const half2 as = a0 + a1;
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}
            }}"""
            else:
                xp_code = f"""            half2 xp0[M][{words}], xp1[M][{words}];
            float xsum[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                half4 xs = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int j = 0; j < {words}; ++j) {{
                    const half4 xv = half4(xr[j]);
                    xs += xv;
                    xp0[m][j] = half2(xv.x, xv.z); xp1[m][j] = half2(xv.y, xv.w);
                }}
                xsum[m] = float((xs.x + xs.y) + (xs.z + xs.w));
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float s0 = float(sc[r * Kg + g]);
                const float br_v = fma(128.0f, s0, float(bi[r * Kg + g]));
                const float sr_v = s0 * 128.0f;
                half2 wf[{vpt // 2}];
                _w16_unpack(ws + r * Kw + kw, wf);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    half2 a0 = xp0[m][0] * wf[0], a1 = xp1[m][0] * wf[1];
                    a0 = fma(xp0[m][1], wf[2], a0); a1 = fma(xp1[m][1], wf[3], a1);
                    const half2 as = a0 + a1;
                    result[m][r] += sr_v * float(as.x + as.y) + br_v * xsum[m];
                }}
            }}"""
            q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
{xp_code}"""
        else:
            x_off_e = f" + h * {sub_vpt}" if use_h2 else ""
            if bits == 4:
                h2_inner = f"""                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k{x_off_e});
                    half4 xsum4 = half4(0.0h);
                    half2 a0[RPSG], a1[RPSG];
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{ a0[r] = half2(0.0h); a1[r] = half2(0.0h); }}
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < {sub_words}; ++j) {{
                        const half4 x0 = half4(xr[2 * j]), x1 = half4(xr[2 * j + 1]);
                        xsum4 += x0 + x1;
                        const half2 x04 = half2(x0.x, x1.x), x15 = half2(x0.y, x1.y);
                        const half2 x26 = half2(x0.z, x1.z), x37 = half2(x0.w, x1.w);
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < RPSG; ++r) {{
                            a0[r] = fma(x04, wf[r][4 * j + 0], a0[r]);
                            a1[r] = fma(x15, wf[r][4 * j + 1], a1[r]);
                            a0[r] = fma(x26, wf[r][4 * j + 2], a0[r]);
                            a1[r] = fma(x37, wf[r][4 * j + 3], a1[r]);
                        }}
                    }}
                    const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{
                        const half2 as = a0[r] + a1[r];
                        result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                    }}
                }}"""
            else:
                h2_inner = f"""                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k{x_off_e});
                    half4 xsum4 = half4(0.0h);
                    half2 a0[RPSG], a1[RPSG];
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{ a0[r] = half2(0.0h); a1[r] = half2(0.0h); }}
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < {sub_words}; ++j) {{
                        const half4 xv = half4(xr[j]);
                        xsum4 += xv;
                        const half2 x02 = half2(xv.x, xv.z), x13 = half2(xv.y, xv.w);
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < RPSG; ++r) {{
                            a0[r] = fma(x02, wf[r][2 * j + 0], a0[r]);
                            a1[r] = fma(x13, wf[r][2 * j + 1], a1[r]);
                        }}
                    }}
                    const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) {{
                        const half2 as = a0[r] + a1[r];
                        result[m][r] += sr[r] * float(as.x + as.y) + br[r] * xsum;
                    }}
                }}"""
            if use_h2:
                q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {{
                half2 wf[RPSG][{sub_vpt // 2}];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    _w16_unpack(ws + r * Kw + kw + h * {sub_words}, wf[r]);
{h2_inner}
            }}"""
            else:
                q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half2 wf[RPSG][{sub_vpt // 2}];
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                _w16_unpack(ws + r * Kw + kw, wf[r]);
{sr_load}
            }}
{h2_inner}"""
    elif mode == "qdot":
        q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                _w16_unpack(ws + r * Kw + kw, wf[r]);
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                float acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = 0.0f;
                float4 xsum4 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const float4 xv = float4(xr[i]);
                    xsum4 += xv;
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xv, float4(wf[r][i]));
                }}
                const float xsum = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * acc[r] + br[r] * xsum;
            }}"""
    elif mode == "qh16eo":
        eo_inner = f"""                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k{' + h * ' + str(sub_vpt) if use_h2 else ''});
                    half acc[RPSG];
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                    half4 xsum4 = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < {sub_words}; ++j) {{
                        const half4 x0 = half4(xr[2 * j]);
                        const half4 x1 = half4(xr[2 * j + 1]);
                        xsum4 += x0 + x1;
                        const half4 xe = half4(x0.x, x0.z, x1.x, x1.z);
                        const half4 xo = half4(x0.y, x0.w, x1.y, x1.w);
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < RPSG; ++r) acc[r] += dot(xe, wf[r][2 * j]) + dot(xo, wf[r][2 * j + 1]);
                    }}
                    const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * float(acc[r]) + br[r] * xsum;
                }}"""
        if use_h2:
            q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {{
                half4 wf[RPSG][V4];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    _w16_unpack(ws + r * Kw + kw + h * {sub_words}, wf[r]);
{eo_inner}
            }}"""
        else:
            q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                _w16_unpack(ws + r * Kw + kw, wf[r]);
{sr_load}
            }}
{eo_inner}"""
    elif mode in ("qh16", "qh16c"):
        if use_h2:
            q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {{
                half4 wf[RPSG][V4];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    _w16_unpack(ws + r * Kw + kw + h * {sub_words}, wf[r]);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k + h * {sub_vpt});
                    half acc[RPSG];
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                    half4 xsum4 = half4(0.0h);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < V4; ++i) {{
                        const half4 xh = half4(xr[i]);
                        xsum4 += xh;
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < RPSG; ++r) acc[r] += dot(xh, wf[r][i]);
                    }}
                    const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * float(acc[r]) + br[r] * xsum;
                }}
            }}"""
        else:
            q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            float sr[RPSG], br[RPSG];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                _w16_unpack(ws + r * Kw + kw, wf[r]);
{sr_load}
            }}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                half acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                half4 xsum4 = half4(0.0h);
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const half4 xh = half4(xr[i]);
                    xsum4 += xh;
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xh, wf[r][i]);
                }}
                const float xsum = float((xsum4.x + xsum4.y) + (xsum4.z + xsum4.w));
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += sr[r] * float(acc[r]) + br[r] * xsum;
            }}"""
    elif mode == "pf_f32":
        q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r)
                _w16_unpack(ws + r * Kw + kw, half(sc[r * Kg + g]), half(bi[r * Kg + g]), wf[r]);
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const float4 xv = float4(xr[i]);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) result[m][r] += dot(xv, float4(wf[r][i]));
                }}
            }}"""
    else:
        q_loop = f"""            const int g = (k + int(simd_lid) * VPT) >> 6;
            const int kw = (k / VPT) * WORDS;
            half4 wf[RPSG][V4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r)
                _w16_unpack(ws + r * Kw + kw, half(sc[r * Kg + g]), half(bi[r * Kg + g]), wf[r]);
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
                const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp + m * K + k);
                half acc[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) acc[r] = half(0.0h);
                #pragma clang loop unroll(full)
                for (int i = 0; i < V4; ++i) {{
                    const half4 xh = half4(xr[i]);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) acc[r] += dot(xh, wf[r][i]);
                }}
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r) result[m][r] += float(acc[r]);
            }}"""

    src = f"""
    constexpr int M = {m_val}, RPSG = {rpsg}, NSG = {nsg}, VPT = {vpt}, V4 = {v4}, BF_V4 = {bf_v4}, WORDS = {words}, BLOCK = {block};
    const int K = x_shape[1], N_q = weight_q_shape[0], N_b = weight_b_shape[0];
    const int Kw = weight_q_shape[1], Kg = scales_shape[1];
    const uint simd_gid = thread_position_in_threadgroup.y;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const int sg_idx = int(threadgroup_position_in_grid.y) * NSG + int(simd_gid);
    const int q_sgs = N_q / RPSG;
    const int b_sgs = N_b / RPSG;
    if (sg_idx >= q_sgs + b_sgs) return;
    const device bfloat* xp = x + int(simd_lid) * VPT;
    float result[M][RPSG];
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m)
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPSG; ++r) result[m][r] = 0.0f;
    if (sg_idx < q_sgs) {{
        const int out_row = sg_idx * RPSG;
        const device uint32_t* ws = weight_q + out_row * Kw + int(simd_lid) * WORDS;
        const device T_META* sc = scales + out_row * Kg;
        const device T_META* bi = biases + out_row * Kg;
        for (int k = 0; k < K; k += BLOCK) {{
{q_loop}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(result[m][r]);
                if (simd_lid == 0u) out_q[m * N_q + out_row + r] = bfloat(v);
            }}
    }} else {{
        const int rb = (sg_idx - q_sgs) * RPSG;
        const device bfloat* bw = weight_b + rb * K + int(simd_lid) * VPT;
        for (int k = 0; k < K; k += BLOCK) {{
            #pragma clang loop unroll(full)
            for (int i = 0; i < BF_V4; ++i) {{
                float4 wf[RPSG];
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPSG; ++r)
                    wf[r] = float4(((const device metal::vec<bfloat, 4>*)(bw + r * K + k))[i]);
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) {{
                    const float4 xv = float4(((const device metal::vec<bfloat, 4>*)(xp + m * K + k))[i]);
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < RPSG; ++r) result[m][r] += dot(xv, wf[r]);
                }}
            }}
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m)
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPSG; ++r) {{
                const float v = simd_sum(result[m][r]);
                if (simd_lid == 0u) out_b[m * N_b + rb + r] = bfloat(v);
            }}
    }}
"""
    if x_is_f16:
        src = (
            src.replace("const device bfloat* xp =", "const device half* xp =")
            .replace(
                "const device metal::vec<bfloat, 4>* xr = (const device metal::vec<bfloat, 4>*)(xp",
                "const device half4* xr = (const device half4*)(xp",
            )
            .replace(
                "((const device metal::vec<bfloat, 4>*)(xp",
                "((const device half4*)(xp",
            )
        )
    return src


def q4_bf16_dual_gemv(
    x: mx.array,
    weight_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    weight_b: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = 4,
    variant: str = "r4_fpre",
    force_custom_m1: bool = True,
) -> tuple[mx.array, mx.array]:
    """Wave 12/16/17 (`W12-D1` / `W16-GEMV` / `W17-GEMV`) 1-dispatch hybrid `Q4/Q8(gs=64) + BF16` dual GEMV (`M=1..8`).

    Fuses `wqkv_gate` (`Q4` or `Q8`, `[18432, 3072]`) + `w_decay_beta` (`BF16`, `[96, 3072]`)
    across ALL 32 GDP layers into ONE Metal dispatch (-32 dispatches/cycle, 0 precision loss
    on `w_decay_beta`!). Supports W12, W16, and W17 `m1_*` 32-lane variants. Cleanly falls back
    to `(mx.quantized_matmul(...), x @ weight_b.T)` for prefill (`M > 8`), CPU, or unsupported dtypes/shapes.
    """
    valid_dual = W12_TRUNK_DECODE_VARIANTS + W16_TRUNK_DECODE_VARIANTS + W17_TRUNK_DECODE_VARIANTS + W18_TRUNK_DECODE_VARIANTS
    if variant not in valid_dual:
        raise ValueError(f"Unsupported W12/W16/W17/W18 dual decode variant={variant!r}; expected {valid_dual}")
    if weight_q.ndim != 2 or weight_b.ndim != 2:
        raise ValueError(f"Expected 2D weights, got {weight_q.shape} and {weight_b.shape}")
    n_q = int(weight_q.shape[0])
    n_b = int(weight_b.shape[0])
    k_in = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    out_q_shape = (*lead_shape, n_q)
    out_b_shape = (*lead_shape, n_b)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_q == 0 or n_b == 0 or k_in == 0:
        return mx.zeros(out_q_shape, dtype=x.dtype), mx.zeros(out_b_shape, dtype=x.dtype)

    if (
        mx.default_device() != mx.gpu
        or x.dtype not in _VALID_X_DECODE_DTYPES
        or weight_b.dtype != mx.bfloat16
        or int(weight_b.shape[1]) != k_in
        or m_rows > MAX_SKINNY_Q8_M
        or (m_rows == 1 and not force_custom_m1)
        or not _is_supported_prefill_mma_q_gs64(weight_q, scales, biases, k_in, group_size, bits)
        or x.nbytes <= 64
        or weight_q.nbytes <= 64
        or weight_b.nbytes <= 64
    ):
        x_fb = x.astype(_MX_BF16) if x.dtype == _MX_F16 else x
        oq = _qmm_safe(
            x_fb, weight_q, scales, biases,
            transpose=True, group_size=group_size, bits=bits, mode="affine",
        )
        ob = x_fb @ weight_b.T
        return oq, ob

    x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
    if variant in _W16_TRUNK_DECODE_SET:
        rpsg, nsg, raw_mode, _, force_vpt, sched = _w16_m1_spec(variant)
        if raw_mode == "qh16" and bits == 8:
            mode = "qdot"
        elif raw_mode == "qh16eo" and bits == 8:
            mode = "qh16c"
        else:
            mode = raw_mode
        kb = _w16_k_bucket(k_in)
        kw_est = k_in >> (3 if bits == 4 else 2)
        if (n_q % rpsg) == 0 and (n_b % rpsg) == 0 and (n_q * kw_est) < 0x7FFF_0000 and kb >= 1:
            vpt = force_vpt if force_vpt is not None else (16 if kb >= 2 else 8)
            use_h2 = bool(sched == "h2" and vpt == 16)
            sub_vpt = (vpt // 2) if use_h2 else vpt
            if mode in ("h2c", "h2c_rx"):
                unpack_mode = "h2c"
            elif mode == "qh16eo":
                unpack_mode = "q4eo"
            elif mode == "qh16c":
                unpack_mode = "q8c" if bits == 8 else "q4c"
            else:
                unpack_mode = "raw"
            x_is_f16 = x_2d.dtype == _MX_F16
            x_tag = "_f16" if x_is_f16 else ""
            kname = f"m1max_w16_dual_q{bits}_bf16_{variant}{x_tag}_v{vpt}_m{m_rows}"
            kernel = _Q8_KERNEL_CACHE.get(kname)
            if kernel is None:
                kernel = mx.fast.metal_kernel(
                    name=kname,
                    input_names=["x", "weight_q", "scales", "biases", "weight_b"],
                    output_names=["out_q", "out_b"],
                    source=_make_w16_m1_dual_source(
                        bits=bits, m_val=m_rows, variant=variant, vpt=vpt, x_is_f16=x_is_f16
                    ),
                    header=_w16_m1_unpack_header(
                        bits=bits, vpt=sub_vpt, pre_fma=(mode in ("pf_f32", "pf_h16")), unpack_mode=unpack_mode
                    ),
                )
                _Q8_KERNEL_CACHE[kname] = kernel
            tot_sgs = (n_q // rpsg) + (n_b // rpsg)
            gy = ((tot_sgs + nsg - 1) // nsg) * nsg
            oq_2d, ob_2d = kernel(
                inputs=[x_2d, weight_q, scales, biases, weight_b],
                template=_TEMPLATE_T_META[scales.dtype],
                grid=(32, gy, 1),
                threadgroup=(32, nsg, 1),
                output_shapes=[(m_rows, n_q), (m_rows, n_b)],
                output_dtypes=_OUT_DT_BF16_2,
            )
            if x.ndim == 2:
                return oq_2d, ob_2d
            return oq_2d.reshape(out_q_shape), ob_2d.reshape(out_b_shape)
        # Odd N_q/N_b or K<256 fallback to exact W12 arbitrary-(N, K64) dual kernel
        variant = "r4_qdot"

    # Legacy W12 dual kernel requires bfloat16 x (cast cleanly if W19 float16 fell through).
    if x_2d.dtype == _MX_F16:
        x_2d = x_2d.astype(_MX_BF16)
    lanes, r_row, _ = _w12_multirow_spec(bits=bits, variant=variant)
    kname = f"m1max_w12_dual_q{bits}_bf16_{variant}_m{m_rows}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight_q", "scales", "biases", "weight_b"],
            output_names=["out_q", "out_b"],
            source=_make_w12_q_bf16_dual_source(bits=bits, m_val=m_rows, variant=variant),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    q_groups = (n_q + r_row - 1) // r_row
    b_groups = (n_b + r_row - 1) // r_row
    tg = 128
    oq_2d, ob_2d = kernel(
        inputs=[x_2d, weight_q, scales, biases, weight_b],
        template=[("T_META", scales.dtype)],
        grid=(_pad_grid_x((q_groups + b_groups) * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_q), (m_rows, n_b)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    if x.ndim == 2:
        return oq_2d, ob_2d
    return oq_2d.reshape(out_q_shape), ob_2d.reshape(out_b_shape)


def _make_w13_q_gemv_wide_write_source(
    *, bits: int, m_val: int, variant: str, has_residual: bool
) -> str:
    """Wave 13 (`W13-GEMV`) fused Q4/Q8(gs=64) GEMV (+ optional residual add) + S-stream WideResidual write.

    0-ULP bit-identical to `q8_gemv_add(...)` (or `skinny_q4_gemv(...)`) followed by
    `_wide_write_fallback(streams, update, write_logit, retention_logit, max_forget)`!
    Eliminates standalone `wide_write` (+ optional `+ shared_out` add) on hoisted/non-fused
    boundaries (`1.26-1.49x` faster on 28L `routed_up [3072x768] + shared_out + wide_write`).
    """
    assert 1 <= m_val <= MAX_SKINNY_Q8_M
    lanes, r_row, mode = _w12_multirow_spec(bits=bits, variant=variant)
    lane_mask = lanes - 1
    reduce_fn = {8: "reduce_8lane", 16: "reduce_16lane", 32: "reduce_32lane"}[lanes]
    acc_decl = ", ".join(f"a{r}_{m} = 0.0f" for r in range(r_row) for m in range(m_val))
    reduces = "\n".join(
        f"    a{r}_{m} = {reduce_fn}(a{r}_{m});" for r in range(r_row) for m in range(m_val)
    )

    def _emit_wr(acc_prefix: str, row_e: str, m_idx: int) -> str:
        if has_residual:
            r_idx = f"{'' if m_idx == 0 else f'size_t({m_idx}) * size_t(N) + '}size_t({row_e})"
            u_expr = f"float(bfloat(float(bfloat({acc_prefix})) + float(residual[{r_idx}])))"
        else:
            u_expr = f"float(bfloat({acc_prefix}))"
        sb_m = f"size_t({m_idx}) * size_t(S) * size_t(N) + size_t({row_e})"
        return f"""            {{
                const float uv = {u_expr};
                for (uint s = 0u; s < S; ++s) {{
                    const size_t idx = {sb_m} + size_t(s) * size_t(N);
                    out_streams[idx] = bfloat(fma(uv, ww[s], float(streams[idx]) * ret[s]));
                }}
            }}"""

    wr_blocks = []
    for r in range(r_row):
        inner = "\n".join(_emit_wr(f"a{r}_{m}", f"row0 + {r}u", m) for m in range(m_val))
        wr_blocks.append(inner if r == 0 else f"        if (row0 + {r}u < N) {{\n{inner}\n        }}")
    wr_epilogue = "\n".join(wr_blocks)

    if bits == 4:
        sc_w = """                const uint word = weight[size_t(r_cur) * size_t(K64 * 8u) + size_t(p)];
                const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 3)]);
                const uint k0 = p * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    const float wv_j = fma(float((word >> (j * 4u)) & 15u), sc_f, bi_f);
                    for (uint m = 0u; m < M_VAL; ++m)
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                }"""
        sc_lim = "K64 * 8u"
    else:
        sc_w = """                const uint word = weight[size_t(r_cur) * size_t(K64 * 16u) + size_t(p)];
                const float sc_f = float(scales[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const float bi_f = float(biases[size_t(r_cur) * size_t(K64) + size_t(p >> 4)]);
                const uint k0 = p * 4u;
                for (uint j = 0u; j < 4u; ++j) {
                    const float wv_j = fma(float((word >> (j * 8u)) & 255u), sc_f, bi_f);
                    for (uint m = 0u; m < M_VAL; ++m)
                        acc_s[m] = fma(float(x[size_t(m) * size_t(K) + size_t(k0 + j)]), wv_j, acc_s[m]);
                }"""
        sc_lim = "K64 * 16u"

    sc_u = "float(bfloat(float(bfloat(acc_s[m])) + float(residual[size_t(m) * size_t(N) + size_t(r_cur)])))" if has_residual else "float(bfloat(acc_s[m]))"
    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {{
        constexpr uint M_VAL = {m_val}u;
        const uint K = K64 * 64u;
        float ww[8], ret[8];
        const float mf = max_forget[0];
        for (uint s = 0u; s < S; ++s) {{
            ww[s] = 2.0f * (1.0f / (1.0f + exp(-float(write_logit[s]))));
            ret[s] = 1.0f - mf * (1.0f / (1.0f + exp(float(retention_logit[s]))));
        }}
        for (uint rr = 0u; rr < {r_row}u; ++rr) {{
            const uint r_cur = row0 + rr;
            if (r_cur >= N) break;
            float acc_s[M_VAL];
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = 0.0f;
            for (uint p = lane; p < ({sc_lim}); p += {lanes}u) {{
{sc_w}
            }}
            for (uint m = 0u; m < M_VAL; ++m) acc_s[m] = {reduce_fn}(acc_s[m]);
            if (lane == 0u) {{
                for (uint m = 0u; m < M_VAL; ++m) {{
                    const float uv = {sc_u};
                    for (uint s = 0u; s < S; ++s) {{
                        const size_t idx = size_t(m) * size_t(S) * size_t(N) + size_t(s) * size_t(N) + size_t(r_cur);
                        out_streams[idx] = bfloat(fma(uv, ww[s], float(streams[idx]) * ret[s]));
                    }}
                }}
            }}
        }}
        return;
    }}"""

    # Reuse exact W12 inner loop logic
    if bits == 4:
        w_type, k_mult, g_shift = "uchar4", 8, 3
        if mode in ("fpre", "hpre"):
            vt, st = ("half4", "half") if mode == "hpre" else ("float4", "float")
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"            const uchar4 wq{r} = wv[p{rw}]; const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);")
                    ls.append(f"            const {vt} wl{r} = fma({vt}(wq{r} & uchar4(15)), s{r}, b{r}), wh{r} = fma({vt}(wq{r} >> uchar4(4)), s{r}, b{r});")
                return "\n".join(ls)
            if mode == "hpre":
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const half4 e0 = half4(float(a.lo.x), float(a.lo.z), float(a.hi.x), float(a.hi.z));
                const half4 o0 = half4(float(a.lo.y), float(a.lo.w), float(a.hi.y), float(a.hi.w));
{chr(10).join(f'                a{r}_{m} += float(dot(e0, wl{r}) + dot(o0, wh{r}));' for r in range(r_row))}
            }}"""
                    for m in range(m_val)
                )
            else:
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z), o0 = float4(v0.y, v0.w, v1.y, v1.w);
{chr(10).join(f'                a{r}_{m} += dot(e0, wl{r}) + dot(o0, wh{r});' for r in range(r_row))}
            }}"""
                    for m in range(m_val)
                )
        else:
            def _loads(edge: bool) -> str:
                return "\n".join(
                    f"            const uchar4 wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const float s{r} = float(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = float(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
            m_blocks = "\n".join(
                f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 e0 = float4(v0.x, v0.z, v1.x, v1.z), o0 = float4(v0.y, v0.w, v1.y, v1.w);
                const float4 t = v0 + v1; const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                a{r}_{m} = fma(s{r}, dot(e0, float4(wq{r} & uchar4(15))) + dot(o0, float4(wq{r} >> uchar4(4))), fma(b{r}, sx, a{r}_{m}));' for r in range(r_row))}
            }}"""
                for m in range(m_val)
            )
    else:
        w_type = "u8x8" if r_row == 4 else "u8x16"
        k_mult = 8 if r_row == 4 else 4
        g_shift = 3 if r_row == 4 else 2
        n_q = 2 if r_row == 4 else 4
        if mode in ("fpre", "hpre"):
            vt, st = ("half4", "half") if mode == "hpre" else ("float4", "float")
            co, cc = ("float(", ")") if mode == "hpre" else ("", "")
            def _loads(edge: bool) -> str:
                ls = []
                for r in range(r_row):
                    rw = "" if r == 0 else (f" + dr{r} * K_V" if edge else f" + {r}u * K_V")
                    rg = "" if r == 0 else (f" + dr{r} * K64" if edge else f" + {r}u * K64")
                    ls.append(f"            const {w_type} wq{r} = wv[p{rw}]; const {st} s{r} = {st}(sc[g{rg}]), b{r} = {st}(bi[g{rg}]);")
                    for qi in range(n_q):
                        ls.append(f"            const {vt} w{r}_{qi} = fma({vt}(wq{r}.q{qi}), s{r}, b{r});")
                return "\n".join(ls)
            if r_row == 4:
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const {vt} v0 = {vt}(float4(a.lo)), v1 = {vt}(float4(a.hi));
{chr(10).join(f'                a{r}_{m} += {co}dot(v0, w{r}_0) + dot(v1, w{r}_1){cc};' for r in range(4))}
            }}"""
                    for m in range(m_val)
                )
            else:
                m_blocks = "\n".join(
                    f"""            {{
                const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                const bf16x8 a0 = xv[xo], a1 = xv[xo + 1u];
                const {vt} v0 = {vt}(float4(a0.lo)), v1 = {vt}(float4(a0.hi)), v2 = {vt}(float4(a1.lo)), v3 = {vt}(float4(a1.hi));
{chr(10).join(f'                a{r}_{m} += {co}(dot(v0, w{r}_0) + dot(v1, w{r}_1)) + (dot(v2, w{r}_2) + dot(v3, w{r}_3)){cc};' for r in range(2))}
            }}"""
                    for m in range(m_val)
                )
        else:
            def _loads(edge: bool) -> str:
                return "\n".join(
                    f"            const {w_type} wq{r} = wv[p{'' if r == 0 else (f' + dr{r} * K_V' if edge else f' + {r}u * K_V')}]; const float s{r} = float(sc[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]), b{r} = float(bi[g{'' if r == 0 else (f' + dr{r} * K64' if edge else f' + {r}u * K64')}]);"
                    for r in range(r_row)
                )
            if r_row == 4:
                m_blocks = "\n".join(
                    f"""            {{
                const bf16x8 a = xv[{'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p)];
                const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                const float4 t = v0 + v1; const float sx = (t.x + t.y) + (t.z + t.w);
{chr(10).join(f'                a{r}_{m} = fma(s{r}, dot(v0, float4(wq{r}.q0)) + dot(v1, float4(wq{r}.q1)), fma(b{r}, sx, a{r}_{m}));' for r in range(4))}
            }}"""
                    for m in range(m_val)
                )
            else:
                m_blocks = "\n".join(
                    f"""            {{
                const size_t xo = {'' if m == 0 else f'size_t({m}) * size_t(K8) + '}size_t(p * 2u);
                float d0, d1, sx;
                {{
                    const bf16x8 a = xv[xo]; const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    d0 = dot(v0, float4(wq0.q0)) + dot(v1, float4(wq0.q1));
                    d1 = dot(v0, float4(wq1.q0)) + dot(v1, float4(wq1.q1));
                    const float4 t = v0 + v1; sx = (t.x + t.y) + (t.z + t.w);
                }}
                {{
                    const bf16x8 a = xv[xo + 1u]; const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    d0 += dot(v0, float4(wq0.q2)) + dot(v1, float4(wq0.q3));
                    d1 += dot(v0, float4(wq1.q2)) + dot(v1, float4(wq1.q3));
                    const float4 t = v0 + v1; sx += (t.x + t.y) + (t.z + t.w);
                }}
                a0_{m} = fma(s0, d0, fma(b0, sx, a0_{m}));
                a1_{m} = fma(s1, d1, fma(b1, sx, a1_{m}));
            }}"""
                    for m in range(m_val)
                )

    edge_decls = "\n".join(f"        const uint dr{r} = (row0 + {r}u < N) ? {r}u : 0u;" for r in range(1, r_row))
    return f"""
    const uint gid = thread_position_in_grid.x;
    const uint lane = gid & {lane_mask}u;
    const uint row0 = (gid / {lanes}u) * {r_row}u;
    const uint N = weight_shape[0];
    const uint S = streams_shape[1];
    if (row0 >= N) return;
    const uint K64 = scales_shape[1], K8 = K64 * 8u, K_V = K64 * {k_mult}u;
{unaligned}

    const device {w_type}* wv = (const device {w_type}*)weight + size_t(row0) * size_t(K_V);
    const device T_META* sc = scales + size_t(row0) * size_t(K64);
    const device T_META* bi = biases + size_t(row0) * size_t(K64);
    const device bf16x8* xv = (const device bf16x8*)x;

    float {acc_decl};
    if (row0 + {r_row - 1}u < N) {{
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{_loads(False)}
{m_blocks}
        }}
    }} else {{
{edge_decls}
        for (uint p = lane; p < K_V; p += {lanes}u) {{
            const uint g = p >> {g_shift};
{_loads(True)}
{m_blocks}
        }}
    }}
{reduces}
    if (lane == 0u) {{
        float ww[8], ret[8];
        const float mf = max_forget[0];
        for (uint s = 0u; s < S; ++s) {{
            ww[s] = 2.0f * (1.0f / (1.0f + exp(-float(write_logit[s]))));
            ret[s] = 1.0f - mf * (1.0f / (1.0f + exp(float(retention_logit[s]))));
        }}
{wr_epilogue}
    }}
"""


def q8_gemv_wide_write(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    streams: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    *,
    residual: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    variant: str = "r4_qdot",
    force_custom_m1: bool = True,
) -> mx.array:
    """Wave 13 (`W13-GEMV`) fused affine Q4/Q8(gs=64) GEMV (+ optional residual) + WideResidual write (`M=1..8`).

    0-ULP bit-identical to `q8_gemv_add(...)` + `wide_write(streams, update, ...)`!
    Targets standalone `wide_write` sites (`hoisted_shortcut_moe_layer_forward:2778` `routed_up + shared_out + wide_write`,
    `o_proj + wide_write`, `shared_w2 + routed_out + wide_write`). Cleanly falls back for `M > 8`, `S > 8`, or CPU.
    """
    if variant not in W12_TRUNK_DECODE_VARIANTS:
        raise ValueError(f"Unsupported W12/W13 decode variant={variant!r}; expected {W12_TRUNK_DECODE_VARIANTS}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight, got {weight.shape}")
    n_out = int(weight.shape[0])
    k_in = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    n_streams = int(streams.shape[-2])
    out_streams_shape = (*lead_shape, n_streams, n_out)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d

    def _fallback() -> mx.array:
        upd = mx.quantized_matmul(
            x, weight, scales=scales, biases=biases,
            transpose=True, group_size=group_size, bits=bits, mode="affine",
        )
        if residual is not None:
            upd = upd + residual
        ww = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        ret = 1.0 - float(max_forget) * mx.sigmoid(-retention_logit.astype(mx.float32))
        st_f = streams.astype(mx.float32) * ret.reshape(*(1 for _ in lead_shape), n_streams, 1)
        up_f = upd.astype(mx.float32)[..., None, :] * ww.reshape(*(1 for _ in lead_shape), n_streams, 1)
        return (st_f + up_f).astype(streams.dtype)

    if m_rows == 0 or n_out == 0 or k_in == 0:
        return mx.zeros(out_streams_shape, dtype=streams.dtype)

    has_res = residual is not None
    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or streams.dtype != mx.bfloat16
        or streams.shape != out_streams_shape
        or not (1 <= n_streams <= 8)
        or (has_res and (residual.dtype != mx.bfloat16 or residual.shape != (*lead_shape, n_out)))
        or m_rows > MAX_SKINNY_Q8_M
        or (m_rows == 1 and not force_custom_m1)
        or not _is_supported_prefill_mma_q_gs64(weight, scales, biases, k_in, group_size, bits)
        or x.nbytes <= 64
        or weight.nbytes <= 64
        or scales.nbytes <= 64
    ):
        return _fallback()

    lanes, r_row, _ = _w12_multirow_spec(bits=bits, variant=variant)
    kname = f"m1max_w13_q{bits}_{variant}_ww{'_res' if has_res else ''}_m{m_rows}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["x", "weight", "scales", "biases"]
        if has_res:
            in_names.append("residual")
        in_names.extend(["streams", "write_logit", "retention_logit", "max_forget"])
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out_streams"],
            source=_make_w13_q_gemv_wide_write_source(
                bits=bits, m_val=m_rows, variant=variant, has_residual=has_res
            ),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    x_2d = x if x.ndim == 2 else x.reshape(m_rows, k_in)
    st_3d = streams.reshape(m_rows, n_streams, n_out)
    wl_f32 = write_logit if write_logit.dtype == mx.float32 else write_logit.astype(mx.float32)
    rl_f32 = retention_logit if retention_logit.dtype == mx.float32 else retention_logit.astype(mx.float32)
    inputs: list[mx.array] = [x_2d, weight, scales, biases]
    if has_res:
        inputs.append(residual.reshape(m_rows, n_out))
    inputs.extend([st_3d, wl_f32, rl_f32, _cached_f32_scalar(float(max_forget))])

    n_groups = (n_out + r_row - 1) // r_row
    tg = 128
    (out_3d,) = kernel(
        inputs=inputs,
        template=[("T_META", scales.dtype)],
        grid=(_pad_grid_x(n_groups * lanes, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, n_streams, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out_3d.reshape(out_streams_shape)


# ---------------------------------------------------------------------------
# 4. Drop-in `SkinnyQ8Linear` & Streaming `quantize_trunk_q8_affine` Helper
# ---------------------------------------------------------------------------
class G13PrefillQ8Linear(nn.QuantizedLinear):
    """C7-1 / W8-P3 M1/M2 G13 prefill-accelerated `nn.QuantizedLinear` (`bits in {4, 6, 8}`).

    - `prefill_mode="dequant"` (default, C7-1): delays BF16 dequantization with
      `mx.depends(self.weight, x)` (`<= 108 MiB` transient scratch) then `x @ dense.T`.
    - `prefill_mode="mma"` (Wave 8 `W8-P3`): fused TG-SRAM `simdgroup_half8x8 -> float8x8`
      Q8/Q4 prefill MMA (`0 MiB` weight scratch, falls back cleanly to `"dequant"` for Q6!).
    - For decode / MTP verify (`rows < _prefill_min_rows`): 100% untouched native
      `nn.QuantizedLinear.__call__` (zero overhead, zero behavior change!).
    - Preserves `isinstance(m, nn.QuantizedLinear) == True`, exact parameter/state tree
      (`weight`, `scales`, `biases`, optional `bias`), and `mx.compile` compatibility.
    """

    _prefill_min_rows: int = DEFAULT_G13_PREFILL_MIN_ROWS
    _prefill_mma_min_rows: int = DEFAULT_G13_PREFILL_MMA_MIN_ROWS
    _prefill_mode: str = DEFAULT_G13_PREFILL_MODE
    _prefill_mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT

    def __call__(self, x: mx.array) -> mx.array:
        rows = x.size // x.shape[-1] if (x.ndim >= 2 and x.shape[-1] > 0) else 0
        if (
            self._prefill_mode == "hybrid"
            and self._prefill_mma_min_rows <= rows < self._prefill_min_rows
            and x.dtype in _VALID_X_DECODE_DTYPES
            and self.mode == "affine"
            and self.bits in (4, 8)
            and self.group_size == Q8_GROUP_SIZE
            and (x.shape[-1] % Q8_GROUP_SIZE) == 0
            and mx.default_device() == mx.gpu
        ):
            bias = self["bias"] if "bias" in self else None
            _mma_var = (
                "m16n64_k32_cs"
                if rows < 128 and self._prefill_mma_variant not in ("m16n64_k32_cs", "w14_auto", "w15_auto")
                else self._prefill_mma_variant
            )
            return q8_prefill_mma(
                x,
                self.weight,
                self.scales,
                self.biases,
                bits=self.bits,
                group_size=self.group_size,
                variant=_mma_var,
                bias=bias,
            )
        if (
            rows >= self._prefill_min_rows
            and x.dtype in _VALID_X_DECODE_DTYPES
            and self.mode == "affine"
            and self.bits in (4, 6, 8)
            and mx.default_device() == mx.gpu
        ):
            if (
                self._prefill_mode == "mma"
                and self.bits in (4, 8)
                and self.group_size == Q8_GROUP_SIZE
                and (x.shape[-1] % Q8_GROUP_SIZE) == 0
            ):
                bias = self["bias"] if "bias" in self else None
                return q8_prefill_mma(
                    x,
                    self.weight,
                    self.scales,
                    self.biases,
                    bias=bias,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode=self.mode,
                    variant=self._prefill_mma_variant,
                )
            x_bf = x if x.dtype == _MX_BF16 else x.astype(_MX_BF16)
            w = mx.depends(self.weight, x_bf)
            dense = mx.dequantize(
                w,
                self.scales,
                self.biases,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                dtype=mx.bfloat16,
            )
            out = x_bf @ dense.T
            if "bias" in self:
                out = out + self["bias"]
            return out
        x_fb = x.astype(self.scales.dtype) if (x.dtype == _MX_F16 and self.scales.dtype == _MX_BF16) else x
        return super().__call__(x_fb)


_G13_STOCK_F32_SENTINEL = object()
_G13_UNBUILT_SENTINEL = object()


def _get_m1_qmv_plan(bits: int, m_rows: int, n_out: int, k_in: int, scales_dtype: Any) -> Any:
    """Build cached oMLX `m1_verify_qmv` Metal dispatch plan (Wave 16/17 G13 compat!)."""
    if (
        bits not in (4, 8)
        or (k_in & 511) != 0
        or (n_out & 15) != 0
        or scales_dtype != _MX_BF16
    ):
        return None
    try:
        from omlx.patches.m1_verify_qmv import _kernel as _m1_qmv_kernel, geometry as _m1_qmv_geom
    except Exception:
        return None
    rpsg, nsg = _m1_qmv_geom(m_rows, bits, n_out)
    kernel = _m1_qmv_kernel(m_rows, bits, rpsg, nsg)
    return (
        kernel,
        [("T", _MX_BF16)],
        (32, (n_out // (rpsg * nsg)) * nsg, 1),
        (32, nsg, 1),
        [(m_rows, n_out)],
        [_MX_BF16],
    )


class G13TrunkQ8Linear(G13PrefillQ8Linear):
    """Wave 6/8/14 (`C8-1` + `W8-D0` + `W8-P3` + `W14-D0`) unified M1 Max G13 prefill + decode linear.

    - Long prefill (`rows >= _prefill_min_rows`): `"dequant"` (`C7-1`) or `"mma"` (`W8-P3` / `W14-P1`
      fused TG-SRAM `simdgroup_half8x8`, zero 108 MiB scratch!).
    - Decode / MTP verify (`1 <= rows <= MAX_SKINNY_Q8_M`): pre-baked per-instance fast dispatch
      (`W14-D0`, ~3x lower Python CPU graph-build overhead!) — bypasses `nn.Module.__getattr__` and
      `mx.default_device()` on `stock_bf16` and caches `(kernel, tpl, grid, tg, osh, odt)` on custom
      routes, automatically invalidating on any weight/scales/biases/bias/route/prefill mutation!
    """

    _prefill_min_rows: int = DEFAULT_G13_PREFILL_MIN_ROWS
    _prefill_mma_min_rows: int = DEFAULT_G13_PREFILL_MMA_MIN_ROWS
    _prefill_mode: str = DEFAULT_G13_PREFILL_MODE
    _prefill_mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT
    _decode_routes: dict[int, str] | str | None = None
    _decode_lane_mode: str = "auto"
    _decode_tg_8lane: int | None = None
    # Single packed tuple avoids 11+ nn.Module.__getattr__ hops per linear!
    _f: Any = None

    def _rebuild_fast_cache(self, w: Any, s: Any, b: Any, bias: Any) -> tuple[Any, ...]:
        bits = int(self.bits)
        gs = int(self.group_size)
        mode = self.mode
        n_out = w.shape[0]
        k_in = s.shape[1] * gs
        pmode = self._prefill_mode
        pmin = self._prefill_min_rows
        pmma_min = self._prefill_mma_min_rows
        cutoff = pmma_min if (pmode == "hybrid" and pmma_min < pmin) else pmin
        routes_src = self._decode_routes
        routes = DEFAULT_G13_TRUNK_DECODE_ROUTES if routes_src is None else routes_src
        can_custom = (
            mode == "affine"
            and bits in (4, 8)
            and gs == Q8_GROUP_SIZE
            and (k_in & 63) == 0
            and b is not None
        )
        if isinstance(routes, str):
            rnames = [routes] * (MAX_SKINNY_Q8_M + 1)
            is_dict_routes = False
        else:
            rnames = ["stock_bf16"] + [routes.get(m, "stock_bf16") for m in range(1, MAX_SKINNY_Q8_M + 1)]
            is_dict_routes = isinstance(routes_src, dict)
        is_stock = (not can_custom) or all(rn == "stock_bf16" for rn in rnames[1:])
        plans: list[Any] = [None] * (MAX_SKINNY_Q8_M + 1)
        plans_f16: list[Any] = [None] * (MAX_SKINNY_Q8_M + 1)
        if not is_stock:
            for m in range(1, MAX_SKINNY_Q8_M + 1):
                rn = rnames[m]
                if rn == "stock_bf16":
                    plans[m] = None
                    plans_f16[m] = None
                elif rn == "stock_f32":
                    plans[m] = _G13_STOCK_F32_SENTINEL
                    plans_f16[m] = _G13_STOCK_F32_SENTINEL
                else:
                    plans[m] = _G13_UNBUILT_SENTINEL
                    plans_f16[m] = _G13_UNBUILT_SENTINEL
        f = (
            w, s, b, bias, routes_src,
            bits, gs, mode, n_out, k_in, cutoff,
            is_stock, is_dict_routes, (w.nbytes > 64 and s.nbytes > 64),
            rnames, plans, self._decode_lane_mode, self._decode_tg_8lane,
            pmode, pmin, pmma_min, self._prefill_mma_variant, plans_f16,
        )
        object.__setattr__(self, "_f", f)
        return f

    def __call__(self, x: mx.array) -> mx.array:
        w = dict.__getitem__(self, "weight")
        og = object.__getattribute__
        f = og(self, "_f")
        if (
            f is None
            or w is not f[0]
            or dict.__getitem__(self, "scales") is not f[1]
            or dict.get(self, "biases") is not f[2]
            or dict.get(self, "bias") is not f[3]
            or og(self, "_decode_routes") is not f[4]
            or og(self, "_prefill_mode") != f[18]
            or og(self, "_prefill_min_rows") != f[19]
            or og(self, "_prefill_mma_min_rows") != f[20]
            or og(self, "_prefill_mma_variant") != f[21]
            or og(self, "_decode_lane_mode") != f[16]
            or og(self, "_decode_tg_8lane") != f[17]
        ):
            f = self._rebuild_fast_cache(w, dict.__getitem__(self, "scales"), dict.get(self, "biases"), dict.get(self, "bias"))

        s = f[1]
        b = f[2]
        bias = f[3]
        shp = x.shape
        nd = len(shp)
        if nd == 3:
            rows = shp[0] * shp[1]
            k_in = shp[2]
        elif nd == 2:
            rows = shp[0]
            k_in = shp[1]
        elif nd > 3:
            k_in = shp[-1]
            rows = (x.size // k_in) if k_in > 0 else 0
        else:
            out = _qmm_safe(x, w, s, b, transpose=True, group_size=f[6], bits=f[5], mode=f[7])
            return (out + bias) if bias is not None else out

        if rows >= f[10]:
            return G13PrefillQ8Linear.__call__(self, x)

        # Fast path 1 (~100+ stock_bf16 linears/step): ZERO mx.default_device(), ZERO nn.Module.__getattr__!
        if f[11]:
            out = _qmm_safe(x, w, s, b, transpose=True, group_size=f[6], bits=f[5], mode=f[7])
            return (out + bias) if bias is not None else out

        xdt = x.dtype
        if 1 <= rows <= MAX_SKINNY_Q8_M and (xdt == _MX_BF16 or xdt == _MX_F16) and k_in == f[9]:
            if f[12] and f[4].get(rows, "stock_bf16") != f[14][rows]:
                f = self._rebuild_fast_cache(w, s, b, bias)
            is_f16 = xdt == _MX_F16
            plan_arr = f[22] if is_f16 else f[15]
            plan = plan_arr[rows]
            if plan is None:
                out = _qmm_safe(x, w, s, b, transpose=True, group_size=f[6], bits=f[5], mode=f[7])
                return (out + bias) if bias is not None else out
            if mx.default_device() == _MX_GPU:
                if plan is _G13_STOCK_F32_SENTINEL:
                    out = mx.quantized_matmul(
                        x.astype(_MX_F32), w, scales=s, biases=b,
                        transpose=True, group_size=f[6], bits=f[5], mode=f[7],
                    ).astype(_MX_BF16)
                    return (out + bias) if bias is not None else out
                route = f[14][rows]
                if route == "m1_qmv":
                    if f[13] and x.nbytes > 64:
                        if f[15][rows] is _G13_UNBUILT_SENTINEL:
                            f[15][rows] = _get_m1_qmv_plan(f[5], rows, f[8], f[9], s.dtype)
                        m1_plan = f[15][rows]
                        if m1_plan is not None:
                            kernel, tpl, grid, tg, osh, odt = m1_plan
                            x_bf = x.astype(_MX_BF16) if is_f16 else x
                            x_2d = x_bf if nd == 2 else x_bf.reshape(rows, k_in)
                            (out_2d,) = kernel(inputs=[x_2d, w, s, b], template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt)
                            out = out_2d if nd == 2 else out_2d.reshape((*shp[:-1], f[8]))
                            return (out + bias) if bias is not None else out
                elif route in _W12_TRUNK_DECODE_SET:
                    if f[13] and x.nbytes > 64:
                        if is_f16:
                            if plan is _G13_UNBUILT_SENTINEL:
                                need_cast = True
                                if route in _W21_TRUNK_DECODE_SET:
                                    if _w21_can_dispatch(f[5], route, f[8], f[9]):
                                        need_cast = False
                                elif route in _W16_TRUNK_DECODE_SET:
                                    rpsg, nsg, _, _, _, _ = _w16_m1_spec(route)
                                    kw_est = f[9] >> (3 if f[5] == 4 else 2)
                                    if (f[8] % (rpsg * nsg)) == 0 and (f[8] * kw_est) < 0x7FFF_0000 and _w16_k_bucket(f[9]) >= 1:
                                        need_cast = False
                                base_plan = _get_w12_multirow_q_plan(
                                    bits=f[5], variant=route, out_mode="bf16",
                                    m_rows=rows, n_out=f[8], k_in=f[9], scales_dtype=s.dtype,
                                    x_dtype=_MX_BF16 if need_cast else _MX_F16,
                                )
                                plan = (need_cast, base_plan)
                                plan_arr[rows] = plan
                            need_cast, (kernel, tpl, grid, tg, osh, odt) = plan
                            x_in = x.astype(_MX_BF16) if need_cast else x
                            x_2d = x_in if nd == 2 else x_in.reshape(rows, k_in)
                            (out_2d,) = kernel(inputs=[x_2d, w, s, b], template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt)
                            out = out_2d if nd == 2 else out_2d.reshape((*shp[:-1], f[8]))
                            return (out + bias) if bias is not None else out
                        if plan is _G13_UNBUILT_SENTINEL:
                            plan = _get_w12_multirow_q_plan(
                                bits=f[5], variant=route, out_mode="bf16",
                                m_rows=rows, n_out=f[8], k_in=f[9], scales_dtype=s.dtype,
                                x_dtype=_MX_BF16,
                            )
                            plan_arr[rows] = plan
                        kernel, tpl, grid, tg, osh, odt = plan
                        x_2d = x if nd == 2 else x.reshape(rows, k_in)
                        (out_2d,) = kernel(inputs=[x_2d, w, s, b], template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt)
                        out = out_2d if nd == 2 else out_2d.reshape((*shp[:-1], f[8]))
                        return (out + bias) if bias is not None else out
                elif f[5] == Q8_BITS:
                    x_bf = x.astype(_MX_BF16) if is_f16 else x
                    x_2d = x_bf if nd == 2 else x_bf.reshape(rows, k_in)
                    out_2d = _dispatch_q8_metal(
                        x_2d, w, s, b, out_mode="bf16", out_dtype=_MX_BF16,
                        lane_mode=f[16], threadgroup_size=f[17], variant=route,
                    )
                    out = out_2d if nd == 2 else out_2d.reshape((*shp[:-1], f[8]))
                    return (out + bias) if bias is not None else out

        out = _qmm_safe(x, w, s, b, transpose=True, group_size=f[6], bits=f[5], mode=f[7])
        return (out + bias) if bias is not None else out


class SkinnyQ8Linear(nn.QuantizedLinear):
    """Drop-in `nn.QuantizedLinear` subclass using `skinny_q8_gemv` for M=2..6 BF16 calls.

    Preserves `isinstance(m, nn.QuantizedLinear) == True`, exact parameter tree
    (`weight`, `scales`, `biases`, optional `bias`), safetensors serialization,
    and `mx.compile` compatibility.
    """

    def __call__(self, x: mx.array) -> mx.array:
        if (
            not self.training
            and self.mode == "affine"
            and self.bits == Q8_BITS
            and self.group_size == Q8_GROUP_SIZE
            and x.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            bias = self["bias"] if "bias" in self else None
            return skinny_q8_gemv(
                x, self.weight, self.scales, self.biases,
                bias=bias, group_size=self.group_size, bits=self.bits,
            )
        return super().__call__(x)


def is_q8_affine_linear(mod: Any) -> bool:
    """Return True if `mod` is a bias-free affine Q8(gs=64) `nn.QuantizedLinear`."""
    return (
        isinstance(mod, nn.QuantizedLinear)
        and "bias" not in mod
        and getattr(mod, "mode", None) == "affine"
        and getattr(mod, "bits", None) == Q8_BITS
        and getattr(mod, "group_size", None) == Q8_GROUP_SIZE
    )


def is_q_affine_linear(mod: Any) -> bool:
    """Return True if `mod` is a bias-free affine Q4 or Q8(gs=64) `nn.QuantizedLinear` (`W14-P1`)."""
    return (
        isinstance(mod, nn.QuantizedLinear)
        and "bias" not in mod
        and getattr(mod, "mode", None) == "affine"
        and getattr(mod, "bits", None) in (4, Q8_BITS)
        and getattr(mod, "group_size", None) == Q8_GROUP_SIZE
    )


def linear_q8_or_bf16(linear: nn.Module, x: mx.array) -> mx.array:
    """Unified linear helper: dispatches affine Q8(gs=64) to `skinny_q8_gemv`."""
    if (
        not linear.training
        and is_q8_affine_linear(linear)
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    ):
        return skinny_q8_gemv(
            x, linear.weight, linear.scales, linear.biases,
            group_size=linear.group_size, bits=linear.bits,
        )
    return linear(x)


def skinny_q8_linear_fn(x: mx.array, linear: nn.Module) -> mx.array:
    """Hook matching `kernel-gdp` / `kernel-dsa` `q8_linear_fn(x, linear)` signature.

    Directly passable as `q8_linear_fn=skinny_q8_linear_fn` to
    `project_gdp_inputs_split`, `gdp_layer_forward_fused`, and
    `project_dsa_qkv_ik_w_fused` (or skipped altogether when `SkinnyQ8Linear`
    is installed on the layer!).
    """
    return linear_q8_or_bf16(linear, x)


def _resolve_parent(root: Any, parent_parts: list[str]) -> Any:
    cur = root
    for part in parent_parts:
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    return cur


def _set_submodule_attr(parent: Any, attr: str, value: Any) -> None:
    if isinstance(parent, list):
        parent[int(attr)] = value
    elif isinstance(parent, dict):
        parent[attr] = value
    else:
        setattr(parent, attr, value)


def _should_skip_q8_path(
    path: str,
    *,
    quantize_lm_head: bool,
    include_mtp: bool,
    exclude_suffixes: tuple[str, ...],
    extra_skip: set[str],
) -> tuple[bool, str]:
    parts = path.split(".")
    if path in extra_skip:
        return True, "other"
    if any(tok in parts for tok in _Q8_ALWAYS_SKIP_TOKENS):
        return True, "other"
    if "lm_head" in parts and not quantize_lm_head:
        return True, "other"
    if "mtp" in parts and not include_mtp:
        return True, "other"
    dot_path = "." + path
    if any(dot_path.endswith(sfx) for sfx in exclude_suffixes):
        return True, "sensitive"
    return False, ""


def parse_q4_trunk_groups(
    q4_groups: str | tuple[str, ...] | list[str] | set[str] | None = None,
) -> tuple[str, ...]:
    """Resolve `W7-D4` selective Q4(gs=64) bulk-trunk group names.

    When `q4_groups is None`, reads `OMLX_ML5_TRUNK_Q4_GROUPS` (default empty -> pure Q8).
    Valid group names: `"gdp_wqkv"`, `"shared"`, `"shared_w1"`, `"shared_w2"`, `"dense_w1"`,
    `"dense"` (or `"none"` / `"off"` / `"0"` / `""` for pure Q8). Raises `ValueError` on
    any unknown group name so typos never silently fall back.
    """
    if q4_groups is None:
        raw: Any = os.environ.get(Q4_TRUNK_GROUPS_ENV, "")
    else:
        raw = q4_groups

    if isinstance(raw, str):
        tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in raw if str(tok).strip()]

    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok in ("none", "off", "0", "false"):
            continue
        if tok not in Q4_TRUNK_GROUP_SUFFIXES:
            raise ValueError(
                f"Unknown Q4 trunk group {tok!r}; expected subset of {sorted(Q4_TRUNK_GROUP_SUFFIXES)}"
            )
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return tuple(out)


def _q4_suffixes_for_groups(groups: tuple[str, ...]) -> tuple[str, ...]:
    if not groups:
        return ()
    sfx: list[str] = []
    for g in groups:
        sfx.extend(Q4_TRUNK_GROUP_SUFFIXES[g])
    return tuple(sfx)


def _matches_q4_group(path: str, q4_suffixes: tuple[str, ...]) -> bool:
    if not q4_suffixes:
        return False
    parts = path.split(".")
    if "lm_head" in parts or "mtp" in parts:
        return False
    dot_path = "." + path
    return any(dot_path.endswith(sfx) for sfx in q4_suffixes)


def quantize_layer_q8_affine(
    layer: nn.Module,
    *,
    prefix: str = "",
    use_skinny_q8_linear: bool = True,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    q4_groups: str | tuple[str, ...] | list[str] | set[str] | None = None,
    q4_bits: int = 4,
    q4_group_size: int = Q8_GROUP_SIZE,
    stream_eval: bool = True,
    exclude_suffixes: tuple[str, ...] = Q8_FLOAT_EXCLUDE_SUFFIXES,
    extra_skip: set[str] | None = None,
) -> dict[str, Any]:
    """Stream-quantize bulk BF16 `nn.Linear`s in a single decoder layer to affine Q8(gs=64)
    (with optional `W7-D4` selective Q4(gs=64) on `OMLX_ML5_TRUNK_Q4_GROUPS`).

    Skips Mistral's sensitive structural modules (`w_decay_beta`, `conv1d`, `indexer.wk`,
    `indexer.weights_proj`, `mlp.gate`) and leaves MXFP4 `SwitchLinear` / `QuantizedSwitchLinear`
    routed experts 100% untouched. Immediately evaluates and drops each BF16 weight when
    `stream_eval=True` so peak load RAM never holds BF16 + Q8/Q4 simultaneously.
    """
    modules_by_path: dict[str, Any] = dict(layer.named_modules())
    skip_set = extra_skip or set()
    active_q4 = parse_q4_trunk_groups(q4_groups)
    q4_suffixes = _q4_suffixes_for_groups(active_q4)

    quantized_paths: list[str] = []
    q4_paths: list[str] = []
    skipped_sensitive: list[str] = []
    skipped_other: list[str] = []
    bytes_before = 0
    bytes_after = 0
    q4_bytes_after = 0

    for rel_path, mod in list(modules_by_path.items()):
        if not rel_path:
            continue
        if not isinstance(mod, nn.Linear) or isinstance(mod, nn.QuantizedLinear):
            continue
        full_path = f"{prefix}.{rel_path}" if prefix else rel_path
        skip, reason = _should_skip_q8_path(
            full_path,
            quantize_lm_head=False,
            include_mtp=True,
            exclude_suffixes=exclude_suffixes,
            extra_skip=skip_set,
        )
        if skip:
            (skipped_sensitive if reason == "sensitive" else skipped_other).append(full_path)
            continue
        if not hasattr(mod, "weight") or mod.weight.dtype != mx.bfloat16:
            skipped_other.append(full_path)
            continue

        use_q4 = _matches_q4_group(full_path, q4_suffixes) and (mod.weight.shape[1] % q4_group_size == 0)
        eff_bits = q4_bits if use_q4 else bits
        eff_gs = q4_group_size if use_q4 else group_size
        if mod.weight.shape[1] % eff_gs != 0:
            skipped_other.append(full_path)
            continue

        parts = rel_path.split(".")
        leaf = parts[-1]
        parent = _resolve_parent(layer, parts[:-1])

        w_bytes = mod.weight.nbytes
        qlin = nn.QuantizedLinear.from_linear(mod, group_size=eff_gs, bits=eff_bits, mode="affine")
        if use_skinny_q8_linear and eff_bits == Q8_BITS and eff_gs == Q8_GROUP_SIZE:
            qlin.__class__ = SkinnyQ8Linear
        if stream_eval:
            mx.eval(qlin.weight, qlin.scales, qlin.biases)
        _set_submodule_attr(parent, leaf, qlin)
        del mod

        q_bytes = qlin.weight.nbytes + qlin.scales.nbytes + qlin.biases.nbytes
        bytes_before += w_bytes
        bytes_after += q_bytes
        quantized_paths.append(full_path)
        if use_q4:
            q4_paths.append(full_path)
            q4_bytes_after += q_bytes

    return {
        "quantized_count": len(quantized_paths),
        "bf16_mib_before": bytes_before / (1024**2),
        "q8_mib_after": bytes_after / (1024**2),
        "total_mib_after": bytes_after / (1024**2),
        "saved_mib": (bytes_before - bytes_after) / (1024**2),
        "quantized_paths": quantized_paths,
        "q4_groups": active_q4,
        "q4_count": len(q4_paths),
        "q4_paths": q4_paths,
        "q4_mib_after": q4_bytes_after / (1024**2),
        "q8_only_count": len(quantized_paths) - len(q4_paths),
        "q8_only_mib_after": (bytes_after - q4_bytes_after) / (1024**2),
        "skipped_sensitive": skipped_sensitive,
        "skipped_other": skipped_other,
    }


def quantize_trunk_q8_affine(
    model: nn.Module,
    *,
    quantize_lm_head: bool = True,
    include_mtp: bool = False,
    use_skinny_q8_linear: bool = True,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    q4_groups: str | tuple[str, ...] | list[str] | set[str] | None = None,
    q4_bits: int = 4,
    q4_group_size: int = Q8_GROUP_SIZE,
    stream_eval: bool = True,
    exclude_suffixes: tuple[str, ...] = Q8_FLOAT_EXCLUDE_SUFFIXES,
    skip_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Stream-quantize NemoChonk-Nano's bulk BF16 trunk (+ optional `lm_head`) to affine Q8(gs=64),
    with optional `W7-D4` Track 2B selective `Q4(gs=64)` via `q4_groups` / `OMLX_ML5_TRUNK_Q4_GROUPS`.

    - Leaves 100% of MXFP4 routed experts, `PagedEmbedding`/`Embedding`, vision tower,
      MTP (unless `include_mtp=True`), and Mistral's sensitive structural modules
      (`w_decay_beta`, `conv1d`, `indexer.wk`, `indexer.weights_proj`, `mlp.gate`)
      completely untouched!
    - Selective `Q4` (`q4_groups="gdp_wqkv"` or `"gdp_wqkv,shared"`) NEVER touches `lm_head`,
      `DSA`, `GDP o_proj`, `MoE down/up`, or `Dense FFN w2` (unless explicitly requested),
      saving `-880` to `-1,194 MiB` to fund 100% bit-exact resident BF16 `nn.Embedding`!
    - Keeps `lm_head` as plain `nn.QuantizedLinear` (so `_project_logits` dispatches to
      `q8_decode_head`). Streams one module at a time with immediate `mx.eval`.
    """
    modules_by_path: dict[str, Any] = dict(model.named_modules())
    extra_skip = skip_paths or set()
    active_q4 = parse_q4_trunk_groups(q4_groups)
    q4_suffixes = _q4_suffixes_for_groups(active_q4)

    quantized_paths: list[str] = []
    q4_paths: list[str] = []
    skipped_sensitive: list[str] = []
    skipped_other: list[str] = []
    bytes_before = 0
    bytes_after = 0
    q4_bytes_after = 0

    for path, mod in list(modules_by_path.items()):
        if not path:
            continue
        if not isinstance(mod, nn.Linear) or isinstance(mod, nn.QuantizedLinear):
            continue
        skip, reason = _should_skip_q8_path(
            path,
            quantize_lm_head=quantize_lm_head,
            include_mtp=include_mtp,
            exclude_suffixes=exclude_suffixes,
            extra_skip=extra_skip,
        )
        if skip:
            (skipped_sensitive if reason == "sensitive" else skipped_other).append(path)
            continue
        if not hasattr(mod, "weight") or mod.weight.dtype != mx.bfloat16:
            skipped_other.append(path)
            continue

        parts = path.split(".")
        leaf = parts[-1]
        parent = _resolve_parent(model, parts[:-1])
        is_lm_head = "lm_head" in parts

        use_q4 = (
            not is_lm_head
            and _matches_q4_group(path, q4_suffixes)
            and (mod.weight.shape[1] % q4_group_size == 0)
        )
        eff_bits = q4_bits if use_q4 else bits
        eff_gs = q4_group_size if use_q4 else group_size
        if mod.weight.shape[1] % eff_gs != 0:
            skipped_other.append(path)
            continue

        w_bytes = mod.weight.nbytes
        qlin = nn.QuantizedLinear.from_linear(mod, group_size=eff_gs, bits=eff_bits, mode="affine")
        if use_skinny_q8_linear and not is_lm_head and eff_bits == Q8_BITS and eff_gs == Q8_GROUP_SIZE:
            qlin.__class__ = SkinnyQ8Linear
        if stream_eval:
            mx.eval(qlin.weight, qlin.scales, qlin.biases)
        _set_submodule_attr(parent, leaf, qlin)
        del mod

        q_bytes = qlin.weight.nbytes + qlin.scales.nbytes + qlin.biases.nbytes
        bytes_before += w_bytes
        bytes_after += q_bytes
        quantized_paths.append(path)
        if use_q4:
            q4_paths.append(path)
            q4_bytes_after += q_bytes

    if stream_eval:
        gc.collect()
        mx.clear_cache()

    return {
        "quantized_count": len(quantized_paths),
        "bf16_mib_before": bytes_before / (1024**2),
        "q8_mib_after": bytes_after / (1024**2),
        "total_mib_after": bytes_after / (1024**2),
        "saved_mib": (bytes_before - bytes_after) / (1024**2),
        "quantized_paths": quantized_paths,
        "q4_groups": active_q4,
        "q4_count": len(q4_paths),
        "q4_paths": q4_paths,
        "q4_mib_after": q4_bytes_after / (1024**2),
        "q8_only_count": len(quantized_paths) - len(q4_paths),
        "q8_only_mib_after": (bytes_after - q4_bytes_after) / (1024**2),
        "skipped_sensitive": skipped_sensitive,
        "skipped_other": skipped_other,
    }


def install_g13_prefill_q8_linears(
    model: nn.Module,
    *,
    min_rows: int = DEFAULT_G13_PREFILL_MIN_ROWS,
    mma_min_rows: int = DEFAULT_G13_PREFILL_MMA_MIN_ROWS,
    prefill_mode: str = DEFAULT_G13_PREFILL_MODE,
    prefill_mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
    include_lm_head: bool = False,
    include_mtp: bool = False,
    exclude_paths: set[str] | None = None,
) -> dict[str, Any]:
    """In-place rebind affine Q4/Q6/Q8 `nn.QuantizedLinear`s to `G13PrefillQ8Linear` (`C7-1` / `W8-P3`).

    - `prefill_mode="dequant"` (default): C7-1 delayed BF16 dequant + `x @ dense.T`.
    - `prefill_mode="mma"` (`W8-P3`): fused TG-SRAM `simdgroup_half8x8` Q8/Q4 prefill MMA
      (ZERO transient BF16 weight scratch -> `max_scratch_mib = 0.0` for Q4/Q8!).
    - `prefill_mode="hybrid"`: uses `mma` for `mma_min_rows <= rows < min_rows` and `"dequant"`
      for `rows >= min_rows` (lower `mma_min_rows` to `32` or `48` to fix `T=64..127` cliff!).
    - Leaves `lm_head`, `mtp`, and vision modules untouched by default. Idempotent.
    """
    if min_rows <= 0:
        raise ValueError(f"min_rows must be > 0, got {min_rows}")
    if mma_min_rows <= 0:
        raise ValueError(f"mma_min_rows must be > 0, got {mma_min_rows}")
    if prefill_mode not in ("dequant", "mma", "hybrid"):
        raise ValueError(f"Unsupported prefill_mode={prefill_mode!r}; expected 'dequant', 'mma', or 'hybrid'")
    if prefill_mma_variant not in Q8_PREFILL_MMA_VARIANTS:
        raise ValueError(
            f"Unsupported prefill_mma_variant={prefill_mma_variant!r}; expected {Q8_PREFILL_MMA_VARIANTS}"
        )
    skip_set = exclude_paths or set()
    patched_paths: list[str] = []
    updated_paths: list[str] = []
    max_scratch_bytes = 0

    for path, mod in model.named_modules():
        if not path or not isinstance(mod, nn.QuantizedLinear):
            continue
        parts = path.split(".")
        if (
            path in skip_set
            or any(tok in parts for tok in _Q8_ALWAYS_SKIP_TOKENS)
            or (not include_lm_head and "lm_head" in parts)
            or (not include_mtp and "mtp" in parts)
        ):
            continue
        if (
            getattr(mod, "mode", None) != "affine"
            or getattr(mod, "bits", None) not in (4, 6, 8)
            or not hasattr(mod, "weight")
            or mod.weight.ndim != 2
            or getattr(mod, "scales", None) is None
            or getattr(mod, "biases", None) is None
        ):
            continue
        n_out = int(mod.weight.shape[0])
        k_in = int(mod.scales.shape[1]) * int(mod.group_size)
        uses_mma = (
            prefill_mode == "mma"
            and mod.bits in (4, 8)
            and mod.group_size == Q8_GROUP_SIZE
            and (k_in % Q8_GROUP_SIZE) == 0
        )
        if not uses_mma:
            max_scratch_bytes = max(max_scratch_bytes, n_out * k_in * 2)

        if type(mod) is G13PrefillQ8Linear:
            changed = (
                mod._prefill_min_rows != min_rows
                or mod._prefill_mma_min_rows != mma_min_rows
                or mod._prefill_mode != prefill_mode
                or mod._prefill_mma_variant != prefill_mma_variant
            )
            if changed:
                object.__setattr__(mod, "_prefill_min_rows", int(min_rows))
                object.__setattr__(mod, "_prefill_mma_min_rows", int(mma_min_rows))
                object.__setattr__(mod, "_prefill_mode", prefill_mode)
                object.__setattr__(mod, "_prefill_mma_variant", prefill_mma_variant)
                updated_paths.append(path)
            continue

        mod.__class__ = G13PrefillQ8Linear
        object.__setattr__(mod, "_prefill_min_rows", int(min_rows))
        object.__setattr__(mod, "_prefill_mma_min_rows", int(mma_min_rows))
        object.__setattr__(mod, "_prefill_mode", prefill_mode)
        object.__setattr__(mod, "_prefill_mma_variant", prefill_mma_variant)
        patched_paths.append(path)

    return {
        "patched_count": len(patched_paths),
        "updated_count": len(updated_paths),
        "min_rows": int(min_rows),
        "mma_min_rows": int(mma_min_rows),
        "prefill_mode": prefill_mode,
        "prefill_mma_variant": prefill_mma_variant,
        "max_scratch_mib": max_scratch_bytes / (1024**2),
        "patched_paths": patched_paths,
    }


def install_g13_trunk_q8_linears(
    model: nn.Module,
    *,
    prefill_min_rows: int = DEFAULT_G13_PREFILL_MIN_ROWS,
    prefill_mma_min_rows: int = DEFAULT_G13_PREFILL_MMA_MIN_ROWS,
    prefill_mode: str = DEFAULT_G13_PREFILL_MODE,
    prefill_mma_variant: str = DEFAULT_Q8_PREFILL_MMA_VARIANT,
    q4_prefill_mma_variant: str | None = None,
    decode_routes: dict[int, str] | str | None = None,
    q4_decode_routes: dict[int, str] | str | None = None,
    min_decode_n_out: int = 0,
    shape_decode_routes: dict[tuple[int, int], dict[int, str] | str] | None = None,
    decode_lane_mode: str = "auto",
    decode_tg_8lane: int | None = None,
    include_lm_head: bool = False,
    include_mtp: bool = False,
    exclude_paths: set[str] | None = None,
) -> dict[str, Any]:
    """In-place rebind affine Q4/Q6/Q8 `nn.QuantizedLinear`s to `G13TrunkQ8Linear` (`C8-1` / `W8-D0` / `W8-P3`).

    Combines G13 prefill (`"dequant"` or `W8-P3` `"mma"`) with surgical per-`(N, K, M)`
    decode routing (`min_decode_n_out` + `shape_decode_routes` so giant matrices like
    `GDP wqkv_gate [18432, 3072]` & `Dense w1 [12288, 3072]` can route to `u8x16_g64` /
    `u8x16_m123` / `u8x16_hw` while smaller matrices stay on zero-overhead `"stock_bf16"`!).
    """
    if prefill_min_rows <= 0:
        raise ValueError(f"prefill_min_rows must be > 0, got {prefill_min_rows}")
    if prefill_mode not in ("dequant", "mma", "hybrid"):
        raise ValueError(f"Unsupported prefill_mode={prefill_mode!r}; expected 'dequant', 'mma', or 'hybrid'")
    if prefill_mma_variant not in Q8_PREFILL_MMA_VARIANTS:
        raise ValueError(
            f"Unsupported prefill_mma_variant={prefill_mma_variant!r}; expected {Q8_PREFILL_MMA_VARIANTS}"
        )
    if q4_prefill_mma_variant is not None and q4_prefill_mma_variant not in Q8_PREFILL_MMA_VARIANTS:
        raise ValueError(
            f"Unsupported q4_prefill_mma_variant={q4_prefill_mma_variant!r}; expected {Q8_PREFILL_MMA_VARIANTS}"
        )
    valid_routes = {
        "stock_bf16", "stock_f32", "m1_qmv",
        "u8x16_g64", "u8x16_hw", "u8x16_hdot",
        "u8x16_m", "u8x16_q4", "u8x16_m123", "u8x16_mloop",
        "wide_u1", "wide_u0", "wide_s4",
        *W12_TRUNK_DECODE_VARIANTS,
        *W14_TRUNK_DECODE_VARIANTS,
        *W15_TRUNK_DECODE_VARIANTS,
        *W16_TRUNK_DECODE_VARIANTS,
        *W17_TRUNK_DECODE_VARIANTS,
        *W18_TRUNK_DECODE_VARIANTS,
        *W21_TRUNK_DECODE_VARIANTS,
    }

    def _validate_routes(r_spec: dict[int, str] | str) -> dict[int, str] | str:
        norm: dict[int, str] | str = r_spec if isinstance(r_spec, str) else dict(r_spec)
        vals = [norm] if isinstance(norm, str) else list(norm.values())
        for rv in vals:
            if rv not in valid_routes:
                raise ValueError(f"Unsupported decode route {rv!r}; expected one of {sorted(valid_routes)}")
        return norm

    eff_default_routes = _validate_routes(
        dict(DEFAULT_G13_TRUNK_DECODE_ROUTES) if decode_routes is None else decode_routes
    )
    eff_q4_routes = None if q4_decode_routes is None else _validate_routes(q4_decode_routes)
    eff_shape_routes: dict[tuple[int, ...], dict[int, str] | str] = {}
    if shape_decode_routes:
        for shp, r_spec in shape_decode_routes.items():
            if len(shp) == 3:
                eff_shape_routes[(int(shp[0]), int(shp[1]), int(shp[2]))] = _validate_routes(r_spec)
            else:
                eff_shape_routes[(int(shp[0]), int(shp[1]))] = _validate_routes(r_spec)

    skip_set = exclude_paths or set()
    patched_paths: list[str] = []
    updated_paths: list[str] = []
    custom_decode_paths: list[str] = []
    max_scratch_bytes = 0

    for path, mod in model.named_modules():
        if not path or not isinstance(mod, nn.QuantizedLinear):
            continue
        parts = path.split(".")
        if (
            path in skip_set
            or any(tok in parts for tok in _Q8_ALWAYS_SKIP_TOKENS)
            or (not include_lm_head and "lm_head" in parts)
            or (not include_mtp and "mtp" in parts)
        ):
            continue
        if (
            getattr(mod, "mode", None) != "affine"
            or getattr(mod, "bits", None) not in (4, 6, 8)
            or not hasattr(mod, "weight")
            or mod.weight.ndim != 2
            or getattr(mod, "scales", None) is None
            or getattr(mod, "biases", None) is None
        ):
            continue
        n_out = int(mod.weight.shape[0])
        k_in = int(mod.scales.shape[1]) * int(mod.group_size)
        uses_mma = (
            prefill_mode == "mma"
            and mod.bits in (4, 8)
            and mod.group_size == Q8_GROUP_SIZE
            and (k_in % Q8_GROUP_SIZE) == 0
        )
        if not uses_mma:
            max_scratch_bytes = max(max_scratch_bytes, n_out * k_in * 2)

        if (n_out, k_in, int(mod.bits)) in eff_shape_routes:
            mod_routes = eff_shape_routes[(n_out, k_in, int(mod.bits))]
        elif (n_out, k_in) in eff_shape_routes:
            mod_routes = eff_shape_routes[(n_out, k_in)]
        elif mod.bits == 4 and eff_q4_routes is not None and n_out >= min_decode_n_out:
            mod_routes = eff_q4_routes
        elif n_out >= min_decode_n_out:
            mod_routes = eff_default_routes
        else:
            mod_routes = "stock_bf16"

        if mod_routes != "stock_bf16":
            custom_decode_paths.append(path)

        mod_pvar = (
            q4_prefill_mma_variant
            if (mod.bits == 4 and q4_prefill_mma_variant is not None)
            else prefill_mma_variant
        )
        if type(mod) is G13TrunkQ8Linear:
            changed = (
                mod._prefill_min_rows != prefill_min_rows
                or mod._prefill_mma_min_rows != prefill_mma_min_rows
                or mod._prefill_mode != prefill_mode
                or mod._prefill_mma_variant != mod_pvar
                or mod._decode_routes != mod_routes
                or mod._decode_lane_mode != decode_lane_mode
                or mod._decode_tg_8lane != decode_tg_8lane
            )
            if changed:
                object.__setattr__(mod, "_prefill_min_rows", int(prefill_min_rows))
                object.__setattr__(mod, "_prefill_mma_min_rows", int(prefill_mma_min_rows))
                object.__setattr__(mod, "_prefill_mode", prefill_mode)
                object.__setattr__(mod, "_prefill_mma_variant", mod_pvar)
                object.__setattr__(mod, "_decode_routes", mod_routes)
                object.__setattr__(mod, "_decode_lane_mode", decode_lane_mode)
                object.__setattr__(mod, "_decode_tg_8lane", decode_tg_8lane)
                object.__setattr__(mod, "_f", None)
                updated_paths.append(path)
            continue

        mod.__class__ = G13TrunkQ8Linear
        object.__setattr__(mod, "_prefill_min_rows", int(prefill_min_rows))
        object.__setattr__(mod, "_prefill_mma_min_rows", int(prefill_mma_min_rows))
        object.__setattr__(mod, "_prefill_mode", prefill_mode)
        object.__setattr__(mod, "_prefill_mma_variant", mod_pvar)
        object.__setattr__(mod, "_decode_routes", mod_routes)
        object.__setattr__(mod, "_decode_lane_mode", decode_lane_mode)
        object.__setattr__(mod, "_decode_tg_8lane", decode_tg_8lane)
        object.__setattr__(mod, "_f", None)
        patched_paths.append(path)

    return {
        "patched_count": len(patched_paths),
        "updated_count": len(updated_paths),
        "custom_decode_count": len(custom_decode_paths),
        "prefill_min_rows": int(prefill_min_rows),
        "prefill_mma_min_rows": int(prefill_mma_min_rows),
        "prefill_mode": prefill_mode,
        "prefill_mma_variant": prefill_mma_variant,
        "decode_routes": eff_default_routes,
        "min_decode_n_out": int(min_decode_n_out),
        "max_scratch_mib": max_scratch_bytes / (1024**2),
        "patched_paths": patched_paths,
        "custom_decode_paths": custom_decode_paths,
    }


# ---------------------------------------------------------------------------
# Wave 17 (`W17-SPARSE-COL`): Zero-Barrier `simd_ballot + ctz + simd_shuffle`
# Column-Major Activation-Sparse `w2_col` Decode + Non-Transposed Prefill MMA
# ---------------------------------------------------------------------------
def _w17_sparse_col_spec(variant: str) -> tuple[int, int, str, int, bool, bool]:
    """Return `(bn, nsg, mode, split_k, zl2, m_major)` for W17/W19 sparse col variants."""
    specs: dict[str, tuple[int, int, str, int, bool, bool]] = {
        "bal_b64_s4":        (64,  4, "union", 1, False, False),
        "bal_b64_s8":        (64,  8, "union", 1, False, False),
        "bal_b128_s4":       (128, 4, "union", 1, False, False),
        "bal_b128_s8":       (128, 8, "union", 1, False, False),
        "bal_b256_s4":       (256, 4, "union", 1, False, False),
        "bal_b256_s8":       (256, 8, "union", 1, False, False),
        # Wave 19 (`W19-DENSE-W2-SPARSE`) 32-core M1 Max high-occupancy variants (48-96+ TGs!)
        "tok_b128_s4_z2":    (128, 4, "tok",   1, True,  False),
        "tok_b128_s4_mm_z2": (128, 4, "tok",   1, True,  True),
        "tok_b128_s8_z2":    (128, 8, "tok",   1, True,  False),
        "tok_b64_s4_z2":     (64,  4, "tok",   1, True,  False),
        "bal_b128_s4_sk2":   (128, 4, "union", 2, False, False),
        "bal_b128_s4_sk4":   (128, 4, "union", 4, False, False),
        "bal_b128_s8_sk2":   (128, 8, "union", 2, True,  False),
        "bal_b64_s8_z2":     (64,  8, "union", 1, True,  False),
    }
    if variant not in specs:
        raise ValueError(
            f"Unsupported W17/W19 sparse col variant={variant!r}; expected {W17_SPARSE_COL_VARIANTS + W19_SPARSE_COL_VARIANTS}"
        )
    return specs[variant]


def _make_w19_tok_sparse_col_source(
    *,
    bits: int,
    bn: int,
    nsg: int,
    zl2: bool,
    m_major: bool,
    has_residual: bool,
    h_is_f16: bool,
) -> str:
    """Wave 19 (`W19-DENSE-W2-SPARSE`) 1-dispatch per-token `w2_col` sparse kernel.

    - `grid = (N/BN, M)` or `(M, N/BN)` launches `24*M` (`48/72/96` TGs @ `M=2..4`) or
      `48*M` (`48..192` TGs!) -> fills ALL 32 M1 Max cores in 1 SINGLE dispatch!
    - Constant `M=1` register file (`float2`/`float4` = 2..4 acc regs regardless of `M`!),
      1 PSO across ALL `M=1..8`, skips `72.9%` per-token zeros (vs `50.8%` union @ `M=4`!),
      supports native `bfloat16` AND `float16` `h` + optional fused `+ residual`!
    """
    assert bits in (4, 8) and bn in (64, 128) and nsg in (4, 8)
    cpl = bn // 32
    nt = nsg * 32
    h_cvt = "float(as_type<half>(raw))" if h_is_f16 else "float(as_type<bfloat>(raw))"
    if m_major:
        coord = "const int m = int(threadgroup_position_in_grid.x);\n    const int n0 = int(threadgroup_position_in_grid.y) * BN;"
    else:
        coord = "const int n0 = int(threadgroup_position_in_grid.x) * BN;\n    const int m = int(threadgroup_position_in_grid.y);"
    store_expr = (
        "out[m * N + n0 + c] = bfloat(float(bfloat(s)) + float(residual[m * N + n0 + c]));"
        if has_residual
        else "out[m * N + n0 + c] = bfloat(s);"
    )
    if cpl == 2:
        vec_t = "float2"
        g_col_expr = "n0 >> 6"  # All 32 lanes share ONE SINGLE gs=64 group!
        if bits == 4:
            w_ptr = "    const device uchar* w_b = (const device uchar*)w_col;\n    const int Kb = Kw * 4;"
            def step(ak: str, suf: str) -> str:
                return f"""            const float sc{suf} = float(s_col[{ak} * Kg + g_col]), bi{suf} = float(b_col[{ak} * Kg + g_col]);
            const uchar wb{suf} = w_b[{ak} * Kb + (n0 >> 1) + int(lid)];
            const float2 wf{suf} = fma(float2(float(wb{suf} & 15u), float(wb{suf} >> 4)), sc{suf}, bi{suf});"""
        else:
            w_ptr = "    const device uchar2* w_b = (const device uchar2*)w_col;\n    const int Kb = Kw * 2;"
            def step(ak: str, suf: str) -> str:
                return f"""            const float sc{suf} = float(s_col[{ak} * Kg + g_col]), bi{suf} = float(b_col[{ak} * Kg + g_col]);
            const float2 wf{suf} = fma(float2(w_b[{ak} * Kb + (n0 >> 1) + int(lid)]), sc{suf}, bi{suf});"""
    else:
        vec_t = "float4"
        g_col_expr = "(n0 + int(lid) * 4) >> 6"
        if bits == 4:
            w_ptr = "    const device uint16_t* w_h = (const device uint16_t*)w_col;\n    const int Kh = Kw * 2;"
            def step(ak: str, suf: str) -> str:
                return f"""            const float sc{suf} = float(s_col[{ak} * Kg + g_col]), bi{suf} = float(b_col[{ak} * Kg + g_col]);
            const uint32_t wq{suf} = uint32_t(w_h[{ak} * Kh + (n0 >> 2) + int(lid)]);
            const float4 wf{suf} = fma(float4(float(wq{suf} & 15u), float((wq{suf} >> 4) & 15u), float((wq{suf} >> 8) & 15u), float((wq{suf} >> 12) & 15u)), sc{suf}, bi{suf});"""
        else:
            w_ptr = "    const device uint32_t* w_u = w_col;\n    const int Ku = Kw;"
            def step(ak: str, suf: str) -> str:
                return f"""            const float sc{suf} = float(s_col[{ak} * Kg + g_col]), bi{suf} = float(b_col[{ak} * Kg + g_col]);
            const float4 wf{suf} = fma(float4(as_type<uchar4>(w_u[{ak} * Ku + (n0 >> 2) + int(lid)])), sc{suf}, bi{suf});"""

    if zl2:
        wloop = f"""        while ((mask & (mask - 1u)) != 0u) {{
            const uint b0 = ctz(mask); mask &= (mask - 1u);
            const uint b1 = ctz(mask); mask &= (mask - 1u);
            const int ak0 = k0 + int(b0), ak1 = k0 + int(b1);
{step('ak0', '0')}
{step('ak1', '1')}
            acc = fma(wf0, simd_shuffle(hm_lane, b0), acc);
            acc = fma(wf1, simd_shuffle(hm_lane, b1), acc);
        }}
        if (mask != 0u) {{
            const uint b0 = ctz(mask);
            const int ak0 = k0 + int(b0);
{step('ak0', '0')}
            acc = fma(wf0, simd_shuffle(hm_lane, b0), acc);
        }}"""
    else:
        wloop = f"""        while (mask != 0u) {{
            const uint b0 = ctz(mask); mask &= (mask - 1u);
            const int ak0 = k0 + int(b0);
{step('ak0', '0')}
            acc = fma(wf0, simd_shuffle(hm_lane, b0), acc);
        }}"""

    return f"""
    constexpr int BN = {bn}, NSG = {nsg}, NT = {nt};
    const int K = h_shape[1], N = s_col_shape[1] * 64, Kw = w_col_shape[1], Kg = s_col_shape[1];
    {coord}
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lid = tid & 31u;
    const int g_col = {g_col_expr};
    const device uint16_t* h_row = (const device uint16_t*)h + m * K;
{w_ptr}
    threadgroup float red[NSG * BN];
    {vec_t} acc = 0.0f;

    for (int k0 = int(sg) * 32; k0 < K; k0 += NSG * 32) {{
        const uint16_t raw = h_row[k0 + int(lid)];
        const float hm_lane = {h_cvt};
        uint32_t mask = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot((raw & 0x7FFFu) != 0u)));
{wloop}
    }}
    ((threadgroup {vec_t}*)(red + int(sg) * BN))[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(tid); c < BN; c += NT) {{
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int w = 0; w < NSG; ++w) s += red[w * BN + c];
        {store_expr}
    }}
"""


def _get_w19_sparse_sk_reduce_kernel(*, split_k: int, has_residual: bool) -> Any:
    kname = f"m1max_w19_spcol_skred_{split_k}{'_add' if has_residual else ''}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        in_names = ["part", "residual"] if has_residual else ["part"]
        st = (
            "out[idx] = bfloat(float(bfloat(s)) + float(residual[idx]));"
            if has_residual
            else "out[idx] = bfloat(s);"
        )
        src = f"""
    const uint idx = thread_position_in_grid.x;
    const uint total = part_shape[1] * part_shape[2];
    if (idx >= total) return;
    float s = part[idx];
    #pragma clang loop unroll(full)
    for (uint k = 1u; k < {split_k}u; ++k) s += part[size_t(k) * size_t(total) + size_t(idx)];
    {st}
"""
        kernel = mx.fast.metal_kernel(
            name=kname, input_names=in_names, output_names=["out"], source=src
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def _make_w17_sparse_col_source(
    *,
    bits: int,
    m_val: int,
    bn: int,
    nsg: int,
    has_residual: bool = False,
    split_k: int = 1,
    zl2: bool = False,
    h_is_f16: bool = False,
) -> str:
    """Zero-barrier `simd_ballot + ctz + simd_shuffle` column-major activation-sparse `w2_col` decode kernel.

    - `w_col`: `[K, N // (32 // bits)]` `uint32` (quantized from `W.T` along `N`, `gs=64`, `0 B` extra RAM!)
    - `s_col`, `b_col`: `[K, N // 64]` (`T_META`)
    - Zero barriers in the entire `K` loop! Single `threadgroup_barrier` only in the `NSG` reduction epilogue.
    - 100% bit-exact zero skipping via hardware `simd_ballot` (`& 0x7FFFu` treats both `+0.0` & `-0.0` as zero)
      + `ctz(mask)` + `simd_shuffle` (0 second reads of `h`!).
    - Coalesced `128 B` cache-line loads (`BN=256` on Q4, `BN=128` on Q8) + FP32 accumulation (`1`-BF16-ULP parity!).
    """
    assert bits in (4, 8) and 1 <= m_val <= MAX_SKINNY_Q8_M and bn in (64, 128, 256) and nsg in (2, 4, 8)
    cpl = bn // 32
    n_threads = nsg * 32
    h_cvt = "float(as_type<half>(raw))" if h_is_f16 else "float(as_type<bfloat>(raw))"
    if split_k > 1:
        store_expr = "out[(sk * M + m) * N + n0 + c] = s;"
    elif has_residual:
        store_expr = "out[m * N + n0 + c] = bfloat(float(bfloat(s)) + float(residual[m * N + n0 + c]));"
    else:
        store_expr = "out[m * N + n0 + c] = bfloat(s);"

    if cpl == 2:
        acc_decl = "    float2 acc[M];\n    #pragma clang loop unroll(full)\n    for (int m = 0; m < M; ++m) acc[m] = 0.0f;"
        if bits == 4:
            w_ptr = "    const device uchar* w_b = (const device uchar*)w_col;\n    const int Kb = Kw * 4;"
            w_deq = """            const uchar wb = w_b[ak * Kb + (n0 >> 1) + int(lid)];
            const float2 wf = fma(float2(float(wb & 15u), float(wb >> 4)), sc_f, bi_f);"""
        else:
            w_ptr = "    const device uchar2* w_b = (const device uchar2*)w_col;\n    const int Kb = Kw * 2;"
            w_deq = """            const uchar2 wb = w_b[ak * Kb + (n0 >> 1) + int(lid)];
            const float2 wf = fma(float2(wb), sc_f, bi_f);"""
        fma_m = """            const float hm = simd_shuffle(hm_lane[m], b);
            acc[m] = fma(wf, hm, acc[m]);"""
        red_body = f"""    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {{
        ((threadgroup float2*)(red + int(sg) * BN))[lid] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BN; c += NT) {{
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (int w = 0; w < NSG; ++w) s += red[w * BN + c];
            {store_expr}
        }}
        if (m + 1 < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""
    elif cpl == 4:
        acc_decl = "    float4 acc[M];\n    #pragma clang loop unroll(full)\n    for (int m = 0; m < M; ++m) acc[m] = 0.0f;"
        if bits == 4:
            w_ptr = "    const device uint16_t* w_h = (const device uint16_t*)w_col;\n    const int Kh = Kw * 2;"
            w_deq = """            const uint32_t wq = uint32_t(w_h[ak * Kh + (n0 >> 2) + int(lid)]);
            const float4 wf = fma(float4(float(wq & 15u), float((wq >> 4) & 15u), float((wq >> 8) & 15u), float((wq >> 12) & 15u)), sc_f, bi_f);"""
        else:
            w_ptr = "    const device uint32_t* w_u = w_col;\n    const int Ku = Kw;"
            w_deq = """            const uint32_t wq = w_u[ak * Ku + (n0 >> 2) + int(lid)];
            const float4 wf = fma(float4(as_type<uchar4>(wq)), sc_f, bi_f);"""
        fma_m = """            const float hm = simd_shuffle(hm_lane[m], b);
            acc[m] = fma(wf, hm, acc[m]);"""
        red_body = f"""    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {{
        ((threadgroup float4*)(red + int(sg) * BN))[lid] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BN; c += NT) {{
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (int w = 0; w < NSG; ++w) s += red[w * BN + c];
            {store_expr}
        }}
        if (m + 1 < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""
    else:  # cpl == 8 (BN=256)
        acc_decl = """    float4 acc0[M], acc1[M];
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }"""
        if bits == 4:
            w_ptr = "    const device uint32_t* w_u = w_col;\n    const int Ku = Kw;"
            w_deq = """            const uint32_t wq = w_u[ak * Ku + (n0 >> 3) + int(lid)];
            const float4 wf0 = fma(float4(float(wq & 15u), float((wq >> 4) & 15u), float((wq >> 8) & 15u), float((wq >> 12) & 15u)), sc_f, bi_f);
            const float4 wf1 = fma(float4(float((wq >> 16) & 15u), float((wq >> 20) & 15u), float((wq >> 24) & 15u), float((wq >> 28) & 15u)), sc_f, bi_f);"""
        else:
            w_ptr = "    const device uint2* w_u = (const device uint2*)w_col;\n    const int Ku = Kw >> 1;"
            w_deq = """            const uint2 wq = w_u[ak * Ku + (n0 >> 3) + int(lid)];
            const float4 wf0 = fma(float4(as_type<uchar4>(wq.x)), sc_f, bi_f);
            const float4 wf1 = fma(float4(as_type<uchar4>(wq.y)), sc_f, bi_f);"""
        fma_m = """            const float hm = simd_shuffle(hm_lane[m], b);
            acc0[m] = fma(wf0, hm, acc0[m]);
            acc1[m] = fma(wf1, hm, acc1[m]);"""
        red_body = f"""    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {{
        threadgroup float4* dst = (threadgroup float4*)(red + int(sg) * BN + int(lid) * 8);
        dst[0] = acc0[m];
        dst[1] = acc1[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BN; c += NT) {{
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (int w = 0; w < NSG; ++w) s += red[w * BN + c];
            {store_expr}
        }}
        if (m + 1 < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""

    if split_k == 1:
        k_loop_open = "    for (int k0 = int(sg) * 32; k0 < K; k0 += NSG * 32) {"
    else:
        k_loop_open = f"""    const int sk = int(threadgroup_position_in_grid.y);
    const int k_chunk = ((K / 32 + {split_k} - 1) / {split_k}) * 32;
    const int k_start = sk * k_chunk;
    const int k_end = min(k_start + k_chunk, K);
    for (int k0 = k_start + int(sg) * 32; k0 < k_end; k0 += NSG * 32) {{"""

    if zl2 and cpl in (2, 4):
        w_deq_1 = (
            w_deq.replace("ak", "ak1")
            .replace("sc_f", "sc_f1")
            .replace("bi_f", "bi_f1")
            .replace(" wb =", " wb1 =")
            .replace("(wb", "(wb1")
            .replace(" wq =", " wq1 =")
            .replace("(wq", "(wq1")
            .replace(" wf =", " wf1 =")
        )
        fma_m_1 = fma_m.replace("wf,", "wf1,").replace(", b);", ", b1);").replace("hm =", "hm1 =").replace(", hm,", ", hm1,")
        while_block = f"""        while ((mask & (mask - 1u)) != 0u) {{
            const uint b = ctz(mask); mask &= (mask - 1u);
            const uint b1 = ctz(mask); mask &= (mask - 1u);
            const int ak = k0 + int(b);
            const int ak1 = k0 + int(b1);
            const float sc_f = float(s_col[ak * Kg + g_col]);
            const float bi_f = float(b_col[ak * Kg + g_col]);
            const float sc_f1 = float(s_col[ak1 * Kg + g_col]);
            const float bi_f1 = float(b_col[ak1 * Kg + g_col]);
{w_deq}
{w_deq_1}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
{fma_m}
{fma_m_1}
            }}
        }}
        if (mask != 0u) {{
            const uint b = ctz(mask);
            const int ak = k0 + int(b);
            const float sc_f = float(s_col[ak * Kg + g_col]);
            const float bi_f = float(b_col[ak * Kg + g_col]);
{w_deq}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
{fma_m}
            }}
        }}"""
    else:
        while_block = f"""        while (mask != 0u) {{
            const uint b = ctz(mask);
            mask &= (mask - 1u);
            const int ak = k0 + int(b);
            const float sc_f = float(s_col[ak * Kg + g_col]);
            const float bi_f = float(b_col[ak * Kg + g_col]);
{w_deq}
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {{
{fma_m}
            }}
        }}"""

    g_col_expr = "n0 >> 6" if cpl == 2 else "(n0 + int(lid) * CPL) >> 6"
    return f"""
    constexpr int M = {m_val}, BN = {bn}, NSG = {nsg}, NT = {n_threads}, CPL = {cpl};
    const int K = h_shape[1], N = s_col_shape[1] * 64, Kw = w_col_shape[1], Kg = s_col_shape[1];
    const int n0 = int(threadgroup_position_in_grid.x) * BN;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lid = tid & 31u;
    const int g_col = {g_col_expr};

    const device uint16_t* h_u16 = (const device uint16_t*)h;
{w_ptr}
    threadgroup float red[NSG * BN];
{acc_decl}

{k_loop_open}
        const int kk = k0 + int(lid);
        float hm_lane[M];
        uint nz_bits = 0u;
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {{
            const uint16_t raw = h_u16[m * K + kk];
            nz_bits |= (raw & 0x7FFFu);
            hm_lane[m] = {h_cvt};
        }}
        uint32_t mask = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(nz_bits != 0u)));
{while_block}
    }}
{red_body}
"""


def _get_w17_sparse_col_kernel(
    *,
    bits: int,
    m_val: int,
    variant: str,
    has_residual: bool = False,
    h_is_f16: bool = False,
) -> Any:
    bn, nsg, mode, split_k, zl2, m_major = _w17_sparse_col_spec(variant)
    h_tag = "_f16" if h_is_f16 else ""
    if mode == "tok":
        # 1 single PSO covers ALL M=1..8!
        kname = f"m1max_w19_spcol_q{bits}_{variant}{h_tag}{'_add' if has_residual else ''}"
    else:
        eff_res = has_residual and split_k == 1
        kname = f"m1max_w17_spcol_q{bits}_{variant}{h_tag}_{'add_' if eff_res else ''}m{m_val}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        eff_res = has_residual and (mode == "tok" or split_k == 1)
        in_names = ["h", "w_col", "s_col", "b_col"]
        if eff_res:
            in_names.append("residual")
        if mode == "tok":
            src = _make_w19_tok_sparse_col_source(
                bits=bits, bn=bn, nsg=nsg, zl2=zl2, m_major=m_major,
                has_residual=eff_res, h_is_f16=h_is_f16,
            )
        else:
            src = _make_w17_sparse_col_source(
                bits=bits, m_val=m_val, bn=bn, nsg=nsg, has_residual=eff_res,
                split_k=split_k, zl2=zl2, h_is_f16=h_is_f16,
            )
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out"],
            source=src,
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def _is_supported_col_q_gs64(
    w_col: mx.array,
    s_col: mx.array,
    b_col: mx.array,
    k_in: int,
    group_size: int,
    bits: int,
) -> bool:
    if group_size != Q8_GROUP_SIZE or bits not in (4, 8):
        return False
    if w_col.ndim != 2 or s_col.ndim != 2 or b_col.ndim != 2:
        return False
    if w_col.dtype != _MX_U32 or s_col.dtype != b_col.dtype or s_col.dtype not in _VALID_META_DTYPES:
        return False
    if w_col.shape[0] != k_in or s_col.shape[0] != k_in or b_col.shape != s_col.shape:
        return False
    n_out = s_col.shape[1] * Q8_GROUP_SIZE
    if n_out <= 0 or (n_out & 63) != 0:
        return False
    expected_kw = n_out >> (3 if bits == 4 else 2)
    return w_col.shape[1] == expected_kw


def q_sparse_col_gemv(
    h: mx.array,
    w_col: mx.array,
    s_col: mx.array,
    b_col: mx.array,
    *,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    variant: str = "bal_b256_s4",
) -> mx.array:
    """Wave 17 (`W17-SPARSE-COL`) zero-barrier `simd_ballot + ctz + simd_shuffle` column-major
    activation-sparse `Q4/Q8(gs=64)` GEMV (`M=1..8`, `out = h @ dequant(W_col)`).

    Designed for `4L Q8 dense_w2 [3072, 12288]` (51-73% ReLU^2 zero sparsity -> `2.0-3.0x` faster
    on decode, `1.06-1.14x` even at `0%` sparsity, `0 B` extra RAM, `0` extra quant!). Cleanly falls
    back to `mx.quantized_matmul(..., transpose=False)` on CPU, `M > 8`, or unsupported shapes/dtypes.
    """
    bn, nsg, mode, split_k, _, m_major = _w17_sparse_col_spec(variant)
    if s_col.ndim != 2:
        raise ValueError(f"Expected 2D s_col [K, N//64], got {s_col.shape}")
    n_out = int(s_col.shape[1]) * int(group_size)
    k_in = int(h.shape[-1])
    lead_shape = h.shape[:-1]
    out_shape = (*lead_shape, n_out)
    m_rows = _fast_m_rows(h)
    if m_rows == 0 or n_out == 0 or k_in == 0:
        out = mx.zeros(out_shape, dtype=_MX_BF16 if h.dtype == _MX_F16 else h.dtype)
        if bias is not None:
            out = out + bias
        return (out + residual) if residual is not None else out

    kw = int(w_col.shape[1]) if w_col.ndim == 2 else 0
    can_fuse_res = (
        residual is not None
        and bias is None
        and residual.dtype == _MX_BF16
        and residual.shape == out_shape
    )
    if (
        mx.default_device() == _MX_GPU
        and h.dtype in _VALID_X_DECODE_DTYPES
        and 1 <= m_rows <= MAX_SKINNY_Q8_M
        and (k_in & 31) == 0
        and (n_out % bn) == 0
        and (k_in * kw) < 0x7FFF_0000
        and h.nbytes > 64
        and w_col.nbytes > 64
        and s_col.nbytes > 64
        and _is_supported_col_q_gs64(w_col, s_col, b_col, k_in, group_size, bits)
    ):
        h_is_f16 = h.dtype == _MX_F16
        kernel = _get_w17_sparse_col_kernel(
            bits=bits, m_val=m_rows, variant=variant, has_residual=can_fuse_res, h_is_f16=h_is_f16
        )
        h_2d = h if h.ndim == 2 else h.reshape(m_rows, k_in)
        nt = nsg * 32
        if mode == "tok":
            inputs = [h_2d, w_col, s_col, b_col]
            if can_fuse_res:
                inputs.append(residual if residual.ndim == 2 else residual.reshape(m_rows, n_out))
            grid = (m_rows * nt, n_out // bn, 1) if m_major else ((n_out // bn) * nt, m_rows, 1)
            (out_2d,) = kernel(
                inputs=inputs,
                template=_TEMPLATE_T_META[s_col.dtype],
                grid=grid,
                threadgroup=(nt, 1, 1),
                output_shapes=[(m_rows, n_out)],
                output_dtypes=_OUT_DT_BF16,
            )
        elif split_k > 1:
            (part,) = kernel(
                inputs=[h_2d, w_col, s_col, b_col],
                template=_TEMPLATE_T_META[s_col.dtype],
                grid=((n_out // bn) * nt, split_k, 1),
                threadgroup=(nt, 1, 1),
                output_shapes=[(split_k, m_rows, n_out)],
                output_dtypes=_OUT_DT_F32,
            )
            rk = _get_w19_sparse_sk_reduce_kernel(split_k=split_k, has_residual=can_fuse_res)
            r_in = [part, residual if residual.ndim == 2 else residual.reshape(m_rows, n_out)] if can_fuse_res else [part]
            tot = m_rows * n_out
            (out_2d,) = rk(
                inputs=r_in,
                grid=(((tot + 255) // 256) * 256, 1, 1),
                threadgroup=_TG_256,
                output_shapes=[(m_rows, n_out)],
                output_dtypes=_OUT_DT_BF16,
            )
        else:
            inputs = [h_2d, w_col, s_col, b_col]
            if can_fuse_res:
                inputs.append(residual if residual.ndim == 2 else residual.reshape(m_rows, n_out))
            (out_2d,) = kernel(
                inputs=inputs,
                template=_TEMPLATE_T_META[s_col.dtype],
                grid=((n_out // bn) * nt, 1, 1),
                threadgroup=(nt, 1, 1),
                output_shapes=[(m_rows, n_out)],
                output_dtypes=_OUT_DT_BF16,
            )
        out = out_2d if h.ndim == 2 else out_2d.reshape(out_shape)
        if bias is not None:
            out = out + bias
        if residual is not None and not can_fuse_res:
            out = out + residual
        return out

    out = _qmm_safe(
        h, w_col, s_col, b_col,
        transpose=False, group_size=group_size, bits=bits, mode="affine",
    )
    if bias is not None:
        out = out + bias
    return (out + residual) if residual is not None else out


_W17_COL_PREFILL_SPECS: dict[str, tuple[int, int]] = {
    "m16n64_k32_col":    (16, 0),
    "m32n64_k32_col":    (32, 0),
    "m64n64_k32_col":    (64, 0),
    "m64n64_k32_col_p8": (64, 8),
}


def _make_w17_col_prefill_mma_source(*, bits: int, bm: int, pad: int) -> str:
    """Non-transposed column-major `W_col[K, N]` (gs=64 along N) prefill MMA kernel (`BN=64, BK=32`).

    Zero `simdgroup_load` transpose, zero weight dequant scratch (`0 B`!), `1` shared `gs=64`
    scale/bias per `k` row in `Bs`, coalesced 128-bit `uint4` (Q8) / 64-bit `uint2` (Q4) loads,
    plus uniform 16-byte alignment scalar fallback and `threadgroup_barrier` hygiene!
    """
    assert bits in (4, 8) and bm in (16, 32, 64) and pad in (0, 8)
    bn, bk, tg_threads = 64, 32, 128
    if bm == 64:
        wm, wn, tm, tn = 2, 2, 4, 4
    elif bm == 32:
        wm, wn, tm, tn = 2, 2, 2, 4
    else:
        wm, wn, tm, tn = 1, 4, 2, 2

    as_stride = bk + pad
    bs_stride = bn + pad
    as_elems = bm * as_stride
    bs_elems = bk * bs_stride
    sram_halfs = as_elems + bs_elems
    cs_rows = max(16, (min(bm, (sram_halfs // 2) // bn) // 16) * 16)
    sram_bytes = max(sram_halfs * 2, cs_rows * bn * 4)
    sram_u4 = (sram_bytes + 15) // 16

    a_chunks = bm * (bk // 8)
    a_iters = max(1, (a_chunks + tg_threads - 1) // tg_threads)
    ak_chunks = bk // 8

    if bits == 4:
        b_load_fast = """                {
                    const uint bk_l = tid >> 2, bn16 = tid & 3u;
                    const uint kr = k0 + bk_l;
                    const half sc_h = half(s_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const half bi_h = half(b_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const uint2 wq = ((const device uint2*)w_col)[size_t(kr) * size_t(Kw >> 1) + size_t(g_n * 4u + bn16)];
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bk_l * BS_STRIDE + bn16 * 16u);
                    const uchar4 q0 = as_type<uchar4>(wq.x);
                    const uchar4 q1 = as_type<uchar4>(wq.y);
                    const half4 dl0 = fma(half4(q0 & uchar4(15)), sc_h, bi_h);
                    const half4 dh0 = fma(half4(q0 >> uchar4(4)), sc_h, bi_h);
                    bdst[0] = half4(dl0.x, dh0.x, dl0.y, dh0.y);
                    bdst[1] = half4(dl0.z, dh0.z, dl0.w, dh0.w);
                    const half4 dl1 = fma(half4(q1 & uchar4(15)), sc_h, bi_h);
                    const half4 dh1 = fma(half4(q1 >> uchar4(4)), sc_h, bi_h);
                    bdst[2] = half4(dl1.x, dh1.x, dl1.y, dh1.y);
                    bdst[3] = half4(dl1.z, dh1.z, dl1.w, dh1.w);
                }"""
        b_load_sc = """                {
                    const uint bk_l = tid >> 2, bn16 = tid & 3u;
                    const uint kr = k0 + bk_l;
                    const half sc_h = half(s_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const half bi_h = half(b_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const size_t wb = size_t(kr) * size_t(Kw) + size_t(g_n * 8u + bn16 * 2u);
                    const uint32_t w0 = w_col[wb], w1 = w_col[wb + 1ul];
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bk_l * BS_STRIDE + bn16 * 16u);
                    const uchar4 q0 = as_type<uchar4>(w0), q1 = as_type<uchar4>(w1);
                    const half4 dl0 = fma(half4(q0 & uchar4(15)), sc_h, bi_h);
                    const half4 dh0 = fma(half4(q0 >> uchar4(4)), sc_h, bi_h);
                    bdst[0] = half4(dl0.x, dh0.x, dl0.y, dh0.y);
                    bdst[1] = half4(dl0.z, dh0.z, dl0.w, dh0.w);
                    const half4 dl1 = fma(half4(q1 & uchar4(15)), sc_h, bi_h);
                    const half4 dh1 = fma(half4(q1 >> uchar4(4)), sc_h, bi_h);
                    bdst[2] = half4(dl1.x, dh1.x, dl1.y, dh1.y);
                    bdst[3] = half4(dl1.z, dh1.z, dl1.w, dh1.w);
                }"""
    else:
        b_load_fast = """                {
                    const uint bk_l = tid >> 2, bn16 = tid & 3u;
                    const uint kr = k0 + bk_l;
                    const half sc_h = half(s_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const half bi_h = half(b_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const uint4 wq = ((const device uint4*)w_col)[size_t(kr) * size_t(Kw >> 2) + size_t(g_n * 4u + bn16)];
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bk_l * BS_STRIDE + bn16 * 16u);
                    bdst[0] = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
                    bdst[1] = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
                    bdst[2] = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
                    bdst[3] = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
                }"""
        b_load_sc = """                {
                    const uint bk_l = tid >> 2, bn16 = tid & 3u;
                    const uint kr = k0 + bk_l;
                    const half sc_h = half(s_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const half bi_h = half(b_col[size_t(kr) * size_t(Kg) + size_t(g_n)]);
                    const size_t wb = size_t(kr) * size_t(Kw) + size_t(g_n * 16u + bn16 * 4u);
                    threadgroup half4* bdst = (threadgroup half4*)(Bs + bk_l * BS_STRIDE + bn16 * 16u);
                    bdst[0] = fma(half4(as_type<uchar4>(w_col[wb + 0ul])), sc_h, bi_h);
                    bdst[1] = fma(half4(as_type<uchar4>(w_col[wb + 1ul])), sc_h, bi_h);
                    bdst[2] = fma(half4(as_type<uchar4>(w_col[wb + 2ul])), sc_h, bi_h);
                    bdst[3] = fma(half4(as_type<uchar4>(w_col[wb + 3ul])), sc_h, bi_h);
                }"""

    def _load_a(safe: bool, scalar: bool = False) -> str:
        lines = []
        for it in range(a_iters):
            idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
            guard = f"if ({idx_e} < {a_chunks}u) " if (a_chunks % tg_threads != 0 or a_chunks < tg_threads) else ""
            if scalar:
                body = """                        const size_t hb = size_t(m0 + am) * size_t(K) + size_t(k0 + (ak << 3));
                        threadgroup half* ad = As + am * AS_STRIDE + (ak << 3);
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) ad[i] = half(float(h[hb + i]));"""
            else:
                body = """                        const bf16x8 xv = x8[size_t(m0 + am) * size_t(K8) + size_t((k0 >> 3) + ak)];
                        adst[0] = half4(float4(xv.lo));
                        adst[1] = half4(float4(xv.hi));"""
            lines.append(f"""                {guard}{{
                    const uint idx = {idx_e};
                    const uint am = idx / {ak_chunks}u, ak = idx % {ak_chunks}u;
                    threadgroup half4* adst = (threadgroup half4*)(As + am * AS_STRIDE + (ak << 3));
                    if ({'m0 + am < M' if safe else 'true'}) {{
{body}
                    }} else {{
                        adst[0] = half4(0.0h);
                        adst[1] = half4(0.0h);
                    }}
                }}""")
        return "\n".join(lines)

    mma_body = f"""                #pragma unroll
                for (uint kk = 0u; kk < {bk}u; kk += 8u) {{
                    simdgroup_half8x8 a_frag[{tm}];
                    #pragma unroll
                    for (int i = 0; i < {tm}; ++i)
                        simdgroup_load(a_frag[i], As + (sg_row0 + i * 8) * AS_STRIDE + kk, AS_STRIDE);
                    #pragma unroll
                    for (int j = 0; j < {tn}; ++j) {{
                        simdgroup_half8x8 b_frag;
                        simdgroup_load(b_frag, Bs + kk * BS_STRIDE + sg_col0 + j * 8, BS_STRIDE);
                        #pragma unroll
                        for (int i = 0; i < {tm}; ++i)
                            simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag, acc[i][j]);
                    }}
                }}"""

    def _store_passes(scalar: bool = False) -> str:
        n_passes = bm // cs_rows
        passes = []
        for p in range(n_passes):
            rm0 = p * cs_rows
            rm1 = rm0 + cs_rows
            cs_chunks = cs_rows * (bn // 8)
            cs_iters = max(1, (cs_chunks + tg_threads - 1) // tg_threads)
            drains = []
            for it in range(cs_iters):
                idx_e = f"(tid + {it * tg_threads}u)" if it > 0 else "tid"
                guard = f"if ({idx_e} < {cs_chunks}u) " if (cs_chunks % tg_threads != 0 or cs_chunks < tg_threads) else ""
                if scalar:
                    st = """                    const size_t ob = size_t(gr) * size_t(N) + size_t(n0 + cc);
                    out[ob + 0ul] = bfloat(v0.x); out[ob + 1ul] = bfloat(v0.y);
                    out[ob + 2ul] = bfloat(v0.z); out[ob + 3ul] = bfloat(v0.w);
                    out[ob + 4ul] = bfloat(v1.x); out[ob + 5ul] = bfloat(v1.y);
                    out[ob + 6ul] = bfloat(v1.z); out[ob + 7ul] = bfloat(v1.w);"""
                else:
                    st = """                    bf16x8 bv;
                    bv.lo = metal::vec<bfloat, 4>(bfloat(v0.x), bfloat(v0.y), bfloat(v0.z), bfloat(v0.w));
                    bv.hi = metal::vec<bfloat, 4>(bfloat(v1.x), bfloat(v1.y), bfloat(v1.z), bfloat(v1.w));
                    *(device bf16x8*)(out + size_t(gr) * size_t(N) + size_t(n0 + cc)) = bv;"""
                drains.append(f"""            {guard}{{
                const uint idx = {idx_e};
                const uint cr = idx >> 3, cc = (idx & 7u) << 3;
                const uint gr = m0 + {rm0}u + cr;
                if (gr < M) {{
                    const float4 v0 = *(const threadgroup float4*)(Cs + cr * 64u + cc);
                    const float4 v1 = *(const threadgroup float4*)(Cs + cr * 64u + cc + 4u);
{st}
                }}
            }}""")
            passes.append(f"""        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_row0 >= {rm0}u && sg_row0 < {rm1}u) {{
            #pragma unroll
            for (int i = 0; i < {tm}; ++i)
                #pragma unroll
                for (int j = 0; j < {tn}; ++j)
                    simdgroup_store(acc[i][j], Cs + (sg_row0 - {rm0}u + i * 8) * 64u + sg_col0 + j * 8, 64u);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(drains)}""")
        return "\n".join(passes)

    return f"""
    constexpr uint BM = {bm}u, BN = {bn}u, BK = {bk}u;
    constexpr uint AS_STRIDE = {as_stride}u, BS_STRIDE = {bs_stride}u;
    const uint M = h_shape[0], K = h_shape[1], K8 = K >> 3;
    const uint Kg = s_col_shape[1], N = Kg * 64u, Kw = w_col_shape[1];
    const uint tiles_m = (M + BM - 1u) / BM;
    const uint tiles_n = N / BN;
    const uint3 tg_pos = threadgroup_position_in_grid;
    const uint tile_m = (tg_pos.y << 2) + (tg_pos.x & 3u);
    const uint tile_n = tg_pos.x >> 2;
    if (tile_m >= tiles_m || tile_n >= tiles_n) return;
    const uint m0 = tile_m * BM;
    const uint n0 = tile_n * BN;
    const uint g_n = tile_n;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_row0 = (sg / {wn}u) * {tm * 8}u;
    const uint sg_col0 = (sg % {wn}u) * {tn * 8}u;

    threadgroup uint4 sram[{sram_u4}];
    threadgroup half* As = (threadgroup half*)sram;
    threadgroup half* Bs = As + {as_elems}u;
    threadgroup float* Cs = (threadgroup float*)sram;

    simdgroup_float8x8 acc[{tm}][{tn}];
    #pragma unroll
    for (int i = 0; i < {tm}; ++i)
        #pragma unroll
        for (int j = 0; j < {tn}; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (((reinterpret_cast<ulong>(h) | reinterpret_cast<ulong>(w_col) | reinterpret_cast<ulong>(out)) & 15ul) != 0ul) {{
        for (uint k0 = 0u; k0 < K; k0 += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_load_a(True, scalar=True)}
{b_load_sc}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
        }}
{_store_passes(scalar=True)}
        return;
    }}

    const device bf16x8* x8 = (const device bf16x8*)h;
    if (m0 + BM <= M) {{
        for (uint k0 = 0u; k0 < K; k0 += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_load_a(False)}
{b_load_fast}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
        }}
    }} else {{
        for (uint k0 = 0u; k0 < K; k0 += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
{_load_a(True)}
{b_load_fast}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_body}
        }}
    }}
{_store_passes(scalar=False)}
"""


def _get_w17_col_prefill_mma_kernel(*, bits: int, variant: str) -> Any:
    if variant not in _W17_COL_PREFILL_SPECS:
        raise ValueError(
            f"Unsupported W17 col prefill MMA variant={variant!r}; expected {W17_COL_PREFILL_MMA_VARIANTS}"
        )
    bm, pad = _W17_COL_PREFILL_SPECS[variant]
    kname = f"m1max_w17_colmma_q{bits}_{variant}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["h", "w_col", "s_col", "b_col"],
            output_names=["out"],
            source=_make_w17_col_prefill_mma_source(bits=bits, bm=bm, pad=pad),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel
    return kernel


def q_col_prefill_mma(
    h: mx.array,
    w_col: mx.array,
    s_col: mx.array,
    b_col: mx.array,
    *,
    bias: mx.array | None = None,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    variant: str = "auto",
) -> mx.array:
    """Wave 17 (`W17-SPARSE-COL`) non-transposed column-major `Q4/Q8(gs=64)` prefill MMA (`0 B` scratch!)."""
    if s_col.ndim != 2:
        raise ValueError(f"Expected 2D s_col [K, N//64], got {s_col.shape}")
    n_out = int(s_col.shape[1]) * int(group_size)
    k_in = int(h.shape[-1])
    lead_shape = h.shape[:-1]
    out_shape = (*lead_shape, n_out)
    m_rows = _fast_m_rows(h)
    if m_rows == 0 or n_out == 0 or k_in == 0:
        out = mx.zeros(out_shape, dtype=h.dtype)
        return (out + bias) if bias is not None else out

    eff_var = ("m16n64_k32_col" if m_rows < 128 else "m32n64_k32_col") if variant == "auto" else variant
    if eff_var not in _W17_COL_PREFILL_SPECS:
        raise ValueError(
            f"Unsupported W17 col prefill MMA variant={variant!r}; expected 'auto' or {W17_COL_PREFILL_MMA_VARIANTS}"
        )

    if (
        mx.default_device() == _MX_GPU
        and h.dtype in _VALID_X_DECODE_DTYPES
        and (k_in & 31) == 0
        and h.nbytes > 64
        and w_col.nbytes > 64
        and s_col.nbytes > 64
        and _is_supported_col_q_gs64(w_col, s_col, b_col, k_in, group_size, bits)
    ):
        bm, _ = _W17_COL_PREFILL_SPECS[eff_var]
        kernel = _get_w17_col_prefill_mma_kernel(bits=bits, variant=eff_var)
        h_bf = h if h.dtype == _MX_BF16 else h.astype(_MX_BF16)
        h_2d = h_bf if h_bf.ndim == 2 else h_bf.reshape(m_rows, k_in)
        tiles_m = (m_rows + bm - 1) // bm
        tiles_n = n_out // 64
        gx = tiles_n * 4
        gy = (tiles_m + 3) // 4
        (out_2d,) = kernel(
            inputs=[h_2d, w_col, s_col, b_col],
            template=_TEMPLATE_T_META[s_col.dtype],
            grid=(gx * 128, gy, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_out)],
            output_dtypes=_OUT_DT_BF16,
        )
        out = out_2d if h.ndim == 2 else out_2d.reshape(out_shape)
        return (out + bias) if bias is not None else out

    out = _qmm_safe(
        h, w_col, s_col, b_col,
        transpose=False, group_size=group_size, bits=bits, mode="affine",
    )
    return (out + bias) if bias is not None else out


class G13SparseColQLinear(nn.Module):
    """Wave 17/19 (`W17/W19-SPARSE-COL`) drop-in column-major activation-sparse `w2_col` linear!

    Stores `w_col [K, N//pack]`, `s_col [K, N//64]`, `b_col [K, N//64]` quantized along `N` (`0 B`
    extra RAM vs row-major `QuantizedLinear`!). Supports BOTH `bfloat16` & W19 native `float16`
    inputs and per-`M` `decode_variant: str | dict[int, str]` (e.g. `tok_b128_s4_z2` / `bal_b128_s4_sk2`
    filling all 32 M1 Max cores on `4L Q8 dense_w2 [3072, 12288]`), plus `col_mma` prefill (`0 B` scratch!).
    """

    def __init__(
        self,
        w_col: mx.array,
        s_col: mx.array,
        b_col: mx.array,
        *,
        bias: mx.array | None = None,
        group_size: int = Q8_GROUP_SIZE,
        bits: int = Q8_BITS,
        decode_variant: str | dict[int, str] = "tok_b128_s4_z2",
        prefill_mma_min_rows: int = 17,
        prefill_mma_variant: str = "auto",
    ) -> None:
        super().__init__()
        if isinstance(decode_variant, dict):
            for mv, dv in decode_variant.items():
                if dv not in _W17_SPARSE_COL_SET:
                    raise ValueError(
                        f"Unsupported decode_variant[{mv}]={dv!r}; expected {W17_SPARSE_COL_VARIANTS + W19_SPARSE_COL_VARIANTS}"
                    )
        elif decode_variant not in _W17_SPARSE_COL_SET:
            raise ValueError(
                f"Unsupported decode_variant={decode_variant!r}; expected {W17_SPARSE_COL_VARIANTS + W19_SPARSE_COL_VARIANTS}"
            )
        self.weight = w_col
        self.scales = s_col
        self.biases = b_col
        if bias is not None:
            self.bias = bias
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = "affine"
        self.in_features = int(w_col.shape[0])
        self.out_features = int(s_col.shape[1]) * int(group_size)
        object.__setattr__(
            self,
            "_decode_variant",
            dict(decode_variant) if isinstance(decode_variant, dict) else decode_variant,
        )
        self._prefill_mma_min_rows = int(prefill_mma_min_rows)
        self._prefill_mma_variant = prefill_mma_variant

    @classmethod
    def from_bf16_linear(
        cls,
        mod: nn.Linear,
        *,
        group_size: int = Q8_GROUP_SIZE,
        bits: int = Q8_BITS,
        decode_variant: str | dict[int, str] = "tok_b128_s4_z2",
        prefill_mma_min_rows: int = 17,
        prefill_mma_variant: str = "auto",
    ) -> "G13SparseColQLinear":
        """Quantize `mod.weight.T` (`[K, N]`) ONCE directly from BF16 (0 double-quant, 0 extra RAM!)."""
        w_t = mx.transpose(mod.weight)
        w_col, s_col, b_col = mx.quantize(w_t, group_size=group_size, bits=bits, mode="affine")
        bias = mod["bias"] if "bias" in mod else None
        return cls(
            w_col, s_col, b_col, bias=bias,
            group_size=group_size, bits=bits,
            decode_variant=decode_variant,
            prefill_mma_min_rows=prefill_mma_min_rows,
            prefill_mma_variant=prefill_mma_variant,
        )

    @classmethod
    def from_quantized_linear(
        cls,
        mod: nn.QuantizedLinear,
        *,
        decode_variant: str | dict[int, str] = "tok_b128_s4_z2",
        prefill_mma_min_rows: int = 17,
        prefill_mma_variant: str = "auto",
    ) -> "G13SparseColQLinear":
        """Convert an existing row-major `nn.QuantizedLinear` to column-major `G13SparseColQLinear`."""
        gs = int(mod.group_size)
        bits = int(mod.bits)
        w_deq = mx.dequantize(mod.weight, mod.scales, mod.biases, group_size=gs, bits=bits, mode=mod.mode)
        w_col, s_col, b_col = mx.quantize(mx.transpose(w_deq), group_size=gs, bits=bits, mode="affine")
        bias = mod["bias"] if "bias" in mod else None
        return cls(
            w_col, s_col, b_col, bias=bias,
            group_size=gs, bits=bits,
            decode_variant=decode_variant,
            prefill_mma_min_rows=prefill_mma_min_rows,
            prefill_mma_variant=prefill_mma_variant,
        )

    def __call__(self, x: mx.array) -> mx.array:
        bias = dict.get(self, "bias")
        rows = _fast_m_rows(x)
        if not self.training and x.dtype in _VALID_X_DECODE_DTYPES and mx.default_device() == _MX_GPU:
            if 1 <= rows <= MAX_SKINNY_Q8_M:
                dv = (
                    self._decode_variant.get(rows, "tok_b128_s4_z2")
                    if isinstance(self._decode_variant, dict)
                    else self._decode_variant
                )
                return q_sparse_col_gemv(
                    x, self.weight, self.scales, self.biases,
                    bias=bias, group_size=self.group_size, bits=self.bits,
                    variant=dv,
                )
            if rows >= self._prefill_mma_min_rows:
                return q_col_prefill_mma(
                    x, self.weight, self.scales, self.biases,
                    bias=bias, group_size=self.group_size, bits=self.bits,
                    variant=self._prefill_mma_variant,
                )
        out = _qmm_safe(
            x, self.weight, self.scales, self.biases,
            transpose=False, group_size=self.group_size, bits=self.bits, mode=self.mode,
        )
        return (out + bias) if bias is not None else out


def install_g13_sparse_col_w2(
    model: nn.Module,
    *,
    target_shapes: tuple[tuple[int, int], ...] = ((3072, 12288),),
    target_suffixes: tuple[str, ...] = (".w2",),
    bits: int = Q8_BITS,
    group_size: int = Q8_GROUP_SIZE,
    decode_variant: str | dict[int, str] = "tok_b128_s4_z2",
    prefill_mma_min_rows: int = 17,
    prefill_mma_variant: str = "auto",
    include_mtp: bool = False,
) -> dict[str, Any]:
    """Replace matching `w2` linears (e.g. `4L Q8 dense_w2 [3072, 12288]`) with `G13SparseColQLinear`.

    Supports BOTH unquantized BF16 `nn.Linear` (quantizes `W.T` ONCE directly from BF16 with zero
    double-quantization!) AND already-quantized `nn.QuantizedLinear`. Idempotent.
    """
    shape_set = {(int(n), int(k)) for (n, k) in target_shapes}
    replaced: list[str] = []
    for path, mod in list(model.named_modules()):
        if not path or isinstance(mod, G13SparseColQLinear):
            continue
        parts = path.split(".")
        if any(tok in parts for tok in _Q8_ALWAYS_SKIP_TOKENS) or (not include_mtp and "mtp" in parts):
            continue
        if target_suffixes and not any(path.endswith(sfx) for sfx in target_suffixes):
            continue
        new_mod: G13SparseColQLinear | None = None
        if isinstance(mod, nn.QuantizedLinear) and getattr(mod, "mode", None) == "affine":
            n_out = int(mod.weight.shape[0])
            k_in = int(mod.scales.shape[1]) * int(mod.group_size)
            if (n_out, k_in) in shape_set and int(mod.bits) in (4, 8) and int(mod.group_size) == Q8_GROUP_SIZE:
                new_mod = G13SparseColQLinear.from_quantized_linear(
                    mod, decode_variant=decode_variant,
                    prefill_mma_min_rows=prefill_mma_min_rows,
                    prefill_mma_variant=prefill_mma_variant,
                )
        elif isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
            n_out, k_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if (n_out, k_in) in shape_set and (n_out & 63) == 0 and (k_in & 31) == 0:
                new_mod = G13SparseColQLinear.from_bf16_linear(
                    mod, group_size=group_size, bits=bits,
                    decode_variant=decode_variant,
                    prefill_mma_min_rows=prefill_mma_min_rows,
                    prefill_mma_variant=prefill_mma_variant,
                )
        if new_mod is not None:
            parent = _resolve_parent(model, parts[:-1]) if len(parts) > 1 else model
            _set_submodule_attr(parent, parts[-1], new_mod)
            replaced.append(path)
    return {"replaced_count": len(replaced), "replaced_paths": replaced, "decode_variant": decode_variant}


def install_skinny_q8_linears(
    model: nn.Module,
    *,
    include_mtp: bool = False,
    skip_paths: set[str] | None = None,
) -> dict[str, Any]:
    """In-place upgrade existing affine Q8(gs=64) `nn.QuantizedLinear`s to `SkinnyQ8Linear`.

    Useful when loading a pre-quantized Track 2A checkpoint from disk. Never touches
    `lm_head`, vision tower, or non-Q8-gs64 modules. Idempotent.
    """
    extra_skip = skip_paths or set()
    patched_paths: list[str] = []
    patched_bytes = 0

    for path, mod in model.named_modules():
        if not path or type(mod) is not nn.QuantizedLinear:
            continue
        parts = path.split(".")
        if (
            path in extra_skip
            or "lm_head" in parts
            or any(tok in parts for tok in _Q8_ALWAYS_SKIP_TOKENS)
            or (not include_mtp and "mtp" in parts)
        ):
            continue
        if not is_q8_affine_linear(mod):
            continue
        mod.__class__ = SkinnyQ8Linear
        patched_paths.append(path)
        patched_bytes += mod.weight.nbytes + mod.scales.nbytes + mod.biases.nbytes

    return {
        "patched_count": len(patched_paths),
        "patched_mib": patched_bytes / (1024**2),
        "patched_paths": patched_paths,
    }


# ---------------------------------------------------------------------------
# 6. Wave 11 (`W11-D2a`): Fast MTP Draft-Chain Kernels (`M=1`, 0.0000 bias)
# ---------------------------------------------------------------------------
def _parse_coarse_variant(bits: int, variant: str) -> tuple[int, int, int]:
    """Return ``(tg, lanes, r_row)`` for a `q_coarse_head_bmax` variant string."""
    if variant == "auto":
        if bits == 3:
            return 128, 32, 4
        if bits == 2:
            return 128, 8, 2
        if bits == 4:
            return 128, 8, 1
        raise ValueError(f"Unsupported coarse bits={bits}")
    allowed = Q_COARSE_HEAD_VARIANTS.get(bits, ())
    if variant not in allowed:
        raise ValueError(f"Unsupported variant={variant!r} for bits={bits}; expected {allowed}")
    tg = 256 if variant.startswith("tg256_") else 128
    tail = variant[6:] if tg == 256 else variant
    l_part, r_part = tail.split("_")
    return tg, int(l_part[:-1]), int(r_part[1:])


def _make_q_coarse_bmax_source(*, bits: int, tg: int, lanes: int, r_row: int) -> str:
    """Build vectorized `M=1` affine `Q{2,3,4}(gs=64|128)` coarse head + fused `bmax[V//128]`.

    Eliminates `_fast_top_k_indices` Stage-1 (`k1`) completely (0 extra dispatch, 0 `512 KiB`
    re-read of `approx`, exact 128-row `bmax` plugging directly into Stage-2 `k2`), replaces
    stock MLX `qdot<2|3>` byte-by-byte scalar loads with 32-bit/128-bit coalesced loads, and
    keeps ~24-28 live registers with uniform Apple7 G13 16-byte alignment guard.
    """
    assert bits in (2, 3, 4)
    assert tg in (128, 256)
    assert lanes in (8, 16, 32)
    n_sg = tg // 32
    lane_mask, _, reduce_fn = _q8_lane_params(lanes)
    row_groups_per_tg = tg // lanes
    rows_per_pass = row_groups_per_tg * r_row
    assert 128 % rows_per_pass == 0
    n_passes = 128 // rows_per_pass

    if n_sg == 4:
        bmax_reduce = """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[4];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        bmax[blk] = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    }"""
    else:
        bmax_reduce = """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[8];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const float m0 = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
        const float m1 = max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7]));
        bmax[blk] = max(m0, m1);
    }"""

    acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
    d_decl = ", ".join(f"d{r} = 0.0f" for r in range(r_row))
    fma_acc = "\n".join(
        f"                acc{r} = fma(s{r}, d{r}, fma(b{r}, sx, acc{r}));"
        for r in range(r_row)
    )
    red_st = "\n".join(
        f"""        acc{r} = {reduce_fn}(acc{r});
        if (lane == 0u && (rbase + {r}u) < N) {{
            const bfloat bv = bfloat(acc{r});
            approx[rbase + {r}u] = bv;
            my_max = max(my_max, float(bv));
        }}"""
        for r in range(r_row)
    )

    if bits == 3:
        # 3x uint32 = 96 bits = 32 3-bit weights/lane (12 B/lane; 32L = 384 B = 3 cache lines!)
        def _q3_chunk(ci: int) -> str:
            if ci == 0:
                q_fn = lambda r: (
                    f"float4(w{r}_0 & 7u, (w{r}_0 >> 3) & 7u, (w{r}_0 >> 6) & 7u, (w{r}_0 >> 9) & 7u)",
                    f"float4((w{r}_0 >> 12) & 7u, (w{r}_0 >> 15) & 7u, (w{r}_0 >> 18) & 7u, (w{r}_0 >> 21) & 7u)",
                )
            elif ci == 1:
                q_fn = lambda r: (
                    f"float4((w{r}_0 >> 24) & 7u, (w{r}_0 >> 27) & 7u, (w{r}_0 >> 30) | ((w{r}_1 & 1u) << 2), (w{r}_1 >> 1) & 7u)",
                    f"float4((w{r}_1 >> 4) & 7u, (w{r}_1 >> 7) & 7u, (w{r}_1 >> 10) & 7u, (w{r}_1 >> 13) & 7u)",
                )
            elif ci == 2:
                q_fn = lambda r: (
                    f"float4((w{r}_1 >> 16) & 7u, (w{r}_1 >> 19) & 7u, (w{r}_1 >> 22) & 7u, (w{r}_1 >> 25) & 7u)",
                    f"float4((w{r}_1 >> 28) & 7u, (w{r}_1 >> 31) | ((w{r}_2 & 3u) << 1), (w{r}_2 >> 2) & 7u, (w{r}_2 >> 5) & 7u)",
                )
            else:
                q_fn = lambda r: (
                    f"float4((w{r}_2 >> 8) & 7u, (w{r}_2 >> 11) & 7u, (w{r}_2 >> 14) & 7u, (w{r}_2 >> 17) & 7u)",
                    f"float4((w{r}_2 >> 20) & 7u, (w{r}_2 >> 23) & 7u, (w{r}_2 >> 26) & 7u, (w{r}_2 >> 29) & 7u)",
                )
            dots = "\n".join(
                f"                    d{r} += dot(v0, {q_fn(r)[0]}) + dot(v1, {q_fn(r)[1]});"
                for r in range(r_row)
            )
            return f"""                {{
                    const bf16x8 a = xv[k8 + {ci}u];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 t4 = v0 + v1;
                    sx += (t4.x + t4.y) + (t4.z + t4.w);
{dots}
                }}"""

        chunks_code = "\n".join(_q3_chunk(ci) for ci in range(4))
        fast_w = "\n".join(
            f"""                const uint w{r}_0 = wv[p3 + {r}u * K_u32];
                const uint w{r}_1 = wv[p3 + {r}u * K_u32 + 1u];
                const uint w{r}_2 = wv[p3 + {r}u * K_u32 + 2u];
                const float s{r} = float(sc_b[g + {r}u * K_g]), b{r} = float(bi_b[g + {r}u * K_g]);"""
            for r in range(r_row)
        )
        edge_w = "\n".join(
            f"""                const uint dr{r} = (rbase + {r}u < N) ? {r}u : 0u;
                const uint w{r}_0 = wv[p3 + dr{r} * K_u32];
                const uint w{r}_1 = wv[p3 + dr{r} * K_u32 + 1u];
                const uint w{r}_2 = wv[p3 + dr{r} * K_u32 + 2u];
                const float s{r} = float(sc_b[g + dr{r} * K_g]), b{r} = float(bi_b[g + dr{r} * K_g]);"""
            for r in range(r_row)
        )
        unaligned_body = """        if (lid < 128u) {
            const uint r = blk_row0 + lid;
            if (r < N) {
                const size_t wb = size_t(r) * size_t(K_u32);
                const size_t sb = size_t(r) * size_t(K_g);
                float acc = 0.0f;
                for (uint p = 0u; p < K32; ++p) {
                    const uint p3 = p * 3u;
                    const uint g = (p << 5) / uint(GS);
                    const uint w0 = weight[wb + p3];
                    const uint w1 = weight[wb + p3 + 1u];
                    const uint w2 = weight[wb + p3 + 2u];
                    const float sc = float(scales[sb + g]);
                    const float bi = float(biases[sb + g]);
                    const uint k0 = p * 32u;
                    uint qs[32] = {
                        w0 & 7u, (w0 >> 3) & 7u, (w0 >> 6) & 7u, (w0 >> 9) & 7u,
                        (w0 >> 12) & 7u, (w0 >> 15) & 7u, (w0 >> 18) & 7u, (w0 >> 21) & 7u,
                        (w0 >> 24) & 7u, (w0 >> 27) & 7u, (w0 >> 30) | ((w1 & 1u) << 2), (w1 >> 1) & 7u,
                        (w1 >> 4) & 7u, (w1 >> 7) & 7u, (w1 >> 10) & 7u, (w1 >> 13) & 7u,
                        (w1 >> 16) & 7u, (w1 >> 19) & 7u, (w1 >> 22) & 7u, (w1 >> 25) & 7u,
                        (w1 >> 28) & 7u, (w1 >> 31) | ((w2 & 3u) << 1), (w2 >> 2) & 7u, (w2 >> 5) & 7u,
                        (w2 >> 8) & 7u, (w2 >> 11) & 7u, (w2 >> 14) & 7u, (w2 >> 17) & 7u,
                        (w2 >> 20) & 7u, (w2 >> 23) & 7u, (w2 >> 26) & 7u, (w2 >> 29) & 7u
                    };
                    float d = 0.0f, sx = 0.0f;
                    for (uint j = 0u; j < 32u; ++j) {
                        const float xv_j = float(x[k0 + j]);
                        d = fma(xv_j, float(qs[j]), d);
                        sx += xv_j;
                    }
                    acc = fma(sc, d, fma(bi, sx, acc));
                }
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }
        }"""
        k_decls = """    const uint K_u32 = weight_shape[1];
    const uint K_g = scales_shape[1];
    const uint K32 = (K_g * uint(GS)) >> 5;"""
        wv_decl = "const device uint* wv = weight + size_t(rbase) * size_t(K_u32);"
        p_limit = "K32"
        p_setup = "const uint p3 = p * 3u;\n                const uint g = (p << 5) / uint(GS);\n                const uint k8 = p * 4u;"
        inner_blocks = chunks_code
    elif bits == 2:
        # 128-bit uint4 = 64 2-bit weights/lane (16 B/lane; 8L = 128 B = 1 cache line!)
        comps = ("x", "y", "z", "w")
        wblocks = []
        for wi, comp in enumerate(comps):
            rdots = "\n".join(
                f"""                    {{
                        const uchar4 wb = as_type<uchar4>(wq{r}.{comp});
                        d{r} += dot(xp0, float4(wb & uchar4(0x03)))
                              + dot(xp1, float4(wb & uchar4(0x0c)))
                              + dot(xp2, float4(wb & uchar4(0x30)))
                              + dot(xp3, float4(wb & uchar4(0xc0)));
                    }}"""
                for r in range(r_row)
            )
            wblocks.append(
                f"""                {{
                    const bf16x8 a0 = xv[k8 + {wi * 2}u];
                    const bf16x8 a1 = xv[k8 + {wi * 2 + 1}u];
                    const float4 v0 = float4(a0.lo), v1 = float4(a0.hi);
                    const float4 v2 = float4(a1.lo), v3 = float4(a1.hi);
                    const float4 xp0 = float4(v0.x, v1.x, v2.x, v3.x);
                    const float4 xp1 = float4(v0.y, v1.y, v2.y, v3.y) * 0.25f;
                    const float4 xp2 = float4(v0.z, v1.z, v2.z, v3.z) * 0.0625f;
                    const float4 xp3 = float4(v0.w, v1.w, v2.w, v3.w) * 0.015625f;
                    const float4 t4 = (v0 + v1) + (v2 + v3);
                    sx += (t4.x + t4.y) + (t4.z + t4.w);
{rdots}
                }}"""
            )
        inner_blocks = "\n".join(wblocks)
        fast_w = "\n".join(
            f"                const uint4 wq{r} = wv[p + {r}u * K64]; const float s{r} = float(sc_b[g + {r}u * K_g]), b{r} = float(bi_b[g + {r}u * K_g]);"
            for r in range(r_row)
        )
        edge_w = "\n".join(
            f"                const uint dr{r} = (rbase + {r}u < N) ? {r}u : 0u; const uint4 wq{r} = wv[p + dr{r} * K64]; const float s{r} = float(sc_b[g + dr{r} * K_g]), b{r} = float(bi_b[g + dr{r} * K_g]);"
            for r in range(r_row)
        )
        unaligned_body = """        if (lid < 128u) {
            const uint r = blk_row0 + lid;
            if (r < N) {
                const uint K_u32 = weight_shape[1];
                const size_t wb = size_t(r) * size_t(K_u32);
                const size_t sb = size_t(r) * size_t(K_g);
                float acc = 0.0f;
                for (uint w_i = 0u; w_i < K_u32; ++w_i) {
                    const uint g = (w_i << 4) / uint(GS);
                    const uint word = weight[wb + w_i];
                    const float sc = float(scales[sb + g]);
                    const float bi = float(biases[sb + g]);
                    const uint k0 = w_i * 16u;
                    float d = 0.0f, sx = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        const float xv_j = float(x[k0 + j]);
                        d = fma(xv_j, float((word >> (j * 2u)) & 3u), d);
                        sx += xv_j;
                    }
                    acc = fma(sc, d, fma(bi, sx, acc));
                }
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }
        }"""
        k_decls = """    const uint K64 = weight_shape[1] >> 2;
    const uint K_g = scales_shape[1];"""
        wv_decl = "const device uint4* wv = (const device uint4*)weight + size_t(rbase) * size_t(K64);"
        p_limit = "K64"
        p_setup = "const uint g = (p << 6) / uint(GS);\n                const uint k8 = p * 8u;"
    else:
        # bits == 4: 128-bit uint4 = 32 4-bit weights/lane (16 B/lane; 8L = 128 B = 1 cache line!)
        comps = ("x", "y", "z", "w")
        wblocks = []
        for wi, comp in enumerate(comps):
            rdots = "\n".join(
                f"""                    {{
                        const uchar4 wb = as_type<uchar4>(wq{r}.{comp});
                        d{r} += dot(xp0, float4(wb & uchar4(0x0f)))
                              + dot(xp1, float4(wb & uchar4(0xf0)));
                    }}"""
                for r in range(r_row)
            )
            wblocks.append(
                f"""                {{
                    const bf16x8 a = xv[k8 + {wi}u];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 xp0 = float4(v0.x, v0.z, v1.x, v1.z);
                    const float4 xp1 = float4(v0.y, v0.w, v1.y, v1.w) * 0.0625f;
                    const float4 t4 = v0 + v1;
                    sx += (t4.x + t4.y) + (t4.z + t4.w);
{rdots}
                }}"""
            )
        inner_blocks = "\n".join(wblocks)
        fast_w = "\n".join(
            f"                const uint4 wq{r} = wv[p + {r}u * K32]; const float s{r} = float(sc_b[g + {r}u * K_g]), b{r} = float(bi_b[g + {r}u * K_g]);"
            for r in range(r_row)
        )
        edge_w = "\n".join(
            f"                const uint dr{r} = (rbase + {r}u < N) ? {r}u : 0u; const uint4 wq{r} = wv[p + dr{r} * K32]; const float s{r} = float(sc_b[g + dr{r} * K_g]), b{r} = float(bi_b[g + dr{r} * K_g]);"
            for r in range(r_row)
        )
        unaligned_body = """        if (lid < 128u) {
            const uint r = blk_row0 + lid;
            if (r < N) {
                const uint K_u32 = weight_shape[1];
                const size_t wb = size_t(r) * size_t(K_u32);
                const size_t sb = size_t(r) * size_t(K_g);
                float acc = 0.0f;
                for (uint w_i = 0u; w_i < K_u32; ++w_i) {
                    const uint g = (w_i << 3) / uint(GS);
                    const uint word = weight[wb + w_i];
                    const float sc = float(scales[sb + g]);
                    const float bi = float(biases[sb + g]);
                    const uint k0 = w_i * 8u;
                    float d = 0.0f, sx = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        const float xv_j = float(x[k0 + j]);
                        d = fma(xv_j, float((word >> (j * 4u)) & 15u), d);
                        sx += xv_j;
                    }
                    acc = fma(sc, d, fma(bi, sx, acc));
                }
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }
        }"""
        k_decls = """    const uint K32 = weight_shape[1] >> 2;
    const uint K_g = scales_shape[1];"""
        wv_decl = "const device uint4* wv = (const device uint4*)weight + size_t(rbase) * size_t(K32);"
        p_limit = "K32"
        p_setup = "const uint g = (p << 5) / uint(GS);\n                const uint k8 = p * 4u;"

    return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & {lane_mask}u;
    const uint rg = lid / {lanes}u;
    const uint N = weight_shape[0];
{k_decls}
    const uint blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;

    float my_max = as_type<float>(0xff800000u);

    // Uniform Apple7 G13 16-byte alignment guard (all TG threads take same path).
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
{unaligned_body}
{bmax_reduce}
        return;
    }}

    const device bf16x8* xv = (const device bf16x8*)x;

    for (uint pass = 0u; pass < {n_passes}u; ++pass) {{
        const uint rbase = blk_row0 + pass * {rows_per_pass}u + rg * {r_row}u;
        if (rbase >= N) break;
        {wv_decl}
        const device T_META* sc_b = scales + size_t(rbase) * size_t(K_g);
        const device T_META* bi_b = biases + size_t(rbase) * size_t(K_g);
        float {acc_decl};
        if (rbase + {r_row - 1}u < N) {{
            for (uint p = lane; p < {p_limit}; p += {lanes}u) {{
                {p_setup}
{fast_w}
                float {d_decl}, sx = 0.0f;
{inner_blocks}
{fma_acc}
            }}
        }} else {{
            for (uint p = lane; p < {p_limit}; p += {lanes}u) {{
                {p_setup}
{edge_w}
                float {d_decl}, sx = 0.0f;
{inner_blocks}
{fma_acc}
            }}
        }}
{red_st}
    }}

{bmax_reduce}
"""


def q_coarse_head_bmax(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int = 3,
    group_size: int = 128,
    variant: str = "auto",
) -> tuple[mx.array, mx.array]:
    """Wave 11 (`W11-D2a`) `M=1` coarse draft head + fused 128-row `bmax` (`0.0000` target bias).

    Computes ``(approx [lead..., V] bf16, bmax [lead..., (V+127)//128] fp32)`` in **1 Metal
    dispatch**, plugging directly into `_m1max_mtp_fast.py`'s Stage-2 radix select (`k2`) to
    eliminate Stage-1 (`k1`) + `512 KiB` re-read of `approx`. Supports `bits in (2, 3, 4)` and
    `group_size in (64, 128)` with uniform Apple7 G13 16-byte alignment guard.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed weight [V, K_words], got {weight.shape}")
    v_out = int(weight.shape[0])
    k_in = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    n_blk = (v_out + 127) // 128
    approx_shape = (*lead_shape, v_out)
    bmax_shape = (*lead_shape, n_blk)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or v_out == 0:
        return mx.zeros(approx_shape, dtype=mx.bfloat16), mx.zeros(bmax_shape, dtype=mx.float32)

    def _fallback() -> tuple[mx.array, mx.array]:
        ap = mx.quantized_matmul(
            x,
            weight,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        ).astype(mx.bfloat16)
        ap_2d = ap.reshape(m_rows, v_out).astype(mx.float32)
        pad = n_blk * 128 - v_out
        if pad > 0:
            ap_2d = mx.concatenate([ap_2d, mx.full((m_rows, pad), -float("inf"), dtype=mx.float32)], axis=-1)
        bm = mx.max(ap_2d.reshape(m_rows, n_blk, 128), axis=-1)
        return ap.reshape(approx_shape), bm.reshape(bmax_shape)

    exp_w_cols = (k_in * bits) // 32
    x_2d = x.reshape(m_rows, k_in)
    can_metal = (
        mx.default_device() == mx.gpu
        and m_rows == 1
        and x_2d.dtype == mx.bfloat16
        and bits in (2, 3, 4)
        and group_size in (64, 128)
        and k_in > 0
        and (k_in % group_size) == 0
        and (k_in * bits) % 32 == 0
        and weight.dtype == mx.uint32
        and weight.shape[1] == exp_w_cols
        and scales.shape == (v_out, k_in // group_size)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and x_2d.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    tg, lanes, r_row = _parse_coarse_variant(bits, variant)
    kname = f"m1max_w11_coarse_q{bits}_tg{tg}_l{lanes}_r{r_row}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "scales", "biases"],
            output_names=["approx", "bmax"],
            source=_make_q_coarse_bmax_source(bits=bits, tg=tg, lanes=lanes, r_row=r_row),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    approx_out, bmax_out = kernel(
        inputs=[x_2d, weight, scales, biases],
        template=[("T_META", scales.dtype), ("GS", group_size)],
        grid=(n_blk * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, v_out), (n_blk,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return approx_out.reshape(approx_shape), bmax_out.reshape(bmax_shape)


def _make_q8_gather_rescore_source(*, bits: int, x_is_fp32: bool, tg_size: int) -> str:
    """1-dispatch split-K fused Q8/Q4(gs=64) gather-dot -> exact FP32 candidate logits."""
    assert bits in (4, 8)
    assert tg_size in (32, 64, 128)
    n_sg = tg_size // 32

    if bits == 8:
        k_vec_decl = "const uint K_vec = K64 * 4u;"
        wv_decl = "const device u8x16* wv = (const device u8x16*)weight + size_t(row) * size_t(K_vec);"
        g_expr = "p >> 2"
        if x_is_fp32:
            x_decl = "const device float4* xv = (const device float4*)x;"
            inner_dot = """        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const uint p4 = p * 4u;
        const float4 v0 = xv[p4], v1 = xv[p4 + 1u], v2 = xv[p4 + 2u], v3 = xv[p4 + 3u];
        const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                      + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
        const float4 t = (v0 + v1) + (v2 + v3);
        const float sx = (t.x + t.y) + (t.z + t.w);
        acc = fma(sc, d, fma(bi, sx, acc));"""
        else:
            x_decl = "const device bf16x8* xv = (const device bf16x8*)x;"
            inner_dot = """        const u8x16 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        const bf16x8 a0 = xv[p * 2u], a1 = xv[p * 2u + 1u];
        const float4 v0 = float4(a0.lo), v1 = float4(a0.hi);
        const float4 v2 = float4(a1.lo), v3 = float4(a1.hi);
        const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                      + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
        const float4 t = (v0 + v1) + (v2 + v3);
        const float sx = (t.x + t.y) + (t.z + t.w);
        acc = fma(sc, d, fma(bi, sx, acc));"""
        unaligned_loop = """        const uint K_u32 = K64 * 16u;
        const size_t wb = size_t(row) * size_t(K_u32);
        const size_t sb = size_t(row) * size_t(K64);
        for (uint w_i = lid; w_i < K_u32; w_i += """ + f"{tg_size}u" + """) {
            const uint g = w_i >> 4;
            const uint word = weight[wb + w_i];
            const float sc = float(scales[sb + g]);
            const float bi = float(biases[sb + g]);
            const uint k0 = w_i * 4u;
            acc = fma(float(x[k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
            acc = fma(float(x[k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
            acc = fma(float(x[k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
            acc = fma(float(x[k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
        }"""
    else:
        k_vec_decl = "const uint K_vec = K64 * 2u;"
        wv_decl = "const device uint4* wv = (const device uint4*)weight + size_t(row) * size_t(K_vec);"
        g_expr = "p >> 1"
        comps = ("x", "y", "z", "w")
        if x_is_fp32:
            x_decl = "const device float4* xv = (const device float4*)x;"
            cblocks = "\n".join(
                f"""        {{
            const float4 v0 = xv[p * 8u + {2 * i}u], v1 = xv[p * 8u + {2 * i + 1}u];
            const float4 xp0 = float4(v0.x, v0.z, v1.x, v1.z);
            const float4 xp1 = float4(v0.y, v0.w, v1.y, v1.w) * 0.0625f;
            const uchar4 wb = as_type<uchar4>(wq.{c});
            d += dot(xp0, float4(wb & uchar4(0x0f))) + dot(xp1, float4(wb & uchar4(0xf0)));
            const float4 t = v0 + v1;
            sx += (t.x + t.y) + (t.z + t.w);
        }}"""
                for i, c in enumerate(comps)
            )
        else:
            x_decl = "const device bf16x8* xv = (const device bf16x8*)x;"
            cblocks = "\n".join(
                f"""        {{
            const bf16x8 a = xv[p * 4u + {i}u];
            const float4 v0 = float4(a.lo), v1 = float4(a.hi);
            const float4 xp0 = float4(v0.x, v0.z, v1.x, v1.z);
            const float4 xp1 = float4(v0.y, v0.w, v1.y, v1.w) * 0.0625f;
            const uchar4 wb = as_type<uchar4>(wq.{c});
            d += dot(xp0, float4(wb & uchar4(0x0f))) + dot(xp1, float4(wb & uchar4(0xf0)));
            const float4 t = v0 + v1;
            sx += (t.x + t.y) + (t.z + t.w);
        }}"""
                for i, c in enumerate(comps)
            )
        inner_dot = f"""        const uint4 wq = wv[p];
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        float d = 0.0f, sx = 0.0f;
{cblocks}
        acc = fma(sc, d, fma(bi, sx, acc));"""
        unaligned_loop = """        const uint K_u32 = K64 * 8u;
        const size_t wb = size_t(row) * size_t(K_u32);
        const size_t sb = size_t(row) * size_t(K64);
        for (uint w_i = lid; w_i < K_u32; w_i += """ + f"{tg_size}u" + """) {
            const uint g = w_i >> 3;
            const uint word = weight[wb + w_i];
            const float sc = float(scales[sb + g]);
            const float bi = float(biases[sb + g]);
            const uint k0 = w_i * 8u;
            for (uint j = 0u; j < 8u; ++j) {
                acc = fma(float(x[k0 + j]), fma(float((word >> (j * 4u)) & 15u), sc, bi), acc);
            }
        }"""

    if n_sg == 1:
        reduce_out = """    acc = simd_sum(acc);
    if (lid == 0u) out[cand_idx] = acc;"""
    elif n_sg == 2:
        reduce_out = """    acc = simd_sum(acc);
    threadgroup float tg_acc[2];
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    if (sl == 0u) tg_acc[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        out[cand_idx] = tg_acc[0] + tg_acc[1];
    }"""
    else:
        reduce_out = """    acc = simd_sum(acc);
    threadgroup float tg_acc[4];
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    if (sl == 0u) tg_acc[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        out[cand_idx] = (tg_acc[0] + tg_acc[1]) + (tg_acc[2] + tg_acc[3]);
    }"""

    return f"""
    const uint cand_idx = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint M_cands = ids_shape[0];
    if (cand_idx >= M_cands) return;

    const int row = ids[cand_idx];
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    if (row < 0 || uint(row) >= N) {{
        if (lid == 0u) out[cand_idx] = as_type<float>(0xff800000u);
        return;
    }}

    float acc = 0.0f;
    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
{unaligned_loop}
{reduce_out}
        return;
    }}

    {k_vec_decl}
    {wv_decl}
    const device T_META* sc_row = scales + size_t(row) * size_t(K64);
    const device T_META* bi_row = biases + size_t(row) * size_t(K64);
    {x_decl}

    for (uint p = lid; p < K_vec; p += {tg_size}u) {{
        const uint g = {g_expr};
{inner_dot}
    }}
{reduce_out}
"""


def q8_gather_rescore_fp32(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    ids: mx.array,
    *,
    bits: int = Q8_BITS,
    group_size: int = Q8_GROUP_SIZE,
    tg_size: int = 128,
) -> mx.array:
    """Wave 11 (`W11-D2a`) 1-dispatch fused Q8/Q4(gs=64) gather-dot FP32 candidate rescore.

    Replaces `_m1max_mtp_fast.dense_rescore_fp32`'s 5-dispatch gather+dequant+matmul on Track
    2A/2B Q8 `lm_head` with ONE split-K (`tg=128`) Metal dispatch (`2.3x` faster at K=64,
    `3.3x` faster at K=128 -> makes K=128 rescore free!) AND eliminates the `~0.01` BF16-scale
    dequantization drift (exact `~1e-6` match to `q8_decode_head` target FP32 logits!).
    """
    if tg_size not in (32, 64, 128):
        raise ValueError(f"Unsupported tg_size={tg_size}; expected 32, 64, or 128")
    ids_1d = ids.reshape(-1).astype(mx.int32)
    m_cands = int(ids_1d.shape[0])
    if m_cands == 0:
        return mx.zeros((1, 0), dtype=mx.float32)

    k_in = int(x.shape[-1])
    x_1d = x.reshape(-1)
    if x_1d.shape[0] != k_in:
        raise ValueError(f"q8_gather_rescore_fp32 expects single-row x [..., K], got {x.shape}")

    def _fallback() -> mx.array:
        n_out = int(weight.shape[0])
        valid = (ids_1d >= 0) & (ids_1d < n_out)
        safe_ids = mx.where(valid, ids_1d, 0)
        w_f32 = mx.dequantize(
            weight[safe_ids],
            scales[safe_ids].astype(mx.float32),
            biases[safe_ids].astype(mx.float32),
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        out = (x_1d.astype(mx.float32)[None, :] @ w_f32.T).astype(mx.float32)
        return mx.where(valid[None, :], out, mx.array(-float("inf"), dtype=mx.float32))

    exp_w_cols = (k_in * bits) // 32
    can_metal = (
        mx.default_device() == mx.gpu
        and bits in (4, 8)
        and group_size == Q8_GROUP_SIZE
        and k_in > 0
        and (k_in % Q8_GROUP_SIZE) == 0
        and weight.ndim == 2
        and weight.dtype == mx.uint32
        and weight.shape[1] == exp_w_cols
        and scales.shape == (weight.shape[0], k_in // Q8_GROUP_SIZE)
        and biases.shape == scales.shape
        and scales.dtype == biases.dtype
        and scales.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and x_1d.dtype in (mx.bfloat16, mx.float32)
        and x_1d.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    x_is_fp32 = x_1d.dtype == mx.float32
    x_tag = "f32" if x_is_fp32 else "bf16"
    kname = f"m1max_w11_q{bits}_gather_rescore_{x_tag}_tg{tg_size}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "scales", "biases", "ids"],
            output_names=["out"],
            source=_make_q8_gather_rescore_source(bits=bits, x_is_fp32=x_is_fp32, tg_size=tg_size),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    (out,) = kernel(
        inputs=[x_1d, weight, scales, biases, ids_1d],
        template=[("T_META", scales.dtype)],
        grid=(m_cands * tg_size, 1, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(1, m_cands)],
        output_dtypes=[mx.float32],
    )
    return out


def _make_dual_rmsnorm_q8_source(*, variant: str) -> str:
    """Fused `norm_e(e) + norm_h(h) + concat([e, h], -1) + eagle_linear Q8(gs=64)` (`4 -> 1` dispatch)."""
    assert variant in ("32l_r2", "tg32b")
    unaligned_block = """    if (((reinterpret_cast<ulong>(e) | reinterpret_cast<ulong>(h) | reinterpret_cast<ulong>(w_e) | reinterpret_cast<ulong>(w_h) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {
        if (row0 < N) {
            float ss_eu = 0.0f, ss_hu = 0.0f;
            for (uint i = lane; i < H; i += """ + ("32u" if variant == "32l_r2" else "16u") + """) {
                const float ev_i = float(e[i]), hv_i = float(h[i]);
                ss_eu = fma(ev_i, ev_i, ss_eu);
                ss_hu = fma(hv_i, hv_i, ss_hu);
            }
            const float inv_eu = rsqrt(""" + ("simd_sum" if variant == "32l_r2" else "allreduce_16lane") + """(ss_eu) / float(H) + eps_val);
            const float inv_hu = rsqrt(""" + ("simd_sum" if variant == "32l_r2" else "allreduce_16lane") + """(ss_hu) / float(H) + eps_val);
            const uint K_u32 = K64 * 16u;
            const uint H_u32 = H >> 2;
            for (uint dr = 0u; dr < 2u; ++dr) {
                const uint r = row0 + dr;
                if (r < N) {
                    const size_t wb = size_t(r) * size_t(K_u32);
                    const size_t sb = size_t(r) * size_t(K64);
                    float acc = 0.0f;
                    for (uint w_i = lane; w_i < K_u32; w_i += """ + ("32u" if variant == "32l_r2" else "16u") + """) {
                        const uint g = w_i >> 4;
                        const uint word = weight[wb + w_i];
                        const float sc = float(scales[sb + g]);
                        const float bi = float(biases[sb + g]);
                        const bool is_h = w_i >= H_u32;
                        const uint k0 = (is_h ? (w_i - H_u32) : w_i) * 4u;
                        for (uint j = 0u; j < 4u; ++j) {
                            const float xv_j = is_h
                                ? float(bfloat(float(bfloat(float(h[k0 + j]) * inv_hu)) * float(w_h[k0 + j])))
                                : float(bfloat(float(bfloat(float(e[k0 + j]) * inv_eu)) * float(w_e[k0 + j])));
                            acc = fma(xv_j, fma(float((word >> (j * 8u)) & 255u), sc, bi), acc);
                        }
                    }
                    acc = """ + ("simd_sum" if variant == "32l_r2" else "reduce_16lane") + """(acc);
                    if (lane == 0u) out[r] = bfloat(acc);
                }
            }
        }
        return;
    }"""

    if variant == "32l_r2":
        return f"""
    const uint sg_global = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = sg_global * 2u;
    const uint N = weight_shape[0];
    const uint H = e_shape[0];
    const uint H8 = H >> 3;
    const uint H16 = H >> 4;
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const float eps_val = eps_arr[0];
    if (row0 >= N) return;

{unaligned_block}

    const device bf16x8* ev = (const device bf16x8*)e;
    const device bf16x8* hv = (const device bf16x8*)h;
    const device bf16x8* wev = (const device bf16x8*)w_e;
    const device bf16x8* whv = (const device bf16x8*)w_h;

    float ss_e = 0.0f, ss_h = 0.0f;
    for (uint i = lane; i < H8; i += 32u) {{
        const bf16x8 ae = ev[i], ah = hv[i];
        const float4 e0 = float4(ae.lo), e1 = float4(ae.hi);
        const float4 h0 = float4(ah.lo), h1 = float4(ah.hi);
        ss_e += dot(e0, e0) + dot(e1, e1);
        ss_h += dot(h0, h0) + dot(h1, h1);
    }}
    const float inv_e = rsqrt(simd_sum(ss_e) / float(H) + eps_val);
    const float inv_h = rsqrt(simd_sum(ss_h) / float(H) + eps_val);

    const device u8x16* wv = (const device u8x16*)weight + size_t(row0) * size_t(K16);
    const device T_META* sc_b = scales + size_t(row0) * size_t(K64);
    const device T_META* bi_b = biases + size_t(row0) * size_t(K64);
    const uint dr1 = (row0 + 1u < N) ? 1u : 0u;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint p = lane; p < H16; p += 32u) {{
        const uint g = p >> 2;
        const bf16x8 x0 = ev[p * 2u], x1 = ev[p * 2u + 1u];
        const bf16x8 n0 = wev[p * 2u], n1 = wev[p * 2u + 1u];
        const float4 v0 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.lo) * inv_e)) * float4(n0.lo)));
        const float4 v1 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.hi) * inv_e)) * float4(n0.hi)));
        const float4 v2 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.lo) * inv_e)) * float4(n1.lo)));
        const float4 v3 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.hi) * inv_e)) * float4(n1.hi)));
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
        {{
            const u8x16 wq = wv[p];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a0 = fma(float(sc_b[g]), d, fma(float(bi_b[g]), sx, a0));
        }}
        {{
            const u8x16 wq = wv[p + dr1 * K16];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a1 = fma(float(sc_b[g + dr1 * K64]), d, fma(float(bi_b[g + dr1 * K64]), sx, a1));
        }}
    }}
    for (uint p = H16 + lane; p < K16; p += 32u) {{
        const uint q = p - H16;
        const uint g = p >> 2;
        const bf16x8 x0 = hv[q * 2u], x1 = hv[q * 2u + 1u];
        const bf16x8 n0 = whv[q * 2u], n1 = whv[q * 2u + 1u];
        const float4 v0 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.lo) * inv_h)) * float4(n0.lo)));
        const float4 v1 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.hi) * inv_h)) * float4(n0.hi)));
        const float4 v2 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.lo) * inv_h)) * float4(n1.lo)));
        const float4 v3 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.hi) * inv_h)) * float4(n1.hi)));
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
        {{
            const u8x16 wq = wv[p];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a0 = fma(float(sc_b[g]), d, fma(float(bi_b[g]), sx, a0));
        }}
        {{
            const u8x16 wq = wv[p + dr1 * K16];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a1 = fma(float(sc_b[g + dr1 * K64]), d, fma(float(bi_b[g + dr1 * K64]), sx, a1));
        }}
    }}
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {{
        out[row0] = bfloat(a0);
        if (row0 + 1u < N) out[row0 + 1u] = bfloat(a1);
    }}
"""

    return f"""
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & 15u;
    const uint rg = lid >> 4;
    const uint row0 = threadgroup_position_in_grid.x * 16u + rg * 2u;
    const uint N = weight_shape[0];
    const uint H = e_shape[0];
    const uint H8 = H >> 3;
    const uint H16 = H >> 4;
    const uint K64 = scales_shape[1];
    const uint K16 = K64 * 4u;
    const float eps_val = eps_arr[0];

{unaligned_block}

    const device bf16x8* ev = (const device bf16x8*)e;
    const device bf16x8* hv = (const device bf16x8*)h;
    const device bf16x8* wev = (const device bf16x8*)w_e;
    const device bf16x8* whv = (const device bf16x8*)w_h;

    float ss_e = 0.0f, ss_h = 0.0f;
    for (uint i = lid; i < H8; i += 128u) {{
        const bf16x8 ae = ev[i], ah = hv[i];
        const float4 e0 = float4(ae.lo), e1 = float4(ae.hi);
        const float4 h0 = float4(ah.lo), h1 = float4(ah.hi);
        ss_e += dot(e0, e0) + dot(e1, e1);
        ss_h += dot(h0, h0) + dot(h1, h1);
    }}
    ss_e = simd_sum(ss_e);
    ss_h = simd_sum(ss_h);
    threadgroup float tg_e[4], tg_h[4];
    if (sl == 0u) {{ tg_e[sg] = ss_e; tg_h[sg] = ss_h; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= N) return;

    const float inv_e = rsqrt(((tg_e[0] + tg_e[1]) + (tg_e[2] + tg_e[3])) / float(H) + eps_val);
    const float inv_h = rsqrt(((tg_h[0] + tg_h[1]) + (tg_h[2] + tg_h[3])) / float(H) + eps_val);

    const device u8x16* wv = (const device u8x16*)weight + size_t(row0) * size_t(K16);
    const device T_META* sc_b = scales + size_t(row0) * size_t(K64);
    const device T_META* bi_b = biases + size_t(row0) * size_t(K64);
    const uint dr1 = (row0 + 1u < N) ? 1u : 0u;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint p = lane; p < H16; p += 16u) {{
        const uint g = p >> 2;
        const bf16x8 x0 = ev[p * 2u], x1 = ev[p * 2u + 1u];
        const bf16x8 n0 = wev[p * 2u], n1 = wev[p * 2u + 1u];
        const float4 v0 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.lo) * inv_e)) * float4(n0.lo)));
        const float4 v1 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.hi) * inv_e)) * float4(n0.hi)));
        const float4 v2 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.lo) * inv_e)) * float4(n1.lo)));
        const float4 v3 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.hi) * inv_e)) * float4(n1.hi)));
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
        {{
            const u8x16 wq = wv[p];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a0 = fma(float(sc_b[g]), d, fma(float(bi_b[g]), sx, a0));
        }}
        {{
            const u8x16 wq = wv[p + dr1 * K16];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a1 = fma(float(sc_b[g + dr1 * K64]), d, fma(float(bi_b[g + dr1 * K64]), sx, a1));
        }}
    }}
    for (uint p = H16 + lane; p < K16; p += 16u) {{
        const uint q = p - H16;
        const uint g = p >> 2;
        const bf16x8 x0 = hv[q * 2u], x1 = hv[q * 2u + 1u];
        const bf16x8 n0 = whv[q * 2u], n1 = whv[q * 2u + 1u];
        const float4 v0 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.lo) * inv_h)) * float4(n0.lo)));
        const float4 v1 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.hi) * inv_h)) * float4(n0.hi)));
        const float4 v2 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.lo) * inv_h)) * float4(n1.lo)));
        const float4 v3 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.hi) * inv_h)) * float4(n1.hi)));
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
        {{
            const u8x16 wq = wv[p];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a0 = fma(float(sc_b[g]), d, fma(float(bi_b[g]), sx, a0));
        }}
        {{
            const u8x16 wq = wv[p + dr1 * K16];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a1 = fma(float(sc_b[g + dr1 * K64]), d, fma(float(bi_b[g + dr1 * K64]), sx, a1));
        }}
    }}
    a0 = reduce_16lane(a0);
    a1 = reduce_16lane(a1);
    if (lane == 0u) {{
        out[row0] = bfloat(a0);
        if (row0 + 1u < N) out[row0 + 1u] = bfloat(a1);
    }}
"""


def dual_rmsnorm_q8_gemv(
    e: mx.array,
    h: mx.array,
    norm_e_w: mx.array,
    norm_h_w: mx.array,
    eps: float,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    variant: str = "32l_r2",
) -> mx.array:
    """Wave 11 (`W11-D2a`) fused `norm_e(e) + norm_h(h) + concat + eagle_linear Q8(gs=64)`.

    Collapses 4 dispatches (`norm_e`, `norm_h`, `concatenate`, `eagle_linear`) into 1 dispatch
    for `M=1` MTP draft steps; falls back cleanly for `M > 1` (prompt priming) or CPU.
    """
    if variant not in ("32l_r2", "tg32b"):
        raise ValueError(f"Unsupported variant={variant!r}; expected '32l_r2' or 'tg32b'")
    lead_shape = e.shape[:-1]
    h_dim = int(e.shape[-1])
    n_out = int(weight.shape[0])
    out_shape = (*lead_shape, n_out)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=e.dtype)

    def _fallback() -> mx.array:
        ne = mx.fast.rms_norm(e, norm_e_w, eps)
        nh = mx.fast.rms_norm(h, norm_h_w, eps)
        cat = mx.concatenate([ne, nh], axis=-1)
        return mx.quantized_matmul(
            cat, weight, scales=scales, biases=biases,
            transpose=True, group_size=group_size, bits=bits, mode="affine",
        )

    k_in = 2 * h_dim
    can_metal = (
        mx.default_device() == mx.gpu
        and m_rows == 1
        and e.shape == h.shape
        and e.dtype == mx.bfloat16
        and h.dtype == mx.bfloat16
        and norm_e_w.dtype == mx.bfloat16
        and norm_h_w.dtype == mx.bfloat16
        and norm_e_w.shape == (h_dim,)
        and norm_h_w.shape == (h_dim,)
        and h_dim > 0
        and (h_dim % Q8_GROUP_SIZE) == 0
        and _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
        and e.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    kname = f"m1max_w11_dual_rmsnorm_q8_{variant}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["e", "h", "w_e", "w_h", "eps_arr", "weight", "scales", "biases"],
            output_names=["out"],
            source=_make_dual_rmsnorm_q8_source(variant=variant),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    if variant == "32l_r2":
        grid_x = _pad_grid_x(((n_out + 1) // 2) * 32, 128)
    else:
        grid_x = ((n_out + 15) // 16) * 128
    (out,) = kernel(
        inputs=[e.reshape(h_dim), h.reshape(h_dim), norm_e_w, norm_h_w, _cached_f32_scalar(eps), weight, scales, biases],
        template=[("T_META", scales.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(out_shape)


def _make_q8_triple_gemv_m1_source(*, r_row: int) -> str:
    """Single-launch 3-way Q8(gs=64) `M=1` GEMV (`qkv_proj + indexer.wq_b + indexer.wk`)."""
    assert r_row in (1, 2, 4)
    acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
    body_rows = "\n".join(
        f"""        {{
            const uint dr = (loc_r + {r}u < N_cur) ? {r}u : 0u;
            const u8x16 wq = wv[p + dr * K16];
            const float sc = float(sc_b[g + dr * K64]);
            const float bi = float(bi_b[g + dr * K64]);
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            acc{r} = fma(sc, d, fma(bi, sx, acc{r}));
        }}"""
        for r in range(r_row)
    )
    red_st = "\n".join(
        f"""    acc{r} = simd_sum(acc{r});
    if (lane == 0u && (loc_r + {r}u) < N_cur) out_cur[loc_r + {r}u] = bfloat(acc{r});"""
        for r in range(r_row)
    )
    return f"""
    const uint sg_global = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint N0 = w0_shape[0], N1 = w1_shape[0], N2 = w2_shape[0];
    const uint G0 = (N0 + {r_row - 1}u) / {r_row}u;
    const uint G1 = (N1 + {r_row - 1}u) / {r_row}u;
    const uint G2 = (N2 + {r_row - 1}u) / {r_row}u;
    const uint K64 = s0_shape[1];
    const uint K16 = K64 * 4u;

    const device uint* w_raw;
    const device T_META* sc_b;
    const device T_META* bi_b;
    device bfloat* out_cur;
    uint loc_r, N_cur;
    if (sg_global < G0) {{
        loc_r = sg_global * {r_row}u; N_cur = N0;
        w_raw = w0; sc_b = s0 + size_t(loc_r) * size_t(K64); bi_b = b0 + size_t(loc_r) * size_t(K64); out_cur = out0;
    }} else if (sg_global < G0 + G1) {{
        loc_r = (sg_global - G0) * {r_row}u; N_cur = N1;
        w_raw = w1; sc_b = s1 + size_t(loc_r) * size_t(K64); bi_b = b1 + size_t(loc_r) * size_t(K64); out_cur = out1;
    }} else if (sg_global < G0 + G1 + G2) {{
        loc_r = (sg_global - G0 - G1) * {r_row}u; N_cur = N2;
        w_raw = w2; sc_b = s2 + size_t(loc_r) * size_t(K64); bi_b = b2 + size_t(loc_r) * size_t(K64); out_cur = out2;
    }} else {{
        return;
    }}

    // Uniform Apple7 G13 16-byte alignment guard across all 4 device inputs.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(w_raw)) & 15ul) != 0ul) {{
        const uint K_u32 = K64 * 16u;
        for (uint dr = 0u; dr < {r_row}u; ++dr) {{
            if (loc_r + dr < N_cur) {{
                const size_t wb = size_t(loc_r + dr) * size_t(K_u32);
                const size_t sb = size_t(dr) * size_t(K64);
                float acc = 0.0f;
                for (uint w_i = lane; w_i < K_u32; w_i += 32u) {{
                    const uint g = w_i >> 4;
                    const uint word = w_raw[wb + w_i];
                    const float sc = float(sc_b[sb + g]);
                    const float bi = float(bi_b[sb + g]);
                    const uint k0 = w_i * 4u;
                    acc = fma(float(x[k0 + 0u]), fma(float(word & 255u), sc, bi), acc);
                    acc = fma(float(x[k0 + 1u]), fma(float((word >> 8) & 255u), sc, bi), acc);
                    acc = fma(float(x[k0 + 2u]), fma(float((word >> 16) & 255u), sc, bi), acc);
                    acc = fma(float(x[k0 + 3u]), fma(float((word >> 24) & 255u), sc, bi), acc);
                }}
                acc = simd_sum(acc);
                if (lane == 0u) out_cur[loc_r + dr] = bfloat(acc);
            }}
        }}
        return;
    }}

    const device u8x16* wv = (const device u8x16*)w_raw + size_t(loc_r) * size_t(K16);
    const device bf16x8* xv = (const device bf16x8*)x;
    float {acc_decl};
    for (uint p = lane; p < K16; p += 32u) {{
        const uint g = p >> 2;
        const bf16x8 a0 = xv[p * 2u], a1 = xv[p * 2u + 1u];
        const float4 v0 = float4(a0.lo), v1 = float4(a0.hi);
        const float4 v2 = float4(a1.lo), v3 = float4(a1.hi);
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
{body_rows}
    }}
{red_st}
"""


def q8_triple_gemv_m1(
    x: mx.array,
    w0: mx.array,
    s0: mx.array,
    b0: mx.array,
    w1: mx.array,
    s1: mx.array,
    b1: mx.array,
    w2: mx.array,
    s2: mx.array,
    b2: mx.array,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
    r_row: int = 2,
) -> tuple[mx.array, mx.array, mx.array]:
    """Wave 11 (`W11-D2a`) single-launch 3-way Q8(gs=64) `M=1` GEMV (`3 -> 1` dispatch).

    Designed for `mtp_layers.0` `self_attn.qkv_proj [4608, 3072]` + `indexer.wq_b [512, 3072]`
    + `indexer.wk [128, 3072]` sharing the same `normed_attn`, saturating all 32 M1 Max cores
    instead of starving cores on tiny `N=128/512` dispatches. Cleanly falls back for `M > 1`.
    """
    if r_row not in (1, 2, 4):
        raise ValueError(f"Unsupported r_row={r_row}; expected 1, 2, or 4")
    lead_shape = x.shape[:-1]
    k_in = int(x.shape[-1])
    n0, n1, n2 = int(w0.shape[0]), int(w1.shape[0]), int(w2.shape[0])
    m_rows = 1
    for d in lead_shape:
        m_rows *= d

    def _fallback() -> tuple[mx.array, mx.array, mx.array]:
        return (
            mx.quantized_matmul(x, w0, scales=s0, biases=b0, transpose=True, group_size=group_size, bits=bits, mode="affine"),
            mx.quantized_matmul(x, w1, scales=s1, biases=b1, transpose=True, group_size=group_size, bits=bits, mode="affine"),
            mx.quantized_matmul(x, w2, scales=s2, biases=b2, transpose=True, group_size=group_size, bits=bits, mode="affine"),
        )

    can_metal = (
        mx.default_device() == mx.gpu
        and m_rows == 1
        and x.dtype == mx.bfloat16
        and s0.dtype == s1.dtype == s2.dtype
        and _is_supported_q8_gs64(w0, s0, b0, k_in, group_size, bits)
        and _is_supported_q8_gs64(w1, s1, b1, k_in, group_size, bits)
        and _is_supported_q8_gs64(w2, s2, b2, k_in, group_size, bits)
        and x.nbytes > 64
        and w0.nbytes > 64 and w1.nbytes > 64 and w2.nbytes > 64
        and s0.nbytes > 64 and s1.nbytes > 64 and s2.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    kname = f"m1max_w11_q8_triple_m1_r{r_row}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2"],
            output_names=["out0", "out1", "out2"],
            source=_make_q8_triple_gemv_m1_source(r_row=r_row),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    tot_g = (n0 + r_row - 1) // r_row + (n1 + r_row - 1) // r_row + (n2 + r_row - 1) // r_row
    grid_x = _pad_grid_x(tot_g * 32, 128)
    o0, o1, o2 = kernel(
        inputs=[x.reshape(1, k_in), w0, s0, b0, w1, s1, b1, w2, s2, b2],
        template=[("T_META", s0.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n0), (1, n1), (1, n2)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return o0.reshape(*lead_shape, n0), o1.reshape(*lead_shape, n1), o2.reshape(*lead_shape, n2)


_ADD_RMSNORM_BF16_SOURCE = """
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint tgsz = threads_per_threadgroup.x;
    const uint M = x_shape[0];
    const uint H = x_shape[1];
    if (row >= M) return;
    const float eps_val = eps_arr[0];

    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint n_sg = tgsz >> 5;
    threadgroup float tg_ss[8];

    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(res) | reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(norm_w)) & 15ul) != 0ul) {
        const size_t base = size_t(row) * size_t(H);
        float ss = 0.0f;
        for (uint i = lid; i < H; i += tgsz) {
            const bfloat s = bfloat(float(res[base + i]) + float(x[base + i]));
            res_out[base + i] = s;
            const float sf = float(s);
            ss = fma(sf, sf, ss);
        }
        ss = simd_sum(ss);
        if (sl == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += tg_ss[s];
        const float inv_rms = rsqrt(tot / float(H) + eps_val);
        for (uint i = lid; i < H; i += tgsz) {
            norm_out[base + i] = bfloat(float(bfloat(float(res_out[base + i]) * inv_rms)) * float(norm_w[i]));
        }
        return;
    }

    const uint H8 = H >> 3;
    const device bf16x8* rv = (const device bf16x8*)res + size_t(row) * size_t(H8);
    const device bf16x8* xv = (const device bf16x8*)x + size_t(row) * size_t(H8);
    const device bf16x8* wv = (const device bf16x8*)norm_w;
    device bf16x8* r_out = (device bf16x8*)res_out + size_t(row) * size_t(H8);
    device bf16x8* n_out = (device bf16x8*)norm_out + size_t(row) * size_t(H8);

    float ss = 0.0f;
    for (uint i = lid; i < H8; i += tgsz) {
        const bf16x8 ar = rv[i], ax = xv[i];
        bf16x8 sm;
        sm.lo = metal::vec<bfloat, 4>(float4(ar.lo) + float4(ax.lo));
        sm.hi = metal::vec<bfloat, 4>(float4(ar.hi) + float4(ax.hi));
        r_out[i] = sm;
        const float4 s0 = float4(sm.lo), s1 = float4(sm.hi);
        ss += dot(s0, s0) + dot(s1, s1);
    }
    ss = simd_sum(ss);
    if (sl == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot += tg_ss[s];
    const float inv_rms = rsqrt(tot / float(H) + eps_val);
    for (uint i = lid; i < H8; i += tgsz) {
        const bf16x8 sm = r_out[i], nw = wv[i];
        bf16x8 no;
        no.lo = metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(sm.lo) * inv_rms)) * float4(nw.lo));
        no.hi = metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(sm.hi) * inv_rms)) * float4(nw.hi));
        n_out[i] = no;
    }
"""


def add_rmsnorm_bf16(
    residual: mx.array,
    x: mx.array,
    norm_w: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Wave 11 (`W11-D2a`) fused `res_out = residual + x; norm_out = rms_norm(res_out, w, eps)`.

    Returns ``(norm_out, res_out)`` in 1 Metal dispatch for any `M >= 1` (`2 -> 1` dispatch at
    `post_attention_layernorm` & final `mtp.norm(residual + x)`).
    """
    orig_shape = x.shape
    h_dim = int(orig_shape[-1])
    m_rows = x.size // h_dim if h_dim > 0 else 0
    if m_rows == 0 or h_dim == 0:
        res_out = residual + x
        return res_out, res_out

    if (
        mx.default_device() != mx.gpu
        or residual.shape != orig_shape
        or residual.dtype != mx.bfloat16
        or x.dtype != mx.bfloat16
        or norm_w.dtype != mx.bfloat16
        or norm_w.shape != (h_dim,)
        or (h_dim % 8) != 0
        or x.nbytes <= 64
        or residual.nbytes <= 64
        or norm_w.nbytes <= 64
    ):
        res_out = residual + x
        return mx.fast.rms_norm(res_out, norm_w, eps), res_out

    kname = "m1max_w11_add_rmsnorm_bf16"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["res", "x", "norm_w", "eps_arr"],
            output_names=["norm_out", "res_out"],
            source=_ADD_RMSNORM_BF16_SOURCE,
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    tg = 128 if h_dim <= 4096 else 256
    norm_out, res_out = kernel(
        inputs=[residual.reshape(m_rows, h_dim), x.reshape(m_rows, h_dim), norm_w, _cached_f32_scalar(eps)],
        template=[],
        grid=(m_rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, h_dim), (m_rows, h_dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return norm_out.reshape(orig_shape), res_out.reshape(orig_shape)


_RMSNORM_Q8_GEMV_CRELU2_M1_SOURCE = """
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & 15u;
    const uint rg = lid >> 4;
    const uint row0 = threadgroup_position_in_grid.x * 16u + rg * 2u;
    const uint N = weight_shape[0];
    const uint K64 = scales_shape[1];
    const uint K = K64 * 64u;
    const uint K8 = K64 * 8u;
    const uint K16 = K64 * 4u;
    const float eps_val = eps_arr[0];
    const float clamp_sc = clamp_scale[0];

    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(norm_w) | reinterpret_cast<ulong>(weight)) & 15ul) != 0ul) {
        if (row0 < N) {
            float ssu = 0.0f;
            for (uint i = lane; i < K; i += 16u) {
                const float xi = float(x[i]);
                ssu = fma(xi, xi, ssu);
            }
            const float inv_u = rsqrt(allreduce_16lane(ssu) / float(K) + eps_val);
            const uint K_u32 = K64 * 16u;
            for (uint dr = 0u; dr < 2u; ++dr) {
                const uint r = row0 + dr;
                if (r < N) {
                    const size_t wb = size_t(r) * size_t(K_u32);
                    const size_t sb = size_t(r) * size_t(K64);
                    float acc = 0.0f;
                    for (uint w_i = lane; w_i < K_u32; w_i += 16u) {
                        const uint g = w_i >> 4;
                        const uint word = weight[wb + w_i];
                        const float sc = float(scales[sb + g]);
                        const float bi = float(biases[sb + g]);
                        const uint k0 = w_i * 4u;
                        for (uint j = 0u; j < 4u; ++j) {
                            const float xv_j = float(bfloat(float(bfloat(float(x[k0 + j]) * inv_u)) * float(norm_w[k0 + j])));
                            acc = fma(xv_j, fma(float((word >> (j * 8u)) & 255u), sc, bi), acc);
                        }
                    }
                    acc = reduce_16lane(acc);
                    if (lane == 0u) out[r] = apply_crelu2_bf16(acc, clamp_sc);
                }
            }
        }
        return;
    }

    const device bf16x8* xv = (const device bf16x8*)x;
    const device bf16x8* nwv = (const device bf16x8*)norm_w;

    float ss = 0.0f;
    for (uint i = lid; i < K8; i += 128u) {
        const bf16x8 ax = xv[i];
        const float4 x0 = float4(ax.lo), x1 = float4(ax.hi);
        ss += dot(x0, x0) + dot(x1, x1);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[4];
    if (sl == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= N) return;

    const float inv_rms = rsqrt(((tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3])) / float(K) + eps_val);
    const device u8x16* wv = (const device u8x16*)weight + size_t(row0) * size_t(K16);
    const device T_META* sc_b = scales + size_t(row0) * size_t(K64);
    const device T_META* bi_b = biases + size_t(row0) * size_t(K64);
    const uint dr1 = (row0 + 1u < N) ? 1u : 0u;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint p = lane; p < K16; p += 16u) {
        const uint g = p >> 2;
        const bf16x8 x0 = xv[p * 2u], x1 = xv[p * 2u + 1u];
        const bf16x8 n0 = nwv[p * 2u], n1 = nwv[p * 2u + 1u];
        const float4 v0 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.lo) * inv_rms)) * float4(n0.lo)));
        const float4 v1 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x0.hi) * inv_rms)) * float4(n0.hi)));
        const float4 v2 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.lo) * inv_rms)) * float4(n1.lo)));
        const float4 v3 = float4(metal::vec<bfloat, 4>(float4(metal::vec<bfloat, 4>(float4(x1.hi) * inv_rms)) * float4(n1.hi)));
        const float4 t4 = (v0 + v1) + (v2 + v3);
        const float sx = (t4.x + t4.y) + (t4.z + t4.w);
        {
            const u8x16 wq = wv[p];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a0 = fma(float(sc_b[g]), d, fma(float(bi_b[g]), sx, a0));
        }
        {
            const u8x16 wq = wv[p + dr1 * K16];
            const float d = (dot(v0, float4(wq.q0)) + dot(v1, float4(wq.q1)))
                          + (dot(v2, float4(wq.q2)) + dot(v3, float4(wq.q3)));
            a1 = fma(float(sc_b[g + dr1 * K64]), d, fma(float(bi_b[g + dr1 * K64]), sx, a1));
        }
    }
    a0 = reduce_16lane(a0);
    a1 = reduce_16lane(a1);
    if (lane == 0u) {
        out[row0] = apply_crelu2_bf16(a0, clamp_sc);
        if (row0 + 1u < N) out[row0 + 1u] = apply_crelu2_bf16(a1, clamp_sc);
    }
"""


def rmsnorm_q8_gemv_crelu2(
    x: mx.array,
    norm_w: mx.array,
    eps: float,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    clamp_scale: float = 16.0,
    *,
    group_size: int = Q8_GROUP_SIZE,
    bits: int = Q8_BITS,
) -> mx.array:
    """Wave 11 (`W11-D2a`) fused `rms_norm(x, norm_w, eps) + Q8(gs=64) GEMV + clamped_relu2`.

    Collapses 3 dispatches (`post_attention_layernorm` + `shared_experts.w1` + `crelu2`) into 1
    for `M=1` MTP draft steps; cleanly falls back to `rms_norm` + `q8_gemv_crelu2` for `M > 1`.
    """
    lead_shape = x.shape[:-1]
    k_in = int(x.shape[-1])
    n_out = int(weight.shape[0])
    out_shape = (*lead_shape, n_out)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    if (
        mx.default_device() != mx.gpu
        or m_rows != 1
        or x.dtype != mx.bfloat16
        or norm_w.dtype != mx.bfloat16
        or norm_w.shape != (k_in,)
        or not _is_supported_q8_gs64(weight, scales, biases, k_in, group_size, bits)
        or x.nbytes <= 64
        or norm_w.nbytes <= 64
        or weight.nbytes <= 64
        or scales.nbytes <= 64
    ):
        xn = mx.fast.rms_norm(x, norm_w, eps)
        return q8_gemv_crelu2(
            xn, weight, scales, biases, clamp_scale, group_size=group_size, bits=bits
        )

    kname = "m1max_w11_rmsnorm_q8_crelu2_m1"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "norm_w", "eps_arr", "weight", "scales", "biases", "clamp_scale"],
            output_names=["out"],
            source=_RMSNORM_Q8_GEMV_CRELU2_M1_SOURCE,
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    grid_x = ((n_out + 15) // 16) * 128
    (out,) = kernel(
        inputs=[
            x.reshape(k_in),
            norm_w,
            _cached_f32_scalar(eps),
            weight,
            scales,
            biases,
            _cached_f32_scalar(clamp_scale),
        ],
        template=[("T_META", scales.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(out_shape)


def _extract_weight_slice_f32(
    src: Any, start: int, end: int
) -> mx.array:
    """De-quantize or cast rows ``[start:end]`` of a Linear, QuantizedLinear, or 2D array to FP32."""
    if isinstance(src, mx.array):
        return src[start:end].astype(mx.float32)
    if hasattr(src, "scales") and hasattr(src, "bits") and src.scales is not None:
        b_sl = src.biases[start:end].astype(mx.float32) if getattr(src, "biases", None) is not None else None
        return mx.dequantize(
            src.weight[start:end],
            src.scales[start:end].astype(mx.float32),
            b_sl,
            group_size=int(src.group_size),
            bits=int(src.bits),
            mode=getattr(src, "mode", "affine"),
        ).astype(mx.float32)
    return src.weight[start:end].astype(mx.float32)


def _weight_shape_2d(src: Any) -> tuple[int, int]:
    if isinstance(src, mx.array):
        if src.ndim != 2:
            raise ValueError(f"Expected 2D weight [V, K], got {src.shape}")
        return int(src.shape[0]), int(src.shape[1])
    if hasattr(src, "scales") and hasattr(src, "bits") and src.scales is not None:
        v_out = int(src.weight.shape[0])
        k_in = int(src.scales.shape[1]) * int(src.group_size)
        return v_out, k_in
    return int(src.weight.shape[0]), int(src.weight.shape[1])


def quantize_symq1_gs128(
    lm_head_or_weight: Any,
    *,
    group_size: int = 128,
    chunk_rows: int = 16384,
) -> tuple[mx.array, mx.array]:
    """Streaming zero-bias Gaussian-optimal 1-bit `SymQ1(gs=128)` draft-head quantizer (`#210`).

    Streams `lm_head` (BF16/FP16/FP32 `mx.array`/`nn.Linear` OR Track 2A/2B `nn.QuantizedLinear`)
    in `chunk_rows=16384` slices (`< 96 MiB` transient RAM, ZERO full-vocab dequantize!).
    Per 128-weight group: `scale = mean(|w_g|)` (`float16`, 0 bias tensor!) and `bit = (w >= 0)`
    packed LSB-first into `uint32` `[V, K // 32]` -> **`113.2 MB` (`108 MiB`, `-204 MiB` vs Q3!)**.
    """
    if group_size != 128:
        raise ValueError(f"SymQ1 currently supports group_size=128, got {group_size}")
    v_out, k_in = _weight_shape_2d(lm_head_or_weight)
    if k_in <= 0 or (k_in % group_size) != 0:
        raise ValueError(f"K={k_in} must be positive and divisible by group_size={group_size}")
    shifts = mx.arange(32, dtype=mx.uint32)
    w_chunks: list[mx.array] = []
    s_chunks: list[mx.array] = []
    for start in range(0, v_out, chunk_rows):
        end = min(start + chunk_rows, v_out)
        wf = _extract_weight_slice_f32(lm_head_or_weight, start, end)
        rows = end - start
        sc = mx.mean(mx.abs(wf.reshape(rows, k_in // group_size, group_size)), axis=-1).astype(mx.float16)
        bits_u32 = (wf >= 0.0).astype(mx.uint32).reshape(rows, k_in // 32, 32)
        packed = mx.sum(bits_u32 << shifts, axis=-1).astype(mx.uint32)
        mx.eval(packed, sc)
        w_chunks.append(packed)
        s_chunks.append(sc)
    w_out = w_chunks[0] if len(w_chunks) == 1 else mx.concatenate(w_chunks, axis=0)
    s_out = s_chunks[0] if len(s_chunks) == 1 else mx.concatenate(s_chunks, axis=0)
    mx.eval(w_out, s_out)
    return w_out, s_out


def quantize_symq2_gs128(
    lm_head_or_weight: Any,
    *,
    group_size: int = 128,
    chunk_rows: int = 16384,
) -> tuple[mx.array, mx.array]:
    """Streaming zero-bias Gaussian-optimal 2-bit `SymQ2(gs=128)` draft-head quantizer (`#210`).

    Per group: `scale = 0.9957 * rms(w_g)` (`float16`, ZERO bias tensor!) and
    `q = clip(floor(w / scale + 2.0), 0, 3)` (`{-1.5, -0.5, +0.5, +1.5} * scale`, `cos ~ 0.939`)
    packed LSB-first into `uint32` `[V, K // 16]` -> **`213.9 MB` (`204 MiB`, `-108 MiB` vs Q3!)**.
    """
    if group_size not in (64, 128):
        raise ValueError(f"SymQ2 supports group_size in (64, 128), got {group_size}")
    v_out, k_in = _weight_shape_2d(lm_head_or_weight)
    if k_in <= 0 or (k_in % group_size) != 0:
        raise ValueError(f"K={k_in} must be positive and divisible by group_size={group_size}")
    shifts = mx.arange(16, dtype=mx.uint32) * 2
    w_chunks: list[mx.array] = []
    s_chunks: list[mx.array] = []
    for start in range(0, v_out, chunk_rows):
        end = min(start + chunk_rows, v_out)
        wf = _extract_weight_slice_f32(lm_head_or_weight, start, end)
        rows = end - start
        wg = wf.reshape(rows, k_in // group_size, group_size)
        sigma = mx.sqrt(mx.mean(wg * wg, axis=-1))
        sc = (0.9957 * sigma).astype(mx.float16)
        safe_sc = mx.maximum(sc.astype(mx.float32), 1e-8)[:, :, None]
        q = mx.clip(mx.floor(wg / safe_sc + 2.0), 0.0, 3.0).astype(mx.uint32).reshape(rows, k_in // 16, 16)
        packed = mx.sum(q << shifts, axis=-1).astype(mx.uint32)
        mx.eval(packed, sc)
        w_chunks.append(packed)
        s_chunks.append(sc)
    w_out = w_chunks[0] if len(w_chunks) == 1 else mx.concatenate(w_chunks, axis=0)
    s_out = s_chunks[0] if len(s_chunks) == 1 else mx.concatenate(s_chunks, axis=0)
    mx.eval(w_out, s_out)
    return w_out, s_out


def _make_symq1_bmax_source(*, variant: str) -> str:
    """Build zero-bias `SymQ1(gs=128)` `M=1` coarse head + fused `bmax[V//128]` Metal source."""
    assert variant in ("dir_tg128_r2", "lut_tg256_r4", "h4_tg256_r4", "lut_tg256_r4_ilp", "lut_allk_128r1")
    tg = 256 if "tg256" in variant else 128
    n_sg = tg // 32
    bmax_red = (
        """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[4];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) bmax[blk] = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));"""
        if n_sg == 4
        else """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[8];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const float m0 = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
        const float m1 = max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7]));
        bmax[blk] = max(m0, m1);
    }"""
    )
    unaligned_block = f"""    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        float my_max = as_type<float>(0xff800000u);
        if (lid < 128u) {{
            const uint r = blk_row0 + lid;
            if (r < N) {{
                const uint K_u32 = K128 * 4u;
                const size_t wb = size_t(r) * size_t(K_u32);
                const size_t sb = size_t(r) * size_t(K128);
                float acc = 0.0f;
                for (uint g = 0u; g < K128; ++g) {{
                    const float sc = float(scales[sb + g]);
                    float d = 0.0f;
                    for (uint wi = 0u; wi < 4u; ++wi) {{
                        const uint word = weight[wb + g * 4u + wi];
                        const uint k0 = g * 128u + wi * 32u;
                        for (uint j = 0u; j < 32u; ++j) {{
                            const float xv_j = float(x[k0 + j]);
                            d += ((word >> j) & 1u) ? xv_j : -xv_j;
                        }}
                    }}
                    acc = fma(sc, d, acc);
                }}
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }}
        }}
{bmax_red}
        return;
    }}"""

    if variant in ("lut_tg256_r4", "lut_tg256_r4_ilp"):
        r_row = 4
        if variant == "lut_tg256_r4_ilp":
            def _u4_ilp(w_e: str) -> str:
                def _dw(comp: str, nb0: int, init: bool) -> str:
                    op = "=" if init else "+="
                    return f"""                    h0 {op} lut[{nb0+0}u][{comp} & 15u][lane]        + lut[{nb0+1}u][({comp} >> 4) & 15u][lane];
                    h1 {op} lut[{nb0+2}u][({comp} >> 8) & 15u][lane]  + lut[{nb0+3}u][({comp} >> 12) & 15u][lane];
                    h2 {op} lut[{nb0+4}u][({comp} >> 16) & 15u][lane] + lut[{nb0+5}u][({comp} >> 20) & 15u][lane];
                    h3 {op} lut[{nb0+6}u][({comp} >> 24) & 15u][lane] + lut[{nb0+7}u][{comp} >> 28][lane];"""
                return f"""                    half h0, h1, h2, h3;
{_dw(f'{w_e}.x', 0, True)}
{_dw(f'{w_e}.y', 8, False)}
{_dw(f'{w_e}.z', 16, False)}
{_dw(f'{w_e}.w', 24, False)}
                    acc{{r_idx}} = fma(sc, float((h0 + h1) + (h2 + h3)), acc{{r_idx}});"""
            row_code = "\n".join(
                f"""                {{
                    const uint dr = (rbase + {r}u < N) ? {r}u : 0u;
                    const uint4 wq = wv[size_t(rbase + dr) * size_t(K128) + size_t(g)];
                    const float sc = float(scales[size_t(rbase + dr) * size_t(K128) + size_t(g)]);
{_u4_ilp('wq').replace('{r_idx}', str(r))}
                }}"""
                for r in range(r_row)
            )
        else:
            def _u32_lut(w_expr: str, nib_base: int) -> str:
                return "\n".join(
                    f"                    hsum += lut[{nib_base + ni}u][{'(' + w_expr + ' & 15u)' if ni == 0 else '((' + w_expr + ' >> ' + str(ni * 4) + 'u) & 15u)'}][lane];"
                    for ni in range(8)
                )
            row_code = "\n".join(
                f"""                {{
                    const uint dr = (rbase + {r}u < N) ? {r}u : 0u;
                    const uint4 wq = wv[size_t(rbase + dr) * size_t(K128) + size_t(g)];
                    const float sc = float(scales[size_t(rbase + dr) * size_t(K128) + size_t(g)]);
                    half hsum = half(0.0h);
{_u32_lut('wq.x', 0)}
{_u32_lut('wq.y', 8)}
{_u32_lut('wq.z', 16)}
{_u32_lut('wq.w', 24)}
                    acc{r} = fma(sc, float(hsum), acc{r});
                }}"""
                for r in range(r_row)
            )
        acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
        red_st = "\n".join(
            f"""    acc{r} = reduce_8lane(acc{r});
    if (lane == 0u && (rbase + {r}u) < N) {{
        const bfloat bv = bfloat(acc{r});
        approx[rbase + {r}u] = bv;
        my_max = max(my_max, float(bv));
    }}"""
            for r in range(r_row)
        )
        return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & 7u;
    const uint rg = lid >> 3;
    const uint N = weight_shape[0];
    const uint K128 = scales_shape[1];
    const uint blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;

{unaligned_block}

    const device uint4* wv = (const device uint4*)weight;
    const device metal::vec<bfloat, 4>* x4 = (const device metal::vec<bfloat, 4>*)x;
    const uint rbase = blk_row0 + rg * 4u;

    threadgroup half lut[32][16][9];
    float {acc_decl};

    for (uint g_base = 0u; g_base < K128; g_base += 8u) {{
        if (g_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ni = lid; ni < 256u; ni += 256u) {{
            const uint ln = ni & 7u;
            const uint nb = ni >> 3;
            const uint g_idx = g_base + ln;
            if (g_idx < K128) {{
                const float4 xv = float4(x4[g_idx * 32u + nb]);
                const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;
                const float s00 = -x0 - x1, s01 = x0 - x1, s10 = -x0 + x1, s11 = x0 + x1;
                const float t00 = -x2 - x3, t01 = x2 - x3, t10 = -x2 + x3, t11 = x2 + x3;
                lut[nb][0][ln]  = half(s00 + t00); lut[nb][1][ln]  = half(s01 + t00);
                lut[nb][2][ln]  = half(s10 + t00); lut[nb][3][ln]  = half(s11 + t00);
                lut[nb][4][ln]  = half(s00 + t01); lut[nb][5][ln]  = half(s01 + t01);
                lut[nb][6][ln]  = half(s10 + t01); lut[nb][7][ln]  = half(s11 + t01);
                lut[nb][8][ln]  = half(s00 + t10); lut[nb][9][ln]  = half(s01 + t10);
                lut[nb][10][ln] = half(s10 + t10); lut[nb][11][ln] = half(s11 + t10);
                lut[nb][12][ln] = half(s00 + t11); lut[nb][13][ln] = half(s01 + t11);
                lut[nb][14][ln] = half(s10 + t11); lut[nb][15][ln] = half(s11 + t11);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g = g_base + lane;
        if (g < K128 && rbase < N) {{
{row_code}
        }}
    }}
    float my_max = as_type<float>(0xff800000u);
{red_st}
{bmax_red}
"""

    if variant == "lut_allk_128r1":
        # Wave 14 (`W14-D1`): 100%-TG-SRAM 12.5 KiB (2 TGs/core G13, ZERO Apple7 8 KiB L1D misses!)
        # Holds all 24 groups of K=3072 simultaneously -> 1 barrier total (tiles cleanly for K>3072!).
        def _lk_s8(nb: int, ne: str) -> str:
            return f"as_type<half>(ushort(as_type<ushort>(lut[{nb}u][((({ne}) & 8u) ? (15u - ({ne})) : ({ne}))][g_loc]) ^ ushort((({ne}) & 8u) << 12)))"
        def _dw_s8(comp: str, nb0: int, init: bool) -> str:
            op = "=" if init else "+="
            return f"""                {{
                    const uint n0={comp}&15u, n1=({comp}>>4)&15u, n2=({comp}>>8)&15u, n3=({comp}>>12)&15u;
                    const uint n4=({comp}>>16)&15u, n5=({comp}>>20)&15u, n6=({comp}>>24)&15u, n7={comp}>>28;
                    h0 {op} {_lk_s8(nb0+0, 'n0')} + {_lk_s8(nb0+1, 'n1')};
                    h1 {op} {_lk_s8(nb0+2, 'n2')} + {_lk_s8(nb0+3, 'n3')};
                    h2 {op} {_lk_s8(nb0+4, 'n4')} + {_lk_s8(nb0+5, 'n5')};
                    h3 {op} {_lk_s8(nb0+6, 'n6')} + {_lk_s8(nb0+7, 'n7')};
                }}"""
        dot_s8 = f"""                half h0, h1, h2, h3;
{_dw_s8('wq.x', 0, True)}
{_dw_s8('wq.y', 8, False)}
{_dw_s8('wq.z', 16, False)}
{_dw_s8('wq.w', 24, False)}"""
        return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5, sl = lid & 31u, lane = lid & 7u, rg = lid >> 3;
    const uint N = weight_shape[0], K128 = scales_shape[1], blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;

{unaligned_block}

    const device uint4* wv = (const device uint4*)weight;
    const device metal::vec<bfloat, 4>* x4 = (const device metal::vec<bfloat, 4>*)x;
    threadgroup half lut[32][8][25];
    float accs[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint g_tile = 0u; g_tile < K128; g_tile += 24u) {{
        if (g_tile > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g_cnt = min(24u, K128 - g_tile);
        for (uint ni = lid; ni < g_cnt * 32u; ni += 128u) {{
            const uint gl = ni >> 5, nb = ni & 31u;
            const float4 xv = float4(x4[(g_tile + gl) * 32u + nb]);
            const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;
            const float s00 = -x0 - x1, s01 = x0 - x1, s10 = -x0 + x1, s11 = x0 + x1;
            const float t00 = -x2 - x3, t01 = x2 - x3;
            lut[nb][0][gl] = half(s00 + t00); lut[nb][1][gl] = half(s01 + t00);
            lut[nb][2][gl] = half(s10 + t00); lut[nb][3][gl] = half(s11 + t00);
            lut[nb][4][gl] = half(s00 + t01); lut[nb][5][gl] = half(s01 + t01);
            lut[nb][6][gl] = half(s10 + t01); lut[nb][7][gl] = half(s11 + t01);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {{
            const uint r = blk_row0 + pass * 16u + rg;
            if (r >= N) break;
            float a = accs[pass];
            for (uint g_loc = lane; g_loc < g_cnt; g_loc += 8u) {{
                const uint g = g_tile + g_loc;
                const uint4 wq = wv[size_t(r) * size_t(K128) + size_t(g)];
                const float sc = float(scales[size_t(r) * size_t(K128) + size_t(g)]);
{dot_s8}
                a = fma(sc, float((h0 + h1) + (h2 + h3)), a);
            }}
            accs[pass] = a;
        }}
    }}
    float my_max = as_type<float>(0xff800000u);
    for (uint pass = 0u; pass < 8u; ++pass) {{
        const uint r = blk_row0 + pass * 16u + rg;
        const float a = reduce_8lane(accs[pass]);
        if (lane == 0u && r < N) {{
            const bfloat bv = bfloat(a);
            approx[r] = bv;
            my_max = max(my_max, float(bv));
        }}
    }}
{bmax_red}
"""

    use_half = variant == "h4_tg256_r4"
    r_row = 4 if use_half else 2
    row_groups_per_tg = tg // 8
    rows_per_pass = row_groups_per_tg * r_row
    n_passes = 128 // rows_per_pass
    acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
    fast_w = "\n".join(
        f"                const uint4 wq{r} = wv[size_t(rbase + {r}u) * size_t(K128) + size_t(g)]; const float s{r} = float(scales[size_t(rbase + {r}u) * size_t(K128) + size_t(g)]);"
        for r in range(r_row)
    )
    edge_w = "\n".join(
        f"                const uint dr{r} = (rbase + {r}u < N) ? {r}u : 0u; const uint4 wq{r} = wv[size_t(rbase + dr{r}) * size_t(K128) + size_t(g)]; const float s{r} = float(scales[size_t(rbase + dr{r}) * size_t(K128) + size_t(g)]);"
        for r in range(r_row)
    )
    comps = ("x", "y", "z", "w")
    wblocks = []
    if use_half:
        d_decl = ", ".join(f"dh{r} = half4(0.0h)" for r in range(r_row))
        for wi, comp in enumerate(comps):
            for bi in range(4):
                sh = bi * 8
                dots = "\n".join(
                    f"""                    {{
                        const uint b8 = {'wq' + str(r) + '.' + comp if sh == 0 else '(wq' + str(r) + '.' + comp + ' >> ' + str(sh) + 'u)'};
                        dh{r} += select(half4(0.0h), h0, bool4(b8 & 1u, b8 & 2u, b8 & 4u, b8 & 8u))
                               + select(half4(0.0h), h1, bool4(b8 & 16u, b8 & 32u, b8 & 64u, b8 & 128u));
                    }}"""
                    for r in range(r_row)
                )
                wblocks.append(
                    f"""                {{
                    const bf16x8 a = xv[g * 16u + {wi * 4 + bi}u];
                    const half4 h0 = half4(float4(a.lo)), h1 = half4(float4(a.hi));
                    sxh += h0 + h1;
{dots}
                }}"""
                )
        d_init = f"half4 {d_decl}, sxh = half4(0.0h);"
        sx_fin = "const float4 sxf = float4(sxh); const float sx = (sxf.x + sxf.y) + (sxf.z + sxf.w);"
        fma_acc = "\n".join(
            f"                {{ const float4 df = float4(dh{r}); const float d = (df.x + df.y) + (df.z + df.w); acc{r} = fma(s{r}, fma(2.0f, d, -sx), acc{r}); }}"
            for r in range(r_row)
        )
    else:
        d_decl = ", ".join(f"d{r} = 0.0f" for r in range(r_row))
        for wi, comp in enumerate(comps):
            for bi in range(4):
                sh = bi * 8
                dots = "\n".join(
                    f"""                    {{
                        const uint b8 = {'wq' + str(r) + '.' + comp if sh == 0 else '(wq' + str(r) + '.' + comp + ' >> ' + str(sh) + 'u)'};
                        const float4 m0 = select(float4(0.0f), v0, bool4(b8 & 1u, b8 & 2u, b8 & 4u, b8 & 8u));
                        const float4 m1 = select(float4(0.0f), v1, bool4(b8 & 16u, b8 & 32u, b8 & 64u, b8 & 128u));
                        const float4 ms = m0 + m1;
                        d{r} += (ms.x + ms.y) + (ms.z + ms.w);
                    }}"""
                    for r in range(r_row)
                )
                wblocks.append(
                    f"""                {{
                    const bf16x8 a = xv[g * 16u + {wi * 4 + bi}u];
                    const float4 v0 = float4(a.lo), v1 = float4(a.hi);
                    const float4 t4 = v0 + v1;
                    sx += (t4.x + t4.y) + (t4.z + t4.w);
{dots}
                }}"""
                )
        d_init = f"float {d_decl}, sx = 0.0f;"
        sx_fin = ""
        fma_acc = "\n".join(
            f"                acc{r} = fma(s{r}, fma(2.0f, d{r}, -sx), acc{r});"
            for r in range(r_row)
        )
    red_st = "\n".join(
        f"""        acc{r} = reduce_8lane(acc{r});
        if (lane == 0u && (rbase + {r}u) < N) {{
            const bfloat bv = bfloat(acc{r});
            approx[rbase + {r}u] = bv;
            my_max = max(my_max, float(bv));
        }}"""
        for r in range(r_row)
    )
    inner_all = "\n".join(wblocks)
    return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & 7u;
    const uint rg = lid >> 3;
    const uint N = weight_shape[0];
    const uint K128 = scales_shape[1];
    const uint blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;

{unaligned_block}

    const device uint4* wv = (const device uint4*)weight;
    const device bf16x8* xv = (const device bf16x8*)x;
    float my_max = as_type<float>(0xff800000u);

    for (uint pass = 0u; pass < {n_passes}u; ++pass) {{
        const uint rbase = blk_row0 + pass * {rows_per_pass}u + rg * {r_row}u;
        if (rbase >= N) break;
        float {acc_decl};
        if (rbase + {r_row - 1}u < N) {{
            for (uint g = lane; g < K128; g += 8u) {{
{fast_w}
                {d_init}
{inner_all}
                {sx_fin}
{fma_acc}
            }}
        }} else {{
            for (uint g = lane; g < K128; g += 8u) {{
{edge_w}
                {d_init}
{inner_all}
                {sx_fin}
{fma_acc}
            }}
        }}
{red_st}
    }}
{bmax_red}
"""


_W13_SYMQ1_PRELUT_SOURCES: dict[str, str] = {
    "pre16": """
    // 24 KiB L1D-resident 4-bit nibble LUT (16 halfs/nibble x 32 nibbles/group)
    const uint g = threadgroup_position_in_grid.x;
    const uint nb = thread_position_in_threadgroup.x;
    float x0, x1, x2, x3;
    if ((reinterpret_cast<ulong>(x) & 15ul) != 0ul) {
        const uint base = g * 128u + nb * 4u;
        x0 = float(x[base]); x1 = float(x[base + 1u]); x2 = float(x[base + 2u]); x3 = float(x[base + 3u]);
    } else {
        const device metal::vec<bfloat, 4>* x4 = (const device metal::vec<bfloat, 4>*)x;
        const float4 xv = float4(x4[g * 32u + nb]);
        x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
    }
    const float s00 = -x0 - x1, s01 = x0 - x1, s10 = -x0 + x1, s11 = x0 + x1;
    const float t00 = -x2 - x3, t01 = x2 - x3, t10 = -x2 + x3, t11 = x2 + x3;
    device half4* dst = (device half4*)(lut_x + (g * 32u + nb) * 16u);
    dst[0] = half4(s00 + t00, s01 + t00, s10 + t00, s11 + t00);
    dst[1] = half4(s00 + t01, s01 + t01, s10 + t01, s11 + t01);
    dst[2] = half4(s00 + t10, s01 + t10, s10 + t10, s11 + t10);
    dst[3] = half4(s00 + t11, s01 + t11, s10 + t11, s11 + t11);
""",
    "pre8": """
    // 12 KiB odd-symmetric 4-bit nibble LUT: lut[15-n] = -lut[n]
    const uint g = threadgroup_position_in_grid.x;
    const uint nb = thread_position_in_threadgroup.x;
    float x0, x1, x2, x3;
    if ((reinterpret_cast<ulong>(x) & 15ul) != 0ul) {
        const uint base = g * 128u + nb * 4u;
        x0 = float(x[base]); x1 = float(x[base + 1u]); x2 = float(x[base + 2u]); x3 = float(x[base + 3u]);
    } else {
        const device metal::vec<bfloat, 4>* x4 = (const device metal::vec<bfloat, 4>*)x;
        const float4 xv = float4(x4[g * 32u + nb]);
        x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
    }
    const float s00 = -x0 - x1, s01 = x0 - x1, s10 = -x0 + x1, s11 = x0 + x1;
    const float t00 = -x2 - x3, t01 = x2 - x3;
    device half4* dst = (device half4*)(lut_x + (g * 32u + nb) * 8u);
    dst[0] = half4(s00 + t00, s01 + t00, s10 + t00, s11 + t00);
    dst[1] = half4(s00 + t01, s01 + t01, s10 + t01, s11 + t01);
""",
    "pre128": """
    // 96 KiB odd-symmetric 7-bit byte LUT: lut[255-b] = -lut[b] (16 loads/128 wts!)
    const uint slice_id = threadgroup_position_in_grid.x;
    const uint b = thread_position_in_threadgroup.x;
    float4 lo, hi;
    if ((reinterpret_cast<ulong>(x) & 15ul) != 0ul) {
        const uint base = slice_id * 8u;
        lo = float4(float(x[base]), float(x[base+1u]), float(x[base+2u]), float(x[base+3u]));
        hi = float4(float(x[base+4u]), float(x[base+5u]), float(x[base+6u]), float(x[base+7u]));
    } else {
        const device bf16x8* x8 = (const device bf16x8*)x;
        const bf16x8 xv = x8[slice_id];
        lo = float4(xv.lo); hi = float4(xv.hi);
    }
    float s = ((b & 1u) ? lo.x : -lo.x) + ((b & 2u) ? lo.y : -lo.y)
            + ((b & 4u) ? lo.z : -lo.z) + ((b & 8u) ? lo.w : -lo.w)
            + ((b & 16u) ? hi.x : -hi.x) + ((b & 32u) ? hi.y : -hi.y)
            + ((b & 64u) ? hi.z : -hi.z) - hi.w;
    lut_x[size_t(slice_id) * 128ul + size_t(b)] = half(s);
""",
}

_W13_SYMQ1_PRELUT_SPECS: dict[str, tuple[str, int, int]] = {
    # variant: (lut_kind, tg, r_row)
    "prelut16_128t_r2": ("pre16", 128, 2),
    "prelut16_256t_r1": ("pre16", 256, 1),
    "prelut8_256t_r1": ("pre8", 256, 1),
    "prelut128_256t_r1": ("pre128", 256, 1),
}


def _make_w13_symq1_prelut_gemv_source(*, lut_kind: str, tg: int, r_row: int) -> str:
    """Wave 13 (`W13-D1`) zero-TG-SRAM, zero-K-barrier, <20-reg, 4-way-ILP SymQ1 + fused bmax."""
    n_sg = tg // 32
    row_groups = tg // 8
    rows_per_pass = row_groups * r_row
    n_passes = 128 // rows_per_pass
    assert 128 % rows_per_pass == 0

    bmax_red = (
        """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[4];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) bmax[blk] = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));"""
        if n_sg == 4
        else """    const float sgm = simd_max(my_max);
    threadgroup float tg_max[8];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const float m0 = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
        const float m1 = max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7]));
        bmax[blk] = max(m0, m1);
    }"""
    )

    if lut_kind == "pre16":
        lg_stride = 512
        def _dot_u4(w_e: str) -> str:
            def _dw(comp: str, nb0: int, init: bool) -> str:
                op = "=" if init else "+="
                return f"""                h0 {op} lg[{(nb0+0)*16}u + ({comp} & 15u)]        + lg[{(nb0+1)*16}u + (({comp} >> 4) & 15u)];
                h1 {op} lg[{(nb0+2)*16}u + (({comp} >> 8) & 15u)]  + lg[{(nb0+3)*16}u + (({comp} >> 12) & 15u)];
                h2 {op} lg[{(nb0+4)*16}u + (({comp} >> 16) & 15u)] + lg[{(nb0+5)*16}u + (({comp} >> 20) & 15u)];
                h3 {op} lg[{(nb0+6)*16}u + (({comp} >> 24) & 15u)] + lg[{(nb0+7)*16}u + ({comp} >> 28)];"""
            return f"""                half h0, h1, h2, h3;
{_dw(f'{w_e}.x', 0, True)}
{_dw(f'{w_e}.y', 8, False)}
{_dw(f'{w_e}.z', 16, False)}
{_dw(f'{w_e}.w', 24, False)}"""
    elif lut_kind == "pre8":
        lg_stride = 256
        def _lk(nb: int, ne: str) -> str:
            return f"as_type<half>(ushort(as_type<ushort>(lg[{nb*8}u + ((({ne}) & 8u) ? (15u - ({ne})) : ({ne}))]) ^ ushort((({ne}) & 8u) << 12)))"
        def _dot_u4(w_e: str) -> str:
            def _dw(comp: str, nb0: int, init: bool) -> str:
                op = "=" if init else "+="
                return f"""                {{
                    const uint n0 = {comp} & 15u, n1 = ({comp} >> 4) & 15u, n2 = ({comp} >> 8) & 15u, n3 = ({comp} >> 12) & 15u;
                    const uint n4 = ({comp} >> 16) & 15u, n5 = ({comp} >> 20) & 15u, n6 = ({comp} >> 24) & 15u, n7 = {comp} >> 28;
                    h0 {op} {_lk(nb0+0, 'n0')} + {_lk(nb0+1, 'n1')};
                    h1 {op} {_lk(nb0+2, 'n2')} + {_lk(nb0+3, 'n3')};
                    h2 {op} {_lk(nb0+4, 'n4')} + {_lk(nb0+5, 'n5')};
                    h3 {op} {_lk(nb0+6, 'n6')} + {_lk(nb0+7, 'n7')};
                }}"""
            return f"""                half h0, h1, h2, h3;
{_dw(f'{w_e}.x', 0, True)}
{_dw(f'{w_e}.y', 8, False)}
{_dw(f'{w_e}.z', 16, False)}
{_dw(f'{w_e}.w', 24, False)}"""
    else:
        lg_stride = 2048
        def _lk128(sl_i: int, be: str) -> str:
            return f"as_type<half>(ushort(as_type<ushort>(lg[{sl_i*128}u + ((({be}) & 128u) ? (255u - ({be})) : ({be}))]) ^ ushort((({be}) & 128u) << 8)))"
        def _dot_u4(w_e: str) -> str:
            return f"""                half h0 = {_lk128(0, f'{w_e}.x & 255u')} + {_lk128(1, f'({w_e}.x >> 8) & 255u')};
                half h1 = {_lk128(2, f'({w_e}.x >> 16) & 255u')} + {_lk128(3, f'{w_e}.x >> 24')};
                half h2 = {_lk128(4, f'{w_e}.y & 255u')} + {_lk128(5, f'({w_e}.y >> 8) & 255u')};
                half h3 = {_lk128(6, f'({w_e}.y >> 16) & 255u')} + {_lk128(7, f'{w_e}.y >> 24')};
                h0 += {_lk128(8, f'{w_e}.z & 255u')} + {_lk128(9, f'({w_e}.z >> 8) & 255u')};
                h1 += {_lk128(10, f'({w_e}.z >> 16) & 255u')} + {_lk128(11, f'{w_e}.z >> 24')};
                h2 += {_lk128(12, f'{w_e}.w & 255u')} + {_lk128(13, f'({w_e}.w >> 8) & 255u')};
                h3 += {_lk128(14, f'({w_e}.w >> 16) & 255u')} + {_lk128(15, f'{w_e}.w >> 24')};"""

    acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
    row_blocks = []
    for r in range(r_row):
        row_blocks.append(f"""            {{
                const uint dr = (rbase + {r}u < N) ? {r}u : 0u;
                const uint4 wq = wv[size_t(rbase + dr) * size_t(K128) + size_t(g)];
                const float sc = float(scales[size_t(rbase + dr) * size_t(K128) + size_t(g)]);
{_dot_u4('wq')}
                acc{r} = fma(sc, float((h0 + h1) + (h2 + h3)), acc{r});
            }}""")
    red_st = "\n".join(
        f"""        acc{r} = reduce_8lane(acc{r});
        if (lane == 0u && rbase + {r}u < N) {{
            const bfloat bv = bfloat(acc{r});
            approx[rbase + {r}u] = bv;
            my_max = max(my_max, float(bv));
        }}"""
        for r in range(r_row)
    )

    unaligned = f"""    // Uniform Apple7 G13 16-byte alignment guard on packed weight.
    if ((reinterpret_cast<ulong>(weight) & 15ul) != 0ul) {{
        float my_max = as_type<float>(0xff800000u);
        if (lid < 128u) {{
            const uint r = blk_row0 + lid;
            if (r < N) {{
                const size_t wb = size_t(r) * size_t(K128 * 4u);
                const size_t sb = size_t(r) * size_t(K128);
                float acc = 0.0f;
                for (uint g = 0u; g < K128; ++g) {{
                    const device half* lg = lut_x + size_t(g) * {lg_stride}ul;
                    const uint4 wq = uint4(weight[wb + g*4u], weight[wb + g*4u + 1u], weight[wb + g*4u + 2u], weight[wb + g*4u + 3u]);
{_dot_u4('wq')}
                    acc = fma(float(scales[sb + g]), float((h0 + h1) + (h2 + h3)), acc);
                }}
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }}
        }}
{bmax_red}
        return;
    }}"""

    return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = lid >> 5, sl = lid & 31u, lane = lid & 7u, rg = lid >> 3;
    const uint N = weight_shape[0], K128 = scales_shape[1], blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;
{unaligned}

    const device uint4* wv = (const device uint4*)weight;
    float my_max = as_type<float>(0xff800000u);

    for (uint pass = 0u; pass < {n_passes}u; ++pass) {{
        const uint rbase = blk_row0 + pass * {rows_per_pass}u + rg * {r_row}u;
        if (rbase >= N) break;
        float {acc_decl};
        for (uint g = lane; g < K128; g += 8u) {{
            const device half* lg = lut_x + size_t(g) * {lg_stride}ul;
{chr(10).join(row_blocks)}
        }}
{red_st}
    }}
{bmax_red}
"""


def symq1_coarse_head_bmax(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    *,
    group_size: int = 128,
    variant: str = "lut_tg256_r4",
) -> tuple[mx.array, mx.array]:
    """Wave 11 (`#210`) zero-bias `SymQ1(gs=128)` `M=1` coarse head + fused `bmax[V//128]`.

    Reads ONLY `113.2 MB` (`-65.4%` DRAM & `-204 MiB` RAM vs C12 `Q3(gs=128)`) and returns
    ``(approx [lead..., V] bf16, bmax [lead..., (V+127)//128] fp32)`` in 1 Metal dispatch
    (eliminating `_fast_top_k_indices` Stage-1 `k1`!). Pair with `candidates_k=128` +
    `q8_gather_rescore_fp32` for `+1.10%` HIGHER recall than C12 `Q3 K=64` at `~0.35 ms`!
    """
    if variant not in SYMQ1_COARSE_VARIANTS:
        raise ValueError(f"Unsupported SymQ1 variant={variant!r}; expected {SYMQ1_COARSE_VARIANTS}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed SymQ1 weight [V, K//32], got {weight.shape}")
    v_out = int(weight.shape[0])
    k_in = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    n_blk = (v_out + 127) // 128
    approx_shape = (*lead_shape, v_out)
    bmax_shape = (*lead_shape, n_blk)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or v_out == 0:
        return mx.zeros(approx_shape, dtype=mx.bfloat16), mx.zeros(bmax_shape, dtype=mx.float32)

    def _fallback() -> tuple[mx.array, mx.array]:
        shifts = mx.arange(32, dtype=mx.uint32)
        bits_pm = (((weight[:, :, None] >> shifts) & 1).reshape(v_out, k_in).astype(mx.float32) * 2.0) - 1.0
        w_f32 = (bits_pm.reshape(v_out, k_in // group_size, group_size) * scales.astype(mx.float32)[:, :, None]).reshape(v_out, k_in)
        ap = (x.reshape(m_rows, k_in).astype(mx.float32) @ w_f32.T).astype(mx.bfloat16)
        ap_f = ap.astype(mx.float32)
        pad = n_blk * 128 - v_out
        if pad > 0:
            ap_f = mx.concatenate([ap_f, mx.full((m_rows, pad), -float("inf"), dtype=mx.float32)], axis=-1)
        bm = mx.max(ap_f.reshape(m_rows, n_blk, 128), axis=-1)
        return ap.reshape(approx_shape), bm.reshape(bmax_shape)

    x_2d = x.reshape(m_rows, k_in)
    can_metal = (
        mx.default_device() == mx.gpu
        and m_rows == 1
        and group_size == 128
        and x_2d.dtype == mx.bfloat16
        and k_in > 0
        and (k_in % 128) == 0
        and weight.dtype == mx.uint32
        and weight.shape[1] == (k_in // 32)
        and scales.shape == (v_out, k_in // 128)
        and scales.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and x_2d.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    if variant in _W13_SYMQ1_PRELUT_SPECS:
        lut_kind, tg, r_row = _W13_SYMQ1_PRELUT_SPECS[variant]
        k_pre_name = f"m1max_w13_symq1_{lut_kind}"
        k_pre = _Q8_KERNEL_CACHE.get(k_pre_name)
        if k_pre is None:
            k_pre = mx.fast.metal_kernel(
                name=k_pre_name,
                input_names=["x"],
                output_names=["lut_x"],
                source=_W13_SYMQ1_PRELUT_SOURCES[lut_kind],
                header=_Q8_HEADER,
            )
            _Q8_KERNEL_CACHE[k_pre_name] = k_pre
        k_gemv_name = f"m1max_w13_symq1_{variant}"
        k_gemv = _Q8_KERNEL_CACHE.get(k_gemv_name)
        if k_gemv is None:
            k_gemv = mx.fast.metal_kernel(
                name=k_gemv_name,
                input_names=["lut_x", "weight", "scales"],
                output_names=["approx", "bmax"],
                source=_make_w13_symq1_prelut_gemv_source(lut_kind=lut_kind, tg=tg, r_row=r_row),
                header=_Q8_HEADER,
            )
            _Q8_KERNEL_CACHE[k_gemv_name] = k_gemv
        k128 = k_in // 128
        if lut_kind == "pre128":
            pre_grid, pre_tg, lut_sz = (k128 * 16 * 128, 1, 1), (128, 1, 1), k128 * 2048
        else:
            pre_grid, pre_tg = (k128 * 32, 1, 1), (32, 1, 1)
            lut_sz = k128 * (512 if lut_kind == "pre16" else 256)
        (lut_x,) = k_pre(
            inputs=[x_2d],
            template=[],
            grid=pre_grid,
            threadgroup=pre_tg,
            output_shapes=[(lut_sz,)],
            output_dtypes=[mx.float16],
        )
        approx_out, bmax_out = k_gemv(
            inputs=[lut_x, weight, scales],
            template=[],
            grid=(n_blk * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(1, v_out), (n_blk,)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        return approx_out.reshape(approx_shape), bmax_out.reshape(bmax_shape)

    tg = 256 if "tg256" in variant else 128
    kname = f"m1max_w11_symq1_{variant}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "scales"],
            output_names=["approx", "bmax"],
            source=_make_symq1_bmax_source(variant=variant),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    approx_out, bmax_out = kernel(
        inputs=[x_2d, weight, scales],
        template=[],
        grid=(n_blk * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, v_out), (n_blk,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return approx_out.reshape(approx_shape), bmax_out.reshape(bmax_shape)


def _make_symq2_bmax_source(*, lanes: int, r_row: int) -> str:
    """Build zero-bias `SymQ2(gs=64|128)` `M=1` coarse head + fused `bmax[V//128]` Metal source."""
    assert lanes in (8, 16)
    lane_mask, _, reduce_fn = _q8_lane_params(lanes)
    row_groups_per_tg = 128 // lanes
    rows_per_pass = row_groups_per_tg * r_row
    n_passes = 128 // rows_per_pass

    acc_decl = ", ".join(f"acc{r} = 0.0f" for r in range(r_row))
    d_decl = ", ".join(f"d{r} = 0.0f" for r in range(r_row))
    fast_w = "\n".join(
        f"                const uint4 wq{r} = wv[p + {r}u * K64]; const float s{r} = float(sc_b[g + {r}u * K_g]);"
        for r in range(r_row)
    )
    edge_w = "\n".join(
        f"                const uint dr{r} = (rbase + {r}u < N) ? {r}u : 0u; const uint4 wq{r} = wv[p + dr{r} * K64]; const float s{r} = float(sc_b[g + dr{r} * K_g]);"
        for r in range(r_row)
    )
    comps = ("x", "y", "z", "w")
    wblocks = []
    for wi, comp in enumerate(comps):
        rdots = "\n".join(
            f"""                    {{
                        const uchar4 wb = as_type<uchar4>(wq{r}.{comp});
                        d{r} += dot(xp0, float4(wb & uchar4(0x03)))
                              + dot(xp1, float4(wb & uchar4(0x0c)))
                              + dot(xp2, float4(wb & uchar4(0x30)))
                              + dot(xp3, float4(wb & uchar4(0xc0)));
                    }}"""
            for r in range(r_row)
        )
        wblocks.append(
            f"""                {{
                    const bf16x8 a0 = xv[k8 + {wi * 2}u], a1 = xv[k8 + {wi * 2 + 1}u];
                    const float4 v0 = float4(a0.lo), v1 = float4(a0.hi);
                    const float4 v2 = float4(a1.lo), v3 = float4(a1.hi);
                    const float4 xp0 = float4(v0.x, v1.x, v2.x, v3.x);
                    const float4 xp1 = float4(v0.y, v1.y, v2.y, v3.y) * 0.25f;
                    const float4 xp2 = float4(v0.z, v1.z, v2.z, v3.z) * 0.0625f;
                    const float4 xp3 = float4(v0.w, v1.w, v2.w, v3.w) * 0.015625f;
                    const float4 t4 = (v0 + v1) + (v2 + v3);
                    sx += (t4.x + t4.y) + (t4.z + t4.w);
{rdots}
                }}"""
        )
    fma_acc = "\n".join(
        f"                acc{r} = fma(s{r}, fma(-1.5f, sx, d{r}), acc{r});"
        for r in range(r_row)
    )
    red_st = "\n".join(
        f"""        acc{r} = {reduce_fn}(acc{r});
        if (lane == 0u && (rbase + {r}u) < N) {{
            const bfloat bv = bfloat(acc{r});
            approx[rbase + {r}u] = bv;
            my_max = max(my_max, float(bv));
        }}"""
        for r in range(r_row)
    )
    return f"""
    const uint blk = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = lid >> 5;
    const uint sl = lid & 31u;
    const uint lane = lid & {lane_mask}u;
    const uint rg = lid / {lanes}u;
    const uint N = weight_shape[0];
    const uint K64 = weight_shape[1] >> 2;
    const uint K_g = scales_shape[1];
    const uint blk_row0 = blk * 128u;
    if (blk_row0 >= N) return;

    float my_max = as_type<float>(0xff800000u);

    // Uniform Apple7 G13 16-byte alignment guard.
    if (((reinterpret_cast<ulong>(weight) | reinterpret_cast<ulong>(x)) & 15ul) != 0ul) {{
        if (lid < 128u) {{
            const uint r = blk_row0 + lid;
            if (r < N) {{
                const uint K_u32 = weight_shape[1];
                const size_t wb = size_t(r) * size_t(K_u32);
                const size_t sb = size_t(r) * size_t(K_g);
                float acc = 0.0f;
                for (uint w_i = 0u; w_i < K_u32; ++w_i) {{
                    const uint g = (w_i << 4) / uint(GS);
                    const uint word = weight[wb + w_i];
                    const float sc = float(scales[sb + g]);
                    const uint k0 = w_i * 16u;
                    float d = 0.0f, sx = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {{
                        const float xv_j = float(x[k0 + j]);
                        d = fma(xv_j, float((word >> (j * 2u)) & 3u), d);
                        sx += xv_j;
                    }}
                    acc = fma(sc, fma(-1.5f, sx, d), acc);
                }}
                const bfloat bv = bfloat(acc);
                approx[r] = bv;
                my_max = float(bv);
            }}
        }}
        const float sgm = simd_max(my_max);
        threadgroup float tg_max[4];
        if (sl == 0u) tg_max[sg] = sgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) bmax[blk] = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
        return;
    }}

    const device bf16x8* xv = (const device bf16x8*)x;

    for (uint pass = 0u; pass < {n_passes}u; ++pass) {{
        const uint rbase = blk_row0 + pass * {rows_per_pass}u + rg * {r_row}u;
        if (rbase >= N) break;
        const device uint4* wv = (const device uint4*)weight + size_t(rbase) * size_t(K64);
        const device T_META* sc_b = scales + size_t(rbase) * size_t(K_g);
        float {acc_decl};
        if (rbase + {r_row - 1}u < N) {{
            for (uint p = lane; p < K64; p += {lanes}u) {{
                const uint g = (p << 6) / uint(GS);
                const uint k8 = p * 8u;
{fast_w}
                float {d_decl}, sx = 0.0f;
{chr(10).join(wblocks)}
{fma_acc}
            }}
        }} else {{
            for (uint p = lane; p < K64; p += {lanes}u) {{
                const uint g = (p << 6) / uint(GS);
                const uint k8 = p * 8u;
{edge_w}
                float {d_decl}, sx = 0.0f;
{chr(10).join(wblocks)}
{fma_acc}
            }}
        }}
{red_st}
    }}
    const float sgm = simd_max(my_max);
    threadgroup float tg_max[4];
    if (sl == 0u) tg_max[sg] = sgm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) bmax[blk] = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
"""


def symq2_coarse_head_bmax(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    *,
    group_size: int = 128,
    variant: str = "8l_r2",
) -> tuple[mx.array, mx.array]:
    """Wave 11 (`#210`) zero-bias `SymQ2(gs=128)` `M=1` coarse head + fused `bmax[V//128]`.

    Reads ONLY `213.9 MB` (`-34.6%` DRAM & `-108 MiB` RAM vs C12 `Q3(gs=128)`) and returns
    ``(approx [lead..., V] bf16, bmax [lead..., (V+127)//128] fp32)`` in 1 Metal dispatch!
    Pair with `candidates_k=128` + `q8_gather_rescore_fp32` for `+1.64%` HIGHER recall than
    C12 `Q3 K=64` at `~0.64 ms` on M1 Max G13!
    """
    if variant not in SYMQ2_COARSE_VARIANTS:
        raise ValueError(f"Unsupported SymQ2 variant={variant!r}; expected {SYMQ2_COARSE_VARIANTS}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D packed SymQ2 weight [V, K//16], got {weight.shape}")
    v_out = int(weight.shape[0])
    k_in = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    n_blk = (v_out + 127) // 128
    approx_shape = (*lead_shape, v_out)
    bmax_shape = (*lead_shape, n_blk)
    m_rows = 1
    for d in lead_shape:
        m_rows *= d
    if m_rows == 0 or v_out == 0:
        return mx.zeros(approx_shape, dtype=mx.bfloat16), mx.zeros(bmax_shape, dtype=mx.float32)

    def _fallback() -> tuple[mx.array, mx.array]:
        b_equiv = (-1.5 * scales.astype(mx.float32)).astype(scales.dtype)
        ap = mx.quantized_matmul(
            x, weight, scales=scales, biases=b_equiv,
            transpose=True, group_size=group_size, bits=2, mode="affine",
        ).astype(mx.bfloat16)
        ap_f = ap.reshape(m_rows, v_out).astype(mx.float32)
        pad = n_blk * 128 - v_out
        if pad > 0:
            ap_f = mx.concatenate([ap_f, mx.full((m_rows, pad), -float("inf"), dtype=mx.float32)], axis=-1)
        bm = mx.max(ap_f.reshape(m_rows, n_blk, 128), axis=-1)
        return ap.reshape(approx_shape), bm.reshape(bmax_shape)

    x_2d = x.reshape(m_rows, k_in)
    can_metal = (
        mx.default_device() == mx.gpu
        and m_rows == 1
        and group_size in (64, 128)
        and x_2d.dtype == mx.bfloat16
        and k_in > 0
        and (k_in % group_size) == 0
        and weight.dtype == mx.uint32
        and weight.shape[1] == (k_in // 16)
        and scales.shape == (v_out, k_in // group_size)
        and scales.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and x_2d.nbytes > 64
        and weight.nbytes > 64
        and scales.nbytes > 64
    )
    if not can_metal:
        return _fallback()

    l_part, r_part = variant.split("_")
    lanes, r_row = int(l_part[:-1]), int(r_part[1:])
    kname = f"m1max_w11_symq2_l{lanes}_r{r_row}"
    kernel = _Q8_KERNEL_CACHE.get(kname)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "scales"],
            output_names=["approx", "bmax"],
            source=_make_symq2_bmax_source(lanes=lanes, r_row=r_row),
            header=_Q8_HEADER,
        )
        _Q8_KERNEL_CACHE[kname] = kernel

    approx_out, bmax_out = kernel(
        inputs=[x_2d, weight, scales],
        template=[("T_META", scales.dtype), ("GS", group_size)],
        grid=(n_blk * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, v_out), (n_blk,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return approx_out.reshape(approx_shape), bmax_out.reshape(bmax_shape)


def make_mtp_symq_hooks(
    *,
    symq1_variant: str = "lut_tg256_r4",
    symq2_variant: str = "8l_r2",
) -> dict[str, Any]:
    """Return ``{"symq2_fn": ..., "symq1_fn": ...}`` matching ``_m1max_mtp_fast.register_symq_kernels``.

    Each hook matches ``(x_1d, w_packed, scales, vocab_size, dims) -> (logits_bf16 [V], bmax_f32 [n_blk])``
    and shares 100% bit-identical ``SymQ1(gs=128)`` / ``SymQ2(gs=128)`` packing with
    ``build_symq_draft_lm_head`` / ``SymQDraftHead`` (`#216`), allowing 1-line G13 A/B:
    ``register_symq_kernels(**make_mtp_symq_hooks(symq1_variant="h4_tg256_r4", symq2_variant="8l_r2"))``.
    """
    if symq1_variant not in SYMQ1_COARSE_VARIANTS:
        raise ValueError(f"Unsupported symq1_variant={symq1_variant!r}; expected {SYMQ1_COARSE_VARIANTS}")
    if symq2_variant not in SYMQ2_COARSE_VARIANTS:
        raise ValueError(f"Unsupported symq2_variant={symq2_variant!r}; expected {SYMQ2_COARSE_VARIANTS}")

    def _symq1_hook(
        x_1d: mx.array,
        w_packed: mx.array,
        scales: mx.array,
        vocab_size: int,
        dims: int,
    ) -> tuple[mx.array, mx.array]:
        del vocab_size, dims
        x_flat = x_1d.reshape(-1)
        return symq1_coarse_head_bmax(x_flat, w_packed, scales, group_size=128, variant=symq1_variant)

    def _symq2_hook(
        x_1d: mx.array,
        w_packed: mx.array,
        scales: mx.array,
        vocab_size: int,
        dims: int,
    ) -> tuple[mx.array, mx.array]:
        del vocab_size, dims
        x_flat = x_1d.reshape(-1)
        return symq2_coarse_head_bmax(x_flat, w_packed, scales, group_size=128, variant=symq2_variant)

    return {"symq2_fn": _symq2_hook, "symq1_fn": _symq1_hook}


def warmup_m1max_q8_kernels(
    *,
    include_per_m: bool = True,
    include_w8: bool = True,
    include_prefill_mma: bool = False,
    include_w10_head: bool = False,
    w10_head_variants: tuple[str, ...] = Q8_HEAD_W10_VARIANTS,
    include_w11_mtp: bool = False,
    include_w12: bool = False,
    include_w13: bool = False,
    include_w14: bool = False,
    include_w15: bool = False,
    include_w16: bool = False,
    include_w17: bool = False,
    include_w18: bool = False,
    include_head_bmax: bool = False,
    include_w19: bool = False,
    include_w21: bool = False,
    include_c26: bool = False,
) -> None:
    """Pre-compile Q8(gs=64) Metal PSOs once at load time (0 ms runtime JIT!)."""
    if mx.default_device() != mx.gpu:
        return

    def _mk_q8(n_out: int):
        w = mx.zeros((n_out, 32), dtype=mx.uint32)
        s = mx.ones((n_out, 2), dtype=mx.bfloat16)
        b = mx.zeros((n_out, 2), dtype=mx.bfloat16)
        return w, s, b

    w_big, s_big, b_big = _mk_q8(512)
    w_sml, s_sml, b_sml = _mk_q8(64)
    x_bf2 = mx.zeros((2, 128), dtype=mx.bfloat16)
    x_bf4 = mx.zeros((4, 128), dtype=mx.bfloat16)
    x_f32 = mx.zeros((2, 128), dtype=mx.float32)
    r_big2 = mx.zeros((2, 512), dtype=mx.bfloat16)
    r_big4 = mx.zeros((4, 512), dtype=mx.bfloat16)
    r_sml2 = mx.zeros((2, 64), dtype=mx.bfloat16)
    r_sml4 = mx.zeros((4, 64), dtype=mx.bfloat16)
    outs = [
        q8_decode_head(x_f32, w_big, s_big, b_big),
        q8_decode_head(x_bf2, w_big, s_big, b_big),
        q8_decode_head(x_bf4, w_big, s_big, b_big),
        skinny_q8_gemv(x_bf2, w_big, s_big, b_big),
        skinny_q8_gemv(x_bf4, w_big, s_big, b_big),
        skinny_q8_gemv(x_bf2, w_sml, s_sml, b_sml),
        skinny_q8_gemv(x_bf4, w_sml, s_sml, b_sml),
        q8_gemv_crelu2(x_bf2, w_big, s_big, b_big, 16.0),
        q8_gemv_crelu2(x_bf4, w_big, s_big, b_big, 16.0),
        q8_gemv_add(x_bf2, w_big, s_big, b_big, r_big2),
        q8_gemv_add(x_bf4, w_big, s_big, b_big, r_big4),
        q8_gemv_add(x_bf2, w_sml, s_sml, b_sml, r_sml2),
        q8_gemv_add(x_bf4, w_sml, s_sml, b_sml, r_sml4),
    ]
    # Always pre-warm any per-M head variants active in DEFAULT_Q8_HEAD_PER_M_VARIANTS.
    if DEFAULT_Q8_HEAD_PER_M_VARIANTS:
        for m_rows, hvar in DEFAULT_Q8_HEAD_PER_M_VARIANTS.items():
            if 1 <= m_rows <= MAX_SKINNY_Q8_M:
                xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
                outs.append(q8_decode_head(xm, w_big, s_big, b_big, variant=hvar))
    if include_w10_head:
        for var in w10_head_variants:
            if var in ("mma_f32", "mma_h16"):
                # Single PSO covers all M=1..8
                outs.append(q8_decode_head(x_bf4, w_big, s_big, b_big, variant=var))
            else:
                for m_rows in range(1, 7):
                    xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
                    outs.append(q8_decode_head(xm, w_big, s_big, b_big, variant=var))
    if include_w11_mtp:
        x_m1 = mx.zeros((1, 128), dtype=mx.bfloat16)
        nw_128 = mx.ones((128,), dtype=mx.bfloat16)
        ids_w = mx.arange(64, dtype=mx.int32)
        w_q3 = mx.zeros((256, 12), dtype=mx.uint32)
        s_q3 = mx.ones((256, 1), dtype=mx.bfloat16)
        b_q3 = mx.zeros((256, 1), dtype=mx.bfloat16)
        w_q2 = mx.zeros((256, 8), dtype=mx.uint32)
        w_q1 = mx.zeros((256, 4), dtype=mx.uint32)
        s_h16 = mx.ones((256, 1), dtype=mx.float16)
        w_q4 = mx.zeros((256, 16), dtype=mx.uint32)
        s_q4 = mx.ones((256, 2), dtype=mx.bfloat16)
        b_q4 = mx.zeros((256, 2), dtype=mx.bfloat16)
        w_eag = mx.zeros((128, 64), dtype=mx.uint32)
        s_eag = mx.ones((128, 4), dtype=mx.bfloat16)
        b_eag = mx.zeros((128, 4), dtype=mx.bfloat16)
        outs.extend([
            *q_coarse_head_bmax(x_m1, w_q3, s_q3, b_q3, bits=3, group_size=128),
            *q_coarse_head_bmax(x_m1, w_q2, s_q3, b_q3, bits=2, group_size=128),
            *q_coarse_head_bmax(x_m1, w_q4, s_q4, b_q4, bits=4, group_size=64),
            *symq1_coarse_head_bmax(x_m1, w_q1, s_h16),
            *symq2_coarse_head_bmax(x_m1, w_q2, s_h16),
            q8_gather_rescore_fp32(x_m1, w_big, s_big, b_big, ids_w),
            dual_rmsnorm_q8_gemv(x_m1, x_m1, nw_128, nw_128, 1e-5, w_eag, s_eag, b_eag),
            *q8_triple_gemv_m1(x_m1, w_big, s_big, b_big, w_sml, s_sml, b_sml, w_sml, s_sml, b_sml),
            *add_rmsnorm_bf16(x_m1, x_m1, nw_128, 1e-5),
            rmsnorm_q8_gemv_crelu2(x_m1, nw_128, 1e-5, w_big, s_big, b_big, 16.0),
            q8_gemv_crelu2(x_bf2, w_q4, s_q4, b_q4, 16.0, bits=4),
            q8_gemv_crelu2(x_bf4, w_q4, s_q4, b_q4, 16.0, bits=4),
        ])
    if include_per_m:
        per_m_vars = ("u8x16_m", "u8x16_q4") + (("u8x16_g64", "u8x16_hw") if include_w8 else ())
        for m_rows in range(1, 7):
            xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
            for var in per_m_vars:
                outs.extend([
                    skinny_q8_gemv(xm, w_big, s_big, b_big, force_custom_m1=True, variant=var),
                    skinny_q8_gemv(xm, w_sml, s_sml, b_sml, force_custom_m1=True, variant=var),
                ])
    if include_prefill_mma:
        w4_big = mx.zeros((512, 16), dtype=mx.uint32)
        for rows_w in (64, 128, 256):
            xp = mx.zeros((rows_w, 128), dtype=mx.bfloat16)
            outs.append(q8_prefill_mma(xp, w_big, s_big, b_big, bits=8))
            outs.append(q8_prefill_mma_crelu2(xp, w_big, s_big, b_big, 16.0, bits=8))
            outs.append(q8_prefill_mma(xp, w4_big, s_big, b_big, bits=4))
    if include_w12:
        w4_big = mx.zeros((512, 16), dtype=mx.uint32)
        wb_96 = mx.zeros((96, 128), dtype=mx.bfloat16)
        xp_64 = mx.zeros((64, 128), dtype=mx.bfloat16)
        for pvar in ("k32_p0_cs", "k16_db_p0_cs", "m32n64_k32_cs"):
            outs.append(q8_prefill_mma(xp_64, w4_big, s_big, b_big, bits=4, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp_64, w4_big, s_big, b_big, 16.0, bits=4, variant=pvar))
            outs.append(q8_prefill_mma(xp_64, w_big, s_big, b_big, bits=8, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp_64, w_big, s_big, b_big, 16.0, bits=8, variant=pvar))
        for m_rows in (1, 2, 3, 4):
            xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
            for dvar in ("r4_fpre", "r4_hpre", "r4_qdot"):
                outs.append(skinny_q4_gemv(xm, w4_big, s_big, b_big, bits=4, variant=dvar))
                outs.append(skinny_q4_gemv(xm, w_big, s_big, b_big, bits=8, variant=dvar))
                outs.append(q8_gemv_crelu2(xm, w4_big, s_big, b_big, 16.0, bits=4, variant=dvar))
                outs.extend(q4_bf16_dual_gemv(xm, w4_big, s_big, b_big, wb_96, bits=4, variant=dvar))
    if include_w13:
        x_m1 = mx.zeros((1, 128), dtype=mx.bfloat16)
        w_q1 = mx.zeros((256, 4), dtype=mx.uint32)
        s_h16 = mx.ones((256, 1), dtype=mx.float16)
        ids_w = mx.arange(64, dtype=mx.int32)
        wl_3 = mx.zeros((3,), dtype=mx.float32)
        for sv in W13_SYMQ1_PRELUT_VARIANTS:
            outs.extend(symq1_coarse_head_bmax(x_m1, w_q1, s_h16, variant=sv))
        outs.append(q8_gather_rescore_fp32(x_m1, w_big, s_big, b_big, ids_w, tg_size=64))
        for m_rows in (2, 3, 4, 5):
            xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
            st = mx.zeros((m_rows, 3, 512), dtype=mx.bfloat16)
            res = mx.zeros((m_rows, 512), dtype=mx.bfloat16)
            for hv in W13_HEAD_VARIANTS:
                outs.append(q8_decode_head(xm, w_big, s_big, b_big, variant=hv))
            outs.append(q8_gemv_wide_write(xm, w_big, s_big, b_big, st, wl_3, wl_3, 0.1, residual=res))
    if include_w14:
        x_m1 = mx.zeros((1, 128), dtype=mx.bfloat16)
        w_q1 = mx.zeros((256, 4), dtype=mx.uint32)
        s_h16 = mx.ones((256, 1), dtype=mx.float16)
        w4_big = mx.zeros((512, 16), dtype=mx.uint32)
        xp_64 = mx.zeros((64, 128), dtype=mx.bfloat16)
        xp_128 = mx.zeros((128, 128), dtype=mx.bfloat16)
        for sv in W14_SYMQ1_TG_VARIANTS:
            outs.extend(symq1_coarse_head_bmax(x_m1, w_q1, s_h16, variant=sv))
        for pvar in ("m16n64_k32_cs", "m32n128_k32_cs", "m32n128_k32_pf", "m64n64_k64_cs"):
            xp = xp_64 if pvar == "m16n64_k32_cs" else xp_128
            outs.append(q8_prefill_mma(xp, w4_big, s_big, b_big, bits=4, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp, w4_big, s_big, b_big, 16.0, bits=4, variant=pvar))
            outs.append(q8_prefill_mma(xp, w_big, s_big, b_big, bits=8, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp, w_big, s_big, b_big, 16.0, bits=8, variant=pvar))
        outs.append(q8_decode_head(x_bf4, w_big, s_big, b_big, variant="m8n32_k128"))
        for m_rows in (4, 5):
            xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
            outs.append(q8_decode_head(xm, w_big, s_big, b_big, variant="r4_fpre_sp"))
        outs.append(skinny_q4_gemv(x_bf4, w_big, s_big, b_big, bits=8, variant="m8n32_k128"))
        outs.append(skinny_q4_gemv(x_bf4, w4_big, s_big, b_big, bits=4, variant="m8n64_k64"))
        outs.append(q8_gemv_crelu2(x_bf4, w_big, s_big, b_big, 16.0, bits=8, variant="m8n32_k128"))
        outs.append(q8_gemv_add(x_bf4, w_big, s_big, b_big, r_big4, bits=8, variant="m8n32_k128"))
    if include_w15:
        w4_big = mx.zeros((512, 16), dtype=mx.uint32)
        xp_128 = mx.zeros((128, 128), dtype=mx.bfloat16)
        for pvar in ("m64n64_k32_p8", "m64n64_k32_p8_pf", "m64n64_k32_p0_pf", "m64n64_k32_db"):
            outs.append(q8_prefill_mma(xp_128, w4_big, s_big, b_big, bits=4, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp_128, w4_big, s_big, b_big, 16.0, bits=4, variant=pvar))
            outs.append(q8_prefill_mma(xp_128, w_big, s_big, b_big, bits=8, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp_128, w_big, s_big, b_big, 16.0, bits=8, variant=pvar))
        for m_rows in (2, 3, 4, 5):
            xm = mx.zeros((m_rows, 128), dtype=mx.bfloat16)
            rm = mx.zeros((m_rows, 512), dtype=mx.bfloat16)
            for hv in W15_HEAD_VARIANTS:
                outs.append(q8_decode_head(xm, w_big, s_big, b_big, variant=hv))
            for dv in W15_TRUNK_DECODE_VARIANTS:
                outs.append(skinny_q4_gemv(xm, w4_big, s_big, b_big, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xm, w_big, s_big, b_big, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xm, w4_big, s_big, b_big, 16.0, bits=4, variant=dv))
                outs.append(q8_gemv_add(xm, w_big, s_big, b_big, rm, bits=8, variant=dv))
    if include_w16:
        # Use K=1024 and K=768 so W16 VPT=16, VPT=32 (u4), and VPT=8 (routed_up) fast PSOs compile!
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_1k = mx.zeros((64, 256), dtype=mx.uint32)
        s_1k = mx.ones((64, 16), dtype=mx.bfloat16)
        b_1k = mx.zeros((64, 16), dtype=mx.bfloat16)
        wb_1k = mx.zeros((16, 1024), dtype=mx.bfloat16)
        w8_768 = mx.zeros((64, 192), dtype=mx.uint32)
        s_768 = mx.ones((64, 12), dtype=mx.bfloat16)
        b_768 = mx.zeros((64, 12), dtype=mx.bfloat16)
        xp_128 = mx.zeros((128, 128), dtype=mx.bfloat16)
        w4_big = mx.zeros((512, 16), dtype=mx.uint32)
        for pvar in W16_PREFILL_MMA_VARIANTS:
            outs.append(q8_prefill_mma(xp_128, w4_big, s_big, b_big, bits=4, variant=pvar))
            outs.append(q8_prefill_mma_crelu2(xp_128, w4_big, s_big, b_big, 16.0, bits=4, variant=pvar))
            outs.append(q8_prefill_mma(xp_128, w_big, s_big, b_big, bits=8, variant=pvar))
        for m_rows in (2, 3, 4, 5):
            xm_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            xm_768 = mx.zeros((m_rows, 768), dtype=mx.bfloat16)
            rm_64 = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
            for hv in W16_HEAD_VARIANTS:
                outs.append(q8_decode_head(xm_1k, w8_1k, s_1k, b_1k, variant=hv))
            for dv in W16_TRUNK_DECODE_VARIANTS:
                outs.append(skinny_q4_gemv(xm_1k, w4_1k, s_1k, b_1k, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xm_1k, w8_1k, s_1k, b_1k, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xm_1k, w4_1k, s_1k, b_1k, 16.0, bits=4, variant=dv))
                outs.append(q8_gemv_crelu2(xm_1k, w8_1k, s_1k, b_1k, 16.0, bits=8, variant=dv))
                outs.append(q8_gemv_add(xm_768, w8_768, s_768, b_768, rm_64, bits=8, variant=dv))
            outs.extend(q4_bf16_dual_gemv(xm_1k, w4_1k, s_1k, b_1k, wb_1k, bits=4, variant="m1_r4_qdot"))
    if include_w17:
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_1k = mx.zeros((64, 256), dtype=mx.uint32)
        s_1k = mx.ones((64, 16), dtype=mx.bfloat16)
        b_1k = mx.zeros((64, 16), dtype=mx.bfloat16)
        wb_1k = mx.zeros((16, 1024), dtype=mx.bfloat16)
        w8_768 = mx.zeros((64, 192), dtype=mx.uint32)
        s_768 = mx.ones((64, 12), dtype=mx.bfloat16)
        b_768 = mx.zeros((64, 12), dtype=mx.bfloat16)
        # Sparse col-major w2_col warmup: K=256, N=256 (Q8 & Q4)
        wc8 = mx.zeros((256, 64), dtype=mx.uint32)
        wc4 = mx.zeros((256, 32), dtype=mx.uint32)
        sc_c = mx.ones((256, 4), dtype=mx.bfloat16)
        bc_c = mx.zeros((256, 4), dtype=mx.bfloat16)
        for m_rows in (1, 2, 3, 4, 5):
            xm_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            xm_768 = mx.zeros((m_rows, 768), dtype=mx.bfloat16)
            xm_256 = mx.zeros((m_rows, 256), dtype=mx.bfloat16)
            rm_64 = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
            if m_rows >= 2:
                for hv in W17_HEAD_VARIANTS:
                    outs.append(q8_decode_head(xm_1k, w8_1k, s_1k, b_1k, variant=hv))
                for dv in W17_TRUNK_DECODE_VARIANTS:
                    outs.append(skinny_q4_gemv(xm_1k, w4_1k, s_1k, b_1k, bits=4, variant=dv))
                    outs.append(skinny_q4_gemv(xm_1k, w8_1k, s_1k, b_1k, bits=8, variant=dv))
                    outs.append(q8_gemv_crelu2(xm_1k, w4_1k, s_1k, b_1k, 16.0, bits=4, variant=dv))
                    outs.append(q8_gemv_crelu2(xm_1k, w8_1k, s_1k, b_1k, 16.0, bits=8, variant=dv))
                    outs.append(q8_gemv_add(xm_768, w8_768, s_768, b_768, rm_64, bits=8, variant=dv))
                outs.extend(q4_bf16_dual_gemv(xm_1k, w4_1k, s_1k, b_1k, wb_1k, bits=4, variant="m1_r4_qh16c"))
                outs.extend(q4_bf16_dual_gemv(xm_1k, w4_1k, s_1k, b_1k, wb_1k, bits=4, variant="m1_r4_qh16_eo"))
            for sv in ("bal_b128_s4", "bal_b256_s4", "bal_b256_s8"):
                outs.append(q_sparse_col_gemv(xm_256, wc8, sc_c, bc_c, bits=8, variant=sv))
                outs.append(q_sparse_col_gemv(xm_256, wc4, sc_c, bc_c, bits=4, variant=sv))
        xp_c = mx.zeros((64, 256), dtype=mx.bfloat16)
        for pv in W17_COL_PREFILL_MMA_VARIANTS:
            outs.append(q_col_prefill_mma(xp_c, wc8, sc_c, bc_c, bits=8, variant=pv))
            outs.append(q_col_prefill_mma(xp_c, wc4, sc_c, bc_c, bits=4, variant=pv))
    if include_w18:
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_1k = mx.zeros((64, 256), dtype=mx.uint32)
        s_1k = mx.ones((64, 16), dtype=mx.bfloat16)
        b_1k = mx.zeros((64, 16), dtype=mx.bfloat16)
        wb_1k = mx.zeros((16, 1024), dtype=mx.bfloat16)
        w8_768 = mx.zeros((64, 192), dtype=mx.uint32)
        s_768 = mx.ones((64, 12), dtype=mx.bfloat16)
        b_768 = mx.zeros((64, 12), dtype=mx.bfloat16)
        for m_rows in (2, 3, 4, 5):
            xm_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            xm_768 = mx.zeros((m_rows, 768), dtype=mx.bfloat16)
            rm_64 = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
            for hv in W18_HEAD_VARIANTS:
                outs.append(q8_decode_head(xm_1k, w8_1k, s_1k, b_1k, variant=hv))
            for dv in W18_TRUNK_DECODE_VARIANTS:
                outs.append(skinny_q4_gemv(xm_1k, w4_1k, s_1k, b_1k, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xm_1k, w8_1k, s_1k, b_1k, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xm_1k, w4_1k, s_1k, b_1k, 16.0, bits=4, variant=dv))
                outs.append(q8_gemv_crelu2(xm_1k, w8_1k, s_1k, b_1k, 16.0, bits=8, variant=dv))
                outs.append(q8_gemv_add(xm_768, w8_768, s_768, b_768, rm_64, bits=8, variant=dv))
            outs.extend(q4_bf16_dual_gemv(xm_1k, w4_1k, s_1k, b_1k, wb_1k, bits=4, variant="m1_h2c_v8_r4"))
            outs.extend(q4_bf16_dual_gemv(xm_1k, w4_1k, s_1k, b_1k, wb_1k, bits=4, variant="m1_h2c_rx_v8_r4"))
    if include_w18 or include_head_bmax:
        w8_128 = mx.zeros((128, 256), dtype=mx.uint32)
        s_128 = mx.ones((128, 16), dtype=mx.bfloat16)
        b_128 = mx.zeros((128, 16), dtype=mx.bfloat16)
        for m_rows in (1, 2, 3, 4, 5):
            xm_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            outs.extend(q8_decode_head(xm_1k, w8_128, s_128, b_128, variant="r4_fpre_sp", return_bmax=True))
            outs.extend(q8_decode_head(xm_1k, w8_128, s_128, b_128, variant="r4_fpre_sp", threadgroup_size=128, return_bmax=True))
            outs.extend(q8_decode_head(xm_1k, w8_128, s_128, b_128, variant="r4_fpre_sp", return_bmax=True, bmax_block_size=32))
            outs.extend(q8_decode_head(xm_1k, w8_128, s_128, b_128, variant="m1_h2c_rx_v8_r4", return_bmax=True))
            outs.extend(q8_decode_head(xm_1k, w8_128, s_128, b_128, variant="m1_h2c_rx_v8_r4", return_bmax=True, bmax_block_size=32))
    if include_w19:
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_128 = mx.zeros((128, 256), dtype=mx.uint32)
        s_1k = mx.ones((64, 16), dtype=mx.bfloat16)
        b_1k = mx.zeros((64, 16), dtype=mx.bfloat16)
        s_128 = mx.ones((128, 16), dtype=mx.bfloat16)
        b_128 = mx.zeros((128, 16), dtype=mx.bfloat16)
        wc8 = mx.zeros((256, 32), dtype=mx.uint32)
        sc_c = mx.ones((256, 2), dtype=mx.bfloat16)
        bc_c = mx.zeros((256, 2), dtype=mx.bfloat16)
        for m_rows in (1, 2, 3, 4, 5):
            xh_1k = mx.zeros((m_rows, 1024), dtype=mx.float16)
            xh_256 = mx.zeros((m_rows, 256), dtype=mx.float16)
            for dv in ("m1_h2c_r4", "m1_h2c_r4_s4", "m1_h2c_rx_v8_r4", "m1_h2c_rx_v8_r4_s4", "m1_h2c_rx_v8_r8", "m1_r4_qh16c"):
                outs.append(skinny_q4_gemv(xh_1k, w4_1k, s_1k, b_1k, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xh_1k, w8_128, s_128, b_128, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xh_1k, w4_1k, s_1k, b_1k, 16.0, bits=4, variant=dv, out_dtype=mx.float16))
            outs.extend(q8_decode_head(xh_1k, w8_128, s_128, b_128, variant="r4_fpre_sp", return_bmax=True, bmax_block_size=32))
            outs.extend(q8_decode_head(xh_1k, w8_128, s_128, b_128, variant="m1_h2c_rx_v8_r4", return_bmax=True, bmax_block_size=32))
            for sv in W19_SPARSE_COL_VARIANTS:
                outs.append(q_sparse_col_gemv(xh_256, wc8, sc_c, bc_c, bits=8, variant=sv))
    if include_w21:
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_1k = mx.zeros((128, 256), dtype=mx.uint32)
        s_64 = mx.ones((64, 16), dtype=mx.bfloat16)
        b_64 = mx.zeros((64, 16), dtype=mx.bfloat16)
        s_128 = mx.ones((128, 16), dtype=mx.bfloat16)
        b_128 = mx.zeros((128, 16), dtype=mx.bfloat16)
        w8_768 = mx.zeros((64, 192), dtype=mx.uint32)
        s_768 = mx.ones((64, 12), dtype=mx.bfloat16)
        b_768 = mx.zeros((64, 12), dtype=mx.bfloat16)
        for m_rows in (1, 2, 3, 4, 5):
            xh_1k = mx.zeros((m_rows, 1024), dtype=mx.float16)
            xb_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            xh_768 = mx.zeros((m_rows, 768), dtype=mx.float16)
            rm_64 = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
            for dv in W21_TRUNK_DECODE_VARIANTS:
                outs.append(skinny_q4_gemv(xh_1k, w4_1k, s_64, b_64, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xb_1k, w4_1k, s_64, b_64, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xh_1k, w8_1k, s_128, b_128, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xh_1k, w4_1k, s_64, b_64, 16.0, bits=4, variant=dv, out_dtype=mx.float16))
                outs.append(q8_gemv_crelu2(xh_1k, w8_1k, s_128, b_128, 16.0, bits=8, variant=dv, out_dtype=mx.float16))
                outs.append(q8_gemv_add(xh_768, w8_768, s_768, b_768, rm_64, bits=8, variant=dv))
            for hv in W21_HEAD_VARIANTS:
                outs.append(q8_decode_head(xh_1k, w8_1k, s_128, b_128, variant=hv))
                outs.extend(q8_decode_head(xh_1k, w8_1k, s_128, b_128, variant=hv, return_bmax=True, bmax_block_size=32))
                outs.extend(q8_decode_head(xh_1k, w8_1k, s_128, b_128, variant=hv, return_bmax=True, bmax_block_size=128))
    if include_c26:
        w4_1k = mx.zeros((64, 128), dtype=mx.uint32)
        w8_1k = mx.zeros((128, 256), dtype=mx.uint32)
        s_64 = mx.ones((64, 16), dtype=mx.bfloat16)
        b_64 = mx.zeros((64, 16), dtype=mx.bfloat16)
        s_128 = mx.ones((128, 16), dtype=mx.bfloat16)
        b_128 = mx.zeros((128, 16), dtype=mx.bfloat16)
        w8_768 = mx.zeros((64, 192), dtype=mx.uint32)
        s_768 = mx.ones((64, 12), dtype=mx.bfloat16)
        b_768 = mx.zeros((64, 12), dtype=mx.bfloat16)
        for m_rows in (1, 2, 3, 4, 5):
            xb_1k = mx.zeros((m_rows, 1024), dtype=mx.bfloat16)
            xb_768 = mx.zeros((m_rows, 768), dtype=mx.bfloat16)
            rm_64 = mx.zeros((m_rows, 64), dtype=mx.bfloat16)
            for dv in C26_FPRE_DECODE_VARIANTS:
                outs.append(skinny_q4_gemv(xb_1k, w4_1k, s_64, b_64, bits=4, variant=dv))
                outs.append(skinny_q4_gemv(xb_1k, w8_1k, s_128, b_128, bits=8, variant=dv))
                outs.append(q8_gemv_crelu2(xb_1k, w4_1k, s_64, b_64, 16.0, bits=4, variant=dv, out_dtype=mx.bfloat16))
                outs.append(q8_gemv_crelu2(xb_1k, w8_1k, s_128, b_128, 16.0, bits=8, variant=dv, out_dtype=mx.bfloat16))
                outs.append(q8_gemv_add(xb_768, w8_768, s_768, b_768, rm_64, bits=8, variant=dv))
            for hv in C26_FPRE_HEAD_VARIANTS:
                outs.append(q8_decode_head(xb_1k, w8_1k, s_128, b_128, variant=hv))
                outs.extend(q8_decode_head(xb_1k, w8_1k, s_128, b_128, variant=hv, return_bmax=True, bmax_block_size=32))
    mx.eval(*outs)


__all__ = [
    "C26_FPRE_DECODE_VARIANTS",
    "C26_FPRE_HEAD_VARIANTS",
    "DEFAULT_G13_PREFILL_MIN_ROWS",
    "DEFAULT_G13_PREFILL_MMA_MIN_ROWS",
    "DEFAULT_G13_PREFILL_MODE",
    "DEFAULT_G13_TRUNK_DECODE_ROUTES",
    "DEFAULT_Q8_HEAD_PER_M_VARIANTS",
    "DEFAULT_Q8_HEAD_VARIANT",
    "DEFAULT_Q8_PREFILL_MMA_VARIANT",
    "DEFAULT_Q8_TG_16LANE",
    "DEFAULT_Q8_TG_32LANE",
    "DEFAULT_Q8_TG_8LANE",
    "DEFAULT_Q8_TRUNK_VARIANT",
    "DEFAULT_USE_CUSTOM_M1_Q8_ADD",
    "DEFAULT_USE_CUSTOM_M1_Q8_CRELU2",
    "DEFAULT_USE_CUSTOM_M1_Q8_GEMV",
    "G13PrefillQ8Linear",
    "G13SparseColQLinear",
    "G13TrunkQ8Linear",
    "MAX_SKINNY_Q8_M",
    "NATIVE_F16_TRUNK_DECODE_VARIANTS",
    "Q4_TRUNK_GROUPS_ENV",
    "Q4_TRUNK_GROUP_SUFFIXES",
    "Q8_BITS",
    "Q8_FLOAT_EXCLUDE_SUFFIXES",
    "Q8_GROUP_SIZE",
    "Q8_HEAD_CHUNK_M_LIMIT",
    "Q8_HEAD_NATIVE_F32_MIN_M",
    "Q8_HEAD_VOCAB_CHUNK",
    "Q8_HEAD_W10_VARIANTS",
    "Q8_PREFILL_MMA_VARIANTS",
    "Q_COARSE_HEAD_VARIANTS",
    "SMALL_N_Q8_32LANE_THRESHOLD",
    "SYMQ1_COARSE_VARIANTS",
    "SYMQ2_COARSE_VARIANTS",
    "SkinnyQ8Linear",
    "W12_PREFILL_MMA_VARIANTS",
    "W12_TRUNK_DECODE_VARIANTS",
    "W13_HEAD_VARIANTS",
    "W13_SYMQ1_PRELUT_VARIANTS",
    "W14_HEAD_VARIANTS",
    "W14_PREFILL_MMA_VARIANTS",
    "W14_SYMQ1_TG_VARIANTS",
    "W14_TRUNK_DECODE_VARIANTS",
    "W15_HEAD_VARIANTS",
    "W15_PREFILL_MMA_VARIANTS",
    "W15_TRUNK_DECODE_VARIANTS",
    "W16_HEAD_VARIANTS",
    "W16_PREFILL_MMA_VARIANTS",
    "W16_TRUNK_DECODE_VARIANTS",
    "W17_COL_PREFILL_MMA_VARIANTS",
    "W17_HEAD_VARIANTS",
    "W17_SPARSE_COL_VARIANTS",
    "W17_TRUNK_DECODE_VARIANTS",
    "W18_HEAD_VARIANTS",
    "W18_TRUNK_DECODE_VARIANTS",
    "W19_SPARSE_COL_VARIANTS",
    "W21_HEAD_VARIANTS",
    "W21_M8_MMA_DECODE_VARIANTS",
    "W21_PREDEQ_DECODE_VARIANTS",
    "W21_RXW_DECODE_VARIANTS",
    "W21_TRUNK_DECODE_VARIANTS",
    "add_rmsnorm_bf16",
    "dual_rmsnorm_q8_gemv",
    "g13_prefill_q8_matmul",
    "install_g13_prefill_q8_linears",
    "install_g13_sparse_col_w2",
    "install_g13_trunk_q8_linears",
    "install_skinny_q8_linears",
    "is_q8_affine_linear",
    "is_q_affine_linear",
    "linear_q8_or_bf16",
    "make_mtp_symq_hooks",
    "parse_q4_trunk_groups",
    "q4_bf16_dual_gemv",
    "q8_decode_head",
    "q8_gather_rescore_fp32",
    "q8_gemv_add",
    "q8_gemv_crelu2",
    "q8_gemv_wide_write",
    "q8_prefill_mma",
    "q8_prefill_mma_crelu2",
    "q8_triple_gemv_m1",
    "q_coarse_head_bmax",
    "q_col_prefill_mma",
    "q_sparse_col_gemv",
    "quantize_layer_q8_affine",
    "quantize_symq1_gs128",
    "quantize_symq2_gs128",
    "quantize_trunk_q8_affine",
    "rmsnorm_q8_gemv_crelu2",
    "should_use_custom_m1_q8",
    "skinny_q4_gemv",
    "skinny_q8_gemv",
    "skinny_q8_linear_fn",
    "symq1_coarse_head_bmax",
    "symq2_coarse_head_bmax",
    "warmup_m1max_q8_kernels",
]
