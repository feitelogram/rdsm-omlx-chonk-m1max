import os
# SPDX-License-Identifier: Apache-2.0
"""Dense Clamped-ReLU2 FFN and Latent Shortcut MoE for Mistral Large 5."""


import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.quant_matmul import fast as quant_fast
from .config import TextConfig
from ._m1max_bf16_kernels import (
    bf16_gemv_add,
    bf16_gemv_crelu2,
    moe_weighted_sum_rms_norm,
    skinny_bf16_gemv,
)
from ._m1max_moe_kernels import (
    can_use_dual_gate_down,
    can_use_mxfp4_lut_fast_path,
    project_moe_dual_gate_down,
    moe_route_and_sort_topk10,
    moe_route_topk10_sigmoid_bias,
    mxfp4_switch_mlp_forward,
    q8_routed_down_half,
    project_moe_gate_down_fused,
    switch_mlp_chunked_sorted_forward,
    switch_mlp_prefill_mma_forward,
)
from ._m1max_q8_kernels import (
    is_q8_affine_linear,
    is_q_affine_linear,
    q8_gemv_add,
    q8_gemv_crelu2,
)
from .kernels import clamped_relu2_fast, mxfp4_relu2, wide_read_rms_norm, wide_write


def clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    """Apply Mistral Large 5 tanh-clamped squared ReLU activation."""
    return clamped_relu2_fast(x, clamp_scale)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward network with tanh-clamped squared ReLU."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, clamp_scale: float
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if (
            not self.training
            and x.dtype in (mx.bfloat16, mx.float16)
            and mx.default_device() == mx.gpu
        ):
            rows = x.size // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
            if (
                not is_nax_available()
                and is_q_affine_linear(self.w1)
                and rows >= 1
            ):
                # W7-D2a + W14-P1 empirical M1 Max G13 crossover:
                # - Q8 Shared w1 (N<=4096): M=1..5 u8x16_m; Q8 Dense w1 (N>4096): M=1..3 u8x16_m.
                # - Q4 Shared w1 (N<=4096): M=2 r4_hpre (1.15x, -1.6ms/28L).
                # - Short warm prefill tails (17..127): m16n64_k32_cs fused crelu2 (1.09x Q4, 1.37x Q8)!
                n_out = self.w1.weight.shape[0]
                w_bits = int(getattr(self.w1, "bits", 8))
                w_gs = int(getattr(self.w1, "group_size", 64))
                if w_bits == 8 and n_out > 4096 and 1 <= rows <= 5:
                    # C26 pure-bf16 exact-FP32 G13 winners for 4L Q8 dense_w1+cr (beats C25b across ALL M=1..5!):
                    _dw1_map = {
                        1: "p8_r2_u4_fpre",
                        2: "p16_r2_fpre",
                        3: "p8_r2_u4_fpre_bfu4",
                        4: "p16_r2_fpre_t128_bfu4",
                        5: "p8_r2_u4_fpre_t128_bfu4",
                    }
                    h = q8_gemv_crelu2(
                        x,
                        self.w1.weight,
                        self.w1.scales,
                        self.w1.biases,
                        self.clamp_scale,
                        group_size=w_gs,
                        bits=8,
                        force_custom_m1=True,
                        variant=_dw1_map[rows],
                        out_dtype=x.dtype,
                    )
                    return self.w2(h)
                if w_bits == 8 and n_out <= 4096 and 1 <= rows <= 5:
                    h = q8_gemv_crelu2(
                        x,
                        self.w1.weight,
                        self.w1.scales,
                        self.w1.biases,
                        self.clamp_scale,
                        group_size=w_gs,
                        bits=8,
                        force_custom_m1=True,
                        variant="u8x16_m",
                    )
                    return self.w2(h)
                if w_bits == 4 and n_out <= 4096 and 1 <= rows <= 3:
                    # C26 pure-bf16 exact-FP32 G13 winners for 28L Q4 shared_w1+cr (M=1 1.11x -0.15ms, M=2 1.25x stk, M=3 1.35x stk!):
                    _sw1_map = {
                        1: "p8_r2_u4_fpre_t128_bfu4",
                        2: "p16_r2_fpre_bfu4",
                        3: "p16_r2_fpre_t128_bfu4",
                    }
                    h = q8_gemv_crelu2(
                        x,
                        self.w1.weight,
                        self.w1.scales,
                        self.w1.biases,
                        self.clamp_scale,
                        group_size=w_gs,
                        bits=4,
                        force_custom_m1=True,
                        variant=_sw1_map[rows],
                        out_dtype=x.dtype,
                    )
                    return self.w2(h)
                if 17 <= rows <= 127:
                    h = q8_gemv_crelu2(
                        x,
                        self.w1.weight,
                        self.w1.scales,
                        self.w1.biases,
                        self.clamp_scale,
                        group_size=w_gs,
                        bits=w_bits,
                        prefill_mma_min_rows=17,
                        prefill_mma_variant="m16n64_k32_cs",
                    )
                    return self.w2(h)
            if (
                isinstance(self.w1, nn.Linear)
                and "bias" not in self.w1
                and self.w1.weight.dtype == mx.bfloat16
            ):
                # M1 Max G13 empirical crossover: fused crelu2 wins 2.5-3.4x at M=2..6
                # and 1.03x at M=1 on Dense FFN (N>=8192); unfused is faster at M=1 for N=4096.
                if (2 <= rows <= 6) or (rows == 1 and self.w1.weight.shape[0] >= 8192):
                    h = bf16_gemv_crelu2(x, self.w1.weight, self.clamp_scale)
                    return self.w2(h)
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class SwitchClampedReLU2MLP(nn.Module):
    """Non-gated switched expert MLP with clamped squared-ReLU activation."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
        *,
        perm_slots: mx.array | None = None,
        x_half: mx.array | None = None,
        routed_norm_weight: mx.array | None = None,
        routed_norm_eps: float = 1e-5,
    ) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        if (
            not do_sort
            and not self.training
            and not is_nax_available()
            and mx.default_device() == mx.gpu
            and can_use_mxfp4_lut_fast_path(self, x.squeeze(-2).squeeze(-2), indices)
        ):
            # W17-SPARSE-MOE-W2 real M1 Max G13 sweep: c8k4_pf2 (4 KiB = 8 TGs/core, 0.00e+00!)
            # exploits 89.5% live ReLU^2 zero sparsity (1.63-2.59x on w2_col across T=1..5);
            # cleanly falls back to u4_g32_w15_perm_allhalf_s2 on any non-repacked layer!
            _moe_dec_preset = os.environ.get(
                "OMLX_M1MAX_MOE_DECODE_PRESET", "u4_g32_w17_sparse_c8k8_zl2"
            )
            out = mxfp4_switch_mlp_forward(
                self,
                x.squeeze(-2).squeeze(-2),
                indices,
                scores=scores,
                weighted_sum=weighted_sum,
                use_dedup=_moe_dec_preset,
                perm_slots=perm_slots,
                x_half=x_half,
                quant_fast=quant_fast,
            )
            if weighted_sum and routed_norm_weight is not None:
                return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
            return out
        _is_w2_col = bool(getattr(self, "_m1max_w2_col_major", False))
        if (
            (do_sort or _is_w2_col)
            and not self.training
            and not is_nax_available()
            and mx.default_device() == mx.gpu
            and x.dtype in (mx.bfloat16, mx.float16)
            and (_is_w2_col or indices.size >= 72 * max(1, indices.shape[-1]))
            and getattr(self.w1, "mode", None) == "mxfp4"
            and getattr(self.w2, "mode", None) == "mxfp4"
        ):
            # W17-P1-MOE 3-regime auto preset (T<=384 m16n64_dpf_u2_bl, 384<T<=1536 m32n64_spf_u2_bl,
            # T>1536 m32n128_spf_pp_u2_bl; auto-dispatches non-transposed w2_col MMA on repacked layers!).
            _moe_pf_preset = os.environ.get("OMLX_M1MAX_MOE_PREFILL_PRESET", "w18_auto_asym")
            return switch_mlp_prefill_mma_forward(
                self,
                x.squeeze(-2).squeeze(-2),
                indices,
                scores=scores,
                weighted_sum=weighted_sum,
                prefill_mma_preset=_moe_pf_preset,
                in_dtype="half",
                cs_half=True,
                gather_x=True,
                max_routes_per_eval=20480,
                lagged_eval=True,
                quant_fast=quant_fast,
                routed_norm_weight=routed_norm_weight,
                routed_norm_eps=routed_norm_eps,
            )
        if (
            do_sort
            and not self.training
            and mx.default_device() == mx.gpu
            and indices.size > 32768
        ):
            out = switch_mlp_chunked_sorted_forward(
                self,
                x.squeeze(-2).squeeze(-2),
                indices,
                scores=scores,
                weighted_sum=weighted_sum,
                max_routes_per_eval=32768,
                quant_fast=quant_fast,
            )
            if weighted_sum and routed_norm_weight is not None:
                return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
            return out
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        w = self.w1
        if (
            not do_sort
            and not self.training
            and x.ndim == 5
            and x.shape[0] == 1
            and 1 <= x.shape[1] <= 6
            and x.shape[2:] == (1, 1, 768)
            and x.dtype == mx.bfloat16
            and indices.shape == (*x.shape[:2], 10)
            and type(w) is QuantizedSwitchLinear
            and w.mode == "mxfp4"
            and w.bits == 4
            and w.group_size == 32
            and w.weight.shape[1:] == (4096, 96)
            and w.scales.shape == (w.weight.shape[0], 4096, 24)
            and w.scales.dtype == mx.uint8
            and w.weight.dtype == mx.uint32
            and "bias" not in w
            and mx.default_device() == mx.gpu
            and is_nax_available()
        ):
            h = mxfp4_relu2(x, w.weight, w.scales, indices, self.clamp_scale)
        else:
            h = clamped_relu2(w(x, idx, sorted_indices=do_sort), self.clamp_scale)
        y = self.w2(h, idx, sorted_indices=do_sort)
        if do_sort:
            if (
                weighted_sum
                and y.dtype in (mx.bfloat16, mx.float16)
                and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
            ):
                out = quant_fast.moe_weighted_sum(y, inv_order, scores)
                if routed_norm_weight is not None:
                    return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
                return out
            y = _scatter_unsort(y, inv_order, indices.shape)
        y = y.squeeze(-2)
        if weighted_sum:
            out = mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
            if routed_norm_weight is not None:
                return mx.fast.rms_norm(out, routed_norm_weight, routed_norm_eps)
            return out
        return y


class WideResidualReadout(nn.Module):
    """Mix wide residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wide_read_rms_norm(streams, self.read_logit, norm.weight, norm.eps)


class WideResidualConnection(WideResidualReadout):
    """Wide residual stream reader + retention-discounted writer."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(
        self,
        config: TextConfig,
        *,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.router_bias_space = config.router_bias_space
        self.has_shortcut = has_shortcut
        self.uses_wide_residual = uses_wide_residual

        if uses_wide_residual:
            self.shortcut_wide_residual: WideResidualReadout | None = (
                WideResidualReadout(config.num_residual_streams)
            )
        else:
            self.shortcut_wide_residual = None

        if has_shortcut:
            self.shortcut_norm: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.shortcut_norm = None

        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        if config.use_load_balancing_bias:
            self.router_biases: mx.array | None = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )
        else:
            self.router_biases = None

        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, self.latent_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(self.latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(
            self.latent_size, config.hidden_size, bias=False
        )
        self.switch_mlp = SwitchClampedReLU2MLP(
            self.latent_size,
            config.moe_intermediate_size,
            self.num_experts,
            config.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(router_input).astype(mx.float32)
        if self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        else:
            scores = mx.softmax(logits, axis=-1)

        if self.router_biases is not None:
            bias = self.router_biases.astype(mx.float32)
            keys = (logits + bias) if self.router_bias_space == "logit" else (scores + bias)
        else:
            keys = scores

        inds = mx.argpartition(-keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm_topk_prob:
            denom = mx.sum(weights, axis=-1, keepdims=True)
            weights = weights / mx.maximum(denom, 1e-20)
        weights = weights * self.routed_scaling_factor
        return inds, weights

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        has_fused_gd = getattr(self, "_m1max_gate_down_weight", None) is not None
        rows = shortcut_input.shape[0] * shortcut_input.shape[1]
        perm_slots: mx.array | None = None
        x_half: mx.array | None = None
        if not self.training and has_fused_gd and mx.default_device() == mx.gpu:
            gate_logits, routed_in = project_moe_gate_down_fused(
                self, shortcut_input, skinny_linear_fn=skinny_bf16_gemv
            )
            if 1 <= rows <= 6 and not is_nax_available():
                inds, weights, perm_slots, x_half = moe_route_and_sort_topk10(
                    gate_logits,
                    self.router_biases,
                    top_k=self.top_k,
                    routed_scaling_factor=self.routed_scaling_factor,
                    scoring_func=self.scoring_func,
                    router_bias_space=self.router_bias_space,
                    norm_topk_prob=self.norm_topk_prob,
                    x_in=routed_in,
                )
            else:
                inds, weights = moe_route_topk10_sigmoid_bias(
                    gate_logits,
                    self.router_biases,
                    top_k=self.top_k,
                    routed_scaling_factor=self.routed_scaling_factor,
                    scoring_func=self.scoring_func,
                    router_bias_space=self.router_bias_space,
                    norm_topk_prob=self.norm_topk_prob,
                )
        elif not self.training and mx.default_device() == mx.gpu and shortcut_input.dtype in (mx.bfloat16, mx.float16):
            if (
                not is_nax_available()
                and os.environ.get("OMLX_M1MAX_DUAL_GD", "1") != "0"
                and can_use_dual_gate_down(self, shortcut_input)
            ):
                # W19-DUAL-GD: 1-dispatch Q8/Q4 routed_down (fp16=x_half) + BF16 router (-29 dispatches/cyc, 0.00e+00 exact!)
                _dual_var = "u2_hx_r2s2" if rows <= 3 else "u2_fpre_r4s2"
                gate_logits, routed_in = project_moe_dual_gate_down(
                    self, shortcut_input, variant=_dual_var
                )
                x_half = routed_in
            else:
                gate_logits = self.gate(shortcut_input)
                if (
                    rows in (3, 5)
                    and not is_nax_available()
                    and shortcut_input.dtype in (mx.bfloat16, mx.float16)
                    and is_q8_affine_linear(self.routed_expert_down_proj)
                    and int(self.routed_expert_down_proj.weight.shape[0]) == 768
                    and int(shortcut_input.shape[-1]) == 3072
                ):
                    _down = self.routed_expert_down_proj
                    routed_in = q8_routed_down_half(
                        shortcut_input,
                        _down.weight,
                        _down.scales,
                        _down.biases,
                        group_size=_down.group_size,
                        variant="r2s2" if rows == 3 else "r2s4",
                    )
                    x_half = routed_in
                else:
                    routed_in = self.routed_expert_down_proj(shortcut_input)
            if 1 <= rows <= 6 and not is_nax_available():
                if x_half is None and routed_in.dtype == mx.bfloat16:
                    inds, weights, perm_slots, x_half = moe_route_and_sort_topk10(
                        gate_logits,
                        self.router_biases,
                        top_k=self.top_k,
                        routed_scaling_factor=self.routed_scaling_factor,
                        scoring_func=self.scoring_func,
                        router_bias_space=self.router_bias_space,
                        norm_topk_prob=self.norm_topk_prob,
                        x_in=routed_in,
                    )
                else:
                    inds, weights, perm_slots = moe_route_and_sort_topk10(
                        gate_logits,
                        self.router_biases,
                        top_k=self.top_k,
                        routed_scaling_factor=self.routed_scaling_factor,
                        scoring_func=self.scoring_func,
                        router_bias_space=self.router_bias_space,
                        norm_topk_prob=self.norm_topk_prob,
                    )
            else:
                inds, weights = moe_route_topk10_sigmoid_bias(
                    gate_logits,
                    self.router_biases,
                    top_k=self.top_k,
                    routed_scaling_factor=self.routed_scaling_factor,
                    scoring_func=self.scoring_func,
                    router_bias_space=self.router_bias_space,
                    norm_topk_prob=self.norm_topk_prob,
                )
        else:
            inds, weights = self._route(shortcut_input)
            routed_in = self.routed_expert_down_proj(shortcut_input)

        shared_out = self.shared_experts(ffn_input)
        if (
            not self.training
            and mx.default_device() == mx.gpu
            and 1 <= rows <= 6
            and routed_in.dtype in (mx.bfloat16, mx.float16)
            and isinstance(self.routed_expert_norm, nn.RMSNorm)
        ):
            y_raw = self.switch_mlp(
                routed_in, inds, scores=None, weighted_sum=False, perm_slots=perm_slots, x_half=x_half
            )
            routed_normed = moe_weighted_sum_rms_norm(
                y_raw,
                weights,
                self.routed_expert_norm.weight,
                self.routed_expert_norm.eps,
            )
            if (
                not is_nax_available()
                and rows in (1, 2, 3, 6)
                and is_q8_affine_linear(self.routed_expert_up_proj)
                and routed_normed.dtype == mx.bfloat16
                and shared_out.dtype == mx.bfloat16
            ):
                up = self.routed_expert_up_proj
                _up_var = "r4_fpre" if rows == 1 else ("r4_qdot" if rows == 2 else ("p16_r4_fpre_t128_bfu4" if rows == 3 else "u8x16_m"))
                return q8_gemv_add(
                    routed_normed,
                    up.weight,
                    up.scales,
                    up.biases,
                    shared_out,
                    force_custom_m1=True,
                    variant=_up_var,
                )
            if (
                2 <= rows <= 6
                and isinstance(self.routed_expert_up_proj, nn.Linear)
                and "bias" not in self.routed_expert_up_proj
                and routed_normed.dtype == mx.bfloat16
                and self.routed_expert_up_proj.weight.dtype == mx.bfloat16
                and shared_out.dtype == mx.bfloat16
            ):
                return bf16_gemv_add(
                    routed_normed, self.routed_expert_up_proj.weight, shared_out
                )
            return self.routed_expert_up_proj(routed_normed) + shared_out

        if (
            not self.training
            and not is_nax_available()
            and mx.default_device() == mx.gpu
            and rows >= 72
            and routed_in.dtype == mx.bfloat16
            and isinstance(self.routed_expert_norm, nn.RMSNorm)
        ):
            routed_normed = self.switch_mlp(
                routed_in,
                inds,
                scores=weights,
                weighted_sum=True,
                routed_norm_weight=self.routed_expert_norm.weight,
                routed_norm_eps=self.routed_expert_norm.eps,
            )
            return self.routed_expert_up_proj(routed_normed) + shared_out
        routed_out = self.switch_mlp(
            routed_in, inds, scores=weights, weighted_sum=True
        )
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(routed_out))
        return routed_out + shared_out
