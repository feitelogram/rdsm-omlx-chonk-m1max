# SPDX-License-Identifier: Apache-2.0
"""Parity tests for Mistral Large 5 raw MXFP4 bounded expert residency."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

from omlx.patches.mistral_large5.config import ModelConfig, TextConfig
from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP
from omlx.patches.mistral_large5.moe_offload import (
    MistralLarge5ExpertOffloadPlan,
    OffloadSwitchClampedReLU2MLP,
    estimate_expert_savings,
    make_mxfp4_switch_linear,
)


def test_mistral_large5_raw_mxfp4_offload_parity(tmp_path: Path) -> None:
    mx.random.seed(42)
    num_experts, latent_dim, inter_dim, top_k = 16, 64, 128, 4
    cfg = ModelConfig(
        text_config=TextConfig(
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=32,
            intermediate_size=128,
            hybrid_layer_pattern="M*E",
            n_routed_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=inter_dim,
            moe_latent_size=latent_dim,
        )
    )

    w1_fp = mx.random.normal((num_experts, inter_dim, latent_dim), dtype=mx.bfloat16) * 0.1
    w2_fp = mx.random.normal((num_experts, latent_dim, inter_dim), dtype=mx.bfloat16) * 0.1
    w1_q, w1_s = mx.quantize(w1_fp, group_size=32, bits=4, mode="mxfp4")
    w2_q, w2_s = mx.quantize(w2_fp, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w1_q, w1_s, w2_q, w2_s)

    ref = SwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0)
    ref.w1 = make_mxfp4_switch_linear(latent_dim, inter_dim, num_experts, 32)
    ref.w2 = make_mxfp4_switch_linear(inter_dim, latent_dim, num_experts, 32)
    ref.w1.weight, ref.w1.scales = w1_q, w1_s
    ref.w2.weight, ref.w2.scales = w2_q, w2_s
    mx.eval(ref.parameters())

    # Mirror Mistral Megatron raw layout: "*E" experts live under mixer sublayer 1.
    tensors = {}
    for e in range(num_experts):
        tensors[f"layers.1.experts.{e}.w1.weight"] = (
            np.asarray(w1_q[e]).view(np.uint8).reshape(inter_dim, latent_dim // 2).copy()
        )
        tensors[f"layers.1.experts.{e}.w1.weight_scale"] = np.asarray(w1_s[e]).copy()
        tensors[f"layers.1.experts.{e}.w2.weight"] = (
            np.asarray(w2_q[e]).view(np.uint8).reshape(latent_dim, inter_dim // 2).copy()
        )
        tensors[f"layers.1.experts.{e}.w2.weight_scale"] = np.asarray(w2_s[e]).copy()

    shard_name = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    weight_map = {k: shard_name for k in tensors}
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    saved = estimate_expert_savings(tmp_path, 0.5)
    assert saved > 0

    plan = MistralLarge5ExpertOffloadPlan(tmp_path, cfg, fraction=0.5)
    try:
        assert plan.capacity == 8
        cand = OffloadSwitchClampedReLU2MLP(
            SwitchClampedReLU2MLP(latent_dim, inter_dim, num_experts, 16.0),
            plan,
            block_idx=1,
        )

        for seq_len in (1, 4, 32):
            x = mx.random.normal((1, seq_len, latent_dim), dtype=mx.bfloat16)
            rng = np.random.default_rng(100 + seq_len)
            inds_np = np.stack(
                [rng.choice(num_experts, size=top_k, replace=False) for _ in range(seq_len)]
            )[None, :, :]
            inds = mx.array(inds_np, dtype=mx.int32)
            scores = mx.softmax(
                mx.random.normal((1, seq_len, top_k), dtype=mx.float32), axis=-1
            )
            y_ref_unsummed = ref(x, inds, scores=scores, weighted_sum=False)
            y_ref_fp32 = mx.sum(
                y_ref_unsummed.astype(mx.float32) * scores[..., None].astype(mx.float32),
                axis=-2,
            ).astype(y_ref_unsummed.dtype)
            y_ref_bf16 = ref(x, inds, scores=scores, weighted_sum=True)
            y_cand = cand(x, inds, scores=scores, weighted_sum=True)
            mx.eval(y_ref_fp32, y_ref_bf16, y_cand)
            diff_fp32 = float(
                mx.max(mx.abs(y_ref_fp32.astype(mx.float32) - y_cand.astype(mx.float32))).item()
            )
            diff_bf16 = float(
                mx.max(mx.abs(y_ref_bf16.astype(mx.float32) - y_cand.astype(mx.float32))).item()
            )
            assert min(diff_fp32, diff_bf16) == 0.0, (
                f"Bit-exact parity failed at T={seq_len}: diff_fp32={diff_fp32}, diff_bf16={diff_bf16}"
            )

        # Exercise dynamic release / restore hooks used by oMLX scheduler.
        freed = cand.slots.release_slots(4)
        assert freed > 0 and cand.slots.capacity == 4
        grown = cand.slots.restore_slots()
        assert grown > 0 and cand.slots.capacity == 8
    finally:
        plan.close()
