# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk).

Supports both converted MLX checkpoints (config.json + language_model.*)
and raw Mistral release directories (params.json / consolidated-*.safetensors
+ tekken.json) with optional bounded MXFP4 MoE expert residency.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from . import oq as ml5_oq
from ._m1max_bf16_kernels import (
    install_skinny_bf16_linears,
    warmup_m1max_bf16_kernels,
)
from ...custom_kernels.nax import is_nax_available
from ._m1max_dsa_kernels import (
    fuse_dsa_ik_w_zero_copy,
    fuse_dsa_qkv_ik_w_zero_copy,
    warmup_m1max_dsa_kernels,
)
from ._m1max_q8_kernels import (
    G13TrunkQ8Linear,
    install_g13_prefill_q8_linears,
    install_g13_trunk_q8_linears,
    quantize_trunk_q8_affine,
    warmup_m1max_q8_kernels,
)
from ._m1max_gdp_kernels import (
    fuse_gdp_in_proj_zero_copy,
    warmup_m1max_gdp_kernels,
)
from ._m1max_wideres_kernels import warmup_m1max_wideres_kernels
from ._m1max_moe_kernels import (
    fuse_moe_gate_down_zero_copy,
    repack_switch_mlp_w2_col_major,
)
from ._m1max_paged_embed import PagedEmbedding
from .moe import MistralLatentMoE
from .config import ModelConfig, blocks_of_sublayers
from .model import Model
from ...custom_kernels.quant_matmul import fast as quant_fast
from ._m1max_moe_offload import (
    ContiguousExpertOffloadPlan,
    EnhancedOffloadSwitchClampedReLU2MLP,
    PrefillScratchRing,
    StagingBufferPool,
)
from .moe_offload import (
    _find_index_and_format,
    _header_with_offset,
    _pread_exact_into,
    make_mxfp4_switch_linear,
)
from .processing import load_processor, tekken_tokenizer, write_processor_configs, write_tokenizer_files

logger = logging.getLogger(__name__)

_VISION_WEIGHT_PREFIXES = (
    "vision_tower.",
    "multi_modal_projector.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)

_RAW_EXPERT_RE = re.compile(r"experts\.(\d+)\.(w[12])\.(weight|weight_scale)")

_NP_DTYPES = {
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, None),
    "F32": (np.float32, None),
    "U8": (np.uint8, None),
    "I8": (np.int8, None),
    "U16": (np.uint16, None),
    "I16": (np.int16, None),
    "U32": (np.uint32, None),
    "I32": (np.int32, None),
    "I64": (np.int64, None),
}


def _quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], config: ModelConfig
) -> None:
    quantization = config.quantization
    if quantization is None:
        return
    default_spec = {
        k: quantization[k] for k in ("group_size", "bits", "mode") if k in quantization
    }

    def predicate(path: str, _module: nn.Module) -> bool | dict[str, Any]:
        if f"{path}.scales" not in weights:
            return False
        return quantization.get(path, default_spec)

    nn.quantize(model, class_predicate=predicate)


class _ShardReader:
    """Positional tensor reader for raw safetensors shards (with F_NOCACHE on macOS)."""

    def __init__(self, model_path: Path, weight_map: dict[str, str]) -> None:
        self.path = model_path
        self.weight_map = weight_map
        self._fds: dict[str, int] = {}
        self._headers: dict[str, dict[str, Any]] = {}
        self._data_start: dict[str, int] = {}

    def _open(self, fname: str) -> tuple[int, dict[str, Any], int]:
        if fname not in self._fds:
            full = self.path / fname
            hdr, start = _header_with_offset(full)
            fd = os.open(full, os.O_RDONLY)
            if sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"):
                with contextlib.suppress(OSError):
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self._fds[fname] = fd
            self._headers[fname] = hdr
            self._data_start[fname] = start
        return self._fds[fname], self._headers[fname], self._data_start[fname]

    def read_array(self, key: str) -> mx.array:
        fname = self.weight_map[key]
        fd, hdr, data_start = self._open(fname)
        meta = hdr[key]
        o0, o1 = meta["data_offsets"]
        nbytes = o1 - o0
        buf = bytearray(nbytes)
        _pread_exact_into(fd, memoryview(buf), data_start + o0)
        np_dt, view_dt = _NP_DTYPES[meta["dtype"]]
        arr = np.frombuffer(buf, dtype=np_dt).reshape(meta["shape"])
        out = mx.array(arr)
        if view_dt is not None:
            out = out.view(view_dt)
        return out

    def close(self) -> None:
        fds, self._fds = self._fds, {}
        for fd in fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)


def _bind_offload(
    model: Model,
    model_path: Path,
    config: ModelConfig,
    fraction: float,
    *,
    weight_map: dict[str, str],
    is_raw: bool,
    mtp_resident: bool,
) -> tuple[ContiguousExpertOffloadPlan, list[Any]]:
    del mtp_resident
    plan = ContiguousExpertOffloadPlan.from_model_config(
        model_path,
        config,
        fraction,
        weight_map=weight_map,
        is_raw=is_raw,
    )
    shared_ring = PrefillScratchRing(
        plan.latent_size,
        plan.inter_size,
        ring_slots=16,
        group_size=plan.group_size,
    )
    shared_pool = StagingBufferPool(plan.expected_lengths, max_buffers=32)
    slots = []
    for layer in model.language_model.model.layers:
        if layer.spec.is_moe and layer.mlp is not None:
            wrapped = EnhancedOffloadSwitchClampedReLU2MLP(
                layer.mlp.switch_mlp,
                plan,
                layer.layer_idx,
                scratch_ring=shared_ring,
                staging_pool=shared_pool,
                eviction_policy="slru_lfu",
                prefill_threshold=16,
                use_dedup="m1max_auto",
                use_lut_w2=True,
                enable_prefill_hoisted_prefetch=True,
                quant_fast=quant_fast,
            )
            layer.mlp.switch_mlp = wrapped
            slots.append(wrapped.slots)
    object.__setattr__(model, "_moe_offload_slots", slots)
    object.__setattr__(model, "_moe_offload_plan", plan)
    object.__setattr__(model, "_moe_prefill_ring", shared_ring)
    object.__setattr__(model, "_moe_staging_pool", shared_pool)
    logger.info(
        "Mistral Large 5 H2 MoE offload active: %d layers, %d/%d resident/layer (%.2f GiB + %.0f MiB ring, policy=slru_lfu, hoisted_prefetch=on, raw=%s)",
        len(slots),
        plan.capacity,
        plan.count,
        plan.full_bytes * (plan.capacity / max(plan.count, 1)) / (1024**3),
        shared_ring.total_bytes / (1024**2),
        is_raw,
    )
    return plan, slots





def _install_c10_g13_prefill_linears(lang):
    # Real M1 Max G13 Wave 12 proof (task-2510):
    # - Decode: surgical per-(N,K,M) zero-barrier W12 multi-row routes save
    #   -0.75 / -2.23 / -2.82 ms across M=2/3/4 while keeping stock_bf16 everywhere else.
    # - Prefill: hybrid mma (128..511) + C7-1 dequant (>=512), using W12 m64n32_k32_cs
    #   (7.5 KiB, 4 TG/core) on Q4 linears and k32_hd on Q8 linears (dodging T=77/95
    #   odd-M tile padding by keeping mma_min_rows=128).
    report = install_g13_trunk_q8_linears(
        lang,
        prefill_min_rows=512,
        prefill_mma_min_rows=128,
        prefill_mode="hybrid",
        prefill_mma_variant="k32_hd",
        q4_prefill_mma_variant="m64n32_k32_cs",
        decode_routes="stock_bf16",
        q4_decode_routes="stock_bf16",
        shape_decode_routes={
            # Wave 16 real M1 Max G13 cold-DRAM winners (task-3550): oMLX m1_verify_qmv
            # beats stock & C17 across ALL trunk projections at M=2,3 (-1.15..-1.25 ms/cyc)
            # and Q8 gdp_oproj / dsa_oproj at M=4!
            # C25b: 100% exact-FP32 accum M1 Max G13 cold-DRAM winners (0 hacc, M=1 pure bf16 -> 0 PPL drift!):
            # 32L Q4 gdp_wqkv [18432,3072]: M=2,3,4 m1_h2c_r4 (3.43/4.20/5.12ms vs 5.09/5.73/5.68ms stk!)
            # 28L Q4 shared_w2 [3072,4096]: M=2,3 m1_h2c_r4 (zero-cast from shared_w1+cr fp16!)
            # 32L Q8 gdp.o_proj [3072,1536]: M=2,3 m1_qmv (0.86/1.07ms bf16!)
            (18432, 3072, 4): {
                2: "m1_qmv" if os.environ.get("OMLX_W16_Q4_QH16", "1") == "0" else "m1_h2c_r4",
                3: "m1_qmv" if os.environ.get("OMLX_W16_Q4_QH16", "1") == "0" else "m1_h2c_r4",
            },
            (3072, 4096, 4): {2: "m1_h2c_r4", 3: "m1_h2c_r4"},
            (3072, 1536, 8): {2: "m1_qmv", 3: "m1_qmv"},
            (512, 3072, 8): {3: "m1_qmv", 4: "m1_qmv", 5: "m1_qmv"},
            (3072, 12288, 8): {2: "m1_v8_r4_qdot", 3: "m1_v8_r4_qdot", 4: "m1_qmv"},
            (4608, 3072, 8): {2: "m1_qmv", 3: "m1_v8_r4_qdot", 4: "m1_qmv"},
            (3072, 4096, 8): {2: "m1_qmv", 3: "m1_r4_qdot", 4: "m1_r4_qdot"},
            (12288, 3072, 8): {2: "m1_qmv", 3: "m1_qmv"},
        },
    )
    # W14-P1 real M1 Max G13 short-tail winner (1.53x Q4 wqkv_gate, 1.37x Q8 dense_w1):
    # route 17..127 rows on N>=4096 linears to m16n64_k32_cs, keeping 128..511 & >=512 unchanged!
    for _, mod in lang.named_modules():
        if isinstance(mod, G13TrunkQ8Linear) and int(mod.weight.shape[0]) >= 4096:
            object.__setattr__(mod, "_prefill_mma_min_rows", 17)
    return report


def _is_sparse_w2_enabled() -> bool:
    return os.environ.get("OMLX_M1MAX_SPARSE_W2", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _maybe_repack_switch_mlp_w2_col(sw) -> bool:
    if (
        not _is_sparse_w2_enabled()
        or is_nax_available()
        or mx.default_device() != mx.gpu
    ):
        return False
    w1 = getattr(sw, "w1", None)
    if w1 is None or getattr(w1, "weight", None) is None or int(w1.weight.shape[1]) < 256:
        return False
    _pack_w1_lossless = os.environ.get("OMLX_M1MAX_LOSSLESS_SCALES", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )
    _pack_w2_lossless = os.environ.get("OMLX_M1MAX_LOSSLESS_W2_SCALES", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )
    return bool(
        repack_switch_mlp_w2_col_major(
            sw,
            pack_w1_scales_s2=_pack_w1_lossless,
            pack_scales_s2=_pack_w2_lossless,
            pack_scales_s4=_pack_w2_lossless,
        )
    )


def _is_trunk_q8_enabled() -> bool:
    return os.environ.get("OMLX_ML5_TRUNK_Q8", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _is_lm_head_q8_enabled() -> bool:
    return os.environ.get("OMLX_ML5_LM_HEAD_Q8", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _get_trunk_q4_groups() -> str:
    env = os.environ.get("OMLX_ML5_TRUNK_Q4_GROUPS")
    if env is None:
        return "gdp_wqkv,shared"
    val = env.strip()
    if val.lower() in ("0", "false", "no", "off", "none"):
        return ""
    return val


def _maybe_install_swift_lora(model: Model) -> None:
    """Install opt-in Track C [THINK]-gated L32..L39 + readout Swift LoRA if configured via env."""
    _swift_lora_path = os.environ.get("OMLX_M1MAX_SWIFT_LORA_PATH", "").strip()
    if not _swift_lora_path:
        return
    try:
        from ._m1max_swift_lora import install_swift_lora_on_model

        _sl_scale_env = os.environ.get("OMLX_M1MAX_SWIFT_LORA_SCALE", "").strip()
        _sl_scale = float(_sl_scale_env) if _sl_scale_env else None
        _sl_to_env = os.environ.get("OMLX_M1MAX_SWIFT_LORA_THINK_ONLY", "").strip().lower()
        _sl_think_only = (
            None
            if not _sl_to_env
            else (_sl_to_env not in ("0", "false", "no", "off"))
        )
        _sl_ctrl = install_swift_lora_on_model(
            model.language_model.model,
            _swift_lora_path,
            scale=_sl_scale,
            think_only=_sl_think_only,
            enabled=True,
        )
        logger.info(
            "Track C SwiftLoRA active: path=%s layers=%s rank=%d/%d scale=%.3f think_only=%s resident=%.2f MiB fp=%s",
            _swift_lora_path,
            list(_sl_ctrl.pack.config.layers),
            _sl_ctrl.pack.config.rank,
            _sl_ctrl.pack.config.readout_rank,
            _sl_ctrl.scale,
            _sl_ctrl.think_only,
            _sl_ctrl.pack.resident_bytes / (1024.0 * 1024.0),
            _sl_ctrl.pack.config.fingerprint,
        )
    except Exception as _sl_exc:
        logger.warning("Failed to load Track C SwiftLoRA %s: %s", _swift_lora_path, _sl_exc)


def _apply_m1max_c3_optimizations(model: Model, config: ModelConfig) -> None:
    """Install zero-copy weight fusions, W3-1 SkinnyBF16Linear, and pre-compile Metal PSOs."""
    if mx.default_device() != mx.gpu:
        return
    # Skip fusing FP32 synthetic unit-test models (only fuse BF16/FP16 inference weights).
    if config.text_config.hidden_size < 256:
        return
    lang = model.language_model
    # Keep model.mtp untouched so Q8 draft-only MTP shadows installed by
    # configure_mtp() are never overwritten or bypassed by BF16 trunk fusions.
    all_layers = list(lang.model.layers)
    n_gdp = n_dsa = n_dsa2 = n_moe = 0
    for layer in all_layers:
        if getattr(layer, "is_linear_attention", False):
            if fuse_gdp_in_proj_zero_copy(layer.self_attn) is not None:
                n_gdp += 1
        elif getattr(layer, "self_attn", None) is not None:
            if fuse_dsa_qkv_ik_w_zero_copy(layer.self_attn) is not None:
                n_dsa += 1
            elif fuse_dsa_ik_w_zero_copy(layer.self_attn) is not None:
                n_dsa2 += 1
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            if fuse_moe_gate_down_zero_copy(mlp):
                n_moe += 1
    report = install_skinny_bf16_linears(
        model,
        include_mtp=False,
        skip_external_fused=True,
        skip_moe_gate_down=(n_moe > 0),
    )
    warmup_m1max_bf16_kernels()
    if _is_trunk_q8_enabled():
        warmup_m1max_q8_kernels(include_per_m=True, include_w11_mtp=True, include_w12=True, include_w16=True, include_w17=True, include_w18=True, include_head_bmax=True, include_w19=True, include_w21=True, include_c26=True)
        try:
            from omlx.patches.m1_verify_qmv import m1_qmm as _m1_qmm_warm
            _wq4, _s4, _b4 = mx.quantize(mx.zeros((64, 512), dtype=mx.bfloat16), group_size=64, bits=4)
            _wq8, _s8, _b8 = mx.quantize(mx.zeros((64, 512), dtype=mx.bfloat16), group_size=64, bits=8)
            _wt = []
            for _m in (2, 3):
                _x = mx.zeros((_m, 512), dtype=mx.bfloat16)
                _wt.append(_m1_qmm_warm(_x, _wq4, _s4, _b4, bits=4, group_size=64))
                _wt.append(_m1_qmm_warm(_x, _wq8, _s8, _b8, bits=8, group_size=64))
            _wt.append(_m1_qmm_warm(mx.zeros((4, 512), dtype=mx.bfloat16), _wq8, _s8, _b8, bits=8, group_size=64))
            mx.eval(*_wt)
        except Exception:
            pass
    warmup_m1max_dsa_kernels()
    text = config.text_config
    warmup_m1max_wideres_kernels(
        dtypes=(mx.bfloat16,),
        hidden_size=int(text.hidden_size),
        num_streams=int(text.num_residual_streams),
    )
    try:
        from ._m1max_wideres_kernels import wide_write_and_read_normed_v8, wide_write_and_read2_normed_v8
        _hs = int(text.hidden_size)
        _ns = int(text.num_residual_streams)
        _s = mx.zeros((1, 2, _ns, _hs), dtype=mx.bfloat16)
        _u = mx.zeros((1, 2, _hs), dtype=mx.bfloat16)
        _lg = mx.zeros((_ns,), dtype=mx.float32)
        _nw = mx.ones((_hs,), dtype=mx.bfloat16)
        mx.eval(
            *wide_write_and_read_normed_v8(_s, _u, _lg, _lg, 0.1, _lg, _nw, 1e-5, out_dtype=mx.float16),
            *wide_write_and_read2_normed_v8(_s, _u, _lg, _lg, 0.1, _lg, _nw, _lg, _nw, 1e-5, out1_dtype=mx.float16, out2_dtype=mx.float16),
            *wide_write_and_read2_normed_v8(_s, _u, _lg, _lg, 0.1, _lg, _nw, _lg, _nw, 1e-5, out1_dtype=mx.bfloat16, out2_dtype=mx.float16),
        )
    except Exception:
        pass
    warmup_m1max_gdp_kernels(
        num_heads=int(text.linear_num_value_heads),
        dtype=mx.bfloat16,
        has_lower_bound=text.linear_decay_lower_bound is not None,
    )
    logger.info(
        "Mistral Large 5 kernels active: fused_gdp=%d, fused_dsa3=%d, fused_dsa2=%d, fused_moe_gd=%d, "
        "skinny_bf16=%d (%.1f MiB), trunk_q8=%s",
        n_gdp,
        n_dsa,
        n_dsa2,
        n_moe,
        report["patched_count"],
        report["patched_mib"],
        _is_trunk_q8_enabled(),
    )


def _load_mxfp4_switch_full(
    reader: _ShardReader,
    raw_prefix: str,
    num_experts: int,
    latent_size: int,
    inter_size: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Load a full 512-expert MXFP4 layer directly into packed uint32 + uint8 arrays."""
    w1_w = mx.zeros((num_experts, inter_size, latent_size // 8), dtype=mx.uint32)
    w1_s = mx.zeros((num_experts, inter_size, latent_size // 32), dtype=mx.uint8)
    w2_w = mx.zeros((num_experts, latent_size, inter_size // 8), dtype=mx.uint32)
    w2_s = mx.zeros((num_experts, latent_size, inter_size // 32), dtype=mx.uint8)
    mx.eval(w1_w, w1_s, w2_w, w2_s)
    v_w1_w = np.asarray(memoryview(w1_w))
    v_w1_s = np.asarray(memoryview(w1_s))
    v_w2_w = np.asarray(memoryview(w2_w))
    v_w2_s = np.asarray(memoryview(w2_s))
    for e in range(num_experts):
        for key, dst in (
            (f"{raw_prefix}.experts.{e}.w1.weight", v_w1_w[e]),
            (f"{raw_prefix}.experts.{e}.w1.weight_scale", v_w1_s[e]),
            (f"{raw_prefix}.experts.{e}.w2.weight", v_w2_w[e]),
            (f"{raw_prefix}.experts.{e}.w2.weight_scale", v_w2_s[e]),
        ):
            fname = reader.weight_map[key]
            fd, hdr, data_start = reader._open(fname)
            o0, o1 = hdr[key]["data_offsets"]
            _pread_exact_into(
                fd,
                memoryview(dst.reshape(-1).view(np.uint8)),
                data_start + o0,
            )
    return w1_w, w1_s, w2_w, w2_s


def _load_raw_mistral_release(
    model_path: Path,
    config: ModelConfig,
    weight_map: dict[str, str],
    *,
    trust_remote_code: bool,
    load_mtp: bool,
    load_vision: bool,
    moe_expert_offload_resident_fraction: float | None,
) -> tuple[Model, Any]:
    if not load_vision:
        config.vision_config = None
    model = Model(config)

    mtp_requested = bool(load_mtp or is_mtp_active())
    has_mtp_weights = any(k.startswith(("mtp_layers.", "mtp_")) for k in weight_map)
    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    use_offload = (
        moe_expert_offload_resident_fraction is not None
        and float(moe_expert_offload_resident_fraction) < 1.0
    )
    plan: ContiguousExpertOffloadPlan | None = None
    paged_embed: PagedEmbedding | None = None
    offloaded_param_keys: set[str] = set()
    _pe_env = os.environ.get("OMLX_ML5_PAGED_EMBED")
    if _pe_env is None:
        # Zero-offload Track 2A Q8 trunk has ample wired headroom (~8.5 GiB free)
        # for 100% bit-exact resident BF16 nn.Embedding, eliminating all GPU->CPU
        # x.tolist() pipeline drains across backbone+MTP (-4 to -7 ms/cyc!).
        _use_paged_embed = bool(use_offload or not _is_trunk_q8_enabled())
    else:
        _use_paged_embed = _pe_env.strip().lower() not in ("0", "false", "no", "off")
    if _use_paged_embed and mx.default_device() == mx.gpu and config.text_config.hidden_size >= 256:
        try:
            paged_embed = PagedEmbedding.from_model_path(
                model_path, pinned_rows=8192, lru_rows=32768
            )
            model.language_model.model.embed_tokens = paged_embed
            object.__setattr__(model, "_paged_embedding", paged_embed)
        except Exception as exc:
            logger.warning("PagedEmbedding unavailable (%s); using resident tok_embeddings", exc)
            paged_embed = None
    if use_offload:
        assert moe_expert_offload_resident_fraction is not None
        plan, _ = _bind_offload(
            model,
            model_path,
            config,
            float(moe_expert_offload_resident_fraction),
            weight_map=weight_map,
            is_raw=True,
            mtp_resident=mtp_requested and has_mtp_weights,
        )
        for layer in model.language_model.model.layers:
            if layer.spec.is_moe:
                stem = f"language_model.model.layers.{layer.layer_idx}.mlp.switch_mlp"
                offloaded_param_keys.update(
                    (
                        f"{stem}.switch_mlp.w1.weight",
                        f"{stem}.switch_mlp.w1.scales",
                        f"{stem}.switch_mlp.w2.weight",
                        f"{stem}.switch_mlp.w2.scales",
                    )
                )

    text = config.text_config
    blocks = blocks_of_sublayers(text.hybrid_layer_pattern)
    linear_stems = {
        f"language_model.model.layers.{i}"
        for i, lt in enumerate(text.layer_types)
        if lt == "linear_attention"
    }
    vision_cfg = config.vision_config

    # Group raw keys by target stem so we load + fuse + eval one block at a time
    # (keeps peak transient RAM < 300 MiB).
    top_keys: list[str] = []
    block_keys: dict[str, list[tuple[str, str]]] = {}
    mtp_keys: dict[str, list[tuple[str, str]]] = {}
    vision_keys: list[str] = []
    full_moe_sublayers: dict[int, int] = {}

    for key in weight_map:
        if key.endswith((".qscale_weight", ".qscale_act")):
            continue
        if key.startswith(ml5_oq._VISION_PREFIXES):
            if load_vision and vision_cfg is not None:
                vision_keys.append(key)
            continue
        if m := ml5_oq._SUBLAYER.fullmatch(key):
            sub_idx = int(m[1])
            block_idx = blocks[sub_idx]
            stem = f"language_model.model.layers.{block_idx}"
            rest = m[2]
            if _RAW_EXPERT_RE.fullmatch(rest):
                if not use_offload:
                    full_moe_sublayers[block_idx] = sub_idx
                continue
            block_keys.setdefault(stem, []).append((key, rest))
        elif m := ml5_oq._MTP_LAYER.fullmatch(key):
            if not (mtp_requested and has_mtp_weights):
                continue
            stem = f"language_model.mtp.layers.{m[1]}"
            rest = m[2]
            if _RAW_EXPERT_RE.fullmatch(rest):
                continue
            mtp_keys.setdefault(stem, []).append((key, rest))
        elif key in ml5_oq._TOP:
            target = "language_model." + ml5_oq._TOP[key]
            if target.startswith("language_model.mtp.") and not (
                mtp_requested and has_mtp_weights
            ):
                continue
            if paged_embed is not None and target == "language_model.model.embed_tokens.weight":
                continue
            top_keys.append(key)
        else:
            raise ValueError(f"Unmapped Mistral Large 5 raw key: {key}")

    reader = _ShardReader(model_path, weight_map)
    loaded_names: set[str] = set()
    try:
        def _commit(batch: dict[str, mx.array]) -> None:
            if not batch:
                return
            for name, val in batch.items():
                if name.endswith(ml5_oq._FLOAT32):
                    batch[name] = val.astype(mx.float32)
            model.load_weights(list(batch.items()), strict=False)
            mx.eval(*batch.values())
            loaded_names.update(batch.keys())

        # 1. Top-level weights (embed_tokens, lm_head, norm, wide_residual_readout, mtp norms/linear)
        for key in top_keys:
            target = "language_model." + ml5_oq._TOP[key]
            _commit({target: reader.read_array(key)})

        # 2. Vision tower (only if load_vision=True)
        if load_vision and vision_cfg is not None and vision_keys:
            vis_batch: dict[str, mx.array] = {}
            for key in vision_keys:
                name, val = ml5_oq._vision(
                    key,
                    reader.read_array(key),
                    vision_cfg.num_attention_heads,
                    vision_cfg.head_dim,
                )
                vis_batch[name] = val
                if len(vis_batch) >= 16:
                    _commit(vis_batch)
                    vis_batch = {}
            _commit(vis_batch)

        # 3. Main decoder blocks (dense + GDP/DSA + MoE routers/shared)
        def _load_grouped_stems(grouped: dict[str, list[tuple[str, str]]]) -> None:
            for stem in sorted(grouped):
                parts: dict[str, mx.array] = {}
                batch: dict[str, mx.array] = {}
                for raw_key, rest in grouped[stem]:
                    val = reader.read_array(raw_key)
                    if pm := ml5_oq._FUSED_PART.fullmatch(rest):
                        parts[pm[1]] = val
                    else:
                        batch[f"{stem}.{ml5_oq._rename(rest)}"] = val
                if parts:
                    fusions = (
                        ml5_oq._GDP_FUSIONS if stem in linear_stems else ml5_oq._MQA_FUSIONS
                    )
                    for fused, names in fusions:
                        tensors = [parts.pop(n) for n in names]
                        if fused == "conv1d":
                            tensors = [mx.expand_dims(t, -1) for t in tensors]
                        batch[f"{stem}.self_attn.{fused}.weight"] = mx.concatenate(tensors)
                    if parts:
                        raise ValueError(f"Unmapped fused parts in {stem}: {sorted(parts)}")
                _commit(batch)

        _load_grouped_stems(block_keys)

        # 3b. Optional Track 2A streaming affine Q8(gs=64) bulk trunk (+ optional lm_head).
        # Runs BEFORE Step 4 full MXFP4 expert load so peak load RAM stays ~50.8 GiB.
        # Real M1 Max G13 cold-DRAM benchmark proved MLX native nn.QuantizedLinear(8, gs=64)
        # has zero skinny-M cliff and beats custom skinny_q8 across M=1..6 (-4.7 to -8.5 ms/step),
        # so use_skinny_q8_linear=False while lm_head uses exact FP32 q8_decode_head.
        trunk_q8_active = False
        if (
            _is_trunk_q8_enabled()
            and mx.default_device() == mx.gpu
            and text.hidden_size >= 256
        ):
            lm_head_q8 = _is_lm_head_q8_enabled()
            q4_groups_str = _get_trunk_q4_groups()
            q8_report = quantize_trunk_q8_affine(
                model.language_model,
                quantize_lm_head=lm_head_q8,
                include_mtp=False,
                use_skinny_q8_linear=False,
                q4_groups=q4_groups_str,
                stream_eval=True,
            )
            for qpath in q8_report["quantized_paths"]:
                w_key = f"language_model.{qpath}.weight"
                if w_key in loaded_names:
                    loaded_names.add(f"language_model.{qpath}.scales")
                    loaded_names.add(f"language_model.{qpath}.biases")
            trunk_q8_active = q8_report["quantized_count"] > 0
            g13_prefill_count = 0
            if trunk_q8_active and not is_nax_available():
                prefill_q8_rep = _install_c10_g13_prefill_linears(
                    model.language_model
                )
                g13_prefill_count = int(prefill_q8_rep["patched_count"])
                model.language_model._omlx_prefill_scratch_bytes = int(
                    prefill_q8_rep["max_scratch_mib"] * 1024 * 1024
                )
            _q4_cnt = int(q8_report.get("q4_count", 0))
            _q4_grps = ",".join(q8_report.get("q4_groups", ())) or "none"
            _track_lbl = "Track 2B Q8+Q4(gs=64)" if _q4_cnt > 0 else "Track 2A Q8(gs=64)"
            logger.info(
                "%s trunk active (lm_head_q8=%s, q4_groups=%s [q4=%d], g13_prefill=%d): quantized %d linears "
                "(%.1f -> %.1f MiB, saved %.1f MiB; skipped %d sensitive)",
                _track_lbl,
                lm_head_q8,
                _q4_grps,
                _q4_cnt,
                g13_prefill_count,
                q8_report["quantized_count"],
                q8_report["bf16_mib_before"],
                q8_report["q8_mib_after"],
                q8_report["saved_mib"],
                len(q8_report["skipped_sensitive"]),
            )

        # 4. Full-residency main MoE experts (only if offload is disabled)
        if not use_offload:
            for moe_load_idx, (block_idx, sub_idx) in enumerate(sorted(full_moe_sublayers.items())):
                layer = model.language_model.model.layers[block_idx]
                assert layer.mlp is not None
                sw = layer.mlp.switch_mlp
                w1 = make_mxfp4_switch_linear(
                    text.moe_latent_size,
                    text.moe_intermediate_size,
                    text.n_routed_experts,
                )
                w2 = make_mxfp4_switch_linear(
                    text.moe_intermediate_size,
                    text.moe_latent_size,
                    text.n_routed_experts,
                )
                w1_w, w1_s, w2_w, w2_s = _load_mxfp4_switch_full(
                    reader,
                    f"layers.{sub_idx}",
                    text.n_routed_experts,
                    text.moe_latent_size,
                    text.moe_intermediate_size,
                )
                w1.weight, w1.scales = w1_w, w1_s
                w2.weight, w2.scales = w2_w, w2_s
                sw.w1, sw.w2 = w1, w2
                mx.eval(w1.weight, w1.scales, w2.weight, w2.scales)
                _repacked = _maybe_repack_switch_mlp_w2_col(sw)
                del w1_w, w1_s, w2_w, w2_s
                if _repacked or (moe_load_idx + 1) % 4 == 0:
                    mx.clear_cache()
                stem = f"language_model.model.layers.{block_idx}.mlp.switch_mlp"
                loaded_names.update(
                    (
                        f"{stem}.w1.weight",
                        f"{stem}.w1.scales",
                        f"{stem}.w2.weight",
                        f"{stem}.w2.scales",
                    )
                )

        # 5. MTP layers + MTP MXFP4 experts (kept resident when MTP is active)
        if mtp_requested and has_mtp_weights:
            _load_grouped_stems(mtp_keys)
            for mtp_idx, mtp_layer in enumerate(model.language_model.mtp.layers):
                if getattr(mtp_layer, "mlp", None) is not None and hasattr(
                    mtp_layer.mlp, "switch_mlp"
                ):
                    sw = mtp_layer.mlp.switch_mlp
                    w1 = make_mxfp4_switch_linear(
                        text.moe_latent_size,
                        text.moe_intermediate_size,
                        text.n_routed_experts,
                    )
                    w2 = make_mxfp4_switch_linear(
                        text.moe_intermediate_size,
                        text.moe_latent_size,
                        text.n_routed_experts,
                    )
                    w1_w, w1_s, w2_w, w2_s = _load_mxfp4_switch_full(
                        reader,
                        f"mtp_layers.{mtp_idx}",
                        text.n_routed_experts,
                        text.moe_latent_size,
                        text.moe_intermediate_size,
                    )
                    w1.weight, w1.scales = w1_w, w1_s
                    w2.weight, w2.scales = w2_w, w2_s
                    sw.w1, sw.w2 = w1, w2
                    mx.eval(w1.weight, w1.scales, w2.weight, w2.scales)
                    if _maybe_repack_switch_mlp_w2_col(sw):
                        del w1_w, w1_s, w2_w, w2_s
                        mx.clear_cache()
                    stem = f"language_model.mtp.layers.{mtp_idx}.mlp.switch_mlp"
                    loaded_names.update(
                        (
                            f"{stem}.w1.weight",
                            f"{stem}.w1.scales",
                            f"{stem}.w2.weight",
                            f"{stem}.w2.scales",
                        )
                    )

        expected = {k for k, _ in tree_flatten(model.parameters())} - offloaded_param_keys
        missing = expected - loaded_names
        extra = loaded_names - expected
        if missing or extra:
            raise ValueError(
                f"Incomplete Mistral Large 5 raw load: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}"
            )

        mx.clear_cache()
        model.eval()
        model.language_model.configure_mtp(
            mtp_requested and has_mtp_weights,
            get_mtp_depth(),
            depth_fixed=is_mtp_depth_fixed(),
        )
        _apply_m1max_c3_optimizations(model, config)
        _maybe_install_swift_lora(model)
        processor = load_processor(model_path, trust_remote_code=trust_remote_code)
        logger.info(
            "Loaded raw Mistral Large 5 release (vision=%s, mtp=%s, offload=%s, paged_embed=%s, trunk_q8=%s, active=%.2f GiB)",
            load_vision,
            mtp_requested and has_mtp_weights,
            moe_expert_offload_resident_fraction if use_offload else "off",
            paged_embed is not None,
            trunk_q8_active,
            mx.get_active_memory() / (1024**3),
        )
        return model, processor
    except BaseException:
        if plan is not None:
            plan.close()
        if paged_embed is not None:
            paged_embed.close()
        raise
    finally:
        reader.close()


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    load_vision: bool = True,
    moe_expert_offload_resident_fraction: float | None = None,
    **kwargs: Any,
) -> tuple[Model, Any]:
    """Load a Mistral Large 5 MLX or raw release checkpoint and its processor."""
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    if config_path.exists():
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        raw_config = ml5_oq.release_config(model_path)
        if raw_config is None:
            raise FileNotFoundError(f"Missing config.json (or Mistral params.json) in {model_path}")
    config = ModelConfig.from_dict(raw_config)

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    weight_map, is_raw = _find_index_and_format(model_path)
    if is_raw:
        return _load_raw_mistral_release(
            model_path,
            config,
            weight_map,
            trust_remote_code=trust_remote_code,
            load_mtp=load_mtp,
            load_vision=load_vision,
            moe_expert_offload_resident_fraction=moe_expert_offload_resident_fraction,
        )

    if not load_vision:
        config.vision_config = None

    model = Model(config)
    mtp_requested = bool(load_mtp or is_mtp_active())
    use_offload = (
        moe_expert_offload_resident_fraction is not None
        and float(moe_expert_offload_resident_fraction) < 1.0
    )
    plan: ContiguousExpertOffloadPlan | None = None
    excluded: set[str] = set()
    if use_offload:
        assert moe_expert_offload_resident_fraction is not None
        plan, _ = _bind_offload(
            model,
            model_path,
            config,
            float(moe_expert_offload_resident_fraction),
            weight_map=weight_map,
            is_raw=False,
            mtp_resident=mtp_requested,
        )
        excluded = set(plan.excluded_keys)

    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    try:
        for shard in shards:
            values = mx.load(str(shard)) if lazy else _load_shard(shard, skipped)
            for key, value in values.items():
                if key in excluded:
                    continue
                if key.startswith("language_model.mtp."):
                    if mtp_requested:
                        has_mtp_weights = True
                        weights[key] = value
                    continue
                if not load_vision and key.startswith(_VISION_WEIGHT_PREFIXES):
                    continue
                weights[key] = value

        if mtp_requested and has_mtp_weights:
            model.language_model.attach_mtp()

        weights = model.sanitize(weights)
        _quantize_model_for_weights(model, weights, config)
        model.load_weights(list(weights.items()), strict=not use_offload)
        if not lazy:
            mx.eval(model.parameters())
        if (
            _is_trunk_q8_enabled()
            and mx.default_device() == mx.gpu
            and config.text_config.hidden_size >= 256
        ):
            q8_rep_mlx = quantize_trunk_q8_affine(
                model.language_model,
                quantize_lm_head=_is_lm_head_q8_enabled(),
                include_mtp=False,
                use_skinny_q8_linear=False,
                q4_groups=_get_trunk_q4_groups(),
                stream_eval=True,
            )
            if q8_rep_mlx["quantized_count"] > 0 and not is_nax_available():
                prefill_q8_rep = _install_c10_g13_prefill_linears(
                    model.language_model
                )
                model.language_model._omlx_prefill_scratch_bytes = int(
                    prefill_q8_rep["max_scratch_mib"] * 1024 * 1024
                )
        model.eval()
        model.language_model.configure_mtp(
            mtp_requested and has_mtp_weights,
            get_mtp_depth(),
            depth_fixed=is_mtp_depth_fixed(),
        )
        if _is_sparse_w2_enabled() and not is_nax_available() and mx.default_device() == mx.gpu:
            for _layer in model.language_model.model.layers:
                _sw = getattr(getattr(_layer, "mlp", None), "switch_mlp", None)
                if _sw is not None:
                    _maybe_repack_switch_mlp_w2_col(_sw)
            for _mtp_layer in getattr(getattr(model.language_model, "mtp", None), "layers", ()):
                _sw = getattr(getattr(_mtp_layer, "mlp", None), "switch_mlp", None)
                if _sw is not None:
                    _maybe_repack_switch_mlp_w2_col(_sw)
        _apply_m1max_c3_optimizations(model, config)
        _maybe_install_swift_lora(model)

        processor = load_processor(model_path, trust_remote_code=trust_remote_code)
        return model, processor
    except BaseException:
        if plan is not None:
            plan.close()
        raise
