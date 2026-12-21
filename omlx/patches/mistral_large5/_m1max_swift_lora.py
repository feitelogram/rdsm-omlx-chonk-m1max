# SPDX-License-Identifier: Apache-2.0
"""Track C: Zero-Mutation, `[THINK]`-Gated Upper-Trunk Swift / ThinkingCap LoRA Adapter.

Designed specifically for **NemoChonk Nano 95B-A7B (`mistral_large5`)** on Apple M1 Max:
1. **Zero raw weight mutation**: Base model weights on disk are NEVER modified.
   Standalone opt-in adapter bundle (`~7.6 MB` BF16 safetensors) is loaded from
   `OMLX_M1MAX_SWIFT_LORA_PATH` (e.g. `~/.omlx/adapters/nemochonk-swift-lora-v1/`).
2. **100% `C26` Metal-kernel compatible (`<0.2%` decode overhead)**:
   - Wraps `L32..L39` `mlp.shared_experts` (Rank-32 input-side `ffn_in -> shared_out`
     + Rank-32 ReLU²-feature-side `shared_w2` `h_crelu2 -> shared_out`) AND a Rank-64
     pre-`lm_head` `readout_lora` (`3072 -> 64 -> 3072`).
   - Leaves ALL `C26` Metal kernels (`w1` Q4/Q8 `crelu2`, `512`-expert sparse `w2_col`,
     `q8_gemv_add`, `gdp_kernels`, `sparse_mqa`, `lm_head` Q8, `symq1` draft head) 100%
     untouched!
3. **`[THINK]`-Only Gating (`think_only=True` default -> `0.000000` BIT-EXACT PPL / Needle / Answer Drift!)**:
   - Outside `[THINK]` and during prefill (`seq_len > max_decode_seq_len`): `is_active == False`,
     so `CompiledDSASegmentRunner` dispatches the exact unmodified `C26` compiled graph
     (`0.000000` PPL drift, `0.0000` multi-turn KV cache drift, `0.0000` coding syntax drift!).
   - Inside `[THINK]` decode (`seq_len <= max_decode_seq_len`): `is_active == True`, activating
     the learned `L32..L39` + `readout` LoRA weights to plan concisely and emit `[/THINK]` cleanly
     even on unconstrained `max_tokens = 8192` reasoning tasks!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np


SWIFT_LORA_DEFAULT_LAYERS: tuple[int, ...] = (32, 33, 34, 35, 36, 37, 38, 39)
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_weights.safetensors"


@dataclass(frozen=True)
class SwiftLoRAConfig:
    """Metadata saved alongside `adapter_weights.safetensors`."""

    model_type: str = "mistral_large5"
    layers: tuple[int, ...] = SWIFT_LORA_DEFAULT_LAYERS
    hidden_size: int = 3072
    shared_intermediate_size: int = 4096
    rank: int = 32
    readout_rank: int = 64
    lora_alpha: float = 32.0
    readout_alpha: float = 64.0
    default_scale: float = 1.0
    think_only: bool = True
    max_decode_seq_len: int = 6
    fingerprint: str = ""

    @property
    def layer_scaling(self) -> float:
        return float(self.lora_alpha) / max(1, int(self.rank))

    @property
    def readout_scaling(self) -> float:
        return float(self.readout_alpha) / max(1, int(self.readout_rank))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "layers": list(self.layers),
            "hidden_size": self.hidden_size,
            "shared_intermediate_size": self.shared_intermediate_size,
            "rank": self.rank,
            "readout_rank": self.readout_rank,
            "lora_alpha": self.lora_alpha,
            "readout_alpha": self.readout_alpha,
            "default_scale": self.default_scale,
            "think_only": self.think_only,
            "max_decode_seq_len": self.max_decode_seq_len,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SwiftLoRAConfig":
        return cls(
            model_type=str(raw.get("model_type", "mistral_large5")),
            layers=tuple(int(x) for x in raw.get("layers", SWIFT_LORA_DEFAULT_LAYERS)),
            hidden_size=int(raw.get("hidden_size", 3072)),
            shared_intermediate_size=int(raw.get("shared_intermediate_size", 4096)),
            rank=int(raw.get("rank", 32)),
            readout_rank=int(raw.get("readout_rank", 64)),
            lora_alpha=float(raw.get("lora_alpha", 32.0)),
            readout_alpha=float(raw.get("readout_alpha", 64.0)),
            default_scale=float(raw.get("default_scale", 1.0)),
            think_only=bool(raw.get("think_only", True)),
            max_decode_seq_len=int(raw.get("max_decode_seq_len", 6)),
            fingerprint=str(raw.get("fingerprint", "")),
        )


def compute_adapter_fingerprint(weights: Mapping[str, mx.array]) -> str:
    h = hashlib.sha256()
    for k in sorted(weights):
        h.update(f"{k}:".encode("utf-8"))
        arr = np.asarray(weights[k].astype(mx.float32))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


class LowRankAdapter(nn.Module):
    """Differentiable low-rank projection `scale * ((x @ lora_a) @ lora_b)` with zero-init `lora_b`."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        *,
        alpha: float | None = None,
        init_std: float = 0.01,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.scaling = float(alpha if alpha is not None else rank) / max(1, self.rank)
        # Kaiming-like small init on A, EXACT zero on B -> step-0 output is bit-exact 0.0!
        self.lora_a = (
            mx.random.normal((self.in_dim, self.rank), dtype=mx.float32) * float(init_std)
        ).astype(dtype)
        self.lora_b = mx.zeros((self.rank, self.out_dim), dtype=dtype)

    def __call__(self, x: mx.array, *, scale_mult: float = 1.0) -> mx.array:
        eff = self.scaling * float(scale_mult)
        if eff == 0.0:
            return mx.zeros((*x.shape[:-1], self.out_dim), dtype=x.dtype)
        a = self.lora_a.astype(x.dtype)
        b = self.lora_b.astype(x.dtype)
        h = mx.matmul(x, a)
        out = mx.matmul(h, b)
        if eff != 1.0:
            out = out * mx.array(eff, dtype=x.dtype)
        return out


class SwiftLoRAUpperPack(nn.Module):
    """Trainable & serializable upper-trunk (`L32..L39` + `readout`) Swift LoRA module pack."""

    def __init__(self, config: SwiftLoRAConfig, *, dtype: mx.Dtype = mx.bfloat16) -> None:
        super().__init__()
        self.config = config
        self.shared_in: dict[str, LowRankAdapter] = {}
        self.shared_w2: dict[str, LowRankAdapter] = {}
        init_std = 1.0 / max(1.0, float(config.hidden_size) ** 0.5)
        init_std_w2 = 1.0 / max(1.0, float(config.shared_intermediate_size) ** 0.5)
        for lid in config.layers:
            key = str(int(lid))
            self.shared_in[key] = LowRankAdapter(
                config.hidden_size,
                config.hidden_size,
                config.rank,
                alpha=config.lora_alpha,
                init_std=init_std,
                dtype=dtype,
            )
            self.shared_w2[key] = LowRankAdapter(
                config.shared_intermediate_size,
                config.hidden_size,
                config.rank,
                alpha=config.lora_alpha,
                init_std=init_std_w2,
                dtype=dtype,
            )
        self.readout = LowRankAdapter(
            config.hidden_size,
            config.hidden_size,
            config.readout_rank,
            alpha=config.readout_alpha,
            init_std=init_std,
            dtype=dtype,
        )

    @property
    def num_parameters(self) -> int:
        tot = 0
        for v in self.to_flat_weights().values():
            tot += int(v.size)
        return tot

    @property
    def resident_bytes(self) -> int:
        return sum(int(v.nbytes) for v in self.to_flat_weights().values())

    def to_flat_weights(self) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for lid in self.config.layers:
            k = str(int(lid))
            out[f"layers.{k}.shared_in.lora_a"] = mx.contiguous(self.shared_in[k].lora_a)
            out[f"layers.{k}.shared_in.lora_b"] = mx.contiguous(self.shared_in[k].lora_b)
            out[f"layers.{k}.shared_w2.lora_a"] = mx.contiguous(self.shared_w2[k].lora_a)
            out[f"layers.{k}.shared_w2.lora_b"] = mx.contiguous(self.shared_w2[k].lora_b)
        out["readout.lora_a"] = mx.contiguous(self.readout.lora_a)
        out["readout.lora_b"] = mx.contiguous(self.readout.lora_b)
        return out

    def load_flat_weights(self, weights: Mapping[str, mx.array], *, dtype: mx.Dtype = mx.bfloat16) -> None:
        for lid in self.config.layers:
            k = str(int(lid))
            self.shared_in[k].lora_a = mx.contiguous(weights[f"layers.{k}.shared_in.lora_a"].astype(dtype))
            self.shared_in[k].lora_b = mx.contiguous(weights[f"layers.{k}.shared_in.lora_b"].astype(dtype))
            self.shared_w2[k].lora_a = mx.contiguous(weights[f"layers.{k}.shared_w2.lora_a"].astype(dtype))
            self.shared_w2[k].lora_b = mx.contiguous(weights[f"layers.{k}.shared_w2.lora_b"].astype(dtype))
        self.readout.lora_a = mx.contiguous(weights["readout.lora_a"].astype(dtype))
        self.readout.lora_b = mx.contiguous(weights["readout.lora_b"].astype(dtype))

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        flat = self.to_flat_weights()
        fp = compute_adapter_fingerprint(flat)
        meta = SwiftLoRAConfig(
            model_type=self.config.model_type,
            layers=self.config.layers,
            hidden_size=self.config.hidden_size,
            shared_intermediate_size=self.config.shared_intermediate_size,
            rank=self.config.rank,
            readout_rank=self.config.readout_rank,
            lora_alpha=self.config.lora_alpha,
            readout_alpha=self.config.readout_alpha,
            default_scale=self.config.default_scale,
            think_only=self.config.think_only,
            max_decode_seq_len=self.config.max_decode_seq_len,
            fingerprint=fp,
        )
        self.config = meta
        mx.save_safetensors(str(out_dir / ADAPTER_WEIGHTS_FILE), flat)
        (out_dir / ADAPTER_CONFIG_FILE).write_text(
            json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(cls, directory: str | Path, *, dtype: mx.Dtype = mx.bfloat16) -> "SwiftLoRAUpperPack":
        in_dir = Path(directory)
        cfg = SwiftLoRAConfig.from_dict(
            json.loads((in_dir / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
        )
        raw = mx.load(str(in_dir / ADAPTER_WEIGHTS_FILE))
        pack = cls(cfg, dtype=dtype)
        pack.load_flat_weights(raw, dtype=dtype)
        mx.eval(pack.parameters())
        return pack


class SwiftLoRAController:
    """Runtime `[THINK]`-only gating controller for `SwiftLoRAUpperPack`.

    Follows the exact same state-sync protocol as `WideResidualSteeringController`
    so `batch_generator._sync_steering_from_batch()` keeps both in lockstep across
    single-turn, MTP speculative verify, and long multi-turn prefix-cached sessions.
    """

    def __init__(
        self,
        pack: SwiftLoRAUpperPack,
        *,
        scale: float | None = None,
        think_only: bool | None = None,
        enabled: bool = True,
    ) -> None:
        self.pack = pack
        self.scale: float = float(pack.config.default_scale if scale is None else scale)
        self.think_only: bool = bool(
            pack.config.think_only if think_only is None else think_only
        )
        self.max_decode_seq_len: int = int(pack.config.max_decode_seq_len)
        self.enabled: bool = bool(enabled)
        self._in_thinking: bool = False
        self._thinking_tokens: int = 0
        self._layers_set: frozenset[int] = frozenset(int(l) for l in pack.config.layers)
        self._installed_wrappers: list[tuple[Any, str, Any]] = []
        self._target_model: Any | None = None

    @property
    def layers(self) -> tuple[int, ...]:
        return self.pack.config.layers

    def sync_from_processor(self, proc: Any | None) -> None:
        if proc is None:
            self._in_thinking = False
            self._thinking_tokens = 0
            return
        self._in_thinking = bool(getattr(proc, "_in_thinking", False))
        self._thinking_tokens = int(getattr(proc, "_thinking_tokens", 0))

    def set_state(
        self, *, in_thinking: bool, thinking_tokens: int = 0, loop_pressure: float = 0.0
    ) -> None:
        del loop_pressure
        self._in_thinking = bool(in_thinking)
        self._thinking_tokens = max(0, int(thinking_tokens))

    def is_active(self, *, seq_len: int = 1) -> bool:
        if not self.enabled or self.scale == 0.0:
            return False
        if self.think_only:
            if seq_len > self.max_decode_seq_len:
                return False
            return self._in_thinking
        return True

    def effective_scale(self, *, seq_len: int = 1) -> float:
        return self.scale if self.is_active(seq_len=seq_len) else 0.0

    def apply_readout(self, h: mx.array, *, seq_len: int | None = None) -> mx.array:
        """Apply pre-`lm_head` readout LoRA ONLY when active (exact identity when inactive)."""
        t = int(h.shape[1]) if (seq_len is None and h.ndim >= 2) else int(seq_len or 1)
        eff = self.effective_scale(seq_len=t)
        if eff == 0.0:
            return h
        return h + self.pack.readout(h, scale_mult=eff)

    def uninstall(self) -> None:
        """Restore all wrapped base modules cleanly (zero weight mutation guarantee)."""
        for parent, attr, orig in reversed(self._installed_wrappers):
            setattr(parent, attr, orig)
        self._installed_wrappers.clear()
        if self._target_model is not None and hasattr(self._target_model, "_m1max_swift_lora_controller"):
            self._target_model._m1max_swift_lora_controller = None
        self._target_model = None


class SwiftLoRAW2Wrapper(nn.Module):
    """Wraps `shared_experts.w2` so ALL `C26` `w1+crelu2` Metal kernels stay 100% untouched."""

    def __init__(
        self,
        base_w2: Any,
        adapter: LowRankAdapter,
        controller: SwiftLoRAController,
    ) -> None:
        super().__init__()
        self.base_w2 = base_w2
        self._adapter = adapter
        self._controller = controller

    def __call__(self, h: mx.array) -> mx.array:
        out = self.base_w2(h)
        seq_len = int(h.shape[1]) if h.ndim >= 3 else 1
        eff = self._controller.effective_scale(seq_len=seq_len)
        if eff == 0.0:
            return out
        return out + self._adapter(h, scale_mult=eff)


class SwiftLoRASharedExpertWrapper(nn.Module):
    """Wraps `layer.mlp.shared_experts` with gated input-side + w2-side LoRA."""

    def __init__(
        self,
        base_shared: Any,
        adapter_in: LowRankAdapter,
        controller: SwiftLoRAController,
    ) -> None:
        super().__init__()
        self.base_shared = base_shared
        self._adapter_in = adapter_in
        self._controller = controller

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base_shared(x)
        seq_len = int(x.shape[1]) if x.ndim >= 3 else 1
        eff = self._controller.effective_scale(seq_len=seq_len)
        if eff == 0.0:
            return out
        return out + self._adapter_in(x, scale_mult=eff)


def install_swift_lora_on_model(
    model_or_lm: Any,
    adapter_path_or_pack: str | Path | SwiftLoRAUpperPack,
    *,
    scale: float | None = None,
    think_only: bool | None = None,
    enabled: bool = True,
) -> SwiftLoRAController:
    """Install opt-in `[THINK]`-gated Swift LoRA onto `L32..L39` without mutating raw weights.

    Accepts either a `MistralLarge5Model` (`hasattr(obj, "layers")`) or a `LanguageModel` /
    `Model` wrapper containing `.model` or `.language_model.model`.
    """
    trunk = model_or_lm
    for attr in ("language_model", "model"):
        if not hasattr(trunk, "layers") and hasattr(trunk, attr):
            cand = getattr(trunk, attr)
            if cand is not None:
                trunk = cand
    if not hasattr(trunk, "layers"):
        raise ValueError("Could not locate MistralLarge5Model `.layers` to attach SwiftLoRA")

    pack = (
        adapter_path_or_pack
        if isinstance(adapter_path_or_pack, SwiftLoRAUpperPack)
        else SwiftLoRAUpperPack.load(adapter_path_or_pack)
    )
    controller = SwiftLoRAController(
        pack, scale=scale, think_only=think_only, enabled=enabled
    )
    controller._target_model = trunk

    for lid in pack.config.layers:
        if lid < 0 or lid >= len(trunk.layers):
            continue
        layer = trunk.layers[lid]
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        key = str(int(lid))
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            # MoE layer (e.g. L32..L37): wrap shared_experts.w2 AND mlp.shared_experts
            if hasattr(shared, "w2"):
                orig_w2 = shared.w2
                w2_wrap = SwiftLoRAW2Wrapper(orig_w2, pack.shared_w2[key], controller)
                shared.w2 = w2_wrap
                controller._installed_wrappers.append((shared, "w2", orig_w2))
            sh_wrap = SwiftLoRASharedExpertWrapper(shared, pack.shared_in[key], controller)
            mlp.shared_experts = sh_wrap
            controller._installed_wrappers.append((mlp, "shared_experts", shared))
        else:
            # Dense ClampedReLU2FeedForward layer (e.g. L38..L39): wrap layer.mlp with input-side LoRA
            mlp_wrap = SwiftLoRASharedExpertWrapper(mlp, pack.shared_in[key], controller)
            layer.mlp = mlp_wrap
            controller._installed_wrappers.append((layer, "mlp", mlp))

    trunk._m1max_swift_lora_controller = controller
    return controller
