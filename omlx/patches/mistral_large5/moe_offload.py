# SPDX-License-Identifier: Apache-2.0
"""Bounded MXFP4 MoE expert residency for Mistral Large 5 (NemoChonk).

Keeps resident_fraction of each MoE layer's 512 routed experts resident in
contiguous QuantizedSwitchLinear GPU slot tensors and streams misses on
demand from the checkpoint's own safetensors shards using zero-copy positional
os.preadv straight into unified-memory slot views.

Supports raw Mistral release checkpoints (layers.<sublayer>.experts.<e>.w{1,2}.{weight,weight_scale}
where all four tensors of an expert are contiguous on disk and read in a single
os.preadv syscall) as well as converted MLX checkpoints
(language_model.model.layers.<block>.mlp.switch_mlp.w{1,2}.{weight,scales}).

Routing and arithmetic are 100% identical to the full-residency MXFP4 model.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import math
import os
import struct
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from .config import ModelConfig, blocks_of_sublayers
from .moe import SwitchClampedReLU2MLP

logger = logging.getLogger(__name__)

# Decayed-LFU half-life in layer routing updates (matches deepseek_v41/moe_offload.py).
EVICTION_HALF_LIFE = 64
EXPERT_IO_WORKERS = 16
INFLIGHT_BYTES = 256 * 1024 * 1024

_EXPERT_IO_POOL = ThreadPoolExecutor(
    max_workers=EXPERT_IO_WORKERS, thread_name_prefix="ml5-expert-io"
)

# Contiguous or 4-slab disk descriptor for a single (layer, expert).
# When contiguous is True, base_offset points to [w1.weight, w1.scales, w2.weight, w2.scales]
# back-to-back in the same shard fd, so a single os.preadv fills all 4 slot views.
ExpertDiskLoc = namedtuple(
    "ExpertDiskLoc",
    "contiguous fd base_offset lengths slabs total_bytes",
)
SlabLoc = namedtuple("SlabLoc", "fd offset nbytes")


def _use_nocache() -> bool:
    if sys.platform != "darwin":
        return False
    val = os.environ.get("OMLX_MISTRAL5_OFFLOAD_NOCACHE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _data_ptr(array: mx.array) -> int:
    """Raw memory address of an evaluated MLX array's unified buffer."""
    return int(np.frombuffer(memoryview(array), dtype=np.uint8).ctypes.data)


def _header_with_offset(shard_path: Path) -> tuple[dict[str, Any], int]:
    with open(shard_path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"Truncated safetensors header: {shard_path}")
        length = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(length))
    return header, 8 + length


def _find_index_and_format(model_path: Path) -> tuple[dict[str, str], bool]:
    """Return (weight_map, is_raw_mistral_release)."""
    for fname in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_path = model_path / fname
        if idx_path.is_file():
            weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            is_raw = any(
                k.startswith("layers.") and ".experts." in k for k in weight_map
            )
            return weight_map, is_raw
    # Fallback: scan shard headers directly (e.g. single-shard unit test checkpoints)
    weight_map: dict[str, str] = {}
    for shard in sorted(model_path.glob("*.safetensors")):
        hdr, _ = _header_with_offset(shard)
        for k in hdr:
            if k != "__metadata__":
                weight_map[k] = shard.name
    is_raw = any(k.startswith("layers.") and ".experts." in k for k in weight_map)
    return weight_map, is_raw


def make_mxfp4_switch_linear(
    input_dims: int,
    output_dims: int,
    num_experts: int,
    group_size: int = 32,
) -> QuantizedSwitchLinear:
    """Construct a zero-initialized MXFP4 QuantizedSwitchLinear without float32 transients."""
    lin = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(lin)
    lin.group_size = group_size
    lin.bits = 4
    lin.mode = "mxfp4"
    lin.weight = mx.zeros((num_experts, output_dims, input_dims // 8), dtype=mx.uint32)
    lin.scales = mx.zeros(
        (num_experts, output_dims, input_dims // group_size), dtype=mx.uint8
    )
    lin.biases = None
    lin.global_scale = None
    lin.freeze()
    return lin


def _preadv_exact(fd: int, views: list[memoryview], offset: int) -> int:
    """Scatter-read exact byte count starting at offset into views via os.preadv."""
    total = sum(v.nbytes for v in views)
    done = 0
    cur_views = views
    while done < total:
        n = os.preadv(fd, cur_views, offset + done)
        if n <= 0:
            raise OSError(f"Truncated preadv at offset {offset + done} (got {n})")
        done += n
        if done < total:
            rem = done
            trimmed: list[memoryview] = []
            for v in views:
                if rem >= v.nbytes:
                    rem -= v.nbytes
                elif rem > 0:
                    trimmed.append(v[rem:])
                    rem = 0
                else:
                    trimmed.append(v)
            cur_views = trimmed
    return done


def _pread_exact_into(fd: int, view: memoryview, offset: int) -> int:
    total = view.nbytes
    done = 0
    while done < total:
        n = os.preadv(fd, [view[done:]], offset + done)
        if n <= 0:
            raise OSError(f"Truncated pread at offset {offset + done} (got {n})")
        done += n
    return done


class MistralLarge5ExpertOffloadPlan:
    """Disk index and descriptor pool for Mistral Large 5 MXFP4 routed experts."""

    def __init__(
        self,
        model_path: str | Path,
        config: ModelConfig,
        fraction: float,
        *,
        weight_map: dict[str, str] | None = None,
        is_raw: bool | None = None,
        mtp_resident: bool = True,
    ) -> None:
        if not 0 < fraction <= 1.0:
            raise ValueError("MoE resident fraction must be in (0, 1]")
        self.path = Path(model_path)
        self.config = config
        self.text = config.text_config
        self.count = int(self.text.n_routed_experts)
        self.floor = int(self.text.num_experts_per_tok)
        self.capacity = min(self.count, max(self.floor, round(self.count * fraction)))
        self.mtp_resident = bool(mtp_resident)
        self.latent_size = int(self.text.moe_latent_size)
        self.inter_size = int(self.text.moe_intermediate_size)
        self.group_size = 32

        if weight_map is None or is_raw is None:
            weight_map, is_raw = _find_index_and_format(self.path)
        self.weight_map = weight_map
        self.is_raw = is_raw

        self._lock = Lock()
        self._closed = False
        self._fds: dict[str, int] = {}
        self._headers: dict[str, dict[str, Any]] = {}
        self._data_start: dict[str, int] = {}

        # block_idx -> list[ExpertDiskLoc] of length self.count
        self.layer_locs: dict[int, list[ExpertDiskLoc]] = {}
        self.layer_bytes: dict[int, int] = {}
        self.excluded_keys: set[str] = set()
        self.full_bytes = 0
        self.mtp_expert_bytes = 0
        self.mtp_other_bytes = 0

        self._build_plan()
        self.expert_bytes = (
            self.full_bytes // (self.count * len(self.layer_locs))
            if self.layer_locs
            else 0
        )

    def _header(self, filename: str) -> tuple[dict[str, Any], int]:
        if filename not in self._headers:
            hdr, start = _header_with_offset(self.path / filename)
            self._headers[filename] = hdr
            self._data_start[filename] = start
        return self._headers[filename], self._data_start[filename]

    def _fd(self, filename: str) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("Mistral Large 5 MoE expert offload store is closed")
            fd = self._fds.get(filename)
            if fd is None:
                fd = os.open(self.path / filename, os.O_RDONLY)
                if _use_nocache() and hasattr(fcntl, "F_NOCACHE"):
                    with contextlib.suppress(OSError):
                        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                self._fds[filename] = fd
            return fd

    def _build_plan(self) -> None:
        specs = self.text.layer_specs()
        moe_blocks = [s.layer_idx for s in specs if s.is_moe]

        expected_w1_w = self.inter_size * (self.latent_size // 2)
        expected_w1_s = self.inter_size * (self.latent_size // self.group_size)
        expected_w2_w = self.latent_size * (self.inter_size // 2)
        expected_w2_s = self.latent_size * (self.inter_size // self.group_size)
        expected_lens = (expected_w1_w, expected_w1_s, expected_w2_w, expected_w2_s)

        # Track MTP bytes for accurate memory admission sizing.
        for key, fname in self.weight_map.items():
            if key.startswith(("mtp_layers.", "mtp_", "language_model.mtp.")):
                hdr, _ = self._header(fname)
                o0, o1 = hdr[key]["data_offsets"]
                sz = o1 - o0
                if ".experts." in key or ".switch_mlp." in key:
                    self.mtp_expert_bytes += sz
                else:
                    self.mtp_other_bytes += sz

        if self.is_raw:
            sublayer_to_block = blocks_of_sublayers(self.text.hybrid_layer_pattern)
            block_to_moe_sublayer: dict[int, int] = {}
            for key in self.weight_map:
                if key.startswith("layers.") and key.endswith(".experts.0.w1.weight"):
                    sub_idx = int(key.split(".")[1])
                    block_to_moe_sublayer[sublayer_to_block[sub_idx]] = sub_idx

            for block_idx in moe_blocks:
                sub_idx = block_to_moe_sublayer[block_idx]
                locs: list[ExpertDiskLoc] = []
                lbytes = 0
                for e in range(self.count):
                    keys = (
                        f"layers.{sub_idx}.experts.{e}.w1.weight",
                        f"layers.{sub_idx}.experts.{e}.w1.weight_scale",
                        f"layers.{sub_idx}.experts.{e}.w2.weight",
                        f"layers.{sub_idx}.experts.{e}.w2.weight_scale",
                    )
                    slabs: list[SlabLoc] = []
                    fnames: list[str] = []
                    for key, exp_len in zip(keys, expected_lens):
                        fname = self.weight_map[key]
                        hdr, data_start = self._header(fname)
                        meta = hdr[key]
                        o0, o1 = meta["data_offsets"]
                        nbytes = o1 - o0
                        if nbytes != exp_len:
                            raise ValueError(
                                f"Unexpected expert byte size for {key}: {nbytes} != {exp_len}"
                            )
                        self.excluded_keys.add(key)
                        slabs.append(SlabLoc(self._fd(fname), data_start + o0, nbytes))
                        fnames.append(fname)
                    is_contig = (
                        len(set(fnames)) == 1
                        and slabs[0].offset + slabs[0].nbytes == slabs[1].offset
                        and slabs[1].offset + slabs[1].nbytes == slabs[2].offset
                        and slabs[2].offset + slabs[2].nbytes == slabs[3].offset
                    )
                    total = sum(expected_lens)
                    locs.append(
                        ExpertDiskLoc(
                            contiguous=is_contig,
                            fd=slabs[0].fd if is_contig else -1,
                            base_offset=slabs[0].offset if is_contig else -1,
                            lengths=expected_lens,
                            slabs=tuple(slabs),
                            total_bytes=total,
                        )
                    )
                    lbytes += total
                self.layer_locs[block_idx] = locs
                self.layer_bytes[block_idx] = lbytes
                self.full_bytes += lbytes
        else:
            # Converted MLX checkpoint: stacked [E, out, in] tensors per layer.
            for block_idx in moe_blocks:
                stem = f"language_model.model.layers.{block_idx}.mlp.switch_mlp"
                keys = (
                    f"{stem}.w1.weight",
                    f"{stem}.w1.scales",
                    f"{stem}.w2.weight",
                    f"{stem}.w2.scales",
                )
                base_info = []
                for key, exp_len in zip(keys, expected_lens):
                    fname = self.weight_map[key]
                    hdr, data_start = self._header(fname)
                    meta = hdr[key]
                    o0, o1 = meta["data_offsets"]
                    if (o1 - o0) != exp_len * self.count:
                        raise ValueError(
                            f"Unexpected stacked expert bytes for {key}: {o1 - o0} != {exp_len * self.count}"
                        )
                    self.excluded_keys.add(key)
                    base_info.append((self._fd(fname), data_start + o0, exp_len))

                locs = []
                lbytes = 0
                for e in range(self.count):
                    slabs = tuple(
                        SlabLoc(fd, off + e * exp_len, exp_len)
                        for fd, off, exp_len in base_info
                    )
                    total = sum(expected_lens)
                    locs.append(
                        ExpertDiskLoc(
                            contiguous=False,
                            fd=-1,
                            base_offset=-1,
                            lengths=expected_lens,
                            slabs=slabs,
                            total_bytes=total,
                        )
                    )
                    lbytes += total
                self.layer_locs[block_idx] = locs
                self.layer_bytes[block_idx] = lbytes
                self.full_bytes += lbytes

    def read_expert_into(
        self, block_idx: int, expert: int, slot_views: tuple[memoryview, ...]
    ) -> int:
        loc = self.layer_locs[block_idx][expert]
        if loc.contiguous:
            return _preadv_exact(loc.fd, list(slot_views), loc.base_offset)
        total = 0
        for slab, mv in zip(loc.slabs, slot_views):
            total += _pread_exact_into(slab.fd, mv, slab.offset)
        return total

    def read_expert_buffers(
        self, block_idx: int, expert: int
    ) -> tuple[bytearray, bytearray, bytearray, bytearray]:
        loc = self.layer_locs[block_idx][expert]
        bufs = tuple(bytearray(n) for n in loc.lengths)
        mvs = [memoryview(b) for b in bufs]
        if loc.contiguous:
            _preadv_exact(loc.fd, mvs, loc.base_offset)
        else:
            for slab, mv in zip(loc.slabs, mvs):
                _pread_exact_into(slab.fd, mv, slab.offset)
        return bufs  # type: ignore[return-value]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            fds, self._fds = self._fds, {}
        for fd in fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)


class MistralLarge5ExpertSlots:
    """Per-layer resident MXFP4 slot bank with zero-copy preadv fill and decayed-LFU eviction."""

    def __init__(
        self,
        switch_mlp: SwitchClampedReLU2MLP,
        plan: MistralLarge5ExpertOffloadPlan,
        block_idx: int,
    ) -> None:
        self.switch_mlp = switch_mlp
        self.plan = plan
        self.block_idx = block_idx
        self.capacity = plan.capacity
        self.slot_of: dict[int, int] = {}
        self.free: list[int] = list(range(self.capacity))
        self.hits = 0
        self.misses = 0
        self.fetched_bytes = 0
        self._ahead: dict[int, Any] = {}
        self._clock = 0
        self._uses: dict[int, tuple[float, int]] = {}

        # Replace SwitchLinear w1/w2 with bounded QuantizedSwitchLinear MXFP4 banks.
        w1 = make_mxfp4_switch_linear(
            plan.latent_size, plan.inter_size, self.capacity, plan.group_size
        )
        w2 = make_mxfp4_switch_linear(
            plan.inter_size, plan.latent_size, self.capacity, plan.group_size
        )
        switch_mlp.w1 = w1
        switch_mlp.w2 = w2
        mx.eval(w1.weight, w1.scales, w2.weight, w2.scales)
        switch_mlp.eval()

        self._views = self._build_slot_views()
        if self._views is None:
            raise RuntimeError(
                f"Failed to acquire zero-copy unified memory views for layer {block_idx}"
            )

    def _build_slot_views(
        self,
    ) -> tuple[tuple[mx.array, np.ndarray], ...] | None:
        w1 = self.switch_mlp.w1
        w2 = self.switch_mlp.w2
        owners = (w1.weight, w1.scales, w2.weight, w2.scales)
        expected_lens = self.plan.layer_locs[self.block_idx][0].lengths
        result = []
        try:
            for owner, exp_len in zip(owners, expected_lens):
                mx.eval(owner)
                arr = np.asarray(memoryview(owner))
                if arr.shape[0] != self.capacity or arr[0].nbytes != exp_len:
                    return None
                if _data_ptr(owner) != arr.ctypes.data:
                    return None
                result.append((owner, arr))
        except (TypeError, ValueError, BufferError):
            return None
        return tuple(result)

    def _views_current(self) -> bool:
        views = self._views
        if views is None:
            return False
        w1 = self.switch_mlp.w1
        w2 = self.switch_mlp.w2
        owners = (w1.weight, w1.scales, w2.weight, w2.scales)
        for cur, (saved_owner, np_arr) in zip(owners, views):
            if cur is not saved_owner or _data_ptr(cur) != np_arr.ctypes.data:
                self._views = None
                return False
        return True

    def _slot_memoryviews(self, slot: int) -> tuple[memoryview, ...]:
        assert self._views is not None
        return tuple(
            memoryview(np_arr[slot].reshape(-1).view(np.uint8))
            for _, np_arr in self._views
        )

    def _score(self, needed: list[int]) -> None:
        self._clock += 1
        now = self._clock
        decay = math.log(2.0) / EVICTION_HALF_LIFE
        for expert in needed:
            count, then = self._uses.get(expert, (0.0, now))
            self._uses[expert] = (count * math.exp(-decay * (now - then)) + 1.0, now)

    def _hotness(self, expert: int, decay: float) -> float:
        count, then = self._uses.get(expert, (1.0, 0))
        return math.log(count) + decay * then

    def _victim(self, protected: set[int]) -> int:
        decay = math.log(2.0) / EVICTION_HALF_LIFE
        best: int | None = None
        best_key = float("inf")
        for expert in self.slot_of:
            if expert in protected:
                continue
            key = self._hotness(expert, decay)
            if best is None or key < best_key:
                best = expert
                best_key = key
        if best is None:
            raise RuntimeError("No evictable expert slot available")
        return best

    @property
    def full_capacity(self) -> int:
        return self.plan.capacity

    @property
    def floor(self) -> int:
        return self.plan.floor

    @property
    def expert_bytes(self) -> int:
        return self.plan.layer_bytes[self.block_idx] // self.plan.count

    def release_slots(self, target: int) -> int:
        target = max(self.floor, min(self.capacity, int(target)))
        if target >= self.capacity:
            return 0
        freed = (self.capacity - target) * self.expert_bytes
        self._resize(target)
        return freed

    def restore_slots(self, target: int | None = None) -> int:
        want = self.full_capacity if target is None else min(self.full_capacity, int(target))
        if want <= self.capacity:
            return 0
        grown = (want - self.capacity) * self.expert_bytes
        self._resize(want)
        return grown

    def _resize(self, capacity: int) -> None:
        mx.synchronize()
        decay = math.log(2.0) / EVICTION_HALF_LIFE
        order = list(self.slot_of)
        compact = len(order) > capacity
        if compact:
            recent = {e: i for i, e in enumerate(order)}
            keep = sorted(order, key=lambda e: (-self._hotness(e, decay), -recent[e]))[
                :capacity
            ]
            keep.sort(key=recent.__getitem__)
        else:
            keep = order
        in_place = not compact and sorted(self.slot_of.values()) == list(range(len(order)))
        index = (
            None
            if in_place
            else mx.array([self.slot_of[e] for e in keep], dtype=mx.int32)
        )
        w1 = self.switch_mlp.w1
        w2 = self.switch_mlp.w2
        updates = []
        for lin in (w1, w2):
            for field in ("weight", "scales"):
                prev = getattr(lin, field)
                resized = mx.zeros((capacity, *prev.shape[1:]), dtype=prev.dtype)
                if keep:
                    resized[: len(keep)] = (
                        prev[: len(keep)] if in_place else mx.take(prev, index, axis=0)
                    )
                updates.append((lin, field, resized))
        mx.eval(*(arr for _, _, arr in updates))
        for lin, field, arr in updates:
            setattr(lin, field, arr)
        self.capacity = capacity
        if not in_place:
            self.slot_of = {e: slot for slot, e in enumerate(keep)}
        self.free = list(range(len(keep), capacity))
        self._views = self._build_slot_views()

    def read_ahead(self, ids: list[int]) -> int:
        window = max(1, INFLIGHT_BYTES // max(1, self.plan.expert_bytes))
        room = window - len(self._ahead)
        started = 0
        for expert in dict.fromkeys(ids):
            if started >= room:
                break
            if expert in self.slot_of or expert in self._ahead:
                continue
            self._ahead[expert] = _EXPERT_IO_POOL.submit(
                self.plan.read_expert_buffers, self.block_idx, expert
            )
            started += 1
        return started

    def release_read_ahead(self) -> int:
        ahead, self._ahead = self._ahead, {}
        for fut in ahead.values():
            if not fut.cancel():
                with contextlib.suppress(BaseException):
                    fut.exception()
        return len(ahead)

    def ensure_ids(self, ids: list[int]) -> list[int]:
        if self.plan._closed:
            raise RuntimeError("Mistral Large 5 MoE expert offload store is closed")
        needed = list(dict.fromkeys(ids))
        if len(needed) > self.capacity:
            raise ValueError(
                f"Expert working set ({len(needed)}) exceeds resident capacity ({self.capacity})"
            )
        self._score(needed)

        misses: list[int] = []
        for expert in needed:
            if expert in self.slot_of:
                self.hits += 1
                self.slot_of[expert] = self.slot_of.pop(expert)
            else:
                misses.append(expert)
        if not misses:
            return [self.slot_of[e] for e in ids]

        if not self._views_current():
            self._views = self._build_slot_views()
            if self._views is None:
                raise RuntimeError("Lost zero-copy slot views")

        protected = set(needed)
        placed: list[tuple[int, int]] = []
        evicted = False
        for expert in misses:
            if self.free:
                slot = self.free.pop()
            else:
                slot = self.slot_of.pop(self._victim(protected))
                evicted = True
            placed.append((expert, slot))

        # Only drain GPU when overwriting an evicted slot that prior GPU kernels
        # could still be reading. Brand-new slots from self.free were never
        # indexed by any queued kernel.
        if evicted:
            mx.synchronize()

        futures: list[tuple[int, int, Any, bool]] = []
        try:
            for expert, slot in placed:
                carried = self._ahead.pop(expert, None)
                mvs = self._slot_memoryviews(slot)
                if carried is not None:
                    futures.append((expert, slot, (carried, mvs), True))
                else:
                    fut = _EXPERT_IO_POOL.submit(
                        self.plan.read_expert_into, self.block_idx, expert, mvs
                    )
                    futures.append((expert, slot, fut, False))

            failure: BaseException | None = None
            installed: set[int] = set()
            for expert, slot, handle, is_carried in futures:
                try:
                    if is_carried:
                        carried_fut, mvs = handle
                        bufs = carried_fut.result()
                        nbytes = 0
                        for buf, mv in zip(bufs, mvs):
                            mv[:] = buf
                            nbytes += len(buf)
                    else:
                        nbytes = handle.result()
                except BaseException as exc:  # noqa: BLE001
                    failure = failure or exc
                    continue
                self.slot_of[expert] = slot
                self.misses += 1
                self.fetched_bytes += nbytes
                installed.add(expert)

            for expert, slot in placed:
                if expert not in installed:
                    self.free.append(slot)
            if failure is not None:
                raise failure
        finally:
            for _, _, handle, is_carried in futures:
                fut = handle[0] if is_carried else handle
                if not fut.done() and not fut.cancel():
                    with contextlib.suppress(BaseException):
                        fut.exception()

        return [self.slot_of[e] for e in ids]

    def route(self, indices: mx.array) -> mx.array:
        flat_ids = indices.reshape(-1).tolist()
        slots = self.ensure_ids(flat_ids)
        return mx.array(slots, dtype=mx.int32).reshape(indices.shape)


class OffloadSwitchClampedReLU2MLP(nn.Module):
    """Drop-in replacement for SwitchClampedReLU2MLP backed by bounded MXFP4 slots."""

    def __init__(
        self,
        switch_mlp: SwitchClampedReLU2MLP,
        plan: MistralLarge5ExpertOffloadPlan,
        block_idx: int,
    ) -> None:
        super().__init__()
        self.switch_mlp = switch_mlp
        self.slots = MistralLarge5ExpertSlots(switch_mlp, plan, block_idx)

    @property
    def w1(self):
        return self.switch_mlp.w1

    @property
    def w2(self):
        return self.switch_mlp.w2

    @property
    def clamp_scale(self) -> float:
        return self.switch_mlp.clamp_scale

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
    ) -> mx.array:
        if indices.size == 0:
            if weighted_sum:
                return mx.zeros((*x.shape[:-1], x.shape[-1]), dtype=x.dtype)
            return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

        # Fast path: decode (T=1, 10 routes), MTP verify (T=2..4, <=40 routes),
        # or short prefill whose total routes <= resident capacity.
        if indices.size <= self.slots.capacity:
            slot_indices = self.slots.route(indices)
            out = self.switch_mlp(
                x, slot_indices, scores=scores, weighted_sum=weighted_sum
            )
            # Submit immediately so any later eviction sync drains this work.
            mx.async_eval(out)
            return out

        # Prefill path: group by distinct experts, resident experts first so a
        # long prefill never evicts hot experts before consuming them, and read
        # each missing expert at most once per layer per prefill chunk.
        return self._prefill_grouped(x, indices, scores, weighted_sum)

    def _prefill_grouped(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None,
        weighted_sum: bool,
    ) -> mx.array:
        orig_shape = x.shape[:-1]
        dim = x.shape[-1]
        top_k = indices.shape[-1]

        x_exp = mx.expand_dims(x, (-2, -3))
        x_sorted, idx_sorted, inv_order = _gather_sort(x_exp, indices)
        ids_list = idx_sorted.tolist()
        flat_ids = np.asarray(ids_list, dtype=np.int64)

        resident = self.slots.slot_of
        unique_experts = [int(e) for e in np.unique(flat_ids)]
        hits = [e for e in unique_experts if e in resident]
        misses = [e for e in unique_experts if e not in resident]
        cap = self.slots.capacity
        groups: list[list[int]] = []
        if hits:
            groups.append(hits)
        for i in range(0, len(misses), cap):
            groups.append(misses[i : i + cap])

        # Fast path if every expert in the prefill chunk fits in one group.
        if len(groups) == 1:
            slots = mx.array(self.slots.ensure_ids(ids_list), dtype=mx.int32)
            order = mx.argsort(slots)
            inv_group = mx.argsort(order)
            y = self._eval_sorted_group(x_sorted[order], slots[order])[inv_group]
            mx.async_eval(y)
            return self._finish_sorted(y, inv_order, indices.shape, scores, weighted_sum)

        outputs: list[mx.array] = []
        positions: list[np.ndarray] = []
        try:
            for k, group in enumerate(groups):
                pos_np = np.flatnonzero(np.isin(flat_ids, group))
                pos = mx.array(pos_np.astype(np.int32))
                group_slots = mx.array(
                    self.slots.ensure_ids(flat_ids[pos_np].tolist()), dtype=mx.int32
                )
                order = mx.argsort(group_slots)
                inv_group = mx.argsort(order)
                y_grp = self._eval_sorted_group(
                    x_sorted[pos][order], group_slots[order]
                )[inv_group]
                if k + 1 < len(groups):
                    self.slots.read_ahead(groups[k + 1])
                mx.eval(y_grp)
                outputs.append(y_grp)
                positions.append(pos_np)
        finally:
            self.slots.release_read_ahead()

        back = np.argsort(np.concatenate(positions), kind="stable").astype(np.int32)
        y_all = mx.concatenate(outputs, axis=0)[mx.array(back)]
        return self._finish_sorted(y_all, inv_order, indices.shape, scores, weighted_sum)

    def _eval_sorted_group(self, x_grp: mx.array, slots_sorted: mx.array) -> mx.array:
        from .moe import clamped_relu2

        h = clamped_relu2(
            self.switch_mlp.w1(x_grp, slots_sorted, sorted_indices=True),
            self.switch_mlp.clamp_scale,
        )
        return self.switch_mlp.w2(h, slots_sorted, sorted_indices=True)

    @staticmethod
    def _finish_sorted(
        y: mx.array,
        inv_order: mx.array,
        indices_shape: tuple[int, ...],
        scores: mx.array | None,
        weighted_sum: bool,
    ) -> mx.array:
        from ...custom_kernels.quant_matmul import fast as quant_fast

        if (
            weighted_sum
            and scores is not None
            and y.dtype in (mx.bfloat16, mx.float16)
            and indices_shape[-1] in quant_fast.moe_weighted_sum_top_ks()
        ):
            return quant_fast.moe_weighted_sum(y, inv_order, scores)
        y = _scatter_unsort(y, inv_order, indices_shape)
        y = y.squeeze(-2)
        if weighted_sum and scores is not None:
            return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
        return y


def _checkpoint_sig(path: Path) -> tuple[tuple[str, int, int], ...]:
    files = []
    for name in (
        "config.json",
        "params.json",
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        f = path / name
        if f.is_file():
            st = f.stat()
            files.append((str(f), st.st_size, st.st_mtime_ns))
    for shard in sorted(path.glob("*.safetensors")):
        st = shard.stat()
        files.append((str(shard), st.st_size, st.st_mtime_ns))
    return tuple(files)


def estimate_expert_savings(
    model_path: str | Path, fraction: float, *, mtp_resident: bool = False
) -> int:
    """Estimated bytes saved from admission size by bounding routed expert residency."""
    path = Path(model_path).expanduser().resolve()
    return _estimate_expert_savings(str(path), float(fraction), _checkpoint_sig(path), bool(mtp_resident))


@lru_cache(maxsize=32)
def _estimate_expert_savings(
    model_path: str,
    fraction: float,
    _sig: tuple[tuple[str, int, int], ...],
    mtp_resident: bool,
) -> int:
    path = Path(model_path)
    cfg_path = path / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        from .oq import release_config

        raw_cfg = release_config(path)
        if raw_cfg is None:
            return 0
    config = ModelConfig.from_dict(raw_cfg)
    plan = MistralLarge5ExpertOffloadPlan(
        path, config, fraction, mtp_resident=mtp_resident
    )
    try:
        non_resident_experts = plan.count - plan.capacity
        saved = int(plan.full_bytes * (non_resident_experts / max(plan.count, 1)))
        if not mtp_resident:
            saved += plan.mtp_expert_bytes + plan.mtp_other_bytes
        if fraction < 1.0:
            try:
                from ._m1max_paged_embed import estimate_paged_embedding_savings

                saved += int(
                    estimate_paged_embedding_savings(path, pinned_rows=8192, lru_rows=8192)
                )
            except Exception:
                pass
        return int(saved * 1.05)
    finally:
        plan.close()
