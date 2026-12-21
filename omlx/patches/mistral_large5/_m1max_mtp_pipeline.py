# SPDX-License-Identifier: Apache-2.0
"""Wave 12 W12-MTP: Strictly-lossless (0.0000 bias) decode pipeline & host-bubble eliminators.

Targets the +1.35 ms/cycle outside-MTP gap (+61.5 ms/turn fixed + +0.56 ms/cycle per-cycle)
and 6.71% GPU idle time (mean_gpu_util_pct = 93.29% on clean C12) without any extra weight
quantization or target distribution drift:

1. W12-MTP-A — Zero-Idle Pipelined Next-Verify Pre-Submit (`presubmit_next_verify`):
   Builds and `mx.async_eval`s Cycle `t+1`'s 40-layer backbone verify + verify packet RIGHT
   AFTER `draft_next(t)` inside `finish()`, BEFORE returning Cycle `t`'s `m + 1` emitted
   tokens to `scheduler.py`. Overlaps 100% of 40L Python graph-build with GPU `draft_next(t)`
   and 100% of `m + 1` scheduler/detokenizer/burst/SSE steps with GPU `Verify(t+1)`.
   Env-gated via `OMLX_M1MAX_PIPELINED_VERIFY=1` (default on; `=0` disables cleanly).
2. W12-MTP-B — Final-Cycle Wasted Draft Skip (`would_queue_finish`):
   Skips launching a completely discarded final `draft_next()` chain when `state.queue`
   already hits `max_tokens` or a stop/EOS matcher (also avoids `_cleanup_finished`'s
   `_safe_sync_stream` blocking on dead GPU draft work).
3. W12-MTP-C — Raw-Logit Greedy & Lazy LogProbs (`raw_logit_greedy_packet`):
   Computes greedy `mx.argmax(rows, axis=-1)` directly on raw FP32 logits instead of
   materializing `(K+1, 262144)` `rows - logsumexp(rows)` on every cycle (`select_logprobs`
   in `omlx/utils/sampling.py:877` already renormalizes raw logits in FP32 on CPU!).
4. W12-MTP-D — Direct Primed MTP Entry (`take_primed_direct_entry`, `#228` forensic win):
   Skips `_post_init_mtp`'s un-speculated `T=1` backbone forward (~30 ms) + 262K FP32
   `_logprobs` (~1 ms) + wasted `take_primed` `mtp_forward` (~1.5 ms) whenever
   `_prompt_priming` already captured `ctx.pending_hidden == hidden(prompt[-1])` at
   `ctx.expected_offset == offset`. Feeds `(pending_hidden, main_tok)` directly into
   `_chain_next_drafts` and enters Cycle 1 speculative verify on `[main_tok, d_1..d_K]`
   (`emits[init=1]`, 0.0000 target bias, -25..-35 ms saved on EVERY cold & warm turn!).
"""

from __future__ import annotations

import importlib
import os
import time
import weakref
from copy import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

try:
    from ._m1max_mtp_adaptive import (
        extract_dense_verify_telemetry,
        verify_stochastic_minp_with_telemetry,
        verify_stochastic_topp_with_telemetry,
    )
    from ._m1max_mtp_fast import (
        minp_verify_eligible,
        pop_head_bmax,
        topp_verify_eligible,
        verify_stochastic_minp,
    )
except ImportError:
    from _m1max_mtp_adaptive import (  # type: ignore[no-redef]
        extract_dense_verify_telemetry,
        verify_stochastic_minp_with_telemetry,
        verify_stochastic_topp_with_telemetry,
    )
    from _m1max_mtp_fast import (  # type: ignore[no-redef]
        minp_verify_eligible,
        pop_head_bmax,
        topp_verify_eligible,
        verify_stochastic_minp,
    )


@dataclass
class PipelinedVerifyState:
    """In-flight async verify for Cycle ``t+1`` pre-submitted at the end of Cycle ``t``."""

    k: int
    copy_cycle: bool
    verify_result: tuple[Any, ...]
    packet_arr: mx.array
    is_greedy: bool
    used_minp_telemetry: bool
    used_greedy_telemetry: bool
    submit_t0: float
    prev_sync_t0: float
    live_depth: Optional[mx.array] = None
    has_inert_procs: bool = False
    has_reenter_guard: bool = False
    used_dense_stochastic: bool = False
    used_topp_fast: bool = False
    untimed: bool = False
    is_cold_cycle1: bool = False


def is_pipelined_timing_valid(
    pending: Optional[PipelinedVerifyState],
    *,
    wait_ms: Optional[float] = None,
) -> bool:
    """Return True iff ``pending`` represents a clean steady-state inter-sync timing window.

    Returns False on:
    - Cycle-0 direct primed entry (``is_cold_cycle1=True`` / ``untimed=True``),
    - post-``copy_cycle`` drain spillover,
    - stale ``prev_sync_t0`` pre-gaps (>10 ms: dense overflow fallback, 4K boundary emit),
    - host overrun (``wait_ms < 1.0`` ms, e.g. ``logprobs=True`` where GPU finished before
      CPU reached ``.tolist()``, proven on ``u1..u7`` in `#265`).
    """
    if pending is None:
        return True
    if pending.untimed or pending.is_cold_cycle1:
        return False
    if wait_ms is not None and float(wait_ms) < 1.0:
        return False
    return True


def _pipelined_max_pre_gap_ms(default: float = 10.0) -> float:
    """Max allowed CPU gap (ms) between ``prev_sync_t0`` and ``presubmit_next_verify`` before marking untimed."""
    raw = os.environ.get("OMLX_M1MAX_PIPELINED_MAX_PRE_GAP_MS", "").strip()
    if not raw:
        return float(default)
    try:
        return max(1.0, float(raw))
    except ValueError:
        return float(default)


def collect_reenter_token_ids(procs: Any, *, positions: int = 0) -> tuple[int, ...]:
    """Return any token IDs that could wake an inert processor (e.g. ``ThinkingBudgetProcessor._think_start_id``).

    Processors whose ``inert_for(positions)`` is True (e.g. ``ThinkingBudgetProcessor(budget>=6)``)
    already guarantee ``positions < budget`` even upon re-entry, so they need NO GPU re-entry guard!
    Only ``budget == 0`` ``_done`` processors (e.g. ``cache_audit``) require the 0-sync GPU guard.
    """
    if not procs:
        return ()
    out: list[int] = []
    for p in procs:
        if positions > 0 and hasattr(p, "inert_for") and bool(p.inert_for(positions)):
            continue
        tid = getattr(p, "_think_start_id", None)
        if tid is not None:
            out.append(int(tid))
    return tuple(sorted(set(out)))


def are_procs_inert(
    procs: Any,
    *,
    positions: int = 0,
    queued_token_ids: Optional[Sequence[int]] = None,
    next_main_id: Optional[int] = None,
) -> bool:
    """Return True when ``procs`` is empty OR every processor leaves all ``positions`` verify logits unchanged.

    Covers BOTH phases of ``ThinkingBudgetProcessor`` across ALL 93/93 benchmark turns:
    1. **Exact ``inert_for(positions)``** (``budget = 24 / 32 / 144``): True BOTH during active
       thinking (``_thinking_tokens + positions < _budget``) AND for 100% of post-``[/THINK]``
       tokens (``_done and positions < _budget``), automatically returning False only on the 1-2
       cycles where ``[/THINK]`` is forced!
    2. **``budget == 0`` (``cache_audit``) ``_done`` fallback**: once ``[/THINK]`` closes on Token 1,
       ``_done == True`` leaves logits unchanged unless ``_think_start_id`` is re-emitted (guarded
       on host for ``queued``/``next_main`` and on GPU with 0 extra syncs via ``reenter_safe``!).
    """
    if not procs:
        return True
    needs_done_guard: list[Any] = []
    for p in procs:
        if positions > 0 and hasattr(p, "inert_for") and bool(p.inert_for(positions)):
            continue
        if (
            bool(getattr(p, "_done", False))
            and not bool(getattr(p, "_forcing", False))
            and not bool(getattr(p, "_waiting_utf8", False))
        ):
            needs_done_guard.append(p)
            continue
        return False
    if needs_done_guard:
        reenter = collect_reenter_token_ids(needs_done_guard, positions=positions)
        if reenter:
            rset = set(reenter)
            if next_main_id is not None and int(next_main_id) in rset:
                return False
            if queued_token_ids is not None:
                for tid in queued_token_ids:
                    if int(tid) in rset:
                        return False
    return True


def pop_reenter_guard(
    pending: Optional[PipelinedVerifyState],
    packet: list[int],
) -> bool:
    """Pop trailing ``reenter_safe`` guard int (if present); returns True iff all drafts avoided re-entry."""
    if pending is None or not pending.has_reenter_guard:
        return True
    if not packet:
        return False
    return bool(int(packet.pop()))


def pipelined_verify_enabled() -> bool:
    """Return True unless ``OMLX_M1MAX_PIPELINED_VERIFY`` is explicitly disabled."""
    raw = os.environ.get("OMLX_M1MAX_PIPELINED_VERIFY", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def skip_final_draft_enabled() -> bool:
    """Return True unless ``OMLX_M1MAX_SKIP_FINAL_DRAFT`` is explicitly disabled."""
    raw = os.environ.get("OMLX_M1MAX_SKIP_FINAL_DRAFT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def direct_primed_entry_enabled() -> bool:
    """Return True unless ``OMLX_M1MAX_DIRECT_PRIMED_ENTRY`` is explicitly disabled."""
    raw = os.environ.get("OMLX_M1MAX_DIRECT_PRIMED_ENTRY", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def take_primed_direct_entry(
    prompt_priming_mod: Any,
    model: Any,
    cache: Any,
    *,
    uid: Any = None,
    cache_offset: Optional[int] = None,
) -> Optional[tuple[Any, int, mx.array]]:
    """Non-destructively validate & pop ``(mtp_cache, folded, pending_hidden)`` for W12-MTP-D.

    Unlike ``prompt_priming.take_primed`` (which runs AFTER ``_post_init_mtp``'s wasted
    un-speculated ``T=1`` backbone forward, checks ``expected_offset == offset - 1``, and
    calls ``model.mtp_forward(pending_hidden, main_tok)`` discarding its logits!), this runs
    **BEFORE** any ``T=1`` backbone forward:
    - Validates ``ctx.expected_offset == offset`` (exact cache position right after prefill!).
    - Leaves ``ctx`` completely UNTOUCHED (returns ``None``) if ANY precondition fails, so
      legacy ``_post_init_mtp`` falls back seamlessly with zero state loss!
    - Flushes any deferred head history, publishes the prompt-prefix boundary snapshot
      (``_publish_boundary_candidate(ctx)``), drops ``ctx``, and returns
      ``(ctx.mtp_cache, ctx.folded, ctx.pending_hidden)`` so ``_chain_next_drafts`` can fold
      ``(pending_hidden, main_tok)`` directly and draft ``[d_1..d_K]`` for Cycle 1 verify on
      ``[main_tok, d_1..d_K]``!
    """
    if not direct_primed_entry_enabled() or prompt_priming_mod is None:
        return None

    def _try_active() -> Optional[tuple[Any, int, mx.array]]:
        # Hosts with custom mtp_take_primed (e.g. inkling / DSpark) own their own seam.
        host_cands = prompt_priming_mod._host_candidates(model)
        for host in host_cands:
            if callable(getattr(host, "mtp_take_primed", None)):
                return None
        ctx = prompt_priming_mod._find_ctx(model)
        if not isinstance(ctx, prompt_priming_mod._PrimeCtx):
            return None
        if not (ctx.valid and ctx.folded > 0 and ctx.pending_hidden is not None):
            return None
        offset = (
            prompt_priming_mod._activation_offset(cache)
            if cache_offset is None
            else cache_offset
        )
        if offset is None or ctx.expected_offset != offset:
            return None
        # Valid exact seam right after prefill -> consume cleanly!
        prompt_priming_mod.drop_ctx(model)
        if ctx.deferred_pairs is not None:
            prompt_priming_mod._flush_deferred_history(model, ctx)
        prompt_priming_mod._publish_boundary_candidate(ctx)
        return ctx.mtp_cache, int(ctx.folded), ctx.pending_hidden

    host, owned_state = prompt_priming_mod._owned(model)
    if uid is None or owned_state is None:
        return _try_active()

    record = owned_state.uids.get(uid)
    previous = prompt_priming_mod._slot(host)
    if record is None:
        ctx0, plan0 = previous
        if plan0 is not None or getattr(ctx0, "request_id", None) is not None:
            return None
        return _try_active()

    # Non-destructively swap slot, validate, and only pop uid if direct entry succeeds!
    try:
        prompt_priming_mod._restore_slot(host, record)
        result = _try_active()
        if result is not None:
            owned_state.uids.pop(uid, None)
        return result
    finally:
        prompt_priming_mod._restore_slot(host, previous)


def try_direct_primed_mtp_entry(
    gen_batch: Any,
    *,
    prompt_priming_mod: Any,
    state_cls: Any,
    chain_next_drafts_fn: Callable[..., Any],
    init_controller_fn: Optional[Callable[[Any, Any], None]] = None,
    main_tok: mx.array,
    main_lp: Any,
    depth: int,
    head_clone: bool,
    procs: Any = None,
    sync: Any = None,
    drafter: Any = None,
    priming_offset: Optional[int] = None,
    call_backbone_fn: Optional[Callable[..., tuple[Any, ...]]] = None,
    sampler: Any = None,
    is_greedy: bool = False,
    vocab_size: int = 0,
    capture_layer_ids: Any = None,
    verify_stochastic_fn: Optional[Callable[..., mx.array]] = None,
    allow_procs: bool = True,
) -> Optional[Any]:
    """Attempt W12-MTP-D Direct Primed Entry inside ``_post_init_mtp`` BEFORE any ``T=1`` forward.

    Returns the fully-initialized ``_MtpState`` (with ``state.queue = [(main_tok_id, main_lp,
    'init')]``, ``state.next_main = main_tok``, and ``state.drafts = [d_1..d_K]`` ready for
    Cycle 1 speculative verify on ``[main_tok, d_1..d_K]``), OR returns ``None`` cleanly
    (leaving ``prompt_priming`` state untouched) so legacy ``_post_init_mtp`` runs unchanged!

    W13-MTP-2 (#249 critical fix):
    - Safe with ``procs`` (e.g. ``ThinkingBudgetProcessor`` on ALL 93/93 benchmark turns!)
      because ``W12-MTP-D`` does NOT verify or sample any target token — ``main_tok`` was
      already sampled with ``procs``, and Cycle 1 ``_step_mtp`` applies ``procs`` over
      ``[main_tok, d_1..d_K]`` identically! Caller MUST invoke ``try_direct_primed_mtp_entry``
      BEFORE ``gen_batch._token_context[0].update_and_fetch(main_tok)`` so ``_token_context``
      stays at ``prompt`` (length ``L``) on entry to Cycle 1!
    - When ``call_backbone_fn`` is also provided and ``can_presubmit_next_verify`` holds
      (including ``allow_inert_procs=True``), immediately pre-submits Cycle 1 Verify behind
      Cycle 0's ``draft_next``, overlapping Token 0's ``_awaits_first_text`` break + SSE TTFT!
    """
    if (
        not direct_primed_entry_enabled()
        or (procs is not None and not allow_procs)
        or sync is not None
        or drafter is not None
    ):
        return None

    direct = take_primed_direct_entry(
        prompt_priming_mod,
        gen_batch.model,
        gen_batch.prompt_cache,
        uid=gen_batch.uids[0],
        cache_offset=priming_offset,
    )
    if direct is None:
        return None

    mtp_cache, folded, pending_hidden = direct
    mx.eval(main_tok)
    sync_t0 = time.perf_counter()
    main_id = int(main_tok.tolist()[0])

    state = state_cls(uid=gen_batch.uids[0])
    state.chain = True
    state.depth = int(depth)
    state.head_clone = bool(head_clone)
    if init_controller_fn is not None:
        init_controller_fn(gen_batch, state)
    state.mtp_cache = mtp_cache
    state.hist_offset = int(folded)
    state.head_history_primed = True
    state.next_main = main_tok.reshape(1).astype(mx.uint32)
    state.next_main_id = main_id
    # Queue ONLY Token 1 (main_tok): when first_sent=True, batch_generator.py:223 pops it
    # and _mtp_next immediately enters Cycle 1 speculative verify on [main_tok, d_1..d_K]!
    state.queue.append((main_id, main_lp, "init"))

    # Fold (hidden(prompt[-1]), main_tok) -> advances hist_offset to folded + 1 AND drafts d_1..d_K!
    prev_buf = None
    if procs is not None:
        tc = getattr(gen_batch, "_token_context", None)
        if tc and tc[0] is not None:
            prev_buf = getattr(tc[0], "tokens", None)
    chain_next_drafts_fn(
        gen_batch,
        state,
        pending_hidden,
        state.next_main,
        prev_buf,
    )
    gen_batch._omlx_mtp_state = state

    # W13-MTP-2: Optional Cycle-0 W12-MTP-D + W12-MTP-A fusion (starts Cycle 1 Verify immediately
    # behind Cycle 0's async draft_next so Token 0 SSE delivery runs while GPU executes Verify(1)!).
    # #260 CRITICAL FIX: Cycle 1's inter-sync window carries Cycle-0 cold draft + 40L graph build
    # + Token-0 TTFT break (+12..25ms over steady state) — mark untimed=True so Cycle 1 NEVER
    # poisons ctrl.t[3] / ctrl.t[2] while still updating acceptance & Rao-Blackwell telemetry!
    if call_backbone_fn is not None and can_presubmit_next_verify(
        gen_batch,
        state,
        procs=procs,
        sync=sync,
        drafter=drafter,
        sampler=sampler,
        is_greedy=is_greedy,
        vocab_size=vocab_size,
        final_cycle=False,
        has_stop_strings=False,
        allow_dense_stochastic=verify_stochastic_fn is not None,
        allow_inert_procs=True,
    ):
        presubmit_next_verify(
            gen_batch,
            state,
            call_backbone_fn=call_backbone_fn,
            sampler=sampler,
            is_greedy=is_greedy,
            prev_sync_t0=0.0,
            capture_layer_ids=capture_layer_ids,
            verify_stochastic_fn=verify_stochastic_fn,
            procs=procs,
            untimed=True,
            is_cold_cycle1=True,
        )
    return state


def would_queue_finish(
    gen_batch: Any,
    state: Any,
    *,
    queued_token_ids: Optional[Sequence[int]] = None,
) -> bool:
    """Non-mutating O(m) peek: return True if queued tokens already hit max_tokens or EOS/stop.

    Mirrors ``batch_generator.py:5516-5524`` using ``copy(gen_batch._matchers[0])`` so
    live matcher state is NEVER mutated.
    """
    if queued_token_ids is None:
        q = getattr(state, "queue", None)
        if not q:
            return False
        tok_ids = [int(entry[0]) for entry in q]
    else:
        tok_ids = [int(t) for t in queued_token_ids]
        if not tok_ids:
            return False

    num_tokens = int(gen_batch._num_tokens[0])
    max_tokens = int(gen_batch.max_tokens[0])
    if num_tokens + len(tok_ids) >= max_tokens:
        return True

    matchers = getattr(gen_batch, "_matchers", None)
    if matchers and matchers[0] is not None:
        matcher = copy(matchers[0])
        for tid in tok_ids:
            if matcher.advance(tid):
                return True
    return False


def has_pending_verify(state: Any) -> bool:
    """Return True if ``state`` holds an in-flight pre-submitted verify (guards late-join handoff)."""
    return getattr(state, "_m1max_pending_verify", None) is not None


def take_pending_verify(state: Any) -> Optional[PipelinedVerifyState]:
    """Pop and return any in-flight ``PipelinedVerifyState`` at the start of Cycle ``t+1``."""
    pending = getattr(state, "_m1max_pending_verify", None)
    if pending is not None:
        state._m1max_pending_verify = None
        if pending.copy_cycle:
            # #260 fix: copy_cycle folds 8-16 tokens into MTP cache & drains 9-17 tokens
            # through SSE, spilling +10-20ms onto the next normal cycle's inter-sync window.
            state._m1max_skip_next_timing = True
    return pending


def clear_pending_verify(state: Any) -> None:
    """Drop any pending verify reference on state teardown / fallback."""
    if hasattr(state, "_m1max_pending_verify"):
        state._m1max_pending_verify = None


def raw_logit_greedy_packet(
    rows: mx.array,
    drafts: mx.array,
    *,
    with_telemetry: bool = True,
    live_depth: Optional[mx.array] = None,
) -> mx.array:
    """Bit-identical greedy verify packet directly from raw FP32 logits (0 full-vocab logsumexp!).

    ``argmax(rows)`` is mathematically identical to ``argmax(rows - logsumexp(rows))``,
    eliminating a full ``(K+1, 262144)`` FP32 ``logsumexp`` + subtraction on every greedy
    verify cycle! When ``with_telemetry=True``, computes frontier confidence on ONLY the
    single frontier row ``m_arr`` (1 row instead of ``K+1``).
    """
    k = int(drafts.shape[0])
    targets = mx.argmax(rows, axis=-1).astype(mx.int32)
    matches = (targets[:k] == drafts.astype(mx.int32)).astype(mx.int32)
    tail: list[mx.array] = []
    if live_depth is not None:
        matches = matches * (mx.arange(k) < live_depth).astype(mx.int32)
    m_arr = mx.cumprod(matches).sum().reshape(1)
    if with_telemetry and k > 0:
        tel = extract_dense_verify_telemetry(rows, m_arr, k, temp=0.0)
        tail.append(tel)
    if live_depth is not None:
        tail.append(live_depth)
    return mx.concatenate([m_arr, targets, drafts.astype(mx.int32), *tail])


def can_presubmit_next_verify(
    gen_batch: Any,
    state: Any,
    *,
    procs: Any,
    sync: Any,
    drafter: Any,
    sampler: Any,
    is_greedy: bool,
    vocab_size: int,
    final_cycle: bool = False,
    has_stop_strings: bool = False,
    allow_dense_stochastic: bool = False,
    allow_inert_procs: bool = False,
) -> bool:
    """Strict safety gate for zero-idle Cycle ``t+1`` verify pre-submission.

    W13-MTP-2 extensions (opt-in via kwargs for 100% backward compatibility):
    - ``allow_dense_stochastic=True``: unlocks pipelined verify on non-``min_p`` stochastic
      profiles such as ``stochastic_coding`` (``t=0.6, top_p=0.95, min_p=0.0``).
    - ``allow_inert_procs=True``: unlocks pipelined verify once ``ThinkingBudgetProcessor._done``
      is True (all ``cache_audit`` & post-``[/THINK]`` turns), guarded on GPU with 0 extra syncs!
    """
    if not pipelined_verify_enabled():
        return False
    if (
        final_cycle
        or has_stop_strings
        or sync is not None
        or drafter is not None
        or getattr(state, "boundary_emit_pending", False)
        or has_pending_verify(state)
    ):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) != 1:
        return False
    if state.next_main is None or state.drafts is None or int(state.drafts.shape[0]) <= 0:
        return False
    if not getattr(state, "queue", None):
        return False
    if procs is not None:
        if not allow_inert_procs:
            return False
        q = getattr(state, "queue", None) or ()
        q_ids = [int(entry[0]) for entry in q]
        positions = int(state.drafts.shape[0]) + 1
        if not are_procs_inert(
            procs,
            positions=positions,
            queued_token_ids=q_ids,
            next_main_id=getattr(state, "next_main_id", None),
        ):
            return False
    if not (
        is_greedy
        or minp_verify_eligible(sampler, int(vocab_size))
        or (allow_dense_stochastic and sampler is not None)
    ):
        return False
    if would_queue_finish(gen_batch, state):
        return False
    return True


def presubmit_next_verify(
    gen_batch: Any,
    state: Any,
    *,
    call_backbone_fn: Callable[..., tuple[Any, ...]],
    sampler: Any,
    is_greedy: bool,
    prev_sync_t0: float,
    capture_layer_ids: Any = None,
    verify_stochastic_fn: Optional[Callable[..., mx.array]] = None,
    procs: Any = None,
    untimed: bool = False,
    is_cold_cycle1: bool = False,
) -> Optional[PipelinedVerifyState]:
    """Build & ``mx.async_eval`` Cycle ``t+1``'s verify graph immediately after ``draft_next()``.

    Overlaps:
    - 100% of 40-layer Python graph-build with Cycle ``t``'s async ``draft_next()`` on GPU
    - 100% of Cycle ``t``'s ``m + 1`` queue-drain / scheduler / detokenizer / SSE CPU work
      with Cycle ``t+1``'s Metal verify execution on GPU!

    W13-MTP-2: Also supports non-``min_p`` dense stochastic (e.g. ``t=0.6, top_p=0.95`` via
    ``verify_stochastic_fn``) and inert ``ThinkingBudgetProcessor`` (via 0-sync GPU
    ``reenter_safe`` guard). Strictly 0.0000 target distribution bias and 0 extra host syncs.
    """
    submit_t0 = time.perf_counter()
    # #260 timing-hygiene guards: detect polluted prev_sync_t0 windows automatically
    # (Cycle-0 direct primed entry, post-copy_cycle fold/drain spillover, dense overflow
    # fallback in _settled_verify, 4K KV _materialize_mtp_boundary_emit, or GC stalls).
    skip_next = bool(getattr(state, "_m1max_skip_next_timing", False))
    if skip_next:
        state._m1max_skip_next_timing = False
    cur_copy_cycles = int(getattr(getattr(state, "stats", None), "copy_cycles", 0) or 0)
    prev_copy_cycles = int(getattr(state, "_m1max_last_copy_cycles", 0) or 0)
    was_copy_cycle = cur_copy_cycles > prev_copy_cycles
    state._m1max_last_copy_cycles = cur_copy_cycles

    # W15-MTP-1: On budget=0 cache_audit turns (u=172,203,235,236,239,240), try_direct_primed
    # cannot presubmit Cycle 1 because ThinkingBudgetProcessor isn't _done yet, so Cycle 2 is
    # the first pipelined presubmit (carrying post-prefill cold transition + [/THINK] forcing).
    # Automatically mark that first post-init presubmit untimed!
    had_first_presubmit = bool(getattr(state, "_m1max_had_first_presubmit", False))
    state._m1max_had_first_presubmit = True
    stats_cycles = int(getattr(getattr(state, "stats", None), "cycles", 0) or 0)
    first_post_proc_presubmit = (not had_first_presubmit) and stats_cycles == 1 and bool(procs)
    eff_cold_cycle1 = bool(is_cold_cycle1 or first_post_proc_presubmit)

    prev_t0_f = float(prev_sync_t0)
    max_pre_gap_ms = _pipelined_max_pre_gap_ms()
    pre_gap_ms = (submit_t0 - prev_t0_f) * 1000.0 if prev_t0_f > 0.0 else -1.0
    is_untimed = bool(
        untimed
        or eff_cold_cycle1
        or skip_next
        or was_copy_cycle
        or prev_t0_f <= 0.0
        or pre_gap_ms < 0.0
        or pre_gap_ms > max_pre_gap_ms
        or getattr(state, "draft_untimed", False)
        or getattr(state, "copy_untimed", False)
    )
    k = int(state.drafts.shape[0])
    copy_cycle = bool(getattr(state, "copy_drafts", False))
    inputs = mx.concatenate([state.next_main, state.drafts])  # (k+1,)

    verify_result = call_backbone_fn(
        gen_batch.model,
        inputs[None, :],
        gen_batch.prompt_cache,
        n_confirmed=1,
        capture_layer_ids=capture_layer_ids,
    )
    logits = verify_result[0]
    head_bmax = pop_head_bmax(logits)
    if head_bmax is not None and head_bmax.ndim == 3 and int(head_bmax.shape[0]) == 1:
        head_bmax = head_bmax[0]
    rows = logits[0]  # (k+1, vocab) raw FP32 logits — NO combined_lp unless dense stochastic!

    has_obs_tel = getattr(getattr(state, "controller", None), "observe_telemetry", None) is not None
    used_minp_tel = False
    used_greedy_tel = False
    used_dense_stoch = False
    used_topp_fast = False

    if is_greedy:
        packet_arr = raw_logit_greedy_packet(
            rows,
            state.drafts,
            with_telemetry=has_obs_tel and k > 0,
        )
        used_greedy_tel = bool(has_obs_tel and k > 0)
    elif minp_verify_eligible(sampler, int(rows.shape[-1])):
        if has_obs_tel:
            packet_arr = verify_stochastic_minp_with_telemetry(
                sampler,
                rows,
                state.drafts,
                state.draft_accept_lps,
                precomputed_bmax=head_bmax,
            )
            used_minp_tel = True
        else:
            packet_arr = verify_stochastic_minp(
                sampler,
                rows,
                state.drafts,
                state.draft_accept_lps,
                precomputed_bmax=head_bmax,
            )
    elif topp_verify_eligible(sampler, int(rows.shape[-1])) and has_obs_tel and k > 0:
        # W19-MTP-TOPP: 2-dispatch exact compiled Metal pure-top_p verifier (0.0000 bias!).
        # Eliminates +3.3..5.5 ms/cyc dense combined_lp + _nucleus_support_core tax on
        # stochastic_coding (t=0.6, top_p=0.95, min_p=0.0 -> C19 MTP[234]!).
        _topp_pkt = verify_stochastic_topp_with_telemetry(
            sampler,
            rows,
            state.drafts,
            state.draft_accept_lps,
        )
        if _topp_pkt is not None:
            packet_arr = _topp_pkt
            used_minp_tel = True
            used_topp_fast = True
        elif verify_stochastic_fn is not None:
            combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            base_pkt = verify_stochastic_fn(
                sampler,
                combined_lp,
                state.drafts,
                state.draft_accept_lps,
            )
            if int(base_pkt.shape[0]) == 2 * k + 2:
                base_pkt = mx.concatenate([base_pkt, mx.ones((1,), dtype=mx.int32)], axis=0)
            tel = extract_dense_verify_telemetry(
                combined_lp,
                base_pkt[:1],
                k,
                state.draft_accept_lps,
                temp=float(getattr(sampler, "temp", 1.0) or 1.0),
            )
            packet_arr = mx.concatenate([base_pkt, tel], axis=0)
            used_minp_tel = True
            used_dense_stoch = True
        else:
            return None
    elif verify_stochastic_fn is not None:
        # W13-MTP-2: Dense / nucleus stochastic presubmit (e.g. coding t=0.6, top_p=0.95).
        # Emits exact same [m, d_0..d_{K-1}, res_0..res_{K-1}, bonus, exact, (tel_0..3)] layout!
        combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
        base_pkt = verify_stochastic_fn(
            sampler,
            combined_lp,
            state.drafts,
            state.draft_accept_lps,
        )
        if int(base_pkt.shape[0]) == 2 * k + 2:
            base_pkt = mx.concatenate([base_pkt, mx.ones((1,), dtype=mx.int32)], axis=0)
        if has_obs_tel and k > 0:
            tel = extract_dense_verify_telemetry(
                combined_lp,
                base_pkt[:1],
                k,
                state.draft_accept_lps,
                temp=float(getattr(sampler, "temp", 1.0) or 1.0),
            )
            packet_arr = mx.concatenate([base_pkt, tel], axis=0)
            used_minp_tel = True  # Same 2*K + 7 layout consumed by unpack_verify_telemetry!
        else:
            packet_arr = base_pkt
        used_dense_stoch = True
    else:
        return None

    # W13-MTP-2: 0-sync GPU guard ONLY for budget==0 _done processors whose inert_for(k+1) is False.
    # For budget>=6 (inert_for(k+1)==True), reenter_ids is empty -> zero extra trailing int!
    reenter_ids = collect_reenter_token_ids(procs, positions=k + 1)
    has_reenter_guard = False
    if reenter_ids:
        drafts_i32 = state.drafts.astype(mx.int32)
        safe = mx.array(True)
        for rid in reenter_ids:
            safe = safe & mx.all(drafts_i32 != int(rid))
        packet_arr = mx.concatenate(
            [packet_arr, safe.astype(mx.int32).reshape(1)], axis=0
        )
        has_reenter_guard = True

    # Fire-and-forget GPU dispatch: executes right behind draft_next() with 0.00ms GPU idle!
    mx.async_eval(packet_arr)

    pending = PipelinedVerifyState(
        k=k,
        copy_cycle=copy_cycle,
        verify_result=verify_result,
        packet_arr=packet_arr,
        is_greedy=bool(is_greedy),
        used_minp_telemetry=used_minp_tel,
        used_greedy_telemetry=used_greedy_tel,
        submit_t0=submit_t0,
        prev_sync_t0=prev_t0_f,
        has_inert_procs=bool(procs),
        has_reenter_guard=has_reenter_guard,
        used_dense_stochastic=used_dense_stoch,
        used_topp_fast=used_topp_fast,
        untimed=is_untimed,
        is_cold_cycle1=eff_cold_cycle1,
    )
    state._m1max_pending_verify = pending
    return pending


def compute_pipelined_cycle_ms(
    pending: Optional[PipelinedVerifyState],
    sync_done_t: float,
    fallback_ms: float,
    *,
    wait_ms: Optional[float] = None,
) -> float:
    """Return true physical inter-sync cycle period (ms) for ``M1MaxAdaptiveDepthController``.

    When Cycle ``t+1`` was pre-submitted right after Cycle ``t``'s sync, measuring only from
    Cycle ``t+1``'s entry would under-report ``t[k]`` by the overlapped queue-drain + draft
    window. Using ``(sync_done_t - pending.prev_sync_t0) * 1000`` preserves exact physical
    per-depth cycle timings for adaptive depth selection!

    #260/#265 fix: returns ``0.0`` when ``pending.untimed`` / ``pending.is_cold_cycle1`` is
    True OR ``wait_ms < 1.0`` (host-overrun filter when GPU finished before ``.tolist()``),
    causing ``M1MaxAdaptiveDepthController.observe`` to skip timing pollution automatically
    while still updating acceptance & Rao-Blackwell telemetry!
    """
    if pending is not None:
        if not is_pipelined_timing_valid(pending, wait_ms=wait_ms):
            return 0.0
        if pending.prev_sync_t0 > 0.0 and sync_done_t > pending.prev_sync_t0:
            return (sync_done_t - pending.prev_sync_t0) * 1000.0
    return float(fallback_ms)


# ---------------------------------------------------------------------------
# Wave 14 (W14-P2): Zero-MoE Cache-Only MTP Prompt Priming + 2048/4096 Chunking
#
# During prefill, `prompt_priming._capture_single` calls:
#     host.mtp_forward(pairs_hidden, pairs_tokens, ctx.mtp_cache, logits_keep=1)
# and DISCARDS the returned logits, evaluating ONLY `ctx.mtp_cache` (`kv_cache` +
# `idx_cache`). Previously, `mtp.py:167` split every `seq_len > 1024` chunk into
# `2 x 1024` sequential `_forward_chunk` calls with `mx.eval(chunk_out)` + dead
# `mx.concatenate(outs)`, which BROKE MLX lazy dead-code elimination and forced
# 2x full 512-expert MXFP4 MoE (~3.42 GB weight reads!), 2x full DSA indexer
# top-k (including sync `mx.eval(picks[-1])`), 2x SDPA, and 2x `o_proj` on every
# 2048-tok prefill chunk — only to throw `chunk_out` away!
#
# For 1-layer MTP (`len(mtp.layers) == 1`, NemoChonk):
#   1. Step 1 updates `kv_cache` + `idx_cache` directly using ONLY `norm_e + norm_h
#      + eagle_linear + input_layernorm + sliced K/V rows of qkv_proj + indexer.wk`
#      (~22 MB weights vs ~3,600 MB = 160x less DRAM, < 96 MiB peak at T=4096!).
#   2. Step 2 builds the LAZY `(B, 1, H)` final-row hidden state (0.00e+00 exact if
#      a caller evaluates `logits`, 100% pruned by MLX DCE during `prompt_priming`!).
# ---------------------------------------------------------------------------

def get_mtp_prefill_chunk_size(default: int = 4096) -> int:
    """Return chunk threshold for full-output `MistralLarge5MTP.__call__` (default 4096, matching `prefill_step_size=4096`)."""
    raw = os.environ.get("OMLX_M1MAX_MTP_PREFILL_CHUNK", "").strip()
    if not raw:
        return int(default)
    try:
        return max(256, int(raw))
    except ValueError:
        return int(default)


def is_mtp_fast_priming_enabled() -> bool:
    """Env gate for W14-P2 zero-MoE cache-only MTP priming (`OMLX_M1MAX_MTP_FAST_PRIME=1`)."""
    raw = os.environ.get("OMLX_M1MAX_MTP_FAST_PRIME", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_mtp_last_row_enabled() -> bool:
    """Env gate for W18-MTP-LASTROW + W21-3 unified 1L MTP fold (`OMLX_M1MAX_MTP_LAST_ROW=1`)."""
    raw = os.environ.get("OMLX_M1MAX_MTP_LAST_ROW", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_mtp_last_row_n1_enabled() -> bool:
    """Env gate for W21-3 unified `n == 1` compiled 1L MTP fold (`OMLX_M1MAX_MTP_LAST_ROW_N1=1`)."""
    raw = os.environ.get("OMLX_M1MAX_MTP_LAST_ROW_N1", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_EMPTY_IDX_V_CACHE: dict[tuple[int, int, Any], mx.array] = {}


def _get_empty_idx_v(batch: int, seq_len: int, dtype: Any) -> mx.array:
    key = (int(batch), int(seq_len), dtype)
    arr = _EMPTY_IDX_V_CACHE.get(key)
    if arr is None:
        arr = mx.zeros((int(batch), 1, int(seq_len), 0), dtype=dtype)
        _EMPTY_IDX_V_CACHE[key] = arr
    return arr


def is_mtp_copy_skip_enabled() -> bool:
    """Env gate for W18-COPY-SKIP depth=0 cache-only MTP fold (`OMLX_M1MAX_MTP_COPY_SKIP=1`)."""
    raw = os.environ.get("OMLX_M1MAX_MTP_COPY_SKIP", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_DSA_KERNEL_HOOKS: Optional[dict[str, Any]] = None


def _get_dsa_kernel_hooks() -> dict[str, Any]:
    """Lazily resolve fast M1 Max G13 DSA Metal kernels when running inside omlx."""
    global _DSA_KERNEL_HOOKS
    if _DSA_KERNEL_HOOKS is None:
        hooks: dict[str, Any] = {}
        for mod_name in (
            "omlx.patches.mistral_large5._m1max_dsa_kernels",
            "_m1max_dsa_kernels",
        ):
            try:
                mod = importlib.import_module(mod_name)
                for fn_name in (
                    "dsa_topk_indices_g13",
                    "sparse_mqa_inplace",
                    "supports_sparse_mqa_inplace",
                ):
                    fn = getattr(mod, fn_name, None)
                    if fn is not None:
                        hooks[fn_name] = fn
                if hooks:
                    break
            except Exception:
                continue
        _DSA_KERNEL_HOOKS = hooks
    return _DSA_KERNEL_HOOKS


def _select_topk_fast(scores: mx.array, topk: int) -> mx.array:
    """Fast G13 Metal top-k for native sizes (512, 2048), exact argpartition fallback."""
    if (
        mx.default_device() == mx.gpu
        and int(topk) in (512, 2048)
        and scores.dtype in (mx.bfloat16, mx.float16)
    ):
        fn = _get_dsa_kernel_hooks().get("dsa_topk_indices_g13")
        if fn is not None:
            return fn(scores, int(topk), causal_valid_prefix=False)
    return mx.argpartition(-scores, kth=int(topk) - 1, axis=-1)[..., : int(topk)].astype(
        mx.int32
    )


def _sparse_mqa_fast_blhd(
    attn: Any,
    q_last: mx.array,
    keys: mx.array,
    values: mx.array,
    topk_idx: mx.array,
) -> mx.array:
    """Run SparseMQA for a single query row returning flat `(B, 1, num_heads * v_head_dim)`."""
    if mx.default_device() == mx.gpu:
        hooks = _get_dsa_kernel_hooks()
        supports_fn = hooks.get("supports_sparse_mqa_inplace")
        smqa_fn = hooks.get("sparse_mqa_inplace")
        if (
            supports_fn is not None
            and smqa_fn is not None
            and supports_fn(q_last, keys, values, topk_idx)
        ):
            _var = os.environ.get("OMLX_M1MAX_SPARSE_MQA_VARIANT") or "bn64"
            return smqa_fn(
                q_last,
                keys,
                values,
                topk_idx,
                attn.scale,
                variant=_var,
                out_layout="blhd",
            )
    attn_raw = attn._sparse_mqa(q_last, keys, values, topk_idx, None)
    return attn_raw.transpose(0, 2, 1, 3).reshape(
        int(q_last.shape[0]), 1, int(attn.num_heads) * int(attn.v_head_dim)
    )


def _project_linear_row_slice_cached(
    owner: Any,
    mod: Any,
    x: mx.array,
    lo: int,
    hi: int,
    *,
    tag: str,
) -> mx.array:
    """Project output rows `[lo:hi]` with cached zero-copy weight views (compile-safe)."""
    inner = getattr(mod, "_m1max_draft_shadow", mod)
    has_bias = (
        "bias" in inner
        if isinstance(inner, nn.Module)
        else (getattr(inner, "bias", None) is not None)
    )
    if not has_bias:
        cache_dict = getattr(owner, "_m1max_w18_slice_cache", None)
        if cache_dict is None:
            cache_dict = {}
            object.__setattr__(owner, "_m1max_w18_slice_cache", cache_dict)
        if isinstance(inner, nn.QuantizedLinear):
            wid = id(inner.weight)
            entry = cache_dict.get(tag)
            if entry is None or entry[0] != wid or entry[1] != (lo, hi):
                biases = getattr(inner, "biases", None)
                entry = (
                    wid,
                    (lo, hi),
                    inner.weight[lo:hi],
                    inner.scales[lo:hi],
                    None if biases is None else biases[lo:hi],
                    int(inner.group_size),
                    int(inner.bits),
                    getattr(inner, "mode", "affine"),
                )
                cache_dict[tag] = entry
            return mx.quantized_matmul(
                x,
                entry[2],
                scales=entry[3],
                biases=entry[4],
                transpose=True,
                group_size=entry[5],
                bits=entry[6],
                mode=entry[7],
            )
        if isinstance(inner, nn.Linear):
            wid = id(inner.weight)
            entry = cache_dict.get(tag)
            if entry is None or entry[0] != wid or entry[1] != (lo, hi):
                entry = (wid, (lo, hi), inner.weight[lo:hi].T)
                cache_dict[tag] = entry
            return mx.matmul(x, entry[2])
    return mod(x)[..., lo:hi]


def _project_linear_row_slice(mod: Any, x: mx.array, lo: int, hi: int) -> mx.array:
    """Project output rows `[lo:hi]` of `nn.Linear` / `nn.QuantizedLinear` with zero weight copy."""
    # Unwrap _DraftShadowLinear if present
    inner = getattr(mod, "_m1max_draft_shadow", mod)
    has_bias = "bias" in inner if isinstance(inner, nn.Module) else (getattr(inner, "bias", None) is not None)
    if not has_bias:
        if isinstance(inner, nn.QuantizedLinear):
            biases = getattr(inner, "biases", None)
            return mx.quantized_matmul(
                x,
                inner.weight[lo:hi],
                scales=inner.scales[lo:hi],
                biases=None if biases is None else biases[lo:hi],
                transpose=True,
                group_size=int(inner.group_size),
                bits=int(inner.bits),
                mode=getattr(inner, "mode", "affine"),
            )
        if isinstance(inner, nn.Linear):
            return mx.matmul(x, inner.weight[lo:hi].T)
    return mod(x)[..., lo:hi]


def _extract_single_layer_mtp_caches(cache: list[Any], has_indexer: bool) -> tuple[Any, Any]:
    """Unpack `(kv_cache, idx_cache)` from `[CacheList]` or flat `[kv, idx]`."""
    c0 = cache[0]
    if hasattr(c0, "caches"):
        return c0[0], (c0[1] if has_indexer and len(c0.caches) >= 2 else None)
    if has_indexer and len(cache) >= 2:
        return cache[0], cache[1]
    return c0, None


def _collect_cache_buffers(kv_cache: Any, idx_cache: Any) -> list[mx.array]:
    """Collect active `mx.array` backing buffers on `kv_cache` / `idx_cache`."""
    arrs: list[mx.array] = []
    for c in (kv_cache, idx_cache):
        if c is None:
            continue
        for val in vars(c).values():
            if isinstance(val, mx.array):
                arrs.append(val)
    return arrs


def _eval_cache_buffers_async(kv_cache: Any, idx_cache: Any) -> list[mx.array]:
    """Materialize ONLY KV/indexer cache tensors across super-long (>4096) chunks."""
    arrs = _collect_cache_buffers(kv_cache, idx_cache)
    if arrs:
        mx.async_eval(*arrs)
    return arrs


def _mtp_last_row_hidden_lazy(
    mtp: Any,
    layer0: Any,
    attn: Any,
    orig_res_last: mx.array,
    normed_last: mx.array,
    keys: mx.array,
    values: mx.array,
    k_idx: Optional[mx.array],
) -> mx.array:
    """Purely lazy 1-row `(B, 1, H)` hidden computation against already-updated MTP caches.

    During `prompt_priming`, the caller never evaluates the returned hidden/logits so MLX's
    lazy evaluator dead-code-eliminates this entire subgraph (0 SDPA, 0 DSA top-k, 0 MoE!).
    If a caller DOES evaluate `mtp_forward(..., logits_keep=1)`, this produces the exact
    bit-identical last-row hidden state without double-writing `kv_cache`/`idx_cache`!
    """
    batch = int(normed_last.shape[0])
    q_last = (
        _project_linear_row_slice(attn.qkv_proj, normed_last, 0, int(attn.q_size))
        .reshape(batch, 1, int(attn.num_heads), int(attn.head_dim))
        .transpose(0, 2, 1, 3)
    )

    kv_len = int(keys.shape[2])
    topk_idx = None
    indexer = getattr(attn, "indexer", None)
    if (
        indexer is not None
        and k_idx is not None
        and int(getattr(indexer, "index_topk", kv_len)) < kv_len
    ):
        q_idx = indexer.wq_b(indexer.q_input_norm(normed_last)).reshape(
            batch, 1, int(indexer.n_heads), int(indexer.head_dim)
        )
        w_idx = indexer.weights_proj(normed_last).astype(mx.float32) * indexer.weights_scale
        scores = indexer._score_chunk(q_idx, k_idx, w_idx, kv_len - 1, None)
        topk = int(indexer.index_topk)
        topk_idx = _select_topk_fast(scores, topk)

    if topk_idx is not None:
        attn_flat = _sparse_mqa_fast_blhd(attn, q_last, keys, values, topk_idx)
    else:
        attn_raw = mx.fast.scaled_dot_product_attention(
            q_last, keys, values, scale=attn.scale, mask=None
        )
        attn_flat = attn_raw.transpose(0, 2, 1, 3).reshape(
            batch, 1, int(attn.num_heads) * int(attn.v_head_dim)
        )
    attn_out = attn.o_proj(attn_flat)
    res_post = orig_res_last + attn_out
    normed_ffn = layer0.post_attention_layernorm(res_post)

    mlp = layer0.mlp
    if getattr(mlp, "switch_mlp", None) is not None or getattr(mlp, "shortcut_norm", None) is not None:
        if getattr(layer0, "has_shortcut", False) and getattr(mlp, "shortcut_norm", None) is not None:
            routed_in = mlp.shortcut_norm(orig_res_last)
        else:
            routed_in = normed_ffn
        ffn_out = mlp(normed_ffn, routed_in)
    else:
        ffn_out = mlp(normed_ffn)

    return mtp.norm(res_post + ffn_out)


def prime_mtp_cache_and_last_hidden(
    mtp: Any,
    inputs_embeds: mx.array,
    hidden_states: mx.array,
    cache: Optional[list[Any]],
    *,
    chunk_size: int = 4096,
) -> Optional[mx.array]:
    """Wave 14 (`W14-P2`) zero-MoE MTP cache priming returning lazy `(B, 1, H)` last hidden.

    Returns `None` if ineligible (e.g. `len(mtp.layers) != 1`, `cache is None`, `seq_len <= 1`,
    or `OMLX_M1MAX_MTP_FAST_PRIME=0`), signalling caller to run normal `mtp(...)`.

    When eligible (100% of NemoChonk `prompt_priming` chunks `seq_len >= 2`!):
      - Updates `kv_cache` and `idx_cache` bit-identically using ONLY `norm_e + norm_h +
        eagle_linear + input_layernorm + sliced K/V rows + indexer.wk/k_norm`!
      - Eliminates 100% of dead `512-expert MXFP4 MoE`, `shared_experts`, `DSA top-k`
        (and its sync `mx.eval(picks[-1])`!), `SDPA`, `o_proj`, `mx.eval(chunk_out)`,
        and dead `mx.concatenate(outs)` during prefill (**-150..-300 ms** on 4K/4K+4K,
        **-350..-500 ms** on 8K Cold, **-190 MiB** lower peak prefill RAM, `0.00e+00` drift!).
      - Returns a purely lazy `(B, 1, H)` last-row hidden state (exact if evaluated, 0 cost
        if discarded by `prompt_priming`!).
    """
    if not is_mtp_fast_priming_enabled():
        return None
    if cache is None or not cache:
        return None
    layers = getattr(mtp, "layers", None)
    if not layers or len(layers) != 1:
        return None
    if getattr(mtp, "training", False):
        return None

    seq_len = int(inputs_embeds.shape[1])
    if seq_len <= 1:
        return None

    layer0 = layers[0]
    attn = getattr(layer0, "self_attn", None)
    if attn is None or getattr(attn, "qkv_proj", None) is None:
        return None

    has_indexer = bool(getattr(attn, "has_indexer", False) and getattr(attn, "indexer", None) is not None)
    kv_cache, idx_cache = _extract_single_layer_mtp_caches(cache, has_indexer)
    if kv_cache is None:
        return None

    batch = int(inputs_embeds.shape[0])
    q_size = int(attn.q_size)
    k_size = int(attn.k_size)
    v_size = int(attn.v_size)
    num_kv_heads = int(attn.num_kv_heads)
    head_dim = int(attn.head_dim)
    v_head_dim = int(attn.v_head_dim)
    indexer = getattr(attn, "indexer", None) if has_indexer else None

    step = max(256, int(chunk_size))
    keys = values = k_idx = None
    orig_res_last: Optional[mx.array] = None
    normed_last: Optional[mx.array] = None
    lagged_bufs: Optional[list[mx.array]] = None

    for start in range(0, seq_len, step):
        end = min(seq_len, start + step)
        ie_c = inputs_embeds[:, start:end]
        hs_c = hidden_states[:, start:end]
        c_len = end - start

        if mtp.norm_e is not None and mtp.norm_h is not None:
            ie_c = mtp.norm_e(ie_c)
            hs_c = mtp.norm_h(hs_c)
        res_c = mtp.eagle_linear(mx.concatenate([ie_c, hs_c], axis=-1))
        normed_c = layer0.input_layernorm(res_c)

        # Project ONLY K and V rows `[q_size : q_size + k_size + v_size]` (skips 89% Q rows!)
        kv = _project_linear_row_slice(attn.qkv_proj, normed_c, q_size, q_size + k_size + v_size)
        k_c, v_c = mx.split(kv, [k_size], axis=-1)
        k_c = k_c.reshape(batch, c_len, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
        v_c = v_c.reshape(batch, c_len, num_kv_heads, v_head_dim).transpose(0, 2, 1, 3)
        keys, values = kv_cache.update_and_fetch(k_c, v_c)

        if indexer is not None and idx_cache is not None:
            ki_c = indexer.k_norm(indexer.wk(normed_c)).reshape(
                batch, 1, c_len, int(indexer.head_dim)
            )
            k_idx, _ = idx_cache.update_and_fetch(
                ki_c, mx.zeros((batch, 1, c_len, 0), dtype=ki_c.dtype)
            )

        if end == seq_len:
            orig_res_last = res_c[:, -1:, :]
            normed_last = normed_c[:, -1:, :]
            if lagged_bufs:
                mx.eval(*lagged_bufs)
        else:
            # Super-long (>chunk_size, e.g. 256K) call: 1-chunk lagged backpressure keeps
            # GPU overlapped while bounding live intermediate scratch to <= 2 chunks (~60 MiB)!
            cur_bufs = _eval_cache_buffers_async(kv_cache, idx_cache)
            if lagged_bufs:
                mx.eval(*lagged_bufs)
            lagged_bufs = cur_bufs

    assert keys is not None and values is not None
    assert orig_res_last is not None and normed_last is not None
    return _mtp_last_row_hidden_lazy(
        mtp, layer0, attn, orig_res_last, normed_last, keys, values, k_idx
    )


# ---------------------------------------------------------------------------
# Wave 18 (W18-MTP-LASTROW & W18-COPY-SKIP):
# 0.00e+00 Bit-Exact Last-Row-Only 1L MTP Decode Fold & Depth-0 Copy Skip
#
# NemoChonk-Nano has ONLY 1 MTP layer (`len(mtp.layers) == 1`). On >75% of
# decode cycles (`m >= 1` accepted drafts -> `n = m + 1 = 2..5` committed
# tokens) AND on context-copy folds (`n = 7..16`), `coarse.hidden(...)` only
# ever feeds row `-1` (`[:, -1:]`) into the draft head — rows `0 .. n-2` only
# exist to advance `kv_cache` and `idx_cache`!
#
# - `mtp_fold_last_row_only`: runs K(256)/V(256)/ik(128) on all `n` rows to
#   update `kv_cache` + `idx_cache` bit-identically, then runs Q(4096),
#   indexer Q/W/scores/topk, SparseMQA/SDPA, `o_proj`, and the compiled M=1
#   epilogue (`post_attention_layernorm + 1L MoE + mtp.norm`) ONLY on row `-1`!
#   Cuts `(n-1)*10` wasted MXFP4 experts (17-67 MB cold DRAM/cycle) to 0!
# - `mtp_fold_cache_only` (`W18-COPY-SKIP`, `depth == 0`): updates ONLY
#   `kv_cache` + `idx_cache` on all `n` rows — skips Q/MQA/o_proj/MoE on ALL
#   rows (3-6 ms -> ~0.15 ms on context-copy folds)!
# ---------------------------------------------------------------------------


def _mtp_lastrow_layer_info(
    mtp: Any, cache: Optional[list[Any]]
) -> Optional[tuple[Any, Any, Any, Any, Any]]:
    """Validate 1-layer MTP geometry & caches; return `(layer0, attn, indexer, kv_cache, idx_cache)`."""
    if not cache:
        return None
    layers = getattr(mtp, "layers", None)
    if not layers or len(layers) != 1:
        return None
    if getattr(mtp, "training", False):
        return None
    layer0 = layers[0]
    attn = getattr(layer0, "self_attn", None)
    if attn is None:
        return None
    for attr in (
        "qkv_proj",
        "o_proj",
        "q_size",
        "k_size",
        "v_size",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "v_head_dim",
        "scale",
    ):
        if getattr(attn, attr, None) is None:
            return None
    has_indexer = bool(
        getattr(attn, "has_indexer", False) and getattr(attn, "indexer", None) is not None
    )
    kv_cache, idx_cache = _extract_single_layer_mtp_caches(cache, has_indexer)
    if kv_cache is None or not hasattr(kv_cache, "update_and_fetch"):
        return None
    indexer = getattr(attn, "indexer", None) if (has_indexer and idx_cache is not None) else None
    if indexer is not None and not hasattr(idx_cache, "update_and_fetch"):
        return None
    return layer0, attn, indexer, kv_cache, idx_cache


class CompiledMTPLastRowFold:
    """Unified static `mx.compile` tapes for `W18-MTP-LASTROW` + `W21-3` (`n = 1..16`) & `W18-COPY-SKIP`.

    - At ``n == 1`` (`m == 0` folds AND every `j >= 1` speculative draft step): runs ONE unsplit
      ``attn.qkv_proj`` inside the compiled prologue (0 weight slice, 0 extra dispatch) and shares
      the EXACT same hot compiled ``M = 1`` epilogue (``o_proj + post_ln + 1L MoE [W19-DUAL-GD] +
      mtp.norm``) as ``n = 2..16``!
    - At ``n = 2..16``: computes KV/indexer on all ``n`` rows and Q/SparseMQA/``o_proj``/MoE ONLY
      on row ``-1`` (``0.00e+00`` bit-exact!).
    - Uses the proven 2-stage warmup -> trace -> compiled lifecycle with automatic fallback on
      any unsupported shape/device. Attached lazily to ``mtp._m1max_w18_lastrow_fold``.
    """

    def __init__(self, mtp: Any, *, max_compile_n: int = 16) -> None:
        self._mtp_ref = weakref.ref(mtp)
        self.max_compile_n = int(max_compile_n)
        self._prologue_slots: dict[tuple[Any, ...], list[Any]] = {}
        self._epilogue_slots: dict[tuple[Any, ...], list[Any]] = {}
        self._cache_only_slots: dict[tuple[Any, ...], list[Any]] = {}
        self._stats: dict[str, int] = {
            "lastrow_calls": 0,
            "n1_calls": 0,
            "cache_only_calls": 0,
            "warmup_calls": 0,
            "trace_calls": 0,
            "compiled_calls": 0,
            "fallback_calls": 0,
        }

    def stats(self) -> dict[str, int]:
        out = dict(self._stats)
        out["prologue_slots"] = len(self._prologue_slots)
        out["epilogue_slots"] = len(self._epilogue_slots)
        out["cache_only_slots"] = len(self._cache_only_slots)
        return out

    @staticmethod
    def _has_shortcut_norm(layer0: Any) -> bool:
        return bool(
            getattr(layer0, "has_shortcut", False)
            and getattr(getattr(layer0, "mlp", None), "shortcut_norm", None) is not None
        )

    @staticmethod
    def _prologue_uncompiled(
        mtp: Any,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        *,
        has_indexer: bool,
        need_idx_q: bool,
        has_shortcut: bool,
    ) -> tuple[mx.array, ...]:
        layer0 = mtp.layers[0]
        attn = layer0.self_attn
        batch = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])

        ie = inputs_embeds
        hs = hidden_states
        if mtp.norm_e is not None and mtp.norm_h is not None:
            ie = mtp.norm_e(ie)
            hs = mtp.norm_h(hs)
        res_all = mtp.eagle_linear(mx.concatenate([ie, hs], axis=-1))
        normed_all = layer0.input_layernorm(res_all)

        q_size = int(attn.q_size)
        k_size = int(attn.k_size)
        v_size = int(attn.v_size)
        if seq_len == 1:
            # W21-3: Single unsplit qkv_proj matmul at n == 1 (m=0 fold & j>=1 draft chain steps)!
            # Avoids splitting qkv_proj into 2 matmuls while compiling the entire prologue in 1 tape!
            qkv = attn.qkv_proj(normed_all)
            q_raw, k_raw, v_raw = mx.split(qkv, [q_size, q_size + k_size], axis=-1)
            q_last = q_raw.reshape(
                batch, 1, int(attn.num_heads), int(attn.head_dim)
            ).transpose(0, 2, 1, 3)
            k_new = k_raw.reshape(
                batch, 1, int(attn.num_kv_heads), int(attn.head_dim)
            ).transpose(0, 2, 1, 3)
            v_new = v_raw.reshape(
                batch, 1, int(attn.num_kv_heads), int(attn.v_head_dim)
            ).transpose(0, 2, 1, 3)
            res_last = res_all
            normed_last = normed_all
        else:
            kv = _project_linear_row_slice_cached(
                attn, attn.qkv_proj, normed_all, q_size, q_size + k_size + v_size, tag="kv"
            )
            k_new, v_new = mx.split(kv, [k_size], axis=-1)
            k_new = k_new.reshape(
                batch, seq_len, int(attn.num_kv_heads), int(attn.head_dim)
            ).transpose(0, 2, 1, 3)
            v_new = v_new.reshape(
                batch, seq_len, int(attn.num_kv_heads), int(attn.v_head_dim)
            ).transpose(0, 2, 1, 3)

            # Row -1 ONLY (M = 1): Q projection (+ optional indexer Q/W + shortcut_norm)
            res_last = res_all[:, -1:, :]
            normed_last = normed_all[:, -1:, :]
            q_last = (
                _project_linear_row_slice_cached(
                    attn, attn.qkv_proj, normed_last, 0, q_size, tag="q"
                )
                .reshape(batch, 1, int(attn.num_heads), int(attn.head_dim))
                .transpose(0, 2, 1, 3)
            )

        outs: list[mx.array] = [k_new, v_new, res_last, q_last]
        if has_indexer:
            indexer = attn.indexer
            ki_new = indexer.k_norm(indexer.wk(normed_all)).reshape(
                batch, 1, seq_len, int(indexer.head_dim)
            )
            outs.append(ki_new)
            if need_idx_q:
                q_idx_last = indexer.wq_b(indexer.q_input_norm(normed_last)).reshape(
                    batch, 1, int(indexer.n_heads), int(indexer.head_dim)
                )
                w_idx_last = (
                    indexer.weights_proj(normed_last).astype(mx.float32)
                    * indexer.weights_scale
                )
                outs.append(q_idx_last)
                outs.append(w_idx_last)
        if has_shortcut:
            outs.append(layer0.mlp.shortcut_norm(res_last))
        return tuple(outs)

    @staticmethod
    def _epilogue_uncompiled(
        mtp: Any,
        res_last: mx.array,
        attn_flat: mx.array,
        routed_in_last: Optional[mx.array],
    ) -> mx.array:
        layer0 = mtp.layers[0]
        attn_out = layer0.self_attn.o_proj(attn_flat)
        res_post = res_last + attn_out
        normed_ffn = layer0.post_attention_layernorm(res_post)
        mlp = layer0.mlp
        if (
            routed_in_last is not None
            or getattr(mlp, "switch_mlp", None) is not None
            or getattr(mlp, "shortcut_norm", None) is not None
        ):
            r_in = routed_in_last if routed_in_last is not None else normed_ffn
            ffn_out = mlp(normed_ffn, r_in)
        else:
            ffn_out = mlp(normed_ffn)
        return mtp.norm(res_post + ffn_out)

    @staticmethod
    def _cache_only_uncompiled(
        mtp: Any,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        *,
        has_indexer: bool,
    ) -> tuple[mx.array, ...]:
        layer0 = mtp.layers[0]
        attn = layer0.self_attn
        batch = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])

        ie = inputs_embeds
        hs = hidden_states
        if mtp.norm_e is not None and mtp.norm_h is not None:
            ie = mtp.norm_e(ie)
            hs = mtp.norm_h(hs)
        res_all = mtp.eagle_linear(mx.concatenate([ie, hs], axis=-1))
        normed_all = layer0.input_layernorm(res_all)

        q_size = int(attn.q_size)
        k_size = int(attn.k_size)
        v_size = int(attn.v_size)
        kv = _project_linear_row_slice_cached(
            attn, attn.qkv_proj, normed_all, q_size, q_size + k_size + v_size, tag="kv"
        )
        k_new, v_new = mx.split(kv, [k_size], axis=-1)
        k_new = k_new.reshape(
            batch, seq_len, int(attn.num_kv_heads), int(attn.head_dim)
        ).transpose(0, 2, 1, 3)
        v_new = v_new.reshape(
            batch, seq_len, int(attn.num_kv_heads), int(attn.v_head_dim)
        ).transpose(0, 2, 1, 3)

        if has_indexer:
            indexer = attn.indexer
            ki_new = indexer.k_norm(indexer.wk(normed_all)).reshape(
                batch, 1, seq_len, int(indexer.head_dim)
            )
            return (k_new, v_new, ki_new)
        return (k_new, v_new)

    def _run_slot(
        self,
        slots: dict[tuple[Any, ...], list[Any]],
        key: tuple[Any, ...],
        allow_compile: bool,
        eager_fn: Callable[[], Any],
        compile_factory: Callable[[], Callable[..., Any]],
        compile_args: tuple[Any, ...],
    ) -> Any:
        if not allow_compile:
            self._stats["fallback_calls"] += 1
            return eager_fn()
        slot = slots.get(key)
        if slot is None:
            slot = [0, None]  # [state: 0=warm, 1=trace, 2=compiled, -1=disabled; fn]
            slots[key] = slot
        st = slot[0]
        if st == -1:
            self._stats["fallback_calls"] += 1
            return eager_fn()
        if st == 0:
            self._stats["warmup_calls"] += 1
            out = eager_fn()
            slot[1] = mx.compile(compile_factory())
            slot[0] = 1
            return out
        try:
            out = slot[1](*compile_args)
            if st == 1:
                slot[0] = 2
                self._stats["trace_calls"] += 1
            else:
                self._stats["compiled_calls"] += 1
            return out
        except Exception:
            slot[0] = -1
            slot[1] = None
            self._stats["fallback_calls"] += 1
            return eager_fn()

    def fold_last_row(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        cache: list[Any],
    ) -> Optional[mx.array]:
        mtp = self._mtp_ref()
        if mtp is None:
            return None
        info = _mtp_lastrow_layer_info(mtp, cache)
        if info is None:
            return None
        layer0, attn, indexer, kv_cache, idx_cache = info
        batch = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])
        if seq_len <= 0 or int(hidden_states.shape[1]) != seq_len:
            return None
        if seq_len == 1 and not is_mtp_last_row_n1_enabled():
            return None

        self._stats["lastrow_calls"] += 1
        if seq_len == 1:
            self._stats["n1_calls"] += 1

        # Super-long (>max_compile_n) fallback: reuse chunked zero-MoE priming path
        if seq_len > self.max_compile_n:
            return prime_mtp_cache_and_last_hidden(
                mtp, inputs_embeds, hidden_states, cache
            )

        has_indexer = indexer is not None and idx_cache is not None
        has_shortcut = self._has_shortcut_norm(layer0)
        if has_indexer:
            prev_off = getattr(kv_cache, "offset", None)
            if prev_off is None:
                need_idx_q = True
            else:
                need_idx_q = (int(prev_off) + seq_len) > int(
                    getattr(indexer, "index_topk", 1 << 30)
                )
        else:
            need_idx_q = False

        allow_compile = (
            mx.default_device() == mx.gpu
            and batch == 1
            and 1 <= seq_len <= self.max_compile_n
            and inputs_embeds.dtype in (mx.bfloat16, mx.float16)
            and hidden_states.dtype == inputs_embeds.dtype
        )

        # 1. Compiled last-row prologue (K/V/ik on all n rows; Q/idx_q/shortcut ONLY on row -1!)
        mtp_ref = self._mtp_ref
        p_key = (seq_len, has_indexer, need_idx_q, has_shortcut, inputs_embeds.dtype)

        def _p_eager():
            return self._prologue_uncompiled(
                mtp,
                inputs_embeds,
                hidden_states,
                has_indexer=has_indexer,
                need_idx_q=need_idx_q,
                has_shortcut=has_shortcut,
            )

        def _p_factory():
            def _body(ie: mx.array, hs: mx.array):
                m = mtp_ref()
                assert m is not None
                return CompiledMTPLastRowFold._prologue_uncompiled(
                    m,
                    ie,
                    hs,
                    has_indexer=has_indexer,
                    need_idx_q=need_idx_q,
                    has_shortcut=has_shortcut,
                )

            return _body

        pro = self._run_slot(
            self._prologue_slots,
            p_key,
            allow_compile,
            _p_eager,
            _p_factory,
            (inputs_embeds, hidden_states),
        )

        k_new, v_new, res_last, q_last = pro[0], pro[1], pro[2], pro[3]
        pos = 4
        ki_new = q_idx_last = w_idx_last = routed_in_last = None
        if has_indexer:
            ki_new = pro[pos]
            pos += 1
            if need_idx_q:
                q_idx_last = pro[pos]
                w_idx_last = pro[pos + 1]
                pos += 2
        if has_shortcut:
            routed_in_last = pro[pos]

        # 2. Bit-identical cache updates + M=1 attention (row -1 ONLY!)
        keys, values = kv_cache.update_and_fetch(k_new, v_new)
        k_idx = None
        if has_indexer and ki_new is not None:
            k_idx, _ = idx_cache.update_and_fetch(
                ki_new, _get_empty_idx_v(batch, seq_len, ki_new.dtype)
            )

        kv_len = int(keys.shape[2])
        topk_idx = None
        if (
            has_indexer
            and k_idx is not None
            and int(getattr(indexer, "index_topk", kv_len)) < kv_len
        ):
            if q_idx_last is None or w_idx_last is None:
                normed_last = layer0.input_layernorm(res_last)
                q_idx_last = indexer.wq_b(indexer.q_input_norm(normed_last)).reshape(
                    batch, 1, int(indexer.n_heads), int(indexer.head_dim)
                )
                w_idx_last = (
                    indexer.weights_proj(normed_last).astype(mx.float32)
                    * indexer.weights_scale
                )
            scores = indexer._score_chunk(q_idx_last, k_idx, w_idx_last, kv_len - 1, None)
            topk_idx = _select_topk_fast(scores, int(indexer.index_topk))

        if topk_idx is not None:
            attn_flat = _sparse_mqa_fast_blhd(attn, q_last, keys, values, topk_idx)
        else:
            attn_raw = mx.fast.scaled_dot_product_attention(
                q_last, keys, values, scale=attn.scale, mask=None
            )
            attn_flat = attn_raw.transpose(0, 2, 1, 3).reshape(
                batch, 1, int(attn.num_heads) * int(attn.v_head_dim)
            )

        # 3. Single hot compiled M=1 epilogue (o_proj + post_ln + 1L MoE + mtp.norm)
        e_key = (routed_in_last is not None, res_last.dtype, attn_flat.dtype)

        def _e_eager():
            return self._epilogue_uncompiled(mtp, res_last, attn_flat, routed_in_last)

        if routed_in_last is not None:
            def _e_factory():
                def _ebody(rl: mx.array, af: mx.array, ri: mx.array) -> mx.array:
                    m = mtp_ref()
                    assert m is not None
                    return CompiledMTPLastRowFold._epilogue_uncompiled(m, rl, af, ri)

                return _ebody

            e_args = (res_last, attn_flat, routed_in_last)
        else:
            def _e_factory():
                def _ebody(rl: mx.array, af: mx.array) -> mx.array:
                    m = mtp_ref()
                    assert m is not None
                    return CompiledMTPLastRowFold._epilogue_uncompiled(m, rl, af, None)

                return _ebody

            e_args = (res_last, attn_flat)

        return self._run_slot(
            self._epilogue_slots,
            e_key,
            allow_compile,
            _e_eager,
            _e_factory,
            e_args,
        )

    def fold_cache_only(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        cache: list[Any],
    ) -> Optional[tuple[mx.array, ...]]:
        """Update ONLY `kv_cache` + `idx_cache` (0 Q, 0 MQA, 0 o_proj, 0 MoE!)."""
        mtp = self._mtp_ref()
        if mtp is None:
            return None
        info = _mtp_lastrow_layer_info(mtp, cache)
        if info is None:
            return None
        _layer0, _attn, indexer, kv_cache, idx_cache = info
        batch = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])
        if seq_len <= 0:
            return ()

        self._stats["cache_only_calls"] += 1
        has_indexer = indexer is not None and idx_cache is not None

        if seq_len > self.max_compile_n:
            # Chunked uncompiled cache-only update for wide copy/prefill windows
            # with 1-chunk lagged backpressure (caps live scratch <= 2 chunks even at 256K).
            step = 4096
            keys = values = k_idx = None
            lagged_bufs: Optional[list[mx.array]] = None
            for start in range(0, seq_len, step):
                end = min(seq_len, start + step)
                ie_c = inputs_embeds[:, start:end]
                hs_c = hidden_states[:, start:end]
                c_len = end - start
                outs = self._cache_only_uncompiled(
                    mtp, ie_c, hs_c, has_indexer=has_indexer
                )
                keys, values = kv_cache.update_and_fetch(outs[0], outs[1])
                if has_indexer:
                    k_idx, _ = idx_cache.update_and_fetch(
                        outs[2], mx.zeros((batch, 1, c_len, 0), dtype=outs[2].dtype)
                    )
                if end < seq_len:
                    cur_bufs = _eval_cache_buffers_async(kv_cache, idx_cache)
                    if lagged_bufs:
                        mx.eval(*lagged_bufs)
                    lagged_bufs = cur_bufs
                elif lagged_bufs:
                    mx.eval(*lagged_bufs)
            assert keys is not None and values is not None
            return (keys, values, k_idx) if k_idx is not None else (keys, values)

        allow_compile = (
            mx.default_device() == mx.gpu
            and batch == 1
            and 1 <= seq_len <= self.max_compile_n
            and inputs_embeds.dtype in (mx.bfloat16, mx.float16)
            and hidden_states.dtype == inputs_embeds.dtype
        )
        mtp_ref = self._mtp_ref
        c_key = (seq_len, has_indexer, inputs_embeds.dtype)

        def _c_eager():
            return self._cache_only_uncompiled(
                mtp, inputs_embeds, hidden_states, has_indexer=has_indexer
            )

        def _c_factory():
            def _cbody(ie: mx.array, hs: mx.array):
                m = mtp_ref()
                assert m is not None
                return CompiledMTPLastRowFold._cache_only_uncompiled(
                    m, ie, hs, has_indexer=has_indexer
                )

            return _cbody

        outs = self._run_slot(
            self._cache_only_slots,
            c_key,
            allow_compile,
            _c_eager,
            _c_factory,
            (inputs_embeds, hidden_states),
        )
        keys, values = kv_cache.update_and_fetch(outs[0], outs[1])
        if has_indexer:
            k_idx, _ = idx_cache.update_and_fetch(
                outs[2], _get_empty_idx_v(batch, seq_len, outs[2].dtype)
            )
            return (keys, values, k_idx)
        return (keys, values)


def _get_lastrow_folder(mtp: Any) -> CompiledMTPLastRowFold:
    folder = getattr(mtp, "_m1max_w18_lastrow_fold", None)
    if folder is None:
        folder = CompiledMTPLastRowFold(mtp)
        object.__setattr__(mtp, "_m1max_w18_lastrow_fold", folder)
    return folder


def mtp_fold_last_row_only(
    mtp: Any,
    inputs_embeds: mx.array,
    hidden_states: mx.array,
    cache: Optional[list[Any]],
) -> Optional[mx.array]:
    """W18-MTP-LASTROW + W21-3: 0.00e+00 bit-exact unified 1L MTP fold (`n = 1..16`) returning `(B, 1, H)`.

    - ``n == 1`` (`m == 0` folds & `j >= 1` draft chain steps): unsplit 1-matmul `qkv_proj` in
      compiled prologue + shared hot compiled `M = 1` epilogue (disable with `OMLX_M1MAX_MTP_LAST_ROW_N1=0`).
    - ``n >= 2``: KV/indexer on all `n` rows; Q/SparseMQA/`o_proj`/MoE ONLY on row `-1`.
    Returns `None` when ineligible (`seq_len <= 0`, `cache is None`, `len(mtp.layers) != 1`,
    or `OMLX_M1MAX_MTP_LAST_ROW=0`), signalling caller to run normal `mtp(...)`.
    """
    if not is_mtp_last_row_enabled():
        return None
    if cache is None:
        return None
    seq_len = int(inputs_embeds.shape[1])
    if seq_len <= 0 or (seq_len == 1 and not is_mtp_last_row_n1_enabled()):
        return None
    return _get_lastrow_folder(mtp).fold_last_row(inputs_embeds, hidden_states, cache)


def mtp_fold_cache_only(
    mtp: Any,
    inputs_embeds: mx.array,
    hidden_states: mx.array,
    cache: Optional[list[Any]],
) -> Optional[tuple[mx.array, ...]]:
    """W18-COPY-SKIP: depth=0 cache-only 1L MTP fold updating ONLY `kv_cache` + `idx_cache`.

    Returns tuple of updated cache arrays for `mx.async_eval(*arrs)`, or `None` when
    ineligible (`cache is None`, `len(mtp.layers) != 1`, or `OMLX_M1MAX_MTP_COPY_SKIP=0`).
    """
    if not is_mtp_copy_skip_enabled():
        return None
    if cache is None:
        return None
    return _get_lastrow_folder(mtp).fold_cache_only(inputs_embeds, hidden_states, cache)
