# SPDX-License-Identifier: Apache-2.0
"""Wave 2B multi-turn prefix caching helpers: PR #5944 decode_end + [THINK]-aware cacheability.

Provides the exact drop-in logic for ``omlx/scheduler.py`` ensuring:
1. Optional-thinking models like Mistral Large 5 (where prompts end with
   ``[/INST]`` and the model emits Tekken ``[THINK]=34`` in ``output_token_ids``)
   NEVER discard their ``prefill_tail`` snapshot in favor of a stripped
   ``[THINK]`` decode boundary (fixes ``swe_t3 -> swe_t4`` prefix drop
   ``3966 -> 2203``, saving ``-54%`` uncached tokens and ``~10s`` TTFT).
2. Non-thinking turns (``reasoning_effort=low``) and ``preserve_reasoning=True``
   turns capture PR #5944's ``decode_end`` off-grid tail snapshot so the next
   turn reuses 100% of ``prompt + assistant_reply[:-1]`` with ZERO stale-prefix
   corruption.
3. Fixes 5 bugs discovered during audit:
   - CRITICAL (upstream PR #5944): On normal EOS / ``max_tokens`` finishes
     (99% of turns), ``GenerationBatch.next()`` and MTP ``_emit_mtp_responses``
     call ``self.filter(keep)`` BEFORE returning ``responses`` to the scheduler.
     Calling ``batch_generator.extract_cache([uid])`` in
     ``_maybe_capture_decode_end_snapshot`` therefore hits ``uid_not_found``
     100% of the time on EOS / ``max_tokens``! The finished cache is already
     in ``response.prompt_cache`` (``raw_cache``) and must be captured in
     ``_capture_finished_boundary_snapshot`` (Path A), while
     ``_maybe_capture_decode_end_snapshot`` handles scheduler-side stops where
     ``response.prompt_cache is None`` and ``uid`` is still active (Path B).
   - Earlier blueprint checked ``getattr(request, "stop_skips_reasoning", False)``,
     which does not exist on ``Request`` (it lives on ``SamplingParams`` and
     defaults to ``False`` on normal OpenAI requests!).
   - Multi-token ``think_start_ids`` (e.g. ``<think>``) uses exact subsequence
     matching rather than ``out_ids[0] in think_start_ids`` (preventing false
     positives on ``<html>``).
   - ``PR #5944`` ``_maybe_capture_decode_end_snapshot`` and
     ``_capture_finished_boundary_snapshot`` now guard ``skip_cache_store`` and
     subtract ``requeued_output_tokens`` so requeued requests never
     double-count folded tokens.
   - In-flight ``_maybe_capture_boundary_snapshot`` skips unreachable decode
     boundaries past ``prompt_len`` on stripped-``[THINK]`` turns, eliminating
     a wasted GPU stream sync + ``extract_cache`` every ``block_size`` tokens.
"""

from __future__ import annotations

from typing import Any, Collection, Container, Sequence

_TAIL_SNAPSHOT_SOURCE = "prefill_tail"
_DECODE_END_SNAPSHOT_SOURCE = "decode_end"
_TAIL_SNAPSHOT_SOURCES = (_TAIL_SNAPSHOT_SOURCE, _DECODE_END_SNAPSHOT_SOURCE)


def _contains_token_sequence(
    haystack: Sequence[int], needle: Sequence[int], *, max_scan: int = 0
) -> bool:
    """Return True if ``needle`` occurs as a contiguous subsequence in ``haystack``."""
    n = len(needle)
    if n == 0:
        return False
    limit = len(haystack) if max_scan <= 0 else min(len(haystack), max_scan)
    if limit < n:
        return False
    if n == 1:
        target = int(needle[0])
        for i in range(limit):
            if int(haystack[i]) == target:
                return True
        return False
    first = int(needle[0])
    target_tuple = tuple(int(x) for x in needle)
    for i in range(limit - n + 1):
        if int(haystack[i]) == first:
            if tuple(int(haystack[i + j]) for j in range(n)) == target_tuple:
                return True
    return False


def output_tokens_cacheable(
    request: Any,
    think_start_ids: Sequence[int] | None = None,
) -> bool:
    """Return True iff ``request``'s output tokens can prefix-match the next turn.

    - ``preserve_reasoning=True``: caller retains reasoning in chat history -> True.
    - ``needs_think_prefix=True``: prompt ended with ``<think>`` (Qwen/DeepSeek)
      and reasoning is stripped -> False.
    - Optional-thinking models (Mistral Large 5 emitting Tekken ``[THINK]=34`` in
      ``output_token_ids``): when ``think_start_ids`` is provided, return False if
      ``output_token_ids`` contains the think-opener token sequence (single-token
      special id anywhere in output, or multi-token tag at/near start within first
      8 tokens to catch optional leading whitespace without false-matching code
      discussing ``<think>`` late in a reply).
    """
    if bool(getattr(request, "preserve_reasoning", False)):
        return True
    if bool(getattr(request, "needs_think_prefix", False)):
        return False
    if think_start_ids:
        out_ids = getattr(request, "output_token_ids", None) or ()
        if out_ids:
            # Single dedicated special token (e.g. Tekken [THINK]=34): Ernie55
            # parser enters reasoning mode wherever it appears, and OpenAI
            # strips the reasoning block on the next turn.
            # Multi-token tag (e.g. ['<', 'think', '>']): check leading prefix
            # (up to 8 tokens for optional leading whitespace) to avoid false
            # positives when code/prose mentions literal "<think>" mid-reply.
            max_scan = 0 if len(think_start_ids) == 1 else len(think_start_ids) + 8
            if _contains_token_sequence(out_ids, think_start_ids, max_scan=max_scan):
                return False
    return True


def effective_prompt_tokens(request: Any) -> int:
    """Original prompt token length before any requeued output folding."""
    folded = int(getattr(request, "requeued_output_tokens", 0) or 0)
    prompt_ids = getattr(request, "prompt_token_ids", None)
    if prompt_ids is not None:
        return max(0, len(prompt_ids) - folded)
    num_prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
    return max(0, num_prompt - folded)


def effective_decode_total_tokens(request: Any) -> int:
    """Exact total sequence length accounting for requeued folded output tokens.

    Mirrors ``scheduler.py:15513-15516``: when a request was requeued mid-decode,
    ``folded`` output tokens were moved into ``prompt_token_ids``, so
    ``request.num_tokens`` (``num_prompt_tokens + num_output_tokens``) over-counts
    by ``folded``.
    """
    folded = int(getattr(request, "requeued_output_tokens", 0) or 0)
    prompt_ids = getattr(request, "prompt_token_ids", None)
    output_ids = getattr(request, "output_token_ids", None)
    if prompt_ids is not None and output_ids is not None:
        return len(prompt_ids) + max(0, len(output_ids) - folded)
    num_tokens = int(getattr(request, "num_tokens", 0) or 0)
    return max(0, num_tokens - folded)


def first_leaf_cache_offset(cache_obj: Any) -> int | None:
    """Exact mirror of ``omlx/scheduler.py:1556`` ``_first_leaf_cache_offset``."""
    subs = getattr(cache_obj, "caches", None)
    if isinstance(subs, (list, tuple)):
        for sub in subs:
            offset = first_leaf_cache_offset(sub)
            if offset is not None:
                return offset
        return None
    offset = getattr(cache_obj, "offset", None)
    if offset is None:
        return None
    try:
        return int(offset)
    except Exception:
        return None


def decode_end_capture_target(
    request: Any,
    block_size: int,
    think_start_ids: Sequence[int] | None = None,
) -> tuple[int, bool] | None:
    """Return ``(target_tokens, allow_off_grid_tail)`` for a finished request, or None.

    Applies all safety guards shared by Path A (``_capture_finished_boundary_snapshot``
    with ``response.prompt_cache``) and Path B (``_maybe_capture_decode_end_snapshot``
    with live ``uid`` on scheduler-side stops):
    - ``skip_cache_store`` -> None
    - ``specprefill_indices is not None`` -> None
    - ``block_size <= 0`` -> None
    - ``output_tokens_cacheable == True``:
      - ``target_tokens = effective_decode_total_tokens(request)``
      - If non-persistent ``generation_prompt_start`` sits strictly below
        ``target_tokens``: returns None (store stops at ``generation_prompt_start``).
      - ``allow_off_grid_tail = True`` (captures as ``source="decode_end"``).
    - ``output_tokens_cacheable == False`` (e.g. stripped ``[THINK]`` turn):
      - ``target_tokens = effective_prompt_tokens(request)``
      - Only grid-aligned prompt boundaries qualify (``allow_off_grid_tail = False``);
        never captures past ``prompt_len`` so ``prefill_tail`` is preserved intact.
    """
    if block_size <= 0:
        return None
    if getattr(request, "skip_cache_store", False):
        return None
    if getattr(request, "specprefill_indices", None) is not None:
        return None

    cacheable_out = output_tokens_cacheable(request, think_start_ids=think_start_ids)
    if cacheable_out:
        total_tokens = effective_decode_total_tokens(request)
        if total_tokens <= 0:
            return None
        gen_start = int(getattr(request, "generation_prompt_start", 0) or 0)
        if (
            0 < gen_start < total_tokens
            and not bool(getattr(request, "generation_prompt_persists", False))
        ):
            return None
        return total_tokens, True

    prompt_tokens = effective_prompt_tokens(request)
    if prompt_tokens <= 0 or (prompt_tokens % block_size) != 0:
        return None
    return prompt_tokens, False


def match_finished_cache_token_count(
    cache: Sequence[Any],
    target_tokens: int,
    *,
    allow_unfed_finish_token: bool = True,
) -> int | None:
    """Verify every leaf cache offset matches ``target_tokens`` (or ``target_tokens - 1``).

    Returns the verified token count, or ``None`` if cache offsets are missing,
    inconsistent across layers, or skewed (e.g. MTP speculative decode ran ahead
    of the emitted count on an early mid-queue stop).
    """
    if target_tokens <= 0:
        return None
    offsets = [
        offset
        for layer in cache
        if (offset := first_leaf_cache_offset(layer)) is not None
    ]
    if not offsets:
        return None
    first = offsets[0]
    if any(off != first for off in offsets):
        return None
    if first == target_tokens:
        return target_tokens
    if allow_unfed_finish_token and target_tokens > 1 and first == target_tokens - 1:
        return target_tokens - 1
    return None


def should_skip_inflight_boundary_snapshot(
    request: Any,
    total_tokens: int,
    think_start_ids: Sequence[int] | None = None,
) -> bool:
    """Skip unreachable in-flight decode boundary snapshots on stripped-think turns.

    When ``output_tokens_cacheable`` is False, the final store truncates
    ``cacheable_sequence`` to ``prompt_token_ids``. Any in-flight decode boundary
    at ``total_tokens > effective_prompt_tokens(request)`` can never be selected by
    ``select_boundary_terminal``, so skipping it avoids a wasted GPU stream sync
    and ``extract_cache`` every ``block_size`` reasoning tokens.
    """
    prompt_len = effective_prompt_tokens(request)
    if total_tokens > prompt_len and not output_tokens_cacheable(
        request, think_start_ids=think_start_ids
    ):
        return True
    return False


def select_boundary_terminal(
    snapshot_counts: Collection[int],
    total_tokens: int,
    block_size: int,
    *,
    stop_at: int,
    shared_ends: Container[int],
    system_tail: bool,
) -> tuple[int, bool, list[int]] | None:
    """Exact mirror of ``omlx/scheduler.py:2241`` ``select_boundary_terminal``."""
    limit = stop_at if 0 < stop_at < total_tokens else total_tokens
    aligned = sorted(
        tc for tc in snapshot_counts if 0 < tc <= limit and tc % block_size == 0
    )
    tails = [
        tc
        for tc in snapshot_counts
        if 0 < tc <= limit
        and tc % block_size != 0
        and (tc in shared_ends) == system_tail
    ]
    if not aligned and not tails:
        return None
    latest_aligned = aligned[-1] if aligned else 0
    latest_tail = max(tails, default=0)
    if latest_tail > latest_aligned:
        return latest_tail, True, aligned
    return latest_aligned, False, aligned
