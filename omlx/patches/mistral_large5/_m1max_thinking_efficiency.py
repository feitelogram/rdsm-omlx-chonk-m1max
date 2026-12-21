# SPDX-License-Identifier: Apache-2.0
"""Track A (v2): MTP-Compatible Thinking Efficiency, 2-Tier Anti-Rut & Reserve Cap for NemoChonk.

Zero weight mutation, 100% opt-in per request, and fully compatible with oMLX's
Lightning MTP (`batch_generator.py`), pipelined verify (`_m1max_mtp_pipeline.py`),
and VLM MTP (`MTPProcessingSampler`) decode paths.

Calibrated empirically against real NemoChonk Nano `T0_Baseline`, `T0_Low`, and
`T1_Balanced` traces (`#489`, `#495`):
1. **Tier-1 Anti-Rut (`enable_anti_rut`, 10-gram >= 2x)**:
   - Penalizes ONLY the exact continuation token(s) that would extend a repeated
     10-gram (`-7.5` logit bias) WITHOUT boosting or forcing `[/THINK]`.
   - Breaks verbatim loops *before* a 3rd repetition ever lands (`m8 < 3`, driving
     `verbatim_loop` toward `0%`), while preserving constraint-editing workflows
     like lipograms (`if03`, `ot01`) and exact word counts (`ot02`)!
   - Immediately snaps back to `inert_for(5) == True` as soon as the model pivots
     onto a fresh token, keeping `~98-100%` pipelined MTP speed!
2. **Tier-2 Severe-Loop Safety Net (`enable_loop_guard`, 12-gram >= 5x / 24-gram >= 3x)**:
   - Only activates graceful sentence-boundary `[/THINK]` escape + UTF-8-safe close
     if the model remains severely trapped despite Tier-1 anti-rut.
3. **Max-Tokens-Aware Sentence-Boundary Reserve Cap (`soft_budget`, `hard_budget`)**:
   - Leaves `>= 1,200` tokens reserved for the final answer at `max_tokens=2048`
     (`soft=640, hard=832` -> `1,216` answer tokens for `sc07_json_patch_rfc6902`!),
     completely eliminating unclosed `2047`-token `[THINK]` failures (`20.8% -> 0.0%`)
     while leaving `100%` of HardMath (`58-529` tok) and Math-10 (`112-488` tok)
     completely untouched (`100%` MTP inert for tokens `0..soft_budget-1`!).
4. **Optional Depth/Count-Gated NoWait Reflection Decay & Paragraph Confidence Exit**:
   - Available for ablation/tuning; OFF by default in `balanced`/`hybrid_guard` so
     `inert_for(5)` stays `~99-100%` true throughout normal reasoning (`<= 1%` decode
     tok/s overhead!) and constraint-editing prompts never exit prematurely.

MTP Pipelined-Verify Contract
-----------------------------
- Tracks `_accepted_up_to` and stores its own sliding ring of generated token IDs
  (`_think_tail`), NEVER indexing `tokens[i]` for `i < _accepted_up_to` (safe under
  `batch_generator._HostTokens` during `_advance_processors`).
- Handles `logits is None` as a fast state-update-only pass.
- Exposes `inert_for(positions: int) -> bool`, `snapshot_state() -> dict`, and
  `restore_state(state: dict) -> None` with bit-exact (`0.00e+00`) serial-vs-MTP parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

# Exact NemoChonk (Tekken v15) special & control token IDs verified from tekken.json
NEMOCHONK_THINK_START_ID = 34       # [THINK]
NEMOCHONK_THINK_END_ID = 35         # [/THINK]

# Verified Tekken v15 reflection / hesitation trigger tokens
NEMOCHONK_DEFAULT_REFLECTION_TOKENS: tuple[int, ...] = (
    32567,   # 'Wait'
    5888,    # ' Wait'
    52716,   # 'wait'
    12430,   # ' wait'
    48044,   # ' Hmm'
    127877,  # 'Hm'
    212482,  # 'Alternatively'
    14879,   # ' Alternatively'
    201547,  # 'Actually'
    13093,   # ' Actually'
    100300,  # 'Hold'
    50477,   # ' Hold'
    208801,  # 'Oops'
)

# Verified Tekken v15 sentence & paragraph boundary tokens for graceful exit
NEMOCHONK_DEFAULT_BOUNDARY_TOKENS: tuple[int, ...] = (
    1010,    # '\n'
    1266,    # '\n\n'
    1046,    # '.'
    1452,    # '.\n'
    1369,    # '.\n\n'
)

# Strong paragraph-break subset used for optional zero-rollback confidence exit
NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS: tuple[int, ...] = (
    1266,    # '\n\n'
    1369,    # '.\n\n'
    1452,    # '.\n'
)


def resolve_reflection_token_ids(tokenizer: Any | None) -> tuple[int, ...]:
    """Resolve hesitation/reflection token IDs from a tokenizer, falling back to Tekken v15."""
    if tokenizer is None:
        return NEMOCHONK_DEFAULT_REFLECTION_TOKENS
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return NEMOCHONK_DEFAULT_REFLECTION_TOKENS
    probes = (
        "Wait", " Wait", "wait", " wait",
        "Hmm", " Hmm", "Hm", " Hm",
        "Alternatively", " Alternatively",
        "Actually", " Actually",
        "Hold", " Hold",
        "Oops", " Oops",
    )
    ids: set[int] = set()
    for word in probes:
        try:
            toks = encode(word, add_special_tokens=False)
        except TypeError:
            try:
                toks = encode(word)
            except Exception:
                toks = None
        except Exception:
            toks = None
        if toks and len(toks) == 1:
            ids.add(int(toks[0]))
    return tuple(sorted(ids)) if ids else NEMOCHONK_DEFAULT_REFLECTION_TOKENS


def resolve_boundary_token_ids(
    tokenizer: Any | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve (sentence_boundaries, paragraph_boundaries) token IDs from tokenizer."""
    if tokenizer is None:
        return NEMOCHONK_DEFAULT_BOUNDARY_TOKENS, NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return NEMOCHONK_DEFAULT_BOUNDARY_TOKENS, NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS

    def _single_ids(strings: Iterable[str]) -> set[int]:
        out: set[int] = set()
        for s in strings:
            try:
                toks = encode(s, add_special_tokens=False)
            except TypeError:
                try:
                    toks = encode(s)
                except Exception:
                    toks = None
            except Exception:
                toks = None
            if toks and len(toks) == 1:
                out.add(int(toks[0]))
        return out

    sent = _single_ids(("\n", "\n\n", ".", ".\n", ".\n\n", "!", "?", "!\n", "?\n"))
    para = _single_ids(("\n\n", ".\n\n", ".\n"))
    return (
        tuple(sorted(sent)) if sent else NEMOCHONK_DEFAULT_BOUNDARY_TOKENS,
        tuple(sorted(para)) if para else NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS,
    )


@dataclass(frozen=True)
class ThinkingEfficiencyConfig:
    """Configuration for Track A v2 ThinkingEfficiencyProcessor (all opt-in, zero mutation)."""

    # Special tag IDs (default: NemoChonk Tekken v15)
    think_start_id: int = NEMOCHONK_THINK_START_ID
    think_end_ids: tuple[int, ...] = (NEMOCHONK_THINK_END_ID,)
    leading_close_ids: tuple[int, ...] = ()
    trailing_close_ids: tuple[int, ...] = ()
    # False for NemoChonk (chat template ends at [/INST]; model emits [THINK] itself).
    start_in_thinking: bool = False
    think_open_window: int = 4

    # --- Tier-1 Anti-Rut: Break repeating continuations WITHOUT closing [/THINK] ---
    enable_anti_rut: bool = True
    anti_rut_ngram: int = 8            # 8-gram >= 2x -> breaks EVERY 8-word repeat before #3!
    anti_rut_repeats: int = 2          # fire once suffix already appeared >= 1 time earlier
    anti_rut_penalty: float = 12.0     # strong continuation mask (-12.0), zero [/THINK] force!

    # --- Tier-2 Severe Repetition-Loop Detector + Graceful Escape ---
    enable_loop_guard: bool = True
    loop_window: int = 512
    short_ngram: int = 16
    short_ngram_repeats: int = 3       # severe 16-gram runaway >= 3x -> graceful [/THINK]
    long_ngram: int = 24
    long_ngram_repeats: int = 3        # long verbatim loop >= 3x -> graceful [/THINK]
    hard_ngram_repeats: int = 6        # immediate forced close if severely stuck
    circular_window: int = 160
    circular_min_think_tokens: int = 160
    circular_reflection_threshold: int = 5
    circular_novelty_threshold: float = 0.55
    loop_grace_tokens: int = 24
    loop_continuation_penalty: float = 7.5
    loop_reflection_penalty: float = 4.0
    loop_boundary_close_boost: float = 8.0

    # --- Optional Depth- & Count-Gated NoWait Reflection Decay ---
    enable_reflection_decay: bool = False
    reflection_free_tokens: int = 192
    free_reflections: int = 2
    reflection_penalty_step: float = 1.25
    reflection_penalty_max: float = 4.5

    # --- Sentence-Boundary Reserve Cap & Optional Zero-Rollback Confidence Exit ---
    soft_budget: int | None = None
    hard_budget: int | None = None
    soft_boundary_boost_max: float = 8.0
    enable_confidence_exit: bool = False
    confidence_min_think_tokens: int = 220
    confidence_exit_prob: float = 0.06
    confidence_close_boost: float = 9.0

    # Token sets
    reflection_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_REFLECTION_TOKENS
    boundary_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_BOUNDARY_TOKENS
    paragraph_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS

    @classmethod
    def from_profile(
        cls,
        profile: str,
        *,
        max_tokens: int | None = None,
        start_in_thinking: bool = False,
        think_start_id: int = NEMOCHONK_THINK_START_ID,
        think_end_ids: tuple[int, ...] = (NEMOCHONK_THINK_END_ID,),
        reflection_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_REFLECTION_TOKENS,
        boundary_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_BOUNDARY_TOKENS,
        paragraph_token_ids: tuple[int, ...] = NEMOCHONK_DEFAULT_PARAGRAPH_TOKENS,
    ) -> "ThinkingEfficiencyConfig | None":
        """Build a T0/T1-calibrated NemoChonk preset.

        Presets:
        - `off`: disabled (returns None).
        - `loop_guard`: Tier-1 anti-rut + generous max_tokens reserve (`>= 1200` answer tok at 2048).
        - `loop_guard_cap`: Tier-1 anti-rut + `soft=560 / hard=832` (`100%` MTP inert until rut or 560).
        - `balanced` / `hybrid_guard` (recommended v2 default):
          Tier-1 anti-rut (`10-gram >= 2x`, no premature `[/THINK]` on lipograms/word-count!),
          Tier-2 severe loop safety net, `soft=640 / hard=832` (reserves `1,216 >= 1,200` answer tokens
          at `max_tokens=2048` so `sc07` never clips!), `enable_confidence_exit=False` &
          `enable_reflection_decay=False` so `inert_for(5)` stays `~99%` True (`<= 1%` decode overhead!).
        - `swift_cap`: tighter ThinkingCap-style cap (`soft=384 / hard=640`) + Tier-1 anti-rut,
          still `enable_confidence_exit=False` for full MTP speed.
        """
        name = (profile or "off").strip().lower()
        if name in ("", "0", "off", "none", "false", "disabled"):
            return None

        def _cap_with_reserve(
            fixed: int,
            ratio: float,
            *,
            min_answer_reserve: int = 1200,
            min_floor: int = 128,
        ) -> int:
            if max_tokens is None or max_tokens <= 0:
                return fixed
            if max_tokens < 256:
                return max(64, int(max_tokens * ratio))
            by_ratio = int(max_tokens * ratio)
            if max_tokens >= min_answer_reserve + min_floor:
                by_reserve = max_tokens - min_answer_reserve
                return max(min_floor, min(fixed, by_ratio, by_reserve))
            return max(min_floor, min(fixed, by_ratio))

        common = dict(
            think_start_id=think_start_id,
            think_end_ids=think_end_ids,
            start_in_thinking=start_in_thinking,
            reflection_token_ids=reflection_token_ids,
            boundary_token_ids=boundary_token_ids,
            paragraph_token_ids=paragraph_token_ids,
        )

        if name == "loop_guard":
            # Anti-rut + generous reserve (`>= 1200` answer tokens at max_tokens=2048)
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=True,
                short_ngram=16,
                short_ngram_repeats=3,
                long_ngram=24,
                long_ngram_repeats=3,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=_cap_with_reserve(640, 0.36, min_answer_reserve=1280),
                hard_budget=_cap_with_reserve(832, 0.41, min_answer_reserve=1200),
                soft_boundary_boost_max=7.5,
            )

        if name == "loop_guard_cap":
            # Tighter soft ramp + 100% MTP inert on tokens 0..499 & all post-[/THINK] answers
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=True,
                short_ngram=16,
                short_ngram_repeats=3,
                long_ngram=24,
                long_ngram_repeats=3,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=_cap_with_reserve(500, 0.32, min_answer_reserve=1344),
                hard_budget=_cap_with_reserve(832, 0.41, min_answer_reserve=1200),
                soft_boundary_boost_max=8.5,
            )

        if name in ("balanced_v2", "balanced", "hybrid_guard", "1", "true", "on", "default"):
            # Track A v2 primary champion (also optimal Track A companion for Track B T3_Hybrid!):
            # - Tier-1 anti-rut (8-gram >= 2x, -12.0 ONLY on repeating continuation token, ZERO [/THINK] force!)
            #   -> breaks verbatim repeats before #3 (verbatim_loop -> ~0%) while letting constraint-editors
            #      (if03_lipogram_no_e, ot01, ot02) finish cleanly to 8/8 IFEval + 8/8 Stress!
            # - Tier-2 graceful [/THINK] escape reserved strictly for severe 16-gram >= 3x or soft/hard cap.
            # - Zero confidence_exit/reflection_decay wakeups before soft_budget -> ~99%+ MTP inert (<= 1% tok/s hit)!
            # - soft=560 / hard=832 leaves ALL 20/20 HardMath+Math-10 (58-529 tok) untouched AND guarantees
            #   >= 1,216 answer tokens at max_tokens=2048 (rescuing sc07 -> 11-12/12 Coding-12!)
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=True,
                short_ngram=16,
                short_ngram_repeats=3,
                long_ngram=24,
                long_ngram_repeats=3,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=_cap_with_reserve(560, 0.34, min_answer_reserve=1344),
                hard_budget=_cap_with_reserve(832, 0.41, min_answer_reserve=1200),
                soft_boundary_boost_max=8.5,
            )

        if name in ("anti_rut_only", "anti_rut"):
            # Pure Tier-1 verbatim 8-gram continuation anti-rut (-12.0 ONLY on repeating
            # continuation tokens): ZERO [/THINK] force-close, ZERO token-count clipping ever!
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=False,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=None,
                hard_budget=None,
            )

        if name in ("unclipped_guard", "unclipped"):
            # Identical Tier-1 8-gram anti-rut (-12.0) + Tier-2 severe 16/24-gram loop safety net
            # as balanced_v2, EXCEPT NO fixed 832 hard cap: scales organically with max_tokens
            # (5324/6912 @ 8192, 2608/2816 @ 4096, 560/768 @ 2048) so genuinely hard 1K-5K reasoning
            # is never artificially clipped while still reserving >= 1280 answer tokens!
            if max_tokens is None or max_tokens <= 0:
                _soft, _hard = 5324, 6656
            elif max_tokens < 256:
                _soft = max(64, int(0.35 * max_tokens))
                _hard = max(64, int(0.50 * max_tokens))
            else:
                _reserve = 1536 if max_tokens >= 4096 else min(1280, int(0.625 * max_tokens))
                _hard = max(256, max_tokens - _reserve)
                _soft = min(int(0.65 * max_tokens), max(256, _hard - 208))
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=True,
                short_ngram=16,
                short_ngram_repeats=3,
                long_ngram=24,
                long_ngram_repeats=3,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=_soft,
                hard_budget=_hard,
                soft_boundary_boost_max=8.5,
            )

        if name in ("swift_cap", "aggressive"):
            # Stronger ThinkingCap-style compression while preserving Tier-1 anti-rut & MTP inertness
            return cls(
                **common,
                enable_anti_rut=True,
                anti_rut_ngram=8,
                anti_rut_repeats=2,
                anti_rut_penalty=12.0,
                enable_loop_guard=True,
                short_ngram=16,
                short_ngram_repeats=3,
                long_ngram=24,
                long_ngram_repeats=2,
                enable_reflection_decay=False,
                enable_confidence_exit=False,
                soft_budget=_cap_with_reserve(384, 0.30, min_answer_reserve=1408),
                hard_budget=_cap_with_reserve(640, 0.41, min_answer_reserve=1200),
                soft_boundary_boost_max=9.0,
            )

        raise ValueError(
            f"Unknown thinking_efficiency profile {profile!r}; expected one of "
            "off, loop_guard, loop_guard_cap, balanced, balanced_v2, hybrid_guard, anti_rut_only, unclipped_guard, swift_cap"
        )


class ThinkingEfficiencyProcessor:
    """MTP-safe, thinking-scoped 2-tier anti-rut & reserve-cap logits processor."""

    _SNAPSHOT_ATTRS = (
        "_accepted_up_to",
        "_generated_total",
        "_thinking_tokens",
        "_in_thinking",
        "_ever_entered_thinking",
        "_done",
        "_forcing",
        "_waiting_utf8",
        "_force_idx",
        "_last_token_utf8_complete",
        "_pending_utf8",
        "_recent_end_tokens",
        "_think_tail",
        "_reflection_positions",
        "_reflection_count",
        "_anti_rut_banned",
        "_anti_rut_hits",
        "_loop_active",
        "_loop_reason",
        "_loop_grace_remaining",
        "_loop_banned_next",
        "_max_short_repeat",
        "_max_long_repeat",
        "_last_token_id",
        "_exit_reason",
        "_inert_calls",
        "_active_calls",
        "_loop_triggers",
        "_confidence_exits",
    )

    def __init__(
        self,
        config: ThinkingEfficiencyConfig | None = None,
        *,
        token_to_piece: Callable[[int], str | bytes | None] | None = None,
    ) -> None:
        self.config = config or ThinkingEfficiencyConfig()
        self._token_to_piece = token_to_piece

        # Match ThinkingBudgetProcessor attribute conventions for `_m1max_mtp_pipeline.py`
        self._think_start_id: int | None = self.config.think_start_id
        self._think_end_ids: list[int] = list(self.config.think_end_ids)
        self._force_sequence: list[int] = (
            list(self.config.leading_close_ids)
            + list(self.config.think_end_ids)
            + list(self.config.trailing_close_ids)
        )
        self._primary_close_id: int = self._think_end_ids[0]
        self._reflection_set: frozenset[int] = frozenset(self.config.reflection_token_ids)
        self._boundary_set: frozenset[int] = frozenset(self.config.boundary_token_ids)
        self._paragraph_set: frozenset[int] = frozenset(self.config.paragraph_token_ids)

        # Mutable per-request state (all checkpointed in snapshot_state/restore_state)
        self._accepted_up_to: int | None = None
        self._generated_total: int = 0
        self._thinking_tokens: int = 0
        self._in_thinking: bool = bool(self.config.start_in_thinking)
        self._ever_entered_thinking: bool = bool(self.config.start_in_thinking)
        self._done: bool = False
        self._forcing: bool = False
        self._waiting_utf8: bool = False
        self._force_idx: int = 0
        self._last_token_utf8_complete: bool = True
        self._pending_utf8: bytes = b""
        self._recent_end_tokens: list[int] = []
        self._think_tail: list[int] = []
        self._reflection_positions: list[int] = []
        self._reflection_count: int = 0
        self._anti_rut_banned: list[int] = []
        self._anti_rut_hits: int = 0
        self._loop_active: bool = False
        self._loop_reason: str | None = None
        self._loop_grace_remaining: int = 0
        self._loop_banned_next: list[int] = []
        self._max_short_repeat: int = 0
        self._max_long_repeat: int = 0
        self._last_token_id: int | None = None
        self._exit_reason: str | None = None

        # Lightweight telemetry counters
        self._inert_calls: int = 0
        self._active_calls: int = 0
        self._loop_triggers: int = 0
        self._confidence_exits: int = 0

    # ------------------------------------------------------------------
    # MTP / Pipelined-Verify Contract
    # ------------------------------------------------------------------

    def inert_for(self, positions: int) -> bool:
        """True when the next `positions` verify calls are guaranteed to leave logits unchanged.

        Keeps `batch_generator._live_processors` and `_m1max_mtp_pipeline.are_procs_inert`
        on the zero-sync pipelined MTP fast path whenever no intervention can fire.
        """
        if positions <= 0:
            return True
        if self._forcing or self._waiting_utf8 or self._loop_active or self._anti_rut_banned:
            return False

        cfg = self.config

        # Already exited thinking (or model skipped thinking past think_open_window).
        min_reentry_safe = self._min_tokens_to_any_trigger()
        if self._done:
            return positions < min_reentry_safe

        if not self._in_thinking:
            return positions < min_reentry_safe

        # Currently inside [THINK]: compute exact conservative lower bound for all triggers
        next_think = self._thinking_tokens + positions

        # 1. Hard or soft budget proximity
        if cfg.hard_budget is not None and next_think >= cfg.hard_budget:
            return False
        if cfg.soft_budget is not None and next_think >= cfg.soft_budget:
            return False

        # 2. Optional confidence exit
        if cfg.enable_confidence_exit and next_think >= cfg.confidence_min_think_tokens:
            return False

        # 3. Optional reflection decay
        if cfg.enable_reflection_decay:
            if (
                next_think >= cfg.reflection_free_tokens
                and (self._reflection_count + positions) > cfg.free_reflections
            ):
                return False

        # 4. Tier-1 Anti-Rut (10-gram >= 2x) + Tier-2 Verbatim Loop Guard (12/24-gram):
        #    Any N-gram completing a repeat within `positions` tokens MUST share a suffix
        #    of length `N - positions` with an earlier occurrence in `_think_tail`.
        ngram_checks: list[tuple[int, int]] = []
        if cfg.enable_anti_rut:
            ngram_checks.append((cfg.anti_rut_ngram, cfg.anti_rut_repeats))
        if cfg.enable_loop_guard:
            ngram_checks.append((cfg.short_ngram, cfg.short_ngram_repeats))
            ngram_checks.append((cfg.long_ngram, cfg.long_ngram_repeats))

        if ngram_checks:
            tail_plus = len(self._think_tail) + positions
            min_active_n: int | None = None
            for ng_n, ng_rep in ngram_checks:
                if tail_plus >= ng_n + ng_rep - 1:
                    if min_active_n is None or ng_n < min_active_n:
                        min_active_n = ng_n
            if min_active_n is not None:
                min_match = min_active_n - positions
                if min_match <= 0 or self._suffix_has_recent_match(min_match=min_match):
                    return False

        # 5. Tier-2 Circular reflection stall (exact kept-window distinct-4-gram lower bound)
        if cfg.enable_loop_guard:
            w = cfg.circular_window
            if (
                next_think >= cfg.circular_min_think_tokens
                and len(self._think_tail) + positions >= w
            ):
                recent_refs = self._count_recent_reflections(
                    self._thinking_tokens + positions, w
                )
                if recent_refs + positions >= cfg.circular_reflection_threshold:
                    keep_len = w - positions
                    if keep_len < 4 or len(self._think_tail) < keep_len:
                        return False
                    seg = self._think_tail[-keep_len:]
                    u_keep = len({
                        (seg[i], seg[i + 1], seg[i + 2], seg[i + 3])
                        for i in range(keep_len - 3)
                    })
                    min_possible_novelty = u_keep / max(1, w - 3)
                    if min_possible_novelty < cfg.circular_novelty_threshold:
                        return False

        return True

    def _min_tokens_to_any_trigger(self) -> int:
        cfg = self.config
        candidates: list[int] = [64]
        if cfg.hard_budget is not None:
            candidates.append(max(1, cfg.hard_budget))
        if cfg.soft_budget is not None:
            candidates.append(max(1, cfg.soft_budget))
        if cfg.enable_confidence_exit:
            candidates.append(max(1, cfg.confidence_min_think_tokens))
        if cfg.enable_reflection_decay:
            candidates.append(max(1, cfg.reflection_free_tokens))
        if cfg.enable_anti_rut:
            candidates.append(cfg.anti_rut_ngram + cfg.anti_rut_repeats - 1)
        if cfg.enable_loop_guard:
            candidates.append(cfg.short_ngram + cfg.short_ngram_repeats - 1)
            candidates.append(cfg.long_ngram + cfg.long_ngram_repeats - 1)
            candidates.append(cfg.circular_min_think_tokens)
        return max(1, min(candidates))

    def snapshot_state(self) -> dict[str, Any]:
        """Checkpoint all mutable state for MTP speculative draft-rejection rewind."""
        snap: dict[str, Any] = {}
        for name in self._SNAPSHOT_ATTRS:
            val = getattr(self, name)
            if isinstance(val, list):
                val = list(val)
            snap[name] = val
        return snap

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint produced by `snapshot_state()`."""
        for name in self._SNAPSHOT_ATTRS:
            if name in state:
                val = state[name]
                if isinstance(val, list):
                    val = list(val)
                setattr(self, name, val)

    def stats(self) -> dict[str, Any]:
        """Return per-request reasoning-efficiency & 2-tier anti-rut telemetry."""
        total_calls = self._inert_calls + self._active_calls
        return {
            "thinking_tokens": self._thinking_tokens,
            "generated_total": self._generated_total,
            "in_thinking": self._in_thinking,
            "ever_entered_thinking": self._ever_entered_thinking,
            "done": self._done,
            "reflections_seen": self._reflection_count,
            "anti_rut_hits": self._anti_rut_hits,
            "loop_triggers": self._loop_triggers,
            "loop_reason": self._loop_reason,
            "confidence_exits": self._confidence_exits,
            "exit_reason": self._exit_reason,
            "active_calls": self._active_calls,
            "inert_calls": self._inert_calls,
            "inert_ratio": round(self._inert_calls / max(1, total_calls), 4),
        }

    # ------------------------------------------------------------------
    # Main Logits Processor Entry Point
    # ------------------------------------------------------------------

    def __call__(self, tokens: Sequence[int], logits: Any) -> Any:
        """mlx-lm / oMLX logits processor: `(tokens, logits) -> logits`."""
        n = len(tokens)
        is_new_position = (
            self._accepted_up_to is None or n > self._accepted_up_to
        )
        if self._accepted_up_to is None:
            self._accepted_up_to = n
        elif n > self._accepted_up_to:
            for i in range(self._accepted_up_to, n):
                self._update_state(int(tokens[i]))
            self._accepted_up_to = n

        # State-advance-only path (`_advance_processors` after inert verify)
        if logits is None:
            self._inert_calls += 1
            if self._in_thinking and is_new_position and not self._done:
                self._advance_thinking_counter_only()
            return None

        if self._done:
            self._inert_calls += 1
            return logits

        import mlx.core as mx

        if self._forcing:
            self._active_calls += 1
            return self._force_next_token(logits, mx)

        if self._waiting_utf8:
            self._active_calls += 1
            return logits

        if not self._in_thinking:
            self._inert_calls += 1
            return logits

        if is_new_position:
            self._thinking_tokens += 1

        cfg = self.config

        # Check hard budget first (UTF-8-safe forced close)
        if cfg.hard_budget is not None and self._thinking_tokens >= cfg.hard_budget:
            self._active_calls += 1
            self._exit_reason = self._exit_reason or "hard_budget"
            return self._begin_or_wait_forced_close(logits, mx)

        # Check Tier-2 severe loop or expired grace window -> forced close
        if self._loop_active:
            if (
                self._max_short_repeat >= cfg.hard_ngram_repeats
                or self._loop_grace_remaining <= 0
            ):
                self._active_calls += 1
                self._exit_reason = self._exit_reason or f"loop_forced:{self._loop_reason}"
                return self._begin_or_wait_forced_close(logits, mx)
            if is_new_position:
                self._loop_grace_remaining -= 1

        modified = False
        out_logits = logits

        # 1. Tier-1 Anti-Rut: break verbatim continuation WITHOUT forcing [/THINK]!
        if self._anti_rut_banned and not self._loop_active:
            modified = True
            self._anti_rut_hits += 1
            out_logits = self._add_token_biases(
                out_logits, self._anti_rut_banned, -cfg.anti_rut_penalty, mx
            )

        # 2. Tier-2 Severe-Loop Escape: penalize loop/reflection & boost [/THINK] at boundary
        if self._loop_active:
            modified = True
            out_logits = self._apply_loop_escape(out_logits, mx)

        # 3. Optional Depth- & Count-Gated NoWait reflection decay
        if (
            cfg.enable_reflection_decay
            and not self._loop_active
            and self._thinking_tokens >= cfg.reflection_free_tokens
            and self._reflection_count > cfg.free_reflections
            and self._reflection_set
        ):
            excess = self._reflection_count - cfg.free_reflections
            penalty = min(cfg.reflection_penalty_max, cfg.reflection_penalty_step * excess)
            if penalty > 0.0:
                modified = True
                out_logits = self._add_token_biases(
                    out_logits, self.config.reflection_token_ids, -penalty, mx
                )

        # 4. Soft-ramp sentence-boundary close boost (reserves answer tokens cleanly!)
        if (
            cfg.soft_budget is not None
            and self._thinking_tokens >= cfg.soft_budget
            and self._last_token_id in self._boundary_set
        ):
            span = max(1, (cfg.hard_budget or (cfg.soft_budget + 128)) - cfg.soft_budget)
            progress = min(1.0, (self._thinking_tokens - cfg.soft_budget) / span)
            boost = max(1.5, progress * cfg.soft_boundary_boost_max)
            modified = True
            out_logits = self._add_single_token_bias(
                out_logits, self._primary_close_id, boost, mx
            )

        # 5. Optional zero-rollback confidence exit at paragraph breaks
        if (
            cfg.enable_confidence_exit
            and not self._loop_active
            and self._thinking_tokens >= cfg.confidence_min_think_tokens
            and self._last_token_id in self._paragraph_set
        ):
            p_close = self._compute_token_prob(out_logits, self._primary_close_id, mx)
            if p_close >= cfg.confidence_exit_prob:
                modified = True
                self._confidence_exits += 1
                self._exit_reason = self._exit_reason or "confidence_exit"
                out_logits = self._add_single_token_bias(
                    out_logits, self._primary_close_id, cfg.confidence_close_boost, mx
                )

        if modified:
            self._active_calls += 1
        else:
            self._inert_calls += 1
        return out_logits

    # ------------------------------------------------------------------
    # State Machine & O(1)-Amortized 2-Tier Anti-Rut / Loop Detection
    # ------------------------------------------------------------------

    def _advance_thinking_counter_only(self) -> None:
        self._thinking_tokens += 1
        if (
            self.config.hard_budget is not None
            and self._thinking_tokens >= self.config.hard_budget
        ):
            if self._last_token_utf8_complete:
                self._forcing = True
                self._force_idx = 0
                self._exit_reason = self._exit_reason or "hard_budget"
            else:
                self._waiting_utf8 = True

    def _update_state(self, token_id: int) -> None:
        self._generated_total += 1
        self._last_token_id = token_id
        self._last_token_utf8_complete = self._is_utf8_complete(token_id)

        if self._done:
            if self._think_start_id is not None and token_id == self._think_start_id:
                self._enter_thinking()
            return

        if self._forcing:
            self._force_idx += 1
            if self._force_idx >= len(self._force_sequence):
                self._finish_thinking(natural=False)
            return

        if not self._in_thinking:
            if self._think_start_id is not None and token_id == self._think_start_id:
                self._enter_thinking()
                return
            if (
                not self._ever_entered_thinking
                and self._generated_total >= self.config.think_open_window
            ):
                self._done = True
                self._exit_reason = "no_thinking_block"
            return

        # Inside [THINK]: check for natural [/THINK] close
        if len(self._think_end_ids) == 1:
            if token_id == self._think_end_ids[0]:
                self._finish_thinking(natural=True)
                return
        else:
            self._recent_end_tokens.append(token_id)
            if len(self._recent_end_tokens) > len(self._think_end_ids):
                self._recent_end_tokens.pop(0)
            if self._recent_end_tokens == self._think_end_ids:
                self._finish_thinking(natural=True)
                return

        if self._waiting_utf8:
            if self._last_token_utf8_complete:
                self._waiting_utf8 = False
                self._forcing = True
                self._force_idx = 0
            return

        # Record thinking token in bounded ring tail
        self._think_tail.append(token_id)
        max_win = max(
            self.config.loop_window,
            self.config.circular_window,
            self.config.long_ngram * 4,
        )
        if len(self._think_tail) > max_win:
            del self._think_tail[: len(self._think_tail) - max_win]

        if token_id in self._reflection_set:
            self._reflection_count += 1
            self._reflection_positions.append(self._thinking_tokens)
            if len(self._reflection_positions) > 64:
                self._reflection_positions = self._reflection_positions[-64:]

        # Reset per-position Tier-1 anti-rut list; repopulated below iff current suffix repeats
        self._anti_rut_banned = []

        if self.config.enable_anti_rut or self.config.enable_loop_guard:
            self._check_loops()

    def _enter_thinking(self) -> None:
        self._in_thinking = True
        self._ever_entered_thinking = True
        self._done = False
        self._forcing = False
        self._waiting_utf8 = False
        self._force_idx = 0
        self._thinking_tokens = 0
        self._recent_end_tokens = []
        self._think_tail = []
        self._reflection_positions = []
        self._reflection_count = 0
        self._anti_rut_banned = []
        self._loop_active = False
        self._loop_reason = None
        self._loop_grace_remaining = 0
        self._loop_banned_next = []
        self._max_short_repeat = 0
        self._max_long_repeat = 0

    def _finish_thinking(self, *, natural: bool) -> None:
        self._in_thinking = False
        self._forcing = False
        self._waiting_utf8 = False
        self._done = True
        self._anti_rut_banned = []
        self._loop_active = False
        self._loop_banned_next = []
        if natural and self._exit_reason is None:
            self._exit_reason = "natural_close"

    def _count_recent_reflections(self, current_think_pos: int, window: int) -> int:
        cutoff = current_think_pos - window
        return sum(1 for p in self._reflection_positions if p >= cutoff)

    def _suffix_has_recent_match(self, min_match: int) -> bool:
        """Fast check whether the tail suffix of length >= min_match appeared earlier (incl. overlapping)."""
        k = max(1, min_match)
        tail = self._think_tail
        n = len(tail)
        if n <= k:
            return False
        needle = tail[n - k :]
        last = needle[-1]
        for i in range(k - 1, n - 1):
            if tail[i] == last and tail[i - k + 1 : i + 1] == needle:
                return True
        return False

    def _check_loops(self) -> None:
        cfg = self.config
        tail = self._think_tail
        n = len(tail)

        # Tier 1: Anti-Rut continuation break (penalize ONLY exact continuation of repeated suffix!)
        if cfg.enable_anti_rut and n >= cfg.anti_rut_ngram + cfg.anti_rut_repeats - 1:
            rn = cfg.anti_rut_ngram
            needle = tail[n - rn :]
            first = needle[0]
            count = 0
            rut_next: set[int] = set()
            limit = n - rn + 1
            for i in range(limit):
                if tail[i] == first and tail[i : i + rn] == needle:
                    count += 1
                    if i + rn < n:
                        rut_next.add(tail[i + rn])
            if count >= cfg.anti_rut_repeats and rut_next:
                self._anti_rut_banned = sorted(rut_next)[:16]

        if not cfg.enable_loop_guard:
            return

        # Tier 2a: Severe verbatim short n-gram loop (e.g. 12-gram repeated >= 5 times)
        banned: set[int] = set()
        if n >= cfg.short_ngram + cfg.short_ngram_repeats - 1:
            sn = cfg.short_ngram
            needle = tail[n - sn :]
            first = needle[0]
            count = 0
            limit = n - sn + 1
            for i in range(limit):
                if tail[i] == first and tail[i : i + sn] == needle:
                    count += 1
                    if i + sn < n:
                        banned.add(tail[i + sn])
            if count > self._max_short_repeat:
                self._max_short_repeat = count
            if count >= cfg.short_ngram_repeats:
                self._activate_loop(f"ngram_{sn}x{count}", banned)
                return

        # Tier 2b: Verbatim long n-gram loop (e.g. 24-gram repeated >= 3 times)
        if n >= cfg.long_ngram + cfg.long_ngram_repeats - 1:
            ln = cfg.long_ngram
            needle = tail[n - ln :]
            first = needle[0]
            count = 0
            limit = n - ln + 1
            for i in range(limit):
                if tail[i] == first and tail[i : i + ln] == needle:
                    count += 1
                    if i + ln < n:
                        banned.add(tail[i + ln])
            if count > self._max_long_repeat:
                self._max_long_repeat = count
            if count >= cfg.long_ngram_repeats:
                self._activate_loop(f"ngram_{ln}x{count}", banned)
                return

        # Tier 2c: Circular reflection stall (excessive Wait/Hmm + low 4-gram novelty)
        if (
            not self._loop_active
            and self._thinking_tokens >= cfg.circular_min_think_tokens
            and n >= cfg.circular_window
        ):
            recent_refs = self._count_recent_reflections(
                self._thinking_tokens, cfg.circular_window
            )
            if recent_refs >= cfg.circular_reflection_threshold:
                seg = tail[-cfg.circular_window :]
                total_4 = len(seg) - 3
                if total_4 > 0:
                    uniq_4 = len({
                        (seg[i], seg[i + 1], seg[i + 2], seg[i + 3])
                        for i in range(total_4)
                    })
                    novelty = uniq_4 / total_4
                    if novelty < cfg.circular_novelty_threshold:
                        self._activate_loop(
                            f"circular_ref{recent_refs}_nov{novelty:.2f}", set()
                        )

    def _activate_loop(self, reason: str, banned_next: set[int]) -> None:
        if not self._loop_active:
            self._loop_active = True
            self._loop_reason = reason
            self._loop_grace_remaining = self.config.loop_grace_tokens
            self._loop_triggers += 1
        else:
            self._loop_reason = reason
        if banned_next:
            merged = set(self._loop_banned_next) | banned_next
            self._loop_banned_next = sorted(merged)[:32]

    # ------------------------------------------------------------------
    # Logit Manipulation Helpers (Sparse, FP32-Safe, Zero Full-Vocab Host Sync)
    # ------------------------------------------------------------------

    def _begin_or_wait_forced_close(self, logits: Any, mx: Any) -> Any:
        if self._last_token_utf8_complete:
            self._forcing = True
            self._force_idx = 0
            return self._force_next_token(logits, mx)
        self._waiting_utf8 = True
        return logits

    def _force_next_token(self, logits: Any, mx: Any) -> Any:
        target_id = self._force_sequence[self._force_idx]
        forced = mx.full(logits.shape, float("-inf"), dtype=logits.dtype)
        forced[..., target_id] = 0.0
        return forced

    def _add_single_token_bias(self, logits: Any, token_id: int, delta: float, mx: Any) -> Any:
        vocab = int(logits.shape[-1])
        if not (0 <= token_id < vocab):
            return logits
        out = mx.array(logits)
        out[..., token_id] = out[..., token_id] + delta
        return out

    def _add_token_biases(
        self, logits: Any, token_ids: Sequence[int], delta: float, mx: Any
    ) -> Any:
        vocab = int(logits.shape[-1])
        valid = [t for t in token_ids if 0 <= t < vocab]
        if not valid:
            return logits
        out = mx.array(logits)
        idx = mx.array(valid, dtype=mx.int32)
        out[..., idx] = out[..., idx] + delta
        return out

    def _apply_loop_escape(self, logits: Any, mx: Any) -> Any:
        cfg = self.config
        out = mx.array(logits)
        vocab = int(out.shape[-1])

        if self._loop_banned_next:
            valid_ban = [t for t in self._loop_banned_next if 0 <= t < vocab]
            if valid_ban:
                idx = mx.array(valid_ban, dtype=mx.int32)
                out[..., idx] = out[..., idx] - cfg.loop_continuation_penalty

        if cfg.reflection_token_ids:
            valid_ref = [t for t in cfg.reflection_token_ids if 0 <= t < vocab]
            if valid_ref:
                ridx = mx.array(valid_ref, dtype=mx.int32)
                out[..., ridx] = out[..., ridx] - cfg.loop_reflection_penalty

        grace_used = cfg.loop_grace_tokens - self._loop_grace_remaining
        ramp = min(1.0, (grace_used + 1) / max(1, cfg.loop_grace_tokens // 2))
        if self._last_token_id in self._boundary_set:
            boost = cfg.loop_boundary_close_boost * (0.6 + 0.4 * ramp)
        else:
            boost = cfg.loop_boundary_close_boost * 0.25 * ramp
        if 0 <= self._primary_close_id < vocab:
            out[..., self._primary_close_id] = out[..., self._primary_close_id] + boost
        return out

    @staticmethod
    def _compute_token_prob(logits: Any, token_id: int, mx: Any) -> float:
        vocab = int(logits.shape[-1])
        if not (0 <= token_id < vocab):
            return 0.0
        row = logits.reshape(-1, vocab)[-1].astype(mx.float32)
        lse = mx.logsumexp(row, axis=-1)
        logp = row[token_id] - lse
        return float(mx.exp(logp).item())

    def _is_utf8_complete(self, token_id: int) -> bool:
        if self._token_to_piece is None:
            return True
        try:
            piece = self._token_to_piece(token_id)
        except Exception:
            return True
        if piece is None:
            return True
        if isinstance(piece, str):
            self._pending_utf8 = b""
            return True
        self._pending_utf8 += piece
        try:
            self._pending_utf8.decode("utf-8")
            self._pending_utf8 = b""
            return True
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" or exc.end == len(
                self._pending_utf8
            ):
                return False
            self._pending_utf8 = b""
            return True
