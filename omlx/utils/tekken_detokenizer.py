# SPDX-License-Identifier: Apache-2.0
"""O(1) streaming detokenizer for Mistral Tekken (v15 / ByteLevel BPE).

Replaces ``mlx_lm.tokenizer_utils.NaiveStreamingDetokenizer`` (which is O(N^2)
over the longest line because it re-decodes every token since the last newline
on every step) and avoids two bugs in ``mlx_lm.BPEStreamingDetokenizer``:
  1. ``_maybe_trim_space`` strips a leading space on the first emitted token,
     whereas Tekken (``add_prefix_space=False``) preserves leading spaces.
  2. ``_decode_bytes`` checks ``if byte_decoder.get(c, False):`` which treats
     byte ``0x00`` as falsy, and ``finalize()`` raises ``KeyError`` if an
     unflushed special token character is outside ``byte_decoder``.

All vocabulary byte tables are immutable tuples shared across requests via
``copy.copy(prototype); det.reset()`` (~1 us per request). Per-token decoding
uses CPython's C incremental UTF-8 decoder (W3C maximal-subpart U+FFFD rule,
matching Rust ``tokenizers`` / ``TokenizersBackend.decode`` byte-for-byte).
"""

from __future__ import annotations

import base64
import codecs
import json
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


@lru_cache(maxsize=1)
def _unicode_to_bytes() -> dict[str, int]:
    return {v: k for k, v in _bytes_to_unicode().items()}


def _byte_level_piece_to_bytes(piece: str, u2b: dict[str, int]) -> bytes:
    """Decode a GPT-2 ByteLevel string piece to exact raw bytes (preserving 0x00)."""
    out = bytearray()
    for ch in piece:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


class _ByteLevelTokenMapProxy:
    """Zero-copy O(1) ``tokenmap`` view compatible with ``omlx.scheduler._token_bytes``.

    ``scheduler._token_bytes`` treats ``bytes`` entries as SentencePiece and
    rewrites U+2581 (``▁``) to ASCII space, while ``str`` entries are decoded
    through GPT-2 ``_byte_decoder()``. Returning GPT-2 byte-level ``str`` for
    regular Tekken tokens (and literal ``str`` for special tokens) keeps
    ``_token_bytes`` exact for every token including ``0x00`` and literal ``▁``.
    """

    __slots__ = ("_token_bytes", "_special_strs", "_b2u")

    def __init__(
        self,
        token_bytes: tuple[bytes, ...],
        special_strs: tuple[str | None, ...],
    ) -> None:
        self._token_bytes = token_bytes
        self._special_strs = special_strs
        self._b2u = _bytes_to_unicode()

    def __len__(self) -> int:
        return len(self._token_bytes)

    def __getitem__(self, token_id: int) -> str:
        sp = self._special_strs[token_id]
        if sp is not None:
            return sp
        b2u = self._b2u
        return "".join(b2u[b] for b in self._token_bytes[token_id])


class TekkenStreamingDetokenizer:
    """Strict O(1)-per-token streaming detokenizer for Mistral Tekken v15.

    Implements the full ``mlx_lm.tokenizer_utils.StreamingDetokenizer``
    interface (``reset``, ``add_token``, ``finalize``, ``text``,
    ``last_segment``, ``tokens``, ``offset``) plus ``copy.copy()`` prototype
    reuse and ``tokenmap`` / ``raw_token_bytes`` compatibility.
    """

    def __init__(
        self,
        token_bytes: tuple[bytes, ...],
        special_strs: tuple[str | None, ...],
        *,
        skip_special_tokens: bool = False,
    ) -> None:
        if len(token_bytes) != len(special_strs):
            raise ValueError(
                f"Mismatched table lengths: {len(token_bytes)} vs {len(special_strs)}"
            )
        self._token_bytes = token_bytes
        self._special_strs = special_strs
        self._vocab_size = len(token_bytes)
        self._skip_special_tokens = bool(skip_special_tokens)
        self.tokenmap = _ByteLevelTokenMapProxy(token_bytes, special_strs)
        self.reset()

    @classmethod
    def from_tekken_json(
        cls,
        tekken_path: str | Path,
        *,
        skip_special_tokens: bool = False,
    ) -> "TekkenStreamingDetokenizer":
        """Build directly from Mistral's ``tekken.json`` (no HF tokenizer walk)."""
        data = json.loads(Path(tekken_path).read_text(encoding="utf-8"))
        cfg = data["config"]
        num_special = int(cfg["default_num_special_tokens"])
        vocab_size = int(cfg["default_vocab_size"])
        inner_vocab_size = vocab_size - num_special

        token_bytes: list[bytes] = [b""] * vocab_size
        special_strs: list[str | None] = [None] * vocab_size

        raw_specials = list(data.get("special_tokens", ()))
        for idx in range(len(raw_specials), num_special):
            raw_specials.append({"rank": idx, "token_str": f"<SPECIAL_{idx}>"})

        for sp in raw_specials:
            rank = int(sp["rank"])
            if 0 <= rank < vocab_size:
                s = str(sp["token_str"])
                special_strs[rank] = s
                token_bytes[rank] = s.encode("utf-8")

        for item in data["vocab"][:inner_vocab_size]:
            tid = num_special + int(item["rank"])
            if 0 <= tid < vocab_size:
                token_bytes[tid] = base64.b64decode(item["token_bytes"])

        return cls(
            tuple(token_bytes),
            tuple(special_strs),
            skip_special_tokens=skip_special_tokens,
        )

    @classmethod
    def from_hf_tokenizer(
        cls,
        tokenizer: Any,
        *,
        skip_special_tokens: bool = False,
    ) -> "TekkenStreamingDetokenizer":
        """Build from a HF ``PreTrainedTokenizerFast``, ``TokenizersBackend``, or raw ``tokenizers.Tokenizer``."""
        u2b = _unicode_to_bytes()
        vocab: dict[str, int]
        added: dict[int, Any] = {}

        if callable(getattr(tokenizer, "get_vocab", None)):
            vocab = tokenizer.get_vocab()
            added_prop = getattr(tokenizer, "added_tokens_decoder", None)
            if isinstance(added_prop, dict) and added_prop:
                added = {int(k): v for k, v in added_prop.items()}
            else:
                get_added = getattr(tokenizer, "get_added_tokens_decoder", None)
                if callable(get_added):
                    added = {int(k): v for k, v in get_added().items()}
                else:
                    backend = getattr(tokenizer, "backend_tokenizer", None)
                    b_get_added = getattr(backend, "get_added_tokens_decoder", None)
                    if callable(b_get_added):
                        added = {int(k): v for k, v in b_get_added().items()}
        else:
            backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
            doc = json.loads(backend.to_str())
            vocab = {str(k): int(v) for k, v in doc.get("model", {}).get("vocab", {}).items()}
            for item in doc.get("added_tokens", ()):
                added[int(item["id"])] = str(item["content"])

        max_id = max(
            max(vocab.values(), default=-1),
            max(added.keys(), default=-1),
        )
        vocab_size = max(max_id + 1, int(getattr(tokenizer, "vocab_size", 0) or 0))
        token_bytes: list[bytes] = [b""] * vocab_size
        special_strs: list[str | None] = [None] * vocab_size

        for piece, tid in vocab.items():
            if 0 <= tid < vocab_size:
                token_bytes[tid] = _byte_level_piece_to_bytes(piece, u2b)

        for tid, tok_obj in added.items():
            if 0 <= tid < vocab_size:
                content = (
                    tok_obj.content
                    if hasattr(tok_obj, "content")
                    else str(tok_obj)
                )
                special_strs[tid] = content
                token_bytes[tid] = content.encode("utf-8")

        return cls(
            tuple(token_bytes),
            tuple(special_strs),
            skip_special_tokens=skip_special_tokens,
        )

    def reset(self) -> None:
        self.offset: int = 0
        self.tokens: list[int] = []
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._pending: list[str] = []
        self._all_parts: list[str] = []
        self._text_cache: str = ""
        self._text_dirty: bool = False

    def raw_token_bytes(self, token_id: int) -> bytes:
        """Return exact raw UTF-8/byte payload for ``token_id`` in O(1)."""
        tid = int(token_id)
        if 0 <= tid < self._vocab_size:
            return self._token_bytes[tid]
        return b""

    def add_token(self, token: int) -> None:
        tid = int(token)
        self.tokens.append(tid)
        if not (0 <= tid < self._vocab_size):
            return

        sp = self._special_strs[tid]
        if sp is not None:
            # Flush any buffered incomplete UTF-8 bytes before emitting the
            # special token, matching HuggingFace ByteLevel decoder semantics.
            flushed = self._decoder.decode(b"", final=True)
            self._decoder.reset()
            if flushed:
                self._pending.append(flushed)
                self._all_parts.append(flushed)
                self._text_dirty = True
            if sp and not self._skip_special_tokens:
                self._pending.append(sp)
                self._all_parts.append(sp)
                self._text_dirty = True
            return

        raw = self._token_bytes[tid]
        if raw:
            chunk = self._decoder.decode(raw, final=False)
            if chunk:
                self._pending.append(chunk)
                self._all_parts.append(chunk)
                self._text_dirty = True

    def finalize(self) -> None:
        tail = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        if tail:
            self._pending.append(tail)
            self._all_parts.append(tail)
            self._text_dirty = True

    @property
    def last_segment(self) -> str:
        """Return newly decoded text since previous access in strict O(1)."""
        pending = self._pending
        if not pending:
            return ""
        seg = pending[0] if len(pending) == 1 else "".join(pending)
        pending.clear()
        self.offset += len(seg)
        return seg

    @property
    def text(self) -> str:
        """Full decoded text so far (joined lazily only when accessed)."""
        if self._text_dirty:
            self._text_cache = "".join(self._all_parts)
            self._all_parts = [self._text_cache] if self._text_cache else []
            self._text_dirty = False
        return self._text_cache


def find_tekken_json(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> Path | None:
    """Locate ``tekken.json`` from ``model_path`` or ``tokenizer.name_or_path``."""
    candidates: list[str | Path] = []
    if model_path:
        candidates.append(model_path)
    tok_path = getattr(tokenizer, "name_or_path", None)
    if tok_path:
        candidates.append(tok_path)
    for cand in candidates:
        p = Path(cand).expanduser() / "tekken.json"
        if p.is_file():
            return p
    return None


def is_tekken_bytelevel_tokenizer(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> bool:
    """True if ``model_path`` has ``tekken.json`` (Mistral Tekken checkpoint)."""
    return find_tekken_json(tokenizer, model_path) is not None
