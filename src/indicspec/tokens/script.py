"""Script flag per token id and per context (D-032 script-aware copy drafter).

Flags: 0 = Latin/other/neutral, 1 = Devanagari, 2 = Dravidian (Tamil, Telugu, Kannada, Malayalam).

For byte-level BPE vocabularies (Qwen) a token may hold only part of a character. A token is
flagged by the 3-byte UTF-8 lead pairs it contains: E0 A4/A5 = Devanagari (U+0900-097F);
E0 AE-B5 = Tamil, Telugu, Kannada, Malayalam (U+0B80-0D7F). A token of continuation bytes only
carries no flag. For other vocabularies (SentencePiece, e.g. Gemma) the token string's
characters are checked.

The context's script is the majority flag among the last ``window`` tokens (Devanagari vs
Dravidian), 0 if neither occurs. The engine plug-in and the offline calibration use this same rule.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

OTHER, DEVANAGARI, DRAVIDIAN = 0, 1, 2
GROUPS = ("other", "devanagari", "dravidian")
WINDOW = 8


def bytes_flag(b: bytes) -> int:
    deva = drav = False
    for i in range(len(b) - 1):
        if b[i] == 0xE0:
            nxt = b[i + 1]
            if nxt in (0xA4, 0xA5):
                deva = True
            elif 0xAE <= nxt <= 0xB5:
                drav = True
    if drav:
        return DRAVIDIAN
    return DEVANAGARI if deva else OTHER


def text_flag(s: str) -> int:
    deva = drav = False
    for ch in s:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            deva = True
        elif 0x0B80 <= o <= 0x0D7F:
            drav = True
    if drav:
        return DRAVIDIAN
    return DEVANAGARI if deva else OTHER


def token_scripts(tokenizer_json: Path | str) -> list[int]:
    """Script flag for every token id of a tokenizer.json (index = token id)."""
    from indicspec.tokens.bytelevel import is_bytelevel_string, token_str_to_bytes

    data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    model = data["model"]
    vocab = model["vocab"]
    items: list[tuple[str, int]]
    if isinstance(vocab, dict):
        items = [(tok, int(i)) for tok, i in vocab.items()]
    else:  # Unigram: list of [piece, score]
        items = [(entry[0], i) for i, entry in enumerate(vocab)]
    for t in data.get("added_tokens", []):
        items.append((t["content"], int(t["id"])))
    size = max(i for _, i in items) + 1
    flags = [OTHER] * size
    bytelevel = model.get("type") == "BPE" and all(
        is_bytelevel_string(tok) for tok, _ in items[:2000] if tok
    )
    for tok, i in items:
        if bytelevel and is_bytelevel_string(tok):
            flags[i] = bytes_flag(token_str_to_bytes(tok))
        else:
            flags[i] = text_flag(tok)
    return flags


def context_script(ids: Sequence[int], flags: Sequence[int], window: int = WINDOW) -> int:
    """Majority script among the last ``window`` tokens (ties go to Dravidian)."""
    deva = drav = 0
    for t in ids[-window:]:
        f = flags[t] if 0 <= t < len(flags) else OTHER
        if f == DEVANAGARI:
            deva += 1
        elif f == DRAVIDIAN:
            drav += 1
    if drav == 0 and deva == 0:
        return OTHER
    return DRAVIDIAN if drav >= deva else DEVANAGARI
