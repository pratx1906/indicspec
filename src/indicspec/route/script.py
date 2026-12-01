"""Which language a request is in, from the script its letters are written in (D-040).

Indian languages each have their own script (Devanagari for Hindi, Marathi and others), so the
script identifies the language well enough to pick a backend. Text with too few Indian-script
letters is treated as English (Latin script or none).
"""

from __future__ import annotations

# Unicode blocks of the main Indian scripts, mapped to a language code.
BLOCKS: tuple[tuple[int, int, str], ...] = (
    (0x0900, 0x097F, "hi"),  # Devanagari (Hindi, Marathi, Nepali...)
    (0x0980, 0x09FF, "bn"),  # Bengali-Assamese
    (0x0A00, 0x0A7F, "pa"),  # Gurmukhi
    (0x0A80, 0x0AFF, "gu"),  # Gujarati
    (0x0B00, 0x0B7F, "or"),  # Odia
    (0x0B80, 0x0BFF, "ta"),  # Tamil
    (0x0C00, 0x0C7F, "te"),  # Telugu
    (0x0C80, 0x0CFF, "kn"),  # Kannada
    (0x0D00, 0x0D7F, "ml"),  # Malayalam
)


def detect_lang(text: str, min_share: float = 0.2) -> str:
    """Code of the dominant Indian script, or "en" if under ``min_share`` of the letters."""
    counts: dict[str, int] = {}
    letters = 0
    for ch in text:
        if not ch.isalpha() and not (0x0900 <= ord(ch) <= 0x0D7F):
            continue  # Indian-script vowel signs are not isalpha() but belong to the word
        letters += 1
        o = ord(ch)
        if o < 0x0900 or o > 0x0D7F:
            continue
        for lo, hi, code in BLOCKS:
            if lo <= o <= hi:
                counts[code] = counts.get(code, 0) + 1
                break
    if not counts or letters == 0:
        return "en"
    code, n = max(counts.items(), key=lambda kv: kv[1])
    return code if n / letters >= min_share else "en"


def request_text(body: dict) -> str:
    """The user-visible text of an OpenAI-style chat or completions request body."""
    parts: list[str] = []
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [p.get("text", "") for p in c if isinstance(p, dict)]
    p = body.get("prompt")
    if isinstance(p, str):
        parts.append(p)
    elif isinstance(p, list) and p and isinstance(p[0], str):
        parts += p
    return "\n".join(parts)
