"""Low-level text normalization and small helpers"""

from __future__ import annotations

import re
import unicodedata

CYRILLIC_RANGE = (0x0400, 0x04FF)
_DIGITS = re.compile(r"\d+")


def normalize(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    out: list[str] = []

    for ch in s:
        o = ord(ch)

        if CYRILLIC_RANGE[0] <= o <= CYRILLIC_RANGE[1]:
            out.append(ch)
        elif ch.isascii():
            out.append(ch if ch.isalnum() else " ")
        else:
            base = "".join(
                c
                for c in unicodedata.normalize("NFKD", ch)
                if not unicodedata.combining(c)
            )
            out.extend(c if (c.isascii() and c.isalnum()) else " " for c in base)

    return " ".join("".join(out).split())


def remove_digits(text: str) -> str:
    return " ".join(t for t in (_DIGITS.sub("", tok) for tok in text.split()) if t)


def remove_tokens(text: str, drop: frozenset[str]) -> str:
    return " ".join(t for t in text.split() if t not in drop)


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def script_of(token: str) -> str:
    has_cyr = any(CYRILLIC_RANGE[0] <= ord(c) <= CYRILLIC_RANGE[1] for c in token)
    has_lat = any("a" <= c <= "z" for c in token)

    if has_cyr and not has_lat:
        return "cyr"

    if has_lat and not has_cyr:
        return "lat"

    return "mixed"
