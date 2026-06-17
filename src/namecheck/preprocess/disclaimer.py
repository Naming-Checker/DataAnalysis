from __future__ import annotations

import re
from dataclasses import dataclass

from namecheck.preprocess.extract import ANY_QUOTED
from namecheck.preprocess.text import normalize, remove_digits, remove_tokens
from namecheck.preprocess.wordlists import legal_form_tokens

_KEEP_ALL_BUT = re.compile(r"все\s+слов\w*\s*,?\s*кроме", re.I)


@dataclass
class DisclaimerRule:
    mode: str  # "remove" | "keep_only" | "none"
    tokens: frozenset[str] = frozenset()


def prepare_disclaimer(disclaimer_raw: str | None) -> DisclaimerRule:
    if not disclaimer_raw or not disclaimer_raw.strip():
        return DisclaimerRule("none")

    if _KEEP_ALL_BUT.search(disclaimer_raw):
        kept = [normalize(q) for q in ANY_QUOTED.findall(disclaimer_raw)]
        toks = frozenset(t for q in kept for t in q.split())
        return DisclaimerRule("keep_only", toks) if toks else DisclaimerRule("none")

    norm = remove_tokens(remove_digits(normalize(disclaimer_raw)), legal_form_tokens())
    toks = frozenset(norm.split())

    return DisclaimerRule("remove", toks) if toks else DisclaimerRule("none")


def subtract_disclaimer(text: str, rule: DisclaimerRule) -> tuple[str, str | None]:
    if rule.mode == "none" or not text:
        return text, None

    tokens = text.split()
    if rule.mode == "keep_only":
        kept = [t for t in tokens if t in rule.tokens]
    else:
        kept = [t for t in tokens if t not in rule.tokens]

    if not kept:
        return text, "disclaimer_emptied"

    if len(kept) != len(tokens):
        return " ".join(kept), "disclaimer_applied"

    return text, None
