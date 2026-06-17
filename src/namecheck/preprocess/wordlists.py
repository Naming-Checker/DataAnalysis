"""Curated token lists (legal forms, generic goods words) loaded from resources"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources


def _load_token_set(filename: str) -> frozenset[str]:
    ref = resources.files("namecheck.preprocess.resources").joinpath(filename)
    tokens: set[str] = set()
    for line in ref.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().casefold().replace("ё", "е")
        if line:
            tokens.add(line)
    return frozenset(tokens)


@lru_cache(maxsize=None)
def legal_form_tokens() -> frozenset[str]:
    return _load_token_set("legal_forms.txt")


@lru_cache(maxsize=None)
def goods_stopword_tokens() -> frozenset[str]:
    return _load_token_set("stopwords_goods.txt")
