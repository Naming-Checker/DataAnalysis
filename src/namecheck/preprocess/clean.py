"""Orchestrates the preprocessing steps into searchable aliases"""

from __future__ import annotations

from namecheck.preprocess.aliases import Alias, CleanResult, split_script_runs
from namecheck.preprocess.disclaimer import (
    DisclaimerRule,
    prepare_disclaimer,
    subtract_disclaimer,
)
from namecheck.preprocess.extract import (
    Extraction,
    extract_names_from_text,
    is_paragraph,
)
from namecheck.preprocess.parse import parse_mark_field
from namecheck.preprocess.text import dedupe, normalize, remove_digits, remove_tokens
from namecheck.preprocess.wordlists import goods_stopword_tokens, legal_form_tokens

__all__ = [
    "clean_record",
    "clean_query",
    "CleanResult",
    "Alias",
    "parse_mark_field",
    "is_paragraph",
    "extract_names_from_text",
    "Extraction",
    "normalize",
    "remove_digits",
    "remove_tokens",
    "legal_form_tokens",
    "goods_stopword_tokens",
    "prepare_disclaimer",
    "subtract_disclaimer",
    "DisclaimerRule",
    "split_script_runs",
]

_MAX_ALIASES = 16


def clean_query(text: str) -> str:
    """Normalize a user query through the same steps as indexed aliases"""
    norm = remove_digits(normalize(text))

    if not norm:
        return ""

    cleaned = remove_tokens(norm, legal_form_tokens()) or norm
    return remove_tokens(cleaned, goods_stopword_tokens()) or cleaned


def clean_record(
    mark_significant: str | None,
    mark_disclaimer: str | None = None,
    mark_description: str | None = None,
    *,
    stopwords: frozenset[str] | None = None,
    legal_forms: frozenset[str] | None = None,
) -> CleanResult:
    """Full preprocessing of one trademark record into searchable aliases"""
    stopwords = goods_stopword_tokens() if stopwords is None else stopwords
    legal_forms = legal_form_tokens() if legal_forms is None else legal_forms
    flags: list[str] = []

    elements = parse_mark_field(mark_significant)
    raw_names: list[tuple[str, str]] = []
    plain = [el for el in elements if not is_paragraph(el)]

    if len(plain) == len(elements) and 2 <= len(elements) <= 6:
        raw_names.append((" ".join(elements), "main"))
        raw_names.extend((el, "variant") for el in elements)
    else:
        for i, el in enumerate(elements):
            if is_paragraph(el):
                ext = extract_names_from_text(el)
                flags.append(f"extracted:{ext.method}")
                raw_names.extend((nm, "extracted") for nm in ext.names)
            else:
                raw_names.append((el, "main" if i == 0 else "variant"))

    if not raw_names and mark_description:
        # mark_significant=[""] but the description names it
        ext = extract_names_from_text(mark_description, allow_clause_fallback=False)

        if not ext.names and len(mark_description.strip()) <= 60:
            ext = Extraction([mark_description.strip()], "short_description")
        if ext.names:
            flags.append(f"desc_fallback:{ext.method}")
            raw_names.extend((nm, "desc") for nm in ext.names)

    if not raw_names:
        flags.append("no_name")
        return CleanResult([], "", dedupe(flags))

    display_name = raw_names[0][0]
    rule = prepare_disclaimer(mark_disclaimer)

    aliases: list[Alias] = []
    for raw, kind in raw_names:
        norm = remove_digits(normalize(raw))
        if not norm:
            flags.append("emptied_by_digits")
            continue

        cleaned = remove_tokens(norm, legal_forms)
        if not cleaned:
            flags.append("legal_form_only")
            cleaned = norm  # never-empty guard

        cleaned, d_flag = subtract_disclaimer(cleaned, rule)
        if d_flag:
            flags.append(d_flag)

        after_stop = remove_tokens(cleaned, stopwords)
        if not after_stop:
            flags.append("generic_only")
            after_stop = cleaned

        aliases.append(Alias(after_stop, kind))
        for run_text, run_kind in split_script_runs(after_stop):
            aliases.append(Alias(run_text, run_kind))

    seen: set[str] = set()
    unique: list[Alias] = []

    for a in aliases:
        if len(a.text.replace(" ", "")) < 2:  # single-char aliases are noise
            continue
        if a.text not in seen:
            seen.add(a.text)
            unique.append(a)

    if len(unique) > _MAX_ALIASES:
        flags.append("alias_cap")
        unique = unique[:_MAX_ALIASES]

    return CleanResult(unique, display_name, dedupe(flags))
