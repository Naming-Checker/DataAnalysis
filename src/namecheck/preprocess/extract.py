from __future__ import annotations

import re
from dataclasses import dataclass

from namecheck.preprocess.text import dedupe

_PARAGRAPH_MARKERS = (
    "заявленное обозначение",
    "заявляется",
    "словесное обозначение",
    "словесный элемент",
    "транслитерация",
    "выполнено",
    "выполненное",
    "выполнен ",
    "надпись",
    "обозначение является",
    "представляет собой",
    "в переводе",
    "образованным путем",
    "комбинированное обозначение",
)
_PARAGRAPH_HARD_LEN = 150  # prose without markers is only assumed beyond this length

# ordered name-extraction patterns; group(1) = candidate name
EXTRACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "translit",
        re.compile(
            r"транслитерация[^–—:-]{0,40}[–—:-]\s*[«\"']?([^\n«»\".,;!?]{2,60})", re.I
        ),
    ),
    (
        "declared",
        re.compile(
            r"заявленн\w+\s+обозначени\w+\s*[«\"']([^«»\"'\n]{1,60})[»\"']", re.I
        ),
    ),
    (
        "verbal",
        re.compile(
            r"словесн\w+\s+(?:обозначени|элемент)\w*\s*[«\"']?([A-Za-zА-Яа-яЁё0-9][^\n«»\",.;()]{0,60})",
            re.I,
        ),
    ),
    ("inscription", re.compile(r"надпис\w+\s*[«\"']([^«»\"'\n]{1,60})[»\"']", re.I)),
    (
        "designation_quoted",
        re.compile(r"обозначени\w+\s*[«\"']([^«»\"'\n]{1,60})[»\"']", re.I),
    ),
    (
        "word_of",
        re.compile(
            r"(?:слова|слово)\s+[«\"']?([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё0-9-]{1,40})",
            re.I,
        ),
    ),
]
ANY_QUOTED = re.compile(r"[«\"]([^«»\"\n]{2,40})[»\"]")
_CLAUSE_END = re.compile(r"[.\n;]")


def is_paragraph(text: str) -> bool:
    if len(text) > _PARAGRAPH_HARD_LEN:
        return True

    low = text.casefold()

    return len(text) > 25 and any(m in low for m in _PARAGRAPH_MARKERS)


@dataclass
class Extraction:
    names: list[str]
    method: str


def extract_names_from_text(
    text: str, *, allow_clause_fallback: bool = True
) -> Extraction:
    found: list[str] = []
    methods: list[str] = []

    for name, pat in EXTRACT_PATTERNS:
        for m in pat.finditer(text):
            cand = m.group(1).strip(" \t«»\"'–—:-.")

            if len(cand) >= 3:  # shorter captures are regex shrapnel («…в виде…» → «в»)
                found.append(cand)
                methods.append(name)

    if found:
        return Extraction(dedupe(found)[:4], methods[0])

    quoted = [q.strip() for q in ANY_QUOTED.findall(text)]
    quoted = [q for q in quoted if q and not is_paragraph(q)]

    if quoted:
        return Extraction(dedupe(quoted)[:3], "quoted_fallback")

    if allow_clause_fallback:
        clause = _CLAUSE_END.split(text, 1)[0].strip()

        if 0 < len(clause) <= 60:
            return Extraction([clause], "clause_fallback")

    return Extraction([], "none")
