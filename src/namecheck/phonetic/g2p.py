"""Convert names from different scripts into a shared IPA representation so they
can be compared phonetically

Converters:
  - ru   : Cyrillic -> IPA (Russian pronunciation rules)
  - en   : Latin    -> IPA (English pronunciation)
  - cont : Latin    -> IPA using continental, letter-by-letter pronunciation
           (e.g. "Arkline" -> a r k l i n e)

Latin names are evaluated with both the English and continental readings, and
the best match is used. This lets "Arkline" match both "арклайн" and "арклине"

Small IPA differences between English and Russian are intentionally folded
together to avoid penalizing names for minor cross-language pronunciation
differences
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_ARPABET_TO_IPA: dict[str, tuple[str, ...]] = {
    "AA": ("a",),
    "AE": ("a",),
    "AH": ("ə",),
    "AO": ("o",),
    "AW": ("a", "u"),
    "AY": ("a", "j"),
    "EH": ("e",),
    "ER": ("e", "r"),
    "EY": ("e", "j"),
    "IH": ("i",),
    "IY": ("i",),
    "OW": ("o",),
    "OY": ("o", "j"),
    "UH": ("u",),
    "UW": ("u",),
    "B": ("b",),
    "CH": ("tʃ",),
    "D": ("d",),
    "DH": ("ð",),
    "F": ("f",),
    "G": ("ɡ",),
    "HH": ("h",),
    "JH": ("dʒ",),
    "K": ("k",),
    "L": ("l",),
    "M": ("m",),
    "N": ("n",),
    "NG": ("ŋ",),
    "P": ("p",),
    "R": ("r",),
    "S": ("s",),
    "SH": ("ʃ",),
    "T": ("t",),
    "TH": ("θ",),
    "V": ("v",),
    "W": ("v",),
    "Y": ("j",),
    "Z": ("z",),
    "ZH": ("ʒ",),
}

_IPA_FOLD = {
    "ɹ": "r",
    "ɑ": "a",
    "æ": "a",
    "ʌ": "a",
    "ɛ": "e",
    "ɪ": "i",
    "ʊ": "u",
    "ɔ": "o",
    "ɫ": "l",
    "ɕ": "ʃ",
    "ʑ": "ʒ",
    "tɕ": "tʃ",
    "dʑ": "dʒ",
    "x": "x",
    "ç": "x",
}
_STRIP_MARKS = re.compile(r"[ˈˌːˑ͜͡]")


def _fold(seg: str) -> str:
    return _IPA_FOLD.get(seg, seg)


_CONT_DIGRAPHS: list[tuple[str, tuple[str, ...]]] = [
    ("sch", ("ʃ",)),
    ("shch", ("ʃ", "tʃ")),
    ("tsch", ("tʃ",)),
    ("sh", ("ʃ",)),
    ("ch", ("tʃ",)),
    ("zh", ("ʒ",)),
    ("kh", ("x",)),
    ("ph", ("f",)),
    ("th", ("t",)),
    ("ck", ("k",)),
    ("qu", ("k", "v")),
    ("ya", ("j", "a")),
    ("yu", ("j", "u")),
    ("yo", ("j", "o")),
    ("ye", ("j", "e")),
    ("oo", ("u",)),
    ("ee", ("i",)),
]

_CONT_SINGLE: dict[str, tuple[str, ...]] = {
    "a": ("a",),
    "b": ("b",),
    "d": ("d",),
    "e": ("e",),
    "f": ("f",),
    "g": ("ɡ",),
    "h": ("x",),
    "i": ("i",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "o": ("o",),
    "p": ("p",),
    "q": ("k",),
    "r": ("r",),
    "s": ("s",),
    "t": ("t",),
    "u": ("u",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "y": ("i",),
    "z": ("z",),
}


def continental_g2p(token: str) -> list[str]:
    """Rule-based 'spelling pronunciation' of a Latin token (c->k/ts by context)"""
    segs: list[str] = []
    i, n = 0, len(token)

    while i < n:
        matched = False

        for di, out in _CONT_DIGRAPHS:
            if token.startswith(di, i):
                segs.extend(out)
                i += len(di)
                matched = True
                break

        if matched:
            continue

        ch = token[i]

        if ch == "c":
            nxt = token[i + 1] if i + 1 < n else ""
            segs.extend(("ts",) if nxt in "eiy" else ("k",))
        elif mapped := _CONT_SINGLE.get(ch):
            segs.extend(mapped)
        # unknown chars (apostrophes survived normalization?) are skipped
        i += 1

    return [_fold(s) for s in segs]


def _default_nltk_dir() -> Path | None:
    """Find a bundled models/nltk_data near cwd or the repo root (offline story)"""
    here = Path.cwd()
    for base in (here, *here.parents[:3], Path(__file__).resolve().parents[3]):
        cand = base / "models" / "nltk_data"

        if cand.is_dir():
            return cand

    return None


@lru_cache(maxsize=None)
def _epitran_ru():
    import epitran

    return epitran.Epitran("rus-Cyrl")


@lru_cache(maxsize=None)
def _g2p_en():
    nltk_dir = _default_nltk_dir()
    if nltk_dir is not None:
        import nltk

        p = str(nltk_dir)
        if p not in nltk.data.path:
            nltk.data.path.insert(0, p)

    from g2p_en import G2p

    return G2p()


@lru_cache(maxsize=None)
def _panphon_ft():
    import panphon

    return panphon.FeatureTable()


def ru_g2p(token: str) -> list[str]:
    ipa = _epitran_ru().transliterate(token)
    ipa = _STRIP_MARKS.sub("", ipa)
    return [_fold(s) for s in _panphon_ft().ipa_segs(ipa)]


def en_g2p(token: str) -> list[str]:
    segs: list[str] = []

    for code in _g2p_en()(token):
        code = code.rstrip("0123456789")

        if not code or code == " ":
            continue

        segs.extend(_ARPABET_TO_IPA.get(code, ()))

    return [_fold(s) for s in segs]


_CYR = re.compile(r"[а-яе]")
_LAT = re.compile(r"[a-z]")


@dataclass(frozen=True)
class Reading:
    segs: tuple[str, ...]
    source: str


def readings(text: str) -> list[Reading]:
    """All phonetic readings of a normalized name (lowercase, [a-zа-я ] only)

    Cyrillic tokens have one reading; Latin tokens two (en + continental), giving
    at most two full readings per name (en-variant and cont-variant). Tokens are
    concatenated — names are short, and word boundaries are already exploited by
    the string channel
    """
    tokens = text.split()

    if not tokens:
        return []

    en_variant: list[str] = []
    cont_variant: list[str] = []
    differ = False

    for tok in tokens:
        has_cyr = bool(_CYR.search(tok))
        has_lat = bool(_LAT.search(tok))

        if has_cyr and not has_lat:
            segs = ru_g2p(tok)
            en_variant.extend(segs)
            cont_variant.extend(segs)
        elif has_lat and not has_cyr:
            en_segs = en_g2p(tok)
            cont_segs = continental_g2p(tok)
            en_variant.extend(en_segs)
            cont_variant.extend(cont_segs)
            differ = differ or en_segs != cont_segs
        else:  # mixed-script token (NИКОФФ): split into same-script character runs
            for run, script in _char_script_runs(tok):
                segs = ru_g2p(run) if script == "cyr" else continental_g2p(run)
                en_variant.extend(segs)
                cont_variant.extend(segs)

    out = [Reading(tuple(cont_variant), "cont")]
    if differ:
        out.append(Reading(tuple(en_variant), "en"))

    return out


def _char_script_runs(token: str) -> list[tuple[str, str]]:
    runs: list[tuple[list[str], str]] = []

    for ch in token:
        script = "cyr" if _CYR.match(ch) else "lat" if _LAT.match(ch) else None
        if script is None:
            continue

        if runs and runs[-1][1] == script:
            runs[-1][0].append(ch)
        else:
            runs.append(([ch], script))

    return [("".join(chars), script) for chars, script in runs]
