"""Transliteration of brand names"""

from __future__ import annotations

RU2LAT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ы": "y",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "ь": "",
    "ъ": "",
}
LAT2RU_DIGRAPHS = [
    ("shch", "щ"),
    ("sch", "щ"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("yu", "ю"),
    ("ya", "я"),
    ("yo", "е"),
    ("ph", "ф"),
    ("th", "т"),
    ("ck", "к"),
    ("x", "кс"),
    ("qu", "кв"),
]
LAT2RU = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "y": "и",
    "z": "з",
}


def translit_flip(name: str) -> str | None:
    has_cyr = any("а" <= c <= "я" or c == "е" for c in name)
    has_lat = any("a" <= c <= "z" for c in name)

    if has_cyr and not has_lat:
        return "".join(RU2LAT.get(c, c) for c in name)

    if has_lat and not has_cyr:
        s = name

        for di, ru in LAT2RU_DIGRAPHS:
            s = s.replace(di, ru)

        return "".join(LAT2RU.get(c, c) for c in s)

    return None
