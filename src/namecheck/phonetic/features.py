"""Articulatory-feature substitution costs between IPA segments (via panphon).

The substitution cost between two phonemes is a weighted, normalized distance over
panphon's 24 articulatory features. Weights encode the Rospatent phonetic-similarity
criteria: voicing differences are CHEAP (т↔д, г↔к — the TIGOTA/DICOTA case turns on
this), major-class differences (vowel↔consonant) are expensive, place/manner sit in
between. Vowels are cheaper to insert/delete than consonants (the consonant skeleton
carries more identity: «близость состава согласных»).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# panphon feature order:
# ['syl','son','cons','cont','delrel','lat','nas','strid','voi','sg','cg',
#  'ant','cor','distr','lab','hi','lo','back','round','velaric','tense','long','hitone','hireg']
FEATURE_WEIGHTS: dict[str, float] = {
    "syl": 2.0,      # vowel vs consonant — the most salient difference
    "son": 1.2,
    "cons": 1.2,
    "cont": 0.8,     # stop vs fricative (p↔f in EUROPLEX/EUROFLEX)
    "delrel": 0.5,
    "lat": 0.4,
    "nas": 1.0,
    "strid": 0.4,
    "voi": 0.25,     # voicing flips are perceptually minor (т↔д, г↔к, п↔б)
    "sg": 0.2,
    "cg": 0.2,
    "ant": 0.6,      # place
    "cor": 0.6,
    "distr": 0.3,
    "lab": 0.6,
    "hi": 0.5,       # vowel height / consonant secondary place
    "lo": 0.5,
    "back": 0.5,
    "round": 0.4,
    "velaric": 0.2,
    "tense": 0.3,
    "long": 0.1,     # length is irrelevant for mark comparison
    "hitone": 0.0,
    "hireg": 0.0,
}

VOWEL_INDEL = 0.55       # vowels come and go between languages/spellings
CONSONANT_INDEL = 0.90   # dropping a consonant changes the skeleton
UNKNOWN_SUB = 0.85       # cost vs a segment panphon does not know
PALATAL_EXTRA = 0.0      # ʲ handled via folding in g2p; reserved for tuning


class PhoneCostMatrix:
    """Lazy, cached pairwise costs in [0, 1] between IPA segments."""

    def __init__(self) -> None:
        import panphon

        self._ft = panphon.FeatureTable()
        names = self._ft.names
        self._w = np.array([FEATURE_WEIGHTS.get(n, 0.3) for n in names], dtype=np.float64)
        self._wsum = float(self._w.sum())
        self._vec_cache: dict[str, np.ndarray | None] = {}
        self._sub_cache: dict[tuple[str, str], float] = {}

    # ---- segment features

    def _vec(self, seg: str) -> np.ndarray | None:
        if seg in self._vec_cache:
            return self._vec_cache[seg]
        vec = self._fts_numeric(seg)
        if vec is None and len(seg) > 1:
            # try the base char without modifiers (tʲ -> t)
            vec = self._fts_numeric(seg[0])
        self._vec_cache[seg] = vec
        return vec

    def _fts_numeric(self, seg: str) -> np.ndarray | None:
        if not seg:
            return None
        fts = self._ft.fts(seg)
        if not fts:  # None or empty dict — panphon 0.22 varies by lookup path
            return None
        if hasattr(fts, "numeric"):
            return np.array(fts.numeric(), dtype=np.float64)
        if isinstance(fts, dict):
            return np.array([float(fts.get(n, 0)) for n in self._ft.names], dtype=np.float64)
        return None

    def is_vowel(self, seg: str) -> bool:
        vec = self._vec(seg)
        if vec is None:
            return False
        syl_idx = self._ft.names.index("syl")
        return vec[syl_idx] > 0

    # ---- costs

    def sub(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        key = (a, b) if a <= b else (b, a)
        cached = self._sub_cache.get(key)
        if cached is not None:
            return cached
        va, vb = self._vec(a), self._vec(b)
        if va is None or vb is None:
            cost = 0.0 if a == b else UNKNOWN_SUB
        else:
            # features are in {-1, 0, 1}; |diff| in {0, 1, 2} -> /2 per feature
            cost = float((self._w * np.abs(va - vb)).sum() / (2.0 * self._wsum))
            # spread the typically-small weighted distances over [0,1]:
            # identical=0; a voicing-only flip ~0.01; vowel↔consonant ~0.25 raw.
            cost = min(1.0, cost * 3.0)
        self._sub_cache[key] = cost
        return cost

    def indel(self, seg: str) -> float:
        return VOWEL_INDEL if self.is_vowel(seg) else CONSONANT_INDEL


@lru_cache(maxsize=None)
def default_cost_matrix() -> PhoneCostMatrix:
    return PhoneCostMatrix()
