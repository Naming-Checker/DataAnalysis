from __future__ import annotations

from functools import lru_cache

from namecheck.phonetic.align import phonetic_similarity_segs
from namecheck.phonetic.features import default_cost_matrix
from namecheck.phonetic.g2p import Reading, readings


class PhoneticScorer:
    """Caches G2P readings and scores name pairs as max over reading pairs

    Inputs are expected to be normalized (``preprocess.clean.normalize``) — the
    same normalization the index pipeline applies
    """

    def __init__(self, *, readings_cache: int = 200_000) -> None:
        self._cost = default_cost_matrix()
        self._readings = lru_cache(maxsize=readings_cache)(self._readings_uncached)

    @staticmethod
    def _readings_uncached(text: str) -> tuple[Reading, ...]:
        return tuple(readings(text))

    def ipa_strings(self, text: str) -> list[str]:
        """Space-less IPA strings of all readings (used by the Stage-A JW proxy)"""
        return ["".join(r.segs) for r in self._readings(text)]

    def score(self, a: str, b: str) -> float:
        ra, rb = self._readings(a), self._readings(b)

        if not ra or not rb:
            return 0.0

        return max(
            phonetic_similarity_segs(x.segs, y.segs, self._cost) for x in ra for y in rb
        )
