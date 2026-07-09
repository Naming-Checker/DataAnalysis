"""Two-stage trademark search

Stage A generates candidates independently from semantic, phonetic, string,
and containment channels. Stage B reranks their union using the full scoring
formula and returns the best alias for each trademark

Using a large Stage-A candidate pool preserves the exact top-N while avoiding
an expensive full-dataset evaluation
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler

from namecheck.config import AppConfig
from namecheck.encode.semantic import SemanticEncoder
from namecheck.index.store import SearchIndex
from namecheck.phonetic import PhoneticScorer
from namecheck.phonetic.align import phonetic_similarity_segs
from namecheck.phonetic.features import default_cost_matrix
from namecheck.preprocess.clean import clean_query
from namecheck.preprocess.translit import translit_flip
from namecheck.scoring.channels import (
    containment_score,
    rescale_cosine,
    string_score,
)
from namecheck.scoring.combine import ChannelScores, combine

# Alias provenance from most to least canonical, used to break score ties:
# the registered main form outranks variant-list entries, which outrank
# script runs and description-derived aliases
_KIND_RANK = {
    "main": 0,
    "variant": 1,
    "latin": 2,
    "cyrillic": 2,
    "extracted": 3,
    "desc": 4,
}


@lru_cache(maxsize=500_000)
def _segs_of(ipa: str) -> tuple[str, ...]:
    """Convert an IPA string into cached PanPhon segments"""
    if not ipa:
        return ()
    return tuple(_ft().ipa_segs(ipa))


@lru_cache(maxsize=None)
def _ft():
    """Shared PanPhon feature table"""
    import panphon

    return panphon.FeatureTable()


@dataclass
class Match:
    trademark_id: int
    registration_number: int | None
    application_number: int | None
    status_fips: int | None
    trademark_type: str
    name: str
    matched_alias: str
    score_pct: float
    breakdown: dict[str, float]
    classes: str
    certificate_link: str | None


@dataclass
class CompareResult:
    score_pct: float
    breakdown: dict[str, float]


class _Subset:
    """View of the alias arrays restricted to the requested Nice classes

    String-based channels run only over this subset, reducing the expensive
    RapidFuzz passes from millions of aliases to the filtered search space
    """

    def __init__(self, index: SearchIndex, mask: np.ndarray | None):
        self.mask = mask

        if mask is None:
            self.idx = None
            self.aliases = index.aliases
            self.ipa_cont = index.ipa_cont
        else:
            self.idx = np.flatnonzero(mask)
            self.aliases = [index.aliases[i] for i in self.idx]
            self.ipa_cont = [index.ipa_cont[i] for i in self.idx]

    def to_global(self, local_idx: np.ndarray) -> np.ndarray:
        """Map subset indices back to the full index"""
        return local_idx if self.idx is None else self.idx[local_idx]


class Searcher:
    def __init__(
        self,
        index: SearchIndex,
        encoder: SemanticEncoder,
        cfg: AppConfig,
    ):
        dim = int(index.embeddings.shape[1])
        if encoder.dim != dim:
            built_with = index.manifest.get("model_path", "an unknown model")
            raise ValueError(
                f"encoder produces {encoder.dim}-dim embeddings but the index "
                f"holds {dim}-dim embeddings built with '{built_with}'; query "
                "with that model or rebuild the index via scripts/build_index.py"
            )

        self.index = index
        self.encoder = encoder
        self.cfg = cfg
        self.phonetic = PhoneticScorer()
        self._cost = default_cost_matrix()

        # Precompute 4-character prefixes for the containment channel
        self._prefix4 = np.array([a.replace(" ", "")[:4] for a in index.aliases])

        self._kind_rank = np.array(
            [_KIND_RANK.get(k, 5) for k in index.kind], dtype=np.int8
        )

    def _semantic_sims(self, query_norm: str) -> np.ndarray:
        """Return cosine similarities to every indexed embedding"""
        emb = self.index.embeddings
        q = self.encoder.encode([query_norm])[0].to(
            device=emb.device,
            dtype=emb.dtype,
        )
        return (emb @ q).float().cpu().numpy()

    @staticmethod
    def _topk(
        scores: np.ndarray,
        k: int,
        mask: np.ndarray | None,
    ) -> np.ndarray:
        """Return the top-k global indices, optionally applying a mask"""
        s = scores if mask is None else np.where(mask, scores, -np.inf)
        k = min(k, len(s))
        idx = np.argpartition(-s, k - 1)[:k]
        return idx[np.isfinite(s[idx])]

    def _jw_cdist(
        self,
        query: str,
        choices: list[str],
    ) -> np.ndarray:
        """Vectorized Jaro-Winkler similarities"""
        return process.cdist(
            [query],
            choices,
            scorer=JaroWinkler.normalized_similarity,
            workers=-1,
        )[0]

    def _candidates(
        self,
        query_norm: str,
        sem_sims: np.ndarray,
        subset: "_Subset",
    ) -> np.ndarray:
        """Collect Stage-A candidates from every retrieval channel

        Each channel contributes its own top-k results. Their union becomes the
        input to the exact reranking stage
        """
        k = self.cfg.search.stage_a_top_k

        pools = [
            self._topk(sem_sims, k, subset.mask),
        ]

        for q_ipa in self.phonetic.ipa_strings(query_norm):
            pools.append(
                subset.to_global(
                    self._topk_local(
                        self._jw_cdist(q_ipa, subset.ipa_cont),
                        k,
                    )
                )
            )

        pools.append(
            subset.to_global(
                self._topk_local(
                    self._jw_cdist(query_norm, subset.aliases),
                    k,
                )
            )
        )

        # Prefix matches are inexpensive to compute and capture cases where
        # trademarks share an identical beginning
        q4 = query_norm.replace(" ", "")[:4]
        if len(q4) == 4:
            pref = np.flatnonzero(self._prefix4 == q4)
            if subset.mask is not None:
                pref = pref[subset.mask[pref]]
            pools.append(pref)

        return np.unique(np.concatenate(pools))

    @staticmethod
    def _topk_local(
        scores: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """Return top-k indices within a subset"""
        k = min(k, len(scores))
        if k == 0:
            return np.empty(0, dtype=np.int64)
        return np.argpartition(-scores, k - 1)[:k]

    def _phonetic_exact(self, q_readings: list[tuple[str, ...]], i: int) -> float:
        cand: list[tuple[str, ...]] = []
        if segs := _segs_of(self.index.ipa_cont[i]):
            cand.append(segs)

        if self.index.ipa_en[i] and (segs_en := _segs_of(self.index.ipa_en[i])):
            cand.append(segs_en)

        if not cand or not q_readings:
            return 0.0

        return max(
            phonetic_similarity_segs(q, c, self._cost) for q in q_readings for c in cand
        )

    def search(
        self,
        name: str,
        mktu: list[int] | None = None,
        top_n: int | None = None,
    ) -> list[Match]:
        """Search for the most similar registered trademarks

        Candidate aliases are gathered independently by semantic, phonetic,
        string, and containment channels. Their union is then reranked with the
        full scoring formula, keeping the best-scoring alias for each trademark
        """
        cfg = self.cfg
        top_n = top_n or cfg.search.top_n

        qn = clean_query(name)
        if not qn:
            return []

        # Evaluate both the original spelling and its transliterated form so
        # Cyrillic and Latin spellings compete in the same search
        forms = [qn]
        flip = translit_flip(qn)
        if flip and flip != qn:
            forms.append(flip)

        # Stage A: each query form contributes its own candidates. Their union is
        # passed to the exact reranker
        subset = _Subset(self.index, self.index.candidate_mask(mktu))

        sem_per_form = [self._semantic_sims(f) for f in forms]
        sem_sims = np.maximum.reduce(sem_per_form)

        cand = np.unique(
            np.concatenate(
                [self._candidates(f, s, subset) for f, s in zip(forms, sem_per_form)]
            )
        )

        q_readings = [
            _segs_of(ipa) for form in forms for ipa in self.phonetic.ipa_strings(form)
        ]

        # Use Jaro-Winkler over IPA strings as a fast proxy. Only the strongest
        # candidates receive the exact feature-weighted phonetic alignment
        q_ipas = [ipa for form in forms for ipa in self.phonetic.ipa_strings(form)]

        cand_cont = [self.index.ipa_cont[i] for i in cand]

        proxy = np.zeros(len(cand))
        for q_ipa in q_ipas:
            np.maximum(proxy, self._jw_cdist(q_ipa, cand_cont), out=proxy)

        en_idx = [j for j, i in enumerate(cand) if self.index.ipa_en[i]]
        if en_idx:
            cand_en = [self.index.ipa_en[cand[j]] for j in en_idx]
            for q_ipa in q_ipas:
                proxy[en_idx] = np.maximum(
                    proxy[en_idx],
                    self._jw_cdist(q_ipa, cand_en),
                )

        m = cfg.search.exact_phonetic_top_m
        exact_local = set(np.argsort(-proxy)[:m].tolist())
        exact_local.update(
            np.flatnonzero(proxy >= cfg.search.exact_phonetic_floor).tolist()
        )

        # Cache repeated computations because many trademarks share identical
        # aliases and phonetic representations
        text_cache: dict[str, tuple[float, float]] = {}
        phon_cache: dict[tuple[str, str], float] = {}

        # Keep only the highest-scoring alias for each trademark
        best: dict[int, tuple[float, int, ChannelScores]] = {}

        for j, i in enumerate(cand):
            alias = self.index.aliases[i]

            cached = text_cache.get(alias)
            if cached is None:
                cached = (
                    max(string_score(f, alias) for f in forms),
                    max(containment_score(f, alias) for f in forms),
                )
                text_cache[alias] = cached

            s_str, s_cont = cached

            if j in exact_local:
                key = (self.index.ipa_cont[i], self.index.ipa_en[i])
                s_phon = phon_cache.get(key)
                if s_phon is None:
                    s_phon = self._phonetic_exact(q_readings, i)
                    phon_cache[key] = s_phon
            else:
                s_phon = float(proxy[j])

            ch = ChannelScores(
                string=s_str,
                phonetic=s_phon,
                semantic=rescale_cosine(
                    float(sem_sims[i]),
                    cfg.formula.sem_c0,
                    cfg.formula.sem_c1,
                ),
                containment=s_cont,
            )

            score = combine(ch, cfg.formula)
            tm = int(self.index.trademark_id[i])

            prev = best.get(tm)
            if (
                prev is None
                or score > prev[0]
                or (score == prev[0] and self._kind_rank[i] < self._kind_rank[prev[1]])
            ):
                best[tm] = (score, int(i), ch)

        # Shared identical aliases make exact score ties common; deterministic
        # keys put registered main forms first, then marks whose displayed
        # name is closest in length to the query (an exact "КУЛЬТ" above
        # "КОФЕ КУЛЬТ", whose generic word is cleaned away from the alias),
        # instead of leaving the tie order to index position
        q_len = len(qn)

        def rank_key(kv):
            score, i, _ = kv[1]
            return (
                -score,
                self._kind_rank[i],
                abs(len(self.index.display_name[i]) - q_len),
                abs(len(self.index.aliases[i]) - q_len),
                i,
            )

        ranked = sorted(best.items(), key=rank_key)[:top_n]

        out = []
        for tm, (score, i, ch) in ranked:
            reg = int(self.index.registration_number[i])
            app = int(self.index.application_number[i])
            st = int(self.index.status_fips[i])

            out.append(
                Match(
                    trademark_id=tm,
                    registration_number=None if reg < 0 else reg,
                    application_number=None if app < 0 else app,
                    status_fips=None if st < 0 else st,
                    trademark_type=self.index.trademark_type[i],
                    name=self.index.display_name[i],
                    matched_alias=self.index.aliases[i],
                    score_pct=round(100.0 * score, 1),
                    breakdown={k: round(v, 3) for k, v in ch.as_dict().items()},
                    classes=self.index.classes_json[i],
                    certificate_link=self.index.certificate_link[i],
                )
            )

        return out

    def compare(self, name_a: str, name_b: str) -> CompareResult:
        """Compare two names directly using the same scoring formula as search

        Only the first name is transliterated because flipping both names would
        simply reproduce the original comparison
        """
        a, b = clean_query(name_a), clean_query(name_b)
        if not a or not b:
            return CompareResult(0.0, {})

        forms_a = [a]
        if (flip := translit_flip(a)) and flip != a:
            forms_a.append(flip)

        emb = self.encoder.encode(forms_a + [b])
        cos = max(float(emb[i] @ emb[-1]) for i in range(len(forms_a)))

        ch = ChannelScores(
            string=max(string_score(fa, b) for fa in forms_a),
            phonetic=self.phonetic.score(a, b),
            semantic=rescale_cosine(
                cos,
                self.cfg.formula.sem_c0,
                self.cfg.formula.sem_c1,
            ),
            containment=max(containment_score(fa, b) for fa in forms_a),
        )

        return CompareResult(
            score_pct=round(
                100.0 * combine(ch, self.cfg.formula),
                1,
            ),
            breakdown={k: round(v, 3) for k, v in ch.as_dict().items()},
        )
