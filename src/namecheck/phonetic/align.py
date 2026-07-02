"""Position-weighted global alignment of IPA sequences

Uses Needleman-Wunsch with feature-based substitution and indel costs
Differences near the start of a name are penalized more heavily because the
beginning of a trademark has the greatest impact on perceived similarity
The extra weight decreases linearly over the first `initial_span` segments

Similarity = 1 - (alignment_cost / worst_case_cost), where the worst case is
aligning both sequences entirely with indels using the same position weights
The resulting score is normalized to the range [0, 1]
"""

from __future__ import annotations

from namecheck.phonetic.features import PhoneCostMatrix, default_cost_matrix

INITIAL_WEIGHT = 1.6
INITIAL_SPAN = 4


def _pos_weight(k: int, initial_weight: float, span: int) -> float:
    if k >= span:
        return 1.0

    return initial_weight - (initial_weight - 1.0) * (k / span)


def alignment_distance(
    a: tuple[str, ...] | list[str],
    b: tuple[str, ...] | list[str],
    cost: PhoneCostMatrix | None = None,
    *,
    initial_weight: float = INITIAL_WEIGHT,
    initial_span: int = INITIAL_SPAN,
) -> tuple[float, float]:
    """Return (weighted alignment cost, worst-case cost) for two segment sequences"""
    cost = cost or default_cost_matrix()
    n, m = len(a), len(b)

    if n == 0 and m == 0:
        return 0.0, 1.0

    w = [_pos_weight(k, initial_weight, initial_span) for k in range(max(n, m) + 1)]

    # worst case: delete all of a, insert all of b (no alignment), position-weighted
    worst = sum(cost.indel(s) * w[min(i, len(w) - 1)] for i, s in enumerate(a)) + sum(
        cost.indel(s) * w[min(j, len(w) - 1)] for j, s in enumerate(b)
    )

    INF = float("inf")
    prev = [0.0] * (m + 1)

    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + cost.indel(b[j - 1]) * w[min(j - 1, len(w) - 1)]

    for i in range(1, n + 1):
        cur = [prev[0] + cost.indel(a[i - 1]) * w[min(i - 1, len(w) - 1)]] + [INF] * m
        ai = a[i - 1]

        for j in range(1, m + 1):
            bj = b[j - 1]
            pw = w[min(i - 1, j - 1, len(w) - 1)]
            sub = prev[j - 1] + cost.sub(ai, bj) * pw
            dele = prev[j] + cost.indel(ai) * pw
            ins = cur[j - 1] + cost.indel(bj) * pw
            cur[j] = min(sub, dele, ins)

        prev = cur

    return prev[m], max(worst, 1e-9)


def phonetic_similarity_segs(
    a: tuple[str, ...] | list[str],
    b: tuple[str, ...] | list[str],
    cost: PhoneCostMatrix | None = None,
    **kwargs,
) -> float:
    dist, worst = alignment_distance(a, b, cost, **kwargs)
    return max(0.0, 1.0 - dist / worst)
