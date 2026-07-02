"""Similarity channels used by the matching formula

Each channel maps a normalized pair of names to a similarity score in [0, 1]:

    - string      : visual similarity of the text
    - phonetic    : pronunciation similarity
    - semantic    : embedding cosine similarity
    - containment : whether one name is largely contained within the other

All functions expect normalized input (see preprocess.clean.normalize)
"""

from __future__ import annotations

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

MIN_PREFIX = 3  # Ignore shorter common prefixes.


def string_score(a: str, b: str) -> float:
    """
    Return the strongest of three complementary string similarity measures

    Jaro-Winkler is damped when the name lengths differ substantially to avoid
    over-scoring short substrings inside longer names
    """
    if not a or not b:
        return 0.0

    len_ratio = min(len(a), len(b)) / max(len(a), len(b))
    jw = JaroWinkler.normalized_similarity(a, b) * (0.5 + 0.5 * len_ratio)

    return max(
        Levenshtein.normalized_similarity(a, b),
        jw,
        fuzz.token_sort_ratio(a, b) / 100.0,
    )


def prefix_share(a: str, b: str, *, min_prefix: int = MIN_PREFIX) -> float:
    """
    Return the normalized length of the shared prefix, ignoring spaces

    Prefixes shorter than ``min_prefix`` are treated as non-informative
    """
    x, y = a.replace(" ", ""), b.replace(" ", "")

    if not x or not y:
        return 0.0

    n = 0
    for ca, cb in zip(x, y):
        if ca != cb:
            break
        n += 1

    if n < min_prefix:
        return 0.0

    return n / min(len(x), len(y))


def containment_score(a: str, b: str) -> float:
    """
    Measure whether one name is substantially contained within the other

    Prefixes, suffixes, and whole-token matches receive full credit. Partial
    matches inside a word are discounted according to the relative name
    lengths
    """
    if not a or not b:
        return 0.0

    xa, xb = a.replace(" ", ""), b.replace(" ", "")
    short, long_ = (xa, xb) if len(xa) <= len(xb) else (xb, xa)

    if len(short) < MIN_PREFIX + 1:
        return 0.0

    short_name, long_name = (a, b) if len(xa) <= len(xb) else (b, a)

    whole_token = short_name in long_name.split() or short in long_name.split()

    edge = long_.startswith(short) or long_.endswith(short)

    if whole_token or edge:
        return 1.0

    frag = (
        max(
            fuzz.partial_ratio(a, b),
            fuzz.token_set_ratio(a, b),
        )
        / 100.0
    )

    # Mid-word fragments provide weaker evidence than whole-name containment
    return frag * len(short) / len(long_)


def rescale_cosine(cos: float, c0: float, c1: float) -> float:
    """
    Linearly map an embedding cosine similarity onto the range [0, 1]
    """
    if c1 <= c0:
        return max(0.0, min(1.0, cos))

    return max(
        0.0,
        min(1.0, (cos - c0) / (c1 - c0)),
    )
