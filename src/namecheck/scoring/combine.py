"""Combine the channel scores into a single similarity score

A weighted average alone would undervalue strong evidence from a single
channel. The max term ensures that one highly similar channel can dominate
the final score, while the weighted blend rewards agreement across multiple
channels

The weighting parameters are defined in the application configuration
"""

from __future__ import annotations

from dataclasses import dataclass

from namecheck.config import FormulaConfig


@dataclass(frozen=True)
class ChannelScores:
    """Similarity scores produced by the individual matching channels"""

    string: float
    phonetic: float
    semantic: float
    containment: float

    def as_dict(self) -> dict[str, float]:
        return {
            "string": self.string,
            "phonetic": self.phonetic,
            "semantic": self.semantic,
            "containment": self.containment,
        }


def combine(scores: ChannelScores, cfg: FormulaConfig) -> float:
    """Return the combined similarity score"""
    d = scores.as_dict()
    blend = sum(cfg.weights[name] * d[name] for name in cfg.weights)
    strongest = max(d.values())
    return cfg.alpha * strongest + (1.0 - cfg.alpha) * blend
