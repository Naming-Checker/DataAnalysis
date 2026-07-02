from __future__ import annotations

from pathlib import Path

import torch

from namecheck.config import AppConfig
from namecheck.encode.semantic import SemanticEncoder
from namecheck.index.store import load_index
from namecheck.scoring.search import CompareResult, Match, Searcher

__all__ = ["NamingChecker", "Match", "CompareResult"]


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class NamingChecker:
    def __init__(self, searcher: Searcher, config: AppConfig):
        self._searcher = searcher
        self.config = config

    @classmethod
    def load(
        cls,
        config_path: str | Path = "configs/default.yaml",
        *,
        device: str | None = None,
        artifacts_dir: str | Path | None = None,
    ) -> "NamingChecker":
        cfg = AppConfig.load(config_path)
        dev = _resolve_device(device or cfg.semantic.device)
        index = load_index(artifacts_dir or cfg.paths.artifacts_dir, device=dev)
        encoder = SemanticEncoder(str(cfg.semantic.model_path), device=dev)
        return cls(Searcher(index, encoder, cfg), cfg)

    def search(
        self, name: str, mktu: list[int] | None = None, top_n: int | None = None
    ) -> list[Match]:
        return self._searcher.search(name, mktu=mktu, top_n=top_n)

    def compare(self, name_a: str, name_b: str) -> CompareResult:
        return self._searcher.compare(name_a, name_b)
