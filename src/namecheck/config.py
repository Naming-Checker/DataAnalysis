from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, field_validator

import yaml


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("models")


class SemanticConfig(BaseModel):
    model_path: Path = Path("models/LaBSE")
    device: str = "auto"
    batch_size: int = 256
    max_length: int = 64


class SearchConfig(BaseModel):
    stage_a_top_k: int = 2000
    top_n: int = 200
    exact_phonetic_top_m: int = 800
    exact_phonetic_floor: float = 0.5


class FormulaConfig(BaseModel):
    alpha: float = 0.80
    weights: dict[str, float] = {
        "string": 0.35,
        "phonetic": 0.30,
        "containment": 0.25,
        "semantic": 0.10,
    }
    sem_c0: float = 0.65
    sem_c1: float = 0.93

    @field_validator("weights")
    @classmethod
    def weights_sum_to_one(cls, v: dict[str, float]) -> dict[str, float]:
        total = sum(v.values())

        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"formula.weights must sum to 1, got {total}")

        return v


class AppConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    semantic: SemanticConfig = SemanticConfig()
    search: SearchConfig = SearchConfig()
    formula: FormulaConfig = FormulaConfig()

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})
