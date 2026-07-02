"""ArtifactStore: the precomputed search index on disk and in memory

Layout of the artifacts directory (built by scripts/build_index.py):

    aliases.parquet      — copied/derived alias sidecar (one row per alias)
    phonetics.parquet    — ipa_cont / ipa_en strings aligned to alias rows
    embeddings.pt        — torch fp16 (N, dim), L2-normalized, aligned to alias rows
    class_mask.npy       — bool (46, N): class_mask[c, i] = alias i covers МКТУ class c
    manifest.json        — model id/dim, row count, file checksums, build info

Everything is loaded once at startup and treated as immutable afterwards
"""

from __future__ import annotations

import hashlib
import json

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

MANIFEST = "manifest.json"
N_CLASSES = 46  # МКТУ classes 1..45; index 0 unused


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


@dataclass
class SearchIndex:
    aliases: list[str]
    ipa_cont: list[str]
    ipa_en: list[str]  # "" when same as cont / not applicable
    embeddings: torch.Tensor  # (N, dim) fp16, L2-normalized, on load device
    class_mask: np.ndarray  # bool (46, N)
    trademark_id: np.ndarray  # int64 (N,)
    registration_number: np.ndarray
    application_number: np.ndarray
    status_fips: np.ndarray
    trademark_type: list[str]
    kind: list[str]
    display_name: list[str]
    certificate_link: list[str]
    classes_json: list[str]  # per-alias class list as compact JSON for output
    manifest: dict

    def __len__(self) -> int:
        return len(self.aliases)

    def candidate_mask(self, mktu: list[int] | None) -> np.ndarray | None:
        if not mktu:
            return None

        mask = np.zeros(len(self.aliases), dtype=bool)

        for c in mktu:
            if 1 <= c < N_CLASSES:
                mask |= self.class_mask[c]
        return mask


def load_index(artifacts_dir: str | Path, device: str = "cpu") -> SearchIndex:
    art = Path(artifacts_dir)
    manifest = json.loads((art / MANIFEST).read_text(encoding="utf-8"))

    tbl = pq.read_table(art / "aliases.parquet")
    phon = pq.read_table(art / "phonetics.parquet")

    if tbl.num_rows != phon.num_rows:
        raise ValueError("aliases.parquet and phonetics.parquet row counts differ")

    emb = torch.load(art / "embeddings.pt", map_location=device, weights_only=True)

    if emb.shape[0] != tbl.num_rows:
        raise ValueError("embeddings row count differs from aliases")

    if emb.device.type == "cpu":
        emb = emb.float()  # fp16 matmul is slow on CPU; GPU keeps half precision

    class_mask = np.load(art / "class_mask.npy")

    def col(name: str) -> list:
        return tbl.column(name).to_pylist()

    def np_int(name: str) -> np.ndarray:
        return np.asarray(
            tbl.column(name).fill_null(-1).to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )

    classes_json = [
        json.dumps(c or [], separators=(",", ":"))
        for c in tbl.column("classes").to_pylist()
    ]

    return SearchIndex(
        aliases=col("alias"),
        ipa_cont=phon.column("ipa_cont").to_pylist(),
        ipa_en=phon.column("ipa_en").to_pylist(),
        embeddings=emb,
        class_mask=class_mask,
        trademark_id=np_int("trademark_id"),
        registration_number=np_int("registration_number"),
        application_number=np_int("application_number"),
        status_fips=np_int("status_fips"),
        trademark_type=col("trademark_type"),
        kind=col("kind"),
        display_name=col("display_name"),
        certificate_link=col("certificate_link"),
        classes_json=classes_json,
        manifest=manifest,
    )
