"""Build search artifacts from data/processed/aliases.parquet

Steps: phonetic precompute (multiprocess — g2p_en is the bottleneck for Latin
aliases), embedding of all aliases (GPU if available), МКТУ class bitmask,
manifest with checksums. See index/store.py for the artifact layout
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import time

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from namecheck.index.store import MANIFEST, N_CLASSES, file_sha256

_CHUNK = 4000


def _phonetics_chunk(aliases: list[str]) -> list[tuple[str, str]]:
    """Worker: alias text -> (ipa_cont, ipa_en or '')"""
    from namecheck.phonetic.g2p import readings  # heavy imports stay in the worker

    out = []
    for a in aliases:
        try:
            rs = readings(a)
        except Exception:
            rs = []

        cont = "".join(rs[0].segs) if rs else ""
        en = "".join(rs[1].segs) if len(rs) > 1 else ""
        out.append((cont, en))

    return out


def _compute_phonetics(
    aliases: list[str], processes: int | None = None
) -> list[tuple[str, str]]:
    processes = processes or max(1, (os.cpu_count() or 4) - 2)
    chunks = [aliases[i : i + _CHUNK] for i in range(0, len(aliases), _CHUNK)]
    results: list[tuple[str, str]] = []

    t0 = time.time()
    if processes == 1 or len(chunks) <= 1:
        for i, ch in enumerate(chunks):
            results.extend(_phonetics_chunk(ch))
    else:
        with mp.get_context("spawn").Pool(processes) as pool:
            for i, part in enumerate(pool.imap(_phonetics_chunk, chunks, chunksize=1)):
                results.extend(part)

                if i % 25 == 0:
                    done = min((i + 1) * _CHUNK, len(aliases))
                    rate = done / max(time.time() - t0, 1e-9)

                    print(
                        f"  phonetics {done:,}/{len(aliases):,} ({rate:,.0f}/s)",
                        flush=True,
                    )
    return results


def build_index(
    processed_dir: str | Path = "data/processed",
    artifacts_dir: str | Path = "artifacts",
    model_path: str | Path = "models/LaBSE",
    *,
    device: str | None = None,
    batch_size: int = 512,
    max_length: int = 64,
    prefix: str = "",
    processes: int | None = None,
) -> dict:
    """
    Build all artifacts required for trademark search

    Pipeline:
      1. Load aliases
      2. Precompute IPA pronunciations (cached)
      3. Compute semantic embeddings
      4. Build Nice-class lookup masks
      5. Write artifacts and a manifest with checksums
    """
    processed = Path(processed_dir)
    art = Path(artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)

    # Load the canonical alias table
    src = processed / "aliases.parquet"
    tbl = pq.read_table(src)
    aliases: list[str] = tbl.column("alias").to_pylist()
    n = len(aliases)
    print(f"{n:,} aliases", flush=True)

    # Reuse cached phonetic transcriptions whenever possible. Grapheme-to-
    # phoneme conversion is the slowest preprocessing step
    phon_path = art / "phonetics.parquet"
    if phon_path.exists() and pq.ParquetFile(phon_path).metadata.num_rows == n:
        print("phonetics.parquet up to date — reusing", flush=True)
    else:
        print("phonetic precompute...", flush=True)
        phon = _compute_phonetics(aliases, processes)

        pq.write_table(
            pa.table(
                {
                    "ipa_cont": pa.array((p[0] for p in phon), type=pa.string()),
                    "ipa_en": pa.array((p[1] for p in phon), type=pa.string()),
                }
            ),
            phon_path,
            compression="zstd",
        )

    # Encode every alias into a semantic embedding used during retrieval
    print("embedding...", flush=True)
    from namecheck.encode.semantic import SemanticEncoder

    encoder = SemanticEncoder(
        str(model_path),
        device=device,
        prefix=prefix,
        fp16=True,
    )

    t0 = time.time()
    emb = encoder.encode(
        aliases,
        batch_size=batch_size,
        max_length=max_length,
    )

    print(
        f"  {n:,} embeddings dim={emb.shape[1]} in {time.time()-t0:,.0f}s",
        flush=True,
    )

    torch.save(emb.half(), art / "embeddings.pt")

    # Build a boolean lookup table: class_mask[c, i] is True iff alias i
    # belongs to Nice class c
    class_mask = np.zeros((N_CLASSES, n), dtype=bool)

    for i, classes in enumerate(tbl.column("classes").to_pylist()):
        for c in classes or ():
            if 1 <= c < N_CLASSES:
                class_mask[c, i] = True

    np.save(art / "class_mask.npy", class_mask)

    # Copy the source aliases and record checksums for all generated artifacts
    shutil.copyfile(src, art / "aliases.parquet")

    files = [
        "aliases.parquet",
        "phonetics.parquet",
        "embeddings.pt",
        "class_mask.npy",
    ]

    manifest = {
        "rows": n,
        "model_path": str(model_path),
        "embedding_dim": int(emb.shape[1]),
        "encoder_prefix": prefix,
        "built_unix": int(time.time()),
        "files": {f: file_sha256(art / f) for f in files},
    }

    (art / MANIFEST).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("manifest written", flush=True)

    return manifest
