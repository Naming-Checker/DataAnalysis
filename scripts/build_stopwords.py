"""
Mine generic-goods stopword CANDIDATES from goods_services_description

The goods/services texts are, by definition, the generic vocabulary the TZ says has
no distinctive ability ("сметана", "конфеты"...). A name token that is also frequent
in goods descriptions is almost certainly a generic indication

Outputs a ranked candidate TSV for MANUAL review; the reviewed subset is then
committed to src/namecheck/preprocess/resources/stopwords_goods.txt. This script
does NOT overwrite the resource file

Run:
    python -X utf8 scripts/build_stopwords.py [--raw-dir data/raw] [--sample 300000]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from namecheck.preprocess.clean import normalize, parse_mark_field  # noqa: E402

TOKEN = re.compile(r"[а-яеa-z]{3,}")


def count_goods_tokens(goods_path: Path, sample: int) -> tuple[Counter, int]:
    pf = pq.ParquetFile(goods_path)
    counts: Counter = Counter()
    seen = 0
    step = max(1, pf.metadata.num_rows // max(sample, 1))
    for batch in pf.iter_batches(
        columns=["goods_services_description"], batch_size=2048
    ):
        col = batch.column(0)
        for i in range(0, len(col), step):
            v = col[i].as_py()
            if not v:
                continue
            seen += 1
            # document frequency: count each token once per record
            counts.update(set(TOKEN.findall(v.casefold().replace("ё", "е"))))
            if seen >= sample:
                return counts, seen
    return counts, seen


def count_name_tokens(tm_path: Path) -> tuple[Counter, int]:
    pf = pq.ParquetFile(tm_path)
    counts: Counter = Counter()
    n = 0
    for batch in pf.iter_batches(columns=["mark_significant"], batch_size=8192):
        for v in batch.column(0):
            raw = v.as_py()
            n += 1
            for el in parse_mark_field(raw):
                if len(el) > 200:  # skip prose; we want plain name tokens
                    continue
                counts.update(set(TOKEN.findall(normalize(el))))
    return counts, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/scratch/stopword_candidates.tsv")
    ap.add_argument(
        "--sample", type=int, default=300_000, help="goods records to sample"
    )
    ap.add_argument("--top", type=int, default=500)
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    goods_counts, goods_n = count_goods_tokens(raw / "goods.parquet", args.sample)
    print(f"goods: {goods_n:,} records sampled, {len(goods_counts):,} distinct tokens")
    name_counts, names_n = count_name_tokens(raw / "trademarks.parquet")
    print(f"names: {names_n:,} marks, {len(name_counts):,} distinct tokens")

    # candidate = token frequent in goods AND appearing in many distinct marks' names
    rows = []
    for tok, gf in goods_counts.most_common():
        nf = name_counts.get(tok, 0)
        if nf < 20:  # not a recurring name token -> removing it changes nothing
            continue
        goods_df = gf / max(goods_n, 1)
        if goods_df < 0.001:
            break  # most_common is sorted; everything below is rare in goods too
        rows.append((tok, gf, goods_df, nf))
        if len(rows) >= args.top:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("token\tgoods_records\tgoods_df\tname_marks\n")
        for tok, gf, df, nf in rows:
            f.write(f"{tok}\t{gf}\t{df:.4f}\t{nf}\n")
    print(
        f"wrote {len(rows)} candidates -> {out} (review, then update resources/stopwords_goods.txt)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
