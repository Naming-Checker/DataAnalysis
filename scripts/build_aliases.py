"""
Build the alias table: data/raw/trademarks.parquet -> data/processed/aliases.parquet

One output row per searchable alias (a trademark yields 1..16 aliases: main form,
variant-list entries, script runs, paragraph extractions). Also emits:
    data/processed/alias_stats.json   — flags histogram, alias counts
    data/scratch/qa_sample.tsv        — 200 random + 100 longest-source rows for manual QA

Run:
    python -X utf8 scripts/build_aliases.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from namecheck.preprocess.clean import clean_record

ALIAS_SCHEMA = pa.schema(
    [
        ("trademark_id", pa.int64()),
        ("registration_number", pa.int64()),
        ("application_number", pa.int64()),
        ("status_fips", pa.int64()),
        ("trademark_type", pa.string()),
        ("classes", pa.list_(pa.int32())),
        ("alias", pa.string()),
        ("kind", pa.string()),
        ("display_name", pa.string()),
        ("flags", pa.string()),
        ("certificate_link", pa.string()),
    ]
)

READ_COLS = [
    "id",
    "registration_number",
    "application_number",
    "status_fips",
    "trademark_type",
    "class_number",
    "mark_significant",
    "mark_disclaimer",
    "mark_description",
    "certificate_link",
]


def parse_classes(raw: str | None) -> list[int]:
    if not raw:
        return []
    out = []

    for part in raw.strip("[]").split(","):
        part = part.strip().strip('"').strip("'")

        if part.isdigit():
            n = int(part)

            if 1 <= n <= 45:  # МКТУ classes are 1..45
                out.append(n)

    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--qa-dir", default="data/scratch")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = Path(args.qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)

    writer = pq.ParquetWriter(
        out_dir / "aliases.parquet", ALIAS_SCHEMA, compression="zstd"
    )
    buf: dict[str, list] = {f.name: [] for f in ALIAS_SCHEMA}

    flag_hist: Counter = Counter()
    kind_hist: Counter = Counter()
    n_rows = n_alias = n_dropped = 0
    rng = random.Random(42)
    qa_random: list[tuple] = []  # reservoir sample
    qa_longest: list[tuple] = []  # top by len(mark_significant)

    def flush() -> None:
        if not buf["trademark_id"]:
            return

        writer.write_batch(
            pa.record_batch(
                [pa.array(buf[f.name], type=f.type) for f in ALIAS_SCHEMA],
                schema=ALIAS_SCHEMA,
            )
        )

        for v in buf.values():
            v.clear()

    t0 = time.time()
    pf = pq.ParquetFile(Path(args.raw_dir) / "trademarks.parquet")

    for batch in pf.iter_batches(columns=READ_COLS, batch_size=8192):
        cols = {name: batch.column(i) for i, name in enumerate(batch.schema.names)}

        for i in range(batch.num_rows):
            n_rows += 1

            ms = cols["mark_significant"][i].as_py()
            md = cols["mark_disclaimer"][i].as_py()
            desc = cols["mark_description"][i].as_py()
            res = clean_record(ms, md, desc)
            flag_hist.update(res.flags)

            qa_row = (
                cols["id"][i].as_py(),
                (ms or "")[:400],
                (md or "")[:120],
                (desc or "")[:200],
                "; ".join(f"{a.text}[{a.kind}]" for a in res.aliases),
                ",".join(res.flags),
            )

            if len(qa_random) < 200:
                qa_random.append(qa_row)
            elif rng.random() < 200 / n_rows:
                qa_random[rng.randrange(200)] = qa_row

            if ms and len(ms) > 120:
                qa_longest.append((len(ms), qa_row))
                qa_longest.sort(key=lambda x: -x[0])
                del qa_longest[100:]

            if not res.aliases:
                n_dropped += 1
                continue

            classes = parse_classes(cols["class_number"][i].as_py())
            for a in res.aliases:
                n_alias += 1

                kind_hist[a.kind] += 1
                buf["trademark_id"].append(cols["id"][i].as_py())
                buf["registration_number"].append(
                    cols["registration_number"][i].as_py()
                )
                buf["application_number"].append(cols["application_number"][i].as_py())
                buf["status_fips"].append(cols["status_fips"][i].as_py())
                buf["trademark_type"].append(cols["trademark_type"][i].as_py())
                buf["classes"].append(classes)
                buf["alias"].append(a.text)
                buf["kind"].append(a.kind)
                buf["display_name"].append(res.display_name)
                buf["flags"].append(",".join(res.flags))
                buf["certificate_link"].append(cols["certificate_link"][i].as_py())

            if len(buf["trademark_id"]) >= 100_000:
                flush()

        if n_rows % 200_000 < 8192:
            print(
                f"  {n_rows:,} marks -> {n_alias:,} aliases ({n_rows/(time.time()-t0):,.0f}/s)",
                flush=True,
            )

        if args.limit and n_rows >= args.limit:
            break

    flush()
    writer.close()

    stats = {
        "marks": n_rows,
        "aliases": n_alias,
        "marks_without_alias": n_dropped,
        "aliases_per_mark": round(n_alias / max(n_rows - n_dropped, 1), 3),
        "kinds": dict(kind_hist),
        "flags": dict(flag_hist.most_common()),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (out_dir / "alias_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    with open(qa_dir / "qa_sample.tsv", "w", encoding="utf-8") as f:
        f.write(
            "section\tid\tmark_significant\tdisclaimer\tdescription\taliases\tflags\n"
        )
        for row in qa_random:
            f.write(
                "random\t"
                + "\t".join(str(x).replace("\t", " ").replace("\n", "\\n") for x in row)
                + "\n"
            )
        for _, row in qa_longest:
            f.write(
                "longest\t"
                + "\t".join(str(x).replace("\t", " ").replace("\n", "\\n") for x in row)
                + "\n"
            )
    print(f"QA sample -> {qa_dir / 'qa_sample.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
