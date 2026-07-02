"""
Extract model-relevant columns from the rospatent pg_dump into Parquet

Outputs (under --out-dir):
    trademarks.parquet — one row per trademark, the ~17 columns the model needs
    goods.parquet      — id + goods_services_description (bulk text, kept separate;
                         used once for generic-goods stopword mining)
    profile.json       — field-coverage profile that sizes the preprocessing work

Run:
    python scripts/parse_dump.py --dump <path-to-dump.sql> [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from namecheck.preprocess.pg_dump_reader import CopyTableStream

TABLE = "rospatent.trademark"
EXPECTED_ROWS = 1_462_274

INT_COLS = [
    "id",
    "registration_number",
    "application_number",
    "status_fips",
    "order_status_fips",
]
STR_COLS = [
    "trademark_type",
    "registration_date",
    "expiry_date",
    "class_number",
    "mark_significant",
    "mark_disclaimer",
    "mark_description",
    "mark_significant_normal",
    "mark_disclaimer_normal",
    "mark_preprocessed",
    "is_normal",
    "certificate_link",
]
TM_COLS = INT_COLS + STR_COLS

TM_SCHEMA = pa.schema(
    [pa.field(c, pa.int64()) for c in INT_COLS]
    + [pa.field(c, pa.string()) for c in STR_COLS]
)
GOODS_SCHEMA = pa.schema(
    [("id", pa.int64()), ("goods_services_description", pa.string())]
)

FLUSH_ROWS = 100_000


def to_int(v: str | None) -> int | None:
    if not v:
        return None
    try:
        return int(v)

    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)

    ap.add_argument("--dump", required=True, help="path to the pg_dump .sql file")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument(
        "--limit", type=int, default=None, help="stop after N rows (for testing)"
    )
    ap.add_argument("--progress-every", type=int, default=100_000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stream = CopyTableStream(args.dump, TABLE)
    idx = {c: i for i, c in enumerate(stream.columns)}
    missing = [c for c in TM_COLS + ["goods_services_description"] if c not in idx]

    if missing:
        raise SystemExit(f"dump is missing expected columns: {missing}")

    tm_writer = pq.ParquetWriter(
        out_dir / "trademarks.parquet", TM_SCHEMA, compression="zstd"
    )
    goods_writer = pq.ParquetWriter(
        out_dir / "goods.parquet", GOODS_SCHEMA, compression="zstd"
    )

    tm_buf: dict[str, list] = {c: [] for c in TM_COLS}
    goods_buf: dict[str, list] = {"id": [], "goods_services_description": []}

    nulls = Counter()
    ms_len_buckets = Counter()
    status_counter = Counter()
    type_counter = Counter()
    is_normal_counter = Counter()
    ms_bracketed = 0

    def flush(
        buf: dict[str, list], writer: pq.ParquetWriter, schema: pa.Schema
    ) -> None:
        if not buf[next(iter(buf))]:
            return

        writer.write_batch(
            pa.record_batch(
                [pa.array(buf[f.name], type=f.type) for f in schema], schema=schema
            )
        )

        for v in buf.values():
            v.clear()

    t0 = time.time()
    n = 0

    for row in stream:
        n += 1
        get = row.__getitem__

        for c in INT_COLS:
            v = to_int(get(idx[c]))
            tm_buf[c].append(v)

            if v is None:
                nulls[c] += 1

        for c in STR_COLS:
            v = get(idx[c])
            tm_buf[c].append(v)

            if v is None:
                nulls[c] += 1

        goods_buf["id"].append(to_int(get(idx["id"])))
        goods_buf["goods_services_description"].append(
            get(idx["goods_services_description"])
        )

        ms = get(idx["mark_significant"])
        if ms is None:
            ms_len_buckets["null"] += 1
        else:
            if ms.startswith("["):
                ms_bracketed += 1
            ln = len(ms)
            if ln > 300:
                ms_len_buckets["gt300"] += 1
            elif ln > 120:
                ms_len_buckets["gt120"] += 1
            elif ln > 60:
                ms_len_buckets["gt60"] += 1
            else:
                ms_len_buckets["le60"] += 1

        status_counter[get(idx["status_fips"]) or "null"] += 1
        type_counter[get(idx["trademark_type"]) or "null"] += 1
        is_normal_counter[get(idx["is_normal"]) or "null"] += 1

        if len(tm_buf["id"]) >= FLUSH_ROWS:
            flush(tm_buf, tm_writer, TM_SCHEMA)
            flush(goods_buf, goods_writer, GOODS_SCHEMA)

        if args.progress_every and n % args.progress_every == 0:
            rate = n / (time.time() - t0)
            print(f"  {n:,} rows ({rate:,.0f} rows/s)", flush=True)

        if args.limit and n >= args.limit:
            break

    flush(tm_buf, tm_writer, TM_SCHEMA)
    flush(goods_buf, goods_writer, GOODS_SCHEMA)
    tm_writer.close()
    goods_writer.close()
    stream.close()

    profile = {
        "rows": n,
        "expected_rows": EXPECTED_ROWS,
        "reader_stats": vars(stream.stats),
        "null_counts": dict(nulls),
        "mark_significant_len_buckets": dict(ms_len_buckets),
        "mark_significant_bracketed": ms_bracketed,
        "status_fips_top": dict(status_counter.most_common(15)),
        "trademark_type": dict(type_counter),
        "is_normal": dict(is_normal_counter),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (out_dir / "profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )

    print(json.dumps(profile, indent=2))

    if not args.limit and abs(n - EXPECTED_ROWS) > 1000:
        print(
            f"WARNING: row count {n:,} differs from expected {EXPECTED_ROWS:,}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
