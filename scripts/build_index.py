"""CLI wrapper over namecheck.index.build.build_index

Run:
    python -X utf8 scripts/build_index.py [--model models/LaBSE [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--model", default="models/LaBSE")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--prefix", default="", help='encoder input prefix (e5: "query: ")')
    ap.add_argument(
        "--processes", type=int, default=None, help="phonetics worker processes"
    )
    args = ap.parse_args()

    from namecheck.index.build import build_index

    build_index(
        args.processed_dir,
        args.artifacts_dir,
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        prefix=args.prefix,
        processes=args.processes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
