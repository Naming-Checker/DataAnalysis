"""Streaming reader for plain-format pg_dump files (COPY ... FROM stdin text blocks)"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_SIMPLE_ESCAPES = {
    "\\": "\\",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}
_OCTAL = set("01234567")
_HEX = set("0123456789abcdefABCDEF")

NULL_TOKEN = "\\N"


@dataclass
class ReaderStats:
    rows: int = 0
    decode_errors: int = 0  # lines that were not valid UTF-8 (decoded with 'replace')
    nonsimple_escapes: int = 0  # octal/hex/unknown escapes encountered (expected: none)
    field_count_mismatches: int = 0


def unescape_copy_field(raw: str, stats: ReaderStats | None = None) -> str:
    """Decode one COPY text-format field (must not be the NULL token)"""
    if "\\" not in raw:
        return raw

    out: list[str] = []
    i, n = 0, len(raw)

    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue

        i += 1
        if i >= n:  # lone trailing backslash — malformed input, keep it literally
            out.append("\\")
            if stats:
                stats.nonsimple_escapes += 1
            break

        c = raw[i]
        simple = _SIMPLE_ESCAPES.get(c)

        if simple is not None:
            out.append(simple)
            i += 1
        elif c == "x" and i + 1 < n and raw[i + 1] in _HEX:
            j = i + 1
            end = min(j + 2, n)
            k = j

            while k < end and raw[k] in _HEX:
                k += 1

            out.append(chr(int(raw[j:k], 16)))
            i = k

            if stats:
                stats.nonsimple_escapes += 1
        elif c in _OCTAL:
            end = min(i + 3, n)
            k = i

            while k < end and raw[k] in _OCTAL:
                k += 1

            out.append(chr(int(raw[i:k], 8)))
            i = k

            if stats:
                stats.nonsimple_escapes += 1
        else:
            # PostgreSQL: any other backslashed char stands for itself.
            out.append(c)
            i += 1

            if stats:
                stats.nonsimple_escapes += 1

    return "".join(out)


def parse_copy_header(line: str) -> tuple[str, list[str]] | None:
    """Parse a ``COPY schema.table (col, ...) FROM stdin;`` line -> (table, columns)"""
    if not line.startswith("COPY "):
        return None
    try:
        head, _ = line.split(" FROM ", 1)
        table_part, cols_part = head[5:].split("(", 1)
        cols = [c.strip().strip('"') for c in cols_part.rsplit(")", 1)[0].split(",")]
        return table_part.strip(), cols

    except ValueError:
        return None


class CopyTableStream:
    """Iterate decoded rows of one table's COPY block inside a plain-format dump.

    Usage::

        stream = CopyTableStream(dump_path, "rospatent.trademark")
        stream.columns            # column names from the COPY header
        for row in stream:        # list[str | None], aligned with .columns
            ...
        stream.stats              # ReaderStats after (partial) iteration
    """

    def __init__(self, path: str | Path, table: str, buffering: int = 8 * 1024 * 1024):
        self.path = Path(path)
        self.table = table
        self.stats = ReaderStats()
        self._buffering = buffering
        self._fh = open(self.path, "rb", buffering=buffering)
        self.columns = self._seek_to_copy()

    def _seek_to_copy(self) -> list[str]:
        for raw_line in self._fh:
            if not raw_line.startswith(b"COPY "):
                continue

            parsed = parse_copy_header(
                raw_line.decode("utf-8", errors="replace").rstrip()
            )

            if parsed and parsed[0] == self.table:
                return parsed[1]

        self._fh.close()

        raise ValueError(
            f"COPY block for table {self.table!r} not found in {self.path}"
        )

    def __iter__(self) -> Iterator[list[str | None]]:
        stats = self.stats
        ncols = len(self.columns)

        try:
            for raw_line in self._fh:
                if raw_line.startswith(b"\\."):
                    break

                line = raw_line.rstrip(b"\r\n")

                try:
                    text = line.decode("utf-8")
                except UnicodeDecodeError:
                    text = line.decode("utf-8", errors="replace")
                    stats.decode_errors += 1

                tokens = text.split("\t")

                if len(tokens) != ncols:
                    stats.field_count_mismatches += 1
                    continue

                stats.rows += 1

                yield [
                    None if tok == NULL_TOKEN else unescape_copy_field(tok, stats)
                    for tok in tokens
                ]
        finally:
            self._fh.close()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
