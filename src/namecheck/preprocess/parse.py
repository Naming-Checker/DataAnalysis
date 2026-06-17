from __future__ import annotations

import json
import re

_LIST_SPLIT = re.compile(r'"\s*,\s*"')


def parse_mark_field(raw: str | None) -> list[str]:
    if raw is None:
        return []

    s = raw.strip()

    if not s:
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            val = json.loads(s, strict=False)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]

        except (json.JSONDecodeError, ValueError):
            inner = s[1:-1].strip()

            if inner.startswith('"') and inner.endswith('"'):
                inner = inner[1:-1]

            return [p.strip() for p in _LIST_SPLIT.split(inner) if p.strip()]

    return [s]
