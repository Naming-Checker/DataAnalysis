"""
Windows encoding shim: default text-mode file opens to UTF-8

epitran/g2p_en/panphon open their bundled data files without ``encoding=`` —
on Windows the locale default (cp1251/cp1252) breaks on their UTF-8 content
(e.g. panphon's ipa_all.csv via ``importlib.resources ….open()``)

Production runs with ``PYTHONUTF8=1`` (see docs/integration.md). This shim covers
dev boxes where UTF-8 mode is off: it wraps ``io.open``/``builtins.open`` and the
pathlib accessor (Python 3.10 captures ``io.open`` at class-definition time) so
text-mode opens without an explicit encoding get UTF-8

No-op outside Windows or when UTF-8 mode is already active. Imported by
``namecheck/__init__`` and ``tests/conftest.py``
"""

from __future__ import annotations

import builtins
import io
import pathlib
import sys

_PATCHED = False


def _needs_patch() -> bool:
    if sys.platform != "win32" or sys.flags.utf8_mode:
        return False

    import locale

    return (locale.getpreferredencoding(False) or "").lower().replace("-", "") != "utf8"


def _wrap(orig):
    def utf8_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding in (None, "locale") and "b" not in str(mode):
            encoding = "utf-8"

        return orig(file, mode, buffering, encoding, *args, **kwargs)

    return utf8_open


def apply() -> None:
    global _PATCHED

    if _PATCHED or not _needs_patch():
        return
    _PATCHED = True

    wrapped = _wrap(io.open)
    io.open = wrapped  # Python 3.11+: pathlib calls io.open directly
    builtins.open = wrapped

    accessor = getattr(pathlib, "_NormalAccessor", None)  # Python 3.10 pathlib

    if accessor is not None and hasattr(accessor, "open"):
        accessor.open = staticmethod(wrapped)


apply()
