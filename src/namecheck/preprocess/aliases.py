from __future__ import annotations

from dataclasses import dataclass, field

from namecheck.preprocess.text import script_of


@dataclass
class Alias:
    text: str
    kind: str  # main | variant | extracted | desc | latin | cyrillic


@dataclass
class CleanResult:
    aliases: list[Alias] = field(default_factory=list)
    display_name: str = ""
    flags: list[str] = field(default_factory=list)


def split_script_runs(text: str) -> list[tuple[str, str]]:
    tokens = text.split()
    scripts = [script_of(t) for t in tokens]

    if not ({"cyr", "lat"} <= set(scripts)):
        return []

    runs: list[tuple[list[str], str]] = []
    for tok, sc in zip(tokens, scripts):
        if sc == "mixed":
            sc = "lat"

        if runs and runs[-1][1] == sc:
            runs[-1][0].append(tok)
        else:
            runs.append(([tok], sc))

    out = []
    for toks, sc in runs:
        run_text = " ".join(toks)

        if len(run_text.replace(" ", "")) >= 3:
            out.append((run_text, "cyrillic" if sc == "cyr" else "latin"))

    return out
