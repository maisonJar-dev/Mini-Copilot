"""Blank macros tree-sitter cannot parse, since it never runs the preprocessor."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache

from mini_copilot.parsing.cst.lexing import code_mask, to_bytes


@cache
def _macro_pattern(names: frozenset[str]) -> re.Pattern[bytes]:
    alternatives = b"|".join(re.escape(n.encode()) for n in sorted(names, key=len, reverse=True))
    return re.compile(rb"\b(?:" + alternatives + rb")\b")


def blank_macros(source: str | bytes, names: Iterable[str]) -> bytes:
    """Overwrite uses of the named macros (and a following `(...)`) with spaces.

    Length and newlines are kept, so every byte offset and line number still
    points at the same place in the original file. Comments, strings and #
    lines (where the macros are defined) are left untouched.
    """
    raw = to_bytes(source)
    names = frozenset(names)
    if not names:
        return raw
    mask = code_mask(raw)
    out = bytearray(raw)
    for m in _macro_pattern(names).finditer(raw):
        if mask[m.start()]:
            continue
        end = m.end()
        args = end
        while args < len(raw) and raw[args] in b" \t":
            args += 1
        if args < len(raw) and raw[args] == ord("(") and not mask[args]:
            depth = 0
            for i in range(args, len(raw)):
                if mask[i]:
                    continue
                depth += (raw[i] == ord("(")) - (raw[i] == ord(")"))
                if depth == 0:
                    end = i + 1
                    break
        out[m.start() : end] = bytes(b if b == ord("\n") else ord(" ") for b in raw[m.start() : end])
    return bytes(out)
