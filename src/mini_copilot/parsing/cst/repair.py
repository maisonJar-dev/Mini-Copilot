"""Close what is still open at the cursor, so truncated code parses cleanly.

A scanner walks the prefix, keeping a stack of open brackets and a count of
open #if blocks, then turns what is left into a suffix to append after the
cursor. ClosingScanner owns that scan; subclasses only decide where a scan
starts from (byte 0, a saved checkpoint, or later an editor's edit events).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from mini_copilot.parsing.cst.lexing import SKIPPED_OR_BRACKET, to_bytes

_CLOSER = {ord("("): b")", ord("["): b"]", ord("{"): b"}"}
_OPEN_IF = re.compile(rb"^[ \t]*#[ \t]*if(?:n?def)?\b")
_ENDIF = re.compile(rb"^[ \t]*#[ \t]*endif\b")


@dataclass(frozen=True, slots=True)
class ScanState:
    pos: int  # always the end of a finished match, so a scan can resume here
    brackets: tuple[int, ...] = ()
    open_ifs: int = 0


START = ScanState(0)


class ClosingScanner(ABC):
    """Template for scanners: `suffix` runs the scan, subclasses pick the start.

    Subclasses implement `_resume_from` and may set `checkpoint_every` and
    override `_save` to keep states for later calls.
    """

    checkpoint_every: int | None = None

    @abstractmethod
    def _resume_from(self, raw: bytes) -> ScanState:
        """State to start scanning `raw` from; everything before it is trusted."""

    def _save(self, state: ScanState) -> None:  # noqa: B027  (optional hook, no-op by default)
        """Called with a resumable state every `checkpoint_every` bytes."""

    def suffix(self, prefix: str | bytes) -> bytes:
        """Text that closes whatever is still open at the end of `prefix`.

        Closes an unfinished comment or string, then open brackets innermost
        first (`}` gets a `;` before it so the last statement is complete),
        then open #if blocks.
        """
        raw = to_bytes(prefix)
        state = self._resume_from(raw)
        stack, open_ifs = list(state.brackets), state.open_ifs
        every = self.checkpoint_every
        next_save = state.pos + every if every else None
        tail: re.Match[bytes] | None = None

        for m in SKIPPED_OR_BRACKET.finditer(raw, state.pos):
            if m["bracket"]:
                byte = raw[m.start()]
                if byte in _CLOSER:
                    stack.append(byte)
                elif stack and _CLOSER[stack[-1]][0] == byte:
                    stack.pop()
            elif m["directive"]:
                if _OPEN_IF.match(m[0]):
                    open_ifs += 1
                elif _ENDIF.match(m[0]) and open_ifs:
                    open_ifs -= 1
            if m.end() == len(raw):
                tail = m  # may still grow as the user types: never saved
            elif next_save is not None and every and m.end() >= next_save:
                self._save(ScanState(m.end(), tuple(stack), open_ifs))
                next_save = m.end() + every

        return _closing_text(tail, stack, open_ifs)


class FreshScanner(ClosingScanner):
    """No memory: every call scans from byte 0. For independent cut points."""

    def _resume_from(self, raw: bytes) -> ScanState:
        return START


class CheckpointScanner(ClosingScanner):
    """For a prefix that changes a little at a time; keep one per open file.

    Saves states every `checkpoint_every` bytes. A new prefix is compared with
    the previous one, and the scan resumes from the last checkpoint before the
    first changed byte instead of from byte 0.
    """

    def __init__(self, checkpoint_every: int = 4096) -> None:
        self.checkpoint_every = checkpoint_every
        self._text = b""
        self._states = [START]

    def _resume_from(self, raw: bytes) -> ScanState:
        unchanged = _common_prefix_len(self._text, raw)
        # A checkpoint at pos relied on byte pos to end its last match, so that
        # byte must be unchanged too: keep only pos < unchanged.
        while len(self._states) > 1 and self._states[-1].pos >= unchanged:
            self._states.pop()
        self._text = raw
        return self._states[-1]

    def _save(self, state: ScanState) -> None:
        self._states.append(state)


def closing_suffix(prefix: str | bytes) -> bytes:
    """One-off ClosingScanner.suffix with no memory between calls."""
    return FreshScanner().suffix(prefix)


def _common_prefix_len(a: bytes, b: bytes) -> int:
    if b.startswith(a):
        return len(a)  # typed at the end
    if a.startswith(b):
        return len(b)  # deleted at the end, or cursor moved back
    lo, hi = 0, min(len(a), len(b))  # edited in the middle: a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if a[:mid] == b[:mid] else (lo, mid)
    return lo


def _closing_text(tail: re.Match[bytes] | None, stack: list[int], open_ifs: int) -> bytes:
    suffix = bytearray()
    if tail is not None:
        if tail["line_comment"] or tail["directive"]:
            suffix += b"\n"
        elif tail["block_comment"] and not tail["block_end"]:
            suffix += b"*/"
        elif tail["raw_string"] and not tail["raw_end"]:
            suffix += b")" + tail["delim"] + b'"'
        elif tail["string"] and not tail["string_end"]:
            suffix += b'"'
        elif tail["char"] and not tail["char_end"]:
            suffix += b"'"
    for opener in reversed(stack):
        suffix += b";}" if opener == ord("{") else _CLOSER[opener]
    suffix += b"\n#endif" * open_ifs
    return bytes(suffix)
