"""Lexical regions of C++ text: which bytes are code, and which are comments,
strings or preprocessor lines. Shared by macro blanking and prefix repair, so
both agree on what counts as code.
"""

from __future__ import annotations

import re

SKIPPED = re.compile(
    rb"""
      (?P<num>\b\d[\w']*)                                # number; ' is a digit separator, not a char
    | (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*.*?(?:(?P<block_end>\*/)|\Z))
    | (?P<raw_string>R"(?P<delim>[^\s()\\]{0,16})\(.*?(?:(?P<raw_end>\)(?P=delim)")|\Z))
    | (?P<string>"(?:\\.|[^"\\\n])*(?P<string_end>")?)
    | (?P<char>'(?:\\.|[^'\\\n])*(?P<char_end>')?)
    | (?P<directive>^[ \t]*\#(?:\\\r?\n|[^\n])*)         # preprocessor line + \-continuations
    """,
    re.DOTALL | re.MULTILINE | re.VERBOSE,
)
SKIPPED_OR_BRACKET = re.compile(SKIPPED.pattern + rb"| (?P<bracket>[()\[\]{}])", SKIPPED.flags)


def to_bytes(source: str | bytes) -> bytes:
    return source.encode("utf-8") if isinstance(source, str) else source


def code_mask(source: bytes) -> bytearray:
    """One byte per source byte: 1 where it is not plain code (comment, string, # line)."""
    mask = bytearray(len(source))
    for m in SKIPPED.finditer(source):
        if m.lastgroup != "num":
            mask[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
    return mask
