"""Concrete syntax tree for C++, built with tree-sitter. Positions are UTF-8 byte offsets."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache

import tree_sitter_cpp
from tree_sitter import Language, Node, Parser, Tree

from mini_copilot.parsing.cst.lexing import to_bytes
from mini_copilot.parsing.cst.macros import blank_macros
from mini_copilot.parsing.cst.repair import ClosingScanner, FreshScanner


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    type: str
    start_byte: int
    end_byte: int
    start_point: tuple[int, int]
    field: str | None
    is_named: bool
    is_missing: bool
    in_error: bool


@dataclass(frozen=True, slots=True)
class Frame:
    type: str
    field: str | None


@cache
def _parser() -> Parser:
    return Parser(Language(tree_sitter_cpp.language()))


def parse(
    source: str | bytes,
    macros: Iterable[str] = (),
    *,
    repair: bool = False,
    scanner: ClosingScanner | None = None,
) -> Tree:
    """Parse C++ source. `macros` are blanked first; `repair` closes what is open at the end (repair.py)."""
    raw = to_bytes(source)
    if macros:
        raw = blank_macros(raw, macros)
    if repair:
        raw += (scanner or FreshScanner()).suffix(raw)
    return _parser().parse(raw)


def to_token(node: Node, field: str | None, in_error: bool) -> Token:
    return Token(
        text=node.text.decode("utf-8", errors="replace") if node.text else "",
        type=node.type,
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        start_point=(node.start_point.row, node.start_point.column),
        field=field,
        is_named=node.is_named,
        is_missing=node.is_missing,
        in_error=in_error or node.is_error,
    )


def tokens(tree: Tree, *, comments: bool = False, missing: bool = False) -> Iterator[Token]:
    """Leaf tokens in source order. Comments and MISSING nodes are skipped unless asked for."""
    cursor = tree.walk()
    error_depths: list[int] = []
    depth = 0
    while True:
        node = cursor.node
        if node.is_error:
            error_depths.append(depth)
        if node.child_count == 0:
            keep = (comments or node.type != "comment") and (missing or not node.is_missing)
            if keep:
                yield to_token(node, cursor.field_name, bool(error_depths))
        elif cursor.goto_first_child():
            depth += 1
            continue
        while not cursor.goto_next_sibling():
            if error_depths and error_depths[-1] == depth:
                error_depths.pop()
            if not cursor.goto_parent():
                return
            depth -= 1
        if error_depths and error_depths[-1] == depth:
            error_depths.pop()
