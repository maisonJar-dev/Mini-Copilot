"""Concrete syntax tree for C++, built with tree-sitter.

The CST is the source of truth for tokens: its leaves are the word tokens, and
the named nodes + field labels above the cursor are the AST model's context.
tree-sitter always returns a tree, even for broken or half-typed code; damage
shows up as ERROR nodes (unparseable text) and MISSING nodes (zero-width tokens
the parser assumed, e.g. a `)` or `;` the user has not typed yet).

All positions are UTF-8 byte offsets into the parsed source. Text clean-up
before parsing lives in macros.py (blanking) and repair.py (closing the prefix).
"""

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
    is_extra: bool
    is_missing: bool
    in_error: bool


@dataclass(frozen=True, slots=True)
class Frame:
    type: str
    field: str | None


@dataclass(frozen=True, slots=True)
class ASTContext:
    frames: tuple[Frame, ...]
    token: Token | None
    in_error: bool

    def key(self, depth: int) -> tuple[Frame, ...]:
        return self.frames[-depth:] if depth > 0 else ()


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
    """Parse C++ source. Both clean-up steps are optional and off by default.

    macros: names to blank before parsing (see blank_macros); empty skips the step.
    repair: treat the source as a prefix cut at the cursor and close what is
    still open after it (see repair.py). `scanner` is used only when repair is on.
    """
    raw = to_bytes(source)
    if macros:
        raw = blank_macros(raw, macros)
    if repair:
        raw += (scanner or FreshScanner()).suffix(raw)
    return _parser().parse(raw)


def parse_prefix(prefix: str | bytes, macros: Iterable[str] = (), scanner: ClosingScanner | None = None) -> Tree:
    """parse(..., repair=True): code cut off at the cursor, closed after it.

    Use len(prefix in bytes) as the cursor for ast_context. The added text sits
    entirely after the cursor, so no token before it changes. For live typing,
    pass the same CheckpointScanner on every keystroke.
    """
    return parse(prefix, macros, repair=True, scanner=scanner)


def _token(node: Node, field: str | None, in_error: bool) -> Token:
    return Token(
        text=node.text.decode("utf-8", errors="replace") if node.text else "",
        type=node.type,
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        start_point=(node.start_point.row, node.start_point.column),
        field=field,
        is_named=node.is_named,
        is_extra=node.is_extra,
        is_missing=node.is_missing,
        in_error=in_error or node.is_error,
    )


def tokens(tree: Tree, *, comments: bool = False, missing: bool = False) -> Iterator[Token]:
    """Yield leaf tokens in source order.

    Comments and MISSING nodes are skipped unless asked for: comments are noise
    for most n-gram training, and MISSING tokens have no text in the source.
    """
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
                yield _token(node, cursor.field_name, bool(error_depths))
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


def ast_context(tree: Tree, cursor_byte: int) -> ASTContext:
    """Named ancestors + field labels of the token at or just before the cursor.

    That token is the one being typed (cursor inside it) or the last one
    finished (cursor between tokens). MISSING nodes are never chosen.
    """
    cursor = tree.walk()
    path: list[tuple[Node, str | None]] = [(cursor.node, None)]
    while cursor.goto_first_child():
        chosen: tuple[Node, str | None] | None = None
        while cursor.node.start_byte < cursor_byte:
            if not cursor.node.is_missing:
                chosen = (cursor.node, cursor.field_name)
            if not cursor.goto_next_sibling():
                break
        if chosen is None:
            break
        path.append(chosen)
        cursor = chosen[0].walk()

    leaf, leaf_field = path[-1]
    in_error = any(node.is_error for node, _ in path)
    is_leaf = leaf.child_count == 0 and len(path) > 1
    token = _token(leaf, leaf_field, in_error) if is_leaf else None
    ancestors = path[:-1] if token is not None else path
    frames = tuple(Frame(n.type, f) for n, f in ancestors if n.is_named)
    return ASTContext(frames=frames, token=token, in_error=in_error)
