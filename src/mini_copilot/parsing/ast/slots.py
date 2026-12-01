"""AST view of the CST: the slot each token fills.

A slot is the named nodes that already exist before a token is typed, plus the
field of the last one that the token starts. Training reads the slot of every
token in a full file (slots); prediction reads the slot of the next token at
the cursor in a repaired prefix (slot_at). Both build it with _slot, so the
training key and the live key are made the same way.

"Already exist" means the node starts before the token. A node that starts AT
the token (return_statement at `return`) is opened by it and is unknown until
it is typed, so it is dropped. Left-recursive nodes still leak: in `a + b` the
binary_expression starts at `a`, so the slot of `+` includes it, while the live
prefix `a` has no binary_expression yet.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from tree_sitter import Node, Tree

from mini_copilot.parsing.cst.parser import Frame, Token, to_token

Path = list[tuple[Node, str | None]]


@dataclass(frozen=True, slots=True)
class Slot:
    frames: tuple[Frame, ...]
    field: str | None
    in_error: bool

    def key(self, depth: int) -> tuple[tuple[Frame, ...], str | None]:
        return (self.frames[-depth:] if depth > 0 else (), self.field)


@dataclass(frozen=True, slots=True)
class Sample:
    slot: Slot
    token: Token


def is_skipped(node: Node) -> bool:
    """Comments. tree-sitter also flags some ERROR nodes as extra; those are kept."""
    return node.is_extra and not node.is_error


def _slot(path: Path, start: int) -> Slot:
    """Split a root-to-leaf path at the first node starting at or after `start`."""
    k = next((i for i, (node, _) in enumerate(path) if node.start_byte >= start), len(path))
    frames = tuple(Frame(node.type, field) for node, field in path[:k] if node.is_named)
    field = path[k][1] if k < len(path) else None
    return Slot(frames, field, any(node.is_error for node, _ in path))


def slots(tree: Tree) -> Iterator[Sample]:
    """Yield every token with its slot, in source order. Comments and MISSING are skipped."""
    if tree.root_node.child_count == 0:
        return
    cursor = tree.walk()
    path: Path = [(cursor.node, None)]
    while True:
        node = cursor.node
        if node.child_count == 0:
            if not (node.is_missing or is_skipped(node)):
                slot = _slot(path, node.start_byte)
                yield Sample(slot, to_token(node, path[-1][1], slot.in_error))
        elif cursor.goto_first_child():
            path.append((cursor.node, cursor.field_name))
            continue
        while not cursor.goto_next_sibling():
            path.pop()
            if not cursor.goto_parent():
                return
        path[-1] = (cursor.node, cursor.field_name)


def _ends_missing(node: Node) -> bool:
    while node.child_count:
        node = node.children[-1]
    return node.is_missing


def slot_at(tree: Tree, cursor_byte: int) -> Slot:
    """Slot of the next token at the cursor.

    The next token is the first leaf ending after the cursor, or a zero-width
    MISSING node at it. In a repaired tree (parse(..., repair=True)) that leaf is the parser's guess
    (MISSING) or a closer the repair appended, both of which sit in the slot
    the user is about to fill. Whitespace before the cursor is skipped first:
    tree-sitter puts a MISSING node right after the last token, not at the cursor.
    """
    node = tree.root_node
    text, base = node.text or b"", node.start_byte
    while cursor_byte > base and text[cursor_byte - base - 1 : cursor_byte - base].isspace():
        cursor_byte -= 1
    path: Path = [(node, None)]
    while node.child_count:
        for i, child in enumerate(node.children):
            if not is_skipped(child) and (
                child.end_byte > cursor_byte
                or child.start_byte >= cursor_byte
                or (child.end_byte == cursor_byte and _ends_missing(child))
            ):
                path.append((child, node.field_name_for_child(i)))
                node = child
                break
        else:
            return _slot(path, cursor_byte)
    return _slot(path, node.start_byte) if len(path) > 1 else _slot(path, cursor_byte)
