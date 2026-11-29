"""Render the AST view of a C++ file as an interactive, collapsible HTML tree.

The AST view is the CST with punctuation and comments dropped: named nodes are
kept, and an anonymous token survives only if it fills a field (the `+` in
`operator: +`). Hover a token to see its slot, the training key the AST model
sees for it (see mini_copilot.parsing.ast). Same page and colours as cst_tree.py.

Usage: python tools/ast_tree.py [--file path/to/file.hpp] [--no-macros]
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from tree_sitter import Node

from cst_tree import ERROR, EXTRA, HAS_ERROR, MAX_LEAF_TEXT, MISSING, NAMED, PAGE, count, first_training_file
from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, load_settings
from mini_copilot.parsing.ast import Slot, is_skipped, slots
from mini_copilot.parsing.cst import parse


def describe(slot: Slot) -> str:
    frames = " > ".join(f.type + (f"[{f.field}]" if f.field else "") for f in slot.frames) or "(none)"
    return f"slot: {frames}\nfield: {slot.field}" + ("\nin ERROR" if slot.in_error else "")


def kept(node: Node, field: str | None) -> bool:
    return not is_skipped(node) and (node.is_named or field is not None) and not (node.is_missing and not node.is_named)


def to_json(node: Node, tips: dict[tuple[int, int], str], field: str | None = None) -> list[object]:
    """[type, field, flags, start_row, leaf_text, children, tooltip] for one kept node."""
    flags = (
        NAMED * node.is_named
        | ERROR * node.is_error
        | MISSING * node.is_missing
        | EXTRA * node.is_extra
        | HAS_ERROR * node.has_error
    )
    children = [
        to_json(child, tips, f)
        for i, child in enumerate(node.children)
        if kept(child, f := node.field_name_for_child(i))
    ]
    text = tip = None
    if node.child_count == 0:
        raw = (node.text or b"").decode("utf-8", errors="replace")
        text = raw if len(raw) <= MAX_LEAF_TEXT else raw[: MAX_LEAF_TEXT - 1] + "…"
        tip = tips.get((node.start_byte, node.end_byte))
    return [node.type, field, flags, node.start_point.row + 1, text, children, tip]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--file", type=Path, help="C++ file to render (default: first training file)")
    parser.add_argument("--no-macros", action="store_true", help="parse without blanking macro_stubs")
    args = parser.parse_args()

    settings = load_settings(args.config)
    source_file = (args.file or first_training_file(settings)).resolve()
    macros = [] if args.no_macros else settings.parsing.macro_stubs

    tree = parse(source_file.read_bytes(), macros)
    tips = {(s.token.start_byte, s.token.end_byte): describe(s.slot) for s in slots(tree)}
    data = to_json(tree.root_node, tips)
    total, errors = count(data)
    cst_total, _ = count(_cst_size(tree.root_node))
    shown = source_file.relative_to(REPO_ROOT) if source_file.is_relative_to(REPO_ROOT) else source_file
    stats = (
        f"{total:,} AST nodes (of {cst_total:,} in the CST) · {errors:,} ERROR/MISSING · "
        f"macros blanked: {len(macros)} · hover a token for its slot"
    )

    out_dir = settings.paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ast_{source_file.stem}.html"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(PAGE.format(title=html.escape(f"AST: {shown}"), stats=html.escape(stats), data=payload))
    print(f"{shown}: {stats}\n-> {out.relative_to(REPO_ROOT)}")


def _cst_size(node: Node) -> list[object]:
    return [None, None, 0, 0, None, [_cst_size(c) for c in node.children]]


if __name__ == "__main__":
    main()
