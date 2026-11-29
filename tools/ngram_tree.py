"""Train an n-gram model on the training set and render its trie as an HTML page.

Every row is one n-gram (its path from the top), with its raw count, its
continuation count (distinct items seen right before it) and the model's
P(item | path above it). Hover a row for the Kneser-Ney breakdown: how each
order, shortest first, mixes its discounted count with the order below.

word: starts at the root; P reads the path as mid-file (no start padding).
letter: starts at "token start" (^), so the tree spells tokens: ^ > r > e > t ...

Usage: python tools/ngram_tree.py [--model word|letter] [--depth N] [--top N] [--min-count N]
"""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Sequence
from pathlib import Path

from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings
from mini_copilot.parsing.cst import parse
from mini_copilot.parsing.ngram import BOS, EOS, KneserNey, LetterModel, WordModel
from mini_copilot.parsing.ngram.trie import Node

SHOWN = {BOS: "^", EOS: "$", " ": "␠", "\n": "⏎", "\t": "⇥"}


def train(settings: Settings, kind: str, order: int, macros: list[str]) -> tuple[KneserNey[str], int]:
    extensions = {e.lower() for e in settings.data.extensions}
    files = [p for p in sorted(settings.paths.train_dir.rglob("*")) if p.is_file() and p.suffix.lower() in extensions]
    if not files:
        raise FileNotFoundError(
            f"no source files in {settings.paths.train_dir}; run scripts/fetch_data.py and split_data.py"
        )
    model = WordModel(order) if kind == "word" else LetterModel(order)
    for path in files:
        model.train(parse(path.read_bytes(), macros))
    model.fit()
    return model.lm, len(files)


def breakdown(lm: KneserNey[str], item: str, history: Sequence[str], pad: bool) -> tuple[float, str]:
    """P(item | history) and one line per order showing how it was built."""
    contexts = lm._contexts(history, pad)
    vocab = len(lm.trie.root.children or ())
    p = 1.0 / vocab
    lines = [f"uniform over {vocab:,} items: {p:.2e}"]
    for k, node in enumerate(contexts):
        if node is None or node.total == 0:
            lines.append(f"order {k + 1}: context unseen, keep {p:.2e}")
            continue
        child = node.child(item)
        c = lm._weight(child, k + 1) if child is not None else 0
        d = lm.discounts[k]
        kind = "count" if k + 1 == lm.order else "cont"
        p = max(c - d, 0) / node.total + d * node.types / node.total * p
        lines.append(
            f"order {k + 1}: max({kind} {c} - D {d:.2f}, 0)/{node.total:,} + D·{node.types:,}/{node.total:,}·below = {p:.2e}"
        )
    return p, "\n".join(lines)


def to_json(
    lm: KneserNey[str], node: Node[str], path: list[str], depth: int, args: argparse.Namespace, pad: bool, prefix: int
) -> list[object]:
    """[label, count, cont, prob, tip, children, hidden] for one trie node."""
    label = SHOWN.get(path[-1], path[-1]) if len(path) > prefix else ("^ token start" if path else "(root)")
    prob, tip = (
        breakdown(lm, path[-1], path[prefix:-1] if not pad else path[:-1], pad) if len(path) > prefix else (1.0, "")
    )
    kids = sorted((node.children or {}).items(), key=lambda kv: -kv[1].count)
    kids = [(item, child) for item, child in kids if item != BOS and child.count >= args.min_count]
    hidden = max(len(kids) - args.top, 0)
    children = (
        [to_json(lm, child, [*path, item], depth + 1, args, pad, prefix) for item, child in kids[: args.top]]
        if depth < args.depth
        else []
    )
    if depth >= args.depth:
        hidden = len(kids)
    return [label, node.count, node.cont, prob, tip, children, hidden]


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ --bg:#fff; --fg:#1f2328; --muted:#6e7781; --bar:#0969da; --line:#d8dee4; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#0d1117; --fg:#e6edf3; --muted:#8b949e; --bar:#58a6ff; --line:#30363d; }} }}
  body {{ background:var(--bg); color:var(--fg); margin:0; font:14px/1.6 ui-monospace, Menlo, monospace; }}
  header {{ position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line); padding:12px 20px; }}
  h1 {{ font-size:15px; margin:0 0 4px; }}
  .stats {{ color:var(--muted); font-size:13px; }}
  main {{ padding:12px 20px 60px; }}
  ul {{ list-style:none; margin:0; padding-left:20px; border-left:1px dotted var(--line); }}
  main > ul {{ border:0; padding:0; }}
  .row {{ display:flex; gap:12px; align-items:center; white-space:nowrap; padding:0 4px; border-radius:3px; }}
  .row.branch {{ cursor:pointer; }}
  .row:hover {{ background:color-mix(in srgb, var(--fg) 8%, transparent); }}
  .arrow {{ width:1em; color:var(--muted); }}
  .label {{ min-width:9em; font-weight:600; }}
  .num {{ color:var(--muted); min-width:7.5em; text-align:right; font-variant-numeric:tabular-nums; }}
  .bar {{ width:120px; height:8px; background:color-mix(in srgb, var(--bar) 15%, transparent); border-radius:4px; overflow:hidden; }}
  .bar > i {{ display:block; height:100%; background:var(--bar); }}
  .p {{ min-width:4.5em; text-align:right; font-variant-numeric:tabular-nums; }}
  .more {{ color:var(--muted); padding-left:1.5em; font-size:13px; }}
</style></head>
<body>
<header><h1>{title}</h1><div class="stats">{stats}</div></header>
<main><ul id="tree"></ul></main>
<script>
const TREE = {data};
const fmt = n => n.toLocaleString();
function cell(cls, text) {{ const s = document.createElement("span"); s.className = cls; s.textContent = text; return s; }}
function row(node, isRoot) {{
  const [label, count, cont, prob, tip, children, hidden] = node;
  const li = document.createElement("li");
  const div = document.createElement("div");
  div.className = "row" + (children.length ? " branch" : "");
  if (tip) div.title = tip;
  div.append(cell("arrow", children.length ? "▸" : ""), cell("label", label),
             cell("num", "count " + fmt(count)), cell("num", "cont " + fmt(cont)));
  if (!isRoot) {{
    const bar = document.createElement("span"); bar.className = "bar";
    const fill = document.createElement("i"); fill.style.width = (100 * prob).toFixed(1) + "%"; bar.append(fill);
    div.append(bar, cell("p", (100 * prob).toFixed(prob < 0.01 ? 2 : 1) + "%"));
  }}
  li.append(div); li._node = node;
  if (children.length) div.addEventListener("click", () => toggle(li));
  return li;
}}
function toggle(li, open) {{
  const ul = li.querySelector(":scope > ul");
  const arrow = li.querySelector(":scope > .row > .arrow");
  if (open === undefined) open = !ul || ul.hidden;
  if (open && !ul) {{
    const child = document.createElement("ul");
    for (const c of li._node[5]) child.append(row(c, false));
    const hidden = li._node[6];
    if (hidden) {{ const m = document.createElement("li"); m.className = "more"; m.textContent = "+ " + fmt(hidden) + " more not shown"; child.append(m); }}
    li.append(child);
  }} else if (ul) {{ ul.hidden = !open; }}
  arrow.textContent = open ? "▾" : "▸";
}}
const root = row(TREE, true);
document.getElementById("tree").append(root);
toggle(root, true);
</script>
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=["word", "letter"], default="word")
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--depth", type=int, help="levels to include (default: word 4, letter 6)")
    parser.add_argument("--top", type=int, default=12, help="children shown per node, by count")
    parser.add_argument("--min-count", type=int, default=2, help="hide n-grams seen fewer times")
    parser.add_argument("--no-macros", action="store_true", help="parse without blanking macro_stubs")
    args = parser.parse_args()
    args.depth = args.depth or (4 if args.model == "word" else 6)

    settings = load_settings(args.config)
    macros = [] if args.no_macros else settings.parsing.macro_stubs
    lm, n_files = train(settings, args.model, args.order, macros)

    if args.model == "letter":
        start, pad = [BOS], True
        top = lm.trie.find(start)
    else:
        start, pad = [], False
        top = lm.trie.root
    assert top is not None
    data = to_json(lm, top, start, 0, args, pad, len(start))

    discounts = ", ".join(f"{d:.2f}" for d in lm.discounts)
    stats = (
        f"{n_files} training files · order {lm.order} · {len(lm.trie):,} trie nodes · "
        f"vocab {len(lm.vocab):,} · discounts D1..D{lm.order}: {discounts} · "
        f"showing depth {args.depth}, top {args.top} per node, count ≥ {args.min_count} · hover a row for the KN breakdown"
    )
    out_dir = settings.paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ngram_{args.model}.html"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    title = f"{args.model.capitalize()} n-gram trie"
    out.write_text(PAGE.format(title=html.escape(title), stats=html.escape(stats), data=payload))
    print(f"{stats}\n-> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
