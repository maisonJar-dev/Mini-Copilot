"""Render the CST of a C++ file as an interactive, collapsible HTML tree.

Defaults to the first source file in the training dir; writes
<figures_dir>/cst_<file>.html. Children are built only when a node is opened,
so large files stay responsive. ERROR nodes are red, MISSING nodes orange, and
a red dot marks any node with an error somewhere below it.

Usage: python tools/cst_tree.py [--file path/to/file.hpp] [--no-macros]
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from tree_sitter import Node

from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings
from mini_copilot.parsing.cst import parse

NAMED, ERROR, MISSING, EXTRA, HAS_ERROR = 1, 2, 4, 8, 16
MAX_LEAF_TEXT = 80


def to_json(node: Node, field: str | None = None) -> list[object]:
    """[type, field, flags, start_row, leaf_text, children] for one node."""
    flags = (
        NAMED * node.is_named
        | ERROR * node.is_error
        | MISSING * node.is_missing
        | EXTRA * node.is_extra
        | HAS_ERROR * node.has_error
    )
    children = [to_json(child, node.field_name_for_child(i)) for i, child in enumerate(node.children)]
    text = None
    if not children:
        raw = (node.text or b"").decode("utf-8", errors="replace")
        text = raw if len(raw) <= MAX_LEAF_TEXT else raw[: MAX_LEAF_TEXT - 1] + "…"
    return [node.type, field, flags, node.start_point.row + 1, text, children]


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ --bg:#fff; --fg:#1f2328; --muted:#6e7781; --field:#8250df; --leaf:#0a3069;
          --err:#fde2e1; --err-fg:#a40e26; --miss:#fff1d6; --line:#d8dee4; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#0d1117; --fg:#e6edf3; --muted:#8b949e; --field:#d2a8ff; --leaf:#a5d6ff;
            --err:#4c1d1d; --err-fg:#ffa198; --miss:#4a3412; --line:#30363d; }} }}
  body {{ background:var(--bg); color:var(--fg); margin:0; font:14px/1.5 ui-monospace, Menlo, monospace; }}
  header {{ position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line);
           padding:12px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }}
  h1 {{ font-size:15px; margin:0; }}
  .stats {{ color:var(--muted); }}
  button {{ font:inherit; padding:2px 10px; cursor:pointer; }}
  main {{ padding:12px 20px 60px; }}
  ul {{ list-style:none; margin:0; padding-left:18px; border-left:1px dotted var(--line); }}
  main > ul {{ border:0; padding:0; }}
  .row {{ cursor:default; white-space:nowrap; padding:0 4px; border-radius:3px; }}
  .row.branch {{ cursor:pointer; }}
  .row:hover {{ background:color-mix(in srgb, var(--fg) 8%, transparent); }}
  .arrow {{ display:inline-block; width:1em; color:var(--muted); }}
  .anon {{ color:var(--muted); }}
  .field {{ color:var(--field); }}
  .leaf {{ color:var(--leaf); }}
  .ln {{ color:var(--muted); font-size:12px; margin-left:8px; }}
  .error {{ background:var(--err); color:var(--err-fg); }}
  .missing {{ background:var(--miss); }}
  .dot {{ color:var(--err-fg); margin-left:4px; }}
</style></head>
<body>
<header>
  <h1>{title}</h1>
  <span class="stats">{stats}</span>
  <button id="next-error">Next ERROR</button>
  <button id="collapse">Collapse all</button>
</header>
<main><ul id="tree"></ul></main>
<script>
const TREE = {data};
const NAMED = 1, ERROR = 2, MISSING = 4, HAS_ERROR = 16;

function row(node) {{
  const [type, field, flags, line, text, children, tip] = node;
  const li = document.createElement("li");
  const div = document.createElement("div");
  if (tip) div.title = tip;
  div.className = "row" + (children.length ? " branch" : "")
    + (flags & ERROR ? " error" : "") + (flags & MISSING ? " missing" : "");
  const arrow = document.createElement("span");
  arrow.className = "arrow";
  arrow.textContent = children.length ? "▸" : "";
  div.append(arrow);
  if (field) {{ const f = document.createElement("span"); f.className = "field"; f.textContent = field + ": "; div.append(f); }}
  const t = document.createElement("span");
  t.className = flags & NAMED ? "" : "anon";
  t.textContent = flags & MISSING ? "MISSING " + type : type;
  div.append(t);
  if (text !== null && text !== type) {{
    const l = document.createElement("span"); l.className = "leaf"; l.textContent = "  " + JSON.stringify(text); div.append(l);
  }}
  if (children.length && (flags & HAS_ERROR) && !(flags & ERROR)) {{
    const d = document.createElement("span"); d.className = "dot"; d.textContent = "●"; d.title = "contains an error"; div.append(d);
  }}
  const ln = document.createElement("span"); ln.className = "ln"; ln.textContent = "L" + line; div.append(ln);
  li.append(div);
  li._node = node;
  if (children.length) div.addEventListener("click", () => toggle(li));
  return li;
}}

function toggle(li, open) {{
  const ul = li.querySelector(":scope > ul");
  const arrow = li.querySelector(":scope > .row > .arrow");
  if (open === undefined) open = !ul || ul.hidden;
  if (open && !ul) {{
    const child = document.createElement("ul");
    for (const c of li._node[5]) child.append(row(c));
    li.append(child);
  }} else if (ul) {{ ul.hidden = !open; }}
  arrow.textContent = open ? "▾" : "▸";
}}

const root = row(TREE);
document.getElementById("tree").append(root);
toggle(root, true);

let searchFrom = null;
document.getElementById("next-error").addEventListener("click", () => {{
  // Depth-first search for the next ERROR/MISSING node after the last one shown.
  const path = [];
  let passed = searchFrom === null;
  function walk(node, trail) {{
    if (passed && (node[2] & (ERROR | MISSING))) {{ path.push(...trail, node); return true; }}
    if (node === searchFrom) passed = true;
    if (!(node[2] & (HAS_ERROR | ERROR | MISSING))) return false;  // no error below: skip branch
    for (const c of node[5]) if (walk(c, [...trail, node])) return true;
    return false;
  }}
  if (!walk(TREE, [])) {{ searchFrom = null; alert("No more errors (search restarts from the top)."); return; }}
  searchFrom = path[path.length - 1];
  let li = root;
  for (const node of path.slice(1)) {{
    toggle(li, true);
    li = [...li.querySelector(":scope > ul").children].find(x => x._node === node);
  }}
  li.scrollIntoView({{ block: "center" }});
  const r = li.querySelector(":scope > .row");
  r.style.outline = "2px solid currentColor";
  setTimeout(() => (r.style.outline = ""), 1500);
}});

document.getElementById("collapse").addEventListener("click", () => {{
  document.getElementById("tree").innerHTML = "";
  const fresh = row(TREE); document.getElementById("tree").append(fresh); toggle(fresh, true);
}});
</script>
</body></html>
"""


def count(node: list[object]) -> tuple[int, int]:
    total, errors, stack = 0, 0, [node]
    while stack:
        n = stack.pop()
        total += 1
        errors += bool(n[2] & (ERROR | MISSING))  # type: ignore[operator]
        stack.extend(n[5])  # type: ignore[arg-type]
    return total, errors


def first_training_file(settings: Settings) -> Path:
    extensions = {e.lower() for e in settings.data.extensions}
    train_dir = settings.paths.train_dir
    files = sorted(p for p in train_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"no source files in {train_dir}; run scripts/fetch_data.py and split_data.py")
    return files[0]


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
    data = to_json(tree.root_node)
    total, errors = count(data)
    shown = source_file.relative_to(REPO_ROOT) if source_file.is_relative_to(REPO_ROOT) else source_file
    stats = f"{total:,} nodes · {errors:,} ERROR/MISSING · macros blanked: {len(macros)}"

    out_dir = settings.paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"cst_{source_file.stem}.html"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(PAGE.format(title=html.escape(f"CST: {shown}"), stats=html.escape(stats), data=payload))
    print(f"{shown}: {stats}\n-> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
