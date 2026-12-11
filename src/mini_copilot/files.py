from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path


def source_files(directory: Path, extensions: Iterable[str]) -> list[Path]:
    wanted = {e.lower() for e in extensions}
    return [p for p in sorted(directory.rglob("*")) if p.is_file() and p.suffix.lower() in wanted]


def count_lines(path: Path) -> int:
    return path.read_text(encoding="utf-8", errors="replace").count("\n")


def write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
