"""Split fetched projects into train/test BY PROJECT using the config's split_rule.

Rule `closest_line_share`: try every subset of projects as the test set (keeping
at least one project on each side) and pick the one whose share of total lines
is closest to `test_share`. Ties go to the subset that comes first in a
seed-shuffled project order, so the result is deterministic.

Copies <raw_dir>/<project>/ into <train_dir>/ or <test_dir>/ and writes
<manifest_csv>, which is committed.

Usage: python scripts/split_data.py [--config config/settings.yaml]
"""

from __future__ import annotations

import argparse
import random
import shutil
from itertools import combinations
from pathlib import Path

from fetch_data import count_lines, write_csv
from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings

MAX_EXHAUSTIVE_PROJECTS = 20


def measure(project_dir: Path, extensions: set[str]) -> tuple[int, int]:
    files = [f for f in project_dir.rglob("*") if f.is_file() and f.suffix.lower() in extensions]
    return len(files), sum(count_lines(f) for f in files)


def choose_test_set(lines: dict[str, int], target: float, seed: int) -> set[str]:
    names = sorted(lines)
    if len(names) > MAX_EXHAUSTIVE_PROJECTS:
        raise ValueError(f"{len(names)} projects is too many for exhaustive search; add a heuristic rule")
    random.Random(seed).shuffle(names)
    total = sum(lines.values())

    best: tuple[str, ...] = ()
    best_gap = float("inf")
    for k in range(1, len(names)):
        for subset in combinations(names, k):
            gap = abs(sum(lines[n] for n in subset) / total - target)
            if gap < best_gap:
                best, best_gap = subset, gap
    return set(best)


def reset_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.name == ".gitkeep":
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    settings: Settings = load_settings(args.config)
    data, paths = settings.data, settings.paths
    extensions = {e.lower() for e in data.extensions}

    stats: dict[str, tuple[int, int]] = {}
    for project in data.projects:
        project_dir = paths.raw_dir / project.name
        if not project_dir.is_dir():
            raise FileNotFoundError(f"{project_dir} missing; run scripts/fetch_data.py first")
        stats[project.name] = measure(project_dir, extensions)

    test_set = choose_test_set({n: s[1] for n, s in stats.items()}, data.test_share, data.seed)

    reset_dir(paths.train_dir)
    reset_dir(paths.test_dir)
    rows: list[dict[str, str | int]] = []
    for project in data.projects:
        split = "test" if project.name in test_set else "train"
        dest = (paths.test_dir if split == "test" else paths.train_dir) / project.name
        shutil.copytree(paths.raw_dir / project.name, dest)
        files, lines = stats[project.name]
        rows.append(
            {
                "project": project.name,
                "repo": project.repo,
                "commit": project.commit,
                "split": split,
                "files": files,
                "lines": lines,
            }
        )

    write_csv(paths.manifest_csv, rows)

    total = sum(s[1] for s in stats.values())
    test_lines = sum(stats[n][1] for n in test_set)
    print(f"Rule: {data.split_rule}  target test share {data.test_share:.2%}  seed {data.seed}")
    for row in sorted(rows, key=lambda r: (r["split"], r["project"])):
        print(f"  {row['split']:<5} {row['repo']:<34} {row['lines']:>7} lines")
    print(f"Train: {len(data.projects) - len(test_set)} projects, {total - test_lines} lines")
    print(f"Test:  {len(test_set)} projects, {test_lines} lines")
    print(f"Actual test share: {test_lines / total:.2%} -> {paths.manifest_csv.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
