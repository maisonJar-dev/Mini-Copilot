"""Fetch every project in config/settings.yaml at its pinned commit.

Keeps only C++ source/header files under each project's `paths`, skipping
`exclude_dirs`, and writes them to <raw_dir>/<owner>__<repo>/. Records what was
fetched in <sources_csv>, which is committed; the code itself is not.

Usage: python scripts/fetch_data.py [--config config/settings.yaml]
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "settings.yaml"
LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "LICENCE", "license.txt")


class Project(BaseModel):
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    paths: list[str] = Field(min_length=1)

    @property
    def name(self) -> str:
        return self.repo.replace("/", "__")


class DataConfig(BaseModel):
    test_share: float = Field(gt=0, lt=1)
    seed: int
    split_rule: Literal["closest_line_share"]
    extensions: list[str]
    exclude_dirs: list[str]
    projects: list[Project] = Field(min_length=2)


class PathsConfig(BaseModel):
    raw_dir: Path
    train_dir: Path
    test_dir: Path
    sources_csv: Path
    manifest_csv: Path


class Settings(BaseModel):
    paths: PathsConfig
    data: DataConfig


def load_settings(config_path: Path) -> Settings:
    settings = Settings.model_validate(yaml.safe_load(config_path.read_text()))
    for field in PathsConfig.model_fields:
        value: Path = getattr(settings.paths, field)
        if not value.is_absolute():
            setattr(settings.paths, field, REPO_ROOT / value)
    return settings


def is_cpp(path: Path, extensions: set[str]) -> bool:
    return path.suffix.lower() in extensions


def collect_files(checkout: Path, project: Project, data: DataConfig) -> list[Path]:
    """Return source files (relative to checkout) selected by the project's paths."""
    extensions = {e.lower() for e in data.extensions}
    excluded = {d.lower() for d in data.exclude_dirs}
    selected: set[Path] = set()
    for rel in project.paths:
        target = checkout / rel
        if target.is_file():
            if is_cpp(target, extensions):
                selected.add(target.relative_to(checkout))
        elif target.is_dir():
            for f in target.rglob("*"):
                inner = f.relative_to(target).parts[:-1]
                if f.is_file() and is_cpp(f, extensions) and not excluded & {p.lower() for p in inner}:
                    selected.add(f.relative_to(checkout))
        else:
            raise FileNotFoundError(f"{project.repo}@{project.commit[:7]}: path '{rel}' not found")
    if not selected:
        raise ValueError(f"{project.repo}: no C++ files matched {project.paths}")
    return sorted(selected)


def count_lines(path: Path) -> int:
    return path.read_text(encoding="utf-8", errors="replace").count("\n")


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def checkout_commit(project: Project, dest: Path) -> None:
    git("init", "-q", cwd=dest)
    git("remote", "add", "origin", f"https://github.com/{project.repo}.git", cwd=dest)
    git("fetch", "-q", "--depth", "1", "origin", project.commit, cwd=dest)
    git("checkout", "-q", "FETCH_HEAD", cwd=dest)


def find_license(checkout: Path) -> Path | None:
    return next((checkout / n for n in LICENSE_NAMES if (checkout / n).is_file()), None)


def license_label(license_file: Path | None) -> str:
    if license_file is None:
        return "UNKNOWN (check source headers)"
    text = " ".join(license_file.read_text(encoding="utf-8", errors="replace").split()).lower()
    if "apache license" in text:
        return "Apache-2.0"
    if "permission is hereby granted, free of charge" in text:
        return "MIT"
    if "redistribution and use in source and binary forms" in text:
        return "BSD-3-Clause" if "neither the name" in text else "BSD-2-Clause"
    if "provided 'as-is'" in text and "altered source versions" in text:
        return "Zlib"
    return f"UNRECOGNIZED ({license_file.name})"


def fetch_project(project: Project, settings: Settings) -> dict[str, str | int]:
    out_dir = settings.paths.raw_dir / project.name
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp)
        checkout_commit(project, checkout)
        files = collect_files(checkout, project, settings.data)
        found = find_license(checkout)

        if out_dir.exists():
            shutil.rmtree(out_dir)
        for rel in files:
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(checkout / rel, out_dir / rel)
        license_file = None
        if found is not None:
            license_file = Path(shutil.copy2(found, out_dir / found.name))

    return {
        "project": project.name,
        "repo": project.repo,
        "commit": project.commit,
        "url": f"https://github.com/{project.repo}/tree/{project.commit}",
        "license": license_label(license_file),
        "paths": ";".join(project.paths),
        "files": len(files),
        "lines": sum(count_lines(out_dir / rel) for rel in files),
    }


def write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    settings = load_settings(args.config)
    settings.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int]] = []
    for project in settings.data.projects:
        row = fetch_project(project, settings)
        print(f"  {project.repo:<34} {row['files']:>4} files {row['lines']:>7} lines")
        rows.append(row)

    write_csv(settings.paths.sources_csv, rows)
    total = sum(int(r["lines"]) for r in rows)
    print(f"Fetched {len(rows)} projects, {total} lines -> {settings.paths.sources_csv.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
