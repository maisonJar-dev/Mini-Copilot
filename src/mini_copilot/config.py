"""Typed view of config/settings.yaml, shared by scripts/, tools/ and src/.

Every model forbids unknown keys, so a typo in the YAML fails loudly instead
of silently falling back to a default. Relative paths are resolved against the
repo root, so scripts work from any working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

# src/mini_copilot/config.py -> repo root. Valid for an editable install (pip install -e .).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "settings.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Project(_Strict):
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    paths: list[str] = Field(min_length=1)

    @property
    def name(self) -> str:
        return self.repo.replace("/", "__")


class DataConfig(_Strict):
    test_share: float = Field(gt=0, lt=1)
    seed: int
    split_rule: Literal["closest_line_share"]
    extensions: list[str]
    exclude_dirs: list[str]
    projects: list[Project] = Field(min_length=2)


class PathsConfig(_Strict):
    raw_dir: Path
    train_dir: Path
    test_dir: Path
    figures_dir: Path
    results_dir: Path
    procedure_dir: Path
    sources_csv: Path
    manifest_csv: Path


class ParsingConfig(_Strict):
    macro_stubs: list[str] = []


class Settings(_Strict):
    paths: PathsConfig
    data: DataConfig
    parsing: ParsingConfig = ParsingConfig()


def load_settings(config_path: Path = DEFAULT_CONFIG) -> Settings:
    settings = Settings.model_validate(yaml.safe_load(config_path.read_text()))
    for field in PathsConfig.model_fields:
        value: Path = getattr(settings.paths, field)
        if not value.is_absolute():
            setattr(settings.paths, field, REPO_ROOT / value)
    return settings
