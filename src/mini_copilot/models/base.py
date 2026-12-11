"""Every model answers the same predict(), so callers can loop over models (Strategy pattern)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from mini_copilot.parsing.ast import Slot

Suggestions = list[tuple[str, float]]


@dataclass(frozen=True, slots=True)
class Context:
    history: list[str]
    slot: Slot


class Predictor(Protocol):
    def predict(self, context: Context, typed: str, k: int) -> Suggestions:
        """Top-k whole tokens starting with `typed`, best first."""
        ...
