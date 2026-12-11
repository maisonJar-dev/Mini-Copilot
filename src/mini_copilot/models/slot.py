"""Count-based AST model: which tokens fill a slot, backing off to shallower keys.

Training counts, for every token and every depth d up to `depth`, the token's
text and type under its slot key key(d) (the last d frames plus the field).
Prediction walks from the deepest key that was seen in training to the
shallowest, taking the most frequent tokens at each level that match what the
user has typed so far, until k are found. A baseline: no smoothing, no mixing
of levels, just the most specific evidence available first.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from tree_sitter import Tree

from mini_copilot.parsing.ast.slots import Slot, slots
from mini_copilot.parsing.cst.parser import Frame

Key = tuple[tuple[Frame, ...], str | None]


class SlotModel:
    def __init__(self, depth: int = 4) -> None:
        self.depth = depth
        self.tokens: defaultdict[Key, Counter[str]] = defaultdict(Counter)
        self.kinds: defaultdict[Key, Counter[str]] = defaultdict(Counter)
        self._ranked: dict[Key, list[tuple[str, int]]] = {}
        self._totals: dict[Key, int] = {}

    def train(self, tree: Tree) -> None:
        for sample in slots(tree):
            for d in range(min(self.depth, len(sample.slot.frames)) + 1):
                key = sample.slot.key(d)
                self.tokens[key][sample.token.text] += 1
                self.kinds[key][sample.token.type] += 1

    def fit(self) -> None:
        self._ranked = {key: counts.most_common() for key, counts in self.tokens.items()}
        self._totals = {key: counts.total() for key, counts in self.tokens.items()}

    def _keys(self, slot: Slot, depth: int | None) -> list[Key]:
        top = min(self.depth if depth is None else depth, len(slot.frames))
        return [slot.key(d) for d in range(top, -1, -1) if slot.key(d) in self._ranked]

    def suggest(self, slot: Slot, k: int = 10, prefix: str = "", depth: int | None = None) -> list[tuple[str, float]]:
        """Top-k tokens for the slot, most specific key first. Score = share within its key."""
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for key in self._keys(slot, depth):
            total = self._totals[key]
            for text, count in self._ranked[key]:
                if text not in seen and text.startswith(prefix):
                    seen.add(text)
                    out.append((text, count / total))
                    if len(out) == k:
                        return out
        return out

    def prob(self, slot: Slot, text: str, depth: int | None = None) -> float:
        """Share of `text` under the deepest seen key that contains it (0 if none does)."""
        for key in self._keys(slot, depth):
            count = self.tokens[key][text]
            if count:
                return count / self._totals[key]
        return 0.0

    def kind(self, slot: Slot, depth: int | None = None) -> str | None:
        """Most frequent token type under the deepest seen key: "what kind of token goes here"."""
        keys = self._keys(slot, depth)
        return self.kinds[keys[0]].most_common(1)[0][0] if keys else None
