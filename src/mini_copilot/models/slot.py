"""AST model: which tokens fill a slot, with interpolated Kneser-Ney over the slot's frames.

The slot's last `depth` frames play the role of an n-gram history: depth 4 is the longest "history",
depth 0 (field only) the shortest. Short slots are padded with START frames, like BOS in an n-gram."""

from __future__ import annotations

from collections import Counter, defaultdict
from heapq import nlargest

from tree_sitter import Tree

from mini_copilot.models.base import Context, Suggestions
from mini_copilot.models.ngram.kneser_ney import DEFAULT_DISCOUNT, UNK
from mini_copilot.parsing.ast.slots import Slot, slots
from mini_copilot.parsing.cst.parser import Frame

Key = tuple[tuple[Frame, ...], str | None]
START = Frame("<s>", None)


class SlotModel:
    def __init__(self, depth: int = 4) -> None:
        self.depth = depth
        self.tokens: defaultdict[Key, Counter[str]] = defaultdict(Counter)
        self.kinds: defaultdict[Key, Counter[str]] = defaultdict(Counter)
        self.levels: list[dict[Key, Counter[str]]] = []
        self.totals: list[dict[Key, int]] = []
        self.discounts: list[float] = []
        self.vocab: set[str] = set()

    def chain(self, slot: Slot) -> list[Key]:
        """Keys from depth 0 (field only) up to `depth` frames, padded with START."""
        frames = ((START,) * self.depth + slot.frames)[-self.depth :] if self.depth else ()
        return [(frames[self.depth - d :] if d else (), slot.field) for d in range(self.depth + 1)]

    def train(self, tree: Tree) -> None:
        for sample in slots(tree):
            self.tokens[self.chain(sample.slot)[-1]][sample.token.text] += 1
            for d in range(min(self.depth, len(sample.slot.frames)) + 1):
                self.kinds[sample.slot.key(d)][sample.token.type] += 1

    def fit(self) -> None:
        """Deepest level: raw counts. Each shallower level: in how many deeper keys a token appears."""
        levels: list[dict[Key, Counter[str]]] = [dict(self.tokens)]
        for _ in range(self.depth):
            shallower: defaultdict[Key, Counter[str]] = defaultdict(Counter)
            for (frames, field), counts in levels[0].items():
                shallower[(frames[1:], field)].update(counts.keys())
            levels.insert(0, dict(shallower))
        self.levels = levels
        self.totals = [{key: counts.total() for key, counts in level.items()} for level in levels]
        self.discounts = [self._discount(level) for level in levels]
        self.vocab = {text for counts in self.tokens.values() for text in counts} | {UNK}

    @staticmethod
    def _discount(level: dict[Key, Counter[str]]) -> float:
        counts = Counter(c for table in level.values() for c in table.values() if c <= 2)
        n1, n2 = counts[1], counts[2]
        return n1 / (n1 + 2 * n2) if n1 + 2 * n2 else DEFAULT_DISCOUNT

    def prob(self, slot: Slot, text: str) -> float:
        """P(text | slot), interpolated Kneser-Ney. Never 0: the base is uniform over the vocabulary, UNK included.
        A token never seen in training is scored as UNK."""
        if text not in self.vocab:
            text = UNK
        p = 1.0 / len(self.vocab)
        for d, key in enumerate(self.chain(slot)):
            table = self.levels[d].get(key)
            if table is None:
                continue
            total, discount = self.totals[d][key], self.discounts[d]
            p = max(table[text] - discount, 0) / total + discount * len(table) / total * p
        return p

    def predict(self, context: Context, typed: str, k: int) -> Suggestions:
        return self.suggest(context.slot, k, typed)

    def suggest(self, slot: Slot, k: int = 10, prefix: str = "") -> list[tuple[str, float]]:
        """Top-k tokens for the slot by Kneser-Ney probability: prob() for every candidate in one pass."""
        scores: dict[str, float] = {}
        unseen = 1.0 / len(self.vocab)
        for d, key in enumerate(self.chain(slot)):
            table = self.levels[d].get(key)
            if table is None:
                continue
            total, discount = self.totals[d][key], self.discounts[d]
            backoff = discount * len(table) / total
            updated = {text: backoff * p for text, p in scores.items()}
            for text, count in table.items():
                if text.startswith(prefix):
                    updated[text] = max(count - discount, 0) / total + backoff * scores.get(text, unseen)
            scores, unseen = updated, backoff * unseen
        return nlargest(k, scores.items(), key=lambda pair: pair[1])

    def kind(self, slot: Slot, depth: int | None = None) -> str | None:
        """Most frequent token type under the deepest seen key: "what kind of token goes here"."""
        top = min(self.depth if depth is None else depth, len(slot.frames))
        for d in range(top, -1, -1):
            if (key := slot.key(d)) in self.kinds:
                return self.kinds[key].most_common(1)[0][0]
        return None
