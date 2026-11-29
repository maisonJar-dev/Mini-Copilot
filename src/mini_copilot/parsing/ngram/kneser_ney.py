"""Interpolated Kneser-Ney n-gram model over any kind of item (letters, tokens).

For a history h and next item w at order k:

    P(w | h) = max(c(h w) - D_k, 0) / c(h .)  +  D_k * N(h .) / c(h .) * P(w | h minus its oldest item)

c is the raw count at the top order and the continuation count (number of
distinct items seen before h w) at every lower order: a lower order is only
used when the longer context runs out, so it should favour items that follow
many different contexts, not items that are merely frequent. N(h .) is the
number of distinct items seen after h. The recursion bottoms out in a uniform
distribution over the vocabulary, so the probabilities over it sum to 1.
D_k = n1 / (n1 + 2 n2), from the number of order-k n-grams seen once and twice.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import Generic, TypeVar

from mini_copilot.parsing.ngram.trie import Node, Trie

T = TypeVar("T", bound=Hashable)

BOS = "<s>"
EOS = "</s>"
DEFAULT_DISCOUNT = 0.75


class KneserNey(Generic[T]):
    def __init__(self, order: int) -> None:
        self.order = order
        self.trie: Trie[T | str] = Trie(order)
        self.discounts: list[float] = []
        self._fitted = False

    def add(self, seq: Iterable[T], weight: int = 1) -> None:
        """Count one sequence, padded with BOS before and EOS after."""
        self.trie.add([BOS] * (self.order - 1) + list(seq) + [EOS], weight)
        self._fitted = False

    def fit(self) -> None:
        """Compute continuation counts, per-node totals and discounts. Call after adding."""
        self.trie.count_continuations()
        ones, twos = [0] * self.order, [0] * self.order
        for depth, node in self._with_root():
            weights = [self._weight(child, depth + 1) for child in (node.children or {}).values()]
            node.total = sum(weights)
            node.types = sum(w > 0 for w in weights)
            if depth:
                w = self._weight(node, depth)
                ones[depth - 1] += w == 1
                twos[depth - 1] += w == 2
        self.discounts = [
            n1 / (n1 + 2 * n2) if n1 + 2 * n2 else DEFAULT_DISCOUNT for n1, n2 in zip(ones, twos, strict=True)
        ]
        self._fitted = True

    @property
    def vocab(self) -> list[T | str]:
        return [item for item in (self.trie.root.children or {}) if item != BOS]

    def prob(self, item: T | str, history: Sequence[T | str], pad: bool = True) -> float:
        """P(item | history). pad=False reads a short history as mid-sequence, not as its start."""
        return self._score(item, self._contexts(history, pad))

    def rank(
        self, history: Sequence[T | str], k: int, candidates: Iterable[T | str] | None = None
    ) -> list[tuple[T | str, float]]:
        """Top-k next items. Default candidates: everything seen after any suffix of the history."""
        contexts = self._contexts(history)
        if candidates is None:
            pool: set[T | str] = set()
            for node in contexts[1:]:
                if node is not None:
                    pool.update(node.children or ())
            if len(pool) < k:
                pool.update(sorted(self.vocab, key=lambda w: -self.trie.root.children[w].cont)[: 4 * k])  # type: ignore[index]
            candidates = pool
        scored = [(w, self._score(w, contexts)) for w in candidates if w != BOS]
        return sorted(scored, key=lambda pair: -pair[1])[:k]

    def _contexts(self, history: Sequence[T | str], pad: bool = True) -> list[Node[T | str] | None]:
        """Trie nodes for the last 0, 1, ..., order-1 items of the history (BOS-padded if pad)."""
        if not self._fitted:
            raise RuntimeError("call fit() after adding sequences")
        n = self.order - 1
        h = list(history)[-n:] if n else []
        if pad:
            h = [BOS] * (n - len(h)) + h
        return [self.trie.find(h[len(h) - k :]) for k in range(len(h) + 1)]

    def _score(self, item: T | str, contexts: list[Node[T | str] | None]) -> float:
        p = 1.0 / max(len(self.trie.root.children or ()), 1)
        for k, node in enumerate(contexts):
            if node is None or node.total == 0:
                continue
            child = node.child(item)
            c = self._weight(child, k + 1) if child is not None else 0
            d = self.discounts[k]
            p = max(c - d, 0) / node.total + d * node.types / node.total * p
        return p

    def _weight(self, node: Node[T | str], order: int) -> int:
        return node.count if order == self.order else node.cont

    def _with_root(self) -> Iterable[tuple[int, Node[T | str]]]:
        yield 0, self.trie.root
        yield from self.trie.walk()
