"""Letter and word n-gram models. The CST is only their tokenizer."""

from __future__ import annotations

from collections import Counter
from heapq import nlargest

from tree_sitter import Tree

from mini_copilot.models.base import Context, Suggestions
from mini_copilot.models.ngram.kneser_ney import EOS, KneserNey
from mini_copilot.parsing.cst import tokens


class WordModel:
    def __init__(self, order: int = 10) -> None:
        self.lm: KneserNey[str] = KneserNey(order)

    def train(self, tree: Tree) -> None:
        self.lm.add(t.text for t in tokens(tree))

    def fit(self) -> None:
        self.lm.fit()

    def predict(self, context: Context, typed: str, k: int) -> Suggestions:
        return self.complete(context.history, typed, k)

    def suggest(self, tree: Tree, cursor_byte: int, k: int = 10) -> list[tuple[str, float]]:
        """Next tokens after the cursor. History = tokens ending at or before it."""
        history = [t.text for t in tokens(tree) if t.end_byte <= cursor_byte]
        return self.complete(history, k=k)

    def complete(self, history: list[str], prefix: str = "", k: int = 10) -> list[tuple[str, float]]:
        """Next tokens after `history` that start with `prefix` (the part of the token already typed)."""
        candidates = [w for w in self.lm.vocab if w != EOS and str(w).startswith(prefix)] if prefix else None
        return [(str(w), p) for w, p in self.lm.rank(history, k + 1, candidates) if w != EOS][:k]


class LetterModel:
    def __init__(self, order: int = 10) -> None:
        self.lm: KneserNey[str] = KneserNey(order)
        self._spellings: Counter[str] = Counter()

    def train(self, tree: Tree) -> None:
        self._spellings.update(t.text for t in tokens(tree))

    def fit(self) -> None:
        for text, count in self._spellings.items():
            self.lm.add(text, weight=count)
        self._spellings.clear()
        self.lm.fit()

    def predict(self, context: Context, typed: str, k: int) -> Suggestions:
        return self.complete(typed, k=k)

    def complete(self, partial: str, k: int = 5, beam: int = 8, max_len: int = 40) -> list[tuple[str, float]]:
        """Most likely whole tokens starting with `partial`, by beam search over letters."""
        letters = self.lm.vocab
        open_beams: list[tuple[str, float]] = [(partial, 1.0)]
        done: list[tuple[str, float]] = []
        for _ in range(max_len):
            grown: list[tuple[str, float]] = []
            for text, score in open_beams:
                for letter, p in self.lm.rank(list(text), beam, candidates=letters):
                    if letter == EOS:
                        done.append((text, score * p))
                    else:
                        grown.append((text + str(letter), score * p))
            open_beams = nlargest(beam, grown, key=lambda pair: pair[1])
            done = nlargest(k, done, key=lambda pair: pair[1])
            if not open_beams or (len(done) == k and done[-1][1] >= open_beams[0][1]):
                break
        return done
