"""Letter and word n-gram models. The CST is only their tokenizer.

Both take trees, so the caller decides how they were parsed: plain
parse(source), or with macro blanking and prefix repair switched on.

WordModel: the next whole token from the tokens before the cursor.
LetterModel: completes the token being typed. Each token spelling is one
sequence (^ r e t u r n $ via BOS/EOS), so letter n-grams never cross tokens and
each distinct spelling is added once, weighted by how often it occurs.
"""

from __future__ import annotations

from collections import Counter
from heapq import nlargest

from tree_sitter import Tree

from mini_copilot.parsing.cst import tokens
from mini_copilot.parsing.ngram.kneser_ney import EOS, KneserNey


class WordModel:
    def __init__(self, order: int = 10) -> None:
        self.lm: KneserNey[str] = KneserNey(order)

    def train(self, tree: Tree) -> None:
        self.lm.add(t.text for t in tokens(tree))

    def fit(self) -> None:
        self.lm.fit()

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

    def complete(self, partial: str, k: int = 5, beam: int = 8, max_len: int = 40) -> list[tuple[str, float]]:
        """Most likely whole tokens starting with `partial`, by beam search over letters.

        Score = P(remaining letters + end | partial). A finished token that
        already outscores every open beam cannot be beaten, so the search stops.
        """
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
