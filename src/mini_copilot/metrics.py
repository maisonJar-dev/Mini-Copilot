"""Scores for single suggestions and for whole language models."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from os.path import commonprefix


def edit_distance(suggestion: str, truth: str, typed: str = "") -> int:
    """ED_system: keystrokes left after accepting, keys deleted + keys added, counted after `typed`."""
    offered, wanted = suggestion[len(typed) :], truth[len(typed) :]
    equal = len(commonprefix([offered, wanted]))
    deleted = len(offered) - equal
    added = len(wanted) - equal
    return deleted + added


def help_score(suggestion: str, truth: str, typed: str = "") -> float:
    """(Typed - ED_system) / max(Typed, ED_system), in [-1, 1]; positive means accepting saves keystrokes."""
    by_hand, system = len(truth) - len(typed), edit_distance(suggestion, truth, typed)
    worst = max(by_hand, system)
    return (by_hand - system) / worst if worst else 0.0


def accuracy(bits: float, vocab_size: int) -> float:
    """max(0, 1 - log PRP / log|V|): 1 is certain and right, 0 is no better than a uniform guess over V."""
    return max(0.0, 1 - bits / math.log2(vocab_size))


def benefit(helps: Sequence[float], accuracies: Sequence[float], alpha: float = 0.6, beta: float = 0.4) -> float:
    """1/n * sum_i (alpha * Help_i + beta * ACC_i) over the n test files; each file's scores are token means."""
    if not helps or len(helps) != len(accuracies):
        raise ValueError("need one help and one accuracy per file")
    return sum(alpha * h + beta * a for h, a in zip(helps, accuracies, strict=True)) / len(helps)


def cross_entropy(probs: Iterable[float]) -> float:
    """Average bits per token: H(W) = -1/N * sum(log2 P(w_i | context)). Jurafsky & Martin Eq. 3.42."""
    return cross_entropy_log2(_log2(p) for p in probs)


def cross_entropy_log2(log2_probs: Iterable[float]) -> float:
    """cross_entropy from log2 P values, for products too small for a float (Jurafsky & Martin 3.1.3)."""
    bits, n = 0.0, 0
    for lp in log2_probs:
        bits -= lp
        n += 1
    if n == 0:
        raise ValueError("no probabilities given")
    return bits / n


def perplexity(probs: Iterable[float]) -> float:
    """2 ** H(W), the weighted average branching factor. Jurafsky & Martin Eq. 3.14 and 3.42."""
    return 2 ** cross_entropy(probs)


def _log2(p: float) -> float:
    if p <= 0:
        raise ValueError("a zero probability makes perplexity infinite: smooth the model")
    return math.log2(p)
