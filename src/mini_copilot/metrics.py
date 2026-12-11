"""Scores for single suggestions and for whole language models."""

from __future__ import annotations

import math
from collections.abc import Iterable
from os.path import commonprefix


def utility(suggestion: str, truth: str, typed: str = "") -> int:
    """Equal prefix characters - characters to delete - characters still to type, all counted after `typed`."""
    offered, wanted = suggestion[len(typed) :], truth[len(typed) :]
    equal = len(commonprefix([offered, wanted]))
    deleted = len(offered) - equal
    added = len(wanted) - equal
    return equal - deleted - added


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
