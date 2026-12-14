import math

import pytest

from mini_copilot.metrics import (
    accuracy,
    benefit,
    cross_entropy,
    cross_entropy_log2,
    edit_distance,
    help_score,
    perplexity,
)
from mini_copilot.models import SlotModel
from mini_copilot.models.ngram import UNK
from mini_copilot.parsing.ast import slots
from mini_copilot.parsing.cst import parse


@pytest.mark.parametrize(
    ("suggestion", "truth", "typed", "expected"),
    [
        ("return", "return", "re", 0),
        ("rest", "return", "re", 6),
        ("re", "return", "re", 4),
        ("returns", "return", "", 1),
        ("x", "y", "", 2),
    ],
)
def test_edit_distance(suggestion: str, truth: str, typed: str, expected: int) -> None:
    assert edit_distance(suggestion, truth, typed) == expected


@pytest.mark.parametrize(
    ("suggestion", "truth", "expected"),
    [
        ("return", "return", 1.0),
        ("ret", "return", 0.5),
        ("", "return", 0.0),
        ("x", "return", -1 / 7),
        ("xyzzyplugh", "x", -8 / 9),
    ],
)
def test_help_score_is_bounded_and_signed(suggestion: str, truth: str, expected: float) -> None:
    assert help_score(suggestion, truth) == pytest.approx(expected)


def test_accuracy_runs_from_uniform_guess_to_certainty() -> None:
    assert accuracy(0.0, 1024) == 1.0
    assert accuracy(5.0, 1024) == pytest.approx(0.5)
    assert accuracy(10.0, 1024) == 0.0
    assert accuracy(40.0, 1024) == 0.0


def test_benefit_weights_help_over_accuracy() -> None:
    assert benefit([1.0, -1.0], [0.5, 0.5]) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        benefit([1.0], [])


def test_perplexity_matches_the_textbook_colour_example() -> None:
    assert perplexity([1 / 3] * 5) == pytest.approx(3)
    assert perplexity([0.8, 0.8, 0.8, 0.8, 0.1]) == pytest.approx(1.89, abs=0.01)
    assert cross_entropy([0.5, 0.5]) == pytest.approx(1)


def test_perplexity_refuses_zeros() -> None:
    with pytest.raises(ValueError):
        perplexity([0.5, 0.0])


def test_kneser_ney_slot_probabilities_sum_to_one() -> None:
    model = SlotModel()
    tree = parse("int f(int a, int b) { return a + b; }")
    model.train(tree)
    model.fit()
    slot = next(s.slot for s in slots(tree) if s.token.text == "b" and s.slot.field == "right")
    assert math.isclose(sum(model.prob(slot, text) for text in model.vocab), 1.0)
    assert model.prob(slot, "<never seen>") == model.prob(slot, UNK) > 0


def test_log_space_survives_products_that_underflow() -> None:
    tiny = [math.log2(1e-5)] * 100
    assert math.prod([1e-5] * 100) == 0.0
    assert cross_entropy_log2(tiny) == pytest.approx(-math.log2(1e-5))
