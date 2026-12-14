import math

import pytest

from mini_copilot.models.ngram import BOS, UNK, KneserNey, LetterModel, Trie, WordModel
from mini_copilot.parsing.cst import parse

TRAIN = """
int add(int a, int b) { return a + b; }
int sub(int a, int b) { return a - b; }
int mul(int a, int b) { return a * b; }
void reset(int& value) { value = 0; }
"""


def test_trie_counts_every_order() -> None:
    trie: Trie[str] = Trie(3)
    trie.add("abab")
    assert trie.find("a").count == 2  # type: ignore[union-attr]
    assert trie.find("ab").count == 2  # type: ignore[union-attr]
    assert trie.find("aba").count == 1  # type: ignore[union-attr]
    assert trie.find("abab") is None


def test_continuation_counts_distinct_left_neighbours() -> None:
    trie: Trie[str] = Trie(2)
    trie.add("xa ya ya b")
    trie.count_continuations()
    assert trie.find("a").cont == 2  # type: ignore[union-attr]  # seen after x and y
    assert trie.find("b").cont == 1  # type: ignore[union-attr]


@pytest.mark.parametrize("history", [[], ["a"], ["a", "b"], ["z", "z"], ["c", "a"]])
def test_kneser_ney_probabilities_sum_to_one(history: list[str]) -> None:
    lm: KneserNey[str] = KneserNey(3)
    for seq in ["abc", "abd", "acb", "bca", "aab"]:
        lm.add(seq)
    lm.fit()
    assert math.isclose(sum(lm.prob(w, history) for w in lm.vocab), 1.0)
    assert all(0 < d <= 1 for d in lm.discounts)


def test_kneser_ney_prefers_the_seen_continuation() -> None:
    lm: KneserNey[str] = KneserNey(3)
    for _ in range(3):
        lm.add("abc")
    lm.add("abd")
    lm.fit()
    assert lm.rank(["a", "b"], 1)[0][0] == "c"
    assert BOS not in [w for w, _ in lm.rank(["a"], 10)]


def test_unfitted_model_refuses_to_predict() -> None:
    lm: KneserNey[str] = KneserNey(2)
    lm.add("ab")
    with pytest.raises(RuntimeError):
        lm.prob("b", ["a"])


def word_model() -> WordModel:
    model = WordModel(order=4)
    model.train(parse(TRAIN))
    model.fit()
    return model


def test_word_model_predicts_next_token() -> None:
    prefix = "int div(int a, int b) { return"
    top = [w for w, _ in word_model().suggest(parse(prefix), len(prefix), k=3)]
    assert top[0] == "a"


def test_word_model_ignores_repair_text_after_cursor() -> None:
    prefix = "int div(int a, int b) { return a"
    model = word_model()
    plain = model.suggest(parse(prefix), len(prefix))
    repaired = model.suggest(parse(prefix, repair=True), len(prefix))
    assert plain == repaired


def test_letter_model_completes_a_partial_token() -> None:
    model = LetterModel(order=4)
    model.train(parse(TRAIN))
    model.fit()
    completions = [w for w, _ in model.complete("ret", k=3)]
    assert completions[0] == "return"
    assert [w for w, _ in model.complete("val", k=1)] == ["value"]


def test_unpadded_history_sums_to_one_at_a_lower_order() -> None:
    lm: KneserNey[str] = KneserNey(4)
    for seq in ["abcab", "bcabc", "cab"]:
        lm.add(seq)
    lm.fit()
    assert math.isclose(sum(lm.prob(w, ["a"], pad=False) for w in lm.vocab), 1.0)
    assert lm.prob("b", ["a"], pad=False) != lm.prob("b", ["a"])


def test_unseen_items_score_as_unk_and_bos_is_not_an_outcome() -> None:
    lm: KneserNey[str] = KneserNey(3)
    for seq in ["abc", "abd"]:
        lm.add(seq)
    lm.fit()
    assert BOS not in lm.vocab and UNK in lm.vocab
    assert lm.prob("Q", ["a", "b"]) == lm.prob(UNK, ["a", "b"]) > 0
    assert UNK not in [w for w, _ in lm.rank(["a", "b"], 10, candidates=lm.vocab)]
