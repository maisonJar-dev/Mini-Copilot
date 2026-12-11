import pytest

from mini_copilot.models import Context, LetterModel, Predictor, SlotModel, WordModel
from mini_copilot.parsing.ast import slot_at
from mini_copilot.parsing.cst import parse

TRAIN = """
int add(int a, int b) { return a + b; }
int sub(int a, int b) { return a - b; }
void reset(int& value) { value = 0; }
"""


def trained() -> dict[str, Predictor]:
    tree = parse(TRAIN)
    word, letter, slot = WordModel(4), LetterModel(4), SlotModel()
    for model in (word, letter, slot):
        model.train(tree)
        model.fit()
    return {"word": word, "letter": letter, "slot": slot}


@pytest.mark.parametrize("name", ["word", "letter", "slot"])
def test_every_model_answers_the_same_question(name: str) -> None:
    prefix = "int mul(int a, int b) { re"
    code = prefix[: -len("re")]
    context = Context(history=["int", "b", ")", "{"], slot=slot_at(parse(code, repair=True), len(code)))
    suggestions = trained()[name].predict(context, "re", 3)
    assert 0 < len(suggestions) <= 3
    assert all(text.startswith("re") for text, _ in suggestions)
    assert [score for _, score in suggestions] == sorted((score for _, score in suggestions), reverse=True)
