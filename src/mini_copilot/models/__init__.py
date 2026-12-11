"""Next-token models. Each one has train(tree), fit() and predict(context, typed, k)."""

from mini_copilot.models.base import Context, Predictor, Suggestions
from mini_copilot.models.ngram import LetterModel, WordModel
from mini_copilot.models.slot import SlotModel

__all__ = [
    "Context",
    "LetterModel",
    "Predictor",
    "SlotModel",
    "Suggestions",
    "WordModel",
]
