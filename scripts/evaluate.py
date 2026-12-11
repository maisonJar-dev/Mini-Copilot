"""Compare word and letter n-grams (n = 1..10) and the AST model on held-out projects.

Usage: python scripts/evaluate.py [--samples 2000] [--seed 42] [--out analysis/results/eval.json]"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings
from mini_copilot.files import source_files
from mini_copilot.metrics import cross_entropy_log2, perplexity, utility
from mini_copilot.models import Context, LetterModel, Predictor, SlotModel, WordModel
from mini_copilot.models.ngram import EOS
from mini_copilot.parsing.ast import Sample, slot_at, slots
from mini_copilot.parsing.cst import parse
from mini_copilot.parsing.cst.macros import blank_macros

ORDERS = range(1, 11)
TYPED = (0, 1, 2, 3)
TOP = (1, 5, 10)
HISTORY = 9
AST_DEPTH = 4


@dataclass
class Models:
    word: dict[int, WordModel]
    letter: dict[int, LetterModel]
    ast: SlotModel

    def lineup(self) -> dict[str, Predictor]:
        lineup: dict[str, Predictor] = {f"word-{n}": m for n, m in self.word.items()}
        lineup |= {f"letter-{n}": m for n, m in self.letter.items()}
        lineup["ast"] = self.ast
        return lineup


@dataclass
class TestFile:
    raw: bytes
    samples: list[Sample]


def train_models(settings: Settings) -> tuple[Models, Counter[str]]:
    macros = settings.parsing.macro_stubs
    trees = [parse(p.read_bytes(), macros) for p in source_files(settings.paths.train_dir, settings.data.extensions)]
    models = Models({n: WordModel(n) for n in ORDERS}, {n: LetterModel(n) for n in ORDERS}, SlotModel(AST_DEPTH))
    for model in [*models.word.values(), *models.letter.values(), models.ast]:
        for tree in trees:
            model.train(tree)
        model.fit()
    seen = Counter(s.token.text for tree in trees for s in slots(tree))
    return models, seen


def load_test(settings: Settings) -> list[TestFile]:
    test = []
    for path in source_files(settings.paths.test_dir, settings.data.extensions):
        raw = blank_macros(path.read_bytes(), settings.parsing.macro_stubs)
        test.append(TestFile(raw, list(slots(parse(raw)))))
    return test


def word_probs(word: WordModel, test: list[TestFile]) -> Iterator[float]:
    for file in test:
        texts = [s.token.text for s in file.samples]
        for i, text in enumerate(texts):
            yield word.lm.prob(text, texts[max(0, i - HISTORY) : i])


def letter_log2(letter: LetterModel, test: list[TestFile]) -> Iterator[list[float]]:
    for file in test:
        for sample in file.samples:
            spelled = [*sample.token.text, EOS]
            yield [math.log2(letter.lm.prob(ch, spelled[:i])) for i, ch in enumerate(spelled)]


def ast_probs(ast: SlotModel, test: list[TestFile]) -> Iterator[float]:
    for file in test:
        for sample in file.samples:
            yield ast.prob(sample.slot, sample.token.text)


def perplexities(models: Models, test: list[TestFile]) -> dict[str, object]:
    word = {n: perplexity(word_probs(m, test)) for n, m in models.word.items()}
    letter_per_token, letter_bits_per_char = {}, {}
    for n, m in models.letter.items():
        per_token = list(letter_log2(m, test))
        letter_per_token[n] = 2 ** cross_entropy_log2(sum(t) for t in per_token)
        letter_bits_per_char[n] = cross_entropy_log2(lp for t in per_token for lp in t)
        print(f"  n={n}: word {word[n]:.1f}  letter {letter_per_token[n]:.1f} per token")
    return {
        "word": word,
        "letter_per_token": letter_per_token,
        "letter_bits_per_char": letter_bits_per_char,
        "ast": perplexity(ast_probs(models.ast, test)),
    }


def suggestions(models: Models, test: list[TestFile], points: list[tuple[int, int]]) -> dict[str, object]:
    lineup = models.lineup()
    hits = {name: {j: Counter() for j in TYPED} for name in lineup}
    gain = {name: dict.fromkeys(TYPED, 0) for name in lineup}
    positions: Counter[int] = Counter()
    start = time.perf_counter()
    for count, (f, i) in enumerate(points, 1):
        file, sample = test[f], test[f].samples[i]
        text, cursor = sample.token.text, sample.token.start_byte
        history = [s.token.text for s in file.samples[max(0, i - HISTORY) : i]]
        context = Context(history, slot_at(parse(file.raw[:cursor], repair=True), cursor))
        for j in TYPED:
            if j and j >= len(text):
                break
            typed = text[:j]
            positions[j] += 1
            for name, model in lineup.items():
                guesses = [w for w, _ in model.predict(context, typed, max(TOP))]
                for k in TOP:
                    hits[name][j][k] += text in guesses[:k]
                gain[name][j] += utility(guesses[0] if guesses else typed, text, typed) + len(text) - j
        if count % 250 == 0:
            print(f"  {count}/{len(points)} positions ({time.perf_counter() - start:.0f}s)")
    return {
        name: {
            str(j): {
                "positions": positions[j],
                **{f"top{k}": hits[name][j][k] / positions[j] for k in TOP},
                "utility_gain": gain[name][j] / positions[j],
            }
            for j in TYPED
            if positions[j]
        }
        for name in lineup
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    settings = load_settings(args.config)

    start = time.perf_counter()
    models, seen = train_models(settings)
    print(f"trained in {time.perf_counter() - start:.0f}s")
    test = load_test(settings)
    all_points = [(f, i) for f, file in enumerate(test) for i in range(len(file.samples))]
    unseen = sum(test[f].samples[i].token.text not in seen for f, i in all_points) / len(all_points)
    points = random.Random(args.seed).sample(all_points, min(args.samples, len(all_points)))

    print("perplexity")
    pp = perplexities(models, test)
    print("suggestions")
    results = {
        "setup": {"samples": len(points), "seed": args.seed, "typed": list(TYPED), "orders": list(ORDERS)},
        "data": {"train_tokens": seen.total(), "test_tokens": len(all_points), "test_unseen_share": unseen},
        "perplexity": pp,
        "suggestions": suggestions(models, test, points),
    }

    out = args.out or settings.paths.results_dir / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"-> {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
