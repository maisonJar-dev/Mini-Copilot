"""Compare word and letter n-grams (n = 1..10) and the AST model on held-out projects.

Usage: python scripts/evaluate.py [--samples 2000] [--seed 42] [--out analysis/results/eval.json]"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings
from mini_copilot.files import source_files
from mini_copilot.metrics import accuracy, benefit, cross_entropy_log2, help_score
from mini_copilot.models import Context, LetterModel, Predictor, SlotModel, WordModel
from mini_copilot.models.ngram import EOS
from mini_copilot.parsing.ast import Sample, slot_at, slots
from mini_copilot.parsing.cst import parse
from mini_copilot.parsing.cst.macros import blank_macros

ORDERS = range(1, 11)
TYPED = (0, 1, 2, 3)
TOP = (1, 5, 10)
HISTORY = 9
RANDOM_PER_FILE = 20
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
    name: str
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
        name = path.relative_to(settings.paths.test_dir).as_posix()
        test.append(TestFile(name, raw, list(slots(parse(raw)))))
    return test


def word_prob(word: WordModel, file: TestFile, i: int) -> float:
    texts = [s.token.text for s in file.samples[max(0, i - HISTORY) : i + 1]]
    return word.lm.prob(texts[-1], texts[:-1])


def letter_chars_log2(letter: LetterModel, text: str) -> list[float]:
    spelled = [*text, EOS]
    return [math.log2(letter.lm.prob(ch, spelled[:i])) for i, ch in enumerate(spelled)]


def token_log2(models: Models) -> dict[str, Callable[[TestFile, int], float]]:
    """log2 P(whole token at i) for every model in the lineup; letter models multiply their characters."""
    scorers: dict[str, Callable[[TestFile, int], float]] = {}
    for n, w in models.word.items():
        scorers[f"word-{n}"] = lambda f, i, w=w: math.log2(word_prob(w, f, i))
    for n, m in models.letter.items():
        scorers[f"letter-{n}"] = lambda f, i, m=m: sum(letter_chars_log2(m, f.samples[i].token.text))
    scorers["ast"] = lambda f, i: math.log2(models.ast.prob(f.samples[i].slot, f.samples[i].token.text))
    return scorers


def perplexities(models: Models, test: list[TestFile]) -> dict[str, float]:
    """PRP_M = 2 ** H over every test token, the same whole-token scale for every model."""
    result = {}
    for name, score in token_log2(models).items():
        result[name] = 2 ** cross_entropy_log2(score(f, i) for f in test for i in range(len(f.samples)))
        print(f"  {name}: {result[name]:.1f}")
    return result


def context_at(file: TestFile, i: int) -> Context:
    cursor = file.samples[i].token.start_byte
    history = [s.token.text for s in file.samples[max(0, i - HISTORY) : i]]
    return Context(history, slot_at(parse(file.raw[:cursor], repair=True), cursor))


def top_k(models: Models, test: list[TestFile], points: list[tuple[int, int]]) -> dict[str, dict[str, object]]:
    """Top 1/5/10 hit rates and mean top-1 help after typing 0-3 of the true token's letters."""
    lineup = models.lineup()
    hits = {name: {j: Counter() for j in TYPED} for name in lineup}
    helps = {name: dict.fromkeys(TYPED, 0.0) for name in lineup}
    positions: Counter[int] = Counter()
    start = time.perf_counter()
    for count, (f, i) in enumerate(points, 1):
        file, text = test[f], test[f].samples[i].token.text
        context = context_at(file, i)
        for j in TYPED:
            if j and j >= len(text):
                break
            positions[j] += 1
            for name, model in lineup.items():
                guesses = [w for w, _ in model.predict(context, text[:j], max(TOP))]
                for k in TOP:
                    hits[name][j][k] += text in guesses[:k]
                helps[name][j] += help_score(guesses[0] if guesses else text[:j], text, text[:j])
        if count % 250 == 0:
            print(f"  {count}/{len(points)} positions ({time.perf_counter() - start:.0f}s)")
    return {
        name: {
            str(j): {
                "positions": positions[j],
                **{f"top{k}": hits[name][j][k] / positions[j] for k in TOP},
                "help": helps[name][j] / positions[j],
            }
            for j in TYPED
            if positions[j]
        }
        for name in lineup
    }


def per_file(
    models: Models, test: list[TestFile], vocab_size: int, seed: int
) -> dict[str, dict[str, dict[str, float]]]:
    """Per-token help and accuracy at RANDOM_PER_FILE seeded random spots, averaged within each file."""
    lineup, scorers, rng = models.lineup(), token_log2(models), random.Random(seed)
    files: dict[str, dict[str, dict[str, float]]] = {name: {} for name in lineup}
    for file in test:
        if not file.samples:
            continue
        at = rng.sample(range(len(file.samples)), min(RANDOM_PER_FILE, len(file.samples)))
        helps: dict[str, float] = dict.fromkeys(lineup, 0.0)
        accs: dict[str, float] = dict.fromkeys(lineup, 0.0)
        for i in at:
            context, truth = context_at(file, i), file.samples[i].token.text
            for name, model in lineup.items():
                guesses = model.predict(context, "", 1)
                helps[name] += help_score(guesses[0][0] if guesses else "", truth)
                accs[name] += accuracy(-scorers[name](file, i), vocab_size)
        for name in lineup:
            files[name][file.name] = {
                "tokens": len(at),
                "help": helps[name] / len(at),
                "accuracy": accs[name] / len(at),
            }
    return files


def suggestions(
    models: Models, test: list[TestFile], points: list[tuple[int, int]], vocab_size: int, seed: int
) -> dict[str, dict[str, object]]:
    print("  top-k")
    hits = top_k(models, test, points)
    print("  help and accuracy per file")
    files = per_file(models, test, vocab_size, seed)
    result: dict[str, dict[str, object]] = {}
    for name in models.lineup():
        helps = [row["help"] for row in files[name].values()]
        accs = [row["accuracy"] for row in files[name].values()]
        result[name] = {
            "top_k": hits[name],
            "files": files[name],
            "help": sum(helps) / len(helps),
            "accuracy": sum(accs) / len(accs),
            "benefit": benefit(helps, accs),
        }
        row = result[name]
        print(f"  {name}: help {row['help']:+.3f}  accuracy {row['accuracy']:.3f}  benefit {row['benefit']:+.3f}")
    return result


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
        "setup": {
            "vocab": len(seen),
            "samples": len(points),
            "seed": args.seed,
            "typed": list(TYPED),
            "orders": list(ORDERS),
            "data": {"train_tokens": seen.total(), "test_tokens": len(all_points), "test_unseen_share": unseen},
        },
        "perplexity": pp,
        "suggestions": suggestions(models, test, points, len(seen), args.seed),
    }

    out = args.out or settings.paths.results_dir / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"-> {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
