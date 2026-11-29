"""Compare the models on held-out projects: which one predicts the next token best.

Every model is trained on data/train and tested on data/test (different
projects, so identifiers are often new). Cut points are sampled tokens; at each
one the user is assumed to have typed j characters of the token (j = 0..3) and
every model proposes its top 10 whole tokens that start with those characters.

Models
  unigram      most frequent training tokens (baseline)
  word         word n-gram, Kneser-Ney, history = tokens before the cursor
  letter       letter n-gram: spells the token from the typed characters only
  ast          SlotModel on the live slot (slot_at on the repaired prefix)
  ast_norepair SlotModel on slot_at of the unrepaired prefix
  ast_oracle   SlotModel on the full-file slot of the true token (upper bound:
               the training/live mismatch removed)
  word+ast     0.5 * P_word + 0.5 * P_ast over both candidate lists (untuned)

Also: perplexity / bits per character, OOV rate, kind accuracy, keystroke
savings, latency, and ablations over n-gram order and AST key depth.

Usage: python scripts/evaluate.py [--samples 2000] [--seed 42] [--out analysis/results/eval.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mini_copilot.config import DEFAULT_CONFIG, REPO_ROOT, Settings, load_settings
from mini_copilot.parsing.ast import Sample, Slot, SlotModel, slot_at, slots
from mini_copilot.parsing.cst import parse
from mini_copilot.parsing.cst.lexing import to_bytes
from mini_copilot.parsing.cst.macros import blank_macros
from mini_copilot.parsing.ngram import EOS, KneserNey, LetterModel, WordModel

TYPED = (0, 1, 2, 3)
K = 10
MODELS = ("unigram", "word", "letter", "ast", "ast_norepair", "ast_oracle", "word+ast")
IDENTIFIERS = {"identifier", "field_identifier", "type_identifier", "namespace_identifier", "statement_identifier"}
WORD_ORDERS = (1, 2, 3, 4, 6, 10)
AST_DEPTHS = (0, 1, 2, 3, 4, 6, 8)


def source_files(directory: Path, settings: Settings) -> list[Path]:
    extensions = {e.lower() for e in settings.data.extensions}
    return [p for p in sorted(directory.rglob("*")) if p.is_file() and p.suffix.lower() in extensions]


def category(sample: Sample) -> str:
    t = sample.token
    if t.type in IDENTIFIERS:
        return "identifier"
    if t.type == "primitive_type" or (not t.is_named and t.text.replace("_", "").isalnum()):
        return "keyword"
    if t.text.startswith("#"):
        return "preprocessor"
    if not t.is_named:
        return "punctuation"
    return "literal"


@dataclass
class Case:
    text: str
    type: str
    category: str
    oov: bool
    file: str
    line: int
    context: str
    slot_agrees: bool
    ranks: dict[str, dict[int, int | None]] = field(default_factory=dict)
    top: dict[str, list[str]] = field(default_factory=dict)
    kind_live: bool = False
    kind_oracle: bool = False
    live: Slot | None = None
    oracle: Slot | None = None


def rank_of(text: str, suggestions: list[str]) -> int | None:
    return suggestions.index(text) + 1 if text in suggestions else None


def word_rank(lm: KneserNey[str], vocab: list[str], history: list[str], typed: str, k: int) -> list[tuple[str, float]]:
    candidates = None if not typed else [w for w in vocab if w.startswith(typed)]
    pool = lm.rank(history, k + 1, candidates) if candidates is None else lm.rank(history, k, candidates)
    return [(str(w), p) for w, p in pool if w != EOS and str(w).startswith(typed)][:k]


def combine(
    lm: KneserNey[str], vocab: list[str], ast: SlotModel, slot: Slot, history: list[str], typed: str
) -> list[str]:
    words = dict(word_rank(lm, vocab, history, typed, 50))
    for text, _ in ast.suggest(slot, 50, typed):
        words.setdefault(text, 0.0)
    probs = dict(lm.rank(history, len(words), list(words))) if words else {}
    scored = {w: 0.5 * float(probs.get(w, 0.0)) + 0.5 * ast.prob(slot, w) for w in words}
    return [w for w, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:K]]


def summarize(cases: list[Case], models: tuple[str, ...]) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for model in models:
        out[model] = {}
        for j in TYPED:
            ranks = [c.ranks[model][j] for c in cases if model in c.ranks and j in c.ranks[model]]
            if not ranks:
                continue
            n = len(ranks)
            out[model][str(j)] = {
                "n": n,
                "top1": sum(r == 1 for r in ranks) / n,
                "top5": sum(r is not None and r <= 5 for r in ranks) / n,
                "top10": sum(r is not None for r in ranks) / n,
                "mrr": sum(1 / r for r in ranks if r is not None) / n,
            }
    return out


def keystrokes(cases: list[Case], model: str) -> float:
    """Share of characters saved: accept the top-1 suggestion (1 key) at the first j where it is right."""
    typed_total = saved = 0
    for c in cases:
        typed_total += len(c.text)
        hits = [j for j in TYPED if c.ranks[model].get(j) == 1]
        if hits:
            saved += max(len(c.text) - hits[0] - 1, 0)
    return saved / typed_total if typed_total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    settings = load_settings(args.config)
    macros = settings.parsing.macro_stubs
    rng = random.Random(args.seed)
    results: dict[str, object] = {"samples": args.samples, "seed": args.seed, "k": K, "typed": list(TYPED)}

    # ---- training ------------------------------------------------------------------------------
    t0 = time.perf_counter()
    train_trees = [parse(p.read_bytes(), macros) for p in source_files(settings.paths.train_dir, settings)]
    word, letter, ast = WordModel(10), LetterModel(10), SlotModel(depth=max(AST_DEPTHS))
    unigram: Counter[str] = Counter()
    for tree in train_trees:
        word.train(tree)
        letter.train(tree)
        ast.train(tree)
    word.fit()
    letter.fit()
    ast.fit()
    for sample in (s for tree in train_trees for s in slots(tree)):
        unigram[sample.token.text] += 1
    ranked_unigram = [w for w, _ in unigram.most_common()]
    vocab = [str(w) for w in word.lm.vocab if w != EOS]
    results["train"] = {
        "files": len(train_trees),
        "tokens": sum(unigram.values()),
        "vocab": len(unigram),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"trained on {len(train_trees)} files, {sum(unigram.values()):,} tokens in {results['train']['seconds']}s")

    # ---- test set ------------------------------------------------------------------------------
    test: list[tuple[str, bytes, list[Sample]]] = []
    for path in source_files(settings.paths.test_dir, settings):
        raw = blank_macros(to_bytes(path.read_bytes()), macros)
        test.append((str(path.relative_to(settings.paths.test_dir)), raw, list(slots(parse(raw)))))
    all_points = [(f, i) for f, (_, _, samples) in enumerate(test) for i in range(len(samples))]
    n_test_tokens = len(all_points)
    oov_all = sum(test[f][2][i].token.text not in unigram for f, i in all_points) / n_test_tokens
    results["test"] = {"files": len(test), "tokens": n_test_tokens, "oov_rate": oov_all}
    print(f"test: {len(test)} files, {n_test_tokens:,} tokens, OOV {oov_all:.1%}")

    # ---- intrinsic: perplexity and bits per character on every test token ------------------------
    t0 = time.perf_counter()
    log2_word = chars = log2_letter = 0.0
    for _, _, samples in test:
        texts = [s.token.text for s in samples]
        for i, text in enumerate(texts):
            log2_word -= math.log2(word.lm.prob(text, texts[max(0, i - 9) : i]))
            spelled = [*text, EOS]
            for c_i, ch in enumerate(spelled):
                log2_letter -= math.log2(letter.lm.prob(ch, list(text[:c_i])))
            chars += len(spelled)
    results["intrinsic"] = {
        "word_perplexity": 2 ** (log2_word / n_test_tokens),
        "word_bits_per_token": log2_word / n_test_tokens,
        "letter_bits_per_char": log2_letter / chars,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"intrinsic: {results['intrinsic']}")

    # ---- extrinsic: sampled cut points --------------------------------------------------------
    def predict(model: str, typed: str, history: list[str], live: Slot, norepair: Slot, oracle: Slot) -> list[str]:
        if model == "unigram":
            return [w for w in ranked_unigram if w.startswith(typed)][:K]
        if model == "word":
            return [w for w, _ in word_rank(word.lm, vocab, history, typed, K)]
        if model == "letter":
            return [w for w, _ in letter.complete(typed, k=K)]
        if model == "word+ast":
            return combine(word.lm, vocab, ast, live, history, typed)
        slot = {"ast": live, "ast_norepair": norepair, "ast_oracle": oracle}[model]
        return [w for w, _ in ast.suggest(slot, K, typed, depth=4)]

    points = rng.sample(all_points, min(args.samples, n_test_tokens))
    cases: list[Case] = []
    latency: defaultdict[str, list[float]] = defaultdict(list)
    t0 = time.perf_counter()
    for count, (f, i) in enumerate(points, 1):
        name, raw, samples = test[f]
        sample = samples[i]
        text, start = sample.token.text, sample.token.start_byte
        prefix = raw[:start]
        history = [s.token.text for s in samples[max(0, i - 9) : i]]
        tick = time.perf_counter()
        live = slot_at(parse(prefix, repair=True), start)
        latency["parse+slot (repair)"].append(time.perf_counter() - tick)
        norepair = slot_at(parse(prefix), start)
        line_start = raw.rfind(b"\n", 0, start) + 1
        case = Case(
            text=text,
            type=sample.token.type,
            category=category(sample),
            oov=text not in unigram,
            file=name,
            line=sample.token.start_point[0] + 1,
            context=raw[line_start:start].decode("utf-8", "replace")[-60:],
            slot_agrees=live.key(2) == sample.slot.key(2),
        )
        case.live, case.oracle = live, sample.slot
        case.kind_live = ast.kind(live) == sample.token.type
        case.kind_oracle = ast.kind(sample.slot) == sample.token.type
        case.ranks = {m: {} for m in MODELS}
        for j in TYPED:
            if j and j >= len(text):
                break
            typed = text[:j]

            for model in MODELS:
                tick = time.perf_counter()
                suggestions = predict(model, typed, history, live, norepair, sample.slot)
                latency[model].append(time.perf_counter() - tick)
                case.ranks[model][j] = rank_of(text, suggestions)
                if j == 0:
                    case.top[model] = suggestions[:5]
        cases.append(case)
        if count % 250 == 0:
            print(f"  {count}/{len(points)} cut points ({time.perf_counter() - t0:.0f}s)")

    results["overall"] = summarize(cases, MODELS)
    results["in_vocab"] = summarize([c for c in cases if not c.oov], MODELS)
    results["by_category"] = {
        cat: {"n": sum(c.category == cat for c in cases), **summarize([c for c in cases if c.category == cat], MODELS)}
        for cat in sorted({c.category for c in cases})
    }
    results["sample_oov_rate"] = sum(c.oov for c in cases) / len(cases)
    results["slot_agreement_key2"] = sum(c.slot_agrees for c in cases) / len(cases)
    majority_kind = Counter(s.token.type for tree in train_trees for s in slots(tree)).most_common(1)[0][0]
    results["kind_accuracy"] = {
        "ast_live": sum(c.kind_live for c in cases) / len(cases),
        "ast_oracle": sum(c.kind_oracle for c in cases) / len(cases),
        "majority_baseline": sum(c.type == majority_kind for c in cases) / len(cases),
        "majority_kind": majority_kind,
    }
    results["keystroke_savings"] = {m: keystrokes(cases, m) for m in MODELS}
    results["either_top5_j0"] = {
        "word_or_ast": sum(
            any(c.ranks[m].get(0) is not None and c.ranks[m][0] <= 5 for m in ("word", "ast")) for c in cases
        )
        / len(cases),
        "word_or_letter_j1": sum(
            any(c.ranks[m].get(1) is not None and c.ranks[m][1] <= 5 for m in ("word", "letter"))
            for c in cases
            if 1 in c.ranks["word"]
        )
        / max(sum(1 in c.ranks["word"] for c in cases), 1),
    }
    results["latency_ms"] = {m: 1000 * sum(v) / len(v) for m, v in latency.items()}
    results["cases"] = [
        {"text": c.text, "category": c.category, "oov": c.oov, "slot_agrees": c.slot_agrees, "ranks": c.ranks}
        for c in cases
    ]

    # ---- qualitative examples -----------------------------------------------------------------
    def rank0(c: Case, model: str) -> int | None:
        return c.ranks[model].get(0)

    def pick(predicate: Callable[[Case], bool], limit: int = 4) -> list[dict[str, object]]:
        chosen = [c for c in cases if predicate(c)][:limit]
        return [
            {
                "file": c.file,
                "line": c.line,
                "context": c.context,
                "truth": c.text,
                "category": c.category,
                **{m: c.top.get(m, []) for m in ("word", "ast", "letter", "word+ast")},
            }
            for c in chosen
        ]

    results["examples"] = {
        "ast_wins": pick(lambda c: rank0(c, "ast") == 1 and rank0(c, "word") != 1),
        "word_wins": pick(lambda c: rank0(c, "word") == 1 and rank0(c, "ast") != 1),
        "both_right": pick(lambda c: rank0(c, "word") == 1 and rank0(c, "ast") == 1),
        "both_wrong": pick(lambda c: rank0(c, "word") is None and rank0(c, "ast") is None and not c.oov),
        "oov": pick(lambda c: c.oov),
    }

    # ---- ablations ----------------------------------------------------------------------------
    ablate = cases[:800]
    ablate_points = points[:800]
    order_rows = []
    for order in WORD_ORDERS:
        if order == 10:
            lm = word.lm
        else:
            model = WordModel(order)
            for tree in train_trees:
                model.train(tree)
            model.fit()
            lm = model.lm
        hits1 = hits5 = 0
        for f, i in ablate_points:
            samples = test[f][2]
            ranked = [w for w, _ in word_rank(lm, vocab, [s.token.text for s in samples[max(0, i - 9) : i]], "", K)]
            r = rank_of(samples[i].token.text, ranked)
            hits1 += r == 1
            hits5 += r is not None and r <= 5
        order_rows.append({"order": order, "top1": hits1 / len(ablate), "top5": hits5 / len(ablate)})
        print(f"  word order {order}: top1 {hits1 / len(ablate):.3f}")
    depth_rows = []
    for depth in AST_DEPTHS:
        live1 = oracle1 = 0
        for c in ablate:
            assert c.live is not None and c.oracle is not None
            live1 += rank_of(c.text, [w for w, _ in ast.suggest(c.live, K, depth=depth)]) == 1
            oracle1 += rank_of(c.text, [w for w, _ in ast.suggest(c.oracle, K, depth=depth)]) == 1
        depth_rows.append({"depth": depth, "live_top1": live1 / len(ablate), "oracle_top1": oracle1 / len(ablate)})
        print(f"  ast depth {depth}: live {live1 / len(ablate):.3f} oracle {oracle1 / len(ablate):.3f}")
    results["ablation"] = {"n": len(ablate), "word_order": order_rows, "ast_depth": depth_rows}

    out = args.out or settings.paths.results_dir / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"-> {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
