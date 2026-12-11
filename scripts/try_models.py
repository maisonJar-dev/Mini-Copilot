"""A small editor that pops up model suggestions as you type C++.

Usage: python scripts/try_models.py [--word] [--letter] [--ast]   (none given = all three, F2 switches)"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, ThreadedCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent

from mini_copilot.config import DEFAULT_CONFIG, load_settings
from mini_copilot.files import source_files
from mini_copilot.models import Context, LetterModel, SlotModel, WordModel
from mini_copilot.parsing.ast import slot_at
from mini_copilot.parsing.cst import parse, tokens

HISTORY = 9
K = 8
Model = WordModel | LetterModel | SlotModel


def pick_models() -> dict[str, Model]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--word", action="store_true", help="word 4-gram")
    parser.add_argument("--letter", action="store_true", help="letter 10-gram")
    parser.add_argument("--ast", action="store_true", help="AST slot model")
    args = parser.parse_args()
    everything = not (args.word or args.letter or args.ast)
    models: dict[str, Model] = {}
    if args.word or everything:
        models["word"] = WordModel(4)
    if args.letter or everything:
        models["letter"] = LetterModel(10)
    if args.ast or everything:
        models["ast"] = SlotModel(4)
    return models


def train(models: dict[str, Model]) -> None:
    settings = load_settings(DEFAULT_CONFIG)
    macros = settings.parsing.macro_stubs
    print("training...", file=sys.stderr)
    trees = [parse(p.read_bytes(), macros) for p in source_files(settings.paths.train_dir, settings.data.extensions)]
    for model in models.values():
        for tree in trees:
            model.train(tree)
        model.fit()
    print("ready: type C++ below, suggestions pop up as you go", file=sys.stderr)


class ModelCompleter(Completer):
    def __init__(self, models: dict[str, Model]) -> None:
        self.models = models
        self.names = list(models)
        self.active = 0

    @property
    def name(self) -> str:
        return self.names[self.active]

    def switch(self) -> None:
        self.active = (self.active + 1) % len(self.names)

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterator[Completion]:
        code = document.text_before_cursor
        typed = re.search(r"#?\w*$", code).group()  # type: ignore[union-attr]
        prefix = code[: len(code) - len(typed)].encode()
        tree = parse(prefix, repair=True)
        history = [t.text for t in tokens(tree) if t.end_byte <= len(prefix)][-HISTORY:]
        context = Context(history, slot_at(tree, len(prefix)))
        for word, score in self.models[self.name].predict(context, typed, K):
            yield Completion(word, start_position=-len(typed), display_meta=f"{score:.5f}")


def key_bindings(completer: ModelCompleter) -> KeyBindings:
    keys = KeyBindings()

    @keys.add("tab")
    def accept(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        state = buffer.complete_state
        choice = state.current_completion if state else None
        choice = choice or next(completer.get_completions(buffer.document, CompleteEvent()), None)
        if choice:
            buffer.apply_completion(choice)

    @keys.add("f2")
    def switch(event: KeyPressEvent) -> None:
        completer.switch()
        event.current_buffer.start_completion()

    @keys.add("c-q")
    def quit_(event: KeyPressEvent) -> None:
        event.app.exit(result="")

    return keys


def main() -> None:
    models = pick_models()
    train(models)
    completer = ModelCompleter(models)
    session: PromptSession[str] = PromptSession(
        multiline=True,
        completer=ThreadedCompleter(completer),
        complete_while_typing=True,
        key_bindings=key_bindings(completer),
        bottom_toolbar=lambda: f" model: {completer.name}  ·  Tab accept  ·  ↑↓ choose  ·  F2 switch  ·  Ctrl-Q quit",
        prompt_continuation=lambda width, line, wrap: "",
    )
    try:
        session.prompt("")
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
