"""A pop-up C++ editor that shows a model's top-5 next tokens, with their probabilities, as you type.

Usage: python scripts/try_models.py   (pick the model and n in the toolbar; Tab accepts, Up/Down choose, Esc hides)"""

from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
from tkinter import font, ttk

from tree_sitter import Tree

from mini_copilot.config import DEFAULT_CONFIG, load_settings
from mini_copilot.files import source_files
from mini_copilot.models import Context, LetterModel, SlotModel, Suggestions, WordModel
from mini_copilot.parsing.ast import slot_at
from mini_copilot.parsing.cst import parse, tokens

Model = WordModel | LetterModel | SlotModel
Key = tuple[str, int]
KINDS: dict[str, type[Model]] = {"word": WordModel, "letter": LetterModel, "ast": SlotModel}
N_RANGE = {"word": (1, 10), "letter": (1, 10), "ast": (0, 8)}
DEFAULT_N = {"word": 4, "letter": 10, "ast": 4}
TOP = 5
HISTORY = 9
TYPED = re.compile(r"#?\w*$")
PASSIVE_KEYS = {"Up", "Down", "Tab", "Escape", "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R"}


def training_trees() -> list[Tree]:
    settings = load_settings(DEFAULT_CONFIG)
    macros = settings.parsing.macro_stubs
    return [parse(p.read_bytes(), macros) for p in source_files(settings.paths.train_dir, settings.data.extensions)]


def train(key: Key, trees: list[Tree]) -> Model:
    kind, n = key
    model = KINDS[kind](n)
    for tree in trees:
        model.train(tree)
    model.fit()
    return model


def suggest(model: Model, code: str) -> tuple[str, Suggestions]:
    """The partly typed token at the end of `code`, and the model's top completions for it."""
    typed = TYPED.search(code).group()  # type: ignore[union-attr]
    prefix = code[: len(code) - len(typed)].encode()
    tree = parse(prefix, repair=True)
    history = [t.text for t in tokens(tree) if t.end_byte <= len(prefix)][-HISTORY:]
    return typed, model.predict(Context(history, slot_at(tree, len(prefix))), typed, TOP)


def percent(p: float) -> str:
    return f"{p * 100:.3g}%"


class Trainer:
    """Trains models one at a time on a background thread, so the window never freezes."""

    def __init__(self) -> None:
        self.jobs: queue.Queue[Key] = queue.Queue()
        self.done: queue.Queue[tuple[Key, Model]] = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        trees = training_trees()
        while True:
            key = self.jobs.get()
            self.done.put((key, train(key, trees)))


class Editor:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.trainer = Trainer()
        self.models: dict[Key, Model] = {}
        self.queued: set[Key] = set()
        self.rows: Suggestions = []
        self.typed = ""
        self.selected = 0
        self.dismissed = False
        self.refresh_job: str | None = None

        root.title("Mini-Copilot")
        mono = font.nametofont("TkFixedFont").copy()
        mono.configure(size=12)

        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        self.kind = tk.StringVar(value="word")
        self.n = tk.IntVar(value=DEFAULT_N["word"])
        ttk.Label(bar, text="Model").pack(side="left")
        kinds = ttk.Combobox(bar, textvariable=self.kind, values=list(KINDS), state="readonly", width=7)
        kinds.pack(side="left", padx=(4, 12))
        kinds.bind("<<ComboboxSelected>>", lambda _: self.on_kind())
        self.n_label = ttk.Label(bar, text="n")
        self.n_label.pack(side="left")
        self.n_box = ttk.Spinbox(bar, textvariable=self.n, width=4, state="readonly", command=self.on_n)
        self.n_box.pack(side="left", padx=4)
        self.status = ttk.Label(bar, foreground="gray")
        self.status.pack(side="right")

        self.text = tk.Text(root, font=mono, undo=True, wrap="none", width=90, height=30)
        self.text.pack(fill="both", expand=True)
        self.text.focus_set()
        self.popup = tk.Frame(self.text, bg="gray60", padx=1, pady=1)
        self.labels = [
            (tk.Label(self.popup, font=mono, anchor="w", padx=6), tk.Label(self.popup, font=mono, anchor="e", padx=6))
            for _ in range(TOP)
        ]
        for row, (word, prob) in enumerate(self.labels):
            word.grid(row=row, column=0, sticky="ew")
            prob.grid(row=row, column=1, sticky="ew")

        self.text.bind("<KeyRelease>", self.on_key)
        self.text.bind("<ButtonRelease-1>", lambda _: self.schedule())
        self.text.bind("<Tab>", self.on_tab)
        self.text.bind("<Up>", lambda _: self.move(-1))
        self.text.bind("<Down>", lambda _: self.move(1))
        self.text.bind("<Escape>", self.on_escape)

        self.on_kind()
        self.poll()

    @property
    def key(self) -> Key:
        return self.kind.get(), self.n.get()

    def on_kind(self) -> None:
        kind = self.kind.get()
        low, high = N_RANGE[kind]
        self.n_label.configure(text="depth" if kind == "ast" else "n")
        self.n_box.configure(from_=low, to=high)
        self.n.set(DEFAULT_N[kind])
        self.on_n()

    def on_n(self) -> None:
        key = self.key
        if key not in self.models and key not in self.queued:
            self.queued.add(key)
            self.trainer.jobs.put(key)
        self.show_status()
        self.refresh()

    def show_status(self) -> None:
        kind, n = self.key
        state = "ready" if self.key in self.models else "training..."
        self.status.configure(
            text=f"{kind} {self.n_label.cget('text')}={n}: {state}   Tab accept, Up/Down choose, Esc hide"
        )

    def poll(self) -> None:
        while not self.trainer.done.empty():
            key, model = self.trainer.done.get()
            self.models[key] = model
            if key == self.key:
                self.show_status()
                self.refresh()
        self.root.after(100, self.poll)

    def on_key(self, event: tk.Event) -> None:
        if event.keysym not in PASSIVE_KEYS:
            self.dismissed = False
            self.schedule()

    def schedule(self) -> None:
        if self.refresh_job:
            self.root.after_cancel(self.refresh_job)
        self.refresh_job = self.root.after(30, self.refresh)

    def refresh(self) -> None:
        self.refresh_job = None
        model = self.models.get(self.key)
        if model is None or self.dismissed:
            self.hide()
            return
        self.typed, self.rows = suggest(model, self.text.get("1.0", "insert"))
        self.selected = 0
        self.draw()

    def draw(self) -> None:
        box = self.text.bbox("insert")
        if not self.rows or box is None:
            self.hide()
            return
        for row, (word, prob) in enumerate(self.labels):
            if row < len(self.rows):
                text, p = self.rows[row]
                colour = "#cce4ff" if row == self.selected else "white"
                word.configure(text=text, bg=colour)
                prob.configure(text=percent(p), bg=colour)
                word.grid()
                prob.grid()
            else:
                word.grid_remove()
                prob.grid_remove()
        x, y, _, height = box
        self.popup.place(x=x, y=y + height)
        self.popup.lift()

    def hide(self) -> None:
        self.rows = []
        self.popup.place_forget()

    def visible(self) -> bool:
        return bool(self.rows) and self.popup.winfo_ismapped()

    def move(self, step: int) -> str | None:
        if not self.visible():
            return None
        self.selected = (self.selected + step) % len(self.rows)
        self.draw()
        return "break"

    def on_tab(self, _: tk.Event) -> str:
        if self.visible():
            word = self.rows[self.selected][0]
            self.text.delete(f"insert-{len(self.typed)}c", "insert")
            self.text.insert("insert", word)
            self.schedule()
        else:
            self.text.insert("insert", "    ")
        return "break"

    def on_escape(self, _: tk.Event) -> str:
        self.dismissed = True
        self.hide()
        return "break"


def main() -> None:
    root = tk.Tk()
    Editor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
