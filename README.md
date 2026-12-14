# Mini-Copilot
A mini-copilot that predicts C++ code, built in Python.

# The Big Picture 

As the name suggests, abstract syntax trees (ASTs) abstract away detail. They are easier to read because they drop syntactic clutter and keep a more intentional focus on the structure of the input (Bendersky, 2009). This simplicity is beneficial for analysis and translation, but for a code-prediction tool it drops too much: punctuation such as ';' and ')' is often exactly the token the user needs next. To make up for this, I use a concrete syntax tree (CST), produced by tree-sitter. A CST is more complicated to look at, but it keeps every token and syntactic detail, and tree-sitter builds one even for incomplete code. That makes the CST the source of truth for tokens. Its leaf nodes define the word tokens and the n-gram "bins," and from it I derive an abstract view (the named ancestor nodes and field labels at the cursor) that gives the AST model its grammatical context. The letter n-grams complete a token while the user is still in the middle of typing it, and the word n-grams predict the next full word or token. In short, the letter and word n-grams cover each other's shortcomings, while the AST context tells both what kind of token fits.

|            | CST                                                                | AST                                       |
|------------|--------------------------------------------------------------------|-------------------------------------------|
| Comes from | `tree-sitter`, directly                                            | Simplifying the CST                       |
| Keeps      | Every token, including punctuation, plus error nodes               | Only named nodes and field labels         |
| Analogy    | CST is like a full word transcript of the data                     | An AST is alike a summary of the data     |
| Used for   | Parsing broken code, tokens, test cut points, punctuation answers  | Answering "What kind of token goes here?" |

# Data Flow Diagram 

## Training 
```mermaid
flowchart LR
    TC["Training C++ code<br/>(7 projects)"] -->|"source files"| TS["tree-sitter parser"]
    TS -->|"CST"| CST["CST"]
    CST -->|"characters"| LC[("Letter n-gram counts<br/>n = 1–10")]
    CST -->|"leaf tokens"| WC[("Word n-gram counts<br/>n = 1–10")]
    CST -->|"named nodes + fields"| AC[("AST-context counts")]

    classDef input fill:#e5e7eb,stroke:#4b5563,color:#111827
    classDef parse fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4b
    classDef store fill:#fef3c7,stroke:#b45309,color:#451a03

    class TC input
    class TS,CST parse
    class LC,WC,AC store
```

## Testing
```mermaid
flowchart LR
    TY["Typed code up to cursor<br/>(or test file cut point)"] -->|"partial file"| RP["Repair<br/>close what is open"]
    RP -->|"closed prefix"| TS["tree-sitter parser"]
    TS -->|"CST with ERROR / MISSING"| CST["CST"]

    LC[("Letter n-gram counts")] -.->|"loaded"| LM["Letter n-gram model"]
    WC[("Word n-gram counts")] -.->|"loaded"| WM["Word n-gram model"]
    AC[("AST-context counts")] -.->|"loaded"| AM["AST model"]

    CST -->|"last n-1 chars"| LM
    CST -->|"last n-1 tokens"| WM
    CST -->|"AST view"| AM
    CST -.->|"walk up from cursor"| SC["Scope candidates<br/>(planned)"]
    CST -.->|"AST context key"| CA["Structural cache<br/>(planned)"]

    LM -->|"candidates"| CR["Combine & rank<br/>(planned)"]
    WM -->|"candidates"| CR
    AM -->|"token kind + candidates"| CR
    SC -.->|"in-scope names"| CR
    CA -.->|"recent tokens here"| CR

    CR -->|"ranked list"| PF["Prefix filter"]
    PF -->|"top-k suggestions"| OUT["Output<br/>evaluation"]

    classDef input fill:#e5e7eb,stroke:#4b5563,color:#111827
    classDef parse fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4b
    classDef store fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef model fill:#ede9fe,stroke:#6d28d9,color:#2e1065
    classDef planned fill:#f3f4f6,stroke:#9ca3af,color:#6b7280,stroke-dasharray:4 3
    classDef combine fill:#ffedd5,stroke:#c2410c,color:#431407
    classDef out fill:#fce7f3,stroke:#be185d,color:#500724

    class TY input
    class RP,TS,CST parse
    class LC,WC,AC store
    class LM,WM,AM model
    class SC,CA planned
    class CR,PF combine
    class OUT out
```

# Architecture
```
Mini-Copilot
├── analysis
│   ├── figures          # plots made from eval.json
│   └── results          # eval.json + eval.log from the last evaluation
├── config               # settings.yaml: projects, split rule, macro list
├── data
│   ├── raw              # untouched downloads at pinned commits
│   ├── test             # held-out projects (30% of lines)
│   └── train            # training projects (70% of lines)
├── docs
│   └── report           # the written report
├── .github
│   └── workflows        # CI: ruff + pytest on every push and PR
├── scripts              # entry points: fetch, split, evaluate, plot, editor
├── src
│   └── mini_copilot     # the package: config, metrics, file helpers
│       ├── models       # the Predictor protocol + slot (AST) model
│       │   └── ngram    # trie, Kneser-Ney, word + letter models
│       └── parsing
│           ├── ast      # slots: the grammar context of each token
│           └── cst      # tree-sitter parse, macro blanking, prefix repair
└── tests
    ├── ast              # slot tests
    ├── cst              # parser, macro and repair tests
    ├── models           # predict() tests across models
    └── ngram            # trie + Kneser-Ney tests
```

## Overview
The code is a one-way pipeline. `parsing/cst` turns C++ text into a tree-sitter CST. Before parsing it blanks macros the parser cannot read, and at the cursor it closes anything left open. `parsing/ast` reads that CST into slots, the grammar context of each token. `models` learns from the tokens (word and letter n-grams) and from the slots (AST model), and all three are smoothed with interpolated Kneser-Ney. `scripts` sit on top: they fetch and split the data, evaluate every model and plot the results, and run the editor. Nothing in `src` imports from `scripts`, so the package can be tested without any data on disk.

**Pattern: Strategy.** Every model satisfies one `Predictor` protocol (`models/base.py`) with a single method, `predict(context, typed, k)`. The evaluator and the editor loop over models without knowing which is which. Adding a new model means writing one class, without touching `evaluate.py` or `try_models.py`.

# Scoped Features
| Feature | Done |
|---|---|
| 10+ projects in one language (C++), sources documented | ✅ |
| Smoothing for words never seen in training (Kneser-Ney) | ✅ |
| 70% train / 30% test split (by whole project) | ✅ |
| Letter n-gram model, n = 1 to 10 | ✅ |
| Word n-gram model, n = 1 to 10 | ✅ |
| AST of the language (tree-sitter CST + slots) | ✅ |
| Predictions from what the user is typing | ✅ |
| Truncate full files to a prediction context | ✅ |
| Error-tolerant parser that fills in missing syntax tokens | ✅ |
| Check syntax compliance of each prediction | ⬜ |
| Accuracy metric (from perplexity) | ✅ |
| Edit distance metric (help score) | ✅ |
| Results for every n and for the AST model | ✅ |
| Identify the best model | ⬜ |
| Best model in a text editor | ✅ |
| Swap in a second model in the editor | ✅ |
| Document the editor experience with both models | ⬜ |

# Best Model
I found the word 7-gram to work best, with a benefit of +0.165. The word 6-gram (+0.163) and the word 9- and 10-grams (+0.156) were not far behind. I was surprised that it had the best help score of any model (−0.059) and an accuracy of 0.502, since a word model only sees the last few tokens and knows nothing about the structure of the file. My best explanation is that code is far more repetitive than natural language, so "x usually comes after y" goes a long way (Hindle et al. [3]). The AST model was still the most accurate (0.588) and had the lowest perplexity (79.1), but its suggestions helped less.

While researching this, I found a hole in my testing: it assumes the user is perfect. Every test position types the true token exactly and never makes a typo or changes their mind. This "perfect user" assumption turns out to be common in natural language processing research. Going forward, I think it would be interesting to find a better way to simulate real users in the test suite.

As for my own experience with the models, this project definitely gave me a bigger appreciation for early Copilot and other auto-complete tools.

Lastly, as a sort of conclusion, I believe a hybrid approach would be the most beneficial. I would combine the letter n-gram with the AST model: the letter model covers the AST's shortcomings by finishing the word being typed, while the AST provides the big context clues about what kind of token belongs at the cursor. Used together, the two models could balance each other out.

# Known Bugs
- **The editor doesn't blank macros at prediction time.** `scripts/try_models.py` trains on macro-blanked files, but `suggest()` parses what you type with `parse(prefix, repair=True)` and no macro list. Code that uses a listed macro gets worse context in the editor than it did in evaluation.
- **Letter models have the same help score for n = 2 to 10** (−0.215 in `eval.log`), while their accuracy still changes with n. This looks like a bug in how letter suggestions are ranked or scored, not a real result. Still being looked into.
- **Slot leak.** In `a + b`, the slot of `+` includes `binary_expression`, which the parser can't know about while the user is still typing. Training and prediction slots can differ slightly (`parsing/ast/slots.py`).
- **Checkpoints drop when the cursor moves back.** The editor's repair scanner only sees text before the cursor, so moving left throws away later checkpoints and the next keystrokes rescan more than they need to. This is slower but still correct.

# Running (from a fresh clone)
`OS:` Ubuntu 22.04.5, Python 3.10

## Setup
```
cd Mini-Copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Download the 10 projects at their pinned commits into `data/raw/` and write `data/sources.csv`:
```
python scripts/fetch_data.py
```
Split whole projects into `data/train/` and `data/test/` and write `data/split_manifest.csv`:
```
python scripts/split_data.py
```

## Evaluate
Train every model on `data/train`, score them on `data/test`, and write `analysis/results/eval.json`:
```
python scripts/evaluate.py
```
Plot the results into `analysis/figures/`:
```
python scripts/plot_results.py
```

## Try the editor
Open the editor. Pick a model and n in the toolbar. Tab accepts a suggestion, Up/Down choose, Esc hides:
```
python scripts/try_models.py
```

# Testing
`pytest` runs 62 unit tests, split by area: `cst` (parsing, macros, repair), `ast` (slots), `ngram` (trie, Kneser-Ney), `models` (predict) and `test_metrics.py`. CI runs `ruff check`, `ruff format --check` and `pytest` on every push and pull request.
```
ruff check . && ruff format --check .
pytest
```

# Resources
1. Tree-sitter Playground: https://tree-sitter.github.io/tree-sitter/7-playground.html
2. Trnka & McCoy, *Evaluating Word Prediction: Framing Keystroke Savings*: https://www.researchgate.net/publication/220874693_Evaluating_Word_Prediction_Framing_Keystroke_Savings
3. Hindle et al., *On the Naturalness of Software*: https://www.cs.ucdavis.edu/~devanbu/natural.pdf
4. Jurafsky & Martin, *Speech and Language Processing*, Appendix C (Kneser-Ney): https://web.stanford.edu/~jurafsky/slp3/C.pdf
5. Bendersky, *Abstract vs. Concrete Syntax Trees*: https://eli.thegreenplace.net/2009/02/16/abstract-vs-concrete-syntax-trees

More, with access dates: [docs/sources.md](docs/sources.md)
