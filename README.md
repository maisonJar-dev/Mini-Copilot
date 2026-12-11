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

# Running (from a fresh clone)
`OS:` Ubuntu 22.04.5

## Getting the Data
Run from the repo root:
```
cd Mini-Copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the 10 projects into data/raw/, write data/sources.csv
```
python scripts/fetch_data.py
```

Fill data/train + data/test/ , writes data/split_manifest.csv
```
python scripts/split_data.py
```

## Evaluating
Train every model on `data/train`, score them on `data/test`, write `analysis/results/eval.json`.
```
python scripts/evaluate.py
```

## Development
```
ruff check . && ruff format --check .
pytest
```
CI runs both on every push and pull request (`.github/workflows/ci.yml`).

### [Resources](docs/sources.md)
- [Abstract vs. Concrete Syntax Trees, Eli Bendersky](https://eli.thegreenplace.net/2009/02/16/abstract-vs-concrete-syntax-trees)
