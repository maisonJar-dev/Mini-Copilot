"""Plot accuracy, help, benefit and perplexity from eval.json for the word, letter and AST models.

Usage: python scripts/plot_results.py [--results analysis/results/eval.json] [--out analysis/figures]"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from mini_copilot.config import REPO_ROOT

FAMILIES = {
    "word": {"label": "Word n-gram", "color": "#257de0", "marker": "o"},
    "letter": {"label": "Letter n-gram", "color": "#f47230", "marker": "s"},
    "ast": {"label": "AST", "color": "#00b894", "marker": "D"},
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
ALPHA, BETA = 0.6, 0.4

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "font.size": 9,
        "lines.linewidth": 2,
        "lines.markersize": 6,
    }
)


def family(name: str) -> str:
    return name.split("-")[0]


def order(name: str) -> int:
    return int(name.split("-")[1])


def by_family(names: list[str], fam: str) -> list[str]:
    return sorted((n for n in names if family(n) == fam), key=order)


def style(fam: str) -> dict[str, Any]:
    return {"color": FAMILIES[fam]["color"], "marker": FAMILIES[fam]["marker"], "label": FAMILIES[fam]["label"]}


def end_label(ax: Axes, x: float, y: float, text: str, dx: float = 6, dy: float = 0) -> None:
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", color=TEXT, fontsize=8)


def ast_line(ax: Axes, y: float, orders: list[int]) -> None:
    ax.axhline(y, color=FAMILIES["ast"]["color"], linestyle="--", linewidth=2, label="AST (no order)")
    end_label(ax, orders[-1], y, "AST", dy=8)


def accuracy_by_order(results: dict[str, Any]) -> Figure:
    sug, orders = results["suggestions"], results["setup"]["orders"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for fam in ("word", "letter"):
        ys = [sug[n]["accuracy"] for n in by_family(list(sug), fam)]
        ax.plot(orders, ys, **style(fam))
        end_label(ax, orders[-1], ys[-1], FAMILIES[fam]["label"])
    ast_line(ax, sug["ast"]["accuracy"], orders)
    ax.set(
        xlabel="Order n (tokens of context for word, letters for letter)",
        ylabel="Accuracy (0 = uniform guess, 1 = certain)",
    )
    ax.set_title("Accuracy by model order", loc="left")
    ax.set_xticks(orders)
    ax.set_ylim(0, 0.7)
    ax.set_xlim(orders[0] - 0.3, orders[-1] + 1.8)
    ax.legend(loc="lower right")
    return fig


def help_at(row: dict[str, Any], typed: int) -> float | None:
    """Top-1 help after `typed` letters; at 0 letters, falls back to the per-file help."""
    cell = row["top_k"].get(str(typed), {})
    if "help" in cell:
        return cell["help"]
    return row["help"] if typed == 0 else None


def shade(hex_color: str, step: int, steps: int) -> str:
    """Order 1 is a light tint of the family colour, the highest order a darker shade of it."""
    rgb = [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]
    t = step / max(steps - 1, 1)
    if t < 0.5:
        mix = 0.45 + 1.1 * t
        rgb = [round(255 + (c - 255) * mix) for c in rgb]
    else:
        rgb = [round(c * (1 - 0.6 * (t - 0.5))) for c in rgb]
    return "#" + "".join(f"{c:02x}" for c in rgb)


def spread(ys: dict[str, float], gap: float) -> dict[str, float]:
    """Nudge label heights apart so no two are closer than `gap`, keeping their order."""
    placed: dict[str, float] = {}
    last = -math.inf
    for name, y in sorted(ys.items(), key=lambda kv: kv[1]):
        placed[name] = max(y, last + gap)
        last = placed[name]
    return placed


def help_by_typed(results: dict[str, Any]) -> Figure:
    """One line per model: mean top-1 help against letters already typed."""
    sug = results["suggestions"]
    typed = [j for j in results["setup"]["typed"] if help_at(sug["ast"], j) is not None]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.axhline(0, color=MUTED, linewidth=1)
    ends: dict[str, float] = {}
    for fam in ("word", "letter"):
        names = by_family(list(sug), fam)
        for step, name in enumerate(names):
            ys = [help_at(sug[name], j) for j in typed]
            ax.plot(
                typed,
                ys,
                color=shade(FAMILIES[fam]["color"], step, len(names)),
                marker=FAMILIES[fam]["marker"],
                markersize=4,
                linewidth=1.6,
            )
            ends[name] = ys[-1]
    ast_ys = [help_at(sug["ast"], j) for j in typed]
    ax.plot(typed, ast_ys, color=FAMILIES["ast"]["color"], marker="D", linewidth=2.4, markersize=6, zorder=4)
    ends["ast"] = ast_ys[-1]

    best = [max(by_family(list(sug), fam), key=lambda n: ends[n]) for fam in ("word", "letter")]
    picks = ["ast", *best, "word-1", "letter-1", "letter-2", "letter-10"]
    shown = {n: ends[n] for n in dict.fromkeys(picks) if n in ends}
    lo, hi = ax.get_ylim()
    for name, y in spread(shown, gap=(hi - lo) * 0.045).items():
        ax.annotate(
            name,
            (typed[-1], ends[name]),
            xytext=(typed[-1] + 0.08, y),
            color=TEXT,
            fontsize=8,
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.8},
        )

    ax.set_xticks(typed, [f"{j}" for j in typed])
    ax.set_xlim(typed[0] - 0.1, typed[-1] + 0.6)
    ax.set_xlabel("Letters of the word already typed")
    ax.set_ylabel("Mean top-1 help (> 0 saves keystrokes)")
    ax.set_title("Help as the user types, one line per model", loc="left")
    handles = [Patch(color=f["color"], label=f["label"]) for f in FAMILIES.values()]
    handles.append(Patch(color="none", label="lighter → darker: order 1 → 10"))
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    return fig


def iso_label(ax: Axes, level: float, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """Name an iso-benefit line where it leaves the plot: right edge, else top edge, else left edge."""
    text = f"benefit {level:+.1f}"
    y_right = (level - ALPHA * xlim[1]) / BETA
    x_top = (level - BETA * ylim[1]) / ALPHA
    y_left = (level - ALPHA * xlim[0]) / BETA
    if ylim[0] < y_right < ylim[1]:
        point, offset, ha = (xlim[1], y_right), (-4, -10), "right"
    elif xlim[0] < x_top < xlim[1]:
        point, offset, ha = (x_top, ylim[1]), (6, -8), "left"
    elif ylim[0] < y_left < ylim[1]:
        point, offset, ha = (xlim[0], y_left), (4, 8), "left"
    else:
        return
    ax.annotate(text, point, xytext=offset, textcoords="offset points", color=MUTED, fontsize=7, ha=ha, va="center")


def benefit_chart(results: dict[str, Any]) -> Figure:
    sug = results["suggestions"]
    fig, (bars, scatter) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})

    ranked = sorted(sug, key=lambda n: sug[n]["benefit"])
    colors = [FAMILIES[family(n)]["color"] for n in ranked]
    bars.barh(ranked, [sug[n]["benefit"] for n in ranked], color=colors, height=0.75, edgecolor="white", linewidth=2)
    bars.axvline(0, color=MUTED, linewidth=1)
    bars.set_title("Benefit = 0.6·help + 0.4·accuracy", loc="left")
    bars.set_xlabel("Benefit (mean over test files)")
    bars.grid(axis="y", visible=False)
    bars.set_axisbelow(True)
    bars.tick_params(axis="y", labelsize=8, colors=TEXT)
    bars.legend(handles=[Patch(color=f["color"], label=f["label"]) for f in FAMILIES.values()], loc="lower right")

    helps = [sug[n]["help"] for n in sug]
    accs = [sug[n]["accuracy"] for n in sug]
    x_lo, x_hi = min(helps) - 0.05, max(max(helps) + 0.05, 0.05)
    y_lo, y_hi = 0, max(accs) + 0.1
    for level in (-0.1, 0.0, 0.1, 0.2):
        scatter.plot(
            [x_lo, x_hi], [(level - ALPHA * x) / BETA for x in (x_lo, x_hi)], color=MUTED, lw=1, ls=":", zorder=1
        )
        iso_label(scatter, level, (x_lo, x_hi), (y_lo, y_hi))
    for fam in FAMILIES:
        names = [n for n in sug if family(n) == fam]
        scatter.scatter(
            [sug[n]["help"] for n in names],
            [sug[n]["accuracy"] for n in names],
            color=FAMILIES[fam]["color"],
            marker=FAMILIES[fam]["marker"],
            s=55,
            edgecolors="white",
            linewidths=1.5,
            label=FAMILIES[fam]["label"],
            zorder=3,
        )
    best = max(sug, key=lambda n: sug[n]["benefit"])
    for name in dict.fromkeys([best, "ast", "word-1", "letter-1", "letter-10"]):
        if name in sug:
            dy = -12 if name == "letter-1" else 0
            end_label(scatter, sug[name]["help"], sug[name]["accuracy"], name, dy=dy)
    scatter.axvline(0, color=MUTED, linewidth=1)
    scatter.set(xlim=(x_lo, x_hi), ylim=(y_lo, y_hi))
    scatter.set_xlabel("Help (mean over test files, > 0 saves keystrokes)")
    scatter.set_ylabel("Accuracy (mean over test files)")
    scatter.set_title("Where benefit comes from: help vs accuracy", loc="left")
    scatter.legend(loc="lower left")
    fig.tight_layout()
    return fig


def accuracy_vs_perplexity(results: dict[str, Any]) -> Figure:
    sug, pp, vocab = results["suggestions"], results["perplexity"], results["setup"]["vocab"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    xs = [10 ** (k / 20) for k in range(0, 20 * 8 + 1)]
    ax.plot(
        xs,
        [max(0.0, 1 - math.log(x) / math.log(vocab)) for x in xs],
        color=MUTED,
        linewidth=1.5,
        label="ACC formula at corpus perplexity",
        zorder=1,
    )
    ax.axvline(vocab, color=MUTED, linestyle=":", linewidth=1)
    ax.annotate(
        f"|V| = {vocab:,}\n(uniform guess)",
        (vocab, 0.62),
        xytext=(5, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
    )
    for fam in FAMILIES:
        names = [n for n in sug if family(n) == fam]
        ax.scatter(
            [pp[n] for n in names],
            [sug[n]["accuracy"] for n in names],
            color=FAMILIES[fam]["color"],
            marker=FAMILIES[fam]["marker"],
            s=55,
            edgecolors="white",
            linewidths=1.5,
            label=FAMILIES[fam]["label"],
            zorder=3,
        )
    for name, dy in (("ast", 0), ("word-1", 0), ("word-10", 0), ("letter-1", 0), ("letter-10", 12)):
        if name in sug:
            end_label(ax, pp[name], sug[name]["accuracy"], name, dy=dy)
    ax.set_xscale("log")
    ax.set_xlim(1, 10**8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Perplexity over every test token (log scale, lower is better)")
    ax.set_ylabel("Accuracy (per-token mean over test files)")
    ax.set_title("Accuracy against perplexity", loc="left")
    ax.legend(loc="upper right")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "analysis/results/eval.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "analysis/figures")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())

    args.out.mkdir(parents=True, exist_ok=True)
    figures = {
        "accuracy_by_order.png": accuracy_by_order(results),
        "help_by_typed.png": help_by_typed(results),
        "benefit.png": benefit_chart(results),
        "accuracy_vs_perplexity.png": accuracy_vs_perplexity(results),
    }
    for filename, fig in figures.items():
        path = args.out / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")


if __name__ == "__main__":
    main()
