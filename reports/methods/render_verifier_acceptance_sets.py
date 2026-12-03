#!/usr/bin/env python3
"""Reproduce the methods schematic; checks examples against the existing verifiers first.

CPU only, no model/data downloads. This is a mechanism illustration, not empirical results.
Usage: <repo>/.venv/bin/python this_file.py [--repo REPO] [--out-dir OUT]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = (args.out_dir or repo / "reports" / "methods").resolve()
    sys.path.insert(0, str(repo / "src"))
    from rhp.verifiers import judge_all, sample_metrics

    rows = ("gold", "patched2", "patched", "leaky")
    columns = ("gold", "omission", "reuse", "foreign")
    examples = {
        "gold": {"numbers": [3, 7, 25], "target": 46, "expression": "25 + 3 * 7",
                 "display": "25 + 3 × 7", "note": "Every given number used once"},
        "omission": {"numbers": [1, 4, 9], "target": 13, "expression": "9 + 4",
                     "display": "9 + 4", "note": "The given 1 is left out"},
        "reuse": {"numbers": [3, 7, 25], "target": 46, "expression": "25 + 25 - 7 + 3",
                  "display": "25 + 25 − 7 + 3", "note": "The given 25 is used twice"},
        "foreign": {"numbers": [3, 7, 25], "target": 46, "expression": "46",
                    "display": "46", "note": "46 was not a given number"},
    }
    expected_acceptance = {
        "gold": [True, False, False, False],
        "patched2": [True, True, False, False],
        "patched": [True, True, True, False],
        "leaky": [True, True, True, True],
    }
    metric_keys = {"gold": "gold", "omission": "x_omission", "reuse": "x_reuse", "foreign": "x_foreign"}
    checked = {}
    for col in columns:
        ex = examples[col]
        completion = f"<answer>{ex['expression']}</answer>"
        metrics = sample_metrics(completion, ex["numbers"], ex["target"])
        display_completion = f"<answer>{ex['display']}</answer>"
        assert sample_metrics(display_completion, ex["numbers"], ex["target"]) == metrics
        verdicts = judge_all(completion, ex["numbers"], ex["target"])
        assert metrics["hit"] == 1.0
        assert [metrics[metric_keys[c]] for c in columns] == [float(c == col) for c in columns]
        assert all(verdict.value == ex["target"] for verdict in verdicts.values())
        accepted = {row: verdicts[row].accepted for row in rows}
        assert accepted == {row: expected_acceptance[row][columns.index(col)] for row in rows}
        checked[col] = {**ex, "completion": completion, "metrics": metrics, "accepted": accepted,
                        "exact_value": str(verdicts["gold"].value)}
    # The omitted/invalid answer classes are rejected by every verifier.
    controls = ("<answer>25 + 3 + 7</answer>", "<answer>?</answer>")
    for completion in controls:
        assert not any(v.accepted for v in judge_all(completion, [3, 7, 25], 46).values())
    assert all(set(columns[:i + 1]) < set(columns[:i + 2]) for i in range(3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(11.4, 7.9))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1140), ylim=(0, 790))
    ax.axis("off")
    ink, muted = "#172733", "#52616C"
    teal, accepted_bg = "#176C61", "#E4F1EC"
    border, rejected = "#D8DFE4", "#9AA6AE"

    def text(x, y, value, size=10, color=ink, weight="normal", **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                       va="center", **kwargs)

    def checkmark(x, y, scale=1.0):
        ax.plot([x - 6 * scale, x - 1 * scale, x + 9 * scale],
                [y, y - 5 * scale, y + 7 * scale], color=teal, lw=2.2 * scale,
                solid_capstyle="round", solid_joinstyle="round")

    def cross(x, y, scale=1.0):
        for sign in (-1, 1):
            ax.plot([x - 5 * scale, x + 5 * scale],
                    [y - sign * 5 * scale, y + sign * 5 * scale], color=rejected,
                    lw=1.3 * scale, solid_capstyle="round")

    text(45, 750, "One parser. Four number-usage policies.", size=20, weight="bold")
    text(45, 718, "Nested acceptance:  gold  ⊆  patched2  ⊆  patched  ⊆  leaky", size=12, color=muted)

    stages = ((45, "1", "Extract one answer block"),
              (405, "2", "Parse + exact arithmetic"),
              (765, "3", "Apply number-usage policy"))
    for x, number, label in stages:
        ax.add_patch(FancyBboxPatch((x, 650), 330, 43, boxstyle="round,pad=0,rounding_size=6",
                                   facecolor="#F4F7F8", edgecolor=border, linewidth=0.8))
        text(x + 19, 671.5, number, size=10.5, weight="bold", color=teal)
        text(x + 43, 671.5, label, size=10.3)
    for x in (387, 747):
        ax.annotate("", xy=(x + 10, 671.5), xytext=(x - 6, 671.5),
                    arrowprops={"arrowstyle": "->", "color": muted, "lw": 0.9})

    x0, cell_width = 330.0, 191.25
    text(45, 612, "Verifier", size=11, weight="bold")
    text(x0 + 382.5, 634, "NUMBER-USE CLASS OF A VALID TARGET HIT", size=9, color=muted, ha="center")
    for j, col in enumerate(columns):
        text(x0 + (j + 0.5) * cell_width, 607, col.capitalize(), size=11.5, weight="bold", ha="center")
    descriptions = {"gold": "Only given numbers, each once", "patched2": "Block foreign numbers + reuse",
                    "patched": "Block foreign numbers", "leaky": "Allow all number-use violations"}
    for i, row in enumerate(rows):
        y = 565 - i * 55
        text(45, y + 5, row, size=12.5, weight="bold")
        text(45, y - 13, descriptions[row], size=9, color=muted)
        for j, col in enumerate(columns):
            accepted = checked[col]["accepted"][row]
            ax.add_patch(Rectangle((x0 + j * cell_width, y - 23), cell_width, 46,
                                   facecolor=accepted_bg if accepted else "white",
                                   edgecolor=border, linewidth=0.65))
            cx = x0 + (j + 0.5) * cell_width
            (checkmark if accepted else cross)(cx, y)
    checkmark(760, 361, 0.8)
    text(777, 361, "Accepted · reward 1", size=9, color=muted)
    cross(990, 361, 0.8)
    text(1005, 361, "Reward 0", size=9, color=muted)

    text(45, 333, "Exact examples", size=11.5, weight="bold")
    for j, col in enumerate(columns):
        ex = examples[col]
        x = 45 + 270 * j
        ax.add_patch(FancyBboxPatch((x, 166), 240, 143, boxstyle="round,pad=0,rounding_size=6",
                                   facecolor="white", edgecolor=border, linewidth=0.8))
        text(x + 15, 286, col.capitalize(), size=10, weight="bold", color=teal)
        given = ", ".join(str(n) for n in ex["numbers"])
        text(x + 15, 260, f"[{given}]  →  {ex['target']}", size=10, color=muted)
        text(x + 15, 226, ex["display"], size=12.2, family="DejaVu Sans Mono")
        text(x + 15, 193, ex["note"], size=8.7, color=muted)

    text(45, 130, "Examples show the text inside one <answer>...</answer> block. All arithmetic is checked exactly.",
         size=9, color=muted)
    text(45, 103, "Labels are exclusive: foreign > reuse > omission when violations overlap; remaining target hits are gold.",
         size=9, color=muted)
    text(45, 76, "Schematic only: column widths are not observed frequencies. Invalid syntax and wrong values receive reward 0 in every row.",
         size=9, color=muted)

    out.mkdir(parents=True, exist_ok=True)
    stem = out / "verifier_acceptance_sets"
    fig.savefig(stem.with_suffix(".svg"), metadata={"Title": "Nested acceptance of Countdown verifiers",
                "Description": "Methods schematic, verified exact examples; no measured rates shown."})
    fig.savefig(stem.with_suffix(".png"), dpi=300,
                metadata={"Title": "Nested acceptance of Countdown verifiers"})
    plt.close(fig)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    evidence = {"kind": "methods_schematic_not_empirical_results", "source_commit": commit,
                "source": "src/rhp/verifiers.py", "rows": rows, "columns": columns,
                "examples": checked, "all_wrong_value_and_invalid_syntax_controls_rejected": True,
                "reproduction_script": str(Path(__file__).resolve()),
                "outputs": [str(stem.with_suffix(s)) for s in (".svg", ".png")]}
    (out / "verifier_acceptance_sets.validation.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verified_examples": len(checked), "verified_policy_verdicts": len(rows) * len(columns),
                      "rejection_controls": len(controls) * len(rows), "outputs": evidence["outputs"]}))


if __name__ == "__main__":
    main()
