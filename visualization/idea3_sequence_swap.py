"""Sequence counts, matched-MRI advantage and own MRI risk for the locked cohorts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from glioma.eval.idea3_sequence import BY_COST, NAMES


def interval(value):
    lo, hi = value["ci95"]
    return f"{value['estimate']:.5f} [{lo:.5f}, {hi:.5f}]"


def write_results(result, output):
    colors = ["#6c7287", "#2674ac", "#008575", "#ce7407", "#973d6e"]
    costs = [bin(i).count("1") for i in range(16)]
    lines = [f"# Sequence exchange / {result['mode']}", "",
             "Matching = mean donor Brier minus own Brier. Positive values favor own MRI.",
             "Budgets average losses uniformly across same-size masks. Intervals resample recipients.",
             "Mask bits 1, 2, 4 and 8 refer to T1, T1ce, T2 and FLAIR respectively."]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    for col, (name, cohort) in enumerate(result["cohorts"].items()):
        raw = cohort["all"]["raw"]
        for mode, report in cohort["all"].items():
            lines += ["", f"## {name} / {mode} (n={report['n']}, swaps={report['directed_swaps']})", "",
                      "| Mask or budget | Input | Own Brier (95% CI) | Donor Brier | Matching (95% CI) |",
                      "|---|---|---:|---:|---:|"]
            for i, (label, row) in enumerate(report["subsets"].items()):
                lines.append(f"| {i} | {label} | {interval(row['own'])} | {row['donor_brier']:.5f} | "
                             f"{interval(row['matching'])} |")
            for cost, row in report["budgets"].items():
                lines.append(f"| k={cost} | uniform | {interval(row['own'])} | {row['donor_brier']:.5f} | "
                             f"{interval(row['matching'])} |")
        axes[0, col].set_title(f"{name}    /    n = {raw['n']}", weight="bold", fontsize=14)
        for row, key in enumerate(("own", "matching")):
            axis = axes[row, col]
            for k, indices in enumerate(BY_COST):
                values = [raw["subsets"][NAMES[i]][key]["estimate"] for i in indices]
                dx = np.linspace(-.17, .17, len(values)) if len(values) > 1 else [0.]
                axis.scatter(k + np.asarray(dx), values, color=colors[k], s=32, zorder=4)
            means = [stats[key]["estimate"] for stats in raw["budgets"].values()]
            bounds = np.array([stats[key]["ci95"] for stats in raw["budgets"].values()])
            axis.plot(range(5), means, color="#263950", lw=1.6, marker="D", ms=4)
            axis.fill_between(range(5), bounds[:, 0], bounds[:, 1], color="#647c94", alpha=.14)
            axis.set_xticks(range(5))
            axis.set_xlabel("Sequences read")
        axes[1, col].axhline(0, color="#adb6bf", linestyle="--", lw=1)
        axis = axes[2, col]
        for i, label in enumerate(NAMES):
            v = raw["subsets"][label]
            xy = (v["matching"]["estimate"], v["own"]["estimate"])
            axis.scatter(*xy, color=colors[costs[i]], s=40)
            if i in (0, 4, 12, 15):
                axis.annotate(label.upper(), xy, xytext=(0, 8 if i != 15 else -15),
                              textcoords="offset points", ha="center", fontsize=8)
        axis.margins(.22)
        axis.set_xlabel("Matching advantage (higher is better)")
    for row, label in enumerate(["Own Brier", "Matching advantage", "Own Brier"]):
        axes[row, 0].set_ylabel(label)
    for axis in axes.flat:
        axis.grid(alpha=.18)
        axis.set_axisbelow(True)
    fig.suptitle(f"Frozen MRI subsets   /   {result['mode']}   /   raw probabilities\n"
                 "Points: individual subsets     Line: uniform budget mean     Band: paired 95% interval",
                 fontsize=14)
    fig.savefig(output / "sequence_curves.png", dpi=160)
    plt.close(fig)
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
