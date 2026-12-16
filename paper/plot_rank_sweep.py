"""Plot the draw-42 post-fit rank sweep and matched layer ablations."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "experiments" / "results"
RANKS = [4, 16, 64, 256, 1024]
MODELS = [
    ("Gemma", "cd-sweep-gemma-s42-20261202-221433", 26, 12, "#2464a4", "o"),
    ("Qwen", "cd-sweep-qwen-s42-20261202-221444", 36, 6, "#bd641a", "s"),
    ("Mistral", "cd-sweep-mistral-s42-20261203-002618", 32, 6, "#288165", "^"),
]


def load_scores(run, task_count):
    scores = defaultdict(dict)
    for path in sorted((RESULTS / run).glob("online.s*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            arm, unit = row["arm"], row["unit"]
            if unit.startswith("mix") or not (row.get("set") == "last" or arm == "ridge/last"):
                continue
            if unit in scores[arm]:
                raise ValueError(f"Duplicate observation: {run}, {arm}, {unit}")
            scores[arm][unit] = row["buckets"]["in_context"]
    tasks = set(scores["ridge/last"])
    if len(tasks) != task_count or any(set(rows) != tasks for rows in scores.values()):
        raise ValueError(f"Incomplete sweep: {run}")
    return {
        arm: (100 * mean(r["acc"] for r in rows.values()), mean(r["kl"] for r in rows.values()))
        for arm, rows in scores.items()
    }


def main():
    fig, (rank_ax, layer_ax) = plt.subplots(
        2, 1, figsize=(4.1, 3.15), gridspec_kw={"hspace": 0.62},
    )
    for group, (name, run, layers, task_count, color, marker) in enumerate(MODELS, start=-1):
        scores = load_scores(run, task_count)
        rank_ax.plot(range(len(RANKS)), [scores[f"rank/{r}"][0] for r in RANKS],
                     color=color, marker=marker, markersize=4, label=name)
        rank_ax.plot(len(RANKS) + group * 0.15, scores["ridge/last"][0], color=color, marker=marker, markersize=4)
        half = layers // 2
        arms = ["ridge/last", f"layers/first{half}", "layers/middle",
                f"layers/last{half}", "layers/even", "layers/odd"]
        bars = layer_ax.bar([i + group * 0.26 for i in range(len(arms))],
                            [scores[a][0] for a in arms], width=0.25, color=color)
        layer_ax.bar_label(bars, fmt="%.1f", label_type="center", rotation=90,
                           color="white", fontsize=7.5)
        for arm, (accuracy, kl) in scores.items():
            print(f"{name:7} {arm:15} {accuracy:.1f} / {kl:.3f}")

    rank_ax.set_xticks(range(len(RANKS) + 1), [*map(str, RANKS), "Dense"])
    rank_ax.set(xlabel="Adapter rank (all layers)", ylim=(61, 80))
    rank_ax.set_yticks([65, 70, 75, 80])
    layer_ax.set_xticks(range(6), ["All", "First", "Middle", "Last", "Even", "Odd"])
    layer_ax.set(xlabel="Layer placement (dense adapter)", ylim=(0, 80), xlim=(-0.5, 5.5))
    layer_ax.set_yticks([0, 20, 40, 60, 80])
    for ax, divider in ((rank_ax, 4.5), (layer_ax, 0.5)):
        ax.axvline(divider, color="#bbbbbb", lw=0.8, ls=":")
        ax.tick_params(labelsize=8.5, pad=2, length=2.5)
        ax.xaxis.label.set_size(9)
        ax.xaxis.labelpad = 2
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.supylabel("Held-out accuracy (%)", x=0.01, fontsize=9)
    fig.legend(*rank_ax.get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=9, columnspacing=1.4, handlelength=1.8)
    fig.subplots_adjust(left=0.13, bottom=0.14, top=0.86, right=0.965)
    fig.savefig(ROOT / "figures" / "fig_rank_sweep.pdf")


if __name__ == "__main__":
    main()
