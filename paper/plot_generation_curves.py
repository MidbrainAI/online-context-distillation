"""Classification and generation scores relative to each model's in-context score."""
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

WORKSPACE = Path(__file__).resolve().parent
RESULTS = WORKSPACE.parent / "experiments" / "results"
PANELS = [
    ("GSM8K", "Mistral", ["cd-gsm8kraw-mistral-20261204-102553", "cd-gsm8kraw-mistral-u1-20261204-145122", "cd-gsm8kraw-mistral-u23-20261205-010213"]),
    ("GSM8K", "Qwen", ["cd-gsm8kraw-qwen-20261204-170233", "cd-gsm8kraw-qwen-u1-20261204-183247", "cd-gsm8kraw-qwen-u23-20261205-011848"]),
    ("CommonGen", "Gemma", ["cd-commongen-gemma-20261204-140636", "cd-commongen-gemma-u1-20261204-161549", "cd-commongen-gemma-u23-20261205-003504"]),
    ("CommonGen", "Mistral", ["cd-commongen-mistral-20261204-145104", "cd-commongen-mistral-u1-20261204-161559", "cd-commongen-mistral-u23-20261205-003511"]),
    ("CommonGen", "Qwen", ["cd-commongen-qwen-20261204-170238", "cd-commongen-qwen-u1-20261204-183346", "cd-commongen-qwen-u23-20261205-010724"]),
    ("Instructions", "Gemma", ["cd-sni-gemma-20261204-185653"]),
    ("Instructions", "Mistral", ["cd-sni-mistral-20261204-195910", "cd-sni-mistral-own10-20261204-212004"]),
    ("Instructions", "Qwen", ["cd-sni-qwen-20261204-200031"]),
]
MODEL_STYLES = {"Gemma": ("#2464a4", "o"), "Qwen": ("#bd641a", "s"), "Mistral": ("#288165", "^")}
CLASSIFICATION = {
    # Complete draws only; (rho, lambda) for masking and sampled passes from Appendix A.1.
    "Gemma": (["cd-final-gemma-s42-20261202-013821", "cd-final-gemma-s43-20261202-130229"],
              (0.03, 1000), (0.003, 1000)),
    "Qwen": (["cd-final2-qwen-a-s42-20261202-074935", "cd-final2-qwen-b-s42-20261202-093157",
              "cd-final-qwen-s43-20261203-085854"], (0.1, 100), (0.0003, 10)),
    "Mistral": (["cd-final3-mistral-a-s42-20261202-130730", "cd-final3-mistral-b-s42-20261202-152740"],
                (0.03, 100), (0.0003, 100)),
}


def classification_curves(model):
    runs, masking, sampled = CLASSIFICATION[model]
    cells = defaultdict(dict)
    for run in runs:
        draw = run.split("-s")[-1][:2]
        for path in (RESULTS / run).glob("online.s*.jsonl"):
            for row in map(json.loads, path.read_text().splitlines()):
                if row["unit"].startswith("mix"):
                    continue
                arm = row["arm"]
                if arm in ("in-context", "zero-shot"):
                    key = arm
                elif arm == "ridge/last" or arm.startswith("ridge/last+own10"):
                    extra = arm != "ridge/last"
                    if (row["rho"], row["lam"]) != (sampled if extra else masking):
                        continue
                    key = "sampled" if extra else "masking"
                else:
                    continue
                unit = (draw, row["unit"])
                n = row.get("requests_seen")
                if n in cells[key].setdefault(unit, {}):
                    raise ValueError(f"Duplicate checkpoint: {run}, {unit}, {key}, {n}")
                cells[key][unit][n] = 100 * row["buckets"]["in_context"]["acc"]
    units = cells["in-context"]
    if len(units) != (12 if model == "Mistral" else 24) or any(set(cells[k]) != set(units)
            for k in ("zero-shot", "masking", "sampled")):
        raise ValueError(f"Incomplete classification runs for {model}")
    baseline = mean(v[None] for v in units.values())
    zero = mean(v[0] for v in cells["zero-shot"].values())
    gaps = {}
    for arm in ("masking", "sampled"):
        rows = cells[arm]
        scores = [zero, *(mean(v[n] for v in rows.values()) for n in (10, 25, 50, 100)),
                  mean(v[max(v)] for v in rows.values())]
        gaps[arm] = [s - baseline for s in scores]
    return gaps


def curves(runs):
    """arm -> {requests: mean score over units}, with streams of 499 and 500 requests merged."""
    cells = defaultdict(lambda: defaultdict(dict))        # arm -> requests -> unit -> score
    for run in runs:
        for path in glob.glob(str(RESULTS / run / "bench.s*.jsonl")):
            for line in open(path):
                r = json.loads(line)
                if "1342" in r["unit"] or "in_context" not in r["buckets"]:
                    continue
                n = r.get("requests_seen")
                n = 500 if n in (499, 466) else n
                cells[r["arm"]][n][(run if "gsm8k" in r["unit"] or "commongen" in r["unit"] else "") + r["unit"]] = 100 * r["buckets"]["in_context"]["gold"]
    units = max(len(v) for v in cells["with-context"].values())
    # keep only checkpoints, and arms, that every unit has: a mean over fewer units is not comparable
    return {arm: {n: sum(v.values()) / len(v) for n, v in by_n.items() if len(v) == units}
            for arm, by_n in cells.items() if any(len(v) == units for v in by_n.values())}


def main():
    tasks = ("Classification", "GSM8K", "CommonGen", "Instructions")
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.25), width_ratios=[1.2, 1, 1, 1])
    # Share scales within each metric and align the in-context baseline across panels.
    for left, right, step in ((axes[0], axes[1], 10), (axes[2], axes[3], 5)):
        left.set_ylim(-5.35 * step, step)
        left.set_yticks(range(-5 * step, step + 1, step))
        right.sharey(left)
        right.tick_params(axis="y", labelleft=False)
    axes[1].set_xticks([0, 50, 150, 250, 300])
    axes[1].set_xlim(-10, 310)
    for ax in axes[2:]:
        ax.sharex(axes[1])
    for ax, task in zip(axes.flat, tasks):
        ax.axhline(0, color="#555555", linewidth=0.8, zorder=1)
        if task == "Classification":
            ax.axvline(112, color="#aaaaaa", linewidth=0.8, linestyle=":")
            for index, (model, (color, marker)) in enumerate(MODEL_STYLES.items()):
                gaps = classification_curves(model)
                for arm, style, offset in (("masking", "-", -8), ("sampled", "--", 8)):
                    face = color if arm == "masking" else "white"
                    ax.plot([0, 10, 25, 50, 100], gaps[arm][:-1], color=color, marker=marker,
                            linestyle=style, linewidth=1.1, markersize=3, markerfacecolor=face)
                    ax.plot(132 + offset + (index - 1) * 5, gaps[arm][-1], color=color,
                            marker=marker, markersize=3, markerfacecolor=face)
            ax.set_xticks([0, 10, 25, 50, 100, 132], ["0", "10", "25", "50", "100", "End"])
            ax.set_xlim(-5, 151)
        for dataset, model, runs in PANELS:
            if dataset != task:
                continue
            scores = curves(runs)
            teacher = scores["with-context"][None]
            color, marker = MODEL_STYLES[model]
            for arm, style in (("online/resp", "-"), ("online/resp+own10", "--")):
                if arm not in scores:
                    continue
                checkpoints = sorted(n for n in scores[arm] if 0 < n <= 300)
                gaps = [scores["no-context"][0] - teacher]
                gaps.extend(scores[arm][n] - teacher for n in checkpoints)
                ax.plot([0, *checkpoints], gaps, color=color, marker=marker,
                         linestyle=style, linewidth=1.1, markersize=3,
                        markerfacecolor=color if style == "-" else "white")
        metric = "Accuracy" if task in ("Classification", "GSM8K") else "ROUGE-L"
        title = "Written instructions" if task == "Instructions" else task
        ax.set_title(f"{title}\n{metric}", fontsize=9, pad=4)
        ax.tick_params(labelsize=8, pad=2, length=2.5)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", linewidth=0.5)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=model)
               for model, (color, marker) in MODEL_STYLES.items()]
    handles.extend([Line2D([], [], color="black", marker="o", markersize=4, label="Masking only"),
                    Line2D([], [], color="black", marker="o", markersize=4, markerfacecolor="white",
                           linestyle="--", label="With document-free passes")])
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.supxlabel("Fitting requests", fontsize=9, y=0.005)
    fig.supylabel("Difference (pts)", fontsize=9, x=0.005, y=0.46)
    fig.subplots_adjust(left=0.069, right=0.983, top=0.70, bottom=0.20, wspace=0.22)
    for extension in ("eps", "pdf"):
        fig.savefig(WORKSPACE / "figures" / f"fig_learning_curves.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    main()
