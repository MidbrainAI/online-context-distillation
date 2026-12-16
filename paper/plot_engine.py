"""Throughput and time to first token in vLLM against the number of distinct standing contexts in use
(bench_vllm.py runs): the context as a prefix-cached prompt, or as a per-request adapter."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = HERE.parent / "experiments" / "results"
RUN = sys.argv[1] if len(sys.argv) > 1 else "cd-vllm2-mistral-ctx4k-20261207-011342"
CONC = int(sys.argv[2]) if len(sys.argv) > 2 else 64
OUT = sys.argv[3] if len(sys.argv) > 3 else "fig_engine.png"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
rows = [r for r in json.load(open(R / RUN / "vllm.json"))["rows"] if r["concurrency"] == CONC]
get = lambda arm: sorted((r.get("contexts", 1), r) for r in rows if r["arm"] == arm)
prompt, adapter = get("prompt"), get("adapter")
bare = next(r for r in rows if r["arm"] == "bare")
paper_run = RUN == "cd-vllm2-mistral-ctx4k-20261207-011342" and CONC == 64
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.85))
for ax, key, label in ((axes[0], "tokens_per_s", "Generated tokens per second"),
                       (axes[1], "ttft_mean", "Mean time to first token (s)")):
    ax.plot([n for n, _ in prompt], [r[key] for _, r in prompt], color=BLUE, lw=2, marker="o", ms=4, label="Prefix caching")
    ax.plot([n for n, _ in adapter], [r[key] for _, r in adapter], color=ORANGE, lw=2, marker="o", ms=4, label="LoRA adapter")
    ax.axhline(bare[key], color=MUTED, lw=1, ls="--", label="Bare model", zorder=1)
    if paper_run:
        ax.axvline(51, color=INK, lw=1.2, ls=":", label="Cache capacity (≈51 documents)", zorder=1)
        ax.set_xticks([n for n, _ in prompt])
    ax.set_title(label, fontsize=10, color=INK)
    ax.tick_params(labelsize=9, colors=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
axes[0].set_ylim(0, None)
axes[1].set_yscale("log")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
           columnspacing=1.2, handlelength=2, fontsize=9, frameon=False)
fig.supxlabel("Distinct documents in rotation", fontsize=10)
fig.subplots_adjust(left=0.085, right=0.985, top=0.77, bottom=0.2, wspace=0.2)
fig.savefig(HERE / "figures" / OUT, dpi=220)
if paper_run:
    fig.savefig(HERE / "figures" / "fig_engine.pdf")
print("wrote", OUT)
