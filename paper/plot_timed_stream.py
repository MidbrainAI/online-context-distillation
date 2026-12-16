"""Cumulative serving time over the two timed streams (demo_switch.py runs)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = HERE.parent / "experiments" / "results"
RUNS = [("Qwen", "cd-demo-gsm8k-qwen-20261205-201905", "#bd641a"),
        ("Mistral", "cd-demo-gsm8k-mistral-20261205-210743", "#288165")]
fig, ax = plt.subplots(figsize=(4.3, 2.7))
ax.axhline(0, color="#555555", lw=0.8)
switches = set()
for model, run, color in RUNS:
    rows = [json.loads(line) for line in (R / run / "demo.jsonl").read_text().splitlines()]
    cached = [r for r in rows if r["phase"] == "keep_prompt"]
    online = [r for r in rows if r["phase"] == "ours"]
    switch = next(r["switched_after"] for r in rows if r["phase"] == "summary")
    switches.add(switch)
    saved = [0.0]
    for baseline, fitted in zip(cached, online, strict=True):
        assert baseline["n"] == fitted["n"] == len(saved)
        overhead = sum(fitted.get(key, 0) for key in ("record", "probe", "solve", "merge"))
        saved.append(saved[-1] + baseline["serve"] - fitted["serve"] - overhead)
    crossing = 1 + max(i for i in range(switch, len(saved)) if saved[i] < 0)
    ax.plot(saved, color=color, lw=1.6, label=model)
    ax.plot(crossing, saved[crossing], marker="o", color=color, ms=4)
    offset = (8, -15) if model == "Qwen" else (-17, 15)
    ax.annotate(str(crossing), (crossing, saved[crossing]), xytext=offset,
                textcoords="offset points", color=color, fontsize=8,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
for switch in sorted(switches):
    ax.axvline(switch, color="#555555", ls="--", lw=0.8, label=f"Switch ({switch})")
ax.set(xlabel="Requests served", ylabel="Cumulative GPU seconds saved", xlim=(0, len(saved) - 1))
ax.set_ylim(bottom=-65)
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.spines[["right", "top"]].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig_timed_stream.pdf")
