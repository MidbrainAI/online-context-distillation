"""Score the answers from lifecycle_step.py with the benchmark metric."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import METRICS
T, R = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
metric, stop = METRICS[T["metric"]], T["stop"]
print(json.dumps(R["log"]))
for arm, texts in R["texts"].items():
    agg = defaultdict(list)
    for it, text in zip(T["items"], texts):
        agg[it["bucket"]].append(metric(re.split(stop, text)[0] if stop else text, it["answers"]))
    print(f"engine/{arm:8s} " + "  ".join(f"{b}: {sum(v) / len(v):.3f} (n={len(v)})" for b, v in agg.items()))
