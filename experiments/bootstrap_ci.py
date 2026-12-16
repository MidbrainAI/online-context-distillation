"""Paired bootstrap intervals for run_online_bench.py results, from the saved generations.
python bootstrap_ci.py <data file> <arm> <run dir> [<run dir> ...]
Items are resampled within each unit (in-context bucket); the reported difference is arm minus
in-context model, on the same resampled items. Later run dirs override earlier ones per unit.
SKIP=unit,unit in the environment leaves units out."""
import glob, json, os, random, re, sys
from metrics import METRICS

data, arm, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
units = {json.loads(l)["unit"]: json.loads(l) for l in open(data)}
per = {}
for run in runs:
    for f in sorted(glob.glob(f"{run}/texts.*.json")):
        log = json.load(open(f))
        got = {}
        for e in log:                                   # the last entry of each arm is the end of the stream
            got[e["arm"]] = e["texts"]
        if arm not in got:
            continue
        u = units[log[0]["unit"]]
        if u["unit"] in os.environ.get("SKIP", "").split(","):
            continue
        test = [r for r in u["test"]][: len(got["with-context"])]
        if len(u["test"]) != len(got["with-context"]):
            print("skip (test subset)", f); continue
        metric, stop = METRICS[u["metric"]], u.get("stop")
        clean = (lambda t: re.split(stop, t)[0]) if stop else (lambda t: t)
        rows = [(metric(clean(w), r["answers"]), metric(clean(n), r["answers"]), metric(clean(a), r["answers"]))
                for r, w, n, a in zip(test, got["with-context"], got["no-context"], got[arm]) if r["bucket"] == "in_context"]
        per[u["unit"]] = rows
mean = lambda v: sum(v) / len(v)
def stat(sample):                                       # mean over units of the unit means, as in the tables
    w, n, a = (mean([mean([r[k] for r in rows]) for rows in sample]) for k in range(3))
    return w, n, a, a - w, (a - n) / (w - n) if w != n else float("nan")
point = stat(list(per.values()))
rng, boots = random.Random(0), []
for _ in range(2000):
    boots.append(stat([[rows[rng.randrange(len(rows))] for _ in rows] for rows in per.values()]))
names = ["with", "without", arm, "arm - with", "share of gap"]
print(f"{len(per)} units {sorted(per)}, {sum(map(len, per.values()))} items")
for k, name in enumerate(names):
    v = sorted(b[k] for b in boots)
    print(f"  {name:22s} {100 * point[k]:6.1f}   95% [{100 * v[50]:6.1f}, {100 * v[1949]:6.1f}]")
