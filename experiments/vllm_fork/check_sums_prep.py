"""Build N stream requests whose shared context ends on a cache page boundary."""
import json, sys
import torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cd_core
from cd_core import build_prompt

model_path, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
unit = [json.loads(l) for l in open(ROOT / "data/bench_gsm8k_raw_long.jsonl")][0]
tok = cd_core.load_tokenizer(model_path)
cd_core.OVERRIDE["name"] = unit.get("template")
rows = []
for r in unit["stream"][:n]:
    p = build_prompt(tok, unit["context"], r["prompt"])
    cut = p.end % 16
    rows.append(p.ids[: p.start] + p.ids[p.start + cut:])       # trim the context at its START: its end and the separator stay intact
torch.save({"ids": rows, "pre": p.start, "end": p.end - cut}, out)
print("requests", len(rows), "pre", p.start, "end", p.end - cut, "own tokens", [len(x) - (p.end - cut) for x in rows][:8])
if len(sys.argv) > 4:                       # also write the test requests, with and without the (page-aligned) context
    items = []
    for r in unit["test"]:
        q = build_prompt(tok, unit["context"], r["prompt"])
        items.append({"with_ids": q.ids[: q.start] + q.ids[q.start + cut:], "bare_ids": q.without_instruction(), "answers": r["answers"], "bucket": r["bucket"]})
    json.dump({"unit": unit["unit"], "metric": unit["metric"], "stop": unit.get("stop"), "max_new_tokens": unit["max_new_tokens"], "items": items},
              open(sys.argv[4], "w"))
    print("test items", len(items))
