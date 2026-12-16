"""Quality of an exported adapter inside a batched inference engine (vLLM).

Stage 1 (PyTorch, a separate process): run_online_bench.py learns from one stream and, with --export,
writes the reduced no-intercept adapter in PEFT format together with the test prompts as token ids.
Stage 2 (vLLM): the same test requests are generated three ways and scored with the benchmark's metric:
  prompt    context in the prompt (prefix-cached), base weights
  adapter   no context, the exported adapter selected for the request
  bare      no context, base weights
so that the quality of the adapter is measured in the engine whose speed bench_vllm.py reports.
Everything after `--` on the command line goes to run_online_bench.py.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import bench_vllm as B

HERE = Path(__file__).parent

GEN = r'''
import asyncio, json, sys, time
import aiohttp

async def main():
    spec = json.load(open(sys.argv[1]))
    sem = asyncio.Semaphore(spec["concurrency"]); out = [None] * len(spec["prompts"])
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        async def one(i, ids):
            body = {"model": spec["model"], "prompt": ids, "max_tokens": spec["max_tokens"], "temperature": 0.0, "add_special_tokens": False}
            async with sem:
                async with session.post(spec["url"] + "/v1/completions", json=body) as r:
                    r.raise_for_status()
                    d = await r.json()
            out[i] = {"text": d["choices"][0]["text"], "tokens": d["usage"]["completion_tokens"]}
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i, p) for i, p in enumerate(spec["prompts"])))
    print(json.dumps({"wall": time.perf_counter() - t0, "out": out}))

asyncio.run(main())
'''


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=12000)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--target-modules", default="layers", choices=["all", "o_proj", "layers"])
    p.add_argument("--export-dir", type=Path, default=None, help="skip stage 1 and use this export")
    args, bench_args = p.parse_known_args()
    bench_args = [a for a in bench_args if a != "--"]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.export_dir is None:
        subprocess.run([sys.executable, HERE / "run_online_bench.py", "--model", args.model,
                        "--out", args.out, *bench_args], check=True, timeout=6 * 3600)
        args.export_dir = sorted((args.out / "export").iterdir())[0]
    test = json.loads((args.export_dir / "test.json").read_text())
    from metrics import METRICS                         # after stage 1 has released the GPU
    metric, stop = METRICS[test["metric"]], test["stop"]
    B.setup()
    proc = B.serve(args, {"ctx": args.export_dir}, True, args.out / "server_quality.log")
    rows = []
    try:
        for arm, model, key in (("prompt", "base", "with_ids"), ("adapter", "ctx", "bare_ids"), ("bare", "base", "bare_ids")):
            spec = {"url": "http://127.0.0.1:8000", "model": model, "prompts": [it[key] for it in test["items"]],
                    "max_tokens": test["max_new_tokens"], "concurrency": args.concurrency}
            spec_path = args.out / "spec.json"
            spec_path.write_text(json.dumps(spec))
            res = subprocess.run([str(B.ENV / "bin/python"), "-c", GEN, spec_path], capture_output=True, text=True, timeout=7200)
            if res.returncode:
                print(res.stderr[-3000:], flush=True)
                continue
            got = json.loads(res.stdout.strip().splitlines()[-1])
            agg = defaultdict(list)
            for it, o in zip(test["items"], got["out"]):
                text = re.split(stop, o["text"])[0] if stop else o["text"]
                agg[it["bucket"]].append(metric(text, it["answers"]))
            row = {"unit": test["unit"], "arm": f"engine/{arm}", "layers": test["layers"], "rank": test["rank"], "wall": got["wall"],
                   "buckets": {b: {"gold": sum(v) / len(v), "n": len(v)} for b, v in agg.items()},
                   "texts": [o["text"] for o in got["out"]]}
            rows.append(row)
            print(f"[{test['unit']}] engine/{arm:8s} " + "  ".join(f"{b}: gold={v['gold']:.3f} (n={v['n']})" for b, v in row["buckets"].items())
                  + f"  {got['wall']:.0f} s", flush=True)
            (args.out / "engine_quality.json").write_text(json.dumps(rows))
    finally:
        proc.terminate()
        proc.wait(timeout=120)


if __name__ == "__main__":
    main()
