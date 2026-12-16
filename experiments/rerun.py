"""Replay a paper configuration with a local model snapshot and a fresh output directory."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    runs = json.loads((ROOT / "runs.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run identifier from runs.json")
    parser.add_argument("--model", type=Path, required=True, help="local Hugging Face model directory")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()
    if args.run not in runs:
        parser.error("unknown run; see experiments/runs.json")
    spec = runs[args.run]
    out = ROOT / "results" / "rerun" / args.run
    if not args.dry_run:
        if not (args.model / "config.json").is_file():
            parser.error(f"expected a local {spec['model']} snapshot with config.json")
        out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(ROOT / spec["script"]), "--model", str(args.model.resolve()),
               "--out", str(out), *spec["args"]]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    workers = []
    for i in range(spec["shards"]):
        argv = command.copy()
        env = os.environ.copy()
        if spec["shards"] > 1:
            argv.extend(["--shard", str(i), "--shards", str(spec["shards"])])
            env["CUDA_VISIBLE_DEVICES"] = devices[i % len(devices)]
        print(shlex.join(argv), flush=True)
        if not args.dry_run:
            workers.append(subprocess.Popen(argv, cwd=ROOT, env=env))
    if any([worker.wait() != 0 for worker in workers]):
        sys.exit("A benchmark process failed; inspect the run output.")


if __name__ == "__main__":
    main()
