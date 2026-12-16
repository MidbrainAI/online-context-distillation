"""Serving-side cost of a standing prompt in a batched inference engine (vLLM), against serving
without the prompt and with a small LoRA adapter chosen per request.

Three ways to serve the same requests, at several levels of concurrency:
  prompt    the context is sent with every request; the engine's prefix cache holds its keys and values
  adapter   the context is not sent; a LoRA adapter on the attention output projection of the first
            K layers (rank R) is selected for the request
  bare      the context is not sent and no adapter is used (what a merged adapter would cost)
and, with the server restarted, `prompt` with prefix caching switched off.

Every request generates exactly --max-tokens tokens (greedy, end-of-sequence ignored), so the three
arms do the same amount of decoding. Reported per arm and concurrency: requests/s, generated
tokens/s, time to first token, and time per generated token after the first.

The adapter here has the SHAPE of the reduced adapters of the layer/rank study (first K layers,
rank R, no bias) with small random values unless --adapter points at an exported one: the timing
does not depend on the values, the quality is measured elsewhere.

Set VLLM_ENV to a dedicated vLLM 0.34.0 environment.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
ENV = Path(os.environ.get("VLLM_ENV", HERE.parent / ".venv-vllm")).resolve()

LOAD = r'''
import asyncio, json, sys, time
import aiohttp

async def one(session, url, model, prompt, max_tokens, out):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "min_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); first = None; usage = None
    async with session.post(url + "/v1/completions", json=body) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("choices") and d["choices"][0].get("text") and first is None:
                first = time.perf_counter()
            if d.get("usage"):
                usage = d["usage"]
    t1 = time.perf_counter()
    out.append({"ttft": first - t0, "total": t1 - t0, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]})

async def main():
    spec = json.load(open(sys.argv[1]))
    sem = asyncio.Semaphore(spec["concurrency"]); out = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        async def guarded(m, p):
            async with sem:
                await one(session, spec["url"], m, p, spec["max_tokens"], out)
        t0 = time.perf_counter()
        await asyncio.gather(*(guarded(m, p) for m, p in zip(spec["models"], spec["prompts"])))
        wall = time.perf_counter() - t0
    n = len(out); toks = sum(r["completion_tokens"] for r in out)
    print(json.dumps({"requests": n, "wall": wall, "requests_per_s": n / wall, "tokens_per_s": toks / wall,
                      "ttft_mean": sum(r["ttft"] for r in out) / n, "ttft_p90": sorted(r["ttft"] for r in out)[int(0.9 * (n - 1))],
                      "per_token_ms": 1e3 * sum((r["total"] - r["ttft"]) / max(r["completion_tokens"] - 1, 1) for r in out) / n,
                      "prompt_tokens": sum(r["prompt_tokens"] for r in out) / n, "completion_tokens": toks / n}))

asyncio.run(main())
'''


def write_adapter(model_dir: str, path: Path, layers: int, rank: int, scale: float = 0.02) -> None:
    """A random adapter of the shape of the reduced ones. The values are large enough to change the
    output, so that a run can confirm the engine applies it; the timing does not depend on them."""
    import torch
    from safetensors.torch import save_file
    cfg = json.load(open(Path(model_dir) / "config.json"))
    d = cfg["hidden_size"]
    gen = torch.Generator().manual_seed(0)
    tensors = {}
    for i in range(layers):
        key = f"base_model.model.model.layers.{i}.self_attn.o_proj"
        tensors[key + ".lora_A.weight"] = (torch.randn(rank, d, generator=gen) * scale).to(torch.bfloat16)
        tensors[key + ".lora_B.weight"] = (torch.randn(d, rank, generator=gen) * scale).to(torch.bfloat16)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank, "target_modules": ["o_proj"],
               "lora_dropout": 0.0, "bias": "none", "base_model_name_or_path": model_dir, "inference_mode": True},
              open(path / "adapter_config.json", "w"))


def targets(adapter: Path, mode: str) -> list[str]:
    """Which modules the engine wraps for LoRA. By default it wraps every projection of every layer and
    runs the (zero) low-rank path through all of them; `o_proj` wraps the attention output projections
    only, `layers` only those the adapter has weights for."""
    if mode == "all":
        return []
    if mode == "o_proj":
        return ["o_proj"]
    from safetensors import safe_open
    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        return sorted({k.removeprefix("base_model.model.").rsplit(".lora_", 1)[0] for k in f.keys()})


def serve(args, adapters: dict[str, Path] | None, prefix_cache: bool, log: Path) -> subprocess.Popen:
    """`adapters` None starts the engine without LoRA support at all (the fair setting for the prompt arm)."""
    cmd = [str(ENV / "bin/vllm"), "serve", args.model, "--served-model-name", "base", "--host", "127.0.0.1", "--port", "8000", "--dtype", args.dtype,
           "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", "0.9",
           "--tokenizer-mode", "hf", "--config-format", "hf", "--load-format", "hf",      # a Mistral snapshot would otherwise switch formats
           "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching"]
    if adapters:
        first = next(iter(adapters.values()))
        rank = json.load(open(first / "adapter_config.json"))["r"]
        cmd += ["--enable-lora", "--max-lora-rank", str(rank), "--max-loras", str(len(adapters)),
                "--lora-modules", *[f"{k}={v}" for k, v in adapters.items()]]
        mods = targets(first, getattr(args, "target_modules", "o_proj"))
        if mods:
            cmd += ["--lora-target-modules", *mods]
    print("$", " ".join(cmd)[:1500], flush=True)
    proc = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1500:
        if proc.poll() is not None:
            break
        try:
            if urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).status == 200:
                print(f"server up after {time.time() - t0:.0f} s", flush=True)
                for line in log.read_text().splitlines():
                    if "KV cache" in line or "Maximum concurrency" in line or "No LoRA weights" in line:
                        print("  server:", line.split("] ", 1)[-1][-200:], flush=True)
                return proc
        except Exception:
            time.sleep(5)
    print(log.read_text()[-6000:], flush=True)
    raise SystemExit("server did not start")


def metrics() -> dict:
    """Prefix-cache counters and the GPU memory in use."""
    out = {}
    try:
        for line in urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=10).read().decode().splitlines():
            for key in ("prefix_cache_queries_total", "prefix_cache_hits_total", "kv_cache_usage_perc"):
                if line.startswith("vllm:" + key):
                    out[key] = float(line.rsplit(" ", 1)[-1])
        out["gpu_mib"] = int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                                            capture_output=True, text=True).stdout.split()[0])
    except Exception as e:
        out["error"] = str(e)[:100]
    return out


def complete(model: str, prompt: str, n: int = 24) -> str:
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0.0}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["text"]


def setup() -> None:
    if not (ENV / "bin/vllm").is_file():
        sys.exit("Set VLLM_ENV to the vLLM environment described in README.md")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default="bench_gsm8k_raw_long.jsonl")
    p.add_argument("--unit", type=int, default=0)
    p.add_argument("--layers", type=int, required=True, help="the adapter covers the first K layers")
    p.add_argument("--rank", type=int, default=256)
    p.add_argument("--adapter", default=None, help="an exported adapter directory, instead of a random one of the same shape")
    p.add_argument("--target-modules", default="o_proj", choices=["all", "o_proj", "layers"])
    p.add_argument("--contexts", type=int, nargs="*", default=[1], help="numbers of distinct contexts in use at once: request i uses "
                   "context i mod N, either as its prompt or as its adapter")
    p.add_argument("--shots", type=int, default=0, help="shots per context when several are built (0: as many as the unit's context has)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=12000)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--concurrency", type=int, nargs="*", default=[1, 4, 16, 64])
    p.add_argument("--requests", type=int, default=192)
    p.add_argument("--no-cache-arm", action="store_true", help="also run the prompt arm with prefix caching switched off")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import random
    unit = [json.loads(line) for line in (HERE / "data" / args.data).read_text().splitlines()][args.unit]
    requests = [r["prompt"] for r in unit["stream"]]
    requests = (requests * (args.requests // len(requests) + 1))[: args.requests]
    shots = unit["context"].split("\n\nQuestion:")
    shots = [shots[0]] + ["Question:" + x for x in shots[1:]]
    pool = [json.loads(line)["context"] for line in (HERE / "data" / args.data).read_text().splitlines()]
    pool = sorted({("Question:" + x) if i else x for c in pool for i, x in enumerate(c.split("\n\nQuestion:"))})
    k = args.shots or len(shots)
    contexts = [unit["context"]] + ["\n\n".join(random.Random(j).sample(pool, k)) for j in range(1, max(args.contexts))]

    def with_prompt(n_ctx: int) -> list[str]:
        return [contexts[i % n_ctx] + "\n\n" + r for i, r in enumerate(requests)]

    setup()
    base = Path(args.adapter) if args.adapter else args.out / "adapter"
    if not args.adapter:
        write_adapter(args.model, base, args.layers, args.rank)
    adapters = {"ctx0": base}
    for j in range(1, max(args.contexts)):                 # the same weights under further names: the engine loads each separately
        link = args.out / f"adapter{j}"
        link.mkdir(exist_ok=True)
        for f in base.iterdir():
            if not (link / f.name).exists():
                (link / f.name).symlink_to(f.resolve())
        adapters[f"ctx{j}"] = link
    size = sum(f.stat().st_size for f in base.iterdir())
    print(f"adapter: first {args.layers} layers, rank {args.rank}, {size / 2**20:.0f} MiB on disk; {len(adapters)} adapters; "
          f"{len(pool)} shots in the pool, {k} per context", flush=True)
    rows = []

    def run(arm: str, models: list[str], prompts: list[str], conc: int, extra: dict) -> None:
        n = len(prompts) if conc >= 64 or arm == "fill" else max(conc * 4, 48)
        spec = {"url": "http://127.0.0.1:8000", "models": models[:n], "prompts": prompts[:n], "max_tokens": args.max_tokens, "concurrency": conc}
        spec_path = args.out / "spec.json"
        spec_path.write_text(json.dumps(spec))
        before = metrics()
        res = subprocess.run([str(ENV / "bin/python"), "-c", LOAD, spec_path], capture_output=True, text=True, timeout=7200)
        if res.returncode:
            print(res.stderr[-3000:], flush=True)
            return
        after = metrics()
        q = after.get("prefix_cache_queries_total", 0) - before.get("prefix_cache_queries_total", 0)
        hit = (after.get("prefix_cache_hits_total", 0) - before.get("prefix_cache_hits_total", 0)) / q if q else None
        row = {"arm": arm, "concurrency": conc, **extra, **json.loads(res.stdout.strip().splitlines()[-1]),
               "prefix_hit_rate": hit, "gpu_mib": after.get("gpu_mib"), "kv_usage": after.get("kv_cache_usage_perc")}
        rows.append(row)
        print(f"[{arm:14s}] N={extra.get('contexts', 1):3d} c={conc:3d}  {row['requests_per_s']:7.2f} req/s  {row['tokens_per_s']:8.1f} tok/s"
              f"  ttft {1e3 * row['ttft_mean']:7.1f} ms  per token {row['per_token_ms']:6.2f} ms  prompt {row['prompt_tokens']:.0f} tokens"
              + (f"  prefix hits {hit:.2f}" if hit is not None else "") + f"  gpu {row['gpu_mib']} MiB", flush=True)
        (args.out / "vllm.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "rows": rows}, indent=1))

    base_only = ["base"] * len(requests)
    # 1. the engine without LoRA support: the prompt (prefix-cached) and the bare request
    proc = serve(args, None, True, args.out / "server_base.log")
    try:
        run("warmup", base_only, with_prompt(1)[:4], 1, {})
        reference = complete("base", requests[0])
        run("bare", base_only, requests, args.concurrency[0], {})
        for n_ctx in args.contexts:
            for conc in args.concurrency:
                if n_ctx > 1:                              # each context has been served once before it is timed
                    run("fill", base_only, [c + "\n\n" + requests[0] for c in contexts[:n_ctx]], 8, {"contexts": n_ctx})
                run("prompt", base_only, with_prompt(n_ctx), conc, {"contexts": n_ctx, "prefix_cache": True})
        for conc in args.concurrency[1:]:
            run("bare", base_only, requests, conc, {})
    finally:
        proc.terminate()
        proc.wait(timeout=120)
    time.sleep(10)
    # 2. the engine with the adapters loaded
    proc = serve(args, adapters, True, args.out / "server_lora.log")
    try:
        run("warmup", ["ctx0"] * 4, requests[:4], 1, {})
        changed = complete("ctx0", requests[0]) != reference
        same = complete("base", requests[0]) == reference
        print(f"adapter changes the output: {changed}; base output unchanged with LoRA enabled: {same}", flush=True)
        for conc in args.concurrency:
            run("bare+lora-on", base_only, requests, conc, {})
        for n_ctx in args.contexts:
            for conc in args.concurrency:
                run("adapter", [f"ctx{i % n_ctx}" for i in range(len(requests))], requests, conc,
                    {"contexts": n_ctx, "layers": args.layers, "rank": args.rank, "target_modules": args.target_modules})
    finally:
        proc.terminate()
        proc.wait(timeout=120)
    if args.no_cache_arm:
        time.sleep(10)
        proc = serve(args, None, False, args.out / "server_nocache.log")
        try:
            run("warmup", base_only, with_prompt(1)[:2], 1, {})
            for conc in args.concurrency:
                run("prompt-nocache", base_only, with_prompt(1), conc, {"prefix_cache": False})
        finally:
            proc.terminate()
            proc.wait(timeout=120)


if __name__ == "__main__":
    main()
